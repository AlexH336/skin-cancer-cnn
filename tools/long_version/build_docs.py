"""Builds dokumentacia.pdf from the notebook's outputs (logs/, figures/) and the
commentary in tools/docs_comments.py.

Usage: python tools/build_docs.py
"""
import glob
import json
import os
import platform
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
os.chdir(os.environ.get("DOCS_ROOT", ROOT))  # DOCS_ROOT: build from another folder's outputs (testing)

from doc_layout import CONTENT_WIDTH, Document  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402

import docs_comments as C  # noqa: E402

LOGS, FIGS = os.environ.get("DOCS_LOGS", "logs"), "figures"

# --------------------------------------------------------------------------- data
summary = pd.read_csv(f"{LOGS}/experiments_summary.csv", index_col=0)
runs = {os.path.basename(os.path.dirname(p))[:7]: os.path.dirname(p) for p in sorted(glob.glob(f"{LOGS}/exp_*/time.json"))}
histories = {k: pd.read_csv(f"{d}/history.csv", index_col=0) for k, d in runs.items()}
configs = {k: json.load(open(f"{d}/config.json", encoding="utf-8")) for k, d in runs.items()}
split = pd.read_csv(f"{FIGS}/dataset_split.csv", index_col=0)
for key, history in histories.items():  # the CSV is rounded to 4 places; take full precision so 3-place rounding is exact
    epoch = history["val_loss"].idxmin()
    summary.loc[key, ["val_loss", "val_mcc", "train_mcc"]] = history.loc[epoch, ["val_loss", "val_mcc", "mcc"]].values
    summary.loc[key, "max val_mcc"] = history["val_mcc"].max()
summary["zmena"] = summary["zmena"].str.replace(r"(\d)\.(\d)", r"\1,\2", regex=True)
best_key = summary["val_mcc"].astype(float).idxmax()
best_dir = runs[best_key]
predictions = pd.read_csv(f"{best_dir}/predictions.csv")
report = pd.read_csv(f"{best_dir}/test_report.csv", index_col=0)
test_metrics = json.load(open(f"{best_dir}/test_metrics.json", encoding="utf-8"))
test_metrics["accuracy"] = float((predictions["true label"] == predictions["prediction label"]).mean())
matrix = pd.read_csv(f"{best_dir}/confusion_matrix.csv", index_col=0)
classes = [c for c in split.index if c != "spolu"]
BASE = "exp_000"


def num(value, digits=3):
    """Slovak decimal comma."""
    return f"{float(value):.{digits}f}".replace(".", ",")


def count(value):
    """Whole number with a space as thousands separator (1 955)."""
    return f"{int(value):,}".replace(",", "\u00a0")


def minutes(value):
    return num(value, 1) + " min"


SETTING_COLUMNS = ["img_size", "conv_num", "filter_num", "filter_size", "dropout", "activation", "pooling"]
SETTING_HEADER = ["Experiment", "img_<br/>size", "conv_<br/>num", "filter_<br/>num", "filter_<br/>size", "dropout", "activation",
                  "pooling", "epochs", "batch_<br/>size"]
SETTING_WIDTHS = [1.5, 1.3, 1.0, 1.0, 1.0, 1.2, 1.4, 1.2, 1.1, 1.0]


def setting_row(key):
    row = summary.loc[key]
    size = int(row["img_size"])
    kernel = int(row["filter_size"])
    return [key, f"{size}x{size}", int(row["conv_num"]), int(row["filter_num"]), f"{kernel}x{kernel}",
            num(row["dropout"], 1), row["activation"], row["pooling"], configs[key]["epochs"], configs[key]["batch_size"]]


def settings_table(doc, keys, caption, batch_norm=False):
    """batch_norm adds the column that only exp_015 changes."""
    header, rows, widths = SETTING_HEADER, [setting_row(k) for k in keys], SETTING_WIDTHS
    if batch_norm:
        header = header[:8] + ["batch_<br/>norm"] + header[8:]
        rows = [row[:8] + ["áno" if configs[k].get("batch_normalization", True) else "nie"] + row[8:] for k, row in zip(keys, rows)]
        widths = [1.8, 1.3, 1.0, 1.0, 1.0, 1.2, 1.4, 1.2, 1.1, 1.2, 1.1]
    doc.table(header, rows, caption, col_widths=widths, **({"font_size": 8} if batch_norm else {}))


def result_sentences(key):
    """Numbers of one experiment, read from the logs."""
    row, history = summary.loc[key], histories[key]
    epoch = int(row["najlepšia epocha"])
    last = history.index[-1]
    text = (
        f"Najnižšiu validačnú chybu dosiahol model v {epoch}. epoche: val_loss = {num(row['val_loss'])}, "
        f"validačné MCC = {num(row['val_mcc'])}, trénovacie MCC = {num(row['train_mcc'])}. Tento model uložil "
        f"ModelCheckpoint ako najlepší. "
    )
    peak_epoch = int(history["val_mcc"].idxmax())
    if peak_epoch != epoch:
        text += (f"Najvyššie validačné MCC počas celého tréningu bolo {num(history['val_mcc'].max())} "
                 f"v {peak_epoch}. epoche. ")
    text += (
        f"V poslednej, {last}. epoche bola trénovacia chyba {num(history['loss'].iloc[-1])} a validačná "
        f"{num(history['val_loss'].iloc[-1])}, trénovacie MCC {num(history['mcc'].iloc[-1])} a validačné "
        f"{num(history['val_mcc'].iloc[-1])}. Model má {num(row['parametre (mil.)'], 1)} mil. parametrov "
        f"a tréning trval {minutes(row['čas (min)'])}."
    )
    return text


def versus_base(key):
    row, base = summary.loc[key], summary.loc[BASE]
    diff = float(row["val_mcc"]) - float(base["val_mcc"])
    direction = "vyššie" if diff > 0 else "nižšie"
    ratio = float(row["čas (min)"]) / float(base["čas (min)"])
    times = f"{minutes(row['čas (min)'])} oproti {minutes(base['čas (min)'])}"
    if ratio >= 1.15:
        duration = f"Tréning bol dlhší ako pri základnom modeli ({times})."
    elif ratio <= 0.85:
        duration = f"Tréning bol kratší ako pri základnom modeli ({times})."
    else:
        duration = f"Tréning trval podobne dlho ako pri základnom modeli ({times})."
    return (f"Oproti základnému modelu exp_000 (validačné MCC {num(base['val_mcc'])}) je validačné MCC "
            f"o {num(abs(diff))} {direction}. {duration}")


# --------------------------------------------------------------------------- document
doc = Document("dokumentacia.pdf", "Zadanie Deep Learning", C.AUTHOR)
doc.title_page(C.SCHOOL, C.FACULTY, "", "Zadanie Deep Learning", C.SUBJECT, C.AUTHOR, C.GROUP, C.YEAR)
doc.contents()

# 1 ------------------------------------------------------------------------- brief
doc.heading(1, "Produktové požiadavky (Znenie úlohy)")
doc.heading(2, "Úloha")
doc.p("Vytvorte klasifikačnú neurónovú sieť, ktorá bude rozoznávať, aký objekt sa nachádza na obrázku. Spustite "
      "niekoľko rôznych tréningov a porovnajte ich. Aké máte najlepšie výsledky? Aké ste skúsili modely?")
doc.p("Pre získanie informácií o rôznych typoch vrstiev a aktivačných funkcií čerpajte z "
      "https://www.tensorflow.org/api_docs/python/tf/keras.")
doc.p("Odovzdajte zazipované: vyplnený notebook (upravené bunky od sekcie „Dataset“ a ďalej), logy z tréningov "
      "(bez natrénovaného modelu) a dokumentáciu. Vytvorte aspoň 10 rôznych konfigurácií modelov a tie následne "
      "opíšte. Zadanie je za 25 bodov + 6 bonusových bodov.")
doc.heading(2, "Dataset")
doc.p("Stiahnite si jeden z datasetov:")
doc.bullets([
    "opice: https://www.kaggle.com/slothkong/10-monkey-species",
    "ovocie: https://www.kaggle.com/moltean/fruits",
    "vtáky: https://www.kaggle.com/gpiosenka/100-bird-species",
    "jedlo: https://www.kaggle.com/kmader/food41",
    "hracie karty: https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification",
    "auto vs motorka: https://www.kaggle.com/datasets/utkarshsaxenadn/car-vs-bike-classification-dataset",
    "choroba na rajčinách: https://www.kaggle.com/datasets/cookiefinder/tomato-disease-multiple-sources",
    "mozgový nádor: https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection",
    "rakovina kože: https://www.kaggle.com/datasets/farjanakabirsamanta/skin-cancer-dataset (+3 bonusové body)",
])
doc.p("Dataset si rozdeľte na trénovací, validačný a testovací. Každý z datasetov musí mať v sebe zložky pomenované "
      "podľa kategórií a v nich uložené prislúchajúce obrázky. Nezabudnite na to, aby bol dataset vyvážený. Ak "
      "použijete nevyvážené rozdelenie, využite MCC metriku namiesto accuracy.")
doc.p("Čo ak:")
doc.bullets([
    "dataset má veľké množstvo kategórií? Použite max 10.",
    "dataset, ktorý ste si vybrali, neobsahuje testovaciu zložku? Použite validačný set.",
    "dataset nemá validačnú zložku? Použite testovaciu.",
    "dataset nie je rozdelený? Rozdeľte si ho sami.",
])
doc.heading(2, "Model")
doc.p("<b>Vstupná vrstva.</b> Ako vstup uvažujte RGB obrázok o veľkosti 128x128. V rámci experimentovania skúste aj "
      "iný formát. Keď skúsite iný formát, ako to ovplyvnilo Váš tréning? Aké zmeny ste si všimli?")
doc.p("<b>Skryté vrstvy.</b> Na klasifikovanie obrazových dát použite v skrytých vrstvách konvolučné neurónové "
      "siete. Vyskúšajte:")
doc.bullets([
    "rôzny počet konvolučných blokov",
    "rôzne veľkosti a počty filtrov",
    "intenzitu dropout",
    "batch normalization po konvolúcii",
    "rôzne aktivačné funkcie: relu, elu, selu, tanh, ...",
    "maxpooling vs avgpooling",
])
doc.p("<b>Výstupná vrstva.</b> Na to, aby ste vedeli klasifikovať pre viac ako dve možnosti, budete potrebovať na "
      "výstupnej vrstve n uzlov. n je počet kategórií, ktoré je Vaša neurónová sieť schopná rozpoznať. Tieto uzly "
      "môžu nadobúdať hodnoty 0-1.")
doc.heading(2, "Predikcia")
doc.p("Upravte kód na predikovanie obrazového vstupu tak, aby sa načítal model z vami vybraného experimentu. "
      "Odpredikujte testovací set a uložte výsledky do tabuľky.")
doc.heading(2, "Dokumentácia")
doc.p("K zadaniu spracujte projektovú dokumentáciu. Dokumentáciu štrukturujte do nasledovných častí:")
doc.bullets([
    "Titulka: názov zadania, názov predmetu, autor, rok",
    "Obsah",
    "Produktové požiadavky (Znenie úlohy)",
    "Definícia datasetu: Čo obsahuje dataset? Aké kategórie predikujeme? Koľko máme vstupov pre každú kategóriu? "
    "Aké je rozdelenie datasetu na jednotlivé subsety?",
    "Experimenty: Aké nastavenia modelu sme využili? Aké výsledky dosahuje dané nastavenie? Ako vyzerajú jednotlivé "
    "krivky počas tréningu?",
    "Výber modelu: Prečo ste vybrali práve tento model? Ako vyzerá jeho chybová funkcia a jeho metrika (accuracy/MCC)?",
    "Výsledky vybraného modelu: V akej epoche a s akou hodnotou sledovanej metriky sme získali najlepší model? "
    "Odpredikujte testovací dataset a uložte výsledky do tabuľky. Bonus (3b): Vykreslite confusion matrix pre "
    "testovací dataset (využite tabuľku z predošlého bodu) a interpretujte ju.",
])
doc.page_break()

# 2 ------------------------------------------------------------------------- dataset
doc.heading(1, "Definícia datasetu")
doc.heading(2, "Čo obsahuje dataset")
for index, paragraph in enumerate(C.DATASET_INTRO):
    doc.p(paragraph.format(
        images=count(split.loc["spolu", "pôvodný dataset"]), lesions=count(C.LESIONS_TOTAL), selected=count(split.loc["spolu", "spolu"]),
        cap=int(split.loc["nv", "spolu"]),
    ), "left" if index == 0 else "body")
doc.figure(f"{FIGS}/dataset_samples.png", "Ukážka jedného obrázka z každej kategórie (trénovacia zložka)")

doc.heading(2, "Predikované kategórie")
doc.p("Predikujeme pravdepodobnosť príslušnosti obrázka do jednej zo siedmich diagnostických kategórií. Názvy zložiek "
      "zodpovedajú skratkám diagnóz v stĺpci dx súboru HAM10000_metadata.csv.")
doc.table(["Zložka", "Kategória", "Povaha"], [[c, C.CLASS_LABELS[c], C.CLASS_NATURE[c]] for c in classes],
          "Predikované kategórie", col_widths=[1.2, 4.5, 4.3])

doc.heading(2, "Počet vstupov pre každú kategóriu")
for paragraph in C.DATASET_SELECTION:
    doc.p(paragraph.format(cap=int(split.loc["nv", "spolu"]), selected=count(split.loc["spolu", "spolu"])))
rows = [[c, count(split.loc[c, "pôvodný dataset"]), count(C.LESIONS[c]), count(split.loc[c, "spolu"]),
         num(100 * split.loc[c, "spolu"] / split.loc["spolu", "spolu"], 1) + " %"] for c in classes]
rows.append(["spolu", count(split.loc["spolu", "pôvodný dataset"]), count(C.LESIONS_TOTAL), count(split.loc["spolu", "spolu"]), "100,0 %"])
doc.table(["Kategória", "Obrázky v pôvodnom datasete", "Lézie v pôvodnom datasete", "Použité obrázky", "Podiel v použitom datasete"],
          rows, "Počet vstupov pre každú kategóriu", col_widths=[1.5, 2.2, 2.2, 1.8, 2.2])

doc.heading(2, "Rozdelenie datasetu na subsety")
total = split.loc["spolu", "spolu"]
doc.p(f"Použitý dataset sme rozdelili funkciou create_stratified_split z notebooku v pomere 70 % / 15 % / 15 % na "
      f"trénovaciu ({count(split.loc['spolu', 'train'])} obrázkov), validačnú ({int(split.loc['spolu', 'valid'])}) "
      f"a testovaciu zložku ({int(split.loc['spolu', 'test'])}). Rozdelenie je stratifikované, teda každá zložka má "
      f"rovnaké zastúpenie kategórií ako celok. Každá zložka obsahuje podzložky pomenované podľa kategórií.")
doc.table(["Kategória", "train", "valid", "test", "spolu"],
          [[c] + [count(split.loc[c, s]) for s in ("train", "valid", "test", "spolu")] for c in classes + ["spolu"]],
          "Rozdelenie datasetu na trénovaciu, validačnú a testovaciu zložku", col_widths=[2, 1.5, 1.5, 1.5, 1.5])
doc.figure(f"{FIGS}/dataset_distribution.png", "Počet obrázkov v kategóriách a ich rozdelenie na subsety", width=CONTENT_WIDTH * 0.85)
doc.page_break()

# 3 ------------------------------------------------------------------------- experiments
doc.heading(1, "Experimenty")
doc.heading(2, "Prostredie a postup")
for paragraph in C.ENVIRONMENT:
    doc.p(paragraph.format(python=platform.python_version()))

doc.heading(2, "Nastavenia modelu")
doc.p("Každý experiment je opísaný slovníkom nastavení, ktorý sa spolu s logmi ukladá do súboru config.json:")
doc.bullets(C.PARAMETERS)
total_minutes = summary["čas (min)"].astype(float).sum()
doc.p(f"Základom je experiment exp_000. Každý z experimentov exp_001 až exp_013 mení oproti nemu práve jedno "
      f"nastavenie, aby sa dal rozdiel vo výsledku pripísať konkrétnemu parametru. Experiment exp_014 spája "
      f"najlepšie hodnoty jednotlivých parametrov a exp_015 je základný model bez batch normalization. "
      f"Vo všetkých experimentoch je optimizer adam, chybová funkcia categorical_crossentropy a pooling 2x2. "
      f"Spolu sme natrénovali {len(summary)} konfigurácií, celkový čas tréningov bol {num(total_minutes / 60, 1)} hodiny.")
settings_table(doc, list(summary.index), "Nastavenia všetkých experimentov", batch_norm=True)

for section in C.SECTIONS:
    doc.heading(2, section["title"])
    for paragraph in section.get("intro", []):
        doc.p(paragraph)
    keys = [k for k in section["experiments"] if k in summary.index]
    if section.get("table", True):
        settings_table(doc, ([BASE] if BASE not in keys else []) + keys, section["table_caption"],
                       batch_norm=section.get("batch_norm_column", False))
    for key in keys:
        if len(keys) > 1 or section.get("subheadings"):
            doc.heading(3, f"Experiment {key} ({summary.loc[key, 'zmena']})", need=9 * cm)
        doc.figure(f"{FIGS}/{key}_curves.png", f"Chybová funkcia a MCC experimentu {key} ({summary.loc[key, 'zmena']})")
        doc.p(result_sentences(key))
        if key != BASE:
            doc.p(versus_base(key))
        for paragraph in C.EXPERIMENT_NOTES.get(key, []):
            doc.p(paragraph)
    if section.get("conclusion_title"):
        doc.heading(3, section["conclusion_title"], need=9 * cm)
    if section.get("compare"):
        doc.figure(f"{FIGS}/{section['compare']}", section["compare_caption"])
    for paragraph in section.get("conclusion", []):
        doc.p(paragraph)

doc.heading(2, "Porovnanie experimentov na validačných dátach")
for paragraph in C.COMPARISON_INTRO:
    doc.p(paragraph)
rows = []
for key, row in summary.iterrows():
    rows.append([key, row["zmena"], int(row["najlepšia epocha"]), num(row["val_loss"]), num(row["val_mcc"]),
                 num(row["train_mcc"]), num(row["max val_mcc"]), num(row["parametre (mil.)"], 1), num(row["čas (min)"], 1)])
doc.table(["Experiment", "Zmena oproti exp_000", "Najlepšia<br/>epocha", "val_loss", "val_mcc", "train_<br/>mcc", "max<br/>val_mcc",
           "Parametre<br/>(mil.)", "Čas<br/>(min)"], rows, "Výsledky všetkých experimentov (hodnoty v epoche najlepšieho modelu)",
          col_widths=[2.0, 3.4, 1.7, 1.5, 1.5, 1.3, 1.5, 1.8, 1.1], font_size=8, highlight_rows=[list(summary.index).index(best_key)])
doc.figure(f"{FIGS}/compare_all.png", "Validačné MCC najlepšieho modelu každého experimentu", width=CONTENT_WIDTH * 0.9)
for paragraph in C.COMPARISON_CONCLUSION:
    doc.p(paragraph)
doc.page_break()

# 4 ------------------------------------------------------------------------- model choice
best = summary.loc[best_key]
best_history = histories[best_key]
best_epoch = int(best["najlepšia epocha"])
doc.heading(1, "Výber modelu")
doc.heading(2, "Prečo práve tento model")
doc.p(f"Vybrali sme model z experimentu {os.path.basename(best_dir)} ({best['zmena']}). Kritériom výberu bolo "
      f"validačné MCC modelu, ktorý ModelCheckpoint uložil ako najlepší (epocha s najnižšou validačnou chybou). "
      f"Tento experiment dosiahol hodnotu {num(best['val_mcc'])}, čo je najviac zo všetkých {len(summary)} experimentov.")
settings_table(doc, [best_key] if best_key == BASE else [BASE, best_key], "Nastavenia vybraného modelu")
for paragraph in C.CHOICE_REASONS:
    doc.p(paragraph)
doc.heading(2, "Chybová funkcia a metrika vybraného modelu", need=9 * cm)
doc.figure(f"{FIGS}/{best_key}_curves.png", f"Chybová funkcia a metrika MCC vybraného modelu ({best_key})")
for paragraph in C.CHOICE_CURVES:
    doc.p(paragraph)

# 5 ------------------------------------------------------------------------- results
doc.heading(1, "Výsledky vybraného modelu")
doc.heading(2, "Najlepšia epocha a hodnota sledovanej metriky")
doc.p(f"Sledovanou veličinou pri ukladaní modelu bola validačná chyba val_loss. Najlepší model sme získali "
      f"v <b>{best_epoch}. epoche</b> z {len(best_history)} s hodnotou <b>val_loss = {num(best['val_loss'])}</b>. "
      f"V tej istej epoche bolo validačné MCC {num(best['val_mcc'])} a trénovacie MCC {num(best['train_mcc'])}.")
window = best_history.loc[max(1, best_epoch - 2):min(len(best_history), best_epoch + 2)]
doc.table(["Epocha", "loss", "val_loss", "mcc", "val_mcc"],
          [[int(e)] + [num(r[c]) for c in ("loss", "val_loss", "mcc", "val_mcc")] for e, r in window.iterrows()],
          f"Priebeh tréningu vybraného modelu v okolí najlepšej epochy ({best_epoch})",
          col_widths=[1, 1, 1, 1, 1], highlight_rows=[list(window.index).index(best_epoch)])

doc.heading(2, "Predikcia testovacieho datasetu")
doc.p(f"Testovací dataset ({test_metrics['test_images']} obrázkov) sme odpredikovali triedou DatasetPredictor, ktorá načíta model best.keras vybraného experimentu. Je odvodená od triedy Predictor zo zadania a mení jedinú vec, načítanie obrázkov: pôvodná trieda berie názvy kategórií z os.listdir, ktorého poradie nemusí byť abecedné, kým tréning ich radí abecedne. DatasetPredictor preto načítava testovacie obrázky rovnako ako tréning. Výsledná kategória je tá s najvyššou pravdepodobnosťou "
      f"(funkcia argmax). Výsledky sú uložené v tabuľke predictions.csv v zložke logov vybraného experimentu "
      f"({best_dir}/predictions.csv). Tabuľka má pre každý obrázok názov súboru, skutočnú kategóriu, predikovanú "
      f"kategóriu a pravdepodobnosť každej zo siedmich kategórií.")
sample = predictions.groupby("true label").head(2)
probability_columns = [f"{c} probability" for c in classes]
doc.table(["file", "true label", "prediction label"] + classes,
          [[r["file"], r["true label"], r["prediction label"]] + [num(r[c], 2) for c in probability_columns] for _, r in sample.iterrows()],
          "Ukážka tabuľky predictions.csv (dva obrázky z každej kategórie, stĺpce kategórií sú pravdepodobnosti)",
          col_widths=[2.6, 1.3, 1.5] + [0.9] * len(classes), font_size=7.5)
doc.p(f"Na testovacom datasete dosiahol vybraný model <b>MCC = {num(test_metrics['mcc'])}</b> a accuracy "
      f"{num(test_metrics['accuracy'])}.")
for paragraph in C.TEST_NOTES:
    doc.p(paragraph)
doc.table(["Kategória", "precision", "recall", "f1-score", "počet obrázkov"],
          [[index, num(r["precision"]), num(r["recall"]), num(r["f1-score"]), int(r["support"])] for index, r in report.iterrows()],
          "Presnosť (precision) a úplnosť (recall) podľa kategórií na testovacom datasete", col_widths=[2, 1.3, 1.3, 1.3, 1.6])

doc.heading(2, "Confusion matrix pre testovací dataset")
doc.p("Confusion matrix sme vykreslili z tabuľky predictions.csv z predošlého bodu. V riadkoch je skutočná kategória, v stĺpcoch predikovaná. Ľavá matica obsahuje počty obrázkov, pravá podiel v rámci skutočnej "
      "kategórie (riadok dáva spolu 100 %). Hodnoty na diagonále sú správne klasifikované obrázky, v pravej matici "
      "zodpovedajú úplnosti (recall) kategórie.")
doc.figure(f"{FIGS}/confusion_matrix.png", f"Confusion matrix pre testovací dataset, vybraný model {best_key}")
for paragraph in C.CONFUSION_NOTES:
    doc.p(paragraph)

doc.heading(1, "Záver")
for paragraph in C.CONCLUSION:
    doc.p(paragraph)

doc.heading(1, "Prílohy")
doc.bullets([
    "main.ipynb: vyplnený a spustený notebook (zdrojový kód, výstupy tréningov, grafy)",
    "logs/: logy z tréningov, pre každý experiment config.json, TensorBoard logy (train, validation), history.csv "
    "a time.json; súhrn v logs/experiments_summary.csv",
    f"{best_dir}/: predikcia testovacieho datasetu vybraným modelom (predictions.csv), metriky "
    "(test_metrics.json, test_report.csv) a confusion matrix (confusion_matrix.csv)",
])

doc.build()
print("dokumentacia.pdf built;", "best:", best_key)
