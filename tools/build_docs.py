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
    row, base = summary.loc[key], summary.loc[BASE]
    epoch, params, duration = int(row["najlepšia epocha"]), num(row["parametre (mil.)"], 1), minutes(row["čas (min)"])
    if key == BASE:
        return (f"V experimente {key} uložil ModelCheckpoint najlepší model v {epoch}. epoche: val_loss = {num(row['val_loss'])}, "
                f"validačné MCC = {num(row['val_mcc'])}, trénovacie MCC = {num(row['train_mcc'])}. Model má "
                f"{params} mil. parametrov a tréning trval {duration}.")
    diff = float(row["val_mcc"]) - float(base["val_mcc"])
    return (f"Najlepší model ({epoch}. epocha): val_loss = {num(row['val_loss'])}, validačné MCC = {num(row['val_mcc'])} "
            f"(o {num(abs(diff))} {'viac' if diff > 0 else 'menej'} ako základný model), trénovacie MCC = "
            f"{num(row['train_mcc'])}; {params} mil. parametrov, tréning {duration}.")


# --------------------------------------------------------------------------- document
doc = Document("dokumentacia.pdf", "Zadanie Deep Learning", C.AUTHOR)
doc.title_page(C.SCHOOL, C.FACULTY, "", "Zadanie Deep Learning", C.SUBJECT, C.AUTHOR, C.GROUP, C.YEAR)
doc.contents()

# 1 ------------------------------------------------------------------------- brief
doc.heading(1, "Produktové požiadavky (Znenie úlohy)")
doc.heading(2, "Úloha")
doc.p("Vytvorte klasifikačnú neurónovú sieť, ktorá bude rozoznávať, aký objekt sa nachádza na obrázku. Spustite "
      "niekoľko rôznych tréningov a porovnajte ich. Aké máte najlepšie výsledky? Aké ste skúsili modely? "
      "Pre získanie informácií o rôznych typoch vrstiev a aktivačných funkcií čerpajte z "
      "https://www.tensorflow.org/api_docs/python/tf/keras.", "left")
doc.p("Odovzdajte zazipované: vyplnený notebook (upravené bunky od sekcie „Dataset“ a ďalej), logy z tréningov "
      "(bez natrénovaného modelu) a dokumentáciu. Vytvorte aspoň 10 rôznych konfigurácií modelov a tie následne "
      "opíšte. Zadanie je za 25 bodov + 6 bonusových bodov.")
doc.heading(2, "Dataset")
doc.p("Stiahnite si jeden z datasetov (zadanie uvádza odkazy na Kaggle): opice, ovocie, vtáky, jedlo, hracie karty, "
      "auto vs motorka, choroba na rajčinách, mozgový nádor, rakovina kože (+3 bonusové body).")
doc.p("Dataset si rozdeľte na trénovací, validačný a testovací. Každý z datasetov musí mať v sebe zložky pomenované "
      "podľa kategórií a v nich uložené prislúchajúce obrázky. Nezabudnite na to, aby bol dataset vyvážený. Ak "
      "použijete nevyvážené rozdelenie, využite MCC metriku namiesto accuracy. Čo ak:")
doc.bullets([
    "dataset má veľké množstvo kategórií? Použite max 10.",
    "dataset, ktorý ste si vybrali, neobsahuje testovaciu zložku? Použite validačný set.",
    "dataset nemá validačnú zložku? Použite testovaciu.",
    "dataset nie je rozdelený? Rozdeľte si ho sami.",
])
doc.heading(2, "Model")
doc.heading(3, "Vstupná vrstva", numbered=False, need=2 * cm, toc=False)
doc.p("Ako vstup uvažujte RGB obrázok o veľkosti 128x128. V rámci experimentovania skúste aj "
      "iný formát. Keď skúsite iný formát, ako to ovplyvnilo Váš tréning? Aké zmeny ste si všimli?")
doc.heading(3, "Skryté vrstvy", numbered=False, need=2 * cm, toc=False)
doc.p("Na klasifikovanie obrazových dát použite v skrytých vrstvách konvolučné neurónové "
      "siete. Vyskúšajte: rôzny počet konvolučných blokov, rôzne veľkosti a počty filtrov, intenzitu dropout, "
      "batch normalization po konvolúcii, rôzne aktivačné funkcie (relu, elu, selu, tanh, ...), maxpooling vs avgpooling.")
doc.heading(3, "Výstupná vrstva", numbered=False, need=2 * cm, toc=False)
doc.p("Na to, aby ste vedeli klasifikovať pre viac ako dve možnosti, budete potrebovať na "
      "výstupnej vrstve n uzlov. n je počet kategórií, ktoré je Vaša neurónová sieť schopná rozpoznať. Tieto uzly "
      "môžu nadobúdať hodnoty 0-1.")
doc.heading(2, "Predikcia")
doc.p("Upravte kód na predikovanie obrazového vstupu tak, aby sa načítal model z vami vybraného experimentu. "
      "Odpredikujte testovací set a uložte výsledky do tabuľky.")
doc.heading(2, "Dokumentácia")
doc.p("K zadaniu spracujte projektovú dokumentáciu. Dokumentáciu štrukturujte do nasledovných častí:")
doc.bullets([
    "Titulka (názov zadania, názov predmetu, autor, rok), Obsah, Produktové požiadavky (Znenie úlohy)",
    "Definícia datasetu: Čo obsahuje dataset? Aké kategórie predikujeme? Koľko máme vstupov pre každú kategóriu? "
    "Aké je rozdelenie datasetu na jednotlivé subsety?",
    "Experimenty: Aké nastavenia modelu sme využili? Aké výsledky dosahuje dané nastavenie? Ako vyzerajú jednotlivé "
    "krivky počas tréningu?",
    "Výber modelu: Prečo ste vybrali práve tento model? Ako vyzerá jeho chybová funkcia a jeho metrika (accuracy/MCC)?",
    "Výsledky vybraného modelu: V akej epoche a s akou hodnotou sledovanej metriky sme získali najlepší model? "
    "Odpredikujte testovací dataset a uložte výsledky do tabuľky. Bonus (3b): Vykreslite confusion matrix pre "
    "testovací dataset (využite tabuľku z predošlého bodu) a interpretujte ju.",
])

# 2 ------------------------------------------------------------------------- dataset
dataset_numbers = dict(
    images=count(split.loc["spolu", "pôvodný dataset"]), lesions=count(C.LESIONS_TOTAL),
    selected=count(split.loc["spolu", "spolu"]), cap=int(split.loc["nv", "spolu"]),
)
doc.heading(1, "Definícia datasetu", need=6 * cm)
doc.heading(2, "Čo obsahuje dataset a aké kategórie predikujeme")
for index, paragraph in enumerate(C.DATASET_INTRO):
    doc.p(paragraph.format(**dataset_numbers), "left" if index == 0 else "body")
doc.figure(f"{FIGS}/dataset_samples.png", "Ukážka jedného obrázka z každej kategórie (trénovacia zložka)")

doc.heading(2, "Počet vstupov pre každú kategóriu a rozdelenie na subsety")
for paragraph in C.DATASET_SELECTION:
    doc.p(paragraph.format(**dataset_numbers))
doc.p(f"Použitý dataset sme rozdelili funkciou create_stratified_split z notebooku v pomere 70 % / 15 % / 15 % na "
      f"trénovaciu ({count(split.loc['spolu', 'train'])} obrázkov), validačnú ({int(split.loc['spolu', 'valid'])}) "
      f"a testovaciu zložku ({int(split.loc['spolu', 'test'])}). Rozdelenie je stratifikované, teda každá zložka má "
      f"rovnaké zastúpenie kategórií ako celok. Každá zložka obsahuje podzložky pomenované podľa kategórií.")
rows = [[c, C.CLASS_LABELS[c], C.CLASS_NATURE[c], count(split.loc[c, "pôvodný dataset"]), count(C.LESIONS[c])]
        + [count(split.loc[c, s]) for s in ("spolu", "train", "valid", "test")] for c in classes]
rows.append(["spolu", "", "", count(split.loc["spolu", "pôvodný dataset"]), count(C.LESIONS_TOTAL)]
            + [count(split.loc["spolu", s]) for s in ("spolu", "train", "valid", "test")])
doc.table(["Zložka", "Kategória", "Povaha", "Pôvodné<br/>obrázky", "Lézie", "Použité<br/>obrázky", "train", "valid", "test"],
          rows, "Predikované kategórie, počet vstupov pre každú kategóriu a rozdelenie na trénovaciu, validačnú a testovaciu zložku",
          col_widths=[1.3, 3.9, 3.6, 1.5, 1.1, 1.5, 1.0, 1.0, 1.0], font_size=8)

# 3 ------------------------------------------------------------------------- experiments
doc.heading(1, "Experimenty", need=6 * cm)
doc.heading(2, "Prostredie, model a postup tréningu")
for paragraph in C.ENVIRONMENT:
    doc.p(paragraph.format(python=platform.python_version()))

doc.heading(2, "Nastavenia experimentov")
doc.p("Každý experiment je opísaný slovníkom nastavení, ktorý sa spolu s logmi ukladá do súboru config.json:")
doc.bullets(C.PARAMETERS)
total_minutes = summary["čas (min)"].astype(float).sum()
doc.p(f"Základom je experiment exp_000. Každý z experimentov exp_001 až exp_013 mení oproti nemu práve jedno "
      f"nastavenie, aby sa dal rozdiel vo výsledku pripísať konkrétnemu parametru. Experiment exp_014 spája "
      f"najlepšie hodnoty jednotlivých parametrov a exp_015 je základný model bez batch normalization. "
      f"Spolu sme natrénovali {len(summary)} konfigurácií, celkový čas tréningov bol {num(total_minutes / 60, 1)} hodiny.")
settings_table(doc, list(summary.index), "Nastavenia všetkých experimentov", batch_norm=True)

CURVE_WIDTH = CONTENT_WIDTH * 0.77
for section in C.SECTIONS:
    doc.heading(2, section["title"], need=4.5 * cm)
    for paragraph in section.get("intro", []):
        doc.p(paragraph)
    keys = [k for k in section["experiments"] if k in summary.index]
    for key in keys:
        doc.figure(f"{FIGS}/{key}_curves.png", f"Chybová funkcia a MCC experimentu {key} ({summary.loc[key, 'zmena']})",
                   width=CURVE_WIDTH)
        doc.p(" ".join(filter(None, [result_sentences(key), C.EXPERIMENT_NOTES.get(key, "")])))
    shown = section.get("compare") in C.SHOWN_COMPARISONS
    if shown:
        doc.figure(f"{FIGS}/{section['compare']}", section["compare_caption"], width=CURVE_WIDTH)
    for paragraph in section.get("conclusion", []):
        doc.p(paragraph)

doc.heading(2, "Porovnanie experimentov na validačných dátach", need=9 * cm)
for paragraph in C.COMPARISON_INTRO:
    doc.p(paragraph)
rows = []
for key, row in summary.iterrows():
    rows.append([key, row["zmena"], int(row["najlepšia epocha"]), num(row["val_loss"]), num(row["val_mcc"]),
                 num(row["train_mcc"]), num(row["max val_mcc"]), num(row["parametre (mil.)"], 1), num(row["čas (min)"], 1)])
doc.table(["Experiment", "Zmena oproti exp_000", "Najlepšia<br/>epocha", "val_loss", "val_mcc", "train_<br/>mcc", "max<br/>val_mcc",
           "Parametre<br/>(mil.)", "Čas<br/>(min)"], rows, "Výsledky všetkých experimentov (hodnoty v epoche najlepšieho modelu)",
          col_widths=[2.0, 3.4, 1.7, 1.5, 1.5, 1.3, 1.5, 1.8, 1.1], font_size=8, highlight_rows=[list(summary.index).index(best_key)])
doc.figure(f"{FIGS}/compare_all.png", "Validačné MCC najlepšieho modelu každého experimentu", width=CONTENT_WIDTH * 0.6)
for paragraph in C.COMPARISON_CONCLUSION:
    doc.p(paragraph)

# 4 ------------------------------------------------------------------------- model choice
best = summary.loc[best_key]
best_history = histories[best_key]
best_epoch = int(best["najlepšia epocha"])
doc.heading(1, "Výber modelu", need=6 * cm)
doc.heading(2, "Prečo práve tento model")
doc.p(f"Vybrali sme model z experimentu {os.path.basename(best_dir)} ({best['zmena']}). Kritériom výberu bolo "
      f"validačné MCC modelu, ktorý ModelCheckpoint uložil ako najlepší (epocha s najnižšou validačnou chybou). "
      f"Tento experiment dosiahol hodnotu {num(best['val_mcc'])}, čo je najviac zo všetkých {len(summary)} experimentov.")
for paragraph in C.CHOICE_REASONS:
    doc.p(paragraph)
doc.heading(2, "Chybová funkcia a metrika vybraného modelu", need=9 * cm)
doc.figure(f"{FIGS}/{best_key}_curves.png", f"Chybová funkcia a metrika MCC vybraného modelu ({best_key})", width=CONTENT_WIDTH * 0.82)
for paragraph in C.CHOICE_CURVES:
    doc.p(paragraph)

# 5 ------------------------------------------------------------------------- results
doc.heading(1, "Výsledky vybraného modelu", need=6 * cm)
doc.heading(2, "Najlepšia epocha a hodnota sledovanej metriky")
doc.p(f"Sledovanou veličinou pri ukladaní modelu bola validačná chyba val_loss. Najlepší model sme získali "
      f"v {best_epoch}. epoche z {len(best_history)} s hodnotou val_loss = {num(best['val_loss'])}. "
      f"V tej istej epoche bolo validačné MCC {num(best['val_mcc'])} a trénovacie MCC {num(best['train_mcc'])}.")
window = best_history.loc[max(1, best_epoch - 2):min(len(best_history), best_epoch + 2)]
doc.table(["Epocha", "loss", "val_loss", "mcc", "val_mcc"],
          [[int(e)] + [num(r[c]) for c in ("loss", "val_loss", "mcc", "val_mcc")] for e, r in window.iterrows()],
          f"Priebeh tréningu vybraného modelu v okolí najlepšej epochy ({best_epoch})",
          col_widths=[1, 1, 1, 1, 1], highlight_rows=[list(window.index).index(best_epoch)])

doc.heading(2, "Predikcia testovacieho datasetu")
doc.p(f"Testovací dataset ({test_metrics['test_images']} obrázkov) sme odpredikovali triedou DatasetPredictor, ktorá načíta model best.keras vybraného experimentu. Je odvodená od triedy Predictor zo zadania a mení jedinú vec, načítanie obrázkov: pôvodná trieda berie názvy kategórií z os.listdir, ktorého poradie nemusí byť abecedné, kým tréning ich radí abecedne. Výsledná kategória je tá s najvyššou pravdepodobnosťou "
      f"(funkcia argmax). Výsledky sú uložené v tabuľke predictions.csv v zložke logov vybraného experimentu "
      f"({best_dir}/predictions.csv).", "left")
sample = predictions.groupby("true label").head(1)
probability_columns = [f"{c} probability" for c in classes]
doc.table(["file", "true label", "prediction label"] + classes,
          [[r["file"], r["true label"], r["prediction label"]] + [num(r[c], 2) for c in probability_columns] for _, r in sample.iterrows()],
          "Ukážka tabuľky predictions.csv (jeden obrázok z každej kategórie, stĺpce kategórií sú pravdepodobnosti)",
          col_widths=[2.6, 1.3, 1.5] + [0.9] * len(classes), font_size=7.5)
headline = (f"Na testovacom datasete dosiahol vybraný model MCC = {num(test_metrics['mcc'])} a accuracy "
            f"{num(test_metrics['accuracy'])}.")
for index, paragraph in enumerate(C.TEST_NOTES):
    doc.p(f"{headline} {paragraph}" if index == 0 else paragraph)
doc.table(["Kategória", "precision", "recall", "f1-score", "počet obrázkov"],
          [[index, num(r["precision"]), num(r["recall"]), num(r["f1-score"]), int(r["support"])] for index, r in report.iterrows()],
          "Presnosť (precision) a úplnosť (recall) podľa kategórií na testovacom datasete", col_widths=[2, 1.3, 1.3, 1.3, 1.6])

doc.heading(2, "Confusion matrix pre testovací dataset", need=2.5 * cm)
doc.p("Confusion matrix sme vykreslili z tabuľky predictions.csv z predošlého bodu. V riadkoch je skutočná kategória, v stĺpcoch predikovaná. Ľavá matica obsahuje počty obrázkov, pravá podiel v rámci skutočnej "
      "kategórie (riadok dáva spolu 100 %). Hodnoty na diagonále sú správne klasifikované obrázky, v pravej matici "
      "zodpovedajú úplnosti (recall) kategórie.")
doc.figure(f"{FIGS}/confusion_matrix.png", f"Confusion matrix pre testovací dataset, vybraný model {best_key}", width=CONTENT_WIDTH * 0.84)
for paragraph in C.CONFUSION_NOTES:
    doc.p(paragraph)

doc.heading(1, "Záver")
for paragraph in C.CONCLUSION:
    doc.p(paragraph)

doc.build()
