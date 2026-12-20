"""Rebuilds main.ipynb: keeps the provided cells (everything above "# Dataset")
byte-for-byte from tools/main.original.ipynb and replaces the cells from the
"# Dataset" heading down.

Usage:
    python tools/build_notebook.py                 -> writes main.ipynb
    python tools/build_notebook.py --smoke OUT     -> writes a 1-epoch, 3-experiment copy to OUT
"""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORIGINAL = ROOT / "tools" / "main.original.ipynb"

cells = []


def md(text):
    cells.append(("markdown", text.strip("\n")))


def results_md(text):
    """Markdown with conclusions from the real run; left out of smoke builds."""
    cells.append(("results", text.strip("\n")))


def code(text):
    cells.append(("code", text.strip("\n")))


# --------------------------------------------------------------------------- Dataset
md("""
# Dataset

Zvolený dataset: rakovina kože (https://www.kaggle.com/datasets/farjanakabirsamanta/skin-cancer-dataset). Ide o dataset HAM10000, dermatoskopické snímky pigmentových kožných lézií v rozlíšení 600x450 px, zaradené do 7 diagnostických kategórií.

Stiahnutý a rozbalený dataset je uložený v zložke `dataset_raw`. Obsahuje súbor `HAM10000_metadata.csv` (diagnóza `dx` a identifikátor lézie `lesion_id` pre každý obrázok) a jednu spoločnú zložku so všetkými obrázkami. Obrázky preto treba najprv roztriediť do zložiek podľa kategórie.
""")

code("""
import time

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.util import tensor_util

RAW_DIR = "dataset_raw"   # rozbalený dataset z Kaggle
SOURCE_DIR = "dataset"    # obrázky roztriedené do zložiek podľa kategórie
DATA_DIR = "data_split"   # rozdelenie na train / valid / test
FIG_DIR = "figures"       # grafy použité v dokumentácii
SEED = 42

CLASS_LABELS = {
    "akiec": "aktinická keratóza / Bowenova choroba",
    "bcc": "bazocelulárny karcinóm",
    "bkl": "benígna keratóza",
    "df": "dermatofibróm",
    "mel": "melanóm",
    "nv": "melanocytový névus",
    "vasc": "cievna lézia",
}

os.makedirs(FIG_DIR, exist_ok=True)

# jednotný vzhľad grafov
TRAIN_COLOR, VALID_COLOR = "#257de0", "#f47230"
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT_COLOR, MUTED_COLOR, GRID_COLOR = "#191919", "#666666", "#e3e3e3"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
    "font.size": 10, "text.color": TEXT_COLOR, "axes.labelcolor": MUTED_COLOR, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": GRID_COLOR,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID_COLOR, "grid.linewidth": 0.8, "xtick.color": MUTED_COLOR, "ytick.color": MUTED_COLOR,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False,
})
""")

code("""
metadata_path = glob.glob(os.path.join(RAW_DIR, "**", "HAM10000_metadata.csv"), recursive=True)[0]
metadata = pd.read_csv(metadata_path)

image_paths = {Path(p).stem: p for p in glob.glob(os.path.join(RAW_DIR, "**", "ISIC_*.jpg"), recursive=True)}
metadata = metadata[metadata["image_id"].isin(image_paths)]

overview = pd.DataFrame({
    "kategória": pd.Series(CLASS_LABELS),
    "počet obrázkov": metadata["dx"].value_counts(),
    "počet lézií": metadata.groupby("dx")["lesion_id"].nunique(),
})
overview.loc["spolu"] = ["", overview["počet obrázkov"].sum(), overview["počet lézií"].sum()]
overview
""")

md("""
Pôvodný dataset má dve vlastnosti, ktoré treba pred tréningom ošetriť:

1. Viac snímok tej istej lézie. Počet obrázkov je vyšší ako počet lézií. Keby sa snímky tej istej lézie dostali do trénovacej aj testovacej zložky, testovacie výsledky by boli nadhodnotené. Z každej lézie preto ponechávame iba jeden obrázok.
2. Silná nevyváženosť. Kategória `nv` tvorí približne dve tretiny datasetu. Z tejto kategórie náhodne vyberáme iba toľko obrázkov, koľko má druhá najväčšia kategória. Dataset ostáva nevyvážený (malé kategórie `df` a `vasc`), preto ako metriku používame MCC namiesto accuracy.
""")

code("""
unique_lesions = metadata.sort_values("image_id").drop_duplicates("lesion_id")
lesion_counts = unique_lesions["dx"].value_counts()
cap = int(lesion_counts.iloc[1])  # veľkosť druhej najväčšej kategórie

selected = pd.concat([
    group.sample(n=min(len(group), cap), random_state=SEED)
    for _, group in unique_lesions.groupby("dx")
])
print(f"Limit na kategóriu: {cap} obrázkov, vybraných spolu: {len(selected)}")

if not os.path.isdir(SOURCE_DIR):
    for row in tqdm(selected.itertuples(), total=len(selected), desc="Triedenie do zložiek"):
        dest_dir = Path(SOURCE_DIR) / row.dx
        dest_dir.mkdir(parents=True, exist_ok=True)
__COPY_LINE__
""")

code("""
if not os.path.isdir(DATA_DIR):
    create_stratified_split(
        source_dir=SOURCE_DIR,
        output_dir=DATA_DIR,
        data_extension=".jpg",
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=SEED,
    )
""")

code("""
class_names = sorted(d for d in os.listdir(os.path.join(DATA_DIR, "train")) if os.path.isdir(os.path.join(DATA_DIR, "train", d)))

split_counts = pd.DataFrame({
    split: {c: len(glob.glob(os.path.join(DATA_DIR, split, c, "*.jpg"))) for c in class_names}
    for split in ["train", "valid", "test"]
})
split_counts["spolu"] = split_counts.sum(axis=1)
split_counts.insert(0, "pôvodný dataset", metadata["dx"].value_counts())
split_counts.loc["spolu"] = split_counts.sum()
split_counts.to_csv(os.path.join(FIG_DIR, "dataset_split.csv"))
split_counts
""")

code("""
fig, ax = plt.subplots(figsize=(7.5, 3.4))
left = np.zeros(len(class_names))
for split, color in zip(["train", "valid", "test"], SERIES_COLORS):
    values = split_counts.loc[class_names, split].to_numpy()
    ax.barh(class_names, values, left=left, height=0.6, color=color, edgecolor="white", linewidth=1.5, label=split)
    left += values
for y, total in enumerate(left):
    ax.text(total + left.max() * 0.012, y, f"{int(total)}", va="center", fontsize=9)
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set_xlabel("počet obrázkov")
ax.set_title("Počet obrázkov v kategóriách a ich rozdelenie na subsety", pad=24)
ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0, handlelength=1.2)
fig.savefig(os.path.join(FIG_DIR, "dataset_distribution.png"))
plt.show()
""")

code("""
fig, axes = plt.subplots(1, len(class_names), figsize=(12, 2.2))
for ax, category in zip(axes, class_names):
    sample = sorted(glob.glob(os.path.join(DATA_DIR, "train", category, "*.jpg")))[0]
    ax.imshow(pil_image.open(sample))
    ax.set_title(category, loc="center")
    ax.axis("off")
fig.savefig(os.path.join(FIG_DIR, "dataset_samples.png"))
plt.show()
""")

# --------------------------------------------------------------------------- Experimentovanie
md("""
# Experimentovanie

Základom je experiment `exp_000` so vstupom 128x128x3. Každý ďalší experiment mení oproti základnému práve jedno nastavenie, aby sa dal vplyv zmeny priamo pripísať danému parametru. Experiment `exp_014` kombinuje najlepšie hodnoty jednotlivých parametrov a `exp_015` je základný model bez batch normalization.

Poznámka k modelu: funkcia `load_model` vkladá batch normalization za každú konvolučnú vrstvu. Jej vplyv overujeme samostatne v experimente `exp_015`. Model sa kompiluje bez metriky, preto je v logoch okrem chybovej funkcie (`loss`) iba metrika MCC, ktorú po každej epoche dopočítava `MCCLogger`.
""")

code("""
data_dir = DATA_DIR
data_extension = '.jpg'
log_dir_root = '__LOG_DIR__'

os.makedirs(log_dir_root, exist_ok=True)
""")

code("""
train_data_dir, nb_train_samples, validation_data_dir, nb_validation_samples, class_num = load_split(data_dir)

# počet kategórií počítame iba zo zložiek (macOS vie do zložky pridať skrytý súbor .DS_Store)
class_num = len(class_names)
print(f"trénovacie obrázky: {nb_train_samples}, validačné obrázky: {nb_validation_samples}, kategórie: {class_num}")
""")

code("""
base_settings = {
    "img_size": [128, 128, 3],
    "conv_num": 3,
    "filter_num": 32,
    "filter_size": [3, 3],
    "pooling_size": [2, 2],
    "conv_activation": "relu",
    "dense_activation": "relu",
    "loss": "categorical_crossentropy",
    "dropout": 0.2,
    "optimizer": "adam",
    "batch_size": 16,
    "is_max_pooling": True,
    "epochs": __EPOCHS__,
}

# názov experimentu: (popis zmeny, nastavenia zmenené oproti základnému modelu)
variations = __VARIATIONS__

descriptions = {name: description for name, (description, _) in variations.items()}
experiments = {name: {**base_settings, **changes} for name, (_, changes) in variations.items()}

pd.DataFrame(experiments).T.drop(columns=["loss", "optimizer", "pooling_size", "dense_activation"])
""")

code("""
def finished_runs(log_dir_root):
    \"\"\"Vráti {názov experimentu: zložka s logmi} pre dokončené tréningy.\"\"\"
    runs = {}
    for time_file in sorted(glob.glob(os.path.join(log_dir_root, "exp_*", "time.json"))):
        exp_dir = os.path.dirname(time_file)
        runs[os.path.basename(exp_dir)[:7]] = exp_dir
    return runs


def train_experiments(experiments):
    for exp_key, exp_settings in experiments.items():
        if exp_key in finished_runs(log_dir_root):
            print(f"{exp_key}: tréning je už dokončený, preskakujem")
            continue

        exp_name = exp_key + '_' + datetime.now().strftime('%Y%m%d-%H%M%S')
        print(f"\\n===== {exp_name}: {descriptions[exp_key]} =====")

        keras.utils.set_random_seed(SEED)
        start = time.time()
        run_experiment(
            exp_name,
            dict(exp_settings),
            log_dir_root,
            train_data_dir,
            validation_data_dir,
            class_num,
        )
        with open(os.path.join(log_dir_root, exp_name, "time.json"), "w", encoding="utf-8") as f:
            json.dump({"train_seconds": round(time.time() - start, 1)}, f)
        keras.backend.clear_session()
""")

code("""
train_experiments(experiments)
""")

md("""
## Vyhodnotenie experimentov

Hodnoty `loss` a `mcc` čítame z TensorBoard logov, ktoré počas tréningu zapísal `run_experiment`. Najlepší model každého experimentu je ten, ktorý uložil `ModelCheckpoint`, teda model z epochy s najnižšou validačnou chybou (`val_loss`). Epochy číslujeme od 1.
""")

code("""
def read_history(exp_dir):
    \"\"\"Načíta priebeh tréningu z TensorBoard logov do tabuľky (riadok = epocha).\"\"\"
    columns = {}
    for subset, prefix in (("train", ""), ("validation", "val_")):
        accumulator = EventAccumulator(os.path.join(exp_dir, subset), size_guidance={"tensors": 0})
        accumulator.Reload()
        for tag in ("epoch_loss", "epoch_mcc"):
            columns[prefix + tag.replace("epoch_", "")] = {
                event.step + 1: float(tensor_util.make_ndarray(event.tensor_proto))
                for event in accumulator.Tensors(tag)
            }
    history = pd.DataFrame(columns)
    history.index.name = "epocha"
    return history


def summarize(runs):
    rows = {}
    for exp_key, exp_dir in runs.items():
        with open(os.path.join(exp_dir, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
        with open(os.path.join(exp_dir, "time.json"), encoding="utf-8") as f:
            train_seconds = json.load(f)["train_seconds"]

        history = histories[exp_key]
        best_epoch = history["val_loss"].idxmin()
        model = load_model({**config, **{k: tuple(config[k]) for k in ("img_size", "filter_size", "pooling_size")}}, class_num)
        rows[exp_key] = {
            "zmena": descriptions.get(exp_key, ""),
            "img_size": config["img_size"][0],
            "conv_num": config["conv_num"],
            "filter_num": config["filter_num"],
            "filter_size": config["filter_size"][0],
            "dropout": config["dropout"],
            "activation": config["conv_activation"],
            "pooling": "max" if config["is_max_pooling"] else "avg",
            "parametre (mil.)": round(model.count_params() / 1e6, 1),
            "čas (min)": round(train_seconds / 60, 1),
            "najlepšia epocha": best_epoch,
            "val_loss": round(history.loc[best_epoch, "val_loss"], 4),
            "val_mcc": round(history.loc[best_epoch, "val_mcc"], 4),
            "train_mcc": round(history.loc[best_epoch, "mcc"], 4),
            "max val_mcc": round(history["val_mcc"].max(), 4),
        }
        keras.backend.clear_session()
    return pd.DataFrame(rows).T


def load_results():
    global histories
    runs = finished_runs(log_dir_root)
    histories = {exp_key: read_history(exp_dir) for exp_key, exp_dir in runs.items()}
    for exp_key, exp_dir in runs.items():
        histories[exp_key].to_csv(os.path.join(exp_dir, "history.csv"))
    summary = summarize(runs)
    summary.to_csv(os.path.join(log_dir_root, "experiments_summary.csv"))
    return runs, summary


runs, summary = load_results()
summary
""")

code("""
def end_labels(fig, ax, labels):
    \"\"\"Popíše konce čiar; popisy posunie tak, aby sa neprekrývali.\"\"\"
    fig.canvas.draw()
    x = ax.get_xlim()[1]
    min_gap = 11 * fig.dpi / 72  # výška riadku textu v pixeloch
    previous = None
    for value, text in sorted(labels):
        pixel_y = ax.transData.transform((x, value))[1]
        target = pixel_y if previous is None else max(pixel_y, previous + min_gap)
        previous = target
        ax.annotate(text, (x, value), xytext=(6, (target - pixel_y) * 72 / fig.dpi), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT_COLOR, annotation_clip=False)


def plot_experiment(exp_key):
    \"\"\"Krivky chybovej funkcie a MCC počas tréningu jedného experimentu.\"\"\"
    history = histories[exp_key]
    best_epoch = history["val_loss"].idxmin()
    last = history.index[-1]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, metric, title in zip(axes, ["loss", "mcc"], ["Chybová funkcia (loss)", "Metrika MCC"]):
        ax.plot(history.index, history[metric], color=TRAIN_COLOR, label="trénovacia")
        ax.plot(history.index, history["val_" + metric], color=VALID_COLOR, label="validačná")
        ax.axvline(best_epoch, color=MUTED_COLOR, linewidth=1.5, linestyle=(0, (6, 4)),
                   label=f"najlepší model (epocha {best_epoch})")
        ax.scatter([best_epoch], [history.loc[best_epoch, "val_" + metric]], s=45, color=VALID_COLOR,
                   edgecolor="white", linewidth=2, zorder=3)
        ax.set_title(f"{exp_key}: {title}")
        ax.set_xlabel("epocha")
        ax.set_xlim(1, last)
        ax.set_xticks([1] + list(range(5, last + 1, 5)))
        ax.margins(y=0.12)
    if history[["loss", "val_loss"]].max().max() > 8 * history[["loss", "val_loss"]].min().min():
        axes[0].set_yscale("log")
        axes[0].set_ylabel("logaritmická mierka")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.3)
    for ax, metric in zip(axes, ["loss", "mcc"]):
        end_labels(fig, ax, [(history[metric].iloc[-1], f"{history[metric].iloc[-1]:.3f}"),
                             (history["val_" + metric].iloc[-1], f"{history['val_' + metric].iloc[-1]:.3f}")])
    fig.savefig(os.path.join(FIG_DIR, f"{exp_key}_curves.png"))
    plt.show()


for exp_key in runs:
    plot_experiment(exp_key)
""")

md("""
## Porovnanie experimentov

Experimenty porovnávame na validačných dátach, pretože na nich sieť nebola trénovaná. V každom grafe je základný model `exp_000` a experimenty, ktoré menia jeden parameter.
""")

code("""
def plot_group(title, exp_keys, file_name):
    \"\"\"Porovnanie validačných kriviek niekoľkých experimentov.\"\"\"
    exp_keys = [k for k in exp_keys if k in histories]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    panels = [("val_mcc", "validačné MCC"), ("val_loss", "validačná chyba (loss)")]
    for ax, (metric, metric_title) in zip(axes, panels):
        for exp_key, color in zip(exp_keys, SERIES_COLORS):
            history = histories[exp_key]
            ax.plot(history.index, history[metric], color=color, label=f"{exp_key} ({descriptions[exp_key]})")
        ax.set_title(f"{title}: {metric_title}")
        ax.set_xlabel("epocha")
        last = max(len(histories[k]) for k in exp_keys)
        ax.set_xlim(1, last)
        ax.set_xticks([1] + list(range(5, last + 1, 5)))
        ax.margins(y=0.12)
        values = pd.concat([histories[k][metric] for k in exp_keys])
        if metric == "val_loss" and values.max() > 8 * values.min():
            ax.set_yscale("log")
            ax.set_ylabel("logaritmická mierka")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncols=len(exp_keys), bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.3)
    for ax, (metric, _) in zip(axes, panels):
        end_labels(fig, ax, [(histories[k][metric].iloc[-1], k) for k in exp_keys])
    fig.savefig(os.path.join(FIG_DIR, file_name))
    plt.show()


groups = __GROUPS__

for parameter, (title, exp_keys) in groups.items():
    plot_group(title, exp_keys, f"compare_{parameter}.png")
""")

md("""
## Kombinovaný experiment

Pre každý skúmaný parameter vyberieme hodnotu, ktorá dosiahla najvyššie validačné MCC (v epoche najlepšieho modelu). Zmeny, ktoré základný model zlepšili, spojíme do jedného experimentu. Pridávame ich od najväčšieho zlepšenia. Zmenu, s ktorou by odhadovaný čas tréningu (súčin pomerov časov jednotlivých zmien) presiahol stanovený limit, vynecháme.
""")

code("""
TIME_LIMIT_MIN = 35  # časový limit na tréning kombinovaného experimentu

base_mcc = float(summary.loc["exp_000", "val_mcc"])
base_time = float(summary.loc["exp_000", "čas (min)"])

candidates = []
for parameter, (title, exp_keys) in groups.items():
    best_key = summary.loc[[k for k in exp_keys if k in summary.index], "val_mcc"].astype(float).idxmax()
    print(f"{title}: najlepší je {best_key} ({descriptions[best_key]}), val_mcc = {summary.loc[best_key, 'val_mcc']}")
    if best_key != "exp_000":
        candidates.append({
            "exp": best_key,
            "gain": float(summary.loc[best_key, "val_mcc"]) - base_mcc,
            "time_ratio": float(summary.loc[best_key, "čas (min)"]) / base_time,
        })

combined_changes = {}
estimated_time = base_time
print()
for candidate in sorted(candidates, key=lambda c: c["gain"], reverse=True):
    if estimated_time * candidate["time_ratio"] <= TIME_LIMIT_MIN:
        estimated_time *= candidate["time_ratio"]
        combined_changes.update(variations[candidate["exp"]][1])
        print(f"pridané: {descriptions[candidate['exp']]} (zlepšenie val_mcc o {candidate['gain']:.4f})")
    else:
        print(f"vynechané pre časový limit: {descriptions[candidate['exp']]} (zlepšenie val_mcc o {candidate['gain']:.4f})")

combined_key = "__COMBINED_KEY__"
descriptions[combined_key] = "kombinácia najlepších hodnôt"
variations[combined_key] = (descriptions[combined_key], combined_changes)
experiments[combined_key] = {**base_settings, **combined_changes}
print(f"\\n{combined_key}: zmeny oproti základnému modelu: {combined_changes or 'žiadne'}, odhad času {estimated_time:.0f} min")
""")

code("""
if combined_changes and combined_changes not in [changes for name, (_, changes) in variations.items() if name != combined_key]:
    train_experiments({combined_key: experiments[combined_key]})
    runs, summary = load_results()
    plot_experiment(combined_key)
else:
    print("Kombinácia je zhodná s už natrénovaným experimentom, nový tréning nie je potrebný.")
    del experiments[combined_key], variations[combined_key], descriptions[combined_key]
""")

md("""
## Experiment bez batch normalization

Funkcia `load_model` zo zadania vkladá batch normalization za každú konvolučnú vrstvu a nemá nastavenie, ktorým by sa dala vypnúť. Aby sme vedeli posúdiť jej vplyv, natrénujeme základný model ešte raz bez nej.

Pôvodnú funkciu nemeníme. Funkcia `run_experiment` však volá `load_model` podľa mena, preto pod rovnakým menom definujeme obal. Pri bežnom nastavení zavolá pôvodnú funkciu a iba pri nastavení `batch_normalization: False` postaví rovnaký model bez vrstiev `BatchNormalization`. Ostatné vrstvy, inicializácia váh a kompilácia sú zhodné s pôvodnou funkciou.

Experiment `exp_015` trénujeme až po kombinovanom experimente, takže do výberu kombinácie nevstupuje.
""")

code("""
if "provided_load_model" not in globals():
    provided_load_model = load_model  # funkcia zo zadania


def load_model(experiment, output_class_n=1):
    \"\"\"Obal funkcie load_model zo zadania; s batch_normalization=False postaví model bez batch normalization.\"\"\"
    if experiment.get("batch_normalization", True):
        return provided_load_model(experiment, output_class_n)

    pooling = layers.MaxPooling2D if experiment["is_max_pooling"] else layers.AvgPool2D
    inputs = layers.Input(experiment["img_size"])
    x = inputs
    for i in range(experiment["conv_num"]):
        x = layers.Conv2D(
            experiment["filter_num"] * (2 ** i),
            experiment["filter_size"],
            activation=experiment["conv_activation"],
            kernel_initializer='he_uniform',
            padding="same",
        )(x)
        x = pooling(experiment["pooling_size"])(x)
        x = layers.Dropout(experiment["dropout"])(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128 * output_class_n, activation=experiment["dense_activation"], kernel_initializer='he_uniform')(x)
    x = layers.Dropout(experiment["dropout"])(x)
    x = layers.Dense(output_class_n)(x)
    outputs = layers.Activation('softmax')(x)

    model = keras.Model(inputs=[inputs], outputs=[outputs])
    model.compile(
        loss=experiment["loss"],
        optimizer=experiment["optimizer"],
    )

    return model
""")

code("""
no_bn_key = "__NO_BN_KEY__"
descriptions[no_bn_key] = "bez batch normalization"
variations[no_bn_key] = (descriptions[no_bn_key], {"batch_normalization": False})
experiments[no_bn_key] = {**base_settings, **variations[no_bn_key][1]}

train_experiments({no_bn_key: experiments[no_bn_key]})
runs, summary = load_results()
plot_experiment(no_bn_key)
plot_group("Batch normalization", ["exp_000", no_bn_key], "compare_batch_normalization.png")
""")

code("""
summary
""")

code("""
ranking = summary["val_mcc"].astype(float)
best_exp_key = ranking.idxmax()

fig, ax = plt.subplots(figsize=(8, 0.34 * len(ranking) + 1))
colors = ["#0e3d7e" if k == best_exp_key else "#6aabf1" for k in ranking.index]
ax.barh([f"{k}  {descriptions[k]}" for k in ranking.index], ranking, height=0.62, color=colors)
for y, value in enumerate(ranking):
    ax.text(max(value, 0) + ranking.max() * 0.012, y, f"{value:.3f}", va="center", fontsize=9)
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set_xlim(min(0, ranking.min()), ranking.max() * 1.12)
ax.set_xlabel("validačné MCC najlepšieho modelu (epocha s najnižšou val_loss)")
ax.set_title("Porovnanie všetkých experimentov")
fig.savefig(os.path.join(FIG_DIR, "compare_all.png"))
plt.show()
""")

results_md("""
### Zhrnutie experimentov

Hodnoty platia pre tréningy z 19. 12. 2026, ktorých logy sú v zložke `logs`.

- Veľkosť vstupu: menší vstup 64x64 (`exp_001`) dal najvyššie validačné MCC zo všetkých experimentov (0,555) a tréning trval 5,5 min namiesto 14,2 min. Väčší vstup 192x192 (`exp_002`) bol 2,5-krát pomalší a výsledok nezlepšil (0,428). Väčší obrázok zväčšuje plne prepojenú vrstvu za vrstvou Flatten (66,2 mil. parametrov oproti 29,5 mil.) a taký model mal po 20 epochách vyššiu trénovaciu chybu.
- Počet konvolučných blokov: 2 aj 4 bloky dosiahli validačné MCC 0,501 (základný model 0,455), rozdiel je v rozsahu kolísania. Štyri bloky majú nižšiu validačnú chybu (1,090) a polovicu parametrov.
- Počet filtrov: 16 filtrov dalo podobný výsledok ako 32 za menej ako polovicu času (0,478), 64 filtrov bolo pomalších a výsledok nezlepšilo (0,423).
- Veľkosť filtra: filter 5x5 priniesol malé zlepšenie (0,479) za 1,4-násobok času.
- Dropout: validačné MCC je 0,498 pri 0,1, 0,455 pri 0,2 a 0,395 pri 0,4. Dropout 0,4 výsledok zhoršil, pravdepodobne preto, že modely nie sú pretrénované.
- Aktivačná funkcia: relu, elu a selu sú podobné (0,455, 0,473, 0,478), relu má najnižšiu validačnú chybu. Funkcia tanh je najhoršia (0,331).
- Pooling: max a average pooling sú takmer rovnaké (0,455 a 0,463).
- Kombinácia najlepších hodnôt (`exp_014`) základný model neprekonala (0,449). Z jedného tréningu sa nedá rozlíšiť, či sa zlepšenia nesčítavajú, alebo či väčšina z nich bola náhodná.
- Batch normalization: základný model bez nej (`exp_015`) dosiahol validačné MCC 0,510 a najnižšiu validačnú chybu zo všetkých experimentov (1,034). Validačná chyba je bez nej nízka už od prvej epochy (1,511 oproti 14,151) a tréning trval 10,0 min namiesto 14,2 min. Rozdiel validačného MCC oproti základnému modelu (0,055) je na hranici kolísania.

Každú konfiguráciu sme trénovali iba raz a validačné MCC sa medzi susednými epochami mení v polovici prípadov o 0,02 až 0,08. Rozdiely menšie ako približne 0,05 preto nepovažujeme za preukázané.
""")

# --------------------------------------------------------------------------- Výber modelu + Predikcia
md("""
# Výber modelu

Vyberáme experiment, ktorého uložený model (epocha s najnižšou validačnou chybou) dosiahol najvyššie validačné MCC.
""")

code("""
exp_name = os.path.basename(runs[best_exp_key])
best_row = summary.loc[best_exp_key]

print(f"Vybraný experiment: {exp_name} ({descriptions[best_exp_key]})")
print(f"Najlepšia epocha: {best_row['najlepšia epocha']}, val_loss = {best_row['val_loss']}, val_mcc = {best_row['val_mcc']}, train_mcc = {best_row['train_mcc']}")
plot_experiment(best_exp_key)
histories[best_exp_key]
""")

md("""
# Predikcia

Pôvodná trieda `Predictor` berie názvy kategórií z `os.listdir`, ktorého poradie nie je na každom systéme abecedné, kým pri tréningu sú kategórie zoradené abecedne. Trieda `DatasetPredictor` preto načítava testovacie obrázky rovnakým spôsobom ako tréning (rovnaké poradie kategórií aj rovnaká zmena veľkosti obrázka). Výstupná tabuľka má rovnaké stĺpce ako pri pôvodnej triede.
""")

code("""
class DatasetPredictor(Predictor):
    def predict_directory(self, input_path: str, output_path: str, data_extension: str = ".jpg"):
        settings = self.experiment_settings
        dataset = keras.utils.image_dataset_from_directory(
            input_path,
            image_size=(settings["img_size"][0], settings["img_size"][1]),
            batch_size=settings["batch_size"],
            label_mode="int",
            shuffle=False,
        )
        categories = dataset.class_names

        true_values = np.concatenate([labels.numpy() for _, labels in dataset])
        probabilities = self.model.predict(dataset.map(lambda x, y: x / 255.0), verbose=0)

        predictions = []
        for file_path, true_value, probs in zip(dataset.file_paths, true_values, probabilities):
            prediction_dict = {
                "file": os.path.basename(file_path),
                "true value": int(true_value),
                "true label": categories[true_value],
                "prediction label": categories[int(np.argmax(probs))],
            }
            for category, prob in zip(categories, probs):
                prediction_dict[f"{category} probability"] = prob
            predictions.append(prediction_dict)

        df = pd.DataFrame(predictions)
        df.to_csv(os.path.join(output_path, "predictions.csv"), index=False)
        return df
""")

code("""
predictor = DatasetPredictor(experiment_name=exp_name, logs_root=log_dir_root)
predictions = predictor.predict_directory(
    input_path=os.path.join(data_dir, "test"),
    output_path=os.path.join(log_dir_root, exp_name),
    data_extension=data_extension,
)
predictions
""")

md("""
## Vyhodnotenie na testovacom datasete

Metriky aj confusion matrix počítame z tabuľky `predictions.csv` uloženej v predošlom kroku.
""")

code("""
predictions = pd.read_csv(os.path.join(log_dir_root, exp_name, "predictions.csv"))
y_true, y_pred = predictions["true label"], predictions["prediction label"]

test_mcc = matthews_corrcoef(y_true, y_pred)
test_accuracy = accuracy_score(y_true, y_pred)
print(f"Testovací dataset: {len(predictions)} obrázkov, MCC = {test_mcc:.4f}, accuracy = {test_accuracy:.4f}")

report = pd.DataFrame(classification_report(y_true, y_pred, labels=class_names, output_dict=True, zero_division=0)).T
report = report.loc[class_names + ["macro avg", "weighted avg"]].round(3)
report["support"] = report["support"].astype(int)
report.to_csv(os.path.join(log_dir_root, exp_name, "test_report.csv"))
with open(os.path.join(log_dir_root, exp_name, "test_metrics.json"), "w", encoding="utf-8") as f:
    json.dump({"test_images": len(predictions), "mcc": round(test_mcc, 4), "accuracy": round(test_accuracy, 4)}, f, indent=4)
report
""")

code("""
matrix = confusion_matrix(y_true, y_pred, labels=class_names)
matrix_share = matrix / matrix.sum(axis=1, keepdims=True)
pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(os.path.join(log_dir_root, exp_name, "confusion_matrix.csv"))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
panels = [(matrix, "Počet obrázkov", "{:d}"), (matrix_share, "Podiel v rámci skutočnej kategórie", "{:.0%}")]
for ax, (values, title, fmt) in zip(axes, panels):
    ax.imshow(values, cmap=BLUES, vmin=0)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            dark = values[i, j] > values.max() * 0.55
            ax.text(j, i, fmt.format(values[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if dark else TEXT_COLOR)
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("predikovaná kategória")
    ax.set_ylabel("skutočná kategória")
    ax.set_title(title)
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
fig.suptitle(f"Confusion matrix pre testovací dataset ({best_exp_key})", x=0.02, ha="left", fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "confusion_matrix.png"))
plt.show()
""")

results_md("""
### Interpretácia confusion matrix

Vybraný model `exp_001` dosiahol na testovacom datasete MCC 0,570 a accuracy 0,660 (validačné MCC 0,555).

- Správne zaradil 277 zo 420 obrázkov. Najlepšie rozpoznáva kategórie `vasc` (12 z 15) a `nv` (84 zo 109), nasledujú `mel` (64 z 92), `bcc` (33 zo 49) a `bkl` (72 zo 109).
- Najviac zámen je medzi pigmentovými léziami `bkl`, `mel` a `nv`: 20 obrázkov `bkl` označil za `mel`, 18 obrázkov `mel` za `bkl` a 13 obrázkov `nv` za `mel`. Tieto lézie si môžu byť na snímke podobné.
- Kategóriu `akiec` častejšie označil za `bcc` (12) ako správne (11). Obe zvyčajne nie sú tmavo pigmentované.
- Kategóriu `df` takmer nerozpoznáva (1 z 11), má iba 51 trénovacích obrázkov. V celom testovacom datasete ju predikoval dvakrát.
- Najzávažnejšou chybou je označenie zhubného nádoru za nezhubnú léziu: z 92 melanómov zaradil model 27 (29 %) do nezhubných kategórií `bkl`, `nv` a `vasc`. Na diagnostiku preto model použiteľný nie je.

Podrobný rozbor je v dokumentácii.
""")

# --------------------------------------------------------------------------- experiment definitions
VARIATIONS_FULL = """{
    "exp_000": ("základný model", {}),
    "exp_001": ("vstup 64x64", {"img_size": [64, 64, 3]}),
    "exp_002": ("vstup 192x192", {"img_size": [192, 192, 3]}),
    "exp_003": ("2 konvolučné bloky", {"conv_num": 2}),
    "exp_004": ("4 konvolučné bloky", {"conv_num": 4}),
    "exp_005": ("16 filtrov", {"filter_num": 16}),
    "exp_006": ("64 filtrov", {"filter_num": 64}),
    "exp_007": ("filter 5x5", {"filter_size": [5, 5]}),
    "exp_008": ("dropout 0.1", {"dropout": 0.1}),
    "exp_009": ("dropout 0.4", {"dropout": 0.4}),
    "exp_010": ("aktivácia elu", {"conv_activation": "elu", "dense_activation": "elu"}),
    "exp_011": ("aktivácia selu", {"conv_activation": "selu", "dense_activation": "selu"}),
    "exp_012": ("aktivácia tanh", {"conv_activation": "tanh", "dense_activation": "tanh"}),
    "exp_013": ("average pooling", {"is_max_pooling": False}),
}"""

GROUPS_FULL = """{
    "img_size": ("Veľkosť vstupu", ["exp_000", "exp_001", "exp_002"]),
    "conv_num": ("Počet konvolučných blokov", ["exp_000", "exp_003", "exp_004"]),
    "filter_num": ("Počet filtrov", ["exp_000", "exp_005", "exp_006"]),
    "filter_size": ("Veľkosť filtra", ["exp_000", "exp_007"]),
    "dropout": ("Dropout", ["exp_000", "exp_008", "exp_009"]),
    "activation": ("Aktivačná funkcia", ["exp_000", "exp_010", "exp_011", "exp_012"]),
    "pooling": ("Pooling", ["exp_000", "exp_013"]),
}"""

VARIATIONS_SMOKE = """{
    "exp_000": ("základný model", {}),
    "exp_001": ("vstup 64x64", {"img_size": [64, 64, 3]}),
    "exp_013": ("average pooling", {"is_max_pooling": False}),
}"""

GROUPS_SMOKE = """{
    "img_size": ("Veľkosť vstupu", ["exp_000", "exp_001"]),
    "pooling": ("Pooling", ["exp_000", "exp_013"]),
}"""

COPY_PLAIN = '        shutil.copy2(image_paths[row.image_id], dest_dir / f"{row.image_id}.jpg")'


def build(smoke, epochs, copy_line=COPY_PLAIN):
    original = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    kept = original["cells"][:9]
    assert "".join(original["cells"][9]["source"]).strip() == "# Dataset"

    replacements = {
        "__LOG_DIR__": "logs_smoke" if smoke else "logs",
        "__EPOCHS__": "2" if smoke else str(epochs),
        "__VARIATIONS__": VARIATIONS_SMOKE if smoke else VARIATIONS_FULL,
        "__GROUPS__": GROUPS_SMOKE if smoke else GROUPS_FULL,
        "__COMBINED_KEY__": "exp_014",
        "__NO_BN_KEY__": "exp_015",
        "__COPY_LINE__": copy_line,
    }
    new_cells = []
    for cell_type, text in cells:
        if cell_type == "results":
            if smoke:
                continue
            cell_type = "markdown"
        for key, value in replacements.items():
            text = text.replace(key, value)
        cell = {"cell_type": cell_type, "metadata": {}, "source": text.splitlines(keepends=True)}
        if cell_type == "code":
            cell.update({"execution_count": None, "outputs": []})
        new_cells.append(cell)

    notebook = copy.deepcopy(original)
    notebook["cells"] = kept + new_cells
    return notebook


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    epochs = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 25
    out = Path(sys.argv[sys.argv.index("--smoke") + 1]) if smoke else ROOT / "main.ipynb"
    out.write_text(json.dumps(build(smoke, epochs), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", out)
