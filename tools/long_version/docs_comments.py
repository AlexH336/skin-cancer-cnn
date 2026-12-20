"""Hand-written text of the documentation. Numbers that come from the logs are
filled in by tools/build_docs.py; anything numeric written here by hand was
checked against logs/experiments_summary.csv and the per-experiment history.csv.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
# Title-page details come from tools/title_page_local.py, which is not in the repository.
try:
    from title_page_local import SCHOOL, FACULTY, SUBJECT, AUTHOR, GROUP, YEAR
except ImportError:
    SCHOOL, FACULTY, SUBJECT = "NÁZOV ŠKOLY", "NÁZOV FAKULTY", "Názov predmetu"
    AUTHOR, GROUP, YEAR = "Meno Priezvisko", "Ročník a skupina", "2026"

CLASS_LABELS = {
    "akiec": "aktinická keratóza / Bowenova choroba",
    "bcc": "bazocelulárny karcinóm",
    "bkl": "benígna keratóza",
    "df": "dermatofibróm",
    "mel": "melanóm",
    "nv": "melanocytový névus",
    "vasc": "cievna lézia",
}

CLASS_NATURE = {
    "akiec": "prekanceróza / karcinóm in situ",
    "bcc": "zhubný nádor",
    "bkl": "nezhubná lézia",
    "df": "nezhubná lézia",
    "mel": "zhubný nádor",
    "nv": "nezhubná lézia (materské znamienko)",
    "vasc": "nezhubná lézia",
}

# počet unikátnych lézií (lesion_id) v HAM10000_metadata.csv, výstup bunky s prehľadom datasetu v notebooku
LESIONS = {"akiec": 228, "bcc": 327, "bkl": 727, "df": 73, "mel": 614, "nv": 5403, "vasc": 98}
LESIONS_TOTAL = 7470

DATASET_INTRO = [
    "Zvolili sme dataset rakovina kože (https://www.kaggle.com/datasets/farjanakabirsamanta/skin-cancer-dataset), "
    "za ktorý sú podľa zadania 3 bonusové body. Ide o dataset HAM10000: {images} dermatoskopických snímok "
    "pigmentových kožných lézií. Všetky obrázky sú farebné (RGB) vo formáte JPG "
    "s rozlíšením 600x450 pixelov.",
    "Dataset po stiahnutí nie je rozdelený ani roztriedený do kategórií. Obsahuje jednu zložku so všetkými "
    "obrázkami a súbor HAM10000_metadata.csv, v ktorom je pre každý obrázok identifikátor lézie (lesion_id), "
    "identifikátor obrázka (image_id), diagnóza (dx), spôsob potvrdenia diagnózy, vek, pohlavie a lokalizácia "
    "lézie. Obrázky sme preto v notebooku najprv roztriedili do zložiek podľa diagnózy.",
    "Dataset obsahuje {images} obrázkov, ale iba {lesions} rôznych lézií, pretože niektoré lézie sú odfotené "
    "viackrát. Po úpravách opísaných nižšie pracujeme s {selected} obrázkami.",
]

DATASET_SELECTION = [
    "Pôvodný dataset je silne nevyvážený: kategória nv tvorí približne dve tretiny všetkých obrázkov. "
    "Pred rozdelením sme preto urobili dve úpravy:",
    "Prvou úpravou je jeden obrázok na léziu. Keby sa dve snímky tej istej lézie dostali jedna do trénovacej a druhá do "
    "testovacej zložky, model by bol testovaný na lézii, ktorú už videl, a výsledky by boli nadhodnotené. "
    "Z každej lézie sme preto ponechali iba jeden obrázok.",
    "Druhou úpravou je obmedzenie najväčšej kategórie. Z kategórie nv sme náhodne (s pevným seedom 42) vybrali {cap} obrázkov, "
    "teda toľko, koľko má druhá najväčšia kategória bkl. Ostatné kategórie sme ponechali celé.",
    "Výsledný dataset má {selected} obrázkov. Je vyváženejší ako pôvodný, ale stále nevyvážený: najmenšia kategória df má desaťkrát a kategória vasc sedemkrát menej obrázkov ako najväčšie. Podľa zadania preto ako metriku používame "
    "MCC (Matthewsov korelačný koeficient) namiesto accuracy. MCC je najviac 1, čo zodpovedá bezchybnej klasifikácii, hodnota 0 zodpovedá náhodnému tipovaniu a záporné hodnoty sú horšie ako náhoda. Na rozdiel od accuracy sa nedá zvýšiť tým, "
    "že model predikuje iba najpočetnejšie kategórie.",
]

ENVIRONMENT = [
    "Experimenty sme spustili v Jupyter notebooku main.ipynb na počítači MacBook Air s procesorom Apple M3 (8 jadier) a 16 GB "
    "pamäte, operačný systém macOS 27.2. Použili sme Python {python}, TensorFlow 2.21.0 a Keras 3.15.1 (verzie zo súboru requirements.txt, ktorý bol súčasťou zadania). Tréning prebiehal na procesore (CPU), bez grafickej karty.",
    "Model vytvára funkcia load_model z notebooku. Tvorí ho conv_num konvolučných blokov, každý v poradí konvolučná vrstva s aktivačnou funkciou, batch normalization, pooling a dropout. Počet filtrov sa v každom ďalšom bloku zdvojnásobuje. Za blokmi "
    "nasleduje vrstva Flatten, plne prepojená vrstva s 896 neurónmi (128 x počet kategórií), dropout a výstupná "
    "vrstva so 7 neurónmi a aktivačnou funkciou softmax. Výstupom je 7 hodnôt od 0 do 1, ktoré dávajú spolu 1. "
    "Funkcia load_model patrí do časti notebooku, ktorá sa nemá meniť, vkladá batch normalization za každú konvolučnú vrstvu a nemá nastavenie, ktorým by sa dala vypnúť. Jej vplyv sme preto overili samostatným experimentom exp_015: v bunke pod sekciou Dataset je obal funkcie load_model, ktorý pri nastavení batch_normalization: False postaví rovnaký model bez vrstiev BatchNormalization. V ostatných 15 konfiguráciách je batch normalization zapnutá.",
    "Tréning riadi funkcia run_experiment. Obrázky sa pri načítaní zmenšia na veľkosť vstupu (bez zachovania pomeru strán) a hodnoty pixelov sa "
    "prevedú do rozsahu 0 až 1. Trénovacie obrázky sa navyše náhodne upravujú (horizontálne preklopenie, posun do 10 %, priblíženie alebo oddialenie do 20 %), aby model videl v každej epoche trochu iné dáta. Po každej epoche sa zapíše "
    "chybová funkcia (loss) a metrika MCC pre trénovaciu a validačnú zložku do TensorBoard logov. Model s najnižšou "
    "validačnou chybou (val_loss) sa ukladá do súboru best.keras.",
    "Trénovacia chyba sa počíta počas tréningu, teda na upravených obrázkoch "
    "a so zapnutým dropoutom, kým trénovacie MCC počíta MCCLogger až po skončení epochy na neupravených obrázkoch "
    "bez dropoutu. Trénovacia chyba je preto pesimistickejšia ako trénovacie MCC. Epochy číslujeme od 1. Pred každým experimentom nastavujeme rovnaký seed (42), aby boli experimenty čo najlepšie porovnateľné. Náhodné rozdiely medzi tréningmi to však neodstraňuje, pretože pri inej architektúre vedie rovnaký seed k iným počiatočným váham.",
]

PARAMETERS = [
    "img_size: veľkosť vstupného obrázka (šírka, výška, počet farebných kanálov). Základ je 128x128x3.",
    "conv_num: počet konvolučných blokov, teda hĺbka konvolučnej časti siete.",
    "filter_num: počet filtrov v prvom konvolučnom bloku; v každom ďalšom bloku je dvojnásobný.",
    "filter_size: veľkosť konvolučného filtra (napr. 3x3 pixely).",
    "pooling_size: veľkosť okna poolingu; vo všetkých experimentoch 2x2.",
    "is_max_pooling: True znamená max pooling (z okna sa berie najvyššia hodnota), False average pooling "
    "(priemer hodnôt). V tabuľkách uvádzame ako stĺpec pooling s hodnotou max alebo avg.",
    "conv_activation, dense_activation: aktivačná funkcia konvolučných vrstiev a plne prepojenej vrstvy. "
    "V experimentoch meníme obe naraz, v tabuľkách ako stĺpec activation.",
    "dropout: podiel neurónov, ktoré sa počas tréningu náhodne vypínajú; obmedzuje pretrénovanie.",
    "optimizer: algoritmus úpravy váh; vo všetkých experimentoch adam.",
    "loss: chybová funkcia; vo všetkých experimentoch categorical_crossentropy.",
    "batch_size: počet obrázkov v jednej dávke; vo všetkých experimentoch 16.",
    "epochs: počet prechodov cez trénovacie dáta.",
    "batch_normalization: iba v experimente exp_015, kde má hodnotu False (model bez batch normalization). "
    "V ostatných experimentoch tento kľúč v súbore config.json nie je a batch normalization je zapnutá.",
]

# ---------------------------------------------------------------------------
# Everything below is written after the results are known.
# Run of 2026-12-19 (logs/exp_000_20261219-135043 ... exp_014_20261219-172138). Every number below was
# copied from logs/experiments_summary.csv, the history.csv files and confusion_matrix.csv of that run.

SECTIONS = [
    {
        "title": "Základný model (exp_000)",
        "intro": [
            "Základný model má vstup 128x128x3 podľa zadania, tri konvolučné bloky s 32, 64 a 128 filtrami veľkosti 3x3, "
            "max pooling, aktivačnú funkciu relu a dropout 0,2. Po troch poolingoch má výstup konvolučnej časti rozmer "
            "16x16x128, teda 32 768 hodnôt, ktoré vstupujú do plne prepojenej vrstvy s 896 neurónmi. Práve toto prepojenie "
            "tvorí takmer všetky parametre modelu (29,5 mil.).",
        ],
        "experiments": ["exp_000"],
        "table_caption": "Nastavenia základného modelu",
    },
    {
        "title": "Veľkosť vstupu (exp_001, exp_002)",
        "conclusion_title": "Vplyv veľkosti vstupu na tréning",
        "intro": [
            "Podľa zadania má aspoň jeden experiment používať inú veľkosť vstupu ako 128x128. Vyskúšali sme menší vstup "
            "64x64 aj väčší vstup 192x192. Veľkosť vstupu mení okrem množstva detailov v obrázku aj veľkosť modelu: výstup "
            "konvolučnej časti má pri vstupe 64x64 rozmer 8x8x128 (8 192 hodnôt), pri 128x128 rozmer 16x16x128 (32 768 "
            "hodnôt) a pri 192x192 rozmer 24x24x128 (73 728 hodnôt). Počet parametrov preto rastie zo 7,4 mil. cez "
            "29,5 mil. na 66,2 mil.",
        ],
        "experiments": ["exp_001", "exp_002"],
        "table_caption": "Nastavenia experimentov s inou veľkosťou vstupu",
        "compare": "compare_img_size.png",
        "compare_caption": "Vplyv veľkosti vstupu na validačné MCC a validačnú chybu",
        "conclusion": [
            "Zmena veľkosti vstupu ovplyvnila najmä rýchlosť tréningu a veľkosť modelu. So vstupom 64x64 trval tréning 5,5 min namiesto 14,2 min, model sa od 2. epochy učil rýchlejšie, dosiahol najnižšiu trénovaciu chybu z trojice (1,054 v poslednej epoche oproti 1,240 pri 128x128 a 1,304 pri 192x192) a jeho uložený model má najvyššie validačné MCC (0,555). Tento vrchol však patrí jedinej epoche, takže z jedného tréningu nevieme povedať, či je menší vstup lepší vo všeobecnosti. So vstupom 192x192 trval tréning 2,5-krát dlhšie, trénovacia chyba bola počas celého tréningu vyššia ako pri základnom modeli a validačné MCC sa nezlepšilo (0,428 oproti 0,455, čo je v rozsahu kolísania).",
            "Pravdepodobným vysvetlením je veľkosť plne prepojenej vrstvy. Väčší obrázok síce obsahuje viac detailov, ale počet váh medzi vrstvou Flatten a plne prepojenou vrstvou rastie s druhou mocninou strany obrázka. Pri 1 955 trénovacích obrázkoch a 20 epochách mal väčší model vyššiu trénovaciu chybu ako menší. Model so vstupom 64x64 zároveň nebol horší, takže jemné detaily z väčšieho obrázka táto jednoduchá architektúra nevyužila.",
        ],
    },
    {
        "title": "Počet konvolučných blokov (exp_003, exp_004)",
        "conclusion_title": "Zhrnutie: počet konvolučných blokov",
        "intro": [
            "Každý konvolučný blok zmenší obrázok poolingom na polovicu a zdvojnásobí počet filtrov. Pri dvoch blokoch má "
            "výstup konvolučnej časti rozmer 32x32x64 (65 536 hodnôt) a model 58,7 mil. parametrov. Pri štyroch blokoch má "
            "výstup rozmer 8x8x256 (16 384 hodnôt) a model 15,1 mil. parametrov, takže hlbšia sieť je tu menšia.",
        ],
        "experiments": ["exp_003", "exp_004"],
        "table_caption": "Nastavenia experimentov s iným počtom konvolučných blokov",
        "compare": "compare_conv_num.png",
        "compare_caption": "Vplyv počtu konvolučných blokov na validačné MCC a validačnú chybu",
        "conclusion": [
            "Oba varianty dosiahli validačné MCC 0,501, o 0,046 viac ako základný model, čo je v rozsahu kolísania. Model so štyrmi blokmi má z trojice najnižšiu validačnú chybu (1,090 oproti 1,142 pri troch a 1,251 pri dvoch blokoch), polovicu parametrov základného modelu a trénuje sa rýchlejšie, pretože hlbšia konvolučná časť zmenšuje plne prepojenú vrstvu.",
        ],
    },
    {
        "title": "Počet filtrov (exp_005, exp_006)",
        "conclusion_title": "Zhrnutie: počet filtrov",
        "intro": [
            "Parameter filter_num určuje počet filtrov v prvom bloku. Pri hodnote 16 majú bloky 16, 32 a 64 filtrov "
            "a model 14,7 mil. parametrov, pri hodnote 64 majú 64, 128 a 256 filtrov a model 59,1 mil. parametrov.",
        ],
        "experiments": ["exp_005", "exp_006"],
        "table_caption": "Nastavenia experimentov s iným počtom filtrov",
        "compare": "compare_filter_num.png",
        "compare_caption": "Vplyv počtu filtrov na validačné MCC a validačnú chybu",
        "conclusion": [
            "Viac filtrov výsledok nezlepšilo, hoci tréning trval dvakrát dlhšie. Menej filtrov dalo porovnateľný výsledok ako základný model za menej ako polovicu času. Je to rovnaký vzor ako pri veľkosti vstupu: väčší model mal po 20 epochách vyššiu trénovaciu chybu ako menší.",
        ],
    },
    {
        "title": "Veľkosť filtra (exp_007)",
        "intro": [
            "Filter 5x5 vidí v jednom kroku väčšie okolie pixela ako filter 3x3, má však takmer trikrát viac váh "
            "(25 oproti 9 na jeden vstupný kanál) a konvolúcia je výpočtovo náročnejšia. Celkový počet parametrov sa takmer "
            "nezmenil (29,6 mil.), pretože konvolučné vrstvy tvoria iba malú časť modelu.",
        ],
        "experiments": ["exp_007"],
        "table_caption": "Nastavenia experimentu s filtrom 5x5",
        "compare": "compare_filter_size.png",
        "compare_caption": "Vplyv veľkosti filtra na validačné MCC a validačnú chybu",
        "conclusion": [
            "Filter 5x5 priniesol malé zlepšenie validačného MCC (0,479 oproti 0,455) za 1,4-násobok času. Rozdiel je "
            "menší ako bežné kolísanie validačného MCC medzi epochami, preto prínos väčšieho filtra nepovažujeme za preukázaný.",
        ],
    },
    {
        "title": "Dropout (exp_008, exp_009)",
        "conclusion_title": "Zhrnutie: dropout",
        "intro": [
            "Dropout sa v modeli používa po každom konvolučnom bloku aj po plne prepojenej vrstve. Základná hodnota je 0,2, "
            "vyskúšali sme nižšiu hodnotu 0,1 a vyššiu hodnotu 0,4.",
        ],
        "experiments": ["exp_008", "exp_009"],
        "table_caption": "Nastavenia experimentov s inou hodnotou dropoutu",
        "compare": "compare_dropout.png",
        "compare_caption": "Vplyv dropoutu na validačné MCC a validačnú chybu",
        "conclusion": [
            "Validačné MCC je 0,498 pri hodnote 0,1, 0,455 pri hodnote 0,2 a 0,395 pri hodnote 0,4. Dropout 0,4 výsledok zhoršil, pravdepodobne preto, že základný model nie je pretrénovaný (trénovacie a validačné MCC sú blízko seba) a silnejšia regularizácia iba spomaľuje učenie. Rozdiel medzi hodnotami 0,1 a 0,2 je v rozsahu kolísania.",
        ],
    },
    {
        "title": "Aktivačná funkcia (exp_010, exp_011, exp_012)",
        "conclusion_title": "Zhrnutie: aktivačná funkcia",
        "intro": [
            "Základný model používa aktivačnú funkciu relu. Podľa zadania sme vyskúšali aj funkcie elu, selu a tanh. "
            "Menili sme naraz aktivačnú funkciu konvolučných vrstiev aj plne prepojenej vrstvy.",
        ],
        "experiments": ["exp_010", "exp_011", "exp_012"],
        "table_caption": "Nastavenia experimentov s inou aktivačnou funkciou",
        "compare": "compare_activation.png",
        "compare_caption": "Vplyv aktivačnej funkcie na validačné MCC a validačnú chybu",
        "conclusion": [
            "Funkcie relu, elu a selu dosiahli podobné validačné MCC (0,455, 0,473 a 0,478), rozdiely sú v rozsahu bežného kolísania medzi epochami. Líšia sa validačnou chybou: relu ju má najnižšiu (1,142), elu 1,209 a selu 1,281 s veľkými výkyvmi. Funkcia tanh je najhoršia (0,331). Nevidíme preto dôvod funkciu relu meniť.",
        ],
    },
    {
        "title": "Typ poolingu (exp_013)",
        "intro": [
            "Max pooling vyberá z okna 2x2 najvyššiu hodnotu, teda najsilnejšiu odozvu filtra. Average pooling počíta "
            "priemer, takže odozvy vyhladzuje.",
        ],
        "experiments": ["exp_013"],
        "table_caption": "Nastavenia experimentu s average poolingom",
        "compare": "compare_pooling.png",
        "compare_caption": "Vplyv typu poolingu na validačné MCC a validačnú chybu",
        "conclusion": [
            "Max pooling a average pooling dali takmer rovnaké validačné MCC (0,455 a 0,463). Average pooling má o niečo "
            "nižšiu validačnú chybu a pokojnejší začiatok tréningu. Preukázateľný rozdiel medzi nimi na týchto dátach "
            "nevidíme.",
        ],
    },
    {
        "title": "Kombinovaný experiment (exp_014)",
        "intro": [
            "Po experimentoch s jednou zmenou sme vyskúšali spojiť najlepšie hodnoty jednotlivých parametrov do jedného modelu. Notebook pre každý "
            "skúmaný parameter vyberie variant s najvyšším validačným MCC a zmeny, ktoré základný model zlepšili, spojí. "
            "Zmeny pridáva od najväčšieho zlepšenia a vynechá tie, s ktorými by odhadovaný čas tréningu presiahol 35 minút. V tomto prípade nevynechal žiadnu.",
            "Zlepšenie oproti základnému modelu priniesol aspoň jeden variant v každej zo siedmich skupín, preto kombinácia "
            "obsahuje všetkých sedem zmien: vstup 64x64, 2 konvolučné bloky, dropout 0,1, filter 5x5, 16 filtrov, "
            "aktivačnú funkciu selu a average pooling.",
        ],
        "experiments": ["exp_014"],
        "table_caption": "Nastavenia kombinovaného experimentu",
        "conclusion": [
            "Kombinácia nesplnila očakávanie: validačné MCC 0,449 je o niečo nižšie ako pri základnom modeli (0,455) a výrazne nižšie ako pri samotnom vstupe 64x64 (0,555). Z jedného tréningu sa nedá rozlíšiť, či sa zlepšenia jednotlivých zmien nesčítavajú, alebo či väčšina z nich bola iba náhodná.",
            "Väčšina zlepšení bola malá (0,008 až 0,046) a mohla byť spôsobená náhodou. Každá zmena bola navyše overená iba na modeli so vstupom 128x128 a tromi blokmi a v inej architektúre môže pôsobiť inak. Nestabilná validačná chyba pripomína experiment exp_011 so selu. Výber zmien bol čisto mechanický (najvyššie validačné MCC v skupine bez ohľadu na veľkosť zlepšenia), preto kombinácia obsahuje aj zmeny, ktorých prínos sme v predošlých častiach nepovažovali za preukázaný. Medzi 2 a 4 blokmi rozhodol rozdiel na štvrtom desatinnom mieste (0,5012 oproti 0,5007).",
        ],
    },
    {
        "title": "Batch normalization (exp_015)",
        "intro": [
            "Funkcia load_model vkladá batch normalization za každú konvolučnú vrstvu. Aby sme videli jej vplyv, natrénovali sme základný model ešte raz bez nej. Všetky ostatné nastavenia sú rovnaké ako v experimente exp_000. Model má o 896 parametrov menej, čo sú parametre vrstiev batch normalization. Experiment sme trénovali až po kombinovanom experimente, do výberu kombinácie preto nevstupoval.",
        ],
        "experiments": ["exp_015"],
        "table_caption": "Nastavenia experimentu bez batch normalization",
        "batch_norm_column": True,
        "compare": "compare_batch_normalization.png",
        "compare_caption": "Vplyv batch normalization na validačné MCC a validačnú chybu",
        "conclusion": [
            "Model bez batch normalization dosiahol validačné MCC 0,510 oproti 0,455 pri základnom modeli a najnižšiu validačnú chybu zo všetkých experimentov (1,034). Rozdiel 0,055 je na hranici približne 0,05, od ktorej rozdiely medzi experimentmi považujeme za preukázané, a pochádza z jedného tréningu. Nedá sa z neho preto vyvodiť, že je model bez batch normalization lepší.",
            "Zreteľný je vplyv na priebeh tréningu. Vysoká validačná chyba v prvých epochách, ktorú vidno vo väčšine experimentov s batch normalization, bez nej nevznikla. Tréning bol kratší: 10,0 min oproti 14,2 min pri základnom modeli a 12,3 až 13,6 min pri experimentoch exp_008 až exp_013 s rovnako veľkým modelom. To podporuje vysvetlenie z časti o základnom modeli: vrstva pri tréningu normalizuje podľa aktuálnej dávky 16 obrázkov, kým pri validácii používa kĺzavé priemery, ktoré sa od štatistík dávky môžu líšiť. Batch normalization má uľahčovať tréning hlbších sietí. V našej sieti s tromi konvolučnými blokmi sa jej prínos neprejavil.",
        ],
    },
]

EXPERIMENT_NOTES = {
    "exp_000": [
        "V prvých epochách je validačná chyba veľmi vysoká (14,151 v 1. epoche, 6,482 v 3. epoche), preto má graf chyby "
        "logaritmickú mierku. Pravdepodobnou príčinou je batch normalization: počas tréningu normalizuje podľa štatistík "
        "aktuálnej dávky, pri validácii podľa kĺzavých priemerov, ktoré sa v prvých epochách iba ustaľujú. Rovnaký jav je vidno vo väčšine experimentov a v experimente exp_015 bez batch normalization chýba.",
        "Od 5. epochy validačná chyba kolíše medzi 1,14 a 1,90 a validačné MCC medzi 0,34 a 0,50. Trénovacie a validačné MCC sú počas celého tréningu blízko seba (rozdiel najviac 0,06), model teda nie je pretrénovaný. Trénovacia chyba stále pomaly "
        "klesá (z 1,374 v 5. epoche na 1,240 v 20. epoche), model by sa pri dlhšom tréningu ešte mohol zlepšiť.",
    ],
    "exp_001": [
        "Tento experiment dosiahol najvyššie validačné MCC zo všetkých a zároveň bol z experimentov s jednou zmenou "
        "najrýchlejší. Trénovacia chyba klesala s malými výkyvmi a v poslednej epoche bola 1,054.",
        "Najlepšia hodnota je však ojedinelý vrchol: v 16. epoche bolo validačné MCC 0,417, v 17. epoche 0,555 "
        "a v 18. epoche 0,464. Od 8. do 16. epochy sa držalo medzi 0,40 a 0,48. ModelCheckpoint uložil model v priaznivom okamihu. Či nejde iba o náhodu na validačných dátach, overujeme v kapitole 5 na testovacom datasete.",
    ],
    "exp_002": [
        "Model sa učil pomalšie ako základný: trénovacia chyba bola počas celého tréningu vyššia (1,750 oproti 1,505 v 2. epoche a 1,304 oproti 1,240 v poslednej). Validačná chyba v 1. epoche bola 88,132.",
    ],
    "exp_003": [
        "V prvých troch epochách bolo validačné aj trénovacie MCC takmer nulové (validačné 0,000, 0,016 a 0,014), hoci trénovacia chyba klesala podobne ako pri základnom modeli (1,612 a 1,463 v 2. a 3. epoche). Model sa teda učil, ale pri vyhodnocovaní ešte nefungoval, pravdepodobne pre neustálené štatistiky batch normalization (validačná chyba v 1. epoche bola 158,892). Najvyššie validačné MCC má v posledných dvoch epochách. Vyššie MCC pri vyššej validačnej chybe ako v základnom modeli naznačuje, že model správne zaradí viac obrázkov, ale v niektorých chybných predikciách si je veľmi istý.",
    ],
    "exp_004": [
        "Tréning patril k najstabilnejším: validačná chyba v 1. epoche bola iba 5,736 a od 11. epochy "
        "sa validačné MCC držalo medzi 0,445 a 0,501. Model má pritom polovicu parametrov základného modelu.",
    ],
    "exp_005": [
        "S polovičným počtom filtrov dosiahol model o niečo vyššie validačné MCC aj nižšiu validačnú chybu ako základný "
        "model a tréning trval menej ako polovicu času.",
    ],
    "exp_006": [
        "Model sa učil pomaly, validačné MCC prvýkrát prekročilo hodnotu 0,4 až v 11. epoche (0,434). Trénovacia chyba v poslednej "
        "epoche (1,383) je vyššia ako pri základnom modeli (1,240) aj pri modeli so 16 filtrami (1,118).",
    ],
    "exp_007": [
        "Po 17. epoche model pri vyhodnocovaní nakrátko zlyhal: validačná chyba vyskočila na 9,387 a validačné MCC kleslo na 0,080 (trénovacie na 0,093), hoci trénovacia chyba ostala bežná (1,311). V ďalšej epoche sa model vrátil na pôvodnú úroveň (validačné MCC 0,423). Na uložený model to nemalo vplyv, pretože ten pochádza z 15. epochy.",
    ],
    "exp_008": [
        "S nižším dropoutom má uložený model vyššie validačné MCC aj nižšiu validačnú chybu (štvrtú najnižšiu zo všetkých experimentov), rozdiel oproti základnému modelu je však v rozsahu kolísania. Trénovacie MCC v poslednej epoche je 0,474 oproti 0,437 pri základnom modeli.",
    ],
    "exp_009": [
        "S dropoutom 0,4 sa model učil pomalšie: validačné MCC prvýkrát prekročilo hodnotu 0,3 až v 8. epoche (základný model v 4. epoche) a trénovacie MCC v poslednej epoche je 0,350 oproti 0,437. Na konci tréningu sa model ešte zlepšoval, na dosiahnutie úrovne základného modelu by však pravdepodobne potreboval viac epoch.",
    ],
    "exp_010": [
        "Funkcia elu dala podobný výsledok ako relu, tréning bol však nepokojnejší: od 5. epochy kolísalo validačné MCC "
        "medzi 0,22 a 0,49.",
    ],
    "exp_011": [
        "Validačná chyba bola pri funkcii selu nestabilná. Od 5. epochy sa väčšinou pohybovala medzi 1,5 a 2,7, v 10. epoche vyskočila na 4,018 a pod 1,5 klesla iba v 6. a 19. epoche. Aj trénovacia chyba je vyššia ako pri relu (1,526 oproti 1,240 v poslednej epoche). Funkcia selu je navrhnutá pre samonormalizujúce siete, ktoré batch normalization nepotrebujú, a podľa dokumentácie Keras sa má používať s inicializáciou váh LecunNormal a s dropoutom AlphaDropout. Náš model používa inicializáciu he_uniform, bežný dropout a batch normalization, čo môže vysvetľovať, prečo sa jej výhody neprejavili.",
    ],
    "exp_012": [
        "Funkcia tanh dala najhorší výsledok zo všetkých experimentov. Validačné MCC nikdy neprekročilo 0,334 a nízke je aj trénovacie MCC (0,306), model sa teda nedokázal dobre naučiť ani trénovacie dáta. Funkcia tanh má výstup obmedzený na interval od -1 do 1 a pre veľké vstupy sa nasýti, čo môže učenie spomaľovať. Prispieť môže aj inicializácia váh he_uniform, ktorá je vo funkcii load_model pevne daná a je určená pre relu. Možno vďaka obmedzenému výstupu nemá tanh extrémnu validačnú chybu v prvých epochách (5,359 v 1. epoche, 1,769 v 2. epoche).",
    ],
    "exp_013": [
        "Average pooling dosiahol druhú najnižšiu validačnú chybu zo všetkých experimentov (nižšiu má iba exp_015 bez batch normalization) a pokojnejší začiatok tréningu: "
        "validačná chyba v 1. epoche bola 2,151 (v základnom modeli 14,151). Neskôr však tiež kolísala, napríklad "
        "v 14. epoche stúpla na 1,962. V epoche najlepšieho modelu je trénovacie MCC (0,525) viditeľne vyššie ako "
        "validačné (0,463), čo je najväčší rozdiel spomedzi všetkých experimentov.",
    ],
    "exp_014": [
        "Tréning bol najrýchlejší zo všetkých. Validačná chyba bola nestabilná, v 4., 5., 16. a 20. epoche stúpla "
        "na hodnoty okolo 2,0 až 2,4.",
    ],
    "exp_015": [
        "Bez batch normalization bola validačná chyba nízka od prvej epochy (1,511 oproti 14,151 pri základnom modeli) a od 2. epochy sa držala medzi 1,03 a 1,38. Výkyvy, aké má základný model ešte aj v neskorších epochách (napríklad 1,896 v 19. epoche), tu nie sú. Validačné MCC prvýkrát prekročilo hodnotu 0,4 v 4. epoche (základný model v 6. epoche) a od 8. epochy sa držalo medzi 0,43 a 0,52.",
        "V posledných dvoch epochách klesla trénovacia chyba pod 1,0 (0,978 a 0,979), kým validačná stúpla na 1,189 a 1,167 a validačné MCC kleslo na 0,431 a 0,441. Trénovacie MCC však tiež kleslo (0,443 a 0,480 oproti 0,517 v 18. epoche), čo pretrénovaniu nenasvedčuje.",
    ],
}

COMPARISON_INTRO = [
    "Experimenty porovnávame na validačných dátach. Pre každý experiment berieme model, ktorý uložil ModelCheckpoint, "
    "teda model z epochy s najnižšou validačnou chybou, a jeho validačné MCC. Stĺpec max val_mcc je pre informáciu: "
    "ide o najvyššie validačné MCC počas celého tréningu, ktoré nemusí patriť uloženému modelu.",
    "Každú konfiguráciu sme trénovali iba raz a validačná zložka má "
    "419 obrázkov. Validačné MCC sa medzi susednými epochami mení v polovici prípadov o 0,02 až 0,08 (medián zmeny je 0,05). "
    "Rozdiely medzi experimentmi menšie ako približne 0,05 preto nepovažujeme za preukázané a aj väčšie rozdiely by bolo treba potvrdiť opakovaním tréningu s inými seedmi.",
]

COMPARISON_CONCLUSION = [
    "Najvyššie validačné MCC dosiahol experiment exp_001 so vstupom 64x64 (0,555). Nasleduje exp_015 bez batch normalization (0,510), experimenty s iným počtom konvolučných blokov exp_003 a exp_004 (oba 0,501) a exp_008 s dropoutom 0,1 (0,498). Základný model má hodnotu 0,455.",
    "Za najlepšie podložené považujeme tieto zistenia: aktivačná funkcia tanh je výrazne horšia ako ostatné (0,331), dropout 0,4 výsledok zhoršil (0,395) a väčšie modely (vstup 192x192 s hodnotou 0,428 a 64 filtrov s hodnotou 0,423) výsledok nezlepšili napriek 2- až 2,5-násobnému času tréningu. Uložený model so vstupom 64x64 dal najlepší výsledok a jeho tréning bol spomedzi experimentov s jednou zmenou najkratší. Tento výsledok sa potvrdil na testovacom datasete (kapitola 5). Či je lepšia aj samotná konfigurácia, by ukázalo až opakovanie tréningu.",
    "Pravdepodobným spoločným menovateľom je veľkosť plne prepojenej vrstvy za vrstvou Flatten, ktorá tvorí takmer všetky parametre modelu. Zmeny, ktoré ju zmenšujú (menší vstup, viac blokov, menej filtrov), tréning zrýchlili a výsledok nezhoršili. Zmeny, ktoré ju zväčšujú (väčší vstup, viac filtrov), tréning spomalili a výsledok nezlepšili. Do tohto vzoru nezapadá model s dvoma blokmi, ktorý je veľký, a jeho validačné MCC napriek tomu nie je nižšie (0,501). Túto príčinu sme samostatne neoverovali, pretože každá z uvedených zmien mení aj iné vlastnosti modelu.",
    "V žiadnom experimente nevidíme výrazné pretrénovanie: trénovacie a validačné MCC sú blízko seba, najväčší rozdiel v epoche najlepšieho modelu má exp_013 (0,525 a 0,463). Modely teda brzdí skôr to, koľko sa stihnú naučiť za 20 epoch z 1 955 obrázkov, čo je pravdepodobný dôvod, prečo dropout 0,4 výsledok zhoršil. Kombinácia najlepších hodnôt (exp_014) základný model neprekonala. Vypnutie batch normalization (exp_015) odstránilo vysokú validačnú chybu v prvých epochách a dalo druhé najvyššie validačné MCC (0,510) aj najnižšiu validačnú chybu (1,034). Rozdiel validačného MCC oproti základnému modelu (0,055) je však na hranici toho, čo z jedného tréningu považujeme za preukázané.",
]

CHOICE_REASONS = [
    "Okrem najvyššieho validačného MCC má tento model tretiu najnižšiu validačnú chybu zo všetkých experimentov (1,065, nižšiu majú exp_015 s hodnotou 1,034 a exp_013 s hodnotou 1,061). Má štvrtinu parametrov základného modelu (7,4 mil. oproti "
    "29,5 mil.) a tréning trval 5,5 minúty namiesto 14,2 minúty. Druhý najlepší experiment exp_015 bez batch normalization má validačné MCC 0,510, teda o 0,045 nižšie, a nižšiu validačnú chybu (1,034). Tento rozdiel je v rozsahu kolísania. Výber preto stojí na stanovenom kritériu (najvyššie validačné MCC uloženého modelu), na menšom a rýchlejšom modeli a na kontrole na testovacom datasete.",
    "Výber má jednu slabinu: najlepšia epocha je ojedinelý vrchol a v susedných epochách bolo validačné MCC nižšie "
    "(0,417 a 0,464). Nezávislou kontrolou je testovací dataset, ktorý model počas tréningu ani výberu nevidel. "
    "Na ňom dosiahol model MCC 0,570 (kapitola 5), teda hodnotu blízku validačnej, takže dobrý výsledok uloženého modelu sa potvrdil aj mimo validačných dát.",
]

CHOICE_CURVES = [
    "Trénovacia chyba po prvej epoche prudko klesla (z 3,743 na 1,355) a potom pomaly a s malými výkyvmi klesala na hodnoty okolo 1,05. Validačná chyba začala na hodnote 17,778, preto má graf logaritmickú mierku. Od 8. epochy kolíše "
    "medzi 1,07 a 1,40. Najnižšiu hodnotu 1,065 dosiahla v 17. epoche, ktorá je v grafe vyznačená zvislou čiarou.",
    "Trénovacie aj validačné MCC rástli rýchlo počas prvých ôsmich epoch (validačné na 0,466, "
    "trénovacie na 0,486). Potom sa trénovacie MCC pohybovalo medzi 0,43 a 0,58 a validačné medzi 0,37 a 0,55. "
    "Obe krivky idú blízko seba, čo ukazuje, že model nie je pretrénovaný.",
    "Po 17. epoche sa validačná chyba vrátila na hodnoty 1,30 až 1,40 (1,352, 1,297 a 1,402), podobné ako v 12. až 16. epoche, a trénovacia chyba sa držala okolo 1,05. Keďže sa ukladá model s najnižšou validačnou chybou, používame model zo 17. epochy.",
]

TEST_NOTES = [
    "Testovacie MCC je o niečo vyššie ako validačné (0,555), takže model funguje podobne dobre aj na dátach, ktoré nikdy nevidel. Accuracy je vyššia ako MCC, pretože MCC odpočítava zhodu, ktorú by model dosiahol aj náhodne, a zohľadňuje rozdelenie kategórií. Pre porovnanie: model, "
    "ktorý by vždy predikoval najpočetnejšiu kategóriu, by mal accuracy 0,26 (109 zo 420) a MCC 0.",
    "Najlepšie model rozpoznáva kategórie nv (f1-score 0,796) "
    "a vasc (0,774), najhoršie df (0,154) a akiec (0,379). Slabé kategórie patria k najmenším (df má 51 a akiec 159 "
    "trénovacích obrázkov). Kategória vasc má však iba 68 trénovacích obrázkov a model ju rozpoznáva dobre, pravdepodobne preto, že cievne lézie sú červené a od ostatných sa vizuálne líšia.",
]

CONFUSION_NOTES = [
    "Na diagonále, teda správne klasifikovaných, je 277 zo 420 obrázkov. Najvyššiu úplnosť majú kategórie vasc "
    "(12 z 15, 80 %) a nv (84 zo 109, 77 %), nasledujú mel (64 z 92, 70 %), bcc (33 zo 49, 67 %) a bkl (72 zo 109, 66 %). "
    "Výrazne horšie sú akiec (11 z 35, 31 %) a df (1 z 11, 9 %).",
    "Najviac chýb vzniká medzi kategóriami bkl, mel a nv. Model označil 20 benígnych "
    "keratóz za melanóm a 18 melanómov za benígnu keratózu, 13 névov za melanóm a 10 névov za benígnu keratózu. "
    "Všetky tri sú pigmentované lézie, ktoré si môžu byť na snímke podobné.",
    "Aktinickú keratózu (akiec) model častejšie označil za bazocelulárny karcinóm "
    "(12 obrázkov) ako správne (11 obrázkov). Opačným smerom zaradil 6 obrázkov bcc do akiec. Obe sú lézie, ktoré zvyčajne nie sú tmavo pigmentované, a kategória akiec má menej trénovacích obrázkov (159 oproti 229).",
    "Dermatofibróm (df) model takmer nerozpoznáva: správne určil 1 z 11 obrázkov a 6 zaradil do bcc. "
    "Kategóriu df predikoval v celom testovacom datasete iba dvakrát. Pri 51 trénovacích obrázkoch sa ju nenaučil. "
    "Na celkovej accuracy ani na MCC sa týchto 11 obrázkov takmer neprejaví, zlyhanie je vidno až na úplnosti podľa kategórií v predošlej tabuľke.",
    "Model predikoval melanóm 106-krát, hoci ich je v testovacom datasete 92, a kategóriu "
    "bkl 115-krát namiesto 109. Naopak akiec predikoval iba 23-krát namiesto 35 a df 2-krát namiesto 11.",
    "Z medicínskeho hľadiska je najhoršou chybou označenie zhubného nádoru za nezhubnú léziu. "
    "Z 92 melanómov model zaradil 27 (29 %) do nezhubných kategórií (18 do bkl, 8 do nv, 1 do vasc). Z 49 "
    "bazocelulárnych karcinómov zaradil do nezhubných kategórií 9 (18 %). Opačná chyba, keď model označí névus za "
    "melanóm (13 zo 109, 12 %), je menej nebezpečná, pretože vedie iba k zbytočnému vyšetreniu. Model s takýmto podielom prehliadnutých melanómov nie je použiteľný na diagnostiku.",
]

CONCLUSION = [
    "Natrénovali sme 16 konfigurácií konvolučnej neurónovej siete na klasifikáciu kožných lézií do siedmich kategórií. "
    "Menili sme veľkosť vstupu, počet konvolučných blokov, počet a veľkosť filtrov, dropout, aktivačnú funkciu a typ poolingu a vyskúšali sme aj model bez batch normalization. Najlepší výsledok dosiahol model so vstupom 64x64 (exp_001): validačné MCC 0,555 a na testovacom "
    "datasete MCC 0,570 a accuracy 0,660.",
    "Modely zmenšené jednou zmenou (menší vstup, štvrtý konvolučný blok, menej filtrov) dosiahli za 20 epoch nižšiu trénovaciu chybu ako základný model, trénovali sa rýchlejšie a ich validačné MCC nebolo nižšie. Väčší vstup a viac filtrov tréning predĺžili a výsledok nezlepšili. Funkcie elu a selu neboli lepšie ako relu a funkcia tanh bola najhoršia. Dropout 0,4 výsledok zhoršil, pravdepodobne preto, že modely neboli pretrénované. Model bez batch normalization mal stabilnejšiu validačnú chybu a o niečo kratší tréning. Jeho validačné MCC bolo 0,510 oproti 0,455, čo je na hranici kolísania.",
    "Trénovacia chyba na konci vo väčšine experimentov ešte klesala. Validačné krivky sa však na konci výraznejšie zlepšovali iba v pomalšie sa učiacich experimentoch (exp_002, exp_003, exp_009, exp_012), dlhší tréning by preto pomohol najmä im. Ďalšími možnosťami sú vyváženie kategórií pomocou váh alebo rozmnoženie obrázkov malých kategórií a opakovanie každého experimentu s viacerými seedmi, aby sa dali malé rozdiely medzi konfiguráciami spoľahlivo vyhodnotiť. Najväčšou slabinou modelu sú malé kategórie df a akiec a zámeny medzi kategóriami bkl, mel a nv.",
    "Použili sme dataset rakovina kože a vypracovali sme confusion matrix pre testovací dataset s interpretáciou, "
    "čím sú splnené obe bonusové úlohy zo zadania.",
]
