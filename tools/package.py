"""Creates the submission zip: executed notebook, training logs without models,
documentation. Refuses to run if the notebook has errors or unexecuted cells.

Usage: python tools/package.py
"""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIP_NAME = "Hantak_Alex_Zadanie_Deep_Learning.zip"
EXCLUDED_SUFFIXES = {".keras", ".h5"}
# time.json and history.csv are helper files of the notebook (skip logic, documentation numbers);
# the user asked to leave them out of the submission. They stay in logs/ on disk.
EXCLUDED_NAMES = {".DS_Store", "time.json", "history.csv"}


def check_notebook(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        if any(output["output_type"] == "error" for output in cell["outputs"]):
            raise SystemExit(f"notebook cell {index} has an error output")
        if "".join(cell["source"]).strip() and cell["execution_count"] is None:
            raise SystemExit(f"notebook cell {index} was not executed")


def main():
    check_notebook(ROOT / "main.ipynb")
    files = [ROOT / "main.ipynb", ROOT / "dokumentacia.pdf"]
    files += sorted(p for p in (ROOT / "logs").rglob("*") if p.is_file())
    files = [p for p in files if p.suffix not in EXCLUDED_SUFFIXES and p.name not in EXCLUDED_NAMES]
    missing = [p for p in files[:2] if not p.exists()]
    if missing:
        raise SystemExit(f"missing: {missing}")

    target = ROOT / ZIP_NAME
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT))
    with zipfile.ZipFile(target) as archive:
        names = archive.namelist()
        assert not any(name.endswith((".keras", ".h5")) for name in names)
        size = sum(info.file_size for info in archive.infolist())
    print(f"{target.name}: {len(names)} files, {size / 1e6:.1f} MB unpacked, {target.stat().st_size / 1e6:.1f} MB zipped")
    for top in sorted({name.split('/')[0] if '/' not in name else '/'.join(name.split('/')[:2]) for name in names}):
        print("  ", top)


if __name__ == "__main__":
    main()
