"""Redraw the figures of an already executed main.ipynb without retraining.

Use after changing only plotting code or markdown in tools/build_notebook.py:

    python tools/refresh_figures.py --execute   # run the rebuilt notebook (trainings are skipped), keep it aside
    python tools/refresh_figures.py             # rebuild main.ipynb: new cells, old outputs, redrawn figures
    python tools/refresh_figures.py --fresh-from TEXT   # cells were added: from the code cell containing TEXT on,
                                                        # take the outputs of the rerun (it trained the new experiment)

Text outputs (training logs, tables) stay exactly as the real run produced them;
only image outputs are replaced, cell by cell and in order.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_notebook  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "main.ipynb"
RERUN = ROOT / "main.rerun.ipynb"
EPOCHS = 20


def code_cells(notebook):
    return [c for c in notebook["cells"] if c["cell_type"] == "code"]


def images(cell):
    return [o for o in cell.get("outputs", []) if "image/png" in o.get("data", {})]


if "--execute" in sys.argv:
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.reads(json.dumps(build_notebook.build(False, EPOCHS)), as_version=4)
    NotebookClient(notebook, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(notebook, RERUN)
    print("written", RERUN)
else:
    old = json.loads(MAIN.read_text(encoding="utf-8"))
    # without a rerun the figures already in main.ipynb are kept (markdown-only change)
    rerun = json.loads(RERUN.read_text(encoding="utf-8")) if RERUN.exists() else old
    new = build_notebook.build(False, EPOCHS)
    old_code, rerun_code, new_code = code_cells(old), code_cells(rerun), code_cells(new)

    # --fresh-from TEXT: cells were added. From the first code cell containing TEXT on, the outputs of the
    # rerun are used as they are (that cell must really have run there, e.g. trained a new experiment).
    fresh_start = len(new_code)
    if "--fresh-from" in sys.argv:
        marker = sys.argv[sys.argv.index("--fresh-from") + 1]
        fresh_start = next(i for i, c in enumerate(new_code) if marker in "".join(c["source"]))
        assert RERUN.exists() and len(rerun_code) == len(new_code), "run --execute on the current builder first"
        assert all("".join(r["source"]) == "".join(n["source"]) for r, n in zip(rerun_code, new_code)), "rerun is stale"
        import compact_outputs
        compact_outputs.compact(rerun)
    else:
        assert len(old_code) == len(rerun_code) == len(new_code), "code cells changed; use --fresh-from or a full run"

    replaced = 0
    for index, new_cell in enumerate(new_code):
        rerun_cell = rerun_code[index]
        assert not any(o.get("output_type") == "error" for o in rerun_cell.get("outputs", [])), "rerun has errors"
        if index >= fresh_start:
            new_cell["outputs"] = rerun_cell["outputs"]
        else:
            fresh = images(rerun_cell)
            new_cell["outputs"] = old_code[index]["outputs"]
            for position, output in enumerate(images(new_cell)):
                assert position < len(fresh), "the rerun drew fewer figures than the original run"
                output["data"]["image/png"] = fresh[position]["data"]["image/png"]
                replaced += 1
        new_cell["execution_count"] = index + 1
        for output in new_cell["outputs"]:
            if output.get("output_type") == "execute_result":
                output["execution_count"] = index + 1
    new["metadata"] = old["metadata"]
    MAIN.write_text(json.dumps(new, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"written {MAIN}, {replaced} figures redrawn, {len(new_code) - fresh_start} cells taken from the rerun")
