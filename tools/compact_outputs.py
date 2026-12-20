"""Compacts the stream outputs of an executed notebook.

Keras redraws its progress bar with carriage returns, so the stored output holds
every intermediate redraw (megabytes for a long run) although a notebook viewer
only shows the last state of each line. This applies the carriage returns to the
stored text, so the file holds exactly what the viewer displays.

Usage: python tools/compact_outputs.py main.ipynb
"""
import json
import sys
from pathlib import Path


def apply_carriage_returns(text):
    lines = []
    for line in text.split("\n"):
        parts = [part for part in line.split("\r") if part]
        lines.append(parts[-1] if parts else "")
    return "\n".join(lines)


def compact(notebook):
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        merged = []
        for output in cell.get("outputs", []):
            if output["output_type"] == "stream":
                text = "".join(output["text"])
                if merged and merged[-1]["output_type"] == "stream" and merged[-1]["name"] == output["name"]:
                    merged[-1]["text"] += text
                else:
                    merged.append({"output_type": "stream", "name": output["name"], "text": text})
            else:
                merged.append(output)
        for output in merged:
            if output["output_type"] == "stream":
                output["text"] = apply_carriage_returns(output["text"]).splitlines(keepends=True)
        cell["outputs"] = merged
    return notebook


if __name__ == "__main__":
    path = Path(sys.argv[1])
    before = path.stat().st_size
    notebook = compact(json.loads(path.read_text(encoding="utf-8")))
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{path}: {before / 1e6:.2f} MB -> {path.stat().st_size / 1e6:.2f} MB")
