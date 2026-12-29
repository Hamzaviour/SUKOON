"""Pack the code and training data into notebooks/train_colab_onefile.ipynb.  Run: python tools/make_notebook.py"""
import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ["propbank_train", "propbank_dev", "propbank_test", "silver_train", "extra_train", "extra_dev", "gold_pool"]

files = sorted((ROOT / "sukoon").glob("*.py")) + [ROOT / f"data/processed/{d}.jsonl" for d in DATA]
files.append(ROOT / "data/gold/gold_test.jsonl")
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for f in files:
        z.write(f, f.relative_to(ROOT).as_posix())
raw = buf.getvalue()
packed = "\n".join(textwrap.wrap(base64.b64encode(raw).decode(), 120))


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "source": text.splitlines(True), "outputs": [], "execution_count": None}


cells = [
    md("# SUKOON SRL training\n"
       "Everything is built in and the T4 GPU is preselected. Click **Runtime > Run all** and keep this tab open.\n\n"
       "Two files download: `sukoon_best.zip` (the model, after the main runs) and `sukoon_scores.zip` (all scores, at the end).\n"
       "If the session stops, click Run all again: finished runs are skipped while the session's files still exist."),
    code("import base64, hashlib, os, torch\n"
         'assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU, then Run all again"\n'
         f'DATA = """\n{packed}\n"""\n'
         "raw = base64.b64decode(DATA)\n"
         f'assert hashlib.sha256(raw).hexdigest() == "{hashlib.sha256(raw).hexdigest()}"\n'
         'open("sukoon_colab.zip", "wb").write(raw)\n'
         "print(torch.cuda.get_device_name(0))\n"
         "!unzip -oq sukoon_colab.zip && ls sukoon data/processed data/gold"),
    md("## Main runs\nThe full recipe with two encoders, and without the rule-made labels, three seeds each."),
    code("!python -m sukoon.experiments main\n!python -m sukoon.experiments summary"),
    code("from google.colab import files\n"
         "!rm -f sukoon_best.zip && zip -qr sukoon_best.zip models/best models/runs -x 'models/runs/*/model.pt' 'models/runs/*/tokenizer.json'\n"
         'files.download("sukoon_best.zip")'),
    md("## What does each data source add?\nThe same recipe with one part removed: extra sentences, neutral sentences or the Roman Urdu emotion and mood corpus."),
    code("!python -m sukoon.experiments ablation\n!python -m sukoon.experiments summary"),
    code("!rm -f sukoon_scores.zip && zip -qr sukoon_scores.zip models/runs -x '*/model.pt' '*/tokenizer.json'\n"
         'files.download("sukoon_scores.zip")'),
]
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 0,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
out = ROOT / "notebooks/train_colab_onefile.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf8", newline="\n")
print(out.name, round(out.stat().st_size / 1e6, 1), "MB,", len(files), "files packed")
