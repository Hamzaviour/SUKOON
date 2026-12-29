"""Run the training experiments and summarise them as mean and standard deviation over seeds.

python -m sukoon.experiments main        the full recipe with two encoders, and without the rule-made labels
python -m sukoon.experiments ablation    the full recipe with one data source removed at a time
python -m sukoon.experiments summary     write models/runs/summary.md and copy the best run to models/best

The best run is chosen by its dev score, never by its test score. Finished runs are skipped, so this can be restarted.
"""
import json
import shutil
import statistics as st
import subprocess
import sys
from pathlib import Path

RUNS, SEEDS = Path("models/runs"), (0, 1, 2)
MAIN = {"xlmr": ["--model", "xlm-roberta-base"], "xlmt": ["--model", "cardiffnlp/twitter-xlm-roberta-base"],
        "xlmr-no_silver": ["--silver-epochs", "0"]}
ABLATION = {"xlmr-no_extra": ["--no-extra"], "xlmr-no_neutral": ["--neutral", "0"], "xlmr-no_mood": ["--no-mood"]}


def run(configs, extra_args=()):
    for seed in SEEDS:
        for name, args in configs.items():
            out = RUNS / f"{name}-s{seed}"
            if (out / "results.json").exists():
                continue
            print(f"\n######## {out.name}", flush=True)
            code = subprocess.call([sys.executable, "-m", "sukoon.train", "--out", str(out), "--seed", str(seed), *args, *extra_args])
            if code:
                print(f"!! {out.name} failed with exit code {code}; continuing", flush=True)


def summary():
    runs = {p.parent.name: json.loads(p.read_text()) for p in sorted(RUNS.glob("*/results.json"))}
    if not runs:
        sys.exit("no finished runs in models/runs")
    groups = {}
    for name, r in runs.items():
        groups.setdefault(name.rsplit("-s", 1)[0], []).append(r)

    def cell(rs, get):
        v = [get(r) for r in rs]
        return f"{st.mean(v):.3f}" + (f" ± {st.stdev(v):.3f}" if len(v) > 1 else "")

    first = next(iter(runs.values()))
    lines = []
    for test in ("gold", "propbank_test"):
        if f"{test}/model" not in first["results"]:
            continue
        langs = [l for l in ("all", "en", "ru", "ur") if l in first["results"][f"{test}/model"]]
        if test == "propbank_test":
            langs = ["en"]
        lines += [f"## {test}", "", "Strict SRL F1 per language; emotion F1 and false alarms over all sentences.", "",
                  "| system | seeds | " + " | ".join(langs) + " | emotion F1 | false alarms |", "|---" * (len(langs) + 4) + "|"]
        rows = [("rules", [first], "rules")] + [(g, rs, "model") for g, rs in groups.items()]
        for g, rs, kind in rows:
            key = f"{test}/{kind}"
            cells = [cell(rs, lambda r, l=l: r["results"][key][l]["args_strict"]["f1"]) for l in langs]
            cells.append(cell(rs, lambda r: r["results"][key]["all"]["predicate_with_sense"]["f1"]))
            has = "all" in first["results"][key].get("false_alarms", {})
            cells.append(cell(rs, lambda r: r["results"][key]["false_alarms"]["all"]["rate"]) if has else "-")
            lines.append(f"| {g} | {len(rs) if kind == 'model' else '-'} | " + " | ".join(cells) + " |")
        lines.append("")
    kept = {n: r["dev_score"] for n, r in runs.items() if (RUNS / n / "model.pt").exists()}
    if kept:
        best = max(kept, key=kept.get)
        lines.append(f"Best run by dev score: {best} ({kept[best]:.3f})")
        shutil.rmtree("models/best", ignore_errors=True)
        shutil.copytree(RUNS / best, "models/best")
    text = "\n".join(lines)
    (RUNS / "summary.md").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if what == "summary":
        summary()
    else:
        run({"main": MAIN, "ablation": ABLATION}[what], (["--no-weights"] if what == "ablation" else []) + sys.argv[2:])
