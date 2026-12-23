"""SRL evaluation.

Reported metrics
  predicate_id      exact predicate span P/R/F1
  sense_accuracy    sense accuracy on correctly located predicates
  args_conll05      CoNLL-2005 style: argument counts if predicate span, role and exact span match (sense ignored)
  args_strict       PriMeSRL rule (Jindal et al., Findings of EACL 2023): the predicate sense must also be right, so
                    predicate errors propagate to arguments. This is a span-based reimplementation of that rule,
                    not the authors' script.
  args_partial      as conll05, but span IoU >= 0.5 is enough
  frame_exact       share of gold frames reproduced completely
Usage: python -m sukoon.evaluate gold.jsonl pred.jsonl
"""
import json
import random
import sys
from collections import Counter

from .schema import CORE, ROLES


def prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return {"p": p, "r": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "gold": n_gold, "pred": n_pred}


def _iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return inter / ((a[1] - a[0]) + (b[1] - b[0]) - inter)


def _partial_matches(gold, pred):
    """Greedy one-to-one matching on role, best overlap first. Returns matched gold roles."""
    pairs = sorted(((_iou(g[1:], p[1:]), i, j) for i, g in enumerate(gold) for j, p in enumerate(pred)
                    if g[0] == p[0]), reverse=True)
    gi, pj, out = set(), set(), []
    for iou, i, j in pairs:
        if iou >= 0.5 and i not in gi and j not in pj:
            gi.add(i), pj.add(j), out.append(gold[i][0])
    return out


def sentence_counts(gold, pred):
    c = Counter()
    g = {tuple(f["pred"]): f for f in gold["frames"]}
    p = {tuple(f["pred"]): f for f in pred["frames"]}
    c["pred_gold"], c["pred_pred"] = len(g), len(p)
    for f in g.values():
        for a in f["args"]:
            c["gold", a[0]] += 1
    for f in p.values():
        for a in f["args"]:
            c["pred", a[0]] += 1
    for span in g.keys() & p.keys():
        gf, pf = g[span], p[span]
        ga, pa = [tuple(a) for a in gf["args"]], [tuple(a) for a in pf["args"]]
        same_sense = gf["sense"] == pf["sense"]
        c["pred_tp"] += 1
        c["sense_ok"] += same_sense
        for role, *_ in set(ga) & set(pa):
            c["conll05", role] += 1
            c["strict", role] += same_sense
        for role in _partial_matches(ga, pa):
            c["partial", role] += 1
        c["frame_ok"] += same_sense and set(ga) == set(pa)
    return c


def summarise(c):
    def args(kind, roles):
        return prf(sum(c[kind, r] for r in roles), sum(c["pred", r] for r in roles), sum(c["gold", r] for r in roles))
    context = [r for r in ROLES if r not in CORE]
    return {
        "predicate_id": prf(c["pred_tp"], c["pred_pred"], c["pred_gold"]),
        "sense_accuracy": c["sense_ok"] / c["pred_tp"] if c["pred_tp"] else 0.0,
        "predicate_with_sense": prf(c["sense_ok"], c["pred_pred"], c["pred_gold"]),
        "args_conll05": args("conll05", ROLES),
        "args_strict": args("strict", ROLES),
        "args_partial": args("partial", ROLES),
        "core_strict": args("strict", sorted(CORE)),
        "context_strict": args("strict", context),
        "frame_exact": c["frame_ok"] / c["pred_gold"] if c["pred_gold"] else 0.0,
        "per_role_strict": {r: args("strict", [r]) for r in ROLES},
    }


def evaluate(gold, pred, bootstrap=1000, seed=0):
    """Score aligned predictions, overall and per language. Missing predictions count as empty."""
    by_id = {r["id"]: r for r in pred}
    unknown = by_id.keys() - {r["id"] for r in gold}
    if unknown:
        raise ValueError(f"predictions for ids not in gold: {sorted(unknown)[:3]}")
    rows = [(g["lang"], sentence_counts(g, by_id.get(g["id"], {"frames": []}))) for g in gold]
    out = {}
    for lang in ["all"] + sorted({r[0] for r in rows}):
        cs = [c for l, c in rows if lang in ("all", l)]
        res = summarise(sum(cs, Counter()))
        res["sentences"] = len(cs)
        if bootstrap:
            rng = random.Random(seed)
            f = sorted(summarise(sum(rng.choices(cs, k=len(cs)), Counter()))["args_strict"]["f1"]
                       for _ in range(bootstrap))
            res["args_strict"]["ci95"] = [f[int(.025 * bootstrap)], f[int(.975 * bootstrap) - 1]]
        out[lang] = res
    return out


def _token_labels(rec):
    lab = ["O"] * len(rec["tokens"])
    for f in rec["frames"]:
        for role, s, e in [("PRED-" + f["sense"], *f["pred"])] + [tuple(a) for a in f["args"]]:
            for i in range(s, e):
                lab[i] = role
    return lab


def agreement(a, b):
    """Inter-annotator agreement: token-level Cohen's kappa and strict argument F1 between annotators."""
    from sklearn.metrics import cohen_kappa_score
    b_by = {r["id"]: r for r in b}
    shared = [r for r in a if r["id"] in b_by]
    if not shared:
        raise ValueError("annotators share no sentences")
    x = [l for r in shared for l in _token_labels(r)]
    y = [l for r in shared for l in _token_labels(b_by[r["id"]])]
    res = evaluate(shared, [b_by[r["id"]] for r in shared], bootstrap=0)["all"]
    return {"sentences": len(shared), "token_kappa": float(cohen_kappa_score(x, y)),
            "predicate_f1": res["predicate_id"]["f1"], "argument_strict_f1": res["args_strict"]["f1"]}


def read_jsonl(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def table(results):
    head = f"{'lang':5}{'sents':>6}{'PredF1':>8}{'Sense':>7}{'CoNLL05':>9}{'Strict':>8}{'(95% CI)':>15}{'Partial':>9}{'Frame':>7}"
    lines = [head]
    for lang, r in results.items():
        ci = r["args_strict"].get("ci95")
        ci = f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
        lines.append(f"{lang:5}{r['sentences']:>6}{r['predicate_id']['f1']:>8.3f}{r['sense_accuracy']:>7.3f}"
                     f"{r['args_conll05']['f1']:>9.3f}{r['args_strict']['f1']:>8.3f}{ci:>15}"
                     f"{r['args_partial']['f1']:>9.3f}{r['frame_exact']:>7.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table(evaluate(read_jsonl(sys.argv[1]), read_jsonl(sys.argv[2]))))
