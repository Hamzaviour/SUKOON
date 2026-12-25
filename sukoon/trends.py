"""Anonymous counts for the counsellor dashboard. No text, name or exact time is ever stored."""
import json
from collections import Counter
from datetime import date
from pathlib import Path

MIN_GROUP = 10
ROUND = 5       # counts are rounded, so a small group cannot be found by subtracting one filtered view from another
STORE = Path(__file__).resolve().parent.parent / "data/app/checkins.jsonl"


def record(result, today=None):
    """One check-in reduced to language, ISO week and its set of (stressor, emotion) pairs."""
    y, w, _ = (today or date.today()).isocalendar()
    pairs = sorted({(f["stressor"], f["sense"]) for f in result["frames"] if f["concern"]})
    return {"week": f"{y}-W{w:02d}", "lang": result["lang"], "concerns": [list(p) for p in pairs]}


def save(rec, path=STORE):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(rec) + "\n")


def load(path=STORE):
    return [json.loads(l) for l in path.read_text(encoding="utf8").splitlines() if l.strip()] if path.exists() else []


def grouped(recs, key):
    """Posts per group, largest first. Groups under MIN_GROUP posts are left out.

    Returns (visible groups, whether anything was hidden). The size of what is hidden is not given, because a single hidden
    group could then be worked out from it.
    """
    counts = Counter(k for r in recs for k in set(key(r)))
    shown = [(k, ROUND * round(n / ROUND)) for k, n in counts.most_common() if n >= MIN_GROUP]
    return shown, len(shown) < len(counts)


KEYS = {"stressor": lambda r: [s for s, _ in r["concerns"]], "emotion": lambda r: [e for _, e in r["concerns"]],
        "language": lambda r: [r["lang"]] if r["concerns"] else [], "week": lambda r: [r["week"]] if r["concerns"] and r["week"] else []}


def summary(recs, langs):
    """Everything the dashboard shows, with small groups already removed."""
    recs = [r for r in recs if r["lang"] in langs and r["concerns"]]
    if len(recs) < MIN_GROUP:
        return {"enough": False, "min_group": MIN_GROUP}
    out = {"enough": True, "min_group": MIN_GROUP, "round": ROUND, "posts": ROUND * round(len(recs) / ROUND)}
    for name, key in KEYS.items():
        rows, hidden = grouped(recs, key)
        rows = sorted(rows) if name == "week" else rows
        out[name] = {"rows": [{"key": k, "posts": n} for k, n in rows], "hidden": hidden}
    out["cross"] = cross(recs)
    return out


def cross(recs):
    """{stressor: {emotion: posts}} for cells with at least MIN_GROUP posts."""
    out = {}
    for (s, e), n in grouped(recs, lambda r: [tuple(c) for c in r["concerns"]])[0]:
        out.setdefault(s, {})[e] = n
    return out
