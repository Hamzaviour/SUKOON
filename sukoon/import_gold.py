"""Turn finished annotation sheets into gold JSONL and report agreement.

Usage: python -m sukoon.import_gold
Writes data/gold/gold_test.jsonl. data/gold/labels.xlsx (same columns) holds a single labelling pass over the whole
pool; rows from the annotator sheets replace it. Agreement is reported only when both annotator sheets are filled. On the shared sentences annotator A's version is used until a row is
adjudicated in data/gold/adjudicated.xlsx (same columns), which then wins.
"""
import json
import sys

import pandas as pd

from .build_dataset import GOLD, OUT
from .evaluate import agreement, read_jsonl, write_jsonl
from .schema import ROLES, SENSES, validate
from .text import tokenize


def find(tokens, phrase, near, taken):
    """Locate phrase in tokens; if it occurs more than once, take the free match nearest to `near`."""
    want = [t.lower() for t in tokenize(phrase)]
    low = [t.lower() for t in tokens]
    hits = [i for i in range(len(low) - len(want) + 1)
            if want and low[i:i + len(want)] == want and not taken & set(range(i, i + len(want)))]
    if not hits:
        raise ValueError(f"'{phrase}' is not in the sentence (or overlaps another role)")
    i = min(hits, key=lambda h: abs(h - near))
    return [i, i + len(want)]


def parse(path, pool, source="human"):
    """Return (records, errors). Two rows with the same id are two frames of one sentence."""
    df = pd.read_excel(path, dtype=str).fillna("")
    recs, errors = {}, []
    for n, row in enumerate(df.to_dict("records"), start=2):
        row = {k: str(v).strip() for k, v in row.items()}
        if not row["id"] or not row["sense"]:
            continue                                    # not annotated yet
        try:
            rec = recs.setdefault(row["id"], {**pool[row["id"]], "frames": [], "label_source": source})
            if row["sense"] == "NONE":
                continue
            if row["sense"] not in SENSES:
                raise ValueError(f"unknown sense {row['sense']}")
            pred = find(rec["tokens"], row["predicate"], 0, {i for f in rec["frames"] for i in range(*f["pred"])})
            taken, args = set(range(*pred)), []
            for role in ROLES:
                for phrase in filter(None, (p.strip() for p in row[role.lower()].split("|"))):
                    s, e = find(rec["tokens"], phrase, pred[0], taken)
                    taken |= set(range(s, e))
                    args.append([role, s, e])
            rec["frames"].append({"pred": pred, "sense": row["sense"], "args": sorted(args, key=lambda a: a[1])})
            validate(rec)
        except (ValueError, KeyError) as err:
            errors.append(f"{path.name} row {n}: {err}")
    return recs, errors


def main():
    pool = {r["id"]: r for r in read_jsonl(OUT / "gold_pool.jsonl")}
    a, ea = parse(GOLD / "annotator_A.xlsx", pool)
    b, eb = parse(GOLD / "annotator_B.xlsx", pool)
    adj, ej = parse(GOLD / "adjudicated.xlsx", pool) if (GOLD / "adjudicated.xlsx").exists() else ({}, [])
    one, eo = parse(GOLD / "labels.xlsx", pool, "single_pass") if (GOLD / "labels.xlsx").exists() else ({}, [])
    if ea + eb + ej + eo:
        sys.exit("Fix these rows, then run again:\n" + "\n".join(ea + eb + ej + eo))
    if not a and not b and not one:
        sys.exit("No annotated rows yet: fill the 'sense' column in data/gold/annotator_A.xlsx and annotator_B.xlsx")
    if a.keys() & b.keys():
        res = agreement(list(a.values()), list(b.values()))
        (GOLD / "agreement.json").write_text(json.dumps(res, indent=2))
        print("agreement", json.dumps(res, indent=1))
    gold = {**one, **b, **a, **adj}
    write_jsonl(GOLD / "gold_test.jsonl", gold.values())
    print(f"gold_test.jsonl: {len(gold)} of {len(pool)} sentences")


if __name__ == "__main__":
    main()
