"""Build the SUKOON-SRL dataset from the public corpora in data/raw.

Outputs (data/processed)
  propbank_{train,dev,test}.jsonl  English emotion predicates, human labels mapped from Universal PropBank (EWT)
  silver_train.jsonl               three languages, labels made by sukoon.rules (noisy, never used for testing)
  gold_pool.jsonl                  150 unlabelled sentences for human annotation, removed from silver
and data/gold/annotator_{A,B}.xlsx: 100 sentences each, 50 shared.
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .evaluate import write_jsonl
from .rules import LEX, label
from .schema import ROLES, SENSES, validate
from .text import detect_lang, tokenize

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT, GOLD = ROOT / "data/raw", ROOT / "data/processed", ROOT / "data/gold"

# PropBank role numbers differ by roleset. "exp0": ARG0 feels, ARG1 is the cause. "exp1": the reverse.
EXP0 = {"fear.01": "FEAR", "dread.01": "FEAR", "worry.02": "STRESS", "tire.03": "STRESS", "suffer.01": "SADNESS",
        "regret.01": "SADNESS", "cry.02": "SADNESS", "hate.01": "ANGER", "love.01": "JOY", "love.02": "JOY",
        "enjoy.01": "JOY"}
EXP1 = {"worry.01": "STRESS", "concern.01": "STRESS", "stress_out.03": "STRESS", "frustrate.01": "STRESS",
        "scare.01": "FEAR", "frighten.01": "FEAR", "panic.01": "FEAR", "nervous.01": "FEAR", "sad.02": "SADNESS",
        "depress.01": "SADNESS", "disappoint.01": "SADNESS", "sorry.01": "SADNESS", "annoy.01": "ANGER",
        "irritate.01": "ANGER", "anger.01": "ANGER", "happy.01": "JOY", "excite.01": "JOY", "please.01": "JOY",
        "glad.02": "JOY", "surprise.01": "SURPRISE", "shock.01": "SURPRISE"}
ARGM = {"ARGM-TMP": "TIME", "ARGM-LOC": "PLACE", "ARGM-EXT": "INTENSITY", "ARGM-NEG": "NEG", "ARGM-CAU": "CAUSE"}


def role_map(sense_id):
    if sense_id in EXP0:
        return EXP0[sense_id], {"ARG0": "EXPERIENCER", "ARG1": "CAUSE", **ARGM}
    if sense_id in EXP1:
        # nervous.01 and sorry.01 put the cause in ARG2
        cause = "ARG2" if sense_id in ("nervous.01", "sorry.01") else "ARG0"
        return EXP1[sense_id], {"ARG1": "EXPERIENCER", cause: "CAUSE", **ARGM}
    return None, {}


def propbank(split):
    out = []
    for block in (RAW / f"up_english/{split}.conllu").read_text(encoding="utf8").split("\n\n"):
        rows = [l.split("\t") for l in block.split("\n") if l and l[0] != "#"]
        rows = [r for r in rows if r[0].isdigit()]
        if not rows:
            continue
        kids = defaultdict(list)
        for r in rows:
            kids[int(r[6])].append(int(r[0]))

        def subtree(i):
            got, stack = set(), [i]
            while stack:
                k = stack.pop()
                if k not in got:
                    got.add(k)
                    stack += kids[k]
            return got

        def span(head, blocked):
            """Contiguous part of the head's subtree, without predicate, edge punctuation or leading prepositions."""
            nodes = subtree(head) - blocked
            s = e = head
            while s - 1 in nodes:
                s -= 1
            while e + 1 in nodes:
                e += 1
            while s < head and rows[s - 1][3] in ("ADP", "PUNCT", "SCONJ"):
                s += 1
            while e > head and rows[e - 1][3] == "PUNCT":
                e -= 1
            return s - 1, e

        preds = [r for r in rows if len(r) > 10 and r[10] != "_"]
        frames = []
        for k, p in enumerate(preds):
            sense, mapping = role_map(p[10])
            if not sense:
                continue
            i = int(p[0])
            used, args = {i}, []
            heads = [(int(r[0]), mapping[r[11 + k]]) for r in rows if len(r) > 11 + k and r[11 + k] in mapping]
            all_heads = {h for h, _ in heads}
            for h, role in heads:
                if h in used:
                    continue
                s, e = span(h, used | (all_heads - {h}))
                args.append([role, s, e])
                used |= set(range(s + 1, e + 1))
            frames.append({"pred": [i - 1, i], "sense": sense, "args": sorted(args, key=lambda a: a[1])})
        if frames:
            sid = re.search(r"# sent_id = (.*)", block).group(1)
            out.append(validate({"id": "up-" + sid, "lang": "en", "source": "UniversalPropBank-EWT",
                                 "text": re.search(r"# text = (.*)", block).group(1),
                                 "tokens": [r[1] for r in rows], "frames": frames,
                                 "label_source": "human (mapped from PropBank)"}))
    return out


STUDENT = {
    "en": r"\b(?:exams?|tuition|semester|assignments?|homework|gpa|grades?|professor|university|uni|college|finals|degree|dorm|studying|thesis|school|classes)\b",
    "ru": r"\b(?:exams?|semester|assignments?|gpa|cgpa|teachers?|university|uni|college|school|hostel|parhai|padhai|parhna|padhna|imtihan|imtehan|degree|viva|fyp|campus|students?|admission|scholarship|matric|fsc|lecture)\b",
    "ur": r"(?:امتحان|سمسٹر|یونیورسٹی|کالج|سکول|اسکول|پڑھائی|استاد|ہاسٹل|طالب علم|طلبہ|طلباء|نوکری|والدین)"}
# Kept out of the annotation sheets so student annotators do not have to read it.
CRISIS = re.compile(r"suicid|khud ?kush|kill (?:my|him|her)self|jaan (?:de|le|di)|self.?harm|rape|خودکش|زیادتی", re.I)
PII = [(re.compile(r"https?://\S+|www\.\S+"), "URL"), (re.compile(r"\S+@\S+\.\S+"), "EMAIL"),
       (re.compile(r"(?<!\w)(?:/?u/|@)\w+"), "USER"), (re.compile(r"\+?\d[\d -]{8,}\d"), "PHONE")]


def clean(text):
    for rx, sub in PII:
        text = rx.sub(sub, text)
    return re.sub(r"\s+", " ", text).strip()


def candidates():
    """Sentences likely to carry an emotion. Where the corpus has emotion labels, those pick the sentence."""
    rows = []
    d = pd.read_csv(RAW / "ruemocorp/RUEmoCorpus.csv").dropna()
    rows += [("ru", "RUEmoCorp", t) for t in d[d.emotion_label != "none"].message]
    d = pd.read_parquet(RAW / "dreaddit/train.parquet")
    for t in d[d.label == 1].text:
        rows += [("en", "Dreaddit", s) for s in re.split(r"(?<=[.!?])\s+", t)]
    d = pd.read_parquet(RAW / "goemotions/train.parquet")
    rows += [("en", "GoEmotions", t) for t, l in zip(d.text, d.labels) if 27 not in l and "[NAME]" not in t]
    emo = {w for w in LEX["ur"]}
    # The partial download ends mid-line, so the last line is dropped.
    for line in (RAW / "roman_urdu_parl/clean_first40MB.jsonl").read_bytes().split(b"\n")[:-1]:
        t = json.loads(line)["ur"]
        if emo & set(t.split()):
            rows.append(("ur", "Roman-Urdu-Parl", t))
    d = pd.read_parquet(RAW / "urdu_ner/train.parquet")
    rows += [("ur", "Urdu-NER", " ".join(t)) for t in d.tokens if emo & set(t)]
    seen, out = set(), []
    for lang, src, text in rows:
        text = clean(text)
        toks = tokenize(text)
        key = re.sub(r"\W+", "", text.lower())
        if not 4 <= len(toks) <= 40 or key in seen or detect_lang(text) != lang or CRISIS.search(text):
            continue
        seen.add(key)
        out.append({"id": f"{lang}-{len(out):06d}", "lang": lang, "source": src, "text": text, "tokens": toks,
                    "frames": [], "student": bool(re.search(STUDENT[lang], text, re.I))})
    return out


def sample_gold(cands, rng, per_lang=50):
    """Student-related sentences first; general emotional sentences only fill a shortage."""
    gold = []
    for lang in ("en", "ru", "ur"):
        pool = [c for c in cands if c["lang"] == lang]
        rng.shuffle(pool)
        pool.sort(key=lambda c: not c["student"])
        gold += pool[:per_lang]
    return gold


def sheets(gold, rng):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation
    shared, rest = [], []
    for lang, k in (("en", 17), ("ru", 17), ("ur", 16)):
        rows = [g for g in gold if g["lang"] == lang]
        rng.shuffle(rows)
        shared += rows[:k]
        rest += rows[k:]
    rng.shuffle(rest)
    cols = ["id", "lang", "text", "predicate", "sense"] + [r.lower() for r in ROLES] + ["notes"]
    for name, rows in (("A", shared + rest[:50]), ("B", shared + rest[50:])):
        path = GOLD / f"annotator_{name}.xlsx"
        if path.exists():
            print("kept existing", path.name)
            continue
        rows = rows[:]
        rng.shuffle(rows)
        wb = Workbook()
        ws = wb.active
        ws.append(cols)
        for g in rows:
            ws.append([g["id"], g["lang"], " ".join(g["tokens"])] + [None] * (len(cols) - 3))
        dv = DataValidation(type="list", formula1=f'"{",".join(SENSES + ["NONE"])}"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"E2:E{len(rows) + 60}")
        for c in ws[1]:
            c.font = Font(bold=True)
        for i, w in enumerate([12, 6, 80, 18, 12, 16, 34, 16, 16, 14, 10, 24]):
            ws.column_dimensions["ABCDEFGHIJKL"[i]].width = w
        for r in ws.iter_rows(min_row=2, min_col=3, max_col=3):
            r[0].alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "D2"
        wb.save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    GOLD.mkdir(parents=True, exist_ok=True)
    if any(GOLD.glob("annotator_*.xlsx")) and "--force" not in sys.argv:
        sys.exit("Annotation sheets already exist; rebuilding would change the sentence ids. Pass --force to rebuild "
                 "data/processed (the sheets themselves are never overwritten).")
    rng = random.Random(13)
    stats = {}
    for s in ("train", "dev", "test"):
        rows = propbank(s)
        write_jsonl(OUT / f"propbank_{s}.jsonl", rows)
        stats[f"propbank_{s}"] = [len(rows), sum(len(r["frames"]) for r in rows)]
    cands = candidates()
    gold = sample_gold(cands, rng)
    ids = {g["id"] for g in gold}
    silver = [r for r in (label(c) for c in cands if c["id"] not in ids) if r["frames"]]
    write_jsonl(OUT / "gold_pool.jsonl", gold)
    write_jsonl(OUT / "silver_train.jsonl", silver)
    for lang in ("en", "ru", "ur"):
        s = [r for r in silver if r["lang"] == lang]
        stats[f"silver_{lang}"] = {"sentences": len(s), "student": sum(r["student"] for r in s),
                                   "with_cause": sum(any(a[0] == "CAUSE" for f in r["frames"] for a in f["args"]) for r in s),
                                   "gold_pool_student": sum(g["student"] for g in gold if g["lang"] == lang)}
    sheets(gold, rng)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
