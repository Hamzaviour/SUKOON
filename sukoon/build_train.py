"""Build the training files that sit next to PropBank. The gold test pool is read only to keep it out of training.

python -m sukoon.build_train        (after sukoon.build_dataset; needs data/raw)

Outputs (data/processed)
  silver_train.jsonl  rule-made labels in three languages, plus neutral sentences with no frame
  extra_train.jsonl   Roman Urdu and Urdu sentences from extra_labels.xlsx and mood_labels.xlsx (single labelling pass)
  demo_records.jsonl  language and stressor/emotion pairs of the same sentences, for the dashboard demo (no text)
  extra_dev.jsonl     the same source, held out to choose the best epoch
Silver rows are dropped when the corpus' own emotion label disagrees with the rules. Urdu silver labels are carried over
to the parallel Roman Urdu sentence in Roman-Urdu-Parl, with spelling variants.
"""
import json
import random
import re
from collections import Counter

import pandas as pd

from .build_dataset import CRISIS, OUT, RAW, candidates, clean
from .dedup import NearDuplicates
from .evaluate import read_jsonl, write_jsonl
from .import_gold import parse
from .pipeline import stressor_pairs
from .rules import LEX, label
from .schema import validate
from .text import detect_lang, message_lang, tokenize

# Which rule senses fit a corpus emotion label.
RU_FIT = {"sad": {"SADNESS", "STRESS"}, "fear": {"FEAR", "STRESS"}, "anger": {"ANGER", "DISGUST"},
          "disgust": {"ANGER", "DISGUST"}, "happy": {"JOY"}, "surprise": {"SURPRISE"}}
GO_FIT = {"JOY": {1, 5, 8, 13, 15, 17, 18, 20, 21, 23, 4, 0}, "ANGER": {2, 3, 10}, "DISGUST": {11, 2, 3, 10}, "FEAR": {14, 19},
          "SADNESS": {9, 16, 24, 25, 12}, "STRESS": {14, 19, 25, 9, 3}, "SURPRISE": {26, 6, 22}}
VARIANTS = [v.split() for v in (
    "hai hy ha he h", "hain hen hn hein", "nahi nhi nai nahin ni", "mein main mai me mn", "se sy say", "ke k kay ky", "ko ku",
    "bohat bohot bahut boht bht buhat", "mujhe mujhy mjhe mujy", "kya kia kiya", "aur or r", "raha rha", "rahi rhi", "rahe rhe",
    "gaya gya gea", "gayi gai gyi", "hoon hun hon hu", "yeh ye yh", "woh wo vo", "tha tha", "karna krna", "kar kr",
    "pareshan preshan pareshaan pareshan", "dar darr dr", "khush khosh kush", "gussa ghussa gusa", "dukh dukh dhuk",
    "udaas udas", "naraz naraaz", "gham ghum gam", "khushi khusi khushee", "hairan heran hairaan", "fikar fikr fiker",
    "khauf khof", "nafrat nafrt", "afsos afsoos", "aap ap", "hum ham", "to toh tou tw", "bhi b bi", "kuch kch kuchh")]
VARIANTS = {w: v for v in VARIANTS for w in v}


MOOD = "RomanUrduMood"
# The corpus calls some comments neutral although they praise, love or complain. These words keep such rows out.
FEELING = re.compile(r"(?<!\w)(?:l[ou]v\w*|like|miss\w*|sad|happy|hate|angry|shock\w*|worried|bor(?:e|ing)|wow|best|nice|great|gr8|awe?some|amazing|"
                     r"super\w*|lovely|ac+h?h?[aei]\w*|bh?ut acha|zabardast|kama+l|ma+z+a+|khu?sh\w*|gh?us+[ae]h?|da+r+|darr?\w*|dr|ro|ron[aei]\w*|roy\w*|"
                     r"dard|du?k+h\w*|gh?a?m|afso+s|nafr\w*|pya+r|p[ae]?r[ae]?sh?[aei]+n\w*|tension|fik[ae]?r|sharm\w*|pasand|mubarak\w*|salute|"
                     r"thanks?|please|plz+|ghati?ya|bak?was\w*|chu\w*|kut+\w*|haram\w*|sala+|bc|mc)(?!\w)", re.I)
MOOD_FIT = {"Sadness": {"SADNESS", "STRESS"}, "Fear": {"FEAR", "STRESS"}, "Anger": {"ANGER", "DISGUST"},
            "Disgust": {"ANGER", "DISGUST"}, "Joy": {"JOY"}, "Surprise": {"SURPRISE"}}


def mood_rows():
    """Roman Urdu sentences of the emotion and mood corpus with their emotion label. Many labels follow a single word."""
    seen = set()
    for f in ("Annotated texts.csv", "mylexi6Men.csv"):
        d = pd.read_csv(RAW / "ru_emotion_mood" / f)[["Text", "Emotion"]].dropna()
        for text, emotion in zip(d.Text, d.Emotion):
            text = clean(str(text))
            if text not in seen and message_lang(text) == detect_lang(text) == "ru" and not CRISIS.search(text):
                seen.add(text)
                yield text, emotion.strip().title()


def respell(tokens, rng, p=0.35):
    return [rng.choice(VARIANTS[t.lower()]) if t.lower() in VARIANTS and rng.random() < p else t for t in tokens]


def corpus_labels():
    d = pd.read_csv(RAW / "ruemocorp/RUEmoCorpus.csv").dropna()
    fit = {clean(m): RU_FIT.get(e, set()) for m, e in zip(d.message, d.emotion_label)}
    g = pd.read_parquet(RAW / "goemotions/train.parquet")
    for t, labs in zip(g.text, g.labels):
        fit[clean(t)] = {s for s, ids in GO_FIT.items() if ids & set(map(int, labs))}
    none = [clean(m) for m, e in zip(d.message, d.emotion_label) if e == "none"]
    neutral = [clean(t) for t, labs in zip(g.text, g.labels) if list(labs) == [27] and "[NAME]" not in t]
    return fit, none, neutral


def main():
    rng = random.Random(17)
    blocked = NearDuplicates(read_jsonl(OUT / "gold_pool.jsonl") + read_jsonl(OUT / "propbank_test.jsonl")
                             + read_jsonl(OUT / "propbank_dev.jsonl"))
    pool = {r["id"]: r for r in read_jsonl(OUT / "extra_pool.jsonl")}
    extra, errors = parse(OUT / "extra_labels.xlsx", pool, "single_pass")
    assert not errors, errors
    extra = list(extra.values())
    leaked = [r["id"] for r in extra if r in blocked]
    assert not leaked, leaked
    rng.shuffle(extra)
    dev = [r for l, n in (("ru", 35), ("ur", 28)) for r in [x for x in extra if x["lang"] == l][:n]]
    ids = {r["id"] for r in dev}
    for r in dev:
        blocked.add(r)
    mood, errors = parse(OUT / "mood_labels.xlsx", {r["id"]: r for r in read_jsonl(OUT / "mood_pool.jsonl")}, "single_pass")
    assert not errors, errors
    leaked = [r["id"] for r in mood.values() if r in blocked]
    assert not leaked, leaked
    write_jsonl(OUT / "extra_dev.jsonl", dev)
    train = [r for r in extra if r["id"] not in ids] + list(mood.values())
    write_jsonl(OUT / "extra_train.jsonl", train)

    lines = [json.loads(x) for x in (RAW / "roman_urdu_parl/clean_first40MB.jsonl").read_bytes().split(b"\n")[:-1]]
    roman = {clean(x["ur"]): clean(x["roman"]) for x in lines}
    fit, none, neutral = corpus_labels()
    seen, out, count = NearDuplicates([], 0.8), [], Counter()

    def keep(rec, group, limit):
        if count[group] >= limit or not 4 <= len(rec["tokens"]) <= 40 or rec in blocked or rec in seen:
            return
        seen.add(rec)
        count[group] += 1
        out.append(validate({**rec, "id": f"{group}-{count[group]:05d}"}))

    cands = [label(c) for c in candidates()]
    # Dashboard demo: language and (stressor, emotion) pairs only, no text.
    demo = [{"week": None, "lang": r["lang"], "concerns": stressor_pairs(r)} for r in cands]
    write_jsonl(OUT / "demo_records.jsonl", [d for d in demo if d["concerns"]])
    rng.shuffle(cands)
    # Sentences where the rules found a cause first; they carry the most role information.
    cands.sort(key=lambda r: not any(a[0] == "CAUSE" for f in r["frames"] for a in f["args"]))
    for r in cands:
        if not r["frames"]:
            continue
        ok = fit.get(r["text"]) if r["source"] in ("RUEmoCorp", "GoEmotions") else None
        if ok is not None and any(f["sense"] not in ok for f in r["frames"]):
            count["dropped: corpus label disagrees"] += 1
            continue
        pair = roman.get(r["text"]) if r["lang"] == "ur" else None
        toks = tokenize(pair) if pair else []
        if r["lang"] == "ur" and len(toks) == len(r["tokens"]) and count["silver-ur2ru"] < 1200 and rng.random() < 0.5:
            t = respell(toks, rng)
            keep({**r, "lang": "ru", "text": " ".join(t), "tokens": t, "source": r["source"] + " (transferred)"}, "silver-ur2ru", 1200)
        else:
            keep(r, "silver-" + r["lang"], 1500)

    emo = {l: set(d) for l, d in LEX.items()}

    def negative(lang, source, text, group, limit):
        toks = tokenize(text)
        if detect_lang(text) == lang and not CRISIS.search(text):
            rec = {"lang": lang, "source": source, "text": text, "tokens": toks, "frames": [], "label_source": "neutral"}
            low = [t.lower() for t in toks]
            # A neutral sentence may contain an emotion word only inside a fixed phrase, which the rules skip.
            if not emo[lang] & set(low) or (lang == "ur" and not label(rec)["frames"]):
                keep(rec, group, limit)

    rng.shuffle(none), rng.shuffle(neutral), rng.shuffle(lines)
    for t in none:
        negative("ru", "RUEmoCorp", t, "neutral-ru", 900)
    for t in neutral:
        negative("en", "GoEmotions", t, "neutral-en", 450)
    for block in (RAW / "up_english/train.conllu").read_text(encoding="utf8").split("\n\n")[:6000]:
        m = re.search(r"# text = (.*)", block)
        if m:
            negative("en", "UniversalPropBank-EWT", clean(m.group(1)), "neutral-en-ewt", 350)
    for x in lines:
        u = clean(x["ur"])
        phrase = bool(emo["ur"] & set(u.split()))
        negative("ur", "Roman-Urdu-Parl", u, "phrase-ur" if phrase else "neutral-ur", 200 if phrase else 700)
        if not phrase and count["neutral-ur2ru"] < 300:
            t = respell(tokenize(clean(x["roman"])), rng)
            negative("ru", "Roman-Urdu-Parl", " ".join(t), "neutral-ur2ru", 300)
    rng.shuffle(out)

    # Emotion and mood corpus: a rule label is kept only if the corpus names a fitting emotion for the sentence. It comes
    # last and has its own random numbers, so leaving it out (train.py --no-mood) changes nothing else in the file.
    mix, moods, n = random.Random(7), list(mood_rows()), len(out)
    mix.shuffle(moods)
    by_hand = NearDuplicates(mood.values())
    for text, emotion in moods:
        rec = label({"id": "", "lang": "ru", "source": MOOD, "text": text, "tokens": tokenize(text), "frames": []})
        if rec in by_hand:
            continue
        if rec["frames"] and all(f["sense"] in MOOD_FIT.get(emotion, ()) for f in rec["frames"]):
            keep(rec, "silver-ru-mood", 500)
        elif emotion == "Neutral" and not FEELING.search(text):
            negative("ru", MOOD, text, "neutral-ru-mood", 300)
    added = out[n:]
    del out[n:]
    for r in added:
        out.insert(mix.randrange(len(out) + 1), r)
    write_jsonl(OUT / "silver_train.jsonl", out)
    stats = json.loads((OUT / "stats.json").read_text())
    stats = {k: v for k, v in stats.items() if not k.startswith(("silver", "extra", "train_groups"))}
    stats["extra_train"], stats["extra_dev"], stats["extra_train_mood"] = [len(train)], [len(dev)], [len(mood)]
    stats["train_groups"] = dict(sorted(count.items()))
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
