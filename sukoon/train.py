"""Train the SRL model: optional warm-up on silver data, then fine-tuning on checked labels.

python -m sukoon.train --model xlm-roberta-base --out models/xlmr
Fine-tuning uses PropBank train, the extra Roman Urdu/Urdu sentences and a fresh sample of neutral sentences each epoch.
The best epoch is chosen on PropBank dev plus extra dev. PropBank test and the gold test set are scored once at the end.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from .build_dataset import GOLD, OUT
from .evaluate import evaluate, read_jsonl, table, write_jsonl
from .model import SRLModel, encode, examples, load, load_tokenizer, pad, predict, save
from .rules import label


def run_epoch(model, tok, recs, opt, sched, device, bs, rng, scaler):
    model.train()
    ex = [x for r in recs for x in examples(r)]
    batches = []
    for task in ("pred", "arg"):
        t = [e for e in ex if e[0] == task]
        rng.shuffle(t)
        batches += [(task, t[i:i + bs]) for i in range(0, len(t), bs)]
    rng.shuffle(batches)
    total = 0.0
    for task, b in batches:
        ids, labs = [], []
        for _, words, y in b:
            seq, first = encode(tok, words)
            lab = [-100] * len(seq)
            for p, v in zip(first, y):
                if p >= 0:
                    lab[p] = v
            ids.append(seq), labs.append(lab)
        am = pad([[1] * len(s) for s in ids], 0).to(device)
        with torch.autocast(device, enabled=device == "cuda", dtype=torch.float16 if device == "cuda" else None):
            logits = model(task, pad(ids, tok.pad_token_id).to(device), am)
        loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), pad(labs, -100).to(device).flatten())
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        total += loss.item()
    return total / len(batches)


def dev_score(gold, pred):
    """Mean over languages of (predicate-with-sense F1 + strict argument F1) / 2, so each language counts equally."""
    res = evaluate(gold, pred, bootstrap=0)
    langs = sorted({r["lang"] for r in gold})
    return sum(res[l]["predicate_with_sense"]["f1"] + res[l]["args_strict"]["f1"] for l in langs) / (2 * len(langs))


def false_alarms(gold, pred):
    """Share of neutral gold sentences where the system still reports an emotion, per language."""
    out = {}
    for lang in ["all"] + sorted({r["lang"] for r in gold}):
        rows = [bool(p["frames"]) for g, p in zip(gold, pred) if not g["frames"] and lang in ("all", g["lang"])]
        if rows:
            out[lang] = {"sentences": len(rows), "false_alarms": sum(rows), "rate": sum(rows) / len(rows)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--out", default="models/xlmr")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--silver-epochs", type=int, default=1)
    ap.add_argument("--silver-per-lang", type=int, default=1500, help="labelled silver sentences per language")
    ap.add_argument("--neutral", type=int, default=250, help="neutral sentences added to every fine-tuning epoch")
    ap.add_argument("--no-extra", action="store_true", help="leave out the extra Roman Urdu/Urdu training sentences")
    ap.add_argument("--no-mood", action="store_true", help="leave out everything from the Roman Urdu emotion and mood corpus")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="use only this many sentences per file (quick check of the code)")
    ap.add_argument("--no-weights", action="store_true", help="keep only scores and predictions")
    a = ap.parse_args()
    random.seed(a.seed), torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)

    train, dev, test = (read_jsonl(OUT / f"propbank_{s}.jsonl") for s in ("train", "dev", "test"))
    dev += read_jsonl(OUT / "extra_dev.jsonl")
    extra = [] if a.no_extra else read_jsonl(OUT / "extra_train.jsonl")
    rows = read_jsonl(OUT / "silver_train.jsonl")
    if a.no_mood:
        extra, rows = ([r for r in x if r["source"] != "RomanUrduMood"] for x in (extra, rows))
    neutral = [r for r in rows if not r["frames"]]
    silver = [r for l in ("en", "ru", "ur") for r in [s for s in rows if s["frames"] and s["lang"] == l][:a.silver_per_lang]]
    if a.neutral:
        silver += neutral
    if a.limit:
        train, extra, neutral, silver = (x[:a.limit] for x in (train, extra, neutral, silver))

    tok = load_tokenizer(a.model)
    model = SRLModel(a.model)
    model.enc.resize_token_embeddings(len(tok))
    model.to(device)
    phases = [("silver", silver)] * a.silver_epochs
    phases += [("checked", train + 2 * extra + rng.sample(neutral, min(a.neutral, len(neutral)))) for _ in range(a.epochs)]
    steps = sum(sum(1 for r in recs for _ in examples(r)) // a.bs + 2 for _, recs in phases)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.02, (steps - s) / (steps - warm))))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    best, log = -1.0, []
    for i, (name, recs) in enumerate(phases):
        t = time.time()
        loss = run_epoch(model, tok, recs, opt, sched, device, a.bs, rng, scaler)
        f1 = dev_score(dev, predict(model, tok, dev, device))
        log.append({"epoch": i, "phase": name, "loss": loss, "dev_score": f1, "seconds": round(time.time() - t)})
        print(log[-1], flush=True)
        if f1 > best:
            best = f1
            save(model, tok, a.out, {"args": vars(a), "best_epoch": i, "dev_score": f1})

    model, tok = load(a.out, device)
    results = {}
    sets = {"propbank_test": test}
    if (GOLD / "gold_test.jsonl").exists():
        sets["gold"] = read_jsonl(GOLD / "gold_test.jsonl")
    for name, gold in sets.items():
        for system, pred in (("rules", [label(r) for r in gold]), ("model", predict(model, tok, gold, device))):
            res = evaluate(gold, pred)
            print(f"\n== {name} / {system}\n{table(res)}")
            alarms = false_alarms(gold, pred)
            print("false alarms on neutral sentences", alarms)
            results[f"{name}/{system}"] = {**res, "false_alarms": alarms}
            if system == "model":
                write_jsonl(f"{a.out}/pred_{name}.jsonl", pred)
    with open(f"{a.out}/results.json", "w") as f:
        json.dump({"args": vars(a), "dev_score": best, "log": log, "results": results}, f, indent=2)
    if a.no_weights:
        (Path(a.out) / "model.pt").unlink()


if __name__ == "__main__":
    main()
