"""Train the SRL model: optional warm-up on silver data, then fine-tuning on human PropBank labels.

python -m sukoon.train --model xlm-roberta-base --out models/xlmr
The best epoch is chosen on PropBank dev; PropBank test and the human gold set (if present) are scored once at the end.
"""
import argparse
import json
import random
import time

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--out", default="models/xlmr")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--silver-epochs", type=int, default=1)
    ap.add_argument("--silver-per-lang", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed), torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)

    train, dev, test = (read_jsonl(OUT / f"propbank_{s}.jsonl") for s in ("train", "dev", "test"))
    silver = read_jsonl(OUT / "silver_train.jsonl")
    # Prefer silver sentences where the rules found a cause; those carry the most role information.
    rng.shuffle(silver)
    silver.sort(key=lambda r: not any(x[0] == "CAUSE" for f in r["frames"] for x in f["args"]))
    silver = [r for l in ("en", "ru", "ur") for r in [s for s in silver if s["lang"] == l][:a.silver_per_lang]]

    tok = load_tokenizer(a.model)
    model = SRLModel(a.model)
    model.enc.resize_token_embeddings(len(tok))
    model.to(device)
    phases = [("silver", silver)] * a.silver_epochs + [("propbank", train)] * a.epochs
    steps = sum(sum(1 for r in recs for _ in examples(r)) // a.bs + 2 for _, recs in phases)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.02, (steps - s) / (steps - warm))))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    best, log = -1.0, []
    for i, (name, recs) in enumerate(phases):
        t = time.time()
        loss = run_epoch(model, tok, recs, opt, sched, device, a.bs, rng, scaler)
        f1 = evaluate(dev, predict(model, tok, dev, device), bootstrap=0)["all"]["args_strict"]["f1"]
        log.append({"epoch": i, "phase": name, "loss": loss, "dev_strict_f1": f1, "seconds": round(time.time() - t)})
        print(log[-1], flush=True)
        if f1 > best:
            best = f1
            save(model, tok, a.out, {"args": vars(a), "best_epoch": i, "dev_strict_f1": f1})

    model, tok = load(a.out, device)
    results = {}
    sets = {"propbank_test": test}
    if (GOLD / "gold_test.jsonl").exists():
        sets["gold"] = read_jsonl(GOLD / "gold_test.jsonl")
    for name, gold in sets.items():
        for system, pred in (("rules", [label(r) for r in gold]), ("model", predict(model, tok, gold, device))):
            results[f"{name}/{system}"] = evaluate(gold, pred)
            print(f"\n== {name} / {system}\n{table(results[f'{name}/{system}'])}")
            if system == "model":
                write_jsonl(f"{a.out}/pred_{name}.jsonl", pred)
    with open(f"{a.out}/results.json", "w") as f:
        json.dump({"log": log, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
