"""Two-step neural SRL with one shared encoder.

Step 1 tags emotion predicates with their sense. Step 2 marks one predicate with <p> </p> and tags its arguments (BIO).
"""
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .schema import ROLES, SENSES

PRED_LABELS = ["O"] + SENSES
ARG_LABELS = ["O"] + [f"{b}-{r}" for r in ROLES for b in "BI"]
MARK = ["<p>", "</p>"]


class SRLModel(nn.Module):
    def __init__(self, name, config=None):
        super().__init__()
        self.enc = AutoModel.from_config(config) if config else AutoModel.from_pretrained(name)
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.heads = nn.ModuleDict({"pred": nn.Linear(h, len(PRED_LABELS)), "arg": nn.Linear(h, len(ARG_LABELS))})

    def forward(self, task, input_ids, attention_mask):
        return self.heads[task](self.drop(self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state))


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    tok.add_special_tokens({"additional_special_tokens": MARK})
    return tok


def examples(rec):
    """Training examples: (task, words, label ids). Markers get label -100, which the loss ignores."""
    toks = rec["tokens"]
    y = [0] * len(toks)
    for f in rec["frames"]:
        for i in range(*f["pred"]):
            y[i] = PRED_LABELS.index(f["sense"])
    yield "pred", toks, y
    for f in rec["frames"]:
        lab = [0] * len(toks)
        for role, s, e in f["args"]:
            for i in range(s, e):
                lab[i] = ARG_LABELS.index(("B-" if i == s else "I-") + role)
        yield "arg", *mark(toks, f["pred"], lab)


def mark(toks, pred, lab=None):
    s, e = pred
    lab = lab or [0] * len(toks)
    return toks[:s] + [MARK[0]] + toks[s:e] + [MARK[1]] + toks[e:], lab[:s] + [-100] + lab[s:e] + [-100] + lab[e:]


def encode(tok, words, max_len=192):
    """Return the encoding and the first sub-token position of every word (-1 if truncated or empty)."""
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=max_len)
    first = [-1] * len(words)
    for i, w in enumerate(enc.word_ids()):
        if w is not None and first[w] == -1:
            first[w] = i
    return enc["input_ids"], first


def pad(seqs, value):
    n = max(map(len, seqs))
    return torch.tensor([s + [value] * (n - len(s)) for s in seqs])


@torch.no_grad()
def tag(model, tok, task, sentences, device, batch=32):
    """Label id per word for each sentence."""
    model.eval()
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    out = [None] * len(sentences)
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        enc = [encode(tok, sentences[i]) for i in idx]
        ids = pad([e[0] for e in enc], tok.pad_token_id).to(device)
        am = pad([[1] * len(e[0]) for e in enc], 0).to(device)
        best = model(task, ids, am).argmax(-1).tolist()
        for i, (_, first), row in zip(idx, enc, best):
            out[i] = [row[p] if p >= 0 else 0 for p in first]
    return out


def bio_spans(labels):
    spans, cur = [], None
    for i, l in enumerate(labels + ["O"]):
        if cur and l != "I-" + cur[0]:
            spans.append([cur[0], cur[1], i])
            cur = None
        if l != "O" and cur is None:
            cur = (l[2:], i)
    return spans


def predict(model, tok, recs, device="cpu"):
    out, jobs = [], []
    for rec, ys in zip(recs, tag(model, tok, "pred", [r["tokens"] for r in recs], device)):
        frames, i = [], 0
        while i < len(ys):
            j = i + 1
            if ys[i]:
                while j < len(ys) and ys[j] == ys[i]:
                    j += 1
                frames.append({"pred": [i, j], "sense": PRED_LABELS[ys[i]], "args": []})
            i = j
        out.append({**rec, "frames": frames, "label_source": "model"})
        jobs += [(rec, f) for f in frames]
    if jobs:
        for (_, f), ys in zip(jobs, tag(model, tok, "arg", [mark(r["tokens"], f["pred"])[0] for r, f in jobs], device)):
            s, e = f["pred"]
            labs = [ARG_LABELS[y] for y in ys]
            labs = labs[:s] + ["O"] * (e - s) + labs[e + 2:]        # drop markers; a predicate cannot be an argument
            f["args"] = bio_spans(labs)
    return out


def save(model, tok, path, meta):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(path)
    model.enc.config.save_pretrained(path)
    # Half precision halves the file; load() copies the values back into 32-bit weights.
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, path / "model.pt")
    (path / "meta.json").write_text(json.dumps(meta, indent=2))


def load(path, device="cpu"):
    # mmap reads the weights from disk as they are copied, so memory never holds two full copies.
    model = SRLModel(None, AutoConfig.from_pretrained(path))
    model.load_state_dict(torch.load(Path(path) / "model.pt", map_location="cpu", weights_only=True, mmap=True))
    return model.to(device).eval(), AutoTokenizer.from_pretrained(path)
