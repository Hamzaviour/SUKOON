"""Text in, emotion frames out: sentence split, SRL, stressor type. Used by the app."""
import re
from pathlib import Path

from .rules import label
from .safety import high_risk
from .schema import NEGATIVE, stressor_type
from .text import message_lang, token_spans

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIRS = [ROOT / "models/best", ROOT / "models/xlmr"]
MAX_TOKENS = 60


def sentences(text):
    """Split into sentence records that remember their place in the text. Very long sentences are cut."""
    out = []
    for m in re.finditer(r"[^.!?۔؟\n]+(?:[.!?۔؟]+|\n|$)", text):
        toks = [(t, s + m.start(), e + m.start()) for t, s, e in token_spans(m.group())]
        for i in range(0, len(toks), MAX_TOKENS):
            part = toks[i:i + MAX_TOKENS]
            if any(c.isalnum() for t, _, _ in part for c in t):
                out.append({"id": str(len(out)), "tokens": [t for t, _, _ in part], "offsets": [(s, e) for _, s, e in part],
                            "lang": message_lang(text), "frames": []})
    return out


def is_concern(sense, negated):
    """'worried' and 'not happy' are concerns; 'not worried' and 'happy' are not."""
    return (sense in NEGATIVE and not negated) or (sense == "JOY" and negated)


def frame_stressor(tokens, frame):
    """The kind of stressor behind a concern, or None if the frame is not a concern."""
    if not is_concern(frame["sense"], any(a[0] == "NEG" for a in frame["args"])):
        return None
    cause = [t for role, s, e in frame["args"] if role == "CAUSE" for t in tokens[s:e]]
    return stressor_type(cause) if cause else "not stated"


def stressor_pairs(rec):
    pairs = {(frame_stressor(rec["tokens"], f), f["sense"]) for f in rec["frames"]}
    return [list(p) for p in sorted(p for p in pairs if p[0])]


class Analyser:
    """Uses the trained model if one is present, otherwise the rule baseline."""

    def __init__(self, dirs=None):
        path = next((d for d in (MODEL_DIRS if dirs is None else dirs) if (d / "model.pt").exists()), None)
        self.engine = f"XLM-R model ({path.name})" if path else "rule baseline"
        self.model = None
        if path:
            from .model import load
            self.model, self.tok = load(path)

    def __call__(self, text):
        lang = message_lang(text)
        if high_risk(text):
            return {"lang": lang, "high_risk": True, "frames": []}
        recs = sentences(text)
        if self.model and recs:
            from .model import predict
            recs = predict(self.model, self.tok, recs)
        else:
            recs = [label(r) for r in recs]
        frames = []
        for r in recs:
            def span(s, e):
                a, b = r["offsets"][s][0], r["offsets"][e - 1][1]
                return {"start": a, "end": b, "text": text[a:b]}
            for f in r["frames"]:
                roles = [{"role": role, **span(s, e)} for role, s, e in f["args"]]
                stressor = frame_stressor(r["tokens"], f)
                frames.append({"sense": f["sense"], "pred": span(*f["pred"]), "roles": roles,
                               "concern": stressor is not None, "stressor": stressor})
        return {"lang": lang, "high_risk": False, "frames": frames}
