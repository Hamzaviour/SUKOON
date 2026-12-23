"""SRL schema: one frame per emotion predicate.

A sentence record is a dict:
  {id, lang, source, text, tokens, frames, label_source}
A frame is {"pred": [start, end], "sense": SENSE, "args": [[ROLE, start, end], ...]}
Offsets are token indices; end is exclusive.
"""
SENSES = ["STRESS", "FEAR", "SADNESS", "ANGER", "DISGUST", "JOY", "SURPRISE"]
NEGATIVE = {"STRESS", "FEAR", "SADNESS", "ANGER", "DISGUST"}
# CAUSE is shown as "stressor" when the sense is negative.
ROLES = ["EXPERIENCER", "CAUSE", "TIME", "PLACE", "INTENSITY", "NEG"]
CORE = {"EXPERIENCER", "CAUSE"}

STRESSOR_TYPES = {
    "academic": "exam exams paper papers assignment assignments quiz viva result results gpa cgpa semester class classes "
                "thesis fyp degree professor teacher sir parhai padhai imtihan imtehan homework grade grades finals study "
                "studying university college school امتحان پرچہ نتیجہ سمسٹر پڑھائی استاد یونیورسٹی کالج سکول اسکول ڈگری",
    "financial": "fee fees money loan rent paisa paise paisay kharcha tuition scholarship kiraya فیس پیسے پیسہ خرچہ قرض کرایہ",
    "family": "parents family mother father mom dad ammi abbu ghar walidain shaadi rishta والدین امی ابو گھر خاندان شادی",
    "hostel": "hostel dorm roommate mess ہاسٹل",
    "career": "job jobs naukri interview career rejection internship berozgari نوکری ملازمت انٹرویو بیروزگاری",
    "relationship": "friend friends boyfriend girlfriend breakup dost dosti relationship دوست رشتہ",
    "health": "health sleep sick illness neend bimar bimari neend نیند بیمار بیماری صحت",
}
STRESSOR_TYPES = {k: set(v.split()) for k, v in STRESSOR_TYPES.items()}


def stressor_type(tokens):
    words = [t.lower() for t in tokens]
    scores = {k: sum(w in v for w in words) for k, v in STRESSOR_TYPES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else "other"


def validate(rec):
    """Raise ValueError if a record breaks the schema."""
    n = len(rec["tokens"])
    for f in rec["frames"]:
        spans = [("PRED", *f["pred"])] + [tuple(a) for a in f["args"]]
        if f["sense"] not in SENSES:
            raise ValueError(f"{rec['id']}: unknown sense {f['sense']}")
        used = set()
        for role, s, e in spans:
            if role != "PRED" and role not in ROLES:
                raise ValueError(f"{rec['id']}: unknown role {role}")
            if not 0 <= s < e <= n:
                raise ValueError(f"{rec['id']}: bad span {role} {s}-{e}")
            if used & set(range(s, e)):
                raise ValueError(f"{rec['id']}: overlapping span {role} {s}-{e}")
            used |= set(range(s, e))
    return rec
