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
                "presentation project projects deadline deadlines marks lecture lectures course courses midterm mids attendance tuitions padhna parhna "
                "studying university college school امتحان پرچہ نتیجہ سمسٹر پڑھائی استاد یونیورسٹی کالج سکول اسکول ڈگری "
                "امتحانات امتحانوں پرچے پرچوں پیپر پیپرز نتیجے نتائج نمبر نمبرز سمیسٹر تعلیم کلاس پریزنٹیشن اسائنمنٹ حاضری",
    "financial": "fee fees money loan rent paisa paise paisay kharcha tuition scholarship kiraya mehngai mehngaai udhaar qarz karza afford فیس پیسے پیسہ خرچہ قرض کرایہ فیسیں فیسوں پیسوں اخراجات مہنگائی",
    "family": "parents family mother father mom dad ammi abbu ghar walidain shaadi rishta baap maa behen bhai abba amma wife husband biwi shohar bacha bache والدین امی ابو گھر خاندان شادی",
    "hostel": "hostel dorm roommate mess ہاسٹل",
    "career": "job jobs naukri interview career rejection internship berozgari berozgar mulazmat future mustaqbil unemployment نوکری ملازمت انٹرویو بیروزگاری مستقبل کیریئر",
    "relationship": "friend friends boyfriend girlfriend breakup dost dosti relationship doston dostoon girlfriends akelapan lonely دوست رشتہ",
    "health": "health sleep sick illness neend bimar bimari hospital doctor anxiety headache نیند بیمار بیماری صحت",
}
STRESSOR_TYPES = {k: set(v.split()) for k, v in STRESSOR_TYPES.items()}


def stressor_type(tokens):
    words = [t.lower() for t in tokens]
    scores = {k: sum(w in v for w in words) for k, v in STRESSOR_TYPES.items()}
    # On a tie money wins: "semester fee" and "hostel ka kiraya" are about paying.
    best = max(scores, key=lambda k: (scores[k], k == "financial"))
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
