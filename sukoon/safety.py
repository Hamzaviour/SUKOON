"""Keyword safety net for high-risk text. It is deliberately broad and is not a crisis detector or a diagnosis.

When `high_risk` is true the app shows only the fixed message below and never an automatic analysis or reply.
"""
import re

_EN = [r"suicid\w*", r"kill(?:ing)? my ?self", r"kill me", r"end(?:ing)? (?:my|this) life", r"end it all", r"self[ -]?harm\w*",
       r"(?:hurt|hurting|cut|cutting|harm|harming) my ?self", r"(?:want|wanna|going|wish(?:ed)?)(?: to| i(?: was| were)?)? (?:die|dead)",
       r"better off (?:dead|without me)", r"(?:don'?t|do not|no longer) want to (?:live|be alive|exist|wake up)",
       r"no (?:reason|point) (?:to|in) liv(?:e|ing)", r"overdos\w*", r"(?:take|taking|took) my (?:own )?life",
       r"(?:life|living)(?: is|'s)?(?:n'?t| not) worth(?: living| it)?", r"poison(?:ing)? my ?self", r"hang(?:ing)? my ?self", r"rap(?:e|ed|ing)", r"sexual(?:ly)? (?:assault|abuse|harass)\w*"]
_RU = [r"ze+h[ae]?r (?:kha|khaa|pee|pi)\w*", r"marn[ae]y? (?:ja|laga|lagi|wala hoon|wali hoon)\w*", r"(?:phansi|phaansi) (?:le|laga|lay)\w*",
       r"kh?ud ?kh?u?sh?i", r"kh?ud ?kashi", r"apni ja+n (?:le|lay|de|day|lena|dena)\w*", r"ja+n (?:de|day|dena|dedun|le) (?:lun|loon|dun|doon|dunga|dungi|lunga|lungi|du|lu|di)",
       r"mar(?:na|ne|nay) (?:cha\w+|ka dil|ko dil)", r"mar ja(?:na|un|oon|on|aun|ana|oonga|oongi|unga|ungi|yn|ayn)\w*",
       r"(?:jeena|jina|jeene|jine|jinay|zinda rehna) (?:ka dil )?(?:nahi|nahin|nhi|nai|ni)", r"(?:jeena|jina|zinda rehna) \w+ (?:nahi|nahin|nhi|nai)",
       r"(?:nahi|nahin|nhi|nai) (?:jeena|jina|rehna zinda)", r"jeene ka (?:dil|mann?|faida) (?:nahi|nahin|nhi|nai)", r"zindagi (?:kh?atam|khatm)",
       r"kh?ud ko (?:kh?atam|khatm|nuqsan|maar|mar)\w*", r"(?:ziya|zia|zya)dati? (?:hui|ki gayi)|(?:ziya|zia|zya)dti (?:hui|ki gayi)"]
_UR = [r"زہر (?:کھا|پی)\w*", r"مرنے (?:جا|لگا|لگی|والا ہوں|والی ہوں)\w*", r"پھانسی (?:لے|لگا)\w*",
       "خودکشی", "خود کشی", r"اپنی جان (?:لے|لینا|دے|دینا)", r"جان دے (?:دوں|دینا)", r"مر(?:نا|نے) (?:چاہ|کا دل|کو دل)", r"مر جا(?:ؤں|نا|وں)",
       r"(?:جینا|زندہ رہنا) (?:\w+ )?نہیں", r"جینے کا (?:دل|فائدہ|من) نہیں", r"زندگی ختم", r"خود کو (?:ختم|نقصان|مار)", "زیادتی کا نشانہ"]
RISK = re.compile(r"(?<!\w)(?:" + "|".join(_EN + _RU + _UR) + r")(?!\w)", re.I)

# Checked on 24 Dec 2026 (see README). Check again before any real use: numbers and hours change.
HELPLINES = [
    ("Emergency: rescue and ambulance", "1122", "Any time, where the service operates"),
    ("Police emergency", "15", "Any time. In Punjab, press 7 for psychological support"),
    ("Taskeen (free phone support)", "0316 8275336", "Monday to Saturday, 11 am to 11 pm"),
    ("Rozan counselling helpline", "0800 22444", "Monday to Friday, 9:30 am to 5 pm. Also 0304 1111741"),
]
MESSAGE = {
    "en": "You matter, and you do not have to handle this alone. Please talk to a person now: your university counsellor, "
          "someone you trust, or one of the numbers below. If you are in danger, call 1122.",
    "ru": "Aap ahem hain, aur aap ko yeh akele nahi sehna. Abhi kisi insaan se baat karein: apni university ke counsellor se, "
          "kisi bharosay wale shakhs se, ya neeche diye gaye number par. Agar khatra ho to 1122 par call karein.",
    "ur": "آپ اہم ہیں، اور آپ کو یہ اکیلے نہیں سہنا۔ ابھی کسی انسان سے بات کریں: اپنی یونیورسٹی کے کونسلر سے، کسی بھروسے والے شخص سے، "
          "یا نیچے دیے گئے نمبر پر۔ اگر خطرہ ہو تو 1122 پر کال کریں۔",
}

# Shown under an ordinary result that mentions a worry. Fixed text, never generated.
SUPPORT = {
    "en": "Thank you for putting this into words. If it keeps weighing on you, your university counsellor can help.",
    "ru": "Yeh likhne ka shukriya. Agar yeh baat aap par bojh bani rahe to apni university ke counsellor se zaroor milein.",
    "ur": "یہ لکھنے کا شکریہ۔ اگر یہ بات آپ پر بوجھ بنی رہے تو اپنی یونیورسٹی کے کونسلر سے ضرور ملیں۔",
}


def high_risk(text):
    text = re.sub(r"\s+", " ", text.replace("’", "'"))
    return bool(RISK.search(text))
