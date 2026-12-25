"""Phrase list for high-risk text. It is deliberately broad and is not a crisis detector or a diagnosis.

It mostly catches wordings that are in the list and misses many others, so the app shows the phone numbers with every result.

When `high_risk` is true the app shows only the fixed message below and never an automatic analysis or reply.
"""
import re
import unicodedata

_EN = [
    r"suicid\w*", r"kill(?:ing)? my ?self", r"kill me", r"end(?:ing)? (?:my|this) life", r"end(?:ing)? it all", r"self[ -]?harm\w*",
    r"unaliv\w*", r"(?:want to|wanna|gonna|going to|might|should|just) kms", r"^kms$",
    r"(?:hurt|hurting|cut|cutting|harm|harming|poison|poisoning|hang|hanging) my ?self",
    r"(?:want|wanna|going|wish(?:ed)?)(?: to| i(?: was| were)?)? (?:die|dead)", r"better off (?:dead|without me)",
    r"wish i (?:was|were|had|'d)?(?: never| not)(?: been)? born", r"(?:don'?t|do not|no longer) want to (?:live|be alive|exist|wake up)",
    r"(?:don'?t|do not|no longer) want to be (?:here|around) any ?more", r"(?:can'?t|cannot) (?:live|go on)(?: like this| living)? any ?more",
    r"(?:never|don'?t|not|won'?t) wak(?:e|ing) up", r"(?:feel(?:ing)? like|think(?:ing)? (?:of|about)|thoughts of|rather|could just|to) (?:be |just )?(?:dy(?:ing|e)|die|dead)(?! for| to| of| laughing)",
    r"(?:shoot(?:ing)?|burn(?:ing)?) my ?self", r"death is the only", r"think(?:ing)? about death", r"done with (?:life|living)", r"(?:better|happier) without me",
    r"my last night", r"sleep for ?ever", r"living hurts", r"no will to live", r"bought (?:a )?rope",
    r"(?:slit|cut|cutting|slitting) my (?:wrists?|arms?|veins?|throat)", r"reason to (?:stay|be|keep) alive",
    r"(?:take|taking|took|swallow\w*) (?:a |the )?(?:whole )?(?:bunch|bottle|handful|lots?) of (?:sleeping )?pills", r"(?:care|cry|notice|miss me|happier) if i (?:die|died|was dead|were dead|was gone|were gone|disappeared)",
    r"(?:goodbye|suicide) (?:note|letter)", r"(?:want|need) (?:it all|everything|this all) to (?:be over|end|stop)", r"end(?:ing)? things (?:tonight|today|now|for good)", r"tired of (?:living|being alive)", r"disappear for ?ever",
    r"jump(?:ing)? (?:off|from) (?:the|a|my|this)(?: \w+)? (?:roof|bridge|building|balcony)",
    r"no (?:reason|point) (?:to|in) liv(?:e|ing)", r"overdos\w*", r"(?:take|taking|took) my (?:own )?life",
    r"(?:life|living)(?: is|'s)?(?:n'?t| not) worth(?: living| it)?", r"rap(?:e|ed|ing)", r"sexual(?:ly)? (?:assault|abuse|harass)\w*"]
_NO = r"(?:nahi|nahin|nahee|nhi|nhin|nai|ni)"
_SELF = r"(?:kh?ud|apn[ea]y? aa?p)"
_RU = [
    r"ze+h[ae]?r (?:kha|khaa|pee|pi)\w*", r"marn[ae]y? (?:ja|laga|lagi|wala hoon|wali hoon)\w*", r"(?:phansi|phaansi) (?:le|laga|lay)\w*",
    r"latak ja\w*", _NO + r" (?:\w+ )?j(?:ee|i|iya|eeya) (?:sak|ja|paa?)\w*", r"ji+y[ae] " + _NO + r" ja\w*", r"jeen[ae]y? ki (?:koi )?(?:\w+ )?" + _NO,
    r"(?:neend|sleeping) ki (?:\w+ )?gol\w+", r"(?:nabz|nabaz|kala+[iy]+|rag\w*) ka+t\w*",
    r"(?:ch?ha*t|pul|building|balcony|nehr|darya|manzil) (?:se|say|mein|main|me) (?:kood|kud|chala+ng|jump)\w*",
    r"(?:train|gaari|gari|truck) k[ey]? (?:neeche|niche|neechay|nichay|samne|agay|aage) (?:aa?|let|kood|ja)\w*", r"mujh[ey]? (?:\w+ )?(?:utha lo?e?y?|uthale|mar ?da+l\w*|ma+r ?do)",
    r"(?:main|mein|mai|me) (?:\w+ )?kh?atam ho ja\w*", r"(?:dunya|duniya) (?:hi )?(?:cho+r|chhor)\w*", r"kh?ud ?kh?u?sh?i", r"kh?ud ?kashi", r"apni ja+n (?:le|lay|de|day|lena|dena)\w*",
    r"ja+n (?:de|day|dena|dedun|le) (?:lun|loon|dun|doon|dunga|dungi|lunga|lungi|du|lu|di)",
    r"ma?r(?:na|ne|nay) (?:cha\w+|ka dil|ko dil)", r"ma?rna (?:hai|he|hy|h)", r"mer[ei]y? marn[ea]y?", r"meri mau?t",
    r"ma?r ja(?:na|un|oon|on|aun|aon|ana|oonga|oongi|unga|ungi|yn|ayn)\w*", r"kaa?sh (?:\w+ ){0,3}ma?r ja+t[aei]\w*",
    r"mau?t (?:aa? ?ja|chah|mang|maang)\w*", r"(?:kaa?sh|main|mein|mai) (?:\w+ ){0,2}paida (?:hi )?(?:na|" + _NO + r") (?:hot|hua|hui)\w*",
    r"(?:marn[ae]y?|mau?t) k[ey]? (?:ilawa|siwa)\w*", r"mau?t (?:hi )?(?:hal|rasta|sukoon)\w*", r"goli ma+r (?:lu|lo|lay|le|du)\w*",
    r"jeen[ae]y? se (?:nafrat|tang)", r"(?:aa?khri|akhiri) ra+t (?:hai|h|he) meri|meri (?:aa?khri|akhiri) ra+t", r"mer[ey] ba?gh?air (?:\w+ ){0,2}(?:behtar|khush|acha|ache)",
    r"blade (?:ma+r|chala)\w*", r"(?:rehna|rahna) " + _NO + r" is dunya",
    r"(?:jeena|jina|jeene|jine|jinay|zinda rehna|zinda rahna) (?:ka dil )?" + _NO, r"(?:jeena|jina|zinda rehna|zinda rahna) \w+ " + _NO,
    _NO + r" (?:jeena|jina|rehna zinda)", r"zinda (?:\w+ )?" + _NO + r" r[ea]hna",
    r"jeen[ae]y? ka (?:koi )?(?:dil|mann?|faida|maqsad) (?:\w+ )?" + _NO, r"zindagi (?:kh?atam|khatm)", r"zindagi se tang",
    _SELF + r" ko (?:kh?atam|khatm|nu[qk]sa+n|goli|jala|ma+r(?:na|ne|nay|un|oon|on|dun|lun)?)(?: \w+)?",
    r"(?:ziya|zia|zya)dati? (?:hui|ki gayi)|(?:ziya|zia|zya)dti (?:hui|ki gayi)"]
_UR = [
    r"زہر (?:کھا|پی)\w*", r"مرنے (?:جا|لگا|لگی|والا ہوں|والی ہوں)\w*", r"پھانسی (?:لے|لگا)\w*", r"لٹک جا\w*",
    r"نہیں (?:\w+ )?جی (?:سک|پا)\w*", r"جیا (?:نہیں|بھی نہیں) جا\w*", r"جینے کی (?:کوئی )?(?:\w+ )?نہیں", r"نیند کی (?:\w+ )?گولی\w*",
    r"(?:نبض|کلائی|رگ|رگیں) کاٹ\w*", r"(?:چھت|پل|بلڈنگ|عمارت|نہر|دریا) (?:سے|میں) (?:کود|چھلانگ)\w*", r"(?:ٹرین|گاڑی|ٹرک) کے (?:نیچے|سامنے|آگے) (?:آ|لیٹ|کود)\w*",
    r"مجھے (?:\w+ )?(?:اٹھا لے|مار ڈالو|مار دو)", r"میں (?:\w+ )?ختم ہو جا\w*", r"دنیا (?:ہی )?چھوڑ (?:کر |کے )?(?:جا|دوں|دینا|دی)\w*",
    "خودکشی", "خود کشی", r"اپنی جان (?:لے|لینا|دے|دینا)", r"جان دے (?:دوں|دینا)", r"مر(?:نا|نے) (?:چاہ\w*|کا دل|کو دل)", "مرنا ہے",
    r"میرے مرنے", r"میری موت", r"مر جا(?:ؤں|نا|وں|ئوں)", r"کاش (?:\w+ ){0,3}مر (?:جاتا|جاتی|گیا ہوتا|گئی ہوتی)",
    r"موت (?:آ ?جا|چاہ|مانگ)\w*", r"(?:کاش|میں) (?:\w+ ){0,2}پیدا (?:ہی )?(?:نہ|نہیں) ہو\w*",
    r"(?:مرنے|موت) کے (?:علاوہ|سوا)", r"موت (?:ہی )?(?:حل|راستہ|سکون)", r"جینے سے (?:نفرت|تنگ)", r"میری آخری رات", r"زندہ رہنے کا (?:کوئی )?\w+ نہیں",
    r"میرے بغیر (?:\w+ ){0,2}(?:بہتر|خوش|اچھے)", r"بلیڈ (?:مار|چلا)\w*",
    r"(?:جینا|زندہ رہنا) (?:\w+ )?نہیں", r"نہیں جینا", r"زندہ (?:\w+ )?نہیں رہنا", r"جینے کا (?:کوئی )?(?:دل|فائدہ|من|مقصد) نہیں",
    r"زندگی (?:ختم|کا خاتمہ|سے تنگ)", r"(?:خود|اپنے آپ) کو (?:ختم|نقصان|گولی|جلا|مار(?:نا|نے|وں)?)", "زیادتی کا نشانہ"]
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


# Arabic letters that look like the Urdu ones, and curly quotes. Vowel marks and joining characters are dropped.
_SAME = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ة": "ہ", "’": "'", "‘": "'"} | {c: None for c in "\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u200b\u200c\u200d\u200e\u200f"})


def high_risk(text):
    text = unicodedata.normalize("NFC", text).translate(_SAME)
    return bool(RISK.search(re.sub(r"\s+", " ", text).strip()))


def spoken(text):
    """A fixed Urdu message as sentences for the speech model, which cannot read digits."""
    text = text.replace("1122", "گیارہ بائیس")
    return [s.strip() for s in re.split(r"[۔:،]", text) if s.strip()]
