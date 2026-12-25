"""Tokenisation and script/language detection for English, Roman Urdu and Urdu."""
import re

MARKS = "\u0610-\u061a\u064b-\u065f\u0670"
TOKEN = re.compile(rf"[\w{MARKS}]+(?:['’][\w{MARKS}]+)*|[^\w\s]")
ROMAN_HINTS = set(
    "hai hain ho hun hoon tha thi mein mujhe mujhy mera meri mere ka ki ke ko se sy ne nahi nhi nai kya kyun "
    "aur yaar bhai bohat bohot bahut raha rahi rahe gaya gayi ab bhi to toh wo woh ye yeh kar karo apna apne apni"
    .split())


def tokenize(text):
    return [m.group() for m in TOKEN.finditer(text)]


def token_spans(text):
    return [(m.group(), m.start(), m.end()) for m in TOKEN.finditer(text)]


def detect_lang(text):
    """Return 'ur' (Urdu script), 'ru' (Roman Urdu) or 'en'."""
    letters = [c for c in text if c.isalpha()]
    if letters and sum("\u0600" <= c <= "\u06ff" for c in letters) / len(letters) > 0.5:
        return "ur"
    words = [w.lower() for w in tokenize(text) if w.isalpha()]
    hits = sum(w in ROMAN_HINTS for w in words)
    return "ru" if words and hits / len(words) >= 0.12 else "en"


# Words used in both languages ("to", "is", "main") are in neither list.
ROMAN_ONLY = (ROMAN_HINTS - {"to", "so"}) | set(
    "mai mujhay mujy hum tum aap ap uska uski unka isliye liye lye hy h hen tha thay thi thin hoga hogi hota "
    "hoti kuch kch koi sab bas zyada ziada boht bht buht lag lagta lagti laga raha rha rhi rhe karna krna karta karti karni krni "
    "chahta chahti chahiye kyunke kyunki kyu kaise kese kahan kab apny humein hamein ghar wajah dil jaa jana jaunga jaungi "
    "lunga lungi dunga dungi loon doon khud khudkushi zindagi marna mar jeena nahin bilkul wala wali walay dar darr".split())
ENGLISH_ONLY = set(
    "the a an i i'm i've my myself am are was were be been and but of for with about from this that it it's on at "
    "don't does did not no can can't have has had will would want feel feeling because very really just you your he she "
    "they we his her their what how when why if all any more".split())


def message_lang(text):
    """Language of a message typed into the app.

    `detect_lang` chose the dataset sentences and stays as it was, so the labelled files can be rebuilt. It takes short
    English messages with the word "to" for Roman Urdu, so the app also weighs English words against Roman Urdu ones.
    """
    if detect_lang(text) == "ur":
        return "ur"
    words = [w.lower().replace("\u2019", "'") for w in tokenize(text)]
    roman, english = sum(w in ROMAN_ONLY for w in words), sum(w in ENGLISH_ONLY for w in words)
    return "ru" if roman > english else "en" if english > roman else detect_lang(text)
