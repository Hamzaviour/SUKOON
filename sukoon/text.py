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
