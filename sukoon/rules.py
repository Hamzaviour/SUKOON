"""Rule-based SRL: the baseline system, also used to make silver (noisy) training labels."""
from .schema import validate
from .text import detect_lang, tokenize

LEX = {
    "en": {
        "STRESS": "stressed stressful stressing stress overwhelmed worried worry worrying anxious anxiety pressure exhausted tired tense burnout frustrated",
        "FEAR": "afraid scared scary fear terrified panic panicking nervous dread frightened",
        "SADNESS": "sad depressed depressing depression hopeless lonely upset disappointed heartbroken miserable crying cry regret hurt suffering suffer sorry",
        "ANGER": "angry furious hate annoyed annoying irritated mad pissed",
        "DISGUST": "disgusted disgusting gross sick",
        "JOY": "happy glad excited love enjoy proud pleased relieved grateful",
        "SURPRISE": "surprised shocked shocking amazed surprise"},
    "ru": {
        "STRESS": "tension stress pareshan preshan pareshaan pareshani preshani dabao pressure thak thaka thaki anxiety fikar fikr",
        "FEAR": "dar darr darta darti dara khauf khof ghabrahat ghabra khofzada",
        "SADNESS": "udaas udas dukh dukhi gham mayoos mayus rona rota roti depression depressed afsos akela akeli",
        "ANGER": "gussa ghussa gusa ghusa nafrat chir",
        "DISGUST": "ghin ghinn bezaar bezar",
        "JOY": "khush khushi pyar mazaa",
        "SURPRISE": "hairan heran hairaan hairat shock"},
    "ur": {
        "STRESS": "پریشان پریشانی دباؤ تناؤ ٹینشن فکر فکرمند تھک تھکاوٹ",
        "FEAR": "ڈر خوف خوفزدہ گھبراہٹ گھبرا ڈرتا ڈرتی",
        "SADNESS": "اداس دکھ دکھی غم غمگین مایوس مایوسی افسوس افسردہ رونا",
        "ANGER": "غصہ غصے نفرت ناراض",
        "DISGUST": "گھن بیزار کراہت",
        "JOY": "خوش خوشی مسرت",
        "SURPRISE": "حیران حیرت حیرانی"},
}
LEX = {l: {w: s for s, ws in d.items() for w in ws.split()} for l, d in LEX.items()}
EXP = {"en": "i i'm im i've we we're he she they you my me us him her them he's she's they're you're",
       "ru": "mujhe mujhy mjhe main hum humein hamein hume usay usey use unhe unhein tumhe tujhe mai me mera meri wo woh sab",
       "ur": "مجھے میں ہم ہمیں اسے انہیں انھیں وہ تمہیں سب"}
NEG = {"en": "not never no don't didn't isn't wasn't won't can't", "ru": "nahi nhi nai nahin mat na", "ur": "نہیں مت نہ"}
INT = {"en": "very so really extremely too quite super pretty totally deeply little", "ru": "bohat bohot bahut boht buhat bht itna itni itne zyada kafi",
       "ur": "بہت اتنا اتنی کافی زیادہ شدید انتہائی"}
TIME = {"en": "today tonight yesterday tomorrow now lately currently always", "ru": "aaj kal ab abhi hamesha roz raat subah aajkal",
        "ur": "آج کل اب ابھی ہمیشہ روز رات صبح"}
EXP, NEG, INT, TIME = ({l: set(w.split()) for l, w in d.items()} for d in (EXP, NEG, INT, TIME))
EN_CAUSE = {"about", "of", "because", "from", "by", "over", "with", "at", "that"}
STOP = set(".,!?;:…۔،؟\"()-") | {"and", "but", "so", "aur", "lekin", "magar", "اور", "لیکن", "مگر"}
POST = {"ru": {"se", "sy", "ka", "ki", "ke", "ko", "par", "pe"}, "ur": {"سے", "کا", "کی", "کے", "کو", "پر"}}
REASON = {"ru": [("wajah", "se"), ("wajah", "sy"), ("waja", "se"), ("waja", "sy")], "ur": [("وجہ", "سے")]}
# Fixed phrases where an emotion word carries no emotion ("welcome", "lucky", "school of thought", "blood pressure").
# {language: {word: (following words, preceding words)}}, taken from frequent phrases in the training pool.
IDIOM = {"en": {"pressure": ("", "blood high low"), "sick": ("leave", "")},
         "ru": {"pressure": ("", "blood"), "ghusa": ("hua", "andar mein"), "roti": ("khao kha khana khani", "ki do ek")},
         "ur": {"خوش": ("آمدید آمدیدی فہمی قسمت نصیب گوار اخلاق شکل ادا طبع گمان حال خبری بو نما نویس الحان", ""),
                "فکر": ("و", "و غور مکتبہ مکتب طبقہ"), "غم": ("گسار خوار", ""), "گھن": ("گرج", "ساتھ")}}
IDIOM = {l: {w: (set(n.split()), set(p.split())) for w, (n, p) in d.items()} for l, d in IDIOM.items()}


def _idiom(low, i, lang):
    after, before = IDIOM[lang].get(low[i], ((), ()))
    return (i + 1 < len(low) and low[i + 1] in after) or (i > 0 and low[i - 1] in before)


def _clause(low, i):
    s = i
    while s > 0 and low[s - 1] not in STOP:
        s -= 1
    e = i + 1
    while e < len(low) and low[e] not in STOP:
        e += 1
    return s, e


def label(rec):
    """Return a copy of rec with rule-predicted frames."""
    toks = rec["tokens"]
    lang = rec["lang"]
    low = [t.lower().replace("’", "'") for t in toks]
    frames, last = [], -1
    for i, w in enumerate(low):
        sense = LEX[lang].get(w)
        if not sense or i <= last or _idiom(low, i, lang):
            continue
        cs, ce = _clause(low, i)
        last = ce - 1                       # one frame per clause
        taken, args = {i}, []

        def add(role, s, e):
            if s < e and not taken & set(range(s, e)):
                taken.update(range(s, e))
                args.append([role, s, e])

        near = sorted(range(cs, ce), key=lambda j: abs(j - i))
        exp = next((j for j in near if j < i and low[j] in EXP[lang]), None)
        if exp is not None:
            add("EXPERIENCER", exp, exp + 1)
        for role, words in (("NEG", NEG), ("INTENSITY", INT), ("TIME", TIME)):
            j = next((j for j in near if low[j] in words[lang] and (role != "NEG" or abs(j - i) <= 3)
                      and (role != "INTENSITY" or abs(j - i) <= 2)), None)
            if j is not None:
                add(role, j, j + 1)
        if lang == "en":
            if i + 1 < ce and low[i + 1] in EN_CAUSE:
                s = i + 2
                if low[i + 1] == "because" and s < ce and low[s] == "of":
                    s += 1
                add("CAUSE", s, next((j for j in range(s, ce) if j in taken), ce))
        else:
            e = None
            for j in range(cs, i - 1):
                if (low[j], low[j + 1]) in REASON[lang]:
                    e = j - 1 if low[j - 1] in POST[lang] else j
            if e is None:
                k = i - 1
                while k > cs and k in taken:
                    k -= 1
                if k > cs and low[k] in POST[lang]:
                    e = k
            if e is not None and e > cs:
                s = e
                while s > cs and s - 1 not in taken:
                    s -= 1
                add("CAUSE", s, e)
        frames.append({"pred": [i, i + 1], "sense": sense, "args": sorted(args, key=lambda a: a[1])})
    return validate({**rec, "frames": frames, "label_source": "rules"})


def predict_text(text):
    return label({"id": "0", "lang": detect_lang(text), "source": "user", "text": text, "tokens": tokenize(text), "frames": []})
