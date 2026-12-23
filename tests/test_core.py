import copy

import pytest

from sukoon.evaluate import agreement, evaluate
from sukoon.rules import predict_text
from sukoon.schema import validate
from sukoon.text import detect_lang, tokenize


def rec(frames, id="1", lang="en"):
    return {"id": id, "lang": lang, "tokens": "I am very worried about my exams".split(), "frames": frames}


GOLD = rec([{"pred": [3, 4], "sense": "STRESS",
             "args": [["EXPERIENCER", 0, 1], ["INTENSITY", 2, 3], ["CAUSE", 5, 7]]}])


def score(pred):
    return evaluate([GOLD], [pred], bootstrap=0)["all"]


def test_perfect():
    r = score(GOLD)
    assert r["args_strict"]["f1"] == r["predicate_id"]["f1"] == r["frame_exact"] == 1


def test_wrong_sense_only_hurts_strict():
    p = copy.deepcopy(GOLD)
    p["frames"][0]["sense"] = "FEAR"
    r = score(p)
    assert r["args_conll05"]["f1"] == 1 and r["args_strict"]["f1"] == 0 and r["sense_accuracy"] == 0


def test_missed_predicate_loses_all_arguments():
    r = score(rec([]))
    assert r["args_conll05"] == {"p": 0, "r": 0, "f1": 0, "gold": 3, "pred": 0}


def test_partial_span():
    p = copy.deepcopy(GOLD)
    p["frames"][0]["args"][2] = ["CAUSE", 6, 7]
    r = score(p)
    assert r["args_strict"]["f1"] == pytest.approx(2 / 3) and r["args_partial"]["f1"] == 1


def test_missing_and_unknown_ids():
    assert evaluate([GOLD], [], bootstrap=0)["all"]["predicate_id"]["r"] == 0
    with pytest.raises(ValueError):
        evaluate([GOLD], [rec([], id="zzz")])


def test_agreement():
    a = agreement([GOLD], [GOLD])
    assert a["token_kappa"] == 1 and a["argument_strict_f1"] == 1


def test_validate_rejects_overlap():
    with pytest.raises(ValueError):
        validate(rec([{"pred": [3, 4], "sense": "STRESS", "args": [["CAUSE", 3, 5]]}]))


@pytest.mark.parametrize("text,lang", [
    ("I am worried about my exams", "en"), ("mujhe exams ki wajah se bohat tension hai", "ru"),
    ("مجھے امتحان کی وجہ سے بہت پریشانی ہے", "ur")])
def test_rules_same_frame_in_three_languages(text, lang):
    r = predict_text(text)
    assert detect_lang(text) == r["lang"] == lang
    f = r["frames"][0]
    got = {role: " ".join(r["tokens"][s:e]) for role, s, e in f["args"]}
    assert f["sense"] == "STRESS" and "EXPERIENCER" in got
    assert got["CAUSE"] in ("my exams", "exams", "امتحان")


def test_urdu_diacritics_stay_in_word():
    assert tokenize("مُجھے ڈر ہے۔") == ["مُجھے", "ڈر", "ہے", "۔"]
