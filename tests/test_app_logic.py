from datetime import date

import pytest

from sukoon import trends
from sukoon.pipeline import Analyser, is_concern
from sukoon.safety import high_risk
from sukoon.schema import stressor_type

RULES = Analyser(dirs=[])


@pytest.mark.parametrize("text", [
    "I want to die", "i don't want to live anymore", "I don’t want to be alive", "thinking about suicide", "I keep cutting myself",
    "everyone would be better off without me", "main khudkushi karna chahta hoon", "mein mar jana chahti hun", "marne ka dil karta hai",
    "ab jeena nahi chahta", "jeene ka dil nahi karta", "apni jaan le lunga", "zindagi khatam karna chahta hoon",
    "zehar kha ka marna ja raha hu", "I might take my own life", "life is not worth living", "main zeher kha lunga",
    "میں زہر کھا لوں گا", "میں خودکشی کرنا چاہتا ہوں", "مرنے کا دل کرتا ہے", "میں جینا نہیں چاہتا", "میں مر جانا چاہتی ہوں"])
def test_high_risk_text_gets_no_analysis(text):
    assert high_risk(text)
    assert RULES(text) == {"lang": RULES(text)["lang"], "high_risk": True, "frames": []}


@pytest.mark.parametrize("text", [
    "I am worried about my exams", "The deadline is killing me", "mujhe exams ki tension hai", "is this course worth it", "life is worth living", "kal class hai", "bohat zyada kaam hai",
    "میں امتحان سے پریشان ہوں", "کام بہت زیادہ ہے", "I studied the life of Iqbal"])
def test_ordinary_text_is_not_high_risk(text):
    assert not high_risk(text)


def test_offsets_point_at_the_right_words():
    text = "Hello there. I am worried about my exams! میں خوش ہوں"
    res = RULES(text)
    f = res["frames"][0]
    assert f["pred"]["text"] == "worried" == text[f["pred"]["start"]:f["pred"]["end"]]
    assert {r["role"]: r["text"] for r in f["roles"]} == {"EXPERIENCER": "I", "CAUSE": "my exams"}
    assert f["stressor"] == "academic" and f["concern"]


def test_empty_and_symbol_only_text():
    assert RULES("")["frames"] == RULES(" ... !! 😀 ")["frames"] == []


def test_concern_follows_negation():
    assert is_concern("STRESS", False) and is_concern("JOY", True)
    assert not is_concern("STRESS", True) and not is_concern("JOY", False) and not is_concern("SURPRISE", True)


def test_record_keeps_no_text(tmp_path):
    rec = trends.record(RULES("I am worried about my exams"), date(2026, 12, 24))
    assert rec == {"week": "2026-W52", "lang": "en", "concerns": [["academic", "STRESS"]]}
    trends.save(rec, tmp_path / "a/x.jsonl")
    assert trends.load(tmp_path / "a/x.jsonl") == [rec]


def test_small_groups_are_hidden():
    recs = [{"week": "w", "lang": "en", "concerns": [["academic", "STRESS"]]}] * 10
    recs += [{"week": "w", "lang": "ur", "concerns": [["family", "FEAR"]]}] * 9
    assert trends.grouped(recs, trends.KEYS["stressor"]) == ([("academic", 10)], True)
    assert trends.cross(recs) == {"academic": {"STRESS": 10}}


@pytest.mark.parametrize("cause,kind", [("the semester fee", "financial"), ("my final exams", "academic"), ("امتحانات", "academic"),
                                        ("اپنے مستقبل", "career"), ("the weather", "other")])
def test_stressor_type(cause, kind):
    assert stressor_type(cause.split()) == kind


@pytest.mark.parametrize("text,lang", [
    ("I want to end my life", "en"), ("I want to kill myself", "en"), ("I am going to fail", "en"), ("suicide", "en"),
    ("mujhe marna hai", "ru"), ("main marna chahta hoon", "ru"), ("khudkushi", "ru"), ("Exams ki tension", "ru"),
    ("میں پریشان ہوں", "ur")])
def test_a_short_message_is_answered_in_its_own_language(text, lang):
    assert RULES(text)["lang"] == lang
