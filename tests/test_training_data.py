import pytest

from sukoon.build_dataset import CRISIS, OUT
from sukoon.dedup import NearDuplicates
from sukoon.evaluate import read_jsonl
from sukoon.rules import predict_text
from sukoon.schema import validate
from sukoon.text import tokenize
from sukoon.train import dev_score, false_alarms


def rec(text):
    return {"tokens": tokenize(text)}


def test_near_duplicates_catches_small_edits():
    nd = NearDuplicates([rec("yaar paper ke din protest tha, exam hall nahi pohancha")])
    assert rec("yaar paper ke din protest thaa exam hall nahi pohancha") in nd
    assert rec("kal class ka time das bajay hai") not in nd


@pytest.mark.parametrize("name", ["silver_train", "extra_train", "extra_dev"])
def test_no_test_sentence_in_training_files(name):
    test = NearDuplicates(read_jsonl(OUT / "gold_pool.jsonl") + read_jsonl(OUT / "propbank_test.jsonl"))
    rows = read_jsonl(OUT / f"{name}.jsonl")
    assert rows and not [r["id"] for r in rows if validate(r) in test]


def test_dev_and_train_do_not_overlap():
    dev = NearDuplicates(read_jsonl(OUT / "extra_dev.jsonl"))
    assert not [r["id"] for n in ("extra_train", "silver_train") for r in read_jsonl(OUT / f"{n}.jsonl") if r in dev]


def test_rules_skip_fixed_phrases():
    assert not predict_text("خوش آمدید عمر صاحب")["frames"]
    assert predict_text("میں بہت خوش ہوں")["frames"][0]["sense"] == "JOY"


def test_dev_score_and_false_alarms():
    frame = {"pred": [0, 1], "sense": "JOY", "args": [["CAUSE", 1, 2]]}
    gold = [{"id": "1", "lang": "en", "tokens": ["a", "b"], "frames": [frame]},
            {"id": "2", "lang": "ur", "tokens": ["a", "b"], "frames": []}, {"id": "3", "lang": "ur", "tokens": ["a", "b"], "frames": [frame]}]
    assert dev_score(gold, gold) == 1.0
    noisy = [{**g, "frames": [frame]} for g in gold]
    assert false_alarms(gold, noisy)["ur"] == {"sentences": 1, "false_alarms": 1, "rate": 1.0}


def test_mood_corpus_is_used_with_checked_labels():
    rows = [r for n in ("silver_train", "extra_train") for r in read_jsonl(OUT / f"{n}.jsonl") if r["source"] == "RomanUrduMood"]
    assert len(rows) > 400 and {r["lang"] for r in rows} == {"ru"}
    assert not [r["id"] for r in rows if CRISIS.search(r["text"])]
    by_hand = NearDuplicates([r for r in rows if r["id"].startswith("m-ru-")])
    assert not [r["id"] for r in rows if not r["id"].startswith("m-ru-") and r in by_hand]
    ids = [r["id"] for n in ("silver_train", "extra_train", "extra_dev") for r in read_jsonl(OUT / f"{n}.jsonl")]
    assert len(ids) == len(set(ids))
