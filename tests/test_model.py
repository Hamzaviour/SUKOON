from sukoon.model import ARG_LABELS, bio_spans, examples, mark


def test_mark_and_labels_line_up():
    rec = {"tokens": ["I", "fear", "big", "exams"], "frames": [{"pred": [1, 2], "sense": "FEAR",
           "args": [["EXPERIENCER", 0, 1], ["CAUSE", 2, 4]]}]}
    (_, _, p), (_, words, y) = examples(rec)
    assert [bool(i) for i in p] == [False, True, False, False]
    assert words == ["I", "<p>", "fear", "</p>", "big", "exams"] == mark(rec["tokens"], [1, 2])[0]
    assert [ARG_LABELS[i] if i >= 0 else "-" for i in y] == ["B-EXPERIENCER", "-", "O", "-", "B-CAUSE", "I-CAUSE"]


def test_bio_spans():
    assert bio_spans(["B-CAUSE", "I-CAUSE", "B-CAUSE", "O", "I-TIME"]) == [["CAUSE", 0, 2], ["CAUSE", 2, 3], ["TIME", 4, 5]]
