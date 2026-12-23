import pandas as pd
import pytest

from sukoon.import_gold import find, parse
from sukoon.schema import ROLES


def test_sheet_round_trip(tmp_path):
    toks = "mujhe exams ki wajah se bohat tension hai".split()
    pool = {"x": {"id": "x", "lang": "ru", "tokens": toks}}
    base = {"id": "x", "predicate": "tension", "sense": "STRESS", **{r.lower(): "" for r in ROLES}}
    p = tmp_path / "a.xlsx"
    pd.DataFrame([{**base, "experiencer": "mujhe", "cause": "exams", "intensity": "bohat"}]).to_excel(p, index=False)
    recs, err = parse(p, pool)
    assert not err
    assert recs["x"]["frames"] == [{"pred": [6, 7], "sense": "STRESS",
                                    "args": [["EXPERIENCER", 0, 1], ["CAUSE", 1, 2], ["INTENSITY", 5, 6]]}]
    pd.DataFrame([{**base, "cause": "fees"}]).to_excel(p, index=False)
    assert "row 2" in parse(p, pool)[1][0]


def test_find_picks_nearest():
    assert find("I hate it when I fail".split(), "I", 5, set()) == [4, 5]
    with pytest.raises(ValueError):
        find(["a"], "b", 0, set())
