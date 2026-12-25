import pytest
from fastapi.testclient import TestClient

from app import server
from sukoon import trends
from sukoon.pipeline import Analyser


@pytest.fixture
def client(monkeypatch, tmp_path):
    rules = Analyser(dirs=[])                               # the rule baseline, so the test is fast
    monkeypatch.setattr(server, "_load", lambda: rules)
    monkeypatch.setattr(trends.save, "__defaults__", (tmp_path / "c.jsonl",))
    monkeypatch.setattr(trends.load, "__defaults__", (tmp_path / "c.jsonl",))
    monkeypatch.delenv("SUKOON_COUNSELLOR_CODE", raising=False)
    return TestClient(server.app)


def test_analyse_returns_frames_and_fixed_support_text(client):
    r = client.post("/api/analyse", json={"text": "I am worried about my exams"}).json()
    assert r["frames"][0]["stressor"] == "academic" and r["message"].startswith("Thank you") and r["helplines"]


def test_high_risk_gets_only_the_fixed_message(client):
    r = client.post("/api/analyse", json={"text": "I am worried about exams and I want to die"}).json()
    assert r["high_risk"] and r["frames"] == [] and r["message"].startswith("You matter")
    assert "1122" in [h["number"] for h in r["helplines"]]
    assert client.post("/api/checkins", json={"text": "I want to die"}).status_code == 422


def test_neutral_text_gets_phone_numbers_but_no_support_text(client):
    r = client.post("/api/analyse", json={"text": "The library opens at nine"}).json()
    assert r["frames"] == [] and r["message"] is None and r["helplines"]


def test_checkins_store_no_text_and_small_groups_stay_hidden(client, tmp_path):
    for i in range(9):
        assert client.post("/api/checkins", json={"text": "I am worried about my exams"}).status_code == 201
    saved = (tmp_path / "c.jsonl").read_text()
    assert "academic" in saved and "worried" not in saved and "exams" not in saved
    assert client.get("/api/trends").json() == {"enough": False, "min_group": 10}
    client.post("/api/checkins", json={"text": "I am worried about my exams"})
    assert client.get("/api/trends").json()["stressor"]["rows"] == [{"key": "academic", "posts": 10}]
    assert client.get("/api/trends?lang=ur").json()["enough"] is False


def test_counsellor_code_protects_student_trends(client, monkeypatch):
    monkeypatch.setenv("SUKOON_COUNSELLOR_CODE", "abc")
    assert client.get("/api/trends").status_code == 401
    assert client.get("/api/trends", headers={"X-Counsellor-Code": "abc"}).status_code == 200
    assert client.get("/api/trends?source=demo").json()["enough"]


def test_bad_input_is_refused(client):
    assert client.post("/api/analyse", json={"text": ""}).status_code == 422
    assert client.post("/api/analyse", json={"text": "a" * 3001}).status_code == 422
    assert client.get("/api/trends?lang=xx").status_code == 422
