"""Automated tests for StudyPulse AI's NLP, Adaptive Tutor, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import database as db
from backend.ai_engine.adaptive import compute_ucb1_scores, select_next_question, update_bkt_mastery
from backend.ai_engine.nlp import analyze_lecture, answer_question
from backend.main import SAMPLE_LECTURE_SEGMENTS, app
from backend.video_processor import _fetch_supadata_transcript, extract_youtube_id


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test_studypulse.db")
    db.init_db()
    return tmp_path / "test_studypulse.db"


def test_youtube_id_extraction():
    assert extract_youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_id("https://youtu.be/dQw4w9WgXcQ?t=42") == "dQw4w9WgXcQ"
    assert extract_youtube_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_id("not-a-valid-url") is None


def test_supadata_transcript_parsing(monkeypatch: pytest.MonkeyPatch):
    import json
    import urllib.request

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "lang": "en",
                    "content": [
                        {"text": "Hello AI class.", "offset": 1500, "duration": 2000},
                        {"text": "[Music]", "offset": 3500, "duration": 1000},
                        {"text": "A-Star uses heuristics.", "offset": 5000, "duration": 2500},
                    ],
                }
            ).encode("utf-8")

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=20: FakeResponse())
    parsed = _fetch_supadata_transcript("dQw4w9WgXcQ", "fake-key")
    assert parsed is not None
    assert parsed["method"] == "supadata-api"
    assert parsed["raw_text"] == "Hello AI class. A-Star uses heuristics."
    assert parsed["segments"][0]["start"] == 1.5
    assert parsed["segments"][1]["start"] == 5.0


def test_nlp_pipeline_and_qa():
    raw_text = " ".join(s["text"] for s in SAMPLE_LECTURE_SEGMENTS)
    analysis = analyze_lecture("AI Lecture", raw_text, SAMPLE_LECTURE_SEGMENTS)

    assert len(analysis["summary"]) >= 3
    assert len(analysis["keyphrases"]) >= 4
    assert len(analysis["definitions"]) >= 2
    assert len(analysis["chapters"]) >= 2
    assert len(analysis["flashcards"]) >= 3
    assert len(analysis["mcqs"]) >= 3
    assert analysis["ai_explainability"]["iterations_to_converge"] >= 1

    qa = answer_question("What is an admissible heuristic?", analysis["sentences"])
    assert qa["matches"], "Expected at least one matching sentence"
    assert "admissible" in qa["answer"].lower()


def test_bkt_and_ucb1_adaptive_logic():
    correct_step = update_bkt_mastery(0.25, is_correct=True)
    wrong_step = update_bkt_mastery(0.25, is_correct=False)
    assert correct_step["updated_mastery"] > 0.25
    assert wrong_step["updated_mastery"] < correct_step["updated_mastery"]

    states = [
        {"topic": "A* Search", "mastery": 0.85, "attempts": 4, "correct_count": 4},
        {"topic": "TextRank", "mastery": 0.25, "attempts": 0, "correct_count": 0},
    ]
    ranking = compute_ucb1_scores(states)
    assert ranking[0]["topic"] == "TextRank"

    mcqs = [
        {"id": "q1", "topic": "A* Search", "question": "Q1", "options": ["A", "B", "C", "D"], "correct_answer": "A"},
        {"id": "q2", "topic": "TextRank", "question": "Q2", "options": ["A", "B", "C", "D"], "correct_answer": "B"},
    ]
    picked = select_next_question(mcqs, states, answered_ids=[])
    assert picked["question"]["id"] == "q2"


def test_fastapi_end_to_end(isolated_db):
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        sample = client.post("/api/ingest/sample")
        assert sample.status_code == 200
        lec_id = sample.json()["lecture_id"]

        next_q = client.post(f"/api/lectures/{lec_id}/quiz/next", json={"answered_ids": []})
        assert next_q.status_code == 200
        q = next_q.json()["question"]
        assert q is not None

        ans = client.post(
            f"/api/lectures/{lec_id}/quiz/answer",
            json={"question_id": q["id"], "selected_answer": q["correct_answer"]},
        )
        assert ans.status_code == 200
        assert ans.json()["is_correct"] is True
        assert ans.json()["bkt_update"]["updated_mastery"] > ans.json()["bkt_update"]["prior"]

        qa = client.post(f"/api/lectures/{lec_id}/qa", json={"question": "How does UCB1 work?"})
        assert qa.status_code == 200
        assert len(qa.json()["matches"]) >= 1

        md = client.get(f"/api/lectures/{lec_id}/export")
        assert md.status_code == 200
        assert "# Intro to AI" in md.text

        # Test frontend static page serving
        home = client.get("/")
        assert home.status_code == 200
        assert "StudyPulse AI" in home.text

        # Test text ingestion
        txt_resp = client.post(
            "/api/ingest/text",
            json={
                "title": "Decision Trees",
                "text": (
                    "Decision Tree Learning is defined as a supervised classification method that splits data using information gain. "
                    "Entropy measures impurity in a dataset. Information gain selects the attribute that reduces entropy the most. "
                    "Pruning prevents overfitting by removing branches with low validation accuracy."
                ),
            },
        )
        assert txt_resp.status_code == 200
        txt_id = txt_resp.json()["lecture_id"]

        # Test file upload ingestion (.txt)
        up_resp = client.post(
            "/api/ingest/upload",
            files={"file": ("notes.txt", b"Gradient Descent is an optimization algorithm that minimizes loss. Backpropagation computes gradients across neural network layers. Activation functions introduce non-linearity.", "text/plain")},
            data={"title": "Neural Nets"},
        )
        assert up_resp.status_code == 200
        up_id = up_resp.json()["lecture_id"]

        # Delete created lectures
        assert client.delete(f"/api/lectures/{txt_id}").status_code == 200
        assert client.delete(f"/api/lectures/{up_id}").status_code == 200
