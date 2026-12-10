"""FastAPI Backend for StudyPulse AI — Adaptive Study Tutor & Video-to-Notes Engine."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import database as db
from backend.ai_engine.adaptive import compute_ucb1_scores, select_next_question, update_bkt_mastery
from backend.ai_engine.nlp import analyze_lecture, answer_question
from backend.video_processor import extract_text_from_upload, fetch_youtube_transcript

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    yield


app = FastAPI(
    title="StudyPulse AI",
    description="100% Local Intro-to-AI Adaptive Study Tutor & Video-to-Notes Engine",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class YoutubeRequest(BaseModel):
    url: str = Field(..., min_length=5)
    title: str | None = None


class TextRequest(BaseModel):
    title: str = Field(..., min_length=2)
    text: str = Field(..., min_length=30)


class QARequest(BaseModel):
    question: str = Field(..., min_length=2)


class NextQuizRequest(BaseModel):
    answered_ids: list[str] = Field(default_factory=list)


class AnswerQuizRequest(BaseModel):
    question_id: str
    selected_answer: str


SAMPLE_LECTURE_SEGMENTS = [
    {
        "start": 0.0,
        "text": "Welcome to Introduction to Artificial Intelligence. Today we explore how intelligent agents search, reason under uncertainty, and learn from feedback.",
    },
    {
        "start": 18.0,
        "text": "Informed search is defined as a search strategy that uses problem-specific heuristic knowledge to find goal states more efficiently than uninformed search.",
    },
    {
        "start": 38.0,
        "text": "A-Star Search is a best-first algorithm that evaluates nodes by combining the exact path cost g(n) and the heuristic estimate h(n) to the goal.",
    },
    {
        "start": 60.0,
        "text": "An admissible heuristic is defined as a heuristic function that never overestimates the true cost to reach the nearest goal state.",
    },
    {
        "start": 82.0,
        "text": "In adversarial games like chess or Connect Four, Minimax Search assumes an optimal opponent and evaluates game trees using alpha-beta pruning to skip irrelevant branches.",
    },
    {
        "start": 108.0,
        "text": "Real-world environments also involve uncertainty. Bayesian Inference updates the probability of a hypothesis as new evidence becomes available using Bayes' theorem.",
    },
    {
        "start": 132.0,
        "text": "Bayesian Knowledge Tracing is a probabilistic model used in intelligent tutoring systems to estimate whether a student has mastered a skill after each practice attempt.",
    },
    {
        "start": 158.0,
        "text": "Finally, Reinforcement Learning trains an agent through rewards and penalties. Multi-Armed Bandit algorithms such as UCB1 balance exploration of new actions and exploitation of known rewards.",
    },
    {
        "start": 184.0,
        "text": "Meanwhile, Natural Language Processing uses TF-IDF and Cosine Similarity to represent documents as vectors and measure semantic relevance.",
    },
    {
        "start": 208.0,
        "text": "TextRank applies graph centrality similar to PageRank over sentence similarity matrices to extract the most informative sentences as study notes.",
    },
]


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": "local-ai-v1"}


@app.get("/api/lectures")
def get_lectures() -> dict[str, Any]:
    return {"lectures": db.list_lectures()}


@app.get("/api/lectures/{lecture_id}")
def get_lecture_detail(lecture_id: int) -> dict[str, Any]:
    lecture = db.get_lecture(lecture_id)
    if not lecture:
        raise HTTPException(status_code=404, detail="Lecture not found.")
    ucb_ranking = compute_ucb1_scores(lecture["topic_mastery"])
    lecture["ucb_ranking"] = ucb_ranking
    return lecture


@app.delete("/api/lectures/{lecture_id}")
def remove_lecture(lecture_id: int) -> dict[str, bool]:
    deleted = db.delete_lecture(lecture_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Lecture not found.")
    return {"deleted": True}


@app.post("/api/ingest/sample")
def ingest_sample_lecture() -> dict[str, Any]:
    raw_text = " ".join(s["text"] for s in SAMPLE_LECTURE_SEGMENTS)
    title = "Intro to AI: Search, Uncertainty & Learning (Sample Lecture)"
    analysis = analyze_lecture(title=title, raw_text=raw_text, segments=SAMPLE_LECTURE_SEGMENTS)
    analysis["ingestion_method"] = "built-in-sample"
    lecture_id = db.save_lecture(
        title=title,
        source_type="sample",
        source_ref="Demo AI Lecture",
        raw_text=raw_text,
        analysis=analysis,
    )
    return {"lecture_id": lecture_id, "lecture": db.get_lecture(lecture_id)}


@app.post("/api/ingest/youtube")
def ingest_youtube(payload: YoutubeRequest) -> dict[str, Any]:
    try:
        yt_data = fetch_youtube_transcript(payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not extract YouTube transcript/audio: {exc}",
        ) from exc

    raw_text = yt_data["raw_text"].strip()
    if len(raw_text.split()) < 15:
        raise HTTPException(status_code=400, detail="The extracted YouTube transcript was too short to analyze.")

    title = payload.title.strip() if payload.title and payload.title.strip() else yt_data["title"]
    analysis = analyze_lecture(title=title, raw_text=raw_text, segments=yt_data["segments"])
    analysis["ingestion_method"] = yt_data["method"]

    lecture_id = db.save_lecture(
        title=title,
        source_type="youtube",
        source_ref=yt_data["source_ref"],
        raw_text=raw_text,
        analysis=analysis,
    )
    return {"lecture_id": lecture_id, "lecture": db.get_lecture(lecture_id)}


@app.post("/api/ingest/upload")
async def ingest_upload(
    file: UploadFile = File(...),
    title: str = Form(default=""),
) -> dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    filename = file.filename or "uploaded_lecture"
    try:
        extracted = extract_text_from_upload(filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process file: {exc}") from exc

    raw_text = extracted["raw_text"].strip()
    if len(raw_text.split()) < 10:
        raise HTTPException(
            status_code=400,
            detail="Could not extract enough spoken or written words from this file.",
        )

    final_title = title.strip() or Path(filename).stem.replace("_", " ").replace("-", " ").title()
    analysis = analyze_lecture(title=final_title, raw_text=raw_text, segments=extracted["segments"])
    analysis["ingestion_method"] = extracted["method"]

    lecture_id = db.save_lecture(
        title=final_title,
        source_type="upload",
        source_ref=filename,
        raw_text=raw_text,
        analysis=analysis,
    )
    return {"lecture_id": lecture_id, "lecture": db.get_lecture(lecture_id)}


@app.post("/api/ingest/text")
def ingest_text(payload: TextRequest) -> dict[str, Any]:
    analysis = analyze_lecture(title=payload.title.strip(), raw_text=payload.text.strip(), segments=None)
    analysis["ingestion_method"] = "pasted-text"
    lecture_id = db.save_lecture(
        title=payload.title.strip(),
        source_type="text",
        source_ref="Pasted Lecture Notes",
        raw_text=payload.text.strip(),
        analysis=analysis,
    )
    return {"lecture_id": lecture_id, "lecture": db.get_lecture(lecture_id)}


@app.post("/api/lectures/{lecture_id}/qa")
def ask_lecture_question(lecture_id: int, payload: QARequest) -> dict[str, Any]:
    lecture = db.get_lecture(lecture_id)
    if not lecture:
        raise HTTPException(status_code=404, detail="Lecture not found.")
    sentences = lecture["analysis"].get("sentences", [])
    return answer_question(payload.question, sentences, top_k=3)


@app.post("/api/lectures/{lecture_id}/quiz/next")
def get_next_adaptive_question(lecture_id: int, payload: NextQuizRequest) -> dict[str, Any]:
    lecture = db.get_lecture(lecture_id)
    if not lecture:
        raise HTTPException(status_code=404, detail="Lecture not found.")
    mcqs = lecture["analysis"].get("mcqs", [])
    topic_states = lecture["topic_mastery"]
    return select_next_question(mcqs, topic_states, answered_ids=payload.answered_ids)


@app.post("/api/lectures/{lecture_id}/quiz/answer")
def submit_quiz_answer(lecture_id: int, payload: AnswerQuizRequest) -> dict[str, Any]:
    lecture = db.get_lecture(lecture_id)
    if not lecture:
        raise HTTPException(status_code=404, detail="Lecture not found.")

    mcqs = lecture["analysis"].get("mcqs", [])
    question = next((q for q in mcqs if q["id"] == payload.question_id), None)
    if not question:
        raise HTTPException(status_code=404, detail="Question not found in lecture.")

    topic = question["topic"]
    is_correct = payload.selected_answer.strip() == question["correct_answer"].strip()

    existing = db.get_topic_row(lecture_id, topic)
    prior_mastery = existing["mastery"] if existing else 0.25
    bkt_result = update_bkt_mastery(prior_mastery=prior_mastery, is_correct=is_correct)

    db.record_quiz_attempt(
        lecture_id=lecture_id,
        question_id=question["id"],
        topic=topic,
        selected_answer=payload.selected_answer,
        correct_answer=question["correct_answer"],
        is_correct=is_correct,
        prior_mastery=bkt_result["prior"],
        new_mastery=bkt_result["updated_mastery"],
    )

    updated_mastery_list = db.get_topic_mastery(lecture_id)
    return {
        "is_correct": is_correct,
        "correct_answer": question["correct_answer"],
        "explanation": question["explanation"],
        "topic": topic,
        "bkt_update": bkt_result,
        "topic_mastery": updated_mastery_list,
        "ucb_ranking": compute_ucb1_scores(updated_mastery_list),
    }


@app.get("/api/lectures/{lecture_id}/export", response_class=PlainTextResponse)
def export_markdown_notes(lecture_id: int) -> PlainTextResponse:
    lecture = db.get_lecture(lecture_id)
    if not lecture:
        raise HTTPException(status_code=404, detail="Lecture not found.")

    a = lecture["analysis"]
    lines = [
        f"# {lecture['title']}",
        f"*Source:* {lecture['source_ref']} | *Words:* {lecture['word_count']} | *Engine:* {a.get('ingestion_method', 'local-ai')}",
        "",
        "## Key Summary (TextRank Extractive Notes)",
    ]
    for item in a.get("summary", []):
        lines.append(f"- **[{item.get('timestamp', '00:00')}]** {item['text']}")

    if a.get("definitions"):
        lines.extend(["", "## Key Definitions"])
        for d in a["definitions"]:
            lines.append(f"- **{d['term']}** *({d.get('timestamp', '00:00')})*: {d['explanation']}")

    if a.get("chapters"):
        lines.extend(["", "## Timestamped Chapters"])
        for ch in a["chapters"]:
            lines.append(f"### {ch['chapter_num']}. {ch['title']} ({ch['timestamp']})")
            for b in ch.get("bullets", []):
                lines.append(f"- {b}")

    if a.get("flashcards"):
        lines.extend(["", "## Flashcards"])
        for fc in a["flashcards"]:
            lines.append(f"- **Q:** {fc['front']}\n  **A:** {fc['back']}")

    md_text = "\n".join(lines)
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in lecture["title"])[:50]
    return PlainTextResponse(
        content=md_text,
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_notes.md"'},
    )


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
