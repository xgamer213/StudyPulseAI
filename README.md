---
title: StudyPulse AI
emoji: 🎓
colorFrom: indigo
colorTo: cyan
sdk: docker
app_port: 7860
pinned: false
---

# StudyPulse AI — Adaptive Study Tutor & Video-to-Notes Engine

A **100% local, zero-API-key** Intro-to-AI project built with **Python (FastAPI)** and a modern web UI. Turn YouTube links, uploaded lecture videos/audio, PDFs, or raw text into timestamped study notes, flashcards, semantic Q&A, and an adaptive quiz tutor.

---

## Core "Intro to AI" Algorithms Implemented
1. **TextRank (PageRank over TF-IDF Cosine Similarity Graph)** — `backend/ai_engine/nlp.py`
   - Builds a sentence similarity matrix using L2-normalized sublinear TF-IDF vectors and runs iterative PageRank (`d = 0.85`) to rank and extract the most central lecture takeaways.
2. **Vector Space Model (TF-IDF + Cosine Similarity) Q&A** — `backend/ai_engine/nlp.py`
   - Projects user questions into the lecture's TF-IDF space and retrieves top matching passages with exact timestamps and similarity scores.
3. **Bayesian Knowledge Tracing (BKT)** — `backend/ai_engine/adaptive.py`
   - Models student skill mastery $P(L)$ as a probabilistic belief state updated via Bayes' theorem after each quiz attempt using prior $P(L_0)=0.25$, transition $P(T)=0.20$, slip $P(S)=0.10$, and guess $P(G)=0.25$.
4. **UCB1 Multi-Armed Bandit** — `backend/ai_engine/adaptive.py`
   - Selects the optimal next quiz topic by balancing **exploitation** of weak topics $(1 - \text{Mastery})$ and **exploration** of untested topics:
     $$\text{UCB}(t) = (1 - P(L_t)) + 0.85 \sqrt{\frac{\ln(N + 2)}{n_t + 1}}$$
5. **Local Speech-to-Text (Whisper via `faster-whisper`)** — `backend/video_processor.py`
   - Transcribes uploaded videos/audio (`.mp4`, `.mkv`, `.webm`, `.mov`, `.mp3`, `.wav`, `.m4a`) locally on CPU using `PyAV` + CTranslate2 Whisper (`tiny`), and fetches YouTube captions via `youtube-transcript-api` (with `yt-dlp` + Whisper fallback).

---

## Run Locally
```powershell
cd c:\Users\PC\Downloads\StudyPulseAI
.\run.ps1
```
Then open **http://127.0.0.1:8000** in your browser.

## Deploy Publicly (GitHub + Hugging Face Spaces — Free Docker Tier)
1. Push this repository to GitHub (`main` branch).
2. Create a free account on [Hugging Face](https://huggingface.co) -> **New Space** -> select **Docker (Blank)** -> **Public**.
3. Push this repo (or connect/sync via GitHub Actions) to your Hugging Face Space remote:
   ```powershell
   git remote add space https://huggingface.co/spaces/<your-hf-username>/<space-name>
   git push space main
   ```
4. Once built, Hugging Face gives you a permanent public URL (`https://<your-hf-username>-<space-name>.hf.space`) that anyone can open in their browser!

## Run Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
