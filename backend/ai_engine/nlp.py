"""Classical Intro-to-AI NLP Engine (100% local, zero external APIs).

Implements:
1. TF-IDF Vector Space Model + Cosine Similarity
2. TextRank (PageRank on sentence similarity graph) for extractive summarization
3. Keyphrase extraction (unigrams + bigrams)
4. Topic-boundary chapter segmentation for timestamped video transcripts
5. Automatic Flashcard & MCQ generation with plausible distractors
6. Semantic Q&A retrieval with explainable similarity scores
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an",
        "and", "any", "are", "aren't", "as", "at", "be", "because", "been",
        "before", "being", "below", "between", "both", "but", "by", "can",
        "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
        "doing", "don't", "down", "during", "each", "few", "for", "from",
        "further", "had", "hadn't", "has", "hasn't", "have", "haven't", "having",
        "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers",
        "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll",
        "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its",
        "itself", "just", "let's", "like", "me", "more", "most", "mustn't", "my",
        "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
        "or", "other", "ought", "our", "ours", "ourselves", "out", "over",
        "own", "really", "right", "same", "shan't", "she", "she'd", "she'll",
        "she's", "should", "shouldn't", "so", "some", "such", "than", "that",
        "that's", "the", "their", "theirs", "them", "themselves", "then",
        "there", "there's", "these", "they", "they'd", "they'll", "they're",
        "they've", "this", "those", "through", "to", "too", "under", "until",
        "up", "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've",
        "were", "weren't", "what", "what's", "when", "when's", "where",
        "where's", "which", "while", "who", "who's", "whom", "why", "why's",
        "will", "with", "won't", "would", "wouldn't", "you", "you'd", "you'll",
        "you're", "you've", "your", "yours", "yourself", "yourselves",
        "actually", "basically", "going", "gonna", "kind", "lot", "make",
        "mean", "okay", "one", "see", "something", "sort", "thing", "things",
        "think", "today", "two", "uh", "um", "use", "using", "want", "way",
        "well", "yeah", "yes", "also", "get", "got", "know", "look", "need",
        "say", "said", "talk", "talking", "video", "lecture", "minute",
    }
)


def format_timestamp(seconds: float | None) -> str:
    """Convert seconds into MM:SS or HH:MM:SS string."""
    if seconds is None or seconds < 0:
        return "00:00"
    total = int(round(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize lowercase alphanumeric words."""
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9'-]{1,}", text.lower())
    cleaned = [t.strip("'-") for t in tokens if len(t.strip("'-")) >= 2]
    if remove_stopwords:
        return [t for t in cleaned if t not in STOPWORDS]
    return cleaned


def split_sentences(text: str) -> list[str]:
    """Split text into clean sentences."""
    normalized = re.sub(r"\s+", " ", text.strip())
    if not normalized:
        return []
    # Split on sentence-ending punctuation followed by whitespace + uppercase/digit
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", normalized)
    sentences = []
    for s in raw:
        s = s.strip()
        if len(s.split()) >= 5:
            sentences.append(s)
    # Fallback if text is an unpunctuated auto-transcript
    if len(sentences) <= 2 and len(normalized.split()) > 45:
        words = normalized.split()
        chunk_size = 22
        sentences = [
            " ".join(words[i : i + chunk_size]).strip()
            for i in range(0, len(words), chunk_size)
            if len(words[i : i + chunk_size]) >= 5
        ]
    return sentences


def segments_to_sentences(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert timestamped transcript segments into sentence-level items with timestamps."""
    if not segments:
        return []

    items: list[dict[str, Any]] = []
    buffer_words: list[str] = []
    buffer_start: float = float(segments[0].get("start", 0.0))

    for seg in segments:
        seg_text = re.sub(r"\s+", " ", str(seg.get("text", "")).strip())
        if not seg_text:
            continue
        seg_start = float(seg.get("start", buffer_start))
        if not buffer_words:
            buffer_start = seg_start

        parts = re.split(r"(?<=[.!?])\s+", seg_text)
        for idx, part in enumerate(parts):
            part = part.strip()
            if not part:
                continue
            buffer_words.extend(part.split())
            ends_sentence = bool(re.search(r"[.!?]$", part))
            if ends_sentence or len(buffer_words) >= 24:
                sentence = " ".join(buffer_words)
                if len(sentence.split()) >= 5:
                    items.append(
                        {
                            "text": sentence,
                            "start": buffer_start,
                            "timestamp": format_timestamp(buffer_start),
                        }
                    )
                buffer_words = []
                if idx + 1 < len(parts):
                    buffer_start = seg_start

    if len(buffer_words) >= 5:
        items.append(
            {
                "text": " ".join(buffer_words),
                "start": buffer_start,
                "timestamp": format_timestamp(buffer_start),
            }
        )
    return items


@dataclass
class TfidfIndex:
    vocab: dict[str, int]
    idf: np.ndarray
    matrix: np.ndarray  # shape (n_docs, n_vocab), L2 normalized


def build_tfidf(documents: list[str]) -> TfidfIndex:
    """Build an L2-normalized TF-IDF matrix from documents."""
    tokenized = [tokenize(doc, remove_stopwords=True) for doc in documents]
    df: Counter[str] = Counter()
    for tokens in tokenized:
        df.update(set(tokens))

    vocab = {term: idx for idx, (term, _) in enumerate(df.most_common())}
    n_docs = len(documents)
    n_terms = len(vocab)

    if n_docs == 0 or n_terms == 0:
        return TfidfIndex(vocab={}, idf=np.zeros(0), matrix=np.zeros((n_docs, 0)))

    idf = np.zeros(n_terms, dtype=np.float64)
    for term, idx in vocab.items():
        idf[idx] = math.log((n_docs + 1.0) / (df[term] + 1.0)) + 1.0

    matrix = np.zeros((n_docs, n_terms), dtype=np.float64)
    for row_idx, tokens in enumerate(tokenized):
        if not tokens:
            continue
        counts = Counter(tokens)
        for term, cnt in counts.items():
            col_idx = vocab.get(term)
            if col_idx is not None:
                # Sublinear TF * IDF
                matrix[row_idx, col_idx] = (1.0 + math.log(cnt)) * idf[col_idx]
        norm = np.linalg.norm(matrix[row_idx])
        if norm > 0:
            matrix[row_idx] /= norm

    return TfidfIndex(vocab=vocab, idf=idf, matrix=matrix)


def vectorize_query(query: str, index: TfidfIndex) -> np.ndarray:
    """Project a query string into the existing TF-IDF vector space."""
    if not index.vocab:
        return np.zeros(0, dtype=np.float64)
    vec = np.zeros(len(index.vocab), dtype=np.float64)
    tokens = tokenize(query, remove_stopwords=True)
    counts = Counter(tokens)
    for term, cnt in counts.items():
        col = index.vocab.get(term)
        if col is not None:
            vec[col] = (1.0 + math.log(cnt)) * index.idf[col]
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


def textrank_summarize(
    sentence_items: list[dict[str, Any]],
    top_k: int = 6,
    damping: float = 0.85,
    max_iter: int = 60,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Run TextRank (PageRank over cosine-similarity sentence graph).

    Returns selected summary items (ordered chronologically) plus graph explainability data.
    """
    n = len(sentence_items)
    if n == 0:
        return {
            "summary": [],
            "scores": [],
            "iterations": 0,
            "top_edges": [],
        }
    if n <= top_k:
        scores = [round(1.0 / n, 4)] * n
        enriched = [
            {**item, "score": scores[i], "index": i}
            for i, item in enumerate(sentence_items)
        ]
        return {
            "summary": enriched,
            "scores": scores,
            "iterations": 1,
            "top_edges": [],
        }

    texts = [item["text"] for item in sentence_items]
    tfidf = build_tfidf(texts)
    sim_matrix = tfidf.matrix @ tfidf.matrix.T if tfidf.matrix.size else np.zeros((n, n))
    np.fill_diagonal(sim_matrix, 0.0)
    # Remove noisy near-zero edges
    sim_matrix[sim_matrix < 0.05] = 0.0

    # Row-normalize transition matrix M
    row_sums = sim_matrix.sum(axis=1, keepdims=True)
    transition = np.divide(
        sim_matrix,
        row_sums,
        out=np.full_like(sim_matrix, 1.0 / n),
        where=row_sums > 0,
    )

    ranks = np.full(n, 1.0 / n, dtype=np.float64)
    iterations = 0
    for it in range(1, max_iter + 1):
        iterations = it
        new_ranks = ((1.0 - damping) / n) + damping * (transition.T @ ranks)
        if np.abs(new_ranks - ranks).sum() < tol:
            ranks = new_ranks
            break
        ranks = new_ranks

    # Normalize scores to 0-100 scale for readability
    max_r = float(ranks.max()) if ranks.size else 1.0
    norm_scores = [round(float(r / max_r) * 100.0, 1) if max_r > 0 else 0.0 for r in ranks]

    ranked_indices = np.argsort(-ranks)[:top_k]
    selected_indices = sorted(int(i) for i in ranked_indices)

    summary = [
        {
            **sentence_items[i],
            "score": norm_scores[i],
            "index": i,
        }
        for i in selected_indices
    ]

    # Collect top edges for graph explainability
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            w = float(sim_matrix[i, j])
            if w >= 0.12:
                edges.append(
                    {
                        "source": i,
                        "target": j,
                        "weight": round(w, 3),
                        "source_preview": sentence_items[i]["text"][:65] + "...",
                        "target_preview": sentence_items[j]["text"][:65] + "...",
                    }
                )
    edges.sort(key=lambda e: e["weight"], reverse=True)

    return {
        "summary": summary,
        "scores": norm_scores,
        "iterations": iterations,
        "top_edges": edges[:8],
    }


def extract_keyphrases(text: str, top_n: int = 10) -> list[dict[str, Any]]:
    """Extract top unigram and bigram keyphrases weighted by frequency & dispersion."""
    sentences = split_sentences(text)
    if not sentences:
        return []

    candidate_counts: Counter[str] = Counter()
    sentence_hits: Counter[str] = Counter()

    for sent in sentences:
        raw_tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9'-]{1,}", sent.lower())
        seen_in_sent: set[str] = set()
        for i, tok in enumerate(raw_tokens):
            tok = tok.strip("'-")
            if len(tok) >= 3 and tok not in STOPWORDS:
                candidate_counts[tok] += 1
                seen_in_sent.add(tok)
                if i + 1 < len(raw_tokens):
                    nxt = raw_tokens[i + 1].strip("'-")
                    if len(nxt) >= 3 and nxt not in STOPWORDS:
                        bigram = f"{tok} {nxt}"
                        candidate_counts[bigram] += 1
                        seen_in_sent.add(bigram)
        for term in seen_in_sent:
            sentence_hits[term] += 1

    scored: list[tuple[str, float, int]] = []
    total_sents = max(len(sentences), 1)
    for phrase, cnt in candidate_counts.items():
        if cnt < 1:
            continue
        is_bigram = " " in phrase
        # Bigrams get a specificity boost; common across multiple sentences is rewarded
        dispersion = sentence_hits[phrase] / total_sents
        score = cnt * (1.65 if is_bigram else 1.0) * (1.0 + dispersion)
        scored.append((phrase, score, cnt))

    scored.sort(key=lambda x: x[1], reverse=True)

    # Deduplicate overlapping unigrams if covered by a stronger bigram
    selected: list[dict[str, Any]] = []
    chosen_phrases: list[str] = []
    max_score = scored[0][1] if scored else 1.0

    for phrase, score, cnt in scored:
        if any(phrase in existing and phrase != existing for existing in chosen_phrases):
            continue
        chosen_phrases.append(phrase)
        selected.append(
            {
                "term": phrase.title(),
                "raw": phrase,
                "score": round((score / max_score) * 100.0, 1),
                "mentions": cnt,
            }
        )
        if len(selected) >= top_n:
            break

    return selected


def extract_definitions(sentence_items: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Extract definition/concept-explanation sentences using linguistic patterns."""
    patterns = [
        re.compile(r"^([A-Z][A-Za-z0-9\s\-]{2,40}?)\s+(?:is defined as|refers to|means|is a type of|is an|is a)\s+(.+)$"),
        re.compile(r"(?:^|,\s*)([A-Za-z][A-Za-z0-9\s\-]{2,35}?)\s+(?:is called|is known as)\s+(.+)$", re.IGNORECASE),
    ]
    definitions: list[dict[str, str]] = []
    seen_terms: set[str] = set()

    for item in sentence_items:
        text = item["text"].strip()
        for pat in patterns:
            m = pat.search(text)
            if m:
                term = re.sub(r"^(The|A|An|In|This)\s+", "", m.group(1).strip(), flags=re.I)
                if 2 <= len(term.split()) <= 5 or len(term) >= 4:
                    key = term.lower()
                    if key not in seen_terms and key not in STOPWORDS:
                        seen_terms.add(key)
                        definitions.append(
                            {
                                "term": term.strip(" ,:-"),
                                "explanation": text,
                                "timestamp": item.get("timestamp", "00:00"),
                            }
                        )
                        break
    return definitions[:8]


def build_chapters(
    sentence_items: list[dict[str, Any]],
    num_chapters: int = 4,
) -> list[dict[str, Any]]:
    """Segment lecture sentences into logical timestamped chapters."""
    n = len(sentence_items)
    if n == 0:
        return []
    k = min(num_chapters, max(1, n // 3))
    chunk_size = math.ceil(n / k)
    chapters: list[dict[str, Any]] = []

    for idx in range(0, n, chunk_size):
        chunk = sentence_items[idx : idx + chunk_size]
        chunk_text = " ".join(s["text"] for s in chunk)
        kps = extract_keyphrases(chunk_text, top_n=2)
        title = " & ".join(kp["term"] for kp in kps) if kps else f"Section {len(chapters) + 1}"
        mini_rank = textrank_summarize(chunk, top_k=2)
        bullets = [b["text"] for b in mini_rank["summary"]]
        chapters.append(
            {
                "chapter_num": len(chapters) + 1,
                "title": title,
                "start": chunk[0].get("start", 0.0),
                "timestamp": chunk[0].get("timestamp", "00:00"),
                "bullets": bullets,
            }
        )
    return chapters


def generate_flashcards_and_quiz(
    sentence_items: list[dict[str, Any]],
    keyphrases: list[dict[str, Any]],
    definitions: list[dict[str, str]],
    summary_items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate flashcards and topic-tagged MCQs from extracted concepts & sentences."""
    flashcards: list[dict[str, Any]] = []
    seen_fronts: set[str] = set()

    for d in definitions:
        front = f"What is {d['term']}?"
        if front.lower() not in seen_fronts:
            seen_fronts.add(front.lower())
            flashcards.append(
                {
                    "id": f"fc_{len(flashcards) + 1}",
                    "front": front,
                    "back": d["explanation"],
                    "topic": d["term"],
                    "timestamp": d.get("timestamp", "00:00"),
                }
            )

    for kp in keyphrases:
        if len(flashcards) >= 10:
            break
        raw = kp["raw"]
        matching = [s for s in sentence_items if raw in s["text"].lower()]
        if matching:
            best = max(matching, key=lambda s: len(s["text"]))
            front = f"Explain the role of '{kp['term']}' in this lecture"
            if front.lower() not in seen_fronts:
                seen_fronts.add(front.lower())
                flashcards.append(
                    {
                        "id": f"fc_{len(flashcards) + 1}",
                        "front": front,
                        "back": best["text"],
                        "topic": kp["term"],
                        "timestamp": best.get("timestamp", "00:00"),
                    }
                )

    # Build MCQs (cloze-style concept recognition with plausible distractors)
    distractor_pool = [kp["term"] for kp in keyphrases]
    fallback_terms = [
        "Heuristic Search",
        "Gradient Descent",
        "Bayesian Inference",
        "Overfitting",
        "Tokenization",
        "Cross-Validation",
        "Backpropagation",
        "Feature Scaling",
    ]
    for fb in fallback_terms:
        if fb not in distractor_pool:
            distractor_pool.append(fb)

    mcqs: list[dict[str, Any]] = []
    candidate_pool = summary_items + sentence_items
    used_sentences: set[str] = set()

    for kp in keyphrases:
        if len(mcqs) >= 8:
            break
        target_raw = kp["raw"]
        target_display = kp["term"]

        for sent in candidate_pool:
            stext = sent["text"]
            if stext in used_sentences:
                continue
            pattern = re.compile(rf"\b{re.escape(target_raw)}\b", re.IGNORECASE)
            if pattern.search(stext):
                used_sentences.add(stext)
                masked = pattern.sub("________", stext, count=1)
                distractors = [
                    d for d in distractor_pool
                    if d.lower() != target_raw and target_raw not in d.lower() and d.lower() not in target_raw
                ][:3]
                if len(distractors) < 3:
                    continue
                options = [target_display] + distractors
                # Deterministic shuffle based on sentence hash so order varies cleanly
                shift = abs(hash(stext)) % len(options)
                options = options[shift:] + options[:shift]
                mcqs.append(
                    {
                        "id": f"q_{len(mcqs) + 1}",
                        "topic": target_display,
                        "question": f"Fill in the key concept from the lecture:\n\"{masked}\"",
                        "options": options,
                        "correct_answer": target_display,
                        "explanation": stext,
                        "timestamp": sent.get("timestamp", "00:00"),
                        "difficulty": "medium" if len(stext.split()) > 16 else "easy",
                    }
                )
                break

    return flashcards, mcqs


def answer_question(
    question: str,
    sentence_items: list[dict[str, Any]],
    top_k: int = 3,
) -> dict[str, Any]:
    """Answer a question over the lecture using TF-IDF + Cosine Similarity."""
    if not sentence_items or not question.strip():
        return {
            "answer": "Please ingest a lecture or video first, then ask a question.",
            "matches": [],
        }

    texts = [s["text"] for s in sentence_items]
    index = build_tfidf(texts)
    q_vec = vectorize_query(question, index)

    if q_vec.size == 0 or np.linalg.norm(q_vec) == 0:
        return {
            "answer": "No matching keywords were found in this lecture. Try rephrasing with key terms from the notes.",
            "matches": [],
        }

    sims = index.matrix @ q_vec
    top_indices = np.argsort(-sims)[:top_k]

    matches = []
    for idx in top_indices:
        score = float(sims[idx])
        if score <= 0.02:
            continue
        item = sentence_items[int(idx)]
        matches.append(
            {
                "text": item["text"],
                "timestamp": item.get("timestamp", "00:00"),
                "similarity": round(score * 100.0, 1),
            }
        )

    if not matches:
        return {
            "answer": "I couldn't find a strong match in the lecture transcript for that question.",
            "matches": [],
        }

    synthesized = " ".join(m["text"] for m in matches[:2])
    return {
        "answer": synthesized,
        "matches": matches,
    }


def analyze_lecture(
    title: str,
    raw_text: str,
    segments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the full Intro-to-AI NLP pipeline on a lecture transcript or text."""
    if segments:
        sentence_items = segments_to_sentences(segments)
    else:
        sentence_items = [
            {"text": s, "start": float(i * 15), "timestamp": format_timestamp(i * 15)}
            for i, s in enumerate(split_sentences(raw_text))
        ]

    if not sentence_items and raw_text.strip():
        sentence_items = [{"text": raw_text.strip(), "start": 0.0, "timestamp": "00:00"}]

    full_text = " ".join(s["text"] for s in sentence_items) if sentence_items else raw_text
    textrank = textrank_summarize(sentence_items, top_k=6)
    keyphrases = extract_keyphrases(full_text, top_n=8)
    definitions = extract_definitions(sentence_items)
    chapters = build_chapters(sentence_items, num_chapters=4)
    flashcards, mcqs = generate_flashcards_and_quiz(
        sentence_items=sentence_items,
        keyphrases=keyphrases,
        definitions=definitions,
        summary_items=textrank["summary"],
    )

    word_count = len(full_text.split())
    return {
        "title": title,
        "word_count": word_count,
        "sentence_count": len(sentence_items),
        "sentences": sentence_items,
        "summary": textrank["summary"],
        "keyphrases": keyphrases,
        "definitions": definitions,
        "chapters": chapters,
        "flashcards": flashcards,
        "mcqs": mcqs,
        "ai_explainability": {
            "algorithm": "TextRank (PageRank over TF-IDF Cosine Similarity Graph)",
            "damping_factor": 0.85,
            "iterations_to_converge": textrank["iterations"],
            "total_graph_nodes": len(sentence_items),
            "top_similarity_edges": textrank["top_edges"],
        },
    }
