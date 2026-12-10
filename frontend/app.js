const state = {
  lectures: [],
  activeLecture: null,
  fcIndex: 0,
  answeredIds: [],
  currentQuestion: null,
  questionAnswered: false,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function api(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `Request failed (${resp.status})`);
  }
  return data;
}

function showStatus(msg, isError = false) {
  const banner = $("#ingest-status");
  banner.textContent = msg;
  banner.classList.remove("hidden", "error");
  if (isError) banner.classList.add("error");
}

function hideStatus() {
  $("#ingest-status").classList.add("hidden");
}

function showIngestView() {
  $("#ingest-view").classList.remove("hidden");
  $("#workspace-view").classList.add("hidden");
  $$(".lecture-item").forEach((el) => el.classList.remove("active"));
}

function showWorkspaceView() {
  $("#ingest-view").classList.add("hidden");
  $("#workspace-view").classList.remove("hidden");
}

async function refreshLibrary(selectId = null) {
  const data = await api("/api/lectures");
  state.lectures = data.lectures || [];
  $("#library-count").textContent = String(state.lectures.length);

  const list = $("#lecture-list");
  if (state.lectures.length === 0) {
    list.innerHTML = `<div class="empty-library">No lectures yet. Add a YouTube link, upload a video, or load the sample lecture.</div>`;
    return;
  }

  list.innerHTML = state.lectures
    .map(
      (lec) => `
      <div class="lecture-item ${state.activeLecture && state.activeLecture.id === lec.id ? "active" : ""}" data-id="${lec.id}">
        <div class="lecture-item-title">${escapeHtml(lec.title)}</div>
        <div class="lecture-item-meta">
          <span>${escapeHtml(lec.source_type.toUpperCase())}</span>
          <span>${lec.word_count} words</span>
        </div>
      </div>`
    )
    .join("");

  $$(".lecture-item").forEach((el) => {
    el.addEventListener("click", () => loadLecture(Number(el.dataset.id)));
  });

  if (selectId) {
    await loadLecture(selectId);
  }
}

async function loadLecture(lectureId) {
  const lecture = await api(`/api/lectures/${lectureId}`);
  state.activeLecture = lecture;
  state.fcIndex = 0;
  state.answeredIds = [];
  state.currentQuestion = null;
  state.questionAnswered = false;

  showWorkspaceView();
  renderWorkspace();
  await refreshLibrary();
  await loadNextQuizQuestion();
}

function renderWorkspace() {
  const lec = state.activeLecture;
  if (!lec) return;
  const a = lec.analysis;

  $("#ws-source-badge").textContent = lec.source_type.toUpperCase();
  $("#ws-method-badge").textContent = a.ingestion_method || "local-ai";
  $("#ws-word-count").textContent = `${lec.word_count} words · ${a.sentence_count} sentences`;
  $("#ws-title").textContent = lec.title;

  // Keyphrases
  $("#keyphrases-container").innerHTML = (a.keyphrases || [])
    .map((kp) => `<div class="concept-chip">${escapeHtml(kp.term)} <span>${kp.score}%</span></div>`)
    .join("");

  // TextRank Summary
  $("#summary-list").innerHTML = (a.summary || [])
    .map(
      (s) => `
      <li>
        <div class="summary-meta">
          <span>[${escapeHtml(s.timestamp || "00:00")}]</span>
          <span>TextRank Score: ${s.score}</span>
        </div>
        <div>${escapeHtml(s.text)}</div>
      </li>`
    )
    .join("");

  // Definitions
  const defs = a.definitions || [];
  $("#definitions-list").innerHTML = defs.length
    ? defs
        .map(
          (d) => `
          <div class="def-card">
            <div class="summary-meta"><strong>${escapeHtml(d.term)}</strong><span>${escapeHtml(d.timestamp || "00:00")}</span></div>
            <div>${escapeHtml(d.explanation)}</div>
          </div>`
        )
        .join("")
    : `<div class="empty-state">No explicit "is defined as" sentences matched; check Flashcards &amp; Summary for key concepts.</div>`;

  // Chapters
  $("#chapters-grid").innerHTML = (a.chapters || [])
    .map(
      (ch) => `
      <div class="chapter-card">
        <span class="ts-badge">${escapeHtml(ch.timestamp)}</span>
        <h4>${ch.chapter_num}. ${escapeHtml(ch.title)}</h4>
        <ul>${(ch.bullets || []).map((b) => `<li>${escapeHtml(b)}</li>`).join("")}</ul>
      </div>`
    )
    .join("");

  // Flashcards
  const cards = a.flashcards || [];
  $("#fc-badge").textContent = String(cards.length);
  renderFlashcard();

  // Mastery bars & Brain
  renderMasteryBars(lec.topic_mastery || []);
  renderBrainInspector();
}

function renderFlashcard() {
  const cards = state.activeLecture?.analysis?.flashcards || [];
  const cardEl = $("#flashcard-card");
  cardEl.classList.remove("flipped");

  if (!cards.length) {
    $("#fc-counter").textContent = "0 of 0";
    $("#fc-topic-pill").textContent = "No Flashcards";
    $("#fc-front-text").textContent = "Not enough concepts extracted for flashcards.";
    $("#fc-back-text").textContent = "";
    return;
  }

  const idx = ((state.fcIndex % cards.length) + cards.length) % cards.length;
  state.fcIndex = idx;
  const fc = cards[idx];
  $("#fc-counter").textContent = `Card ${idx + 1} of ${cards.length}`;
  $("#fc-topic-pill").textContent = fc.topic;
  $("#fc-front-text").textContent = fc.front;
  $("#fc-back-text").textContent = fc.back;
  $("#fc-timestamp").textContent = fc.timestamp || "00:00";
}

function renderMasteryBars(masteryList) {
  const container = $("#mastery-bars");
  if (!masteryList.length) {
    container.innerHTML = `<div class="empty-state">No quiz topics initialized.</div>`;
    return;
  }
  container.innerHTML = masteryList
    .map((m) => {
      const pct = Math.round(m.mastery * 100);
      return `
      <div>
        <div class="mastery-row-head">
          <span>${escapeHtml(m.topic)}</span>
          <strong>${pct}% (${m.correct_count}/${m.attempts})</strong>
        </div>
        <div class="progress-track">
          <div class="progress-fill" style="width: ${pct}%"></div>
        </div>
      </div>`;
    })
    .join("");
}

async function loadNextQuizQuestion() {
  if (!state.activeLecture) return;
  const data = await api(`/api/lectures/${state.activeLecture.id}/quiz/next`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ answered_ids: state.answeredIds }),
  });

  state.currentQuestion = data.question;
  state.questionAnswered = false;
  $("#quiz-feedback").classList.add("hidden");

  if (!data.question) {
    $("#quiz-topic-badge").textContent = "No Quiz";
    $("#quiz-reason-box").textContent = data.reason;
    $("#quiz-question-text").textContent = "This lecture didn't have enough keyphrase sentences to auto-generate MCQs.";
    $("#quiz-options").innerHTML = "";
    return;
  }

  $("#quiz-topic-badge").textContent = data.question.topic;
  $("#quiz-unseen-badge").textContent = `${data.remaining_unseen} unseen left`;
  $("#quiz-reason-box").textContent = data.reason;
  $("#quiz-question-text").textContent = data.question.question;

  $("#quiz-options").innerHTML = data.question.options
    .map(
      (opt) => `<button class="quiz-option" data-answer="${escapeHtml(opt)}">${escapeHtml(opt)}</button>`
    )
    .join("");

  $$(".quiz-option").forEach((btn) => {
    btn.addEventListener("click", () => handleQuizAnswer(btn.dataset.answer, btn));
  });

  if (data.ucb_ranking) {
    state.activeLecture.ucb_ranking = data.ucb_ranking;
    renderBrainInspector();
  }
}

async function handleQuizAnswer(selectedAnswer, clickedBtn) {
  if (state.questionAnswered || !state.currentQuestion || !state.activeLecture) return;
  state.questionAnswered = true;
  if (!state.answeredIds.includes(state.currentQuestion.id)) {
    state.answeredIds.push(state.currentQuestion.id);
  }

  const res = await api(`/api/lectures/${state.activeLecture.id}/quiz/answer`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question_id: state.currentQuestion.id,
      selected_answer: selectedAnswer,
    }),
  });

  $$(".quiz-option").forEach((btn) => {
    btn.disabled = true;
    if (btn.dataset.answer === res.correct_answer) {
      btn.classList.add("correct");
    } else if (btn === clickedBtn && !res.is_correct) {
      btn.classList.add("wrong");
    }
  });

  const priorPct = Math.round(res.bkt_update.prior * 100);
  const newPct = Math.round(res.bkt_update.updated_mastery * 100);
  const fb = $("#quiz-feedback");
  fb.classList.remove("hidden");
  fb.innerHTML = `
    <strong>${res.is_correct ? "Correct!" : `Not quite — Correct answer: ${escapeHtml(res.correct_answer)}`}</strong>
    <p style="margin-top:6px;">${escapeHtml(res.explanation)}</p>
    <p style="margin-top:6px; color: var(--accent);">
      Bayesian Knowledge Tracing update for <strong>${escapeHtml(res.topic)}</strong>:
      ${priorPct}% &rarr; <strong>${newPct}%</strong>
    </p>
  `;

  state.activeLecture.topic_mastery = res.topic_mastery;
  state.activeLecture.ucb_ranking = res.ucb_ranking;
  const refreshed = await api(`/api/lectures/${state.activeLecture.id}`);
  state.activeLecture.quiz_history = refreshed.quiz_history;

  renderMasteryBars(res.topic_mastery);
  renderBrainInspector();
}

function renderBrainInspector() {
  const lec = state.activeLecture;
  if (!lec) return;
  const exp = lec.analysis.ai_explainability || {};

  $("#brain-textrank-stats").innerHTML = `
    <div class="stat-box"><span>Damping Factor</span><strong>${exp.damping_factor ?? 0.85}</strong></div>
    <div class="stat-box"><span>Iterations</span><strong>${exp.iterations_to_converge ?? 0}</strong></div>
    <div class="stat-box"><span>Graph Nodes</span><strong>${exp.total_graph_nodes ?? 0}</strong></div>
    <div class="stat-box"><span>Word Count</span><strong>${lec.word_count}</strong></div>
  `;

  const edges = exp.top_similarity_edges || [];
  $("#brain-edges").innerHTML = edges.length
    ? edges
        .map(
          (e) => `
          <div class="edge-item">
            <strong>Cosine = ${e.weight}</strong> (S${e.source} &harr; S${e.target})<br/>
            <span class="hint">${escapeHtml(e.source_preview)}</span>
          </div>`
        )
        .join("")
    : `<div class="empty-state">Not enough multi-sentence edges to display.</div>`;

  const history = lec.quiz_history || [];
  $("#brain-bkt-history").innerHTML = history.length
    ? history
        .slice(0, 6)
        .map(
          (h) => `
          <div class="history-item">
            <strong>${escapeHtml(h.topic)}</strong> — ${h.is_correct ? "Correct" : "Wrong"}
            <span style="float:right; color: var(--accent);">
              ${Math.round(h.prior_mastery * 100)}% &rarr; ${Math.round(h.new_mastery * 100)}%
            </span>
          </div>`
        )
        .join("")
    : `<div class="empty-state">Answer quiz questions to watch Bayesian belief updates live.</div>`;

  const ucb = lec.ucb_ranking || [];
  $("#brain-ucb-body").innerHTML = ucb
    .map(
      (row) => `
      <tr>
        <td><strong>${escapeHtml(row.topic)}</strong></td>
        <td>${row.mastery_pct}%</td>
        <td>${row.attempts}</td>
        <td>${row.exploitation}</td>
        <td>${row.exploration}</td>
        <td><strong>${row.ucb_score}</strong></td>
      </tr>`
    )
    .join("");
}

// Event Wiring
function setupEvents() {
  // Sidebar actions
  $("#btn-new-lecture").addEventListener("click", () => {
    hideStatus();
    showIngestView();
  });

  const handleSampleLoad = async () => {
    showStatus("Analyzing sample Intro-to-AI lecture (TextRank + BKT + UCB1)...");
    try {
      const res = await api("/api/ingest/sample", { method: "POST" });
      hideStatus();
      await loadLecture(res.lecture_id);
    } catch (err) {
      showStatus(err.message, true);
    }
  };

  $("#btn-load-sample").addEventListener("click", handleSampleLoad);
  $("#btn-hero-sample").addEventListener("click", handleSampleLoad);

  // Ingest tabs
  $$(".ingest-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      $$(".ingest-tab").forEach((t) => t.classList.remove("active"));
      $$(".ingest-form").forEach((f) => f.classList.remove("active"));
      tab.classList.add("active");
      $(`#form-${tab.dataset.source}`).classList.add("active");
      hideStatus();
    });
  });

  // Workspace tabs
  $$(".ws-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      $$(".ws-tab").forEach((t) => t.classList.remove("active"));
      $$(".ws-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      $(`#tab-${tab.dataset.tab}`).classList.add("active");
    });
  });

  // YouTube ingest
  $("#form-youtube").addEventListener("submit", async (e) => {
    e.preventDefault();
    const url = $("#yt-url").value.trim();
    const title = $("#yt-title").value.trim();
    showStatus("Fetching YouTube transcript (or transcribing audio locally with Whisper if captions are absent)...");
    try {
      const res = await api("/api/ingest/youtube", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url, title: title || null }),
      });
      $("#yt-url").value = "";
      $("#yt-title").value = "";
      hideStatus();
      await loadLecture(res.lecture_id);
    } catch (err) {
      showStatus(err.message, true);
    }
  });

  // File dropzone & upload
  const fileInput = $("#upload-file");
  const dropzone = $("#dropzone-label");
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) {
      $("#dropzone-title").textContent = `Selected: ${fileInput.files[0].name}`;
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length) {
      fileInput.files = e.dataTransfer.files;
      $("#dropzone-title").textContent = `Selected: ${e.dataTransfer.files[0].name}`;
    }
  });

  $("#form-upload").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!fileInput.files.length) {
      showStatus("Please select a video, audio, PDF, or text file first.", true);
      return;
    }
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    formData.append("title", $("#upload-title").value.trim());

    showStatus("Processing uploaded file locally (video/audio files are transcribed via faster-whisper on CPU — first run downloads the ~75MB tiny Whisper model)...");
    try {
      const res = await api("/api/ingest/upload", { method: "POST", body: formData });
      fileInput.value = "";
      $("#upload-title").value = "";
      $("#dropzone-title").textContent = "Click to choose a file or drag & drop";
      hideStatus();
      await loadLecture(res.lecture_id);
    } catch (err) {
      showStatus(err.message, true);
    }
  });

  // Text ingest
  $("#form-text").addEventListener("submit", async (e) => {
    e.preventDefault();
    const title = $("#paste-title").value.trim();
    const text = $("#paste-body").value.trim();
    showStatus("Running TextRank summarization and generating flashcards & quiz...");
    try {
      const res = await api("/api/ingest/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, text }),
      });
      $("#paste-title").value = "";
      $("#paste-body").value = "";
      hideStatus();
      await loadLecture(res.lecture_id);
    } catch (err) {
      showStatus(err.message, true);
    }
  });

  // Flashcards controls
  $("#flashcard-card").addEventListener("click", () => {
    $("#flashcard-card").classList.toggle("flipped");
  });
  $("#btn-fc-flip").addEventListener("click", () => {
    $("#flashcard-card").classList.toggle("flipped");
  });
  $("#btn-fc-prev").addEventListener("click", () => {
    state.fcIndex -= 1;
    renderFlashcard();
  });
  $("#btn-fc-next").addEventListener("click", () => {
    state.fcIndex += 1;
    renderFlashcard();
  });

  // Quiz next
  $("#btn-next-question").addEventListener("click", loadNextQuizQuestion);

  // Q&A form
  $("#form-qa").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.activeLecture) return;
    const question = $("#qa-input").value.trim();
    const res = await api(`/api/lectures/${state.activeLecture.id}/qa`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const matchesHtml = (res.matches || [])
      .map(
        (m) => `
        <div class="qa-match">
          <div class="summary-meta">
            <span>[${escapeHtml(m.timestamp)}]</span>
            <span>Cosine Similarity: ${m.similarity}%</span>
          </div>
          <div>${escapeHtml(m.text)}</div>
        </div>`
      )
      .join("");

    $("#qa-results").innerHTML = `
      <div class="qa-answer-box">
        <strong>Best Retrieved Answer:</strong>
        <p style="margin-top:6px;">${escapeHtml(res.answer)}</p>
      </div>
      ${matchesHtml}
    `;
  });

  // Export & Delete
  $("#btn-export-md").addEventListener("click", () => {
    if (!state.activeLecture) return;
    window.location.href = `/api/lectures/${state.activeLecture.id}/export`;
  });

  $("#btn-delete-lecture").addEventListener("click", async () => {
    if (!state.activeLecture) return;
    await api(`/api/lectures/${state.activeLecture.id}`, { method: "DELETE" });
    state.activeLecture = null;
    await refreshLibrary();
    showIngestView();
  });
}

(async function init() {
  setupEvents();
  await refreshLibrary();
})();
