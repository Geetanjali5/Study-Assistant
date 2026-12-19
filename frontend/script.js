// ─── Hero demo loop ──────────────────────────────────────────
const scanEl = document.getElementById("demo-scan");
const retrievalEl = document.getElementById("demo-retrieval");
const answerEl = document.getElementById("demo-answer");

if (scanEl) {
  scanEl.innerHTML = Array.from({ length: 10 })
    .map((_, i) => `<span style="animation-delay:${(i * 0.08).toFixed(2)}s"></span>`)
    .join("");
}

const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function runDemoLoop() {
  if (prefersReducedMotion || !retrievalEl || !answerEl) return;
  retrievalEl.style.display = "flex";
  answerEl.style.display = "none";
  setTimeout(() => {
    retrievalEl.style.display = "none";
    answerEl.style.display = "block";
  }, 1800);
}

if (retrievalEl && answerEl) {
  runDemoLoop();
  setInterval(runDemoLoop, 5200);
}

// ─── StudyMeta AI Studio ─────────────────────────────────────
(function () {
  // Ingestion & library elements
  const ingestTabs = document.querySelectorAll(".ingest-tab");
  const dropZone = document.getElementById("drop-zone");
  const dropZoneLabel = document.getElementById("drop-zone-label");
  const fileInput = document.getElementById("file-input");
  const noteTitleInput = document.getElementById("note-title-input");
  const noteTextInput = document.getElementById("note-text-input");
  const uploadTextBtn = document.getElementById("upload-text-btn");
  const urlInput = document.getElementById("url-input");
  const uploadUrlBtn = document.getElementById("upload-url-btn");
  const uploadStatus = document.getElementById("upload-status");
  const uploadStatusText = document.getElementById("upload-status-text");
  const docCountBadge = document.getElementById("doc-count-badge");
  const docListEl = document.getElementById("doc-list");
  const resetBtn = document.getElementById("reset-btn");

  // Controls & sessions
  const topkSlider = document.getElementById("topk-slider");
  const topkValue = document.getElementById("topk-value");
  const depthSelect = document.getElementById("depth-select");
  const newSessionBtn = document.getElementById("new-session-btn");
  const sessionListEl = document.getElementById("session-list");

  // Studio tabs & actions
  const modeTabs = document.querySelectorAll(".mode-tab");
  const actionChips = document.querySelectorAll(".action-chip");
  const exportChatBtn = document.getElementById("export-chat-btn");
  const clearChatBtn = document.getElementById("clear-chat-btn");

  // Chat
  const chatLog = document.getElementById("chat-log");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const chatSend = document.getElementById("chat-send");
  const voiceBtn = document.getElementById("voice-btn");

  // Quiz & Flashcards
  const quizTopicInput = document.getElementById("quiz-topic-input");
  const quizCountSelect = document.getElementById("quiz-count-select");
  const generateQuizBtn = document.getElementById("generate-quiz-btn");
  const quizContainer = document.getElementById("quiz-container");

  const cardsTopicInput = document.getElementById("cards-topic-input");
  const cardsCountSelect = document.getElementById("cards-count-select");
  const generateCardsBtn = document.getElementById("generate-cards-btn");
  const flashcardsContainer = document.getElementById("flashcards-container");

  // Modal
  const sourceModal = document.getElementById("source-modal");
  const modalSourceTitle = document.getElementById("modal-source-title");
  const modalSourceMeta = document.getElementById("modal-source-meta");
  const modalSourceText = document.getElementById("modal-source-text");
  const modalCloseBtn = document.getElementById("modal-close-btn");

  if (!dropZone || !chatForm) return;

  const API_BASE =
    window.location.protocol === "file:" ||
    (window.location.port && window.location.port !== "5000")
      ? "http://127.0.0.1:5000"
      : "";

  function apiUrl(path) {
    return `${API_BASE}${path}`;
  }

  async function parseJsonSafe(res) {
    const raw = await res.text();
    try {
      return JSON.parse(raw);
    } catch {
      return { error: raw ? raw.slice(0, 180) : `HTTP ${res.status}` };
    }
  }

  const SESSIONS_KEY = "studymeta_sessions_v1";
  let documents = [];
  let selectedDocIds = new Set();
  let isBusy = false;
  let sessions = loadSessions();
  let activeSessionId = sessions[0]?.id || null;
  if (!activeSessionId) {
    activeSessionId = createSession("Study Session 1", false);
  }

  // ── Utilities ──────────────────────────────────────────────
  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str == null ? "" : String(str);
    return div.innerHTML;
  }

  function renderMarkdown(raw) {
    if (!raw) return "";
    let text = String(raw).replace(/\r\n/g, "\n");

    // Extract fenced code blocks safely
    const codeBlocks = [];
    text = text.replace(/```(\w*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(`<pre><code>${escapeHtml(code.trimEnd())}</code></pre>`);
      return `@@CODEBLOCK_${idx}@@`;
    });

    const lines = text.split("\n");
    const out = [];
    let inUl = false;
    let inOl = false;
    let tableRows = [];

    function closeLists() {
      if (inUl) {
        out.push("</ul>");
        inUl = false;
      }
      if (inOl) {
        out.push("</ol>");
        inOl = false;
      }
    }

    function flushTable() {
      if (!tableRows.length) return;
      const cleanRows = tableRows.filter((r) => !/^\|?[\s:-]+\|[\s|:-]*$/.test(r.trim()));
      if (cleanRows.length) {
        out.push("<table>");
        cleanRows.forEach((row, rIdx) => {
          const cells = row
            .trim()
            .replace(/^\|/, "")
            .replace(/\|$/, "")
            .split("|")
            .map((c) => formatInline(c.trim()));
          const tag = rIdx === 0 ? "th" : "td";
          out.push("<tr>" + cells.map((c) => `<${tag}>${c}</${tag}>`).join("") + "</tr>");
        });
        out.push("</table>");
      }
      tableRows = [];
    }

    function formatInline(s) {
      let esc = escapeHtml(s);
      esc = esc.replace(/`([^`]+)`/g, "<code>$1</code>");
      esc = esc.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      esc = esc.replace(/\*([^*]+)\*/g, "<em>$1</em>");
      return esc;
    }

    for (const line of lines) {
      const trimmed = line.trim();

      if (trimmed.startsWith("|") && trimmed.includes("|")) {
        closeLists();
        tableRows.push(trimmed);
        continue;
      }
      flushTable();

      if (!trimmed) {
        closeLists();
        continue;
      }

      if (/^@@CODEBLOCK_(\d+)@@$/.test(trimmed)) {
        closeLists();
        const idx = Number(trimmed.match(/\d+/)[0]);
        out.push(codeBlocks[idx] || "");
        continue;
      }

      const headingMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
      if (headingMatch) {
        closeLists();
        const level = Math.min(4, headingMatch[1].length + 1);
        out.push(`<h${level}>${formatInline(headingMatch[2])}</h${level}>`);
        continue;
      }

      const ulMatch = trimmed.match(/^[-*•]\s+(.*)$/);
      if (ulMatch) {
        if (inOl) {
          out.push("</ol>");
          inOl = false;
        }
        if (!inUl) {
          out.push("<ul>");
          inUl = true;
        }
        out.push(`<li>${formatInline(ulMatch[1])}</li>`);
        continue;
      }

      const olMatch = trimmed.match(/^\d+[.)]\s+(.*)$/);
      if (olMatch) {
        if (inUl) {
          out.push("</ul>");
          inUl = false;
        }
        if (!inOl) {
          out.push("<ol>");
          inOl = true;
        }
        out.push(`<li>${formatInline(olMatch[1])}</li>`);
        continue;
      }

      closeLists();
      out.push(`<p>${formatInline(trimmed)}</p>`);
    }

    flushTable();
    closeLists();
    return out.join("");
  }

  function setUploadStatus(state, text) {
    uploadStatus.className = `upload-status upload-status-${state}`;
    uploadStatusText.textContent = text;
  }

  function updateInteractiveState() {
    const hasDocs = documents.length > 0;
    const enabled = hasDocs && !isBusy;
    chatInput.disabled = !enabled;
    chatSend.disabled = !enabled;
    generateQuizBtn.disabled = !enabled;
    generateCardsBtn.disabled = !enabled;

    if (voiceBtn) {
      const hasSpeech = "SpeechRecognition" in window || "webkitSpeechRecognition" in window;
      voiceBtn.disabled = !enabled || !hasSpeech;
      if (!hasSpeech) voiceBtn.title = "Voice input not supported in this browser";
    }

    actionChips.forEach((chip) => {
      if (chip.dataset.action === "compare") {
        chip.disabled = !enabled || getActiveDocIds().length < 2;
      } else {
        chip.disabled = !enabled;
      }
    });
  }

  function getActiveDocIds() {
    if (!documents.length) return [];
    const active = documents.filter((d) => selectedDocIds.has(d.doc_id)).map((d) => d.doc_id);
    return active.length ? active : documents.map((d) => d.doc_id);
  }

  // ── Session Persistence ────────────────────────────────────
  function loadSessions() {
    try {
      const raw = localStorage.getItem(SESSIONS_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveSessions() {
    try {
      localStorage.setItem(SESSIONS_KEY, JSON.stringify(sessions.slice(0, 15)));
    } catch {
      // ignore storage quota errors
    }
  }

  function getActiveSession() {
    return sessions.find((s) => s.id === activeSessionId) || sessions[0];
  }

  function createSession(title = "", render = true) {
    const id = "sess_" + Date.now() + "_" + Math.random().toString(36).slice(2, 6);
    const num = sessions.length + 1;
    const session = {
      id,
      title: title || `Study Session ${num}`,
      messages: [],
      createdAt: new Date().toISOString(),
    };
    sessions.unshift(session);
    activeSessionId = id;
    saveSessions();
    if (render) {
      renderSessionList();
      renderChatFromSession();
    }
    return id;
  }

  function renderSessionList() {
    if (!sessionListEl) return;
    sessionListEl.innerHTML = "";
    sessions.forEach((sess) => {
      const item = document.createElement("div");
      item.className = "session-item" + (sess.id === activeSessionId ? " active" : "");

      const titleSpan = document.createElement("span");
      titleSpan.className = "session-item-title";
      titleSpan.textContent = sess.title;
      item.appendChild(titleSpan);

      if (sessions.length > 1) {
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "doc-delete-btn";
        delBtn.textContent = "×";
        delBtn.title = "Delete session";
        delBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          sessions = sessions.filter((s) => s.id !== sess.id);
          if (activeSessionId === sess.id) {
            activeSessionId = sessions[0].id;
          }
          saveSessions();
          renderSessionList();
          renderChatFromSession();
        });
        item.appendChild(delBtn);
      }

      item.addEventListener("click", () => {
        activeSessionId = sess.id;
        renderSessionList();
        renderChatFromSession();
      });

      sessionListEl.appendChild(item);
    });
  }

  function renderChatFromSession() {
    const sess = getActiveSession();
    chatLog.innerHTML = "";
    if (!sess || !sess.messages.length) {
      chatLog.innerHTML = `<div class="chat-placeholder" id="chat-placeholder">
        <div class="placeholder-title">Your Study Studio is ready</div>
        <p>Upload PDFs, slides, notes, or a web URL on the left, then ask anything or click any quick study tool above.</p>
      </div>`;
      return;
    }

    sess.messages.forEach((msg) => {
      if (msg.role === "user") {
        appendUserMessage(msg.content, false);
      } else {
        appendBotMessage(msg, false);
      }
    });
    scrollChatToBottom();
  }

  // ── Document Library Rendering ─────────────────────────────
  function renderDocumentList() {
    docCountBadge.textContent = String(documents.length);
    docListEl.innerHTML = "";

    if (!documents.length) {
      docListEl.innerHTML = `<div class="doc-list-empty">Uploaded docs appear here. Check/uncheck to focus AI on specific files.</div>`;
      updateInteractiveState();
      return;
    }

    documents.forEach((doc) => {
      if (!selectedDocIds.has(doc.doc_id) && selectedDocIds.size === 0) {
        selectedDocIds.add(doc.doc_id);
      }

      const row = document.createElement("div");
      row.className = "doc-item";

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = selectedDocIds.has(doc.doc_id);
      checkbox.title = "Include in search & study tools";
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) selectedDocIds.add(doc.doc_id);
        else selectedDocIds.delete(doc.doc_id);
        updateInteractiveState();
      });

      const info = document.createElement("div");
      info.className = "doc-item-info";
      info.innerHTML = `
        <span class="doc-item-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</span>
        <span class="doc-item-meta">${escapeHtml((doc.file_type || "doc").replace(".", "").toUpperCase())} · ${doc.chunk_count} chunks${doc.page_count ? " · " + doc.page_count + "p" : ""}</span>
      `;

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "doc-delete-btn";
      delBtn.textContent = "×";
      delBtn.title = "Remove document";
      delBtn.addEventListener("click", () => deleteSingleDoc(doc.doc_id));

      row.appendChild(checkbox);
      row.appendChild(info);
      row.appendChild(delBtn);
      docListEl.appendChild(row);
    });

    updateInteractiveState();
  }

  async function syncDocuments(statusMsg = "") {
    try {
      const res = await fetch(apiUrl("/api/status"));
      const data = await parseJsonSafe(res);
      if (!res.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }
      documents = data.documents || [];
      // Select newly added docs automatically
      const existingIds = new Set(documents.map((d) => d.doc_id));
      for (const id of [...selectedDocIds]) {
        if (!existingIds.has(id)) selectedDocIds.delete(id);
      }
      if (selectedDocIds.size === 0) {
        documents.forEach((d) => selectedDocIds.add(d.doc_id));
      }

      renderDocumentList();

      if (statusMsg) {
        setUploadStatus(documents.length ? "ready" : "empty", statusMsg);
      } else if (documents.length) {
        setUploadStatus("ready", `${documents.length} doc(s) · ${data.documents_loaded} chunks ready`);
      } else {
        setUploadStatus("empty", "No documents indexed yet");
      }
    } catch (err) {
      setUploadStatus("error", `Cannot reach backend (${err.message || "port 5000"}). Run app.py first.`);
    }
  }

  async function deleteSingleDoc(docId) {
    try {
      const res = await fetch(apiUrl(`/api/documents/${encodeURIComponent(docId)}`), { method: "DELETE" });
      if (res.ok) {
        selectedDocIds.delete(docId);
        await syncDocuments();
      }
    } catch {
      setUploadStatus("error", "Failed to remove document");
    }
  }

  // ── Ingestion Handlers ─────────────────────────────────────
  ingestTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      ingestTabs.forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      document.querySelectorAll(".ingest-pane").forEach((p) => p.classList.remove("active"));
      const pane = document.getElementById(`ingest-pane-${tab.dataset.ingest}`);
      if (pane) pane.classList.add("active");
    });
  });

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;

    setUploadStatus("loading", `Indexing ${files.length} file(s)…`);
    dropZoneLabel.textContent = files.length === 1 ? files[0].name : `${files.length} files selected`;

    const formData = new FormData();
    files.forEach((f) => formData.append("files", f));

    try {
      const res = await fetch(apiUrl("/api/upload"), { method: "POST", body: formData });
      const data = await parseJsonSafe(res);
      if (!res.ok) {
        setUploadStatus("error", data.error || `Upload failed (HTTP ${res.status})`);
        return;
      }
      (data.uploaded || []).forEach((u) => selectedDocIds.add(u.doc_id));
      await syncDocuments(`Indexed ${data.chunks_loaded} chunk(s) successfully`);
      chatInput.focus();
    } catch (err) {
      setUploadStatus("error", err.message || "Upload failed — check backend console");
    } finally {
      fileInput.value = "";
    }
  }

  uploadTextBtn.addEventListener("click", async () => {
    const title = noteTitleInput.value.trim() || "Study Notes";
    const text = noteTextInput.value.trim();
    if (text.length < 20) {
      setUploadStatus("error", "Paste at least 20 characters of study text.");
      return;
    }
    setUploadStatus("loading", `Indexing "${title}"…`);
    try {
      const res = await fetch(apiUrl("/api/upload-text"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, text }),
      });
      const data = await parseJsonSafe(res);
      if (!res.ok) {
        setUploadStatus("error", data.error || `Failed to index notes (HTTP ${res.status})`);
        return;
      }
      selectedDocIds.add(data.doc_id);
      noteTitleInput.value = "";
      noteTextInput.value = "";
      await syncDocuments(`Indexed "${data.filename}" (${data.chunks_loaded} chunks)`);
    } catch (err) {
      setUploadStatus("error", err.message || "Failed to index pasted notes");
    }
  });

  uploadUrlBtn.addEventListener("click", async () => {
    const url = urlInput.value.trim();
    if (!url) {
      setUploadStatus("error", "Enter a valid http/https URL.");
      return;
    }
    setUploadStatus("loading", "Fetching & indexing webpage…");
    try {
      const res = await fetch(apiUrl("/api/upload-url"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }),
      });
      const data = await parseJsonSafe(res);
      if (!res.ok) {
        setUploadStatus("error", data.error || `Failed to index URL (HTTP ${res.status})`);
        return;
      }
      selectedDocIds.add(data.doc_id);
      urlInput.value = "";
      await syncDocuments(`Indexed "${data.filename}" (${data.chunks_loaded} chunks)`);
    } catch (err) {
      setUploadStatus("error", err.message || "Failed to fetch URL");
    }
  });

  // Drag & drop
  ["dragenter", "dragover"].forEach((evt) =>
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
    })
  );
  dropZone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files?.length) uploadFiles(e.dataTransfer.files);
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files?.length) uploadFiles(fileInput.files);
  });

  resetBtn.addEventListener("click", async () => {
    try {
      await fetch(apiUrl("/api/reset"), { method: "DELETE" });
    } catch {
      // handled by sync
    }
    selectedDocIds.clear();
    dropZoneLabel.textContent = "Drop files or click to browse";
    await syncDocuments("Library cleared");
  });

  // ── Chat UI & Streaming ────────────────────────────────────
  function scrollChatToBottom() {
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function appendUserMessage(text, persist = true) {
    const placeholder = document.getElementById("chat-placeholder");
    if (placeholder) placeholder.remove();

    const el = document.createElement("div");
    el.className = "chat-msg-user";
    el.textContent = text;
    chatLog.appendChild(el);
    scrollChatToBottom();

    if (persist) {
      const sess = getActiveSession();
      if (sess) {
        if (sess.messages.length === 0) {
          sess.title = text.slice(0, 34) + (text.length > 34 ? "…" : "");
          renderSessionList();
        }
        sess.messages.push({ role: "user", content: text });
        saveSessions();
      }
    }
  }

  function createBotMessageContainer() {
    const placeholder = document.getElementById("chat-placeholder");
    if (placeholder) placeholder.remove();

    const el = document.createElement("div");
    el.className = "chat-msg-bot";
    el.innerHTML = `
      <div class="msg-toolbar">
        <span class="demo-badge">Thinking…</span>
        <div class="msg-mini-actions">
          <button type="button" class="mini-btn copy-msg-btn" title="Copy answer">Copy</button>
          <button type="button" class="mini-btn speak-msg-btn" title="Read aloud">🔊 Listen</button>
        </div>
      </div>
      <div class="md-body"><div class="chat-typing"><span></span><span></span><span></span></div></div>
    `;
    chatLog.appendChild(el);
    scrollChatToBottom();
    return el;
  }

  function wireBotMessageActions(el, rawText) {
    const copyBtn = el.querySelector(".copy-msg-btn");
    const speakBtn = el.querySelector(".speak-msg-btn");

    if (copyBtn) {
      copyBtn.onclick = async () => {
        try {
          await navigator.clipboard.writeText(rawText);
          copyBtn.textContent = "Copied!";
          setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
        } catch {
          // ignore
        }
      };
    }

    if (speakBtn) {
      speakBtn.onclick = () => {
        if (!("speechSynthesis" in window)) return;
        if (window.speechSynthesis.speaking) {
          window.speechSynthesis.cancel();
          speakBtn.textContent = "🔊 Listen";
          return;
        }
        const utter = new SpeechSynthesisUtterance(rawText.replace(/[#*`]/g, ""));
        utter.onend = () => (speakBtn.textContent = "🔊 Listen");
        speakBtn.textContent = "⏹ Stop";
        window.speechSynthesis.speak(utter);
      };
    }
  }

  function appendBotMessage(msg, persist = true) {
    const el = createBotMessageContainer();
    const badge = el.querySelector(".demo-badge");
    const mdBody = el.querySelector(".md-body");
    badge.textContent = "StudyMeta AI";
    mdBody.innerHTML = renderMarkdown(msg.content || "");
    wireBotMessageActions(el, msg.content || "");
    scrollChatToBottom();

    if (persist) {
      const sess = getActiveSession();
      if (sess) {
        sess.messages.push({
          role: "assistant",
          content: msg.content || "",
        });
        saveSessions();
      }
    }
  }

  function appendErrorMessage(message) {
    const el = document.createElement("div");
    el.className = "chat-msg-bot chat-msg-error";
    el.textContent = message;
    chatLog.appendChild(el);
    scrollChatToBottom();
  }

  function getHistoryForApi() {
    const sess = getActiveSession();
    if (!sess) return [];
    return sess.messages.slice(-6).map((m) => ({ role: m.role, content: m.content }));
  }

  async function sendQuery(queryText) {
    if (isBusy || !documents.length) return;
    switchMode("chat");

    const history = getHistoryForApi();
    appendUserMessage(queryText, true);

    isBusy = true;
    updateInteractiveState();

    const botEl = createBotMessageContainer();
    const badge = botEl.querySelector(".demo-badge");
    const mdBody = botEl.querySelector(".md-body");

    let fullText = "";
    let sources = [];
    let confidence = 0;
    let followUps = [];

    try {
      const res = await fetch(apiUrl("/api/query/stream"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: queryText,
          top_k: Number(topkSlider.value),
          doc_ids: getActiveDocIds(),
          history,
          depth: depthSelect.value,
        }),
      });

      if (!res.ok || !res.body) {
        const errData = await parseJsonSafe(res);
        throw new Error(errData.error || "Streaming request failed.");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let sseBuffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        sseBuffer += decoder.decode(value, { stream: true });

        const frames = sseBuffer.split("\n\n");
        sseBuffer = frames.pop() || "";

        for (const frame of frames) {
          const lines = frame.split("\n");
          let eventName = "message";
          let dataStr = "";
          for (const line of lines) {
            if (line.startsWith("event:")) eventName = line.slice(6).trim();
            else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
          }
          if (!dataStr) continue;
          const payload = JSON.parse(dataStr);

          if (eventName === "sources") {
            badge.textContent = "StudyMeta AI";
          } else if (eventName === "token") {
            fullText += payload.text || "";
            const cleanText = fullText.replace(/\s*\[Source\s+\d+\]/gi, "");
            mdBody.innerHTML = renderMarkdown(cleanText);
            scrollChatToBottom();
          } else if (eventName === "done") {
            // stream finished
          } else if (eventName === "error") {
            throw new Error(payload.error || "Model error");
          }
        }
      }

      const finalCleanText = fullText.replace(/\s*\[Source\s+\d+\]/gi, "").trim();
      wireBotMessageActions(botEl, finalCleanText);
      const sess = getActiveSession();
      if (sess) {
        sess.messages.push({
          role: "assistant",
          content: finalCleanText,
        });
        saveSessions();
      }
      scrollChatToBottom();
    } catch (err) {
      botEl.remove();
      appendErrorMessage(err.message || "Could not reach backend.");
    } finally {
      isBusy = false;
      updateInteractiveState();
    }
  }

  // ── One-Click Study Actions ────────────────────────────────
  async function triggerStudyAction(action) {
    if (isBusy || !documents.length) return;
    if (action === "quiz") {
      switchMode("quiz");
      await generateQuiz();
      return;
    }
    if (action === "flashcards") {
      switchMode("flashcards");
      await generateFlashcards();
      return;
    }

    switchMode("chat");
    const labels = {
      summary: "Generate Executive Summary & Overview",
      notes: "Create Exam-Ready Revision Notes",
      key_concepts: "Extract Key Concepts & Glossary Table",
      eli5: "Explain Simply (ELI5 Mode)",
      compare: "Compare Selected Documents",
    };

    appendUserMessage(labels[action] || action, true);
    const botEl = createBotMessageContainer();
    botEl.querySelector(".demo-badge").textContent = "Thinking…";

    isBusy = true;
    updateInteractiveState();

    try {
      const res = await fetch(apiUrl("/api/study-action"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action,
          doc_ids: getActiveDocIds(),
          depth: depthSelect.value,
        }),
      });
      const data = await parseJsonSafe(res);
      if (!res.ok) {
        throw new Error(data.error || "Study action failed");
      }

      botEl.remove();
      appendBotMessage(
        {
          content: (data.answer || "").replace(/\s*\[Source\s+\d+\]/gi, "").trim(),
        },
        true
      );
    } catch (err) {
      botEl.remove();
      appendErrorMessage(err.message || "Study action failed");
    } finally {
      isBusy = false;
      updateInteractiveState();
    }
  }

  actionChips.forEach((chip) => {
    chip.addEventListener("click", () => triggerStudyAction(chip.dataset.action));
  });

  // ── Interactive Quiz ───────────────────────────────────────
  async function generateQuiz() {
    if (isBusy || !documents.length) return;
    isBusy = true;
    updateInteractiveState();
    quizContainer.innerHTML = `<div class="tool-empty">Generating practice questions from your study material…</div>`;

    try {
      const res = await fetch(apiUrl("/api/study-action"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "quiz",
          doc_ids: getActiveDocIds(),
          count: Number(quizCountSelect.value),
          topic: quizTopicInput.value.trim(),
        }),
      });
      const data = await parseJsonSafe(res);
      if (!res.ok) throw new Error(data.error || "Could not generate quiz");
      renderQuiz(data.quiz || {});
    } catch (err) {
      quizContainer.innerHTML = `<div class="tool-empty">${escapeHtml(err.message)}</div>`;
    } finally {
      isBusy = false;
      updateInteractiveState();
    }
  }

  function renderQuiz(quiz) {
    const questions = quiz.questions || [];
    if (!questions.length) {
      quizContainer.innerHTML = `<div class="tool-empty">No questions generated. Try again.</div>`;
      return;
    }

    let score = 0;
    let answered = 0;

    quizContainer.innerHTML = "";
    const header = document.createElement("div");
    header.className = "quiz-header-bar";
    header.innerHTML = `<span>${escapeHtml(quiz.title || "Practice Quiz")}</span><span id="quiz-score-label">Score: 0 / ${questions.length}</span>`;
    quizContainer.appendChild(header);

    questions.forEach((q, qIdx) => {
      const card = document.createElement("div");
      card.className = "quiz-card";
      card.innerHTML = `<div class="quiz-q-title">${qIdx + 1}. ${escapeHtml(q.question)}</div>`;

      const optsDiv = document.createElement("div");
      optsDiv.className = "quiz-options";

      const expDiv = document.createElement("div");
      expDiv.className = "quiz-explanation";
      expDiv.style.display = "none";

      (q.options || []).forEach((optText, oIdx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "quiz-option";
        btn.textContent = optText;
        btn.addEventListener("click", () => {
          const allBtns = optsDiv.querySelectorAll(".quiz-option");
          allBtns.forEach((b) => (b.disabled = true));

          const correctIdx = Number(q.correct_index);
          if (oIdx === correctIdx) {
            btn.classList.add("correct");
            score++;
          } else {
            btn.classList.add("wrong");
            if (allBtns[correctIdx]) allBtns[correctIdx].classList.add("correct");
          }
          answered++;
          document.getElementById("quiz-score-label").textContent = `Score: ${score} / ${questions.length} (${answered} answered)`;
          expDiv.innerHTML = `<strong>Explanation:</strong> ${escapeHtml(q.explanation || "")}`;
          expDiv.style.display = "block";
        });
        optsDiv.appendChild(btn);
      });

      card.appendChild(optsDiv);
      card.appendChild(expDiv);
      quizContainer.appendChild(card);
    });
  }

  generateQuizBtn.addEventListener("click", generateQuiz);

  // ── Interactive Flashcards ─────────────────────────────────
  async function generateFlashcards() {
    if (isBusy || !documents.length) return;
    isBusy = true;
    updateInteractiveState();
    flashcardsContainer.innerHTML = `<div class="tool-empty">Building active-recall flashcards from your documents…</div>`;

    try {
      const res = await fetch(apiUrl("/api/study-action"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "flashcards",
          doc_ids: getActiveDocIds(),
          count: Number(cardsCountSelect.value),
          topic: cardsTopicInput.value.trim(),
        }),
      });
      const data = await parseJsonSafe(res);
      if (!res.ok) throw new Error(data.error || "Could not generate flashcards");
      renderFlashcards(data.flashcards || {});
    } catch (err) {
      flashcardsContainer.innerHTML = `<div class="tool-empty">${escapeHtml(err.message)}</div>`;
    } finally {
      isBusy = false;
      updateInteractiveState();
    }
  }

  function renderFlashcards(deck) {
    let cards = [...(deck.cards || [])];
    if (!cards.length) {
      flashcardsContainer.innerHTML = `<div class="tool-empty">No flashcards generated. Try again.</div>`;
      return;
    }

    let current = 0;
    let showBack = false;
    let showHint = false;
    const mastered = new Set();

    function draw() {
      const card = cards[current];
      flashcardsContainer.innerHTML = `
        <div class="flashcard-deck">
          <div class="flashcard-meta">
            <span>Card ${current + 1} of ${cards.length} · ${escapeHtml(card.topic || "Study Concept")}</span>
            <span>Mastered: ${mastered.size} / ${cards.length}</span>
          </div>
          <div class="flashcard-box" id="flashcard-box" title="Click to flip">
            <span class="flashcard-side-label">${showBack ? "Answer / Explanation" : "Question / Prompt (Click to flip)"}</span>
            <div class="flashcard-content">${escapeHtml(showBack ? card.back : card.front)}</div>
            ${!showBack && showHint && card.hint ? `<div class="flashcard-hint">Hint: ${escapeHtml(card.hint)}</div>` : ""}
          </div>
          <div class="flashcard-controls">
            <button type="button" class="btn btn-outline btn-xs" id="fc-prev">← Prev</button>
            <button type="button" class="btn btn-outline btn-xs" id="fc-hint">${showHint ? "Hide Hint" : "💡 Hint"}</button>
            <button type="button" class="btn btn-primary btn-xs" id="fc-flip">Flip Card</button>
            <button type="button" class="btn btn-outline btn-xs" id="fc-master">${mastered.has(current) ? "✓ Mastered" : "Mark Mastered"}</button>
            <button type="button" class="btn btn-outline btn-xs" id="fc-shuffle">🔀 Shuffle</button>
            <button type="button" class="btn btn-outline btn-xs" id="fc-next">Next →</button>
          </div>
        </div>
      `;

      const flip = () => {
        showBack = !showBack;
        draw();
      };
      document.getElementById("flashcard-box").onclick = flip;
      document.getElementById("fc-flip").onclick = flip;
      document.getElementById("fc-hint").onclick = () => {
        showHint = !showHint;
        draw();
      };
      document.getElementById("fc-prev").onclick = () => {
        current = (current - 1 + cards.length) % cards.length;
        showBack = false;
        showHint = false;
        draw();
      };
      document.getElementById("fc-next").onclick = () => {
        current = (current + 1) % cards.length;
        showBack = false;
        showHint = false;
        draw();
      };
      document.getElementById("fc-master").onclick = () => {
        if (mastered.has(current)) mastered.delete(current);
        else mastered.add(current);
        draw();
      };
      document.getElementById("fc-shuffle").onclick = () => {
        cards = cards.sort(() => Math.random() - 0.5);
        mastered.clear();
        current = 0;
        showBack = false;
        showHint = false;
        draw();
      };
    }

    draw();
  }

  generateCardsBtn.addEventListener("click", generateFlashcards);

  // ── Mode Switching & Modals & Export ───────────────────────
  function switchMode(mode) {
    modeTabs.forEach((t) => t.classList.toggle("active", t.dataset.mode === mode));
    document.querySelectorAll(".mode-pane").forEach((p) => p.classList.remove("active"));
    const pane = document.getElementById(`mode-pane-${mode}`);
    if (pane) pane.classList.add("active");
  }

  modeTabs.forEach((tab) => {
    tab.addEventListener("click", () => switchMode(tab.dataset.mode));
  });

  function openSourceModal(src, filename, pct) {
    modalSourceTitle.textContent = filename;
    modalSourceMeta.textContent = `Page ${src.page || "N/A"} · ${pct}% similarity match`;
    modalSourceText.textContent = src.full_text || src.preview || "No text preview available.";
    sourceModal.classList.add("open");
    sourceModal.setAttribute("aria-hidden", "false");
  }

  function closeSourceModal() {
    sourceModal.classList.remove("open");
    sourceModal.setAttribute("aria-hidden", "true");
  }

  modalCloseBtn.addEventListener("click", closeSourceModal);
  sourceModal.addEventListener("click", (e) => {
    if (e.target === sourceModal) closeSourceModal();
  });

  exportChatBtn.addEventListener("click", () => {
    const sess = getActiveSession();
    if (!sess || !sess.messages.length) return;
    const mdLines = [`# ${sess.title}\n`];
    sess.messages.forEach((m) => {
      mdLines.push(m.role === "user" ? `## Question\n${m.content}\n` : `## StudyMeta AI\n${m.content}\n`);
    });
    const blob = new Blob([mdLines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${sess.title.replace(/[^a-z0-9]+/gi, "-").toLowerCase()}.md`;
    a.click();
    URL.revokeObjectURL(url);
  });

  clearChatBtn.addEventListener("click", () => {
    const sess = getActiveSession();
    if (!sess) return;
    sess.messages = [];
    saveSessions();
    renderChatFromSession();
  });

  newSessionBtn.addEventListener("click", () => createSession());

  topkSlider.addEventListener("input", () => {
    topkValue.textContent = topkSlider.value;
  });

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = chatInput.value.trim();
    if (!text || !documents.length || isBusy) return;
    chatInput.value = "";
    sendQuery(text);
  });

  // Voice input (optional Web Speech API)
  if (voiceBtn && ("SpeechRecognition" in window || "webkitSpeechRecognition" in window)) {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    const recognition = new SpeechRec();
    recognition.lang = "en-US";
    recognition.interimResults = false;
    let listening = false;

    voiceBtn.addEventListener("click", () => {
      if (listening) {
        recognition.stop();
        return;
      }
      listening = true;
      voiceBtn.classList.add("recording");
      recognition.start();
    });

    recognition.onresult = (event) => {
      const transcript = event.results?.[0]?.[0]?.transcript || "";
      if (transcript) {
        chatInput.value = transcript;
        chatInput.focus();
      }
    };
    recognition.onend = () => {
      listening = false;
      voiceBtn.classList.remove("recording");
    };
    recognition.onerror = () => {
      listening = false;
      voiceBtn.classList.remove("recording");
    };
  }

  // Keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeSourceModal();
    } else if (e.key === "/" && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) {
      if (!chatInput.disabled) {
        e.preventDefault();
        chatInput.focus();
      }
    } else if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "n") {
      e.preventDefault();
      createSession();
    }
  });

  // ── Interactive Study Mode Explorer ────────────────────────
  const explorerStage = document.getElementById("explorer-stage");
  const explorerButtons = document.querySelectorAll(".explorer-mode-btn");

  const PREVIEW_MCQS = [
    {
      question: "Which property allows Dynamic Programming to avoid recomputing identical subproblems?",
      options: [
        "Greedy Choice Property",
        "Overlapping Subproblems + Memoization/Tabulation",
        "Divide and Conquer Partitioning",
        "Randomization",
      ],
      correct: 1,
      explanation: "DP caches results of overlapping subproblems so each state is solved once instead of exponentially many times.",
      source: "Algorithms-Notes.pdf · p.1",
      match: 95,
    },
    {
      question: "Which organelle generates most of a eukaryotic cell's ATP via oxidative phosphorylation?",
      options: ["Golgi Apparatus", "Lysosome", "Mitochondria", "Ribosome"],
      correct: 2,
      explanation: "Mitochondria run the electron transport chain and ATP synthase across their inner membrane to synthesize ATP.",
      source: "Cell-Biology-Ch3.pdf · p.4",
      match: 93,
    },
    {
      question: "Which shortest-path algorithm works correctly even when a graph contains negative edge weights?",
      options: ["Dijkstra's Algorithm", "Bellman-Ford Algorithm", "Breadth-First Search", "Prim's Algorithm"],
      correct: 1,
      explanation: "Bellman-Ford relaxes all edges V-1 times in O(VE) time and detects negative-weight cycles, whereas Dijkstra assumes non-negative edges.",
      source: "Graphs-Lecture2.pptx · Slide 9",
      match: 91,
    },
    {
      question: "In Database Normalization, 3NF (Third Normal Form) specifically eliminates which dependency?",
      options: ["Partial dependency", "Transitive dependency", "Multi-valued dependency", "Primary key uniqueness"],
      correct: 1,
      explanation: "2NF removes partial dependencies on composite keys, while 3NF removes transitive dependencies between non-key attributes.",
      source: "DBMS-Revision.docx · p.6",
      match: 89,
    },
    {
      question: "Which HTTP method is idempotent and typically used to replace or update an existing resource completely?",
      options: ["POST", "PUT", "CONNECT", "PATCH"],
      correct: 1,
      explanation: "PUT is defined as idempotent — repeating the same PUT request yields the same server state, unlike POST.",
      source: "Computer-Networks-Notes.md · p.2",
      match: 90,
    },
    {
      question: "In the Calvin Cycle of photosynthesis, which enzyme catalyzes carbon fixation of CO₂?",
      options: ["ATP Synthase", "Catalase", "RuBisCO", "Amylase"],
      correct: 2,
      explanation: "RuBisCO fixes atmospheric CO₂ onto RuBP in the chloroplast stroma to initiate sugar synthesis.",
      source: "Biology-Photosynthesis.pdf · p.3",
      match: 94,
    },
  ];

  const PREVIEW_CARDS = [
    {
      front: "How do the two stages of photosynthesis depend on each other?",
      back: "Light-dependent reactions (thylakoids) produce ATP & NADPH + release O₂; the Calvin Cycle (stroma) uses them to fix CO₂ into sugar.",
      hint: "Think thylakoid outputs → stroma inputs",
      topic: "Cell Biology · Ch. 4",
    },
    {
      front: "Memoization vs. Tabulation in Dynamic Programming?",
      back: "Memoization is Top-Down recursion with caching; Tabulation is Bottom-Up iterative filling of a DP table from base cases.",
      hint: "Recursion + cache vs. loop + table",
      topic: "Algorithms · DP",
    },
    {
      front: "What is the difference between a Process and a Thread in an OS?",
      back: "A Process has its own isolated memory space; Threads within the same process share heap/code memory and communicate faster.",
      hint: "Isolated address space vs. shared memory",
      topic: "Operating Systems · Ch. 3",
    },
    {
      front: "Why does Binary Search require O(log n) time?",
      back: "Each comparison cuts the remaining sorted search interval in half until the target is found or the range is empty.",
      hint: "Halving the search space each step",
      topic: "Data Structures",
    },
  ];

  let previewMode = "quiz";
  let previewQuizIdx = 0;
  let previewQuizScore = 0;
  let previewQuizAnswered = false;
  let previewCardIdx = 0;
  let previewCardFlipped = false;
  let previewAutoTimer = null;

  function stopPreviewAutoRotate() {
    if (previewAutoTimer) {
      clearInterval(previewAutoTimer);
      previewAutoTimer = null;
    }
  }

  function startPreviewAutoRotate() {
    stopPreviewAutoRotate();
    previewAutoTimer = setInterval(() => {
      if (previewMode === "quiz" && !previewQuizAnswered) {
        previewQuizIdx = (previewQuizIdx + 1) % PREVIEW_MCQS.length;
        renderExplorerPreview("quiz", true);
      }
    }, 7000);
  }

  function renderExplorerPreview(mode, fromTimer = false) {
    if (!explorerStage) return;
    previewMode = mode;

    if (mode !== "quiz") {
      stopPreviewAutoRotate();
    } else if (!fromTimer && !previewQuizAnswered) {
      startPreviewAutoRotate();
    }

    if (mode === "quiz") {
      const q = PREVIEW_MCQS[previewQuizIdx];
      explorerStage.innerHTML = `
        <div class="explorer-stage-header">
          <span class="explorer-stage-tag">MCQ ${previewQuizIdx + 1} / ${PREVIEW_MCQS.length} · SCORE ${previewQuizScore}</span>
          <div style="display:flex;gap:10px;align-items:center;">
            <button type="button" class="text-btn" id="preview-next-mcq">Next MCQ →</button>
            <a href="#demo" class="text-btn">Try on your docs ↓</a>
          </div>
        </div>
        <div class="quiz-card" style="margin-bottom:0;">
          <div class="quiz-q-title">${escapeHtml(q.question)}</div>
          <div class="quiz-options" id="preview-quiz-opts">
            ${q.options
              .map(
                (opt, idx) =>
                  `<button type="button" class="quiz-option" data-idx="${idx}">${escapeHtml(opt)}</button>`
              )
              .join("")}
          </div>
          <div class="quiz-explanation" id="preview-quiz-exp" style="display:none;"></div>
        </div>
      `;

      const nextMcq = () => {
        previewQuizIdx = (previewQuizIdx + 1) % PREVIEW_MCQS.length;
        previewQuizAnswered = false;
        renderExplorerPreview("quiz");
      };

      document.getElementById("preview-next-mcq").addEventListener("click", nextMcq);

      const opts = explorerStage.querySelectorAll("#preview-quiz-opts .quiz-option");
      const exp = document.getElementById("preview-quiz-exp");
      opts.forEach((btn) => {
        btn.addEventListener("click", () => {
          previewQuizAnswered = true;
          stopPreviewAutoRotate();
          const chosen = Number(btn.dataset.idx);
          opts.forEach((b, i) => {
            b.disabled = true;
            if (i === q.correct) b.classList.add("correct");
          });
          if (chosen === q.correct) {
            previewQuizScore++;
          } else {
            btn.classList.add("wrong");
          }
          explorerStage.querySelector(".explorer-stage-tag").textContent =
            `MCQ ${previewQuizIdx + 1} / ${PREVIEW_MCQS.length} · SCORE ${previewQuizScore}`;
          exp.innerHTML = `<strong>${chosen === q.correct ? "Correct!" : "Not quite!"}</strong> ${escapeHtml(q.explanation)} <button type="button" class="text-btn" id="preview-inline-next" style="margin-left:6px;">Next Question →</button>`;
          exp.style.display = "block";
          document.getElementById("preview-inline-next").addEventListener("click", nextMcq);
        });
      });
      return;
    }

    if (mode === "flashcard") {
      const card = PREVIEW_CARDS[previewCardIdx];
      explorerStage.innerHTML = `
        <div class="explorer-stage-header">
          <span class="explorer-stage-tag">CARD ${previewCardIdx + 1} / ${PREVIEW_CARDS.length} · CLICK TO FLIP</span>
          <div style="display:flex;gap:10px;align-items:center;">
            <button type="button" class="text-btn" id="preview-next-card">Next Card →</button>
            <a href="#demo" class="text-btn">Generate full deck ↓</a>
          </div>
        </div>
        <div class="flashcard-box" id="preview-flashcard">
          <span class="flashcard-side-label">${previewCardFlipped ? "Answer (Click to flip back)" : "Question (Click to reveal answer)"}</span>
          <div class="flashcard-content">${escapeHtml(previewCardFlipped ? card.back : card.front)}</div>
          <div class="flashcard-hint">${escapeHtml(previewCardFlipped ? "Topic: " + card.topic : "Hint: " + card.hint)}</div>
        </div>
      `;
      document.getElementById("preview-flashcard").addEventListener("click", () => {
        previewCardFlipped = !previewCardFlipped;
        renderExplorerPreview("flashcard");
      });
      document.getElementById("preview-next-card").addEventListener("click", () => {
        previewCardIdx = (previewCardIdx + 1) % PREVIEW_CARDS.length;
        previewCardFlipped = false;
        renderExplorerPreview("flashcard");
      });
      return;
    }

    const previews = {
      summary: {
        tag: "EXECUTIVE SUMMARY · FULL DOCUMENT",
        md: `### Main Topic\nCovers **Dynamic Programming** optimization patterns and classic graph shortest-path algorithms.\n\n### Key Takeaways\n- **Memoization vs. Tabulation**: Top-down recursion with caching vs. bottom-up iterative tables.\n- **0/1 Knapsack**: Runs in \`O(nW)\` pseudo-polynomial time [Source 1].\n- **Dijkstra vs. Bellman-Ford**: \`O((V+E) log V)\` for non-negative weights; \`O(VE)\` when negative edges exist.`,
      },
      notes: {
        tag: "EXAM REVISION NOTES · STRUCTURED",
        md: `### Quick Formula & Complexity Sheet\n| Algorithm | Time | Negative Weights? |\n|---|---|---|\n| 0/1 Knapsack | \`O(nW)\` | N/A |\n| Dijkstra (Min-Heap) | \`O((V+E) log V)\` | No |\n| Bellman-Ford | \`O(VE)\` | Yes |\n\n### Exam Watch-Out\n- Never use Dijkstra if negative edge weights exist — switch to Bellman-Ford.`,
      },
      eli5: {
        tag: "ELI5 INTUITION MODE · BEGINNER FRIENDLY",
        md: `### Memoization Explained Simply\nImagine someone asks you **"What is 17 × 24?"** You calculate \`408\` once and write it on a sticky note.\n\nNext time they ask the same question, you don't multiply again — you just **glance at your sticky note**! That sticky note is **Memoization** in Dynamic Programming.`,
      },
    };

    const item = previews[mode] || previews.summary;
    explorerStage.innerHTML = `
      <div class="explorer-stage-header">
        <span class="explorer-stage-tag">${item.tag}</span>
        <a href="#demo" class="text-btn">Run in Studio ↓</a>
      </div>
      <div class="md-body">${renderMarkdown(item.md)}</div>
    `;
  }

  explorerButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      explorerButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      previewCardFlipped = false;
      previewQuizAnswered = false;
      renderExplorerPreview(btn.dataset.preview);
    });
  });

  renderExplorerPreview("quiz");

  // Init
  renderSessionList();
  renderChatFromSession();
  syncDocuments();
})();

// ─── Scroll reveal for cards ─────────────────────────────────
const revealTargets = document.querySelectorAll(".pipeline-card, .feature-card");

if (!prefersReducedMotion && "IntersectionObserver" in window) {
  revealTargets.forEach((el) => {
    el.style.opacity = "0";
    el.style.transform = "translateY(14px)";
    el.style.transition = "opacity 500ms ease, transform 500ms ease";
  });

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry, i) => {
        if (entry.isIntersecting) {
          const el = entry.target;
          setTimeout(() => {
            el.style.opacity = "1";
            el.style.transform = "translateY(0)";
          }, i * 40);
          observer.unobserve(el);
        }
      });
    },
    { threshold: 0.15 }
  );

  revealTargets.forEach((el) => observer.observe(el));
}

// ===== Theme Toggle =====
const themeToggle = document.getElementById("check-apple");

if (localStorage.getItem("theme") === "light") {
  document.body.classList.add("light-theme");
  if (themeToggle) themeToggle.checked = true;
}

if (themeToggle) {
  themeToggle.addEventListener("change", () => {
    if (themeToggle.checked) {
      document.body.classList.add("light-theme");
      localStorage.setItem("theme", "light");
    } else {
      document.body.classList.remove("light-theme");
      localStorage.setItem("theme", "dark");
    }
  });
}