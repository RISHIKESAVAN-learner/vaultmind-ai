const state = {
  selectedFile: null,
  flashcards: [],
  dueOnly: true,
  cardIndex: 0,
};

const PALETTE = ["#38bdf8", "#10b981", "#818cf8", "#f59e0b", "#f43f5e", "#22d3ee", "#a78bfa", "#94a3b8"];

const $ = (id) => document.getElementById(id);

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || data);
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return data;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatSimpleMarkdown(text) {
  return escapeHtml(text)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
}

function showIngestStatus(msg, isError = false) {
  const el = $("ingestStatus");
  el.textContent = msg;
  el.classList.remove("hidden", "error");
  if (isError) el.classList.add("error");
}

/* ---------- Navigation Tabs ---------- */
function switchTab(tabName) {
  document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
}

document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

document.querySelectorAll(".mini-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mini-tab").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".ingest-pane").forEach((p) => p.classList.toggle("active", p.id === `ingest-${btn.dataset.ingest}`));
  });
});

/* ---------- Refresh Data ---------- */
async function refreshAll() {
  await Promise.all([
    loadHealth(),
    loadDocuments(),
    loadExpenses(),
    loadReminders(),
    loadFlashcards(),
    loadSecurityLogs(),
    loadBenchmarks(),
  ]);
}

async function loadHealth() {
  const data = await api("/api/health");
  const s = data.stats;
  $("kpiDocs").textContent = `${s.documents} / ${s.chunks}`;
  $("kpiSpend").textContent = `₹${Number(s.total_spend_inr).toLocaleString("en-IN", { minimumFractionDigits: 2 })}`;
  $("kpiReminders").textContent = s.pending_reminders;
  $("kpiCards").textContent = `${s.due_flashcards} / ${s.total_flashcards}`;

  const dot = $("ollamaBadge");
  const txt = $("ollamaText");
  if (data.ollama.online) {
    dot.className = "status-dot online";
    txt.textContent = `Ollama: ${data.ollama.active_model}`;
  } else {
    dot.className = "status-dot offline";
    txt.textContent = "Ollama Offline (Local Fallback)";
  }
}

async function loadDocuments() {
  const { documents } = await api("/api/documents");
  $("docCountBadge").textContent = documents.length;
  const list = $("documentList");
  if (!documents.length) {
    list.innerHTML = `<div class="empty-state">No documents yet. Drop a file or click <strong>Load Demo Workspace</strong>.</div>`;
    return;
  }
  list.innerHTML = documents
    .map((d) => {
      const piiBadge = d.pii_count > 0 ? `<span class="badge badge-warn">🔒 ${d.pii_count} PII Masked</span>` : "";
      const riskBadge =
        d.risk_label === "phishing_scam"
          ? `<span class="badge badge-danger">⚠ Risk ${Math.round(d.risk_score * 100)}%</span>`
          : `<span class="badge badge-emerald">✓ Safe</span>`;
      return `
        <div class="doc-item">
          <div>
            <div class="doc-title">${escapeHtml(d.title)}</div>
            <div class="doc-badges">
              <span class="badge">${escapeHtml(d.source_type.toUpperCase())} • ${d.page_count}p</span>
              ${riskBadge}
              ${piiBadge}
            </div>
          </div>
          <button class="btn btn-ghost btn-sm" onclick="deleteDoc(${d.id})" title="Delete">✕</button>
        </div>`;
    })
    .join("");
}

window.deleteDoc = async (id) => {
  await api(`/api/documents/${id}`, { method: "DELETE" });
  await refreshAll();
};

/* ---------- File / Note / URL Ingestion ---------- */
const dropzone = $("dropzone");
const fileInput = $("fileInput");

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) selectFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) selectFile(fileInput.files[0]);
});

function selectFile(file) {
  state.selectedFile = file;
  dropzone.querySelector("strong").textContent = `Selected: ${file.name}`;
  $("uploadBtn").disabled = false;
}

$("uploadBtn").addEventListener("click", async () => {
  if (!state.selectedFile) return;
  const fd = new FormData();
  fd.append("file", state.selectedFile);
  fd.append("hint_text", $("fileHintInput").value || "");
  fd.append("auto_parse_receipt", "true");
  $("uploadBtn").disabled = true;
  try {
    const res = await api("/api/ingest/file", { method: "POST", body: fd });
    const expMsg = res.extracted_expense
      ? ` | Auto-logged ₹${res.extracted_expense.amount} (${res.extracted_expense.category})`
      : "";
    showIngestStatus(`Indexed ${res.title} (${res.chunk_count} chunks)${expMsg}`);
    state.selectedFile = null;
    $("fileHintInput").value = "";
    dropzone.querySelector("strong").textContent = "Drop PDF, Receipt Image, or TXT";
    await refreshAll();
  } catch (err) {
    showIngestStatus(err.message, true);
    $("uploadBtn").disabled = false;
  }
});

$("ingestNoteBtn").addEventListener("click", async () => {
  const title = $("noteTitle").value.trim() || "Quick Note";
  const content = $("noteContent").value.trim();
  if (!content) return;
  try {
    const res = await api("/api/ingest/note", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, content, auto_parse_receipt: true }),
    });
    const expMsg = res.extracted_expense ? ` | Auto-logged ₹${res.extracted_expense.amount}` : "";
    showIngestStatus(`Indexed note "${res.title}" (${res.security.pii_count} PII masked)${expMsg}`);
    $("noteTitle").value = "";
    $("noteContent").value = "";
    await refreshAll();
  } catch (err) {
    showIngestStatus(err.message, true);
  }
});

$("ingestUrlBtn").addEventListener("click", async () => {
  const url = $("urlInput").value.trim();
  if (!url) return;
  try {
    const res = await api("/api/ingest/url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    showIngestStatus(`Fetched & indexed "${res.title}" safely.`);
    $("urlInput").value = "";
    await refreshAll();
  } catch (err) {
    showIngestStatus(`Guardrail Blocked / Error: ${err.message}`, true);
  }
});

/* ---------- Copilot Chat & Voice ---------- */
function appendChatMessage(role, content, meta = "", citations = []) {
  const feed = $("chatMessages");
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  let citHtml = "";
  if (citations && citations.length) {
    citHtml = `<div class="citations-box">${citations
      .map(
        (c) =>
          `<div class="citation-pill"><strong>[${escapeHtml(c.doc_title)} • Page ${c.page_num}]</strong> (RRF: ${c.rrf_score}) — ${escapeHtml(c.snippet)}...</div>`
      )
      .join("")}</div>`;
  }
  div.innerHTML = `
    <div class="msg-meta">${meta}</div>
    <div class="msg-body">${formatSimpleMarkdown(content)}</div>
    ${citHtml}
  `;
  feed.appendChild(div);
  feed.scrollTop = feed.scrollHeight;
}

async function sendCopilotQuery(query) {
  if (!query.trim()) return;
  appendChatMessage("user", query, "You");
  try {
    const res = await api("/api/copilot/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, use_ollama: $("useOllamaToggle").checked }),
    });
    const secBadge = res.security.pii_count > 0 ? ` • 🔒 ${res.security.pii_count} PII Masked` : "";
    const meta = `Copilot • Intent: <code>${res.intent}</code> (${Math.round(res.intent_confidence * 100)}%) • ${res.total_latency_ms}ms${secBadge}`;
    appendChatMessage("assistant", res.reply, meta, res.citations);
    await refreshAll();
  } catch (err) {
    appendChatMessage("assistant", `Error: ${err.message}`, "System Error");
  }
}

$("chatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("chatInput").value.trim();
  if (!q) return;
  $("chatInput").value = "";
  await sendCopilotQuery(q);
});

document.querySelectorAll(".chip").forEach((c) => {
  c.addEventListener("click", () => sendCopilotQuery(c.dataset.prompt));
});

// Web Speech API Voice Input
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
if (SpeechRecognition) {
  const recog = new SpeechRecognition();
  recog.lang = "en-IN";
  recog.interimResults = false;
  $("voiceBtn").addEventListener("click", () => {
    $("voiceBtn").classList.add("listening");
    recog.start();
  });
  recog.onresult = async (ev) => {
    $("voiceBtn").classList.remove("listening");
    const transcript = ev.results[0][0].transcript;
    $("chatInput").value = transcript;
    await sendCopilotQuery(transcript);
  };
  recog.onerror = () => $("voiceBtn").classList.remove("listening");
  recog.onend = () => $("voiceBtn").classList.remove("listening");
} else {
  $("voiceBtn").title = "SpeechRecognition unsupported in this browser";
}

/* ---------- Expenses & Donut Chart ---------- */
function drawDonutChart(byCategory) {
  const canvas = $("expenseChart");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const entries = Object.entries(byCategory);
  const total = entries.reduce((acc, [, v]) => acc + v, 0);
  const legend = $("expenseLegend");

  if (!total) {
    ctx.strokeStyle = "rgba(148,163,184,0.2)";
    ctx.lineWidth = 24;
    ctx.beginPath();
    ctx.arc(120, 120, 82, 0, Math.PI * 2);
    ctx.stroke();
    legend.innerHTML = `<div class="muted">No expenses logged yet.</div>`;
    return;
  }

  let startAngle = -Math.PI / 2;
  entries.forEach(([cat, val], idx) => {
    const slice = (val / total) * Math.PI * 2;
    ctx.strokeStyle = PALETTE[idx % PALETTE.length];
    ctx.lineWidth = 28;
    ctx.beginPath();
    ctx.arc(120, 120, 82, startAngle, startAngle + slice);
    ctx.stroke();
    startAngle += slice;
  });

  ctx.fillStyle = "#f8fafc";
  ctx.font = "bold 16px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(`₹${Math.round(total).toLocaleString("en-IN")}`, 120, 125);

  legend.innerHTML = entries
    .sort((a, b) => b[1] - a[1])
    .map(
      ([cat, val], idx) => `
      <div class="legend-row">
        <span><span class="legend-dot" style="background:${PALETTE[idx % PALETTE.length]}"></span>${escapeHtml(cat)}</span>
        <strong>₹${val.toFixed(0)}</strong>
      </div>`
    )
    .join("");
}

async function loadExpenses() {
  const data = await api("/api/expenses");
  $("expenseTotalLabel").textContent = `Total: ₹${Number(data.total_inr).toLocaleString("en-IN", { minimumFractionDigits: 2 })}`;
  drawDonutChart(data.by_category);

  const tbody = $("expenseTableBody");
  if (!data.expenses.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-state">No expenses recorded yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = data.expenses
    .map(
      (e) => `
      <tr>
        <td>${escapeHtml(e.expense_date)}</td>
        <td>${escapeHtml(e.merchant)}</td>
        <td><span class="badge">${escapeHtml(e.category)}</span></td>
        <td>${Math.round(e.confidence * 100)}%</td>
        <td><strong>₹${Number(e.amount).toFixed(2)}</strong></td>
        <td><button class="btn btn-ghost btn-sm" onclick="deleteExpense(${e.id})">✕</button></td>
      </tr>`
    )
    .join("");
}

window.deleteExpense = async (id) => {
  await api(`/api/expenses/${id}`, { method: "DELETE" });
  await refreshAll();
};

$("expenseForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const merchant = $("expMerchant").value.trim();
  const amount = parseFloat($("expAmount").value);
  const category = $("expCategory").value || null;
  await api("/api/expenses", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ merchant, amount, category }),
  });
  $("expMerchant").value = "";
  $("expAmount").value = "";
  await refreshAll();
});

/* ---------- Flashcards (SM-2) ---------- */
async function loadFlashcards() {
  const { flashcards } = await api(`/api/flashcards?due_only=${state.dueOnly}`);
  state.flashcards = flashcards;
  state.cardIndex = 0;
  $("cardCountLabel").textContent = flashcards.length;
  renderActiveFlashcard();

  $("flashcardList").innerHTML = flashcards.length
    ? flashcards
        .map(
          (c) => `
        <div class="mini-card">
          <span class="badge">${escapeHtml(c.topic)} • Int ${c.interval_days}d</span>
          <p class="mt-xs"><strong>Q:</strong> ${escapeHtml(c.question)}</p>
          <p class="muted mt-xs">${escapeHtml(c.answer.slice(0, 90))}...</p>
        </div>`
        )
        .join("")
    : `<div class="empty-state">No flashcards match filter. Click "Toggle Due / All" or generate cards from your notes.</div>`;
}

function renderActiveFlashcard() {
  const box = $("flashcardBox");
  box.classList.remove("flipped");
  const controls = $("sm2Controls");
  if (!state.flashcards.length) {
    $("cardTopic").textContent = "Empty";
    $("cardQuestion").textContent = "No due flashcards right now. Click 'Generate Cards from Vault' or 'Toggle Due / All'.";
    $("cardAnswer").textContent = "Upload study notes first!";
    controls.classList.add("hidden");
    return;
  }
  const card = state.flashcards[state.cardIndex % state.flashcards.length];
  $("cardTopic").textContent = `${card.topic} (${state.cardIndex + 1}/${state.flashcards.length})`;
  $("cardQuestion").textContent = card.question;
  $("cardAnswer").textContent = card.answer;
  controls.classList.remove("hidden");
}

$("flashcardBox").addEventListener("click", () => $("flashcardBox").classList.toggle("flipped"));

document.querySelectorAll(".sm2-buttons button").forEach((btn) => {
  btn.addEventListener("click", async () => {
    if (!state.flashcards.length) return;
    const card = state.flashcards[state.cardIndex % state.flashcards.length];
    await api(`/api/flashcards/${card.id}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ quality: Number(btn.dataset.quality) }),
    });
    await refreshAll();
  });
});

$("genCardsBtn").addEventListener("click", async () => {
  try {
    await api("/api/flashcards/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic: "Vault Notes", count: 4, use_ollama: $("useOllamaToggle").checked }),
    });
    await refreshAll();
  } catch (err) {
    alert(err.message);
  }
});

$("showAllCardsBtn").addEventListener("click", async () => {
  state.dueOnly = !state.dueOnly;
  await loadFlashcards();
});

/* ---------- Reminders ---------- */
async function loadReminders() {
  const { reminders } = await api("/api/reminders");
  const list = $("reminderList");
  if (!reminders.length) {
    list.innerHTML = `<div class="empty-state">No reminders yet.</div>`;
    return;
  }
  list.innerHTML = reminders
    .map(
      (r) => `
      <div class="reminder-item ${r.status === "done" ? "done" : ""}">
        <div>
          <strong>${escapeHtml(r.title)}</strong>
          <div class="muted">Due: ${escapeHtml(r.due_at)} • Priority: ${escapeHtml(r.priority)}</div>
        </div>
        <div class="row-gap">
          <button class="btn btn-emerald btn-sm" onclick="toggleReminder(${r.id}, '${r.status === "done" ? "pending" : "done"}')">
            ${r.status === "done" ? "Reopen" : "✓ Done"}
          </button>
          <button class="btn btn-ghost btn-sm" onclick="deleteReminder(${r.id})">✕</button>
        </div>
      </div>`
    )
    .join("");
}

window.toggleReminder = async (id, status) => {
  await api(`/api/reminders/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status }),
  });
  await refreshAll();
};

window.deleteReminder = async (id) => {
  await api(`/api/reminders/${id}`, { method: "DELETE" });
  await refreshAll();
};

$("reminderForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  await api("/api/reminders", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      title: $("remTitle").value.trim(),
      due_at: $("remDue").value.trim(),
      priority: $("remPriority").value,
    }),
  });
  $("remTitle").value = "";
  $("remDue").value = "";
  await refreshAll();
});

/* ---------- Security & ML Benchmarks ---------- */
$("loadPhishSampleBtn").addEventListener("click", () => {
  $("secTestInput").value =
    "URGENT: Your SBI KYC expired! Send PAN ABCDE1234F, Aadhaar 4912 8831 7720, API sk-testkey1234567890abcdef and click http://sbi-kyc-update.xyz/verify";
});

$("runSecScanBtn").addEventListener("click", async () => {
  const text = $("secTestInput").value.trim();
  if (!text) return;
  const rep = await api("/api/security/scan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const el = $("secScanResult");
  el.classList.remove("hidden");
  el.innerHTML = `
    <div><strong>Risk Verdict:</strong> <span class="badge ${rep.risk_label === "phishing_scam" ? "badge-danger" : "badge-emerald"}">${rep.risk_label.toUpperCase()} (${Math.round(rep.risk_score * 100)}%)</span></div>
    <div class="mt-xs"><strong>PII & Secrets Masked (${rep.pii_count}):</strong> ${rep.pii_types.join(", ") || "None"}</div>
    <div class="mt-xs"><strong>Route Policy:</strong> <code>${escapeHtml(rep.recommended_route)}</code></div>
    <div class="mt-xs"><strong>Safe Redacted Prompt:</strong><br/><code>${escapeHtml(rep.redacted_text)}</code></div>
  `;
  await loadSecurityLogs();
});

async function loadSecurityLogs() {
  const { logs } = await api("/api/security/logs");
  const tbody = $("securityLogBody");
  if (!logs.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty-state">No security events logged yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = logs
    .slice(0, 12)
    .map(
      (l) => `
      <tr>
        <td>${escapeHtml(l.created_at.replace("T", " ").slice(0, 19))}</td>
        <td><code>${escapeHtml(l.action)}</code></td>
        <td>${l.pii_count > 0 ? `<span class="badge badge-warn">${l.pii_count} (${escapeHtml(l.pii_types.join(","))})</span>` : "0"}</td>
        <td><span class="badge ${l.risk_label === "phishing_scam" ? "badge-danger" : "badge-emerald"}">${escapeHtml(l.risk_label)} (${Math.round(l.risk_score * 100)}%)</span></td>
        <td><code>${escapeHtml(l.llm_routed_to)}</code></td>
      </tr>`
    )
    .join("");
}

async function loadBenchmarks() {
  const { ml_models, rag_evaluation } = await api("/api/benchmarks");
  const cards = [];
  for (const [name, m] of Object.entries(ml_models)) {
    cards.push(`
      <div class="bench-card">
        <strong>${escapeHtml(name)}</strong>
        <div>Acc: ${(m.test_accuracy * 100).toFixed(1)}% | F1: ${(m.test_f1_macro * 100).toFixed(1)}%</div>
        <div class="muted">5-Fold CV: ${(m.cv_5fold_mean * 100).toFixed(1)}% • ${m.avg_latency_ms} ms</div>
      </div>
    `);
  }
  cards.push(`
    <div class="bench-card">
      <strong>Hybrid RAG (BM25 + Dense RRF)</strong>
      <div>Recall@1: ${(rag_evaluation.recall_at_1 * 100).toFixed(0)}% | Faithfulness: ${(rag_evaluation.grounded_faithfulness * 100).toFixed(0)}%</div>
      <div class="muted">p50: ${rag_evaluation.p50_retrieval_ms}ms • p95: ${rag_evaluation.p95_retrieval_ms}ms</div>
    </div>
  `);
  $("benchmarksGrid").innerHTML = cards.join("");
}

$("retrainBtn").addEventListener("click", async () => {
  $("retrainBtn").disabled = true;
  $("retrainBtn").textContent = "Training...";
  await api("/api/benchmarks/retrain", { method: "POST" });
  $("retrainBtn").disabled = false;
  $("retrainBtn").textContent = "↻ Retrain & Eval";
  await loadBenchmarks();
});

/* ---------- Demo Workspace Seed ---------- */
$("seedDemoBtn").addEventListener("click", async () => {
  $("seedDemoBtn").disabled = true;
  $("seedDemoBtn").textContent = "Loading Demo...";
  try {
    const res = await api("/api/demo/seed", { method: "POST" });
    showIngestStatus(`Loaded ${res.documents.length} docs, ${res.expenses} expenses, ${res.reminders} reminders, ${res.flashcards} flashcards!`);
    await refreshAll();
  } finally {
    $("seedDemoBtn").disabled = false;
    $("seedDemoBtn").textContent = "⚡ Load Demo Workspace";
  }
});

/* ---------- Ctrl+K Command Palette ---------- */
function toggleCmdModal(open) {
  $("cmdModal").classList.toggle("hidden", !open);
  if (open) {
    $("cmdInput").value = "";
    $("cmdInput").focus();
  }
}
$("cmdPaletteBtn").addEventListener("click", () => toggleCmdModal(true));
document.querySelector(".modal-backdrop").addEventListener("click", () => toggleCmdModal(false));
document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    toggleCmdModal($("cmdModal").classList.contains("hidden"));
  } else if (e.key === "Escape") {
    toggleCmdModal(false);
  }
});

$("cmdInput").addEventListener("keydown", async (e) => {
  if (e.key === "Enter") {
    const q = $("cmdInput").value.trim();
    if (!q) return;
    toggleCmdModal(false);
    switchTab("copilot");
    await sendCopilotQuery(q);
  }
});

document.querySelectorAll(".cmd-item").forEach((item) => {
  item.addEventListener("click", async () => {
    toggleCmdModal(false);
    switchTab("copilot");
    await sendCopilotQuery(item.dataset.cmd);
  });
});

refreshAll();
