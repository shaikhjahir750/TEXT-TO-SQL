import {
  clearSessionMemory,
  escapeHtml,
  fetchSessionMemory,
  renderDynamicTable,
  streamQuery,
} from "./api.js";

const STORAGE_KEY = "northstar_sql_session_id";
let currentThreadId = localStorage.getItem(STORAGE_KEY) || generateSessionId();
let isStreaming = false;
let quotaReached = false;

function generateSessionId() {
  const id = typeof crypto !== "undefined" && crypto.randomUUID
    ? crypto.randomUUID().slice(0, 12)
    : `sess-${Date.now().toString(36)}`;
  localStorage.setItem(STORAGE_KEY, id);
  return id;
}

export function updateQuotaLockState(quota) {
  if (!quota) return;
  quotaReached = Boolean(quota.limit_reached);
  const banner = document.getElementById("quota-lock-banner");
  const limitNum = document.getElementById("lock-limit-num");
  const sendBtn = document.getElementById("chat-send-btn");
  const input = document.getElementById("chat-input");

  if (limitNum) limitNum.textContent = String(quota.daily_limit ?? 250);
  if (quotaReached) {
    banner.classList.remove("hidden");
    sendBtn.disabled = true;
    input.disabled = true;
    input.placeholder = "Daily API call limit reached. Queries are paused until reset.";
  } else {
    banner.classList.add("hidden");
    if (!isStreaming) sendBtn.disabled = false;
    input.disabled = false;
    input.placeholder =
      "Ask an analytical question (e.g., Show Delivered net revenue by category in 2025)…";
  }
}

async function refreshMemoryBadge() {
  document.getElementById("chat-session-id").textContent = currentThreadId;
  try {
    const mem = await fetchSessionMemory(currentThreadId);
    const badge = document.getElementById("chat-memory-badge");
    badge.textContent = `${mem.turn_count} / ${mem.window_size} turns`;
    badge.className = `status-pill ${mem.turn_count > 0 ? "ok" : "neutral"}`;
  } catch (_) {}
}

function appendUserMessage(text) {
  const container = document.getElementById("chat-messages");
  const empty = container.querySelector(".empty-chat");
  if (empty) empty.remove();

  const el = document.createElement("div");
  el.className = "msg msg-user";
  el.textContent = text;
  container.appendChild(el);
  container.scrollTop = container.scrollHeight;
}

function createAssistantMessage() {
  const container = document.getElementById("chat-messages");
  const el = document.createElement("div");
  el.className = "msg msg-assistant";
  el.innerHTML = `
    <div class="msg-stages"></div>
    <div class="msg-answer"><span class="muted small">Connecting…</span></div>
    <div class="msg-table hidden"></div>
    <div class="msg-sql hidden"></div>
    <div class="msg-meta"></div>
  `;
  container.appendChild(el);
  container.scrollTop = container.scrollHeight;
  return {
    root: el,
    stages: el.querySelector(".msg-stages"),
    answer: el.querySelector(".msg-answer"),
    table: el.querySelector(".msg-table"),
    sql: el.querySelector(".msg-sql"),
    meta: el.querySelector(".msg-meta"),
  };
}

function addStageBadge(stagesEl, label, done = true) {
  const badge = document.createElement("span");
  badge.className = `stage-badge ${done ? "done" : ""}`;
  badge.textContent = label;
  stagesEl.appendChild(badge);
}

function renderSqlBlock(sqlEl, sqlText) {
  sqlEl.classList.remove("hidden");
  sqlEl.innerHTML = `
    <details>
      <summary>
        <span>Validated DuckDB SQL</span>
        <button type="button" class="btn btn-ghost btn-sm copy-sql-btn">Copy SQL</button>
      </summary>
      <pre><code>${escapeHtml(sqlText)}</code></pre>
    </details>
  `;
  sqlEl.querySelector(".copy-sql-btn").addEventListener("click", async (e) => {
    e.preventDefault();
    e.stopPropagation();
    await navigator.clipboard.writeText(sqlText);
    e.target.textContent = "Copied";
    setTimeout(() => {
      e.target.textContent = "Copy SQL";
    }, 1200);
  });
}

function renderMetaPills(metaEl, donePayload) {
  const pills = [];
  if (donePayload.intent) {
    pills.push(`<span class="status-pill neutral">Intent: ${escapeHtml(donePayload.intent)}</span>`);
  }
  if (donePayload.cache_hit) {
    pills.push(
      `<span class="status-pill ok">Redis Cache HIT (TTL ${donePayload.cache_ttl_remaining_seconds ?? "—"}s)</span>`
    );
  } else if (donePayload.used_memory) {
    pills.push(`<span class="status-pill ok">Memory Follow-up (${donePayload.memory_turn_count}/6)</span>`);
  } else if (donePayload.cache_ttl_seconds) {
    pills.push(`<span class="status-pill neutral">Cached (${donePayload.cache_ttl_seconds}s TTL)</span>`);
  }
  if (donePayload.guard_passed === true) {
    pills.push(`<span class="status-pill ok">Guard: Passed</span>`);
  } else if (donePayload.guard_passed === false) {
    pills.push(`<span class="status-pill warn">Guard: Blocked</span>`);
  }
  if (donePayload.fallback_used) {
    pills.push(`<span class="status-pill warn">Fallback Used</span>`);
  }
  if (donePayload.retry_count > 0) {
    pills.push(`<span class="status-pill warn">Retries: ${donePayload.retry_count}</span>`);
  }
  pills.push(`<span class="status-pill neutral">${Number(donePayload.latency_seconds || 0).toFixed(2)}s</span>`);
  metaEl.innerHTML = pills.join("");
}

async function submitQuestion(question, { onQuotaUpdate } = {}) {
  const trimmed = question.trim();
  if (!trimmed || isStreaming || quotaReached) return;

  isStreaming = true;
  const sendBtn = document.getElementById("chat-send-btn");
  const input = document.getElementById("chat-input");
  const useCache = document.getElementById("chat-use-cache").checked;
  const container = document.getElementById("chat-messages");

  sendBtn.disabled = true;
  sendBtn.textContent = "Streaming…";
  input.value = "";

  appendUserMessage(trimmed);
  const view = createAssistantMessage();
  let streamedAnswer = "";
  let firstToken = true;

  try {
    await streamQuery({
      question: trimmed,
      threadId: currentThreadId,
      useCache,
      handlers: {
        stage(payload) {
          addStageBadge(view.stages, payload.label, true);
          container.scrollTop = container.scrollHeight;
        },
        sql(payload) {
          renderSqlBlock(view.sql, payload.sql);
          container.scrollTop = container.scrollHeight;
        },
        table(payload) {
          view.table.classList.remove("hidden");
          view.table.innerHTML = renderDynamicTable(payload.rows || []);
          container.scrollTop = container.scrollHeight;
        },
        token(payload) {
          if (firstToken) {
            view.answer.textContent = "";
            firstToken = false;
          }
          streamedAnswer += payload.text;
          view.answer.textContent = streamedAnswer;
          container.scrollTop = container.scrollHeight;
        },
        done(payload) {
          if (firstToken && payload.final_answer) {
            view.answer.textContent = payload.final_answer;
          }
          renderMetaPills(view.meta, payload);
          if (payload.quota) {
            updateQuotaLockState(payload.quota);
            if (onQuotaUpdate) onQuotaUpdate(payload.quota);
          }
          refreshMemoryBadge();
          container.scrollTop = container.scrollHeight;
        },
        error(payload) {
          view.answer.innerHTML = `<span style="color: var(--danger);">${escapeHtml(payload.message || "Error")}</span>`;
          if (payload.quota) {
            updateQuotaLockState(payload.quota);
            if (onQuotaUpdate) onQuotaUpdate(payload.quota);
          }
        },
      },
    });
  } catch (err) {
    view.answer.innerHTML = `<span style="color: var(--danger);">${escapeHtml(err.message)}</span>`;
  } finally {
    isStreaming = false;
    sendBtn.textContent = "Ask Assistant";
    if (!quotaReached) sendBtn.disabled = false;
  }
}

async function openMemoryModal() {
  const modal = document.getElementById("memory-modal");
  const body = document.getElementById("memory-modal-body");
  modal.classList.remove("hidden");
  body.innerHTML = `<p class="muted">Loading memory…</p>`;

  try {
    const mem = await fetchSessionMemory(currentThreadId);
    if (!mem.recent_turns.length) {
      body.innerHTML = `<p class="muted">No turns stored in this session yet. Ask a question to populate the 6-turn sliding window.</p>`;
      return;
    }
    body.innerHTML = mem.recent_turns
      .map(
        (turn, i) => `
        <div class="memory-turn">
          <div><strong>Turn ${i + 1}:</strong> ${escapeHtml(turn.question)}</div>
          ${turn.validated_sql ? `<div class="tiny mono" style="margin-top:4px;color:var(--ink-secondary);">${escapeHtml(turn.validated_sql)}</div>` : ""}
          ${turn.answer ? `<div class="small muted" style="margin-top:4px;">${escapeHtml(turn.answer)}</div>` : ""}
        </div>`
      )
      .join("");
  } catch (err) {
    body.innerHTML = `<p style="color: var(--danger);">${escapeHtml(err.message)}</p>`;
  }
}

export function initChat({ onQuotaUpdate } = {}) {
  refreshMemoryBadge();

  const form = document.getElementById("chat-form");
  const input = document.getElementById("chat-input");

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    submitQuestion(input.value, { onQuotaUpdate });
  });

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submitQuestion(input.value, { onQuotaUpdate });
    }
  });

  document.getElementById("sample-prompts").addEventListener("click", (e) => {
    const btn = e.target.closest(".prompt-chip");
    if (!btn) return;
    input.value = btn.dataset.prompt || "";
    const sidebar = document.getElementById("assistant-sidebar");
    const toggleBtn = document.getElementById("btn-toggle-sidebar");
    if (sidebar && sidebar.classList.contains("open") && window.innerWidth <= 1080) {
      sidebar.classList.remove("open");
      if (toggleBtn) {
        toggleBtn.setAttribute("aria-expanded", "false");
        toggleBtn.textContent = "Session & Prompts";
      }
    }
    input.focus();
  });

  const toggleBtn = document.getElementById("btn-toggle-sidebar");
  const sidebar = document.getElementById("assistant-sidebar");
  if (toggleBtn && sidebar) {
    toggleBtn.addEventListener("click", () => {
      const isOpen = sidebar.classList.toggle("open");
      toggleBtn.setAttribute("aria-expanded", String(isOpen));
      toggleBtn.textContent = isOpen ? "Hide Controls" : "Session & Prompts";
    });
  }

  document.getElementById("btn-clear-memory").addEventListener("click", async () => {
    await clearSessionMemory(currentThreadId);
    await refreshMemoryBadge();
    const container = document.getElementById("chat-messages");
    const note = document.createElement("div");
    note.className = "muted tiny";
    note.style.textAlign = "center";
    note.textContent = "Session memory cleared (0 / 6 turns).";
    container.appendChild(note);
  });

  document.getElementById("btn-new-session").addEventListener("click", async () => {
    currentThreadId = generateSessionId();
    await refreshMemoryBadge();
    document.getElementById("chat-messages").innerHTML = `
      <div class="empty-chat">
        <h3>Started a fresh session</h3>
        <p class="muted">Session <code>${escapeHtml(currentThreadId)}</code> is ready with empty memory.</p>
      </div>
    `;
  });

  document.getElementById("btn-inspect-memory").addEventListener("click", openMemoryModal);

  document.getElementById("memory-modal").addEventListener("click", (e) => {
    if (e.target.dataset.closeModal === "true") {
      document.getElementById("memory-modal").classList.add("hidden");
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      document.getElementById("memory-modal").classList.add("hidden");
    }
  });
}
