export function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function fmtCurrency(value) {
  const num = Number(value ?? 0);
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 2,
  }).format(num);
}

export function fmtNumber(value) {
  return new Intl.NumberFormat("en-US").format(Number(value ?? 0));
}

export async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await response.json()
    : await response.text();
  if (!response.ok) {
    const detail = typeof data === "object" && data?.detail ? data.detail : String(data);
    const err = new Error(detail || `HTTP ${response.status}`);
    err.status = response.status;
    err.payload = data;
    throw err;
  }
  return data;
}

export function fetchHealth() {
  return fetchJson("/health");
}

export function fetchSchema() {
  return fetchJson("/api/schema");
}

export function fetchDashboard(year = "all", status = "all") {
  const params = new URLSearchParams();
  if (year && year !== "all") params.set("year", year);
  if (status && status !== "all") params.set("status", status);
  const qs = params.toString();
  return fetchJson(`/api/dashboard${qs ? `?${qs}` : ""}`);
}

export function fetchObservability(limit = 100, report = "") {
  const params = new URLSearchParams({ limit: String(limit) });
  if (report) params.set("report", report);
  return fetchJson(`/api/observability?${params.toString()}`);
}

export function fetchSessionMemory(threadId) {
  return fetchJson(`/sessions/${encodeURIComponent(threadId)}/memory`);
}

export function clearSessionMemory(threadId) {
  return fetchJson(`/sessions/${encodeURIComponent(threadId)}`, { method: "DELETE" });
}

export async function streamQuery({ question, threadId, useCache, handlers }) {
  const response = await fetch("/query/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      thread_id: threadId,
      use_cache: useCache,
    }),
  });

  if (!response.ok || !response.body) {
    let message = `Request failed (${response.status})`;
    try {
      const errBody = await response.json();
      if (errBody?.detail) message = errBody.detail;
    } catch (_) {}
    throw new Error(message);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const dispatchFrame = (rawFrame) => {
    const lines = rawFrame.split(/\r?\n/);
    let eventName = "message";
    const dataLines = [];
    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (!dataLines.length) return;
    const payload = JSON.parse(dataLines.join("\n"));
    if (handlers[eventName]) {
      handlers[eventName](payload);
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      if (frame.trim()) dispatchFrame(frame);
    }
  }

  if (buffer.trim()) {
    dispatchFrame(buffer);
  }
}

export function renderDynamicTable(rows) {
  if (!rows || rows.length === 0) {
    return `<p class="muted small" style="padding: 10px;">0 rows returned.</p>`;
  }
  const cols = Object.keys(rows[0]);
  const header = cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
  const body = rows
    .map((row) => {
      const cells = cols
        .map((c) => {
          const val = row[c];
          const isNum = typeof val === "number";
          const formatted =
            val === null || val === undefined
              ? '<span class="muted">null</span>'
              : escapeHtml(isNum ? val.toLocaleString("en-US", { maximumFractionDigits: 2 }) : val);
          return `<td class="${isNum ? "num" : ""}">${formatted}</td>`;
        })
        .join("");
      return `<tr>${cells}</tr>`;
    })
    .join("");
  return `<table class="data-table"><thead><tr>${header}</tr></thead><tbody>${body}</tbody></table>`;
}
