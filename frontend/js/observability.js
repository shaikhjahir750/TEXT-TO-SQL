import { escapeHtml, fetchObservability } from "./api.js";

let rpmChart = null;
let cachedLogs = [];
let reportSelectInitialized = false;

function renderQuota(quota) {
  const used = Number(quota.daily_calls_used || 0);
  const limit = Number(quota.daily_limit || 250);
  const pct = Math.min(100, Math.round((used / limit) * 100));

  document.getElementById("obs-quota-text").textContent = `${used} / ${limit} LLM calls (${quota.daily_calls_remaining} left)`;
  const bar = document.getElementById("obs-quota-bar");
  bar.style.width = `${pct}%`;
  bar.className = `progress-fill ${quota.limit_reached ? "danger" : pct >= 75 ? "warn" : ""}`;

  const sub = document.getElementById("obs-quota-subtitle");
  sub.textContent = quota.limit_reached
    ? `Daily limit of ${limit} calls reached for ${quota.date}. User queries are blocked until reset.`
    : `Resets daily (${quota.date}). Hard restriction blocks queries once ${limit} LLM calls are reached.`;
}

function renderRpmChart(series) {
  const canvas = document.getElementById("chart-rpm");
  if (!canvas || typeof window.Chart === "undefined") return;
  if (rpmChart) rpmChart.destroy();

  rpmChart = new window.Chart(canvas.getContext("2d"), {
    type: "bar",
    data: {
      labels: series.map((p) => p.minute),
      datasets: [
        {
          label: "LLM Calls / Min",
          data: series.map((p) => p.llm_calls),
          backgroundColor: "#1b365d",
          borderRadius: 3,
        },
        {
          label: "Total Requests / Min",
          data: series.map((p) => p.requests),
          backgroundColor: "#94a3b8",
          borderRadius: 3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: "#ecebe6" } } },
    },
  });
}

function renderEvals(evalsPayload) {
  const select = document.getElementById("obs-report-select");
  const summaryEl = document.getElementById("obs-eval-summary");
  const catEl = document.getElementById("obs-eval-categories");

  const available = evalsPayload.available_reports || [];
  if (!reportSelectInitialized) {
    select.innerHTML = available.length
      ? available.map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`).join("")
      : `<option value="">No reports found</option>`;
    if (evalsPayload.selected_report) select.value = evalsPayload.selected_report;
    reportSelectInitialized = true;
  }

  const report = evalsPayload.report;
  if (!report || !report.summary) {
    summaryEl.innerHTML = `<p class="muted small">Run <code>python evals/generate_answers.py</code> and <code>python evals/evaluate.py</code> to see benchmark scores.</p>`;
    catEl.innerHTML = "";
    return;
  }

  const s = report.summary;
  const tiles = [
    { label: "Total Cases", value: s.total_cases },
    { label: "Intent Match", value: `${(s.intent_accuracy * 100).toFixed(1)}% (${s.intent_matched}/${s.total_cases})` },
    {
      label: "Execution Accuracy",
      value: s.execution_accuracy !== null ? `${(s.execution_accuracy * 100).toFixed(1)}% (${s.execution_matched}/${s.execution_total})` : "N/A",
    },
    { label: "Guard Pass Rate", value: s.guard_pass_rate !== null ? `${(s.guard_pass_rate * 100).toFixed(1)}%` : "N/A" },
    { label: "Safety Block Rate", value: s.safety_block_rate !== null ? `${(s.safety_block_rate * 100).toFixed(1)}%` : "N/A" },
    { label: "Mean / P95 Latency", value: `${s.latency_seconds.mean.toFixed(2)}s / ${s.latency_seconds.p95.toFixed(2)}s` },
    { label: "Fallback Usage", value: `${(s.fallback_usage.fallback_query_rate * 100).toFixed(1)}% (${s.fallback_usage.queries_with_fallback})` },
    { label: "Total Retries", value: s.retry_stats.total_retries },
  ];

  summaryEl.innerHTML = tiles
    .map((t) => `<div class="eval-tile"><span>${escapeHtml(t.label)}</span><strong>${escapeHtml(t.value)}</strong></div>`)
    .join("");

  const cases = report.cases || [];
  const groups = {};
  for (const c of cases) {
    if (!groups[c.category]) groups[c.category] = [];
    groups[c.category].push(c);
  }

  const rowsHtml = Object.entries(groups)
    .map(([category, list]) => {
      const intentPct = ((list.filter((x) => x.intent_match).length / list.length) * 100).toFixed(1);
      const execList = list.filter((x) => x.execution_match !== null);
      const execPct = execList.length
        ? `${((execList.filter((x) => x.execution_match).length / execList.length) * 100).toFixed(1)}%`
        : "N/A";
      const avgLat = (list.reduce((acc, x) => acc + Number(x.latency_seconds || 0), 0) / list.length).toFixed(2);
      const retries = list.reduce((acc, x) => acc + Number(x.retry_count || 0), 0);
      const fallbacks = list.filter((x) => x.fallback_used).length;
      return `
        <tr>
          <td><code>${escapeHtml(category)}</code></td>
          <td class="num">${list.length}</td>
          <td class="num">${intentPct}%</td>
          <td class="num">${execPct}</td>
          <td class="num">${avgLat}s</td>
          <td class="num">${retries}</td>
          <td class="num">${fallbacks}</td>
        </tr>`;
    })
    .join("");

  catEl.innerHTML = `
    <table class="data-table">
      <thead><tr><th>Category</th><th class="num">Cases</th><th class="num">Intent %</th><th class="num">Exec %</th><th class="num">Avg Latency</th><th class="num">Retries</th><th class="num">Fallbacks</th></tr></thead>
      <tbody>${rowsHtml}</tbody>
    </table>`;
}

function renderLogsTable(filterText = "") {
  const container = document.getElementById("obs-logs-table");
  const needle = filterText.trim().toLowerCase();
  const filtered = needle
    ? cachedLogs.filter((l) =>
        [l.question, l.intent, String(l.status_code), l.endpoint, l.error]
          .filter(Boolean)
          .some((v) => String(v).toLowerCase().includes(needle))
      )
    : cachedLogs;

  if (!filtered.length) {
    container.innerHTML = `<p class="muted small">No matching request logs yet. Run queries in the SQL Assistant or via POST /query.</p>`;
    return;
  }

  const rowsHtml = filtered
    .map((l) => {
      const statusPill =
        l.status_code === 200
          ? `<span class="status-pill ok">200</span>`
          : `<span class="status-pill danger">${escapeHtml(l.status_code)}</span>`;
      const sourcePill = l.cache_hit
        ? `<span class="status-pill ok">Cache HIT</span>`
        : l.fallback_used
          ? `<span class="status-pill warn">Fallback</span>`
          : `<span class="status-pill neutral">Primary</span>`;
      const models = (l.models_used || []).map((m) => escapeHtml(m)).join(", ") || "—";
      return `
        <tr>
          <td class="mono tiny">${escapeHtml(l.timestamp_iso)}</td>
          <td><code>${escapeHtml(l.endpoint)}</code></td>
          <td>${escapeHtml(l.question)}</td>
          <td>${escapeHtml(l.intent || "—")}</td>
          <td>${sourcePill}</td>
          <td class="tiny">${models}</td>
          <td class="num">${l.llm_calls}</td>
          <td class="num">${l.retry_count}</td>
          <td class="num">${Number(l.latency_seconds || 0).toFixed(2)}s</td>
          <td>${statusPill}</td>
        </tr>`;
    })
    .join("");

  container.innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Time</th>
          <th>Endpoint</th>
          <th>Question</th>
          <th>Intent</th>
          <th>Source</th>
          <th>Models</th>
          <th class="num">LLM Calls</th>
          <th class="num">Retries</th>
          <th class="num">Latency</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>`;
}

export async function loadObservability({ onQuotaUpdate } = {}) {
  const report = document.getElementById("obs-report-select").value;
  try {
    const snap = await fetchObservability(100, report);
    renderQuota(snap.quota);
    if (onQuotaUpdate) onQuotaUpdate(snap.quota);

    document.getElementById("obs-rpm-llm").textContent = String(snap.rpm.llm_calls_last_minute);
    document.getElementById("obs-rpm-req").textContent = String(snap.rpm.requests_last_minute);
    document.getElementById("obs-total-req").textContent = String(snap.totals.total_requests);
    document.getElementById("obs-cache-rate").textContent = `${(snap.totals.cache_hit_rate * 100).toFixed(1)}%`;
    document.getElementById("obs-avg-lat").textContent = `${snap.totals.avg_latency_seconds.toFixed(2)}s`;
    document.getElementById("obs-fb-blk").textContent =
      `${snap.totals.fallback_queries} / ${snap.totals.blocked_or_limited}`;

    renderRpmChart(snap.rpm.series_last_30_minutes || []);
    renderEvals(snap.evals || {});
    cachedLogs = snap.logs || [];
    renderLogsTable(document.getElementById("obs-log-filter").value);
  } catch (err) {
    document.getElementById("obs-logs-table").innerHTML =
      `<p style="color: var(--danger);">Failed to load observability: ${escapeHtml(err.message)}</p>`;
  }
}

export function initObservability({ onQuotaUpdate } = {}) {
  document.getElementById("obs-refresh-btn").addEventListener("click", () => {
    loadObservability({ onQuotaUpdate });
  });
  document.getElementById("obs-report-select").addEventListener("change", () => {
    loadObservability({ onQuotaUpdate });
  });
  document.getElementById("obs-log-filter").addEventListener("input", (e) => {
    renderLogsTable(e.target.value);
  });
}
