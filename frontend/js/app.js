import { escapeHtml, fetchHealth, fetchObservability, fetchSchema, fmtNumber } from "./api.js";
import { initChat, updateQuotaLockState } from "./chat.js";
import { initDashboard, loadDashboard } from "./dashboard.js";
import { initObservability, loadObservability } from "./observability.js";

const VIEWS = ["overview", "dashboard", "assistant", "observability"];
let dashboardLoaded = false;

function syncQuotaPill(quota) {
  if (!quota) return;
  const pill = document.getElementById("quota-pill");
  const used = Number(quota.daily_calls_used || 0);
  const limit = Number(quota.daily_limit || 250);
  pill.textContent = `Quota: ${used} / ${limit}`;
  pill.className = `status-pill ${
    quota.limit_reached ? "danger" : used >= limit * 0.75 ? "warn" : "ok"
  }`;
  updateQuotaLockState(quota);
}

function activateView(viewName) {
  const target = VIEWS.includes(viewName) ? viewName : "overview";
  for (const name of VIEWS) {
    document.getElementById(`view-${name}`).classList.toggle("active", name === target);
  }
  document.querySelectorAll(".nav-link").forEach((link) => {
    link.classList.toggle("active", link.dataset.nav === target);
  });
  window.scrollTo({ top: 0, behavior: "auto" });

  if (target === "dashboard" && !dashboardLoaded) {
    dashboardLoaded = true;
    loadDashboard();
  }
  if (target === "observability") {
    loadObservability({ onQuotaUpdate: syncQuotaPill });
  }
}

async function hydrateOverviewAndStatus() {
  try {
    const [health, schema, obs] = await Promise.all([
      fetchHealth(),
      fetchSchema(),
      fetchObservability(20),
    ]);

    const pill = document.getElementById("health-pill");
    if (health.duckdb_ready) {
      const cacheState = health.redis_cache_healthy ? "Redis OK" : "Cache Off";
      pill.textContent = `System Ready · ${cacheState}`;
      pill.className = "status-pill ok";
    } else {
      pill.textContent = "Degraded";
      pill.className = "status-pill warn";
    }

    syncQuotaPill(obs.quota);

    const tables = schema.tables || [];
    document.getElementById("stat-table-count").textContent = String(tables.length);
    const factOrders = tables.find((t) => t.name === "fact_orders");
    if (factOrders) {
      document.getElementById("stat-order-lines").textContent = fmtNumber(factOrders.row_count);
    }

    document.getElementById("schema-cards").innerHTML = tables
      .map(
        (t) => `
        <article class="schema-card">
          <div class="schema-card-head">
            <h3><code>${escapeHtml(t.name)}</code></h3>
            <span class="status-pill neutral">${fmtNumber(t.row_count)} rows</span>
          </div>
          <pre><code>${escapeHtml(t.ddl)}</code></pre>
        </article>`
      )
      .join("");
  } catch (err) {
    const pill = document.getElementById("health-pill");
    pill.textContent = "API Offline";
    pill.className = "status-pill danger";
  }
}

function initRouting() {
  const handleHash = () => {
    const view = window.location.hash.replace("#", "") || "overview";
    activateView(view);
  };
  window.addEventListener("hashchange", handleHash);
  handleHash();
}

document.addEventListener("DOMContentLoaded", () => {
  initDashboard();
  initChat({ onQuotaUpdate: syncQuotaPill });
  initObservability({ onQuotaUpdate: syncQuotaPill });
  initRouting();
  hydrateOverviewAndStatus();
});
