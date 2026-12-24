import { escapeHtml, fetchDashboard, fmtCurrency, fmtNumber } from "./api.js";

const PALETTE = {
  navy: "#1b365d",
  teal: "#0e6b5e",
  slate: "#5b7c99",
  amber: "#b7791f",
  terracotta: "#a64438",
  stone: "#71717a",
};

const chartInstances = {};
let filtersInitialized = false;

function upsertChart(canvasId, config) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || typeof window.Chart === "undefined") return;
  if (chartInstances[canvasId]) {
    chartInstances[canvasId].destroy();
  }
  chartInstances[canvasId] = new window.Chart(canvas.getContext("2d"), config);
}

function populateFilters(filters) {
  const yearEl = document.getElementById("dash-year-filter");
  const statusEl = document.getElementById("dash-status-filter");
  if (filtersInitialized) return;

  for (const yr of filters.years || []) {
    const opt = document.createElement("option");
    opt.value = String(yr);
    opt.textContent = String(yr);
    yearEl.appendChild(opt);
  }
  for (const st of filters.statuses || []) {
    const opt = document.createElement("option");
    opt.value = st;
    opt.textContent = st;
    statusEl.appendChild(opt);
  }
  filtersInitialized = true;
}

function renderKpis(kpis) {
  const grid = document.getElementById("dash-kpis");
  const cards = [
    {
      label: "Net Revenue",
      value: fmtCurrency(kpis.net_revenue),
      sub: `Gross: ${fmtCurrency(kpis.gross_revenue)}`,
    },
    {
      label: "Total Profit",
      value: fmtCurrency(kpis.total_profit),
      sub: `Margin: ${kpis.profit_margin_pct.toFixed(1)}%`,
    },
    {
      label: "Distinct Orders",
      value: fmtNumber(kpis.distinct_orders),
      sub: `${fmtNumber(kpis.order_lines)} line items`,
    },
    {
      label: "Avg Order Value",
      value: fmtCurrency(kpis.avg_order_value),
      sub: `${fmtNumber(kpis.total_units)} units sold`,
    },
    {
      label: "Total Discounts",
      value: fmtCurrency(kpis.total_discount),
      sub: "Applied across order lines",
    },
    {
      label: "Delivered Share",
      value: `${kpis.delivered_share_pct.toFixed(1)}%`,
      sub: "Share of filtered order lines",
    },
  ];

  grid.innerHTML = cards
    .map(
      (c) => `
      <div class="kpi-card">
        <span class="kpi-label">${escapeHtml(c.label)}</span>
        <strong class="kpi-value">${escapeHtml(c.value)}</strong>
        <span class="kpi-sub">${escapeHtml(c.sub)}</span>
      </div>`
    )
    .join("");
}

function renderCharts(data) {
  const monthly = data.monthly_trend || [];
  upsertChart("chart-monthly", {
    type: "line",
    data: {
      labels: monthly.map((m) => m.label),
      datasets: [
        {
          label: "Net Revenue ($)",
          data: monthly.map((m) => m.net_revenue),
          borderColor: PALETTE.navy,
          backgroundColor: "rgba(27, 54, 93, 0.08)",
          fill: true,
          tension: 0.25,
          yAxisID: "y",
        },
        {
          label: "Distinct Orders",
          data: monthly.map((m) => m.orders),
          borderColor: PALETTE.teal,
          backgroundColor: PALETTE.teal,
          tension: 0.25,
          borderDash: [4, 4],
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      scales: {
        y: { position: "left", grid: { color: "#ecebe6" } },
        y1: { position: "right", grid: { drawOnChartArea: false } },
      },
    },
  });

  const cats = data.by_category || [];
  upsertChart("chart-category", {
    type: "bar",
    data: {
      labels: cats.map((c) => c.category),
      datasets: [
        {
          label: "Net Revenue ($)",
          data: cats.map((c) => c.net_revenue),
          backgroundColor: PALETTE.navy,
          borderRadius: 4,
        },
        {
          label: "Profit ($)",
          data: cats.map((c) => c.profit),
          backgroundColor: PALETTE.teal,
          borderRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { y: { grid: { color: "#ecebe6" } } },
    },
  });

  const stores = data.by_store_type || [];
  upsertChart("chart-store-type", {
    type: "doughnut",
    data: {
      labels: stores.map((s) => `${s.store_type} (${s.store_count} stores)`),
      datasets: [
        {
          data: stores.map((s) => s.net_revenue),
          backgroundColor: [PALETTE.navy, PALETTE.teal, PALETTE.slate],
          borderWidth: 1,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "bottom" } },
    },
  });

  const statuses = data.by_status || [];
  const statusColors = {
    Delivered: PALETTE.teal,
    Shipped: PALETTE.navy,
    Pending: PALETTE.amber,
    Returned: PALETTE.slate,
    Cancelled: PALETTE.terracotta,
  };
  upsertChart("chart-status", {
    type: "bar",
    data: {
      labels: statuses.map((s) => s.order_status),
      datasets: [
        {
          label: "Net Revenue ($)",
          data: statuses.map((s) => s.net_revenue),
          backgroundColor: statuses.map((s) => statusColors[s.order_status] || PALETTE.stone),
          borderRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { grid: { color: "#ecebe6" } } },
    },
  });

  const states = data.top_states || [];
  upsertChart("chart-states", {
    type: "bar",
    data: {
      labels: states.map((s) => s.state),
      datasets: [
        {
          label: "Net Revenue ($)",
          data: states.map((s) => s.net_revenue),
          backgroundColor: PALETTE.slate,
          borderRadius: 4,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { grid: { color: "#ecebe6" } } },
    },
  });
}

function renderTopTables(data) {
  const storesEl = document.getElementById("table-top-stores");
  const storesRows = (data.top_stores || [])
    .map(
      (s) => `
      <tr>
        <td><strong>${escapeHtml(s.store_name)}</strong></td>
        <td>${escapeHtml(s.store_type)}</td>
        <td>${escapeHtml(s.state)}</td>
        <td class="num">${fmtNumber(s.orders)}</td>
        <td class="num">${fmtCurrency(s.net_revenue)}</td>
      </tr>`
    )
    .join("");
  storesEl.innerHTML = `
    <table class="data-table">
      <thead><tr><th>Store</th><th>Type</th><th>State</th><th class="num">Orders</th><th class="num">Net Revenue</th></tr></thead>
      <tbody>${storesRows}</tbody>
    </table>`;

  const productsEl = document.getElementById("table-top-products");
  const prodRows = (data.top_products || [])
    .map(
      (p) => `
      <tr>
        <td><strong>${escapeHtml(p.product_name)}</strong></td>
        <td>${escapeHtml(p.category)}</td>
        <td class="num">${fmtNumber(p.units)}</td>
        <td class="num">${fmtCurrency(p.profit)}</td>
        <td class="num">${fmtCurrency(p.net_revenue)}</td>
      </tr>`
    )
    .join("");
  productsEl.innerHTML = `
    <table class="data-table">
      <thead><tr><th>Product</th><th>Category</th><th class="num">Units</th><th class="num">Profit</th><th class="num">Net Revenue</th></tr></thead>
      <tbody>${prodRows}</tbody>
    </table>`;
}

export async function loadDashboard() {
  const year = document.getElementById("dash-year-filter").value;
  const status = document.getElementById("dash-status-filter").value;
  try {
    const data = await fetchDashboard(year, status);
    populateFilters(data.filters);
    renderKpis(data.kpis);
    renderCharts(data);
    renderTopTables(data);
  } catch (err) {
    document.getElementById("dash-kpis").innerHTML =
      `<div class="card" style="grid-column: 1 / -1; color: var(--danger);">Failed to load dashboard: ${escapeHtml(err.message)}</div>`;
  }
}

export function initDashboard() {
  document.getElementById("dash-year-filter").addEventListener("change", loadDashboard);
  document.getElementById("dash-status-filter").addEventListener("change", loadDashboard);
  document.getElementById("dash-refresh-btn").addEventListener("click", loadDashboard);
}
