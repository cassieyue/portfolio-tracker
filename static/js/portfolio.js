// My Portfolio page: KPIs, performance vs benchmarks, weights, risk, sectors,
// allocation and attribution, all from one GET /api/profile call.
import { get } from "./api.js";
import { barChart, donut, heatTable, lineChart } from "./charts.js";
import { esc, fmtMoney, fmtNumber, fmtPct, showError } from "./main.js";

const METRIC_LABELS = {
  total_return: "Total return",
  ann_return: "Annualized return",
  ann_vol: "Annualized volatility",
  sharpe: "Sharpe ratio",
  max_drawdown: "Max drawdown",
  beta: "Beta (vs SPY)",
  treynor: "Treynor ratio",
  tracking_error: "Tracking error",
  information_ratio: "Information ratio",
};
const PCT_METRIC = /return|vol|drawdown|tracking/;
const CONCENTRATION_LABELS = {
  hhi: "HHI",
  effective_n: "Effective N",
  largest_ticker: "Largest holding",
  largest_weight: "Largest weight",
  top5: "Top 5 weight",
  top10: "Top 10 weight",
};
const FACTORS = [["MKTRF", "Market (MKT−RF)"], ["SMB", "Size (SMB)"], ["HML", "Value (HML)"],
                 ["UMD", "Momentum (UMD)"]];

// Selections survive re-renders of this page.
const state = { freq: "M", start: "", sectorMode: "simple" };
let root = null;
let requestId = 0;
let profile = null;

const $ = (sel) => root.querySelector(sel);

function isNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

// null / {} / [] / {error} -> the reason to show instead of the section.
function emptyReason(v, fallback) {
  if (v === null || v === undefined) return fallback;
  if (Array.isArray(v)) return v.length ? null : fallback;
  if (typeof v === "object") {
    if ("error" in v) return v.error || fallback;
    return Object.keys(v).length ? null : fallback;
  }
  return null;
}

function muted(text) {
  return `<p class="muted">${esc(text)}</p>`;
}

function signClass(v) {
  if (!isNum(v) || v === 0) return "";
  return v > 0 ? "gain" : "loss";
}

function humanize(key) {
  if (key in METRIC_LABELS) return METRIC_LABELS[key];
  const s = String(key).replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function fmt2(v) {
  return isNum(v) ? v.toFixed(2) : "—";
}

// Draw a chart into a .chart-box; if Chart.js is missing or fails, show a muted line instead.
function drawChart(box, fn) {
  try {
    return fn(box.querySelector("canvas"));
  } catch (err) {
    box.innerHTML = muted(`Chart unavailable: ${err.message}`);
    return null;
  }
}

function chartBox(id, tall = false) {
  return `<div class="chart-box${tall ? " tall" : ""}" id="${id}"><canvas></canvas></div>`;
}

// Format an axis (and tooltips) of a chart whose data are already in percent units.
function percentAxis(chart, axis, digits = 0) {
  if (!chart) return;
  const scale = chart.options.scales?.[axis];
  if (scale) {
    scale.ticks = { ...(scale.ticks || {}), callback: (v) => `${Number(v).toFixed(digits)}%` };
  }
  chart.options.plugins.tooltip = {
    callbacks: {
      label: (ctx) => {
        const v = axis === "x" ? ctx.parsed.x : ctx.parsed.y;
        return `${ctx.dataset.label}: ${isNum(v) ? v.toFixed(2) : "—"}%`;
      },
    },
  };
  chart.update();
}

const pct100 = (v) => (isNum(v) ? v * 100 : null);

// ---------------------------------------------------------------- layout
export async function render(el) {
  root = el;
  el.innerHTML = `
    <section class="card controls-bar" aria-label="Period controls">
      <div class="segmented" role="group" aria-label="Return frequency">
        <button type="button" data-freq="M" aria-pressed="${state.freq === "M"}">Monthly</button>
        <button type="button" data-freq="W" aria-pressed="${state.freq === "W"}">Weekly</button>
      </div>
      <form id="start-form" class="inline-form" novalidate>
        <label for="start-date">Start date</label>
        <input id="start-date" type="date" value="${esc(state.start)}">
        <button type="submit" class="btn">Apply</button>
        <span class="muted small">Blank = since first trade</span>
      </form>
    </section>
    <div id="content" class="page-grid" aria-live="polite"></div>`;

  root.querySelectorAll("[data-freq]").forEach((b) => b.addEventListener("click", () => {
    if (state.freq === b.dataset.freq) return;
    state.freq = b.dataset.freq;
    root.querySelectorAll("[data-freq]").forEach((x) =>
      x.setAttribute("aria-pressed", String(x.dataset.freq === state.freq)));
    load();
  }));
  $("#start-form").addEventListener("submit", (e) => {
    e.preventDefault();
    state.start = $("#start-date").value;
    load();
  });
  await load();
}

async function load() {
  const id = ++requestId;
  const content = $("#content");
  content.innerHTML = `<section class="card">${muted("Loading portfolio…")}</section>`;
  const qs = new URLSearchParams({ freq: state.freq });
  if (state.start) qs.set("start", state.start);
  try {
    const data = await get(`/api/profile?${qs}`);
    if (id !== requestId || !content.isConnected) return; // superseded or navigated away
    profile = data;
    renderProfile(content, data);
  } catch (err) {
    if (id !== requestId || !content.isConnected) return;
    showError(err);
    content.innerHTML = `
      <section class="card">
        ${muted("Could not load your portfolio.")}
        <button type="button" class="btn btn-secondary retry">Retry</button>
      </section>`;
    content.querySelector(".retry").addEventListener("click", load);
  }
}

function renderProfile(content, p) {
  if (p && p.empty) {
    content.innerHTML = `
      <section class="card">
        <h2>My Portfolio</h2>
        <p>No trades yet — add trades on the <a href="#trades">Trades page</a>.</p>
      </section>`;
    return;
  }
  content.innerHTML = `
    <section class="card" aria-labelledby="h-kpi">
      <h2 id="h-kpi">Key metrics <span class="muted small">(${state.freq === "M" ? "monthly" : "weekly"} returns)</span></h2>
      <div id="kpis" class="kpi-grid"></div>
    </section>

    <div class="grid-2">
      <section class="card" aria-labelledby="h-value">
        <h2 id="h-value">Portfolio value</h2>
        <div id="value-wrap">${chartBox("value-chart")}</div>
      </section>
      <section class="card" aria-labelledby="h-cum">
        <h2 id="h-cum">Cumulative return vs SPY and market</h2>
        <div id="cum-wrap">${chartBox("cum-chart")}</div>
      </section>
    </div>

    <section class="card" aria-labelledby="h-bench">
      <h2 id="h-bench">Benchmark comparison</h2>
      <div id="bench"></div>
    </section>

    <section class="card" aria-labelledby="h-weights">
      <h2 id="h-weights">Current weights</h2>
      <div class="grid-2">
        <div id="weights-wrap">${chartBox("weights-chart")}</div>
        <div><h3 class="sub">Asset class</h3><div id="asset-class"></div></div>
      </div>
    </section>

    <div class="grid-2">
      <section class="card" aria-labelledby="h-contrib">
        <h2 id="h-contrib">Return contribution</h2>
        <div id="contrib" class="table-wrap"></div>
      </section>
      <section class="card" aria-labelledby="h-conc">
        <h2 id="h-conc">Concentration</h2>
        <div id="conc"></div>
      </section>
    </div>

    <section class="card" aria-labelledby="h-risk">
      <h2 id="h-risk">Risk contribution</h2>
      <p class="muted small">Share of portfolio variance from each holding vs its weight (trailing monthly returns).</p>
      <div id="risk-wrap">${chartBox("risk-chart")}</div>
    </section>

    <section class="card" aria-labelledby="h-corr">
      <h2 id="h-corr">Correlation</h2>
      <div id="corr" class="table-wrap"></div>
      <div id="corr-read"></div>
    </section>

    <section class="card" aria-labelledby="h-sectors">
      <div class="card-head">
        <h2 id="h-sectors">Sectors</h2>
        <div class="segmented" role="group" aria-label="Sector view">
          <button type="button" data-sector="simple" aria-pressed="${state.sectorMode === "simple"}">Simple</button>
          <button type="button" data-sector="look" aria-pressed="${state.sectorMode === "look"}">Look-through</button>
        </div>
      </div>
      <div id="sectors-wrap"></div>
    </section>

    <section class="card" aria-labelledby="h-alloc">
      <h2 id="h-alloc">Target vs actual allocation</h2>
      <div id="alloc-wrap">${chartBox("alloc-chart")}</div>
    </section>

    <section class="card" aria-labelledby="h-brinson">
      <h2 id="h-brinson">Brinson attribution</h2>
      <div id="brinson" class="table-wrap"></div>
    </section>

    <section class="card" aria-labelledby="h-carhart">
      <h2 id="h-carhart">Carhart 4-factor regression</h2>
      <div id="carhart" class="table-wrap"></div>
    </section>

    <section class="card footnotes" aria-labelledby="h-notes">
      <h2 id="h-notes">Notes</h2>
      <div id="notes"></div>
    </section>`;

  const sections = [renderKpis, renderValue, renderCumulative, renderBenchmark, renderWeights,
                    renderAssetClass, renderContribution, renderConcentration, renderRisk,
                    renderCorrelation, renderSectors, renderAllocation, renderBrinson,
                    renderCarhart, renderNotes];
  // One broken section must not take the page down.
  sections.forEach((fn) => {
    try {
      fn(p);
    } catch (err) {
      console.error(err);
      showError(err);
    }
  });

  root.querySelectorAll("[data-sector]").forEach((b) => b.addEventListener("click", () => {
    state.sectorMode = b.dataset.sector;
    root.querySelectorAll("[data-sector]").forEach((x) =>
      x.setAttribute("aria-pressed", String(x.dataset.sector === state.sectorMode)));
    renderSectors(profile);
  }));
}

// ---------------------------------------------------------------- sections
function renderKpis(p) {
  const el = $("#kpis");
  const metrics = p.metrics;
  const reason = emptyReason(metrics, "No metrics available");
  if (reason) {
    el.innerHTML = muted(reason);
    return;
  }
  el.innerHTML = Object.entries(metrics).map(([key, m]) => {
    const v = m ? m.value : null;
    const shown = isNum(v) ? (PCT_METRIC.test(key) ? fmtPct(v) : fmt2(v)) : "—";
    const cls = /return/.test(key) ? signClass(v) : "";
    const why = !isNum(v) && m && m.reason ? `<div class="muted small">${esc(m.reason)}</div>` : "";
    return `<div class="kpi"><div class="kpi-label">${esc(humanize(key))}</div>
      <div class="kpi-value ${cls}">${shown}</div>${why}</div>`;
  }).join("");
}

function renderValue(p) {
  const wrap = $("#value-wrap");
  const series = p.value_series;
  const reason = emptyReason(series, "Not enough completed periods to chart yet");
  if (reason) {
    wrap.innerHTML = muted(reason);
    return;
  }
  const chart = drawChart($("#value-chart"), (c) => lineChart(c, {
    labels: series.map((r) => r.date),
    series: { "Portfolio value": series.map((r) => (isNum(r.value) ? r.value : null)) },
  }));
  if (chart) {
    chart.options.scales.y.ticks = { callback: (v) => fmtMoney(v) };
    chart.options.plugins.tooltip = {
      callbacks: { label: (ctx) => `${ctx.dataset.label}: ${fmtMoney(ctx.parsed.y)}` },
    };
    chart.update();
  }
}

function renderCumulative(p) {
  const wrap = $("#cum-wrap");
  const c = p.cumulative;
  const reason = emptyReason(c && c.dates, "Not enough completed periods to chart yet");
  if (reason) {
    wrap.innerHTML = muted(reason);
    return;
  }
  const chart = drawChart($("#cum-chart"), (cv) => lineChart(cv, {
    labels: c.dates,
    series: {
      Portfolio: (c.portfolio || []).map(pct100),
      SPY: (c.spy || []).map(pct100),
      Market: (c.mkt || []).map(pct100),
    },
  }));
  percentAxis(chart, "y");
}

function renderBenchmark(p) {
  const el = $("#bench");
  const b = p.benchmark;
  if (emptyReason(b, "x") || !isNum(b.portfolio)) {
    el.innerHTML = muted("No completed periods in this range yet");
    return;
  }
  el.innerHTML = `
    <p class="muted small">${esc(b.start)} to ${esc(b.end)}</p>
    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-label">Portfolio total return</div>
        <div class="kpi-value ${signClass(b.portfolio)}">${fmtPct(b.portfolio)}</div></div>
      <div class="kpi"><div class="kpi-label">SPY total return</div>
        <div class="kpi-value ${signClass(b.spy)}">${fmtPct(b.spy)}</div></div>
      <div class="kpi"><div class="kpi-label">Excess vs SPY</div>
        <div class="kpi-value ${signClass(b.excess)}">${fmtPct(b.excess)}</div></div>
    </div>`;
}

function renderWeights(p) {
  const wrap = $("#weights-wrap");
  const rows = (p.holdings || []).filter((h) => isNum(h.weight) && h.weight > 0);
  if (!rows.length) {
    wrap.innerHTML = muted("No current holdings");
    return;
  }
  drawChart($("#weights-chart"), (c) => {
    const chart = donut(c, rows.map((h) => h.ticker), rows.map((h) => h.weight * 100));
    chart.options.plugins.tooltip = {
      callbacks: { label: (ctx) => `${ctx.label}: ${ctx.parsed.toFixed(2)}%` },
    };
    chart.update();
    return chart;
  });
}

function renderAssetClass(p) {
  const el = $("#asset-class");
  const ac = p.asset_class;
  const reason = emptyReason(ac, "No asset-class data");
  if (reason) {
    el.innerHTML = muted(reason);
    return;
  }
  // Colour follows the bucket's position so bar segments and legend swatches match.
  const entries = Object.entries(ac).filter(([, v]) => isNum(v)).map(([k, v], i) => [k, v, i % 3]);
  const bar = entries.filter(([, v]) => v > 0).map(([k, v, c]) =>
    `<span class="stack-seg seg-${c}" style="width:${(v * 100).toFixed(2)}%" title="${esc(k)} ${fmtPct(v)}"></span>`).join("");
  el.innerHTML = `
    <div class="stack-bar" role="img" aria-label="Asset-class split">${bar}</div>
    <ul class="legend-list">
      ${entries.map(([k, v, c]) => `<li><span class="swatch seg-${c}"></span>${esc(k)}<span class="num">${fmtPct(v)}</span></li>`).join("")}
    </ul>`;
}

function renderContribution(p) {
  const el = $("#contrib");
  const c = p.contribution;
  const reason = emptyReason(c && c.records, "No current holdings");
  if (reason) {
    el.innerHTML = muted(reason);
    return;
  }
  el.innerHTML = `
    <table class="data-table">
      <thead><tr><th>Ticker</th><th class="num">Weight</th><th class="num">Return</th><th class="num">Contribution</th></tr></thead>
      <tbody>
        ${c.records.map((r) => `<tr><td>${esc(r.ticker)}</td><td class="num">${fmtPct(r.weight)}</td>
          <td class="num ${signClass(r.return)}">${fmtPct(r.return)}</td>
          <td class="num ${signClass(r.contribution)}">${fmtPct(r.contribution)}</td></tr>`).join("")}
      </tbody>
      <tfoot><tr class="total-row"><th>Total</th><td></td><td></td>
        <td class="num ${signClass(c.total)}">${fmtPct(c.total)}</td></tr></tfoot>
    </table>
    <p class="muted small">Current holdings (excluding cash) over the selected period.</p>`;
}

function renderConcentration(p) {
  const el = $("#conc");
  const c = p.concentration;
  const reason = emptyReason(c, "No current holdings");
  if (reason) {
    el.innerHTML = muted(reason);
    return;
  }
  const show = (k, v) => {
    if (k === "largest_ticker") return esc(v);
    if (k === "hhi") return isNum(v) ? v.toFixed(4) : "—";
    if (k === "effective_n") return fmt2(v);
    return fmtPct(v);
  };
  el.innerHTML = `<dl class="stat-list">${Object.entries(c).map(([k, v]) =>
    `<div><dt>${esc(CONCENTRATION_LABELS[k] || humanize(k))}</dt><dd>${show(k, v)}</dd></div>`).join("")}</dl>`;
}

function renderRisk(p) {
  const wrap = $("#risk-wrap");
  const recs = p.risk_contribution;
  const reason = emptyReason(recs, "Not enough history to estimate risk contribution");
  if (reason) {
    wrap.innerHTML = muted(reason);
    return;
  }
  const sorted = [...recs].sort((a, b) => (b.contribution ?? -Infinity) - (a.contribution ?? -Infinity));
  const box = $("#risk-chart");
  box.style.height = `${Math.max(180, sorted.length * 44 + 60)}px`;
  const chart = drawChart(box, (c) => barChart(c, {
    labels: sorted.map((r) => r.ticker),
    series: {
      "Risk share": sorted.map((r) => pct100(r.contribution)),
      Weight: sorted.map((r) => pct100(r.weight)),
    },
  }, { horizontal: true }));
  percentAxis(chart, "x");
}

function renderCorrelation(p) {
  const el = $("#corr");
  const read = $("#corr-read");
  const c = p.correlation;
  const reason = emptyReason(c && c.matrix, (c && c.tickers && c.tickers.length === 0)
    ? "No current holdings" : "Not enough history to estimate correlations");
  if (reason) {
    el.innerHTML = muted(reason);
    read.innerHTML = "";
    return;
  }
  heatTable(el, c.tickers, c.matrix);
  if (!isNum(c.avg)) {
    read.innerHTML = muted("Average correlation needs at least two holdings");
    return;
  }
  const cls = { Strong: "gain", Weak: "loss" }[c.read] || "";
  read.innerHTML = `
    <p>Average pairwise correlation: <strong>${fmt2(c.avg)}</strong> —
      diversification <strong class="${cls}">${esc(c.read ?? "—")}</strong></p>
    <p class="muted small">&lt; 0.2 Strong · 0.2–0.5 Moderate · &gt; 0.5 Weak</p>`;
}

function renderSectors(p) {
  const wrap = $("#sectors-wrap");
  const look = state.sectorMode === "look";
  const data = look ? p.look_through : p.sectors;
  const reason = emptyReason(data, "No sector data for current holdings");
  if (reason) {
    wrap.innerHTML = muted(reason);
    return;
  }
  const entries = Object.entries(data).filter(([, v]) => isNum(v)).sort((a, b) => b[1] - a[1]);
  wrap.innerHTML = `${chartBox("sectors-chart")}
    <p class="muted small">${look ? "ETF/fund holdings split into their underlying sectors; bonds and cash excluded."
      : "Each holding counted under its own sector; funds as ETF/Fund."}</p>`;
  const box = $("#sectors-chart");
  box.style.height = `${Math.max(180, entries.length * 34 + 60)}px`;
  const chart = drawChart(box, (c) => barChart(c, {
    labels: entries.map(([k]) => k),
    series: { Weight: entries.map(([, v]) => pct100(v)) },
  }, { horizontal: true }));
  percentAxis(chart, "x");
}

function renderAllocation(p) {
  const wrap = $("#alloc-wrap");
  const rows = p.allocation;
  const reason = emptyReason(rows, "No allocation data");
  if (reason) {
    wrap.innerHTML = muted(reason);
    return;
  }
  const hasTargets = rows.some((r) => isNum(r.target) && r.target > 0);
  const series = {};
  if (hasTargets) series.Target = rows.map((r) => pct100(r.target));
  series.Actual = rows.map((r) => pct100(r.actual));
  const chart = drawChart($("#alloc-chart"), (c) => barChart(c, { labels: rows.map((r) => r.bucket), series }));
  percentAxis(chart, "y");
  if (!hasTargets) {
    wrap.insertAdjacentHTML("beforeend",
      `<p class="muted small">Set targets on the <a href="#trades">Trades page</a> to compare.</p>`);
  }
}

function renderBrinson(p) {
  const el = $("#brinson");
  const rows = p.brinson;
  const reason = emptyReason(rows, "Set target allocation to see attribution");
  if (reason) {
    el.innerHTML = reason === "Set target allocation to see attribution"
      ? `<p class="muted">Set a target allocation on the <a href="#trades">Trades page</a> to see attribution.</p>`
      : muted(reason);
    return;
  }
  const cols = [["wp", "Port. weight"], ["wb", "Bench. weight"], ["rp", "Port. return"],
                ["rb", "Bench. return"], ["allocation", "Allocation"], ["selection", "Selection"],
                ["interaction", "Interaction"], ["total", "Total effect"]];
  const effect = new Set(["allocation", "selection", "interaction", "total"]);
  el.innerHTML = `
    <table class="data-table">
      <thead><tr><th>Bucket</th>${cols.map(([, l]) => `<th class="num">${l}</th>`).join("")}</tr></thead>
      <tbody>
        ${rows.map((r) => `<tr class="${r.bucket === "TOTAL" ? "total-row" : ""}"><td>${esc(r.bucket === "TOTAL" ? "Total" : r.bucket)}</td>
          ${cols.map(([k]) => `<td class="num ${effect.has(k) ? signClass(r[k]) : ""}">${fmtPct(r[k])}</td>`).join("")}</tr>`).join("")}
      </tbody>
    </table>
    <p class="muted small">Benchmark: your target weights; Equity vs SPY, Bonds vs AGG, benchmark Cash at the risk-free rate. Your own cash earns 0% (the ledger pays no interest on cash).</p>`;
}

function renderCarhart(p) {
  const el = $("#carhart");
  const c = p.carhart;
  const reason = emptyReason(c, "Needs 24 monthly returns");
  if (reason) {
    el.innerHTML = muted(reason);
    return;
  }
  const rows = [["alpha", "Alpha (% per month)"], ...FACTORS].filter(([k]) => k in c);
  el.innerHTML = `
    <table class="data-table">
      <thead><tr><th>Term</th><th class="num">Coefficient</th><th class="num">p-value</th></tr></thead>
      <tbody>
        ${rows.map(([k, l]) => `<tr><td>${esc(l)}</td><td class="num">${isNum(c[k]) ? c[k].toFixed(3) : "—"}</td>
          <td class="num">${isNum(c[`${k}_p`]) ? c[`${k}_p`].toFixed(3) : "—"}</td></tr>`).join("")}
      </tbody>
    </table>
    <p class="muted small">Adjusted R²: <strong>${fmt2(c.adj_r2)}</strong>${isNum(c.n) ? ` · ${fmtNumber(c.n).replace(/\.00$/, "")} monthly observations` : ""}.
      Excess returns and factors in percent.</p>`;
}

function renderNotes(p) {
  const el = $("#notes");
  const notes = Array.isArray(p.notes) ? p.notes : [];
  const stand = Array.isArray(p.stand_in_periods) ? p.stand_in_periods : [];
  const items = notes.map((n) => `<li>${esc(n)}</li>`);
  if (stand.length) {
    items.push(`<li>Periods using stand-in factor data (Fama-French not yet published): ${stand.map(esc).join(", ")}</li>`);
  }
  el.innerHTML = items.length ? `<ul class="notes-list">${items.join("")}</ul>` : muted("No notes for this period.");
}
