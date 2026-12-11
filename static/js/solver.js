// Weights Solver page: optimized weights on current holdings with a train/test split,
// frontier/CAL, factor regressions and a two-fund split, all from GET /api/solver.
import { get } from "./api.js";
import { barChart, lineChart, scatter } from "./charts.js";
import { esc, fmtPct, showError } from "./main.js";

// Shown verbatim above error cards (successful payloads carry their own `disclaimer`).
const DISCLAIMER = "Historical optimization for learning purposes — not investment advice. "
  + "Past optimal weights are not predictions.";
const NEED_TWO = "Need at least 2 holdings to optimize";
const YEARS = [5, 10, 15, 20];
const DEBOUNCE_MS = 400;
const MAX_SECTOR_BARS = 8;
const PERF_LABELS = {
  Total_Return: "Total return",
  Ann_Volatility: "Ann. volatility",
  Sharpe_Ratio: "Sharpe ratio",
  Max_Drawdown: "Max drawdown",
};
const FACTORS = [["MKTRF", "MKT"], ["SMB", "SMB"], ["HML", "HML"], ["UMD", "UMD"]];
const TODAY_COLS = ["NOBD", "BD", "GMVP"];

// Controls survive re-renders of this page; cap is re-validated against N on each render.
const state = { years: 10, cap: null, window: 60 };
let root = null;
let requestId = 0;
let nHoldings = null; // non-cash holdings count, from GET /api/holdings
let lastQuery = null;
let debounceTimer = null;

const $ = (sel) => root.querySelector(sel);

function isNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function muted(text) {
  return `<p class="muted">${esc(text)}</p>`;
}

function fmt2(v) {
  return isNum(v) ? v.toFixed(2) : "—";
}

function fmt3(v) {
  return isNum(v) ? v.toFixed(3) : "—";
}

function pct1(v) {
  return isNum(v) ? `${(v * 100).toFixed(1)}%` : "—";
}

const pct100 = (v) => (isNum(v) ? v * 100 : null);

function signClass(v) {
  if (!isNum(v) || v === 0) return "";
  return v > 0 ? "gain" : "loss";
}

function humanize(key) {
  if (key in PERF_LABELS) return PERF_LABELS[key];
  const s = String(key).replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
}

// YOURS first, otherwise payload order.
function yoursFirst(names) {
  return [...names].sort((a, b) => (b === "YOURS") - (a === "YOURS"));
}

function minCap(n) {
  return Math.ceil(100 / n) / 100;
}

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

// ---------------------------------------------------------------- layout
export async function render(el) {
  root = el;
  lastQuery = null;
  clearTimeout(debounceTimer);
  el.innerHTML = `
    <section class="card controls-bar" aria-label="Solver controls">
      <div class="segmented" role="group" aria-label="History length">
        ${YEARS.map((y) => `<button type="button" data-years="${y}" aria-pressed="${state.years === y}">${y}y</button>`).join("")}
      </div>
      <div class="slider-field">
        <label for="cap-input">Max weight per asset</label>
        <input id="cap-input" type="range" min="0.01" max="1" step="0.01" value="1" disabled>
        <output id="cap-out" for="cap-input" class="slider-out">—</output>
      </div>
      <div class="slider-field">
        <label for="window-input">Rolling window</label>
        <input id="window-input" type="range" min="36" max="120" step="12" value="${state.window}">
        <output id="window-out" for="window-input" class="slider-out">${state.window} mo</output>
      </div>
      <span id="solve-status" class="muted small" role="status"></span>
    </section>
    <div id="content" class="page-grid" aria-live="polite"></div>`;

  root.querySelectorAll("[data-years]").forEach((b) => b.addEventListener("click", () => {
    const y = Number(b.dataset.years);
    if (state.years === y) return;
    state.years = y;
    root.querySelectorAll("[data-years]").forEach((x) =>
      x.setAttribute("aria-pressed", String(Number(x.dataset.years) === y)));
    load();
  }));

  const cap = $("#cap-input");
  cap.addEventListener("input", () => {
    state.cap = Number(cap.value);
    $("#cap-out").textContent = pct1(state.cap);
    schedule();
  });
  cap.addEventListener("change", () => {
    state.cap = Number(cap.value);
    load();
  });
  const win = $("#window-input");
  win.addEventListener("input", () => {
    state.window = Number(win.value);
    $("#window-out").textContent = `${state.window} mo`;
    schedule();
  });
  win.addEventListener("change", () => {
    state.window = Number(win.value);
    load();
  });

  await loadHoldingsCount();
  await load();
}

async function loadHoldingsCount() {
  try {
    const data = await get("/api/holdings");
    nHoldings = (data.holdings || []).filter((h) => h.ticker !== "CASH").length;
  } catch (_) {
    nHoldings = null; // fall back to the solver payload's tickers
  }
  configureCap(nHoldings);
}

// Slider min = ceil(100/N)/100 so a cap below 1/N cannot be chosen.
function configureCap(n) {
  const cap = $("#cap-input");
  if (!isNum(n)) return;
  if (n < 2) {
    cap.disabled = true;
    state.cap = null;
    $("#cap-out").textContent = "—";
    return;
  }
  const lo = minCap(n);
  cap.min = String(lo);
  if (isNum(state.cap) && state.cap < lo) state.cap = null;
}

// Default cap, as app/engine/solver.py: round(max(0.25, 1.5/N), 2).
function defaultCap(n) {
  return Math.round(Math.max(0.25, 1.5 / n) * 100) / 100;
}

// After a failed first solve (other than <2 holdings) the payload carries no cap, so
// enable the slider from the holdings count instead of leaving it stuck disabled.
function enableCapDefault(n) {
  const cap = $("#cap-input");
  if (!isNum(n) || n < 2 || !cap.disabled) return;
  configureCap(n);
  const value = isNum(state.cap) ? state.cap : defaultCap(n);
  cap.disabled = false;
  cap.value = String(value);
  $("#cap-out").textContent = pct1(value);
}

function setCapFromPayload(value) {
  const cap = $("#cap-input");
  if (!isNum(value)) return;
  state.cap = value;
  cap.disabled = false;
  cap.value = String(value);
  $("#cap-out").textContent = pct1(value);
}

function schedule() {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(load, DEBOUNCE_MS);
}

function query() {
  const qs = new URLSearchParams({ years: String(state.years), window: String(state.window) });
  if (isNum(state.cap)) qs.set("cap", state.cap.toFixed(2));
  return qs.toString();
}

async function load() {
  clearTimeout(debounceTimer);
  const q = query();
  if (q === lastQuery) return; // `change` after debounced `input` with the same value
  lastQuery = q;
  const id = ++requestId;
  const content = $("#content");
  const status = $("#solve-status");
  status.textContent = "Solving…";
  if (!content.firstElementChild) {
    content.innerHTML = `<section class="card">${muted("Solving…")}</section>`;
  } else {
    content.classList.add("stale");
  }
  try {
    const data = await get(`/api/solver?${q}`);
    if (id !== requestId || !content.isConnected) return; // superseded or navigated away
    status.textContent = "";
    content.classList.remove("stale");
    renderPayload(content, data);
  } catch (err) {
    if (id !== requestId || !content.isConnected) return;
    status.textContent = "";
    content.classList.remove("stale");
    lastQuery = null;
    showError(err);
    content.innerHTML = `
      <section class="card">
        ${muted("Could not run the solver.")}
        <button type="button" class="btn btn-secondary retry">Retry</button>
      </section>`;
    content.querySelector(".retry").addEventListener("click", load);
  }
}

function renderPayload(content, p) {
  if (p && "error" in p) {
    const noHoldings = /Add trades|No current holdings/.test(p.error || "");
    if (p.error === NEED_TWO) configureCap(1); // disables the cap slider
    else if (!noHoldings) enableCapDefault(nHoldings);
    const link = noHoldings
      ? ` <a href="#trades">Go to the Trades page</a>.` : "";
    content.innerHTML = `
      <div class="disclaimer" role="note">${esc(DISCLAIMER)}</div>
      <section class="card">
        <h2>Weights Solver</h2>
        <p>${esc(p.error || "The solver could not run.")}${link}</p>
      </section>`;
    return;
  }
  if (!isNum(nHoldings)) configureCap(p.weights?.tickers?.length);
  setCapFromPayload(p.cap);

  content.innerHTML = `
    <div class="disclaimer" role="note">${esc(p.disclaimer)}</div>

    <section class="card" aria-labelledby="h-periods">
      <h2 id="h-periods">Periods</h2>
      <div id="periods"></div>
    </section>

    <section class="card" aria-labelledby="h-weights">
      <h2 id="h-weights">Weights by strategy</h2>
      <p class="muted small">NOBD, BD and GMVP are fit on the training period (in-sample);
        rolling strategies show their average weight over the test period.</p>
      <div id="weights" class="table-wrap"></div>
    </section>

    <section class="card" aria-labelledby="h-today">
      <h2 id="h-today">Today's weights</h2>
      <div id="today" class="table-wrap"></div>
    </section>

    <section class="card" aria-labelledby="h-cum">
      <h2 id="h-cum">Cumulative return (test period, out-of-sample)</h2>
      <div id="cum-wrap">${chartBox("cum-chart", true)}</div>
    </section>

    <section class="card" aria-labelledby="h-perf">
      <h2 id="h-perf">Performance</h2>
      <div id="perf" class="table-wrap"></div>
    </section>

    <section class="card" aria-labelledby="h-frontier">
      <h2 id="h-frontier">Efficient frontier and capital allocation line</h2>
      <div id="frontier-wrap">${chartBox("frontier-chart", true)}</div>
    </section>

    <div class="grid-2">
      <section class="card" aria-labelledby="h-assets">
        <h2 id="h-assets">Assets</h2>
        <div id="assets" class="table-wrap"></div>
      </section>
      <section class="card" aria-labelledby="h-turnover">
        <h2 id="h-turnover">Turnover</h2>
        <div id="turnover" class="table-wrap"></div>
      </section>
    </div>

    <section class="card" aria-labelledby="h-sectors">
      <h2 id="h-sectors">Sector weights</h2>
      <div id="sectors-wrap"></div>
    </section>

    <section class="card" aria-labelledby="h-carhart">
      <h2 id="h-carhart">Carhart 4-factor regression (test period)</h2>
      <div id="carhart" class="table-wrap"></div>
    </section>

    <section class="card" id="two-fund-card" aria-labelledby="h-two-fund" hidden>
      <h2 id="h-two-fund">Two-fund split (stocks vs bonds)</h2>
      <div id="two-fund"></div>
    </section>

    <section class="card footnotes" aria-labelledby="h-notes">
      <h2 id="h-notes">Notes</h2>
      <div id="notes"></div>
    </section>`;

  const sections = [renderPeriods, renderWeights, renderToday, renderCumulative,
                    renderPerformance, renderFrontier, renderAssets, renderTurnover,
                    renderSectors, renderCarhart, renderTwoFund, renderNotes];
  // One broken section must not take the page down.
  sections.forEach((fn) => {
    try {
      fn(p);
    } catch (err) {
      console.error(err);
      showError(err);
    }
  });
}

// ---------------------------------------------------------------- sections
function period(pr) {
  return pr ? `${esc(pr.start)} → ${esc(pr.end)}` : "—";
}

function renderPeriods(p) {
  const w = p.window;
  const shrunk = isNum(w) && w !== state.window
    ? ` <span class="muted small">(requested ${state.window}, limited by the training half)</span>` : "";
  $("#periods").innerHTML = `
    <ul class="period-list">
      <li><strong>Train: ${period(p.train_period)}</strong> <span class="muted small">(in-sample fit)</span></li>
      <li><strong>Test (out-of-sample): ${period(p.test_period)}</strong></li>
      <li>Today's weights window: ${period(p.today && p.today.window)}
        ${isNum(w) ? `<span class="muted small">(${w} months)</span>` : ""}${shrunk}</li>
      <li>Max weight per asset: ${pct1(p.cap)}</li>
    </ul>`;
}

function fitLabel(fit) {
  if (fit === false) return "(did not converge)";
  return fit ? String(fit) : "";
}

function renderWeights(p) {
  const el = $("#weights");
  const w = p.weights;
  if (!w || !Array.isArray(w.columns) || !w.columns.length) {
    el.innerHTML = muted("No weights available");
    return;
  }
  const byName = Object.fromEntries(w.columns.map((c) => [c.name, c]));
  const cols = yoursFirst(w.columns.map((c) => c.name)).map((n) => byName[n]);
  el.innerHTML = `
    <table class="data-table">
      <thead><tr><th>Ticker</th>${cols.map((c) => `<th class="num">${esc(c.name)}
        <div class="muted small col-fit">${esc(fitLabel(c.fit))}</div></th>`).join("")}</tr></thead>
      <tbody>
        ${w.tickers.map((t, i) => `<tr><td>${esc(t)}</td>${cols.map((c) =>
          `<td class="num">${pct1(c.values[i])}</td>`).join("")}</tr>`).join("")}
      </tbody>
    </table>`;
}

function renderToday(p) {
  const el = $("#today");
  const t = p.today;
  const tickers = p.weights?.tickers || [];
  if (!t || !tickers.length) {
    el.innerHTML = muted("No current weights available");
    return;
  }
  const yours = (p.weights.columns || []).find((c) => c.name === "YOURS");
  const cols = TODAY_COLS.filter((k) => t[k]);
  el.innerHTML = `
    <p class="muted small">Re-fit on the most recent window (${period(t.window)}) with the same cap.</p>
    <table class="data-table">
      <thead><tr><th>Ticker</th>${yours ? `<th class="num">YOURS (current)</th>` : ""}
        ${cols.map((k) => `<th class="num">${esc(k)}</th>`).join("")}</tr></thead>
      <tbody>
        ${tickers.map((tk, i) => `<tr><td>${esc(tk)}</td>
          ${yours ? `<td class="num">${pct1(yours.values[i])}</td>` : ""}
          ${cols.map((k) => `<td class="num">${pct1(t[k][tk])}</td>`).join("")}</tr>`).join("")}
      </tbody>
    </table>`;
}

function renderCumulative(p) {
  const wrap = $("#cum-wrap");
  const c = p.cumulative;
  if (!c || !Array.isArray(c.dates) || !c.dates.length) {
    wrap.innerHTML = muted("No test-period returns to chart");
    return;
  }
  const names = yoursFirst(Object.keys(c).filter((k) => k !== "dates"));
  const series = Object.fromEntries(names.map((k) => [k, (c[k] || []).map(pct100)]));
  const chart = drawChart($("#cum-chart"), (cv) => lineChart(cv, { labels: c.dates, series }));
  percentAxis(chart, "y");
}

function perfCell(key, v) {
  if (/sharpe/i.test(key)) return fmt2(v);
  return fmtPct(v);
}

function renderPerformance(p) {
  const el = $("#perf");
  const rows = Array.isArray(p.performance) ? p.performance : [];
  if (!rows.length) {
    el.innerHTML = muted("No performance data");
    return;
  }
  const keys = Object.keys(rows[0]).filter((k) => k !== "strategy" && k !== "sample"
    && rows.some((r) => typeof r[k] === "number" || r[k] === null));
  const order = yoursFirst(rows.map((r) => r.strategy));
  const sorted = order.map((s) => rows.find((r) => r.strategy === s));
  el.innerHTML = `
    <table class="data-table">
      <thead><tr><th>Strategy</th>${keys.map((k) => `<th class="num">${esc(humanize(k))}</th>`).join("")}
        <th>Sample</th></tr></thead>
      <tbody>
        ${sorted.map((r) => `<tr><td>${esc(r.strategy)}</td>
          ${keys.map((k) => `<td class="num ${/return/i.test(k) ? signClass(r[k]) : ""}">${perfCell(k, r[k])}</td>`).join("")}
          <td>${esc(r.sample ?? "—")}</td></tr>`).join("")}
      </tbody>
    </table>
    <p class="muted small">MKT is the market factor (MKT−RF + RF). Returns are over the test period only.</p>`;
}

function xy(rows) {
  return (rows || []).filter((r) => isNum(r.ann_vol) && isNum(r.ann_ret))
    .map((r) => ({ x: r.ann_vol * 100, y: r.ann_ret * 100, label: r.label }));
}

function renderFrontier(p) {
  const wrap = $("#frontier-wrap");
  const curve = xy(p.frontier).sort((a, b) => a.y - b.y);
  const points = Array.isArray(p.points) ? p.points : [];
  if (!curve.length && !points.length) {
    wrap.innerHTML = muted("Frontier unavailable");
    return;
  }
  const tickers = new Set(p.weights?.tickers || []);
  const strategyPts = points.filter((pt) => !tickers.has(pt.label));
  const assetPts = points.filter((pt) => tickers.has(pt.label));
  const datasets = [
    { label: "Efficient frontier", data: curve, showLine: true, pointRadius: 0, borderWidth: 2 },
    { label: "CAL", data: xy(p.cal), showLine: true, pointRadius: 0, borderWidth: 2, borderDash: [6, 4] },
    ...strategyPts.map((pt) => ({ label: pt.label, data: xy([pt]), pointRadius: 6 })),
    { label: "Individual assets", data: xy(assetPts), pointRadius: 4, pointStyle: "triangle" },
  ];
  const pctTicks = () => ({ callback: (v) => `${Number(v).toFixed(0)}%` });
  const chart = drawChart($("#frontier-chart"), (c) => scatter(c, datasets, {
    scales: {
      x: { title: { display: true, text: "Annualized volatility" }, ticks: pctTicks() },
      y: { title: { display: true, text: "Annualized return" }, ticks: pctTicks() },
    },
    plugins: {
      tooltip: {
        callbacks: {
          label: (ctx) => {
            const name = ctx.raw.label ?? ctx.dataset.label;
            return `${name}: vol ${ctx.parsed.x.toFixed(2)}%, return ${ctx.parsed.y.toFixed(2)}%`;
          },
        },
      },
    },
  }));
  if (!chart) return;
  wrap.insertAdjacentHTML("beforeend",
    `<p class="muted small">Estimated on today's window (${period(p.today && p.today.window)}). Hover a point for its label.</p>`);
}

function renderAssets(p) {
  const el = $("#assets");
  const rows = Array.isArray(p.assets) ? p.assets : [];
  if (!rows.length) {
    el.innerHTML = muted("No asset data");
    return;
  }
  el.innerHTML = `
    <table class="data-table">
      <thead><tr><th>Ticker</th><th class="num">Ann. mean</th><th class="num">Ann. vol</th>
        <th class="num">Beta vs SPY</th></tr></thead>
      <tbody>
        ${rows.map((r) => `<tr><td>${esc(r.ticker)}</td><td class="num ${signClass(r.ann_mean)}">${fmtPct(r.ann_mean)}</td>
          <td class="num">${fmtPct(r.ann_vol)}</td><td class="num">${fmt2(r.beta_spy)}</td></tr>`).join("")}
      </tbody>
    </table>
    <p class="muted small">Full history.</p>`;
}

function renderTurnover(p) {
  const el = $("#turnover");
  const t = p.turnover;
  if (!t || !Object.keys(t).length) {
    el.innerHTML = muted("No turnover data");
    return;
  }
  el.innerHTML = `
    <table class="data-table">
      <thead><tr><th>Strategy</th><th class="num">Mean monthly turnover</th></tr></thead>
      <tbody>
        ${yoursFirst(Object.keys(t)).map((k) => `<tr><td>${esc(k)}</td><td class="num">${fmtPct(t[k])}</td></tr>`).join("")}
      </tbody>
    </table>
    <p class="muted small">Test period, rebalancing back to target each month.</p>`;
}

function renderSectors(p) {
  const wrap = $("#sectors-wrap");
  const sw = p.sector_weights;
  if (!sw || !Object.keys(sw).length) {
    wrap.innerHTML = muted("No sector data");
    return;
  }
  const names = yoursFirst(Object.keys(sw));
  const sectors = [...new Set(names.flatMap((n) => Object.keys(sw[n] || {})))].sort();
  if (sectors.length > MAX_SECTOR_BARS) {
    wrap.innerHTML = `<div class="table-wrap"><table class="data-table">
      <thead><tr><th>Sector</th>${names.map((n) => `<th class="num">${esc(n)}</th>`).join("")}</tr></thead>
      <tbody>${sectors.map((s) => `<tr><td>${esc(s)}</td>${names.map((n) =>
        `<td class="num">${pct1(sw[n]?.[s] ?? 0)}</td>`).join("")}</tr>`).join("")}</tbody>
    </table></div>`;
    return;
  }
  wrap.innerHTML = chartBox("sectors-chart");
  const series = Object.fromEntries(names.map((n) => [n, sectors.map((s) => pct100(sw[n]?.[s] ?? 0))]));
  const chart = drawChart($("#sectors-chart"), (c) => barChart(c, { labels: sectors, series }));
  percentAxis(chart, "y");
}

function coefCell(fit, key) {
  return `<td class="num">${fmt3(fit[key])}<div class="muted small">p ${fmt3(fit[`${key}_p`])}</div></td>`;
}

function renderCarhart(p) {
  const el = $("#carhart");
  const c = p.carhart;
  if (!c || !Object.keys(c).length) {
    el.innerHTML = muted("No regression data");
    return;
  }
  const span = 2 + FACTORS.length + 1;
  el.innerHTML = `
    <table class="data-table">
      <thead><tr><th>Strategy</th><th class="num">Alpha (% / month)</th>
        ${FACTORS.map(([, l]) => `<th class="num">${l}</th>`).join("")}
        <th class="num">Adj. R²</th><th class="num">n</th></tr></thead>
      <tbody>
        ${yoursFirst(Object.keys(c)).map((k) => {
          const fit = c[k];
          if (!fit) {
            return `<tr><td>${esc(k)}</td><td colspan="${span}" class="muted">Needs 24 monthly returns in the test period</td></tr>`;
          }
          return `<tr><td>${esc(k)}</td>${coefCell(fit, "alpha")}
            ${FACTORS.map(([f]) => coefCell(fit, f)).join("")}
            <td class="num">${fmt2(fit.adj_r2)}</td><td class="num">${isNum(fit.n) ? fit.n : "—"}</td></tr>`;
        }).join("")}
      </tbody>
    </table>
    <p class="muted small">Excess returns on MKT−RF, SMB, HML, UMD, in percent; coefficient with p-value below.</p>`;
}

function weightList(w) {
  return Object.entries(w || {}).map(([t, v]) => `${esc(t)} ${pct1(v)}`).join(", ") || "—";
}

function renderTwoFund(p) {
  const tf = p.two_fund;
  if (!tf) return; // card stays hidden
  $("#two-fund-card").hidden = false;
  const split = (bondW) => (isNum(bondW)
    ? `<strong>${pct1(1 - bondW)}</strong> stocks / <strong>${pct1(bondW)}</strong> bonds` : "—");
  $("#two-fund").innerHTML = `
    <dl class="stat-list">
      <div><dt>Max-Sharpe mix</dt><dd>${tf.max_sharpe_reason
        ? `<span class="muted">${esc(tf.max_sharpe_reason)}</span>` : split(tf.max_sharpe_bond_w)}</dd></div>
      <div><dt>Minimum-variance mix</dt><dd>${split(tf.min_var_bond_w)}</dd></div>
    </dl>
    <table class="data-table two-fund-table">
      <thead><tr><th>Fund</th><th>Weights within fund</th><th class="num">Ann. return</th><th class="num">Ann. vol</th></tr></thead>
      <tbody>
        <tr><td>Stock fund</td><td>${weightList(tf.stock_weights)}</td>
          <td class="num">${fmtPct(tf.stock_ann_ret)}</td><td class="num">${fmtPct(tf.stock_ann_vol)}</td></tr>
        <tr><td>Bond fund</td><td>${weightList(tf.bond_weights)}</td>
          <td class="num">${fmtPct(tf.bond_ann_ret)}</td><td class="num">${fmtPct(tf.bond_ann_vol)}</td></tr>
      </tbody>
    </table>
    <p class="muted small">Risk-free rate ${fmtPct(tf.rf)} (annualized). Unconstrained split; weights outside 0–100% mean leverage or shorting.</p>`;
}

function renderNotes(p) {
  const el = $("#notes");
  const notes = Array.isArray(p.notes) ? p.notes : [];
  el.innerHTML = notes.length
    ? `<ul class="notes-list">${notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>`
    : muted("No notes for this run.");
}
