// Chart.js helpers (Chart is the global from the UMD bundle) plus an HTML heat table.
// Each helper destroys any chart previously drawn on the same canvas.

const charts = new WeakMap();
// Cool tones for everything that isn't yours; brass is reserved for the user's own money.
const PALETTE = ["#7fb2e5", "#5cc8a0", "#b79ceb", "#ef7b6c", "#6fc3d1", "#9aa9b3", "#e59acb",
                 "#8bd17c", "#f2a65a", "#4f8fd1", "#c6d36a", "#e8e0c8", "#d77fa1", "#5aa8a0"];
const BRASS = "#d9b45a";
const YOURS = new Set(["Portfolio", "Portfolio value", "YOURS", "Actual", "Weight"]);
const NEUTRAL = { CASH: "#5d7380" };

if (window.Chart) {
  Chart.defaults.color = "#8ea2ad";
  Chart.defaults.borderColor = "rgba(142, 162, 173, 0.14)";
  Chart.defaults.font.family = '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
  Chart.defaults.plugins.tooltip.backgroundColor = "#0a1419";
  Chart.defaults.plugins.tooltip.borderColor = "#29404d";
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.plugins.tooltip.padding = 10;
}

// Series named as the user's own get brass; the rest walk the cool palette in order.
function colorer() {
  let i = 0;
  return (name) => (YOURS.has(name) ? BRASS : NEUTRAL[name] || PALETTE[i++ % PALETTE.length]);
}

function draw(canvas, config) {
  const old = charts.get(canvas);
  if (old) old.destroy();
  const chart = new Chart(canvas, config);
  charts.set(canvas, chart);
  return chart;
}

// A fresh options object per chart: Chart.js writes resolved scales into config.options,
// and callers tweak scales/tooltips after creation, so nothing may be shared between charts.
function baseOptions({ plugins = {}, ...rest } = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    ...rest,
    plugins: { legend: { position: "bottom" }, ...plugins },
  };
}

export function lineChart(canvas, { labels, series }) {
  const pick = colorer();
  const datasets = Object.entries(series).map(([name, values]) => {
    const c = pick(name);
    const mine = c === BRASS;
    return {
      label: name, data: values, borderColor: c, backgroundColor: mine ? "rgba(217, 180, 90, 0.12)" : c,
      borderWidth: mine ? 3 : 1.6, pointRadius: 0, tension: 0.15, spanGaps: true,
      fill: mine && Object.keys(series).length === 1 ? "origin" : false, order: mine ? 0 : 1,
    };
  });
  return draw(canvas, {
    type: "line", data: { labels, datasets },
    options: baseOptions({ interaction: { mode: "index", intersect: false } }),
  });
}

export function barChart(canvas, { labels, series }, { horizontal = false } = {}) {
  const pick = colorer();
  const datasets = Object.entries(series).map(([name, values]) => ({
    label: name, data: values, backgroundColor: pick(name), borderRadius: 4,
  }));
  return draw(canvas, {
    type: "bar", data: { labels, datasets },
    options: baseOptions({ indexAxis: horizontal ? "y" : "x" }),
  });
}

export function donut(canvas, labels, values) {
  return draw(canvas, {
    type: "doughnut",
    data: { labels, datasets: [{ data: values, backgroundColor: labels.map(colorer()),
      borderColor: "#15242d", borderWidth: 2 }] },
    options: baseOptions({ cutout: "62%", plugins: { legend: { position: "right" } } }),
  });
}

// datasets: [{label, data: [{x, y}, ...]}, ...]; options: extra Chart.js options (scales, plugins).
export function scatter(canvas, datasets, options = {}) {
  const pick = colorer();
  return draw(canvas, {
    type: "scatter",
    data: {
      datasets: datasets.map((d) => {
        const c = pick(d.label);
        return { backgroundColor: c, borderColor: c, pointRadius: 4, ...d };
      }),
    },
    options: baseOptions(options),
  });
}

// -1 -> cool blue, 0 -> card surface, +1 -> coral (dark theme)
const HEAT_ZERO = [28, 47, 58];
function heatColor(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "rgb(28, 47, 58)";
  const t = Math.max(-1, Math.min(1, v));
  const target = t < 0 ? [61, 124, 201] : [214, 96, 79];
  const a = Math.abs(t);
  const mix = target.map((c, k) => Math.round(HEAT_ZERO[k] + (c - HEAT_ZERO[k]) * a));
  return `rgb(${mix[0]}, ${mix[1]}, ${mix[2]})`;
}

export function heatTable(el, labels, matrix) {
  const table = document.createElement("table");
  table.className = "heat-table";
  const head = table.createTHead().insertRow();
  head.appendChild(document.createElement("th"));
  labels.forEach((l) => {
    const th = document.createElement("th");
    th.textContent = l;
    head.appendChild(th);
  });
  const body = table.createTBody();
  matrix.forEach((row, i) => {
    const tr = body.insertRow();
    const th = document.createElement("th");
    th.textContent = labels[i];
    tr.appendChild(th);
    row.forEach((v) => {
      const td = tr.insertCell();
      const ok = v !== null && v !== undefined && !Number.isNaN(v);
      td.textContent = ok ? Number(v).toFixed(2) : "—";
      td.style.backgroundColor = heatColor(v);
      td.style.color = ok && Math.abs(v) > 0.6 ? "#ffffff" : "#e4ecef";
    });
  });
  el.replaceChildren(table);
  return table;
}
