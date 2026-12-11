// Chart.js helpers (Chart is the global from the UMD bundle) plus an HTML heat table.
// Each helper destroys any chart previously drawn on the same canvas.

const charts = new WeakMap();
const PALETTE = ["#1f4b99", "#e07b39", "#2a9d8f", "#c0392b", "#8e6bbf",
                 "#6c7a89", "#d4a017", "#3c8dbc", "#a0522d", "#5d9b3a"];

function color(i) {
  return PALETTE[i % PALETTE.length];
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
  const datasets = Object.entries(series).map(([name, values], i) => ({
    label: name, data: values, borderColor: color(i), backgroundColor: color(i),
    borderWidth: 2, pointRadius: 0, tension: 0.1, spanGaps: true,
  }));
  return draw(canvas, {
    type: "line", data: { labels, datasets },
    options: baseOptions({ interaction: { mode: "index", intersect: false } }),
  });
}

export function barChart(canvas, { labels, series }, { horizontal = false } = {}) {
  const datasets = Object.entries(series).map(([name, values], i) => ({
    label: name, data: values, backgroundColor: color(i),
  }));
  return draw(canvas, {
    type: "bar", data: { labels, datasets },
    options: baseOptions({ indexAxis: horizontal ? "y" : "x" }),
  });
}

export function donut(canvas, labels, values) {
  return draw(canvas, {
    type: "doughnut",
    data: { labels, datasets: [{ data: values, backgroundColor: labels.map((_, i) => color(i)) }] },
    options: baseOptions({ plugins: { legend: { position: "right" } } }),
  });
}

// datasets: [{label, data: [{x, y}, ...]}, ...]; options: extra Chart.js options (scales, plugins).
export function scatter(canvas, datasets, options = {}) {
  return draw(canvas, {
    type: "scatter",
    data: {
      datasets: datasets.map((d, i) => ({
        backgroundColor: color(i), borderColor: color(i), pointRadius: 4, ...d,
      })),
    },
    options: baseOptions(options),
  });
}

// -1 -> blue, 0 -> white, +1 -> red
function heatColor(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "#f0f0f0";
  const t = Math.max(-1, Math.min(1, v));
  const target = t < 0 ? [33, 102, 172] : [178, 24, 43];
  const a = Math.abs(t);
  const mix = target.map((c) => Math.round(255 + (c - 255) * a));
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
      if (ok && Math.abs(v) > 0.6) td.style.color = "#fff";
    });
  });
  el.replaceChildren(table);
  return table;
}
