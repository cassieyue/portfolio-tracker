// App shell: hash router, global error banner, toast, "Refresh data", shared formatters.
import { send } from "./api.js";
import * as portfolio from "./portfolio.js";
import * as trades from "./trades.js";

const placeholder = (title) => ({
  render(el) {
    el.innerHTML = `<section class="card"><h2>${title}</h2><p class="muted">Coming next</p></section>`;
  },
});

// One line per page: each module exports render(el).
const ROUTES = {
  trades,
  portfolio,
  solver: placeholder("Weights Solver"),
};
const DEFAULT_ROUTE = "trades";

// ---------- formatters ----------
const moneyFmt = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const sharesFmt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 4 });

function isNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

export function fmtMoney(v) {
  if (!isNum(v)) return "—";
  return (v < 0 ? "-$" : "$") + moneyFmt.format(Math.abs(v));
}

export function fmtNumber(v) {
  return isNum(v) ? moneyFmt.format(v) : "—";
}

export function fmtShares(v) {
  return isNum(v) ? sharesFmt.format(v) : "—";
}

// v is a fraction (0.1234 -> "12.34%")
export function fmtPct(v) {
  return isNum(v) ? `${(v * 100).toFixed(2)}%` : "—";
}

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ---------- banner + toast ----------
export function showError(err) {
  const msg = err instanceof Error ? err.message : String(err);
  document.getElementById("error-text").textContent = msg;
  document.getElementById("error-banner").hidden = false;
}

export function clearError() {
  document.getElementById("error-banner").hidden = true;
}

let toastTimer = null;
export function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 2500);
}

// ---------- router ----------
function currentRoute() {
  const name = location.hash.replace(/^#/, "");
  return name in ROUTES ? name : DEFAULT_ROUTE;
}

async function renderRoute() {
  const name = currentRoute();
  document.querySelectorAll(".tabs a").forEach((a) => {
    const active = a.dataset.route === name;
    a.classList.toggle("active", active);
    if (active) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  const el = document.getElementById("app");
  el.replaceChildren();
  try {
    await ROUTES[name].render(el);
  } catch (err) {
    showError(err);
  }
}

async function refreshData(btn) {
  btn.disabled = true;
  const label = btn.textContent;
  btn.textContent = "Refreshing…";
  try {
    await send("POST", "/api/refresh");
    toast("Data refreshed");
    await renderRoute();
  } catch (err) {
    showError(err);
  } finally {
    btn.disabled = false;
    btn.textContent = label;
  }
}

function init() {
  document.getElementById("error-close").addEventListener("click", clearError);
  const btn = document.getElementById("refresh-btn");
  btn.addEventListener("click", () => refreshData(btn));
  window.addEventListener("hashchange", renderRoute);
  window.addEventListener("unhandledrejection", (e) => showError(e.reason));
  renderRoute();
}

init();
