// Trades page: holdings + tags, target allocation, add-trade form, trade log, CSV import.
import { get, send, upload } from "./api.js";
import { esc, fmtMoney, fmtNumber, fmtPct, fmtShares, showError, toast } from "./main.js";

// Mirrors app/tags.py and app/store.py.
const ASSET_TYPES = ["Stock", "ETF", "Bond", "Cash", "Other"];
const CAP_BUCKETS = ["Large Cap", "Mid Cap", "Small Cap", "International", "Emerging Markets", "Bond"];
const BUCKETS = ["Large Cap", "Mid Cap", "Small Cap", "International", "Emerging Markets", "Bond", "Cash"];
const KINDS = [["BUY", "Buy"], ["SELL", "Sell"], ["DEPOSIT", "Deposit"], ["WITHDRAW", "Withdraw"]];
const KIND_LABEL = Object.fromEntries(KINDS);
const LOCAL_CCY_HINT = "Enter price in the stock's local currency";
const PENCE_HINT = "London tickers: enter price in pence (GBp), as Yahoo quotes it";
const HOLDINGS_NOTE = "Market value uses dividend-adjusted prices, so it can differ from shares × last price.";

// Price hint for a ticker: pence for London (.L), local currency for other suffixes, else none.
function priceHint(ticker) {
  const t = String(ticker || "").trim().toUpperCase();
  if (t.endsWith(".L")) return PENCE_HINT;
  return t.includes(".") ? LOCAL_CCY_HINT : "";
}

let root = null;
let loadId = 0; // guards loadAll against stale responses (superseded or navigated away)
let holdings = [];
let preview = null; // rows from /api/import/preview

const isTrade = (kind) => kind === "BUY" || kind === "SELL";
const $ = (sel) => root.querySelector(sel);

function todayIso() {
  const d = new Date();
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

function numOrNull(v) {
  const s = String(v ?? "").trim();
  return s === "" ? null : Number(s);
}

function signClass(v) {
  if (typeof v !== "number" || v === 0) return "";
  return v > 0 ? "gain" : "loss";
}

function options(list, selected) {
  const opts = list.includes(selected) ? [] : [`<option value="" selected>—</option>`];
  return opts.concat(list.map((v) =>
    `<option value="${esc(v)}"${v === selected ? " selected" : ""}>${esc(v)}</option>`)).join("");
}

// ---------------------------------------------------------------- layout
export async function render(el) {
  root = el;
  holdings = [];
  preview = null;
  el.innerHTML = `
    <section class="card" aria-labelledby="h-holdings">
      <h2 id="h-holdings">Holdings</h2>
      <div id="holdings" class="table-wrap"><p class="muted">Loading…</p></div>
    </section>

    <section class="card" aria-labelledby="h-targets">
      <h2 id="h-targets">Target allocation</h2>
      <p class="muted">Set a target % for each bucket. The total must equal 100%, or leave all blank to clear.</p>
      <form id="targets-form" novalidate>
        <div class="targets-grid">
          ${BUCKETS.map((b, i) => `
            <label for="tgt-${i}">${esc(b)}</label>
            <div class="input-suffix"><input id="tgt-${i}" data-bucket="${esc(b)}" type="number" min="0" max="100" step="0.5" inputmode="decimal"><span>%</span></div>
            <span class="muted actual" data-actual="${esc(b)}">Actual —</span>`).join("")}
        </div>
        <div class="form-footer">
          <span>Total: <strong id="tgt-total" class="num">0.00%</strong></span>
          <button type="submit" id="tgt-save" class="btn">Save targets</button>
          <span id="tgt-msg" class="form-msg" role="status"></span>
        </div>
      </form>
    </section>

    <section class="card" aria-labelledby="h-add">
      <h2 id="h-add">Add trade</h2>
      <form id="entry-form" novalidate>
        <div class="segmented" role="group" aria-label="Entry type">
          ${KINDS.map(([k, label]) => `<button type="button" data-kind="${k}" aria-pressed="${k === "BUY"}">${label}</button>`).join("")}
        </div>
        <div class="form-grid">
          <div class="field"><label for="f-date">Date</label><input id="f-date" name="date" type="date" required></div>
          <div class="field trade-only"><label for="f-ticker">Ticker</label><input id="f-ticker" name="ticker" type="text" autocomplete="off" placeholder="AAPL"></div>
          <div class="field trade-only"><label for="f-shares">Shares</label><input id="f-shares" name="shares" type="number" min="0" step="any"></div>
          <div class="field trade-only"><label for="f-price">Price</label><input id="f-price" name="price" type="number" min="0" step="any"></div>
          <div class="field cash-only" hidden><label for="f-amount">Amount ($)</label><input id="f-amount" name="amount" type="number" min="0" step="any"></div>
          <div class="field field-wide"><label for="f-note">Note (optional)</label><input id="f-note" name="note" type="text"></div>
        </div>
        <p id="ccy-hint" class="hint" hidden></p>
        <details class="more">
          <summary>Add reason / thesis</summary>
          <div class="form-grid">
            <div class="field field-wide"><label for="f-reason">Reason</label><textarea id="f-reason" name="reason" rows="2"></textarea></div>
            <div class="field field-wide"><label for="f-thesis">Thesis</label><textarea id="f-thesis" name="thesis" rows="2"></textarea></div>
          </div>
        </details>
        <div class="form-footer">
          <button type="submit" class="btn">Add entry</button>
          <span id="entry-msg" class="form-msg error" role="alert"></span>
        </div>
      </form>
    </section>

    <section class="card" aria-labelledby="h-log">
      <h2 id="h-log">Trade log</h2>
      <div id="log" class="table-wrap"><p class="muted">Loading…</p></div>
    </section>

    <section class="card" aria-labelledby="h-import">
      <h2 id="h-import">Import CSV</h2>
      <p class="muted small">London tickers (.L): enter prices in pence (GBp), as Yahoo quotes them.</p>
      <div class="import-bar">
        <a href="/api/template.csv" class="btn btn-secondary" download>Download template</a>
        <label for="csv-file" class="file-label">Choose a CSV file</label>
        <input id="csv-file" type="file" accept=".csv,text/csv">
      </div>
      <div id="import-preview"></div>
    </section>`;

  wireTargets();
  wireEntryForm();
  wireImport();
  await loadAll();
}

async function loadAll() {
  const id = ++loadId;
  const marker = $("#holdings");
  const live = () => id === loadId && marker.isConnected;
  await Promise.all([loadHoldings(live), loadTargets(live), loadEntries(live)]);
}

// ---------------------------------------------------------------- holdings
async function loadHoldings(live) {
  const box = $("#holdings");
  try {
    const data = await get("/api/holdings");
    if (!live()) return;
    holdings = data.holdings;
  } catch (err) {
    if (!live()) return;
    holdings = [];
    box.innerHTML = `<p class="muted">Could not load holdings.</p>`;
    showError(err);
    updateActuals();
    return;
  }
  renderHoldings();
  updateActuals();
}

function renderHoldings() {
  const box = $("#holdings");
  if (!holdings.length) {
    box.innerHTML = `<p class="muted">No holdings yet — add a trade or import a CSV below.</p>`;
    return;
  }
  const rows = holdings.map((h) => {
    const cost = h.market_value - h.unrealized_gain;
    const gainPct = typeof h.unrealized_gain === "number" && cost > 0 ? h.unrealized_gain / cost : null;
    const cls = signClass(h.unrealized_gain);
    const cash = h.ticker === "CASH";
    const tags = cash ? `<td class="muted">Cash</td><td class="muted">Cash</td>` : `
      <td><select aria-label="Asset type for ${esc(h.ticker)}" data-field="asset_type" data-prev="${esc(h.asset_type ?? "")}">${options(ASSET_TYPES, h.asset_type)}</select></td>
      <td><select aria-label="Cap bucket for ${esc(h.ticker)}" data-field="cap_bucket" data-prev="${esc(h.cap_bucket ?? "")}">${options(CAP_BUCKETS, h.cap_bucket)}</select>
          <span class="saved" aria-live="polite"></span></td>`;
    return `<tr data-ticker="${esc(h.ticker)}">
      <td><strong>${esc(h.ticker)}</strong></td>
      <td class="num">${fmtShares(h.shares)}</td>
      <td class="num">${fmtMoney(h.avg_cost_usd)}</td>
      <td class="num">${fmtMoney(h.last_price_usd)}</td>
      <td class="num">${fmtMoney(h.market_value)}</td>
      <td class="num">${fmtPct(h.weight)}</td>
      <td class="num ${cls}">${fmtMoney(h.unrealized_gain)}</td>
      <td class="num ${cls}">${fmtPct(gainPct)}</td>
      ${tags}
    </tr>`;
  }).join("");
  box.innerHTML = `<table class="data-table">
    <thead><tr>
      <th>Ticker</th><th class="num">Shares</th><th class="num">Avg cost</th><th class="num">Last price</th>
      <th class="num">Market value</th><th class="num">Weight</th><th class="num">Unrealized $</th>
      <th class="num">Unrealized %</th><th>Asset type</th><th>Cap bucket</th>
    </tr></thead><tbody>${rows}</tbody></table>
    <p class="muted small">${HOLDINGS_NOTE}</p>`;
  box.querySelectorAll("select").forEach((sel) => sel.addEventListener("change", () => saveTag(sel)));
}

async function saveTag(sel) {
  const tr = sel.closest("tr");
  const ticker = tr.dataset.ticker;
  const assetType = tr.querySelector('[data-field="asset_type"]').value;
  const capBucket = tr.querySelector('[data-field="cap_bucket"]').value;
  const mark = tr.querySelector(".saved");
  mark.classList.remove("error");
  mark.textContent = "";
  if (!assetType || !capBucket) { // the API needs both; say so instead of silently not saving
    mark.classList.add("error");
    mark.textContent = `Pick ${assetType ? "a cap bucket" : "an asset type"} to save`;
    return;
  }
  try {
    await send("PUT", `/api/tags/${encodeURIComponent(ticker)}`, { asset_type: assetType, cap_bucket: capBucket });
    tr.querySelectorAll("select[data-field]").forEach((s) => { s.dataset.prev = s.value; });
    const h = holdings.find((x) => x.ticker === ticker);
    if (h) Object.assign(h, { asset_type: assetType, cap_bucket: capBucket });
    updateActuals();
    mark.textContent = "✓ saved";
    setTimeout(() => { mark.textContent = ""; }, 2000);
  } catch (err) {
    sel.value = sel.dataset.prev; // revert to the last saved value
    showError(err);
  }
}

// ---------------------------------------------------------------- targets
function targetInputs() {
  return [...root.querySelectorAll("#targets-form input[data-bucket]")];
}

function wireTargets() {
  targetInputs().forEach((inp) => inp.addEventListener("input", updateTotal));
  $("#targets-form").addEventListener("submit", saveTargets);
  updateTotal();
}

function updateTotal() {
  const values = targetInputs().map((i) => i.value.trim());
  const allBlank = values.every((v) => v === "");
  const total = values.reduce((s, v) => s + (v === "" ? 0 : Number(v) || 0), 0);
  const valid = values.every((v) => v === "" || (Number(v) >= 0 && Number(v) <= 100));
  const ok = valid && (allBlank || Math.abs(total - 100) <= 1);
  const totalEl = $("#tgt-total");
  totalEl.textContent = `${total.toFixed(2)}%`;
  totalEl.classList.toggle("loss", !ok);
  $("#tgt-save").disabled = !ok;
  $("#tgt-msg").textContent = ok ? "" : (valid ? "Total must equal 100%" : "Each target must be 0–100%");
  $("#tgt-msg").className = ok ? "form-msg" : "form-msg error";
}

async function loadTargets(live) {
  try {
    const t = await get("/api/targets");
    if (!live()) return;
    targetInputs().forEach((inp) => {
      const v = t[inp.dataset.bucket];
      inp.value = typeof v === "number" ? String(Number((v * 100).toFixed(4))) : "";
    });
  } catch (err) {
    if (!live()) return;
    showError(err);
  }
  updateTotal();
}

async function saveTargets(ev) {
  ev.preventDefault();
  const body = {};
  targetInputs().forEach((inp) => {
    if (inp.value.trim() !== "") body[inp.dataset.bucket] = Number(inp.value) / 100;
  });
  const btn = $("#tgt-save");
  btn.disabled = true;
  try {
    await send("PUT", "/api/targets", body);
    $("#tgt-msg").className = "form-msg ok";
    $("#tgt-msg").textContent = Object.keys(body).length ? "✓ Targets saved" : "✓ Targets cleared";
  } catch (err) {
    $("#tgt-msg").className = "form-msg error";
    $("#tgt-msg").textContent = err.message;
  } finally {
    btn.disabled = false;
  }
}

function updateActuals() {
  const sums = Object.fromEntries(BUCKETS.map((b) => [b, 0]));
  holdings.forEach((h) => {
    const b = h.ticker === "CASH" ? "Cash" : h.cap_bucket;
    if (b in sums && typeof h.weight === "number") sums[b] += h.weight;
  });
  root.querySelectorAll("[data-actual]").forEach((el) => {
    el.textContent = holdings.length ? `Actual ${fmtPct(sums[el.dataset.actual])}` : "Actual —";
  });
}

// ---------------------------------------------------------------- add trade
function currentKind() {
  return $('.segmented [aria-pressed="true"]').dataset.kind;
}

function setKind(kind) {
  root.querySelectorAll(".segmented button").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.kind === kind)));
  root.querySelectorAll("#entry-form .trade-only").forEach((f) => { f.hidden = !isTrade(kind); });
  root.querySelectorAll("#entry-form .cash-only").forEach((f) => { f.hidden = isTrade(kind); });
  updateHint();
}

function updateHint() {
  const hint = isTrade(currentKind()) ? priceHint($("#f-ticker").value) : "";
  $("#ccy-hint").textContent = hint;
  $("#ccy-hint").hidden = !hint;
}

function wireEntryForm() {
  root.querySelectorAll(".segmented button").forEach((b) =>
    b.addEventListener("click", () => setKind(b.dataset.kind)));
  $("#f-ticker").addEventListener("input", updateHint);
  $("#f-date").value = todayIso();
  $("#entry-form").addEventListener("submit", submitEntry);
}

async function submitEntry(ev) {
  ev.preventDefault();
  const form = ev.target;
  const kind = currentKind();
  const trade = isTrade(kind);
  const body = {
    date: form.date.value,
    kind,
    ticker: trade ? form.ticker.value.trim() || null : null,
    shares: trade ? numOrNull(form.shares.value) : null,
    price: trade ? numOrNull(form.price.value) : null,
    amount: trade ? null : numOrNull(form.amount.value),
    note: form.note.value.trim(),
    reason: form.reason.value.trim(),
    thesis: form.thesis.value.trim(),
  };
  const msg = $("#entry-msg");
  msg.textContent = "";
  const btn = form.querySelector('button[type="submit"]');
  btn.disabled = true;
  try {
    await send("POST", "/api/entries", body);
  } catch (err) {
    msg.textContent = err.message;
    return;
  } finally {
    btn.disabled = false;
  }
  form.reset();
  form.date.value = todayIso();
  form.querySelector("details").open = false;
  setKind(kind);
  toast(`${KIND_LABEL[kind]} added`);
  await loadAll();
}

// ---------------------------------------------------------------- trade log
let entries = [];

async function loadEntries(live) {
  const box = $("#log");
  try {
    const data = await get("/api/entries");
    if (!live()) return;
    entries = data;
  } catch (err) {
    if (!live()) return;
    box.innerHTML = `<p class="muted">Could not load trades.</p>`;
    showError(err);
    return;
  }
  renderLog();
}

function noteCell(e) {
  const extra = [e.reason && `<p><strong>Reason:</strong> ${esc(e.reason)}</p>`,
                 e.thesis && `<p><strong>Thesis:</strong> ${esc(e.thesis)}</p>`].filter(Boolean).join("");
  const title = [e.reason && `Reason: ${e.reason}`, e.thesis && `Thesis: ${e.thesis}`].filter(Boolean).join("\n");
  return `${esc(e.note)}${extra ? `<details class="why" title="${esc(title)}"><summary>Reason / thesis</summary>${extra}</details>` : ""}`;
}

function viewRow(e) {
  return `<tr data-id="${e.id}">
    <td>${esc(e.date)}</td>
    <td><span class="pill pill-${e.kind.toLowerCase()}">${KIND_LABEL[e.kind] || esc(e.kind)}</span></td>
    <td>${esc(e.ticker || "")}</td>
    <td class="num">${e.shares == null ? "" : fmtShares(e.shares)}</td>
    <td class="num">${e.price == null ? "" : fmtNumber(e.price)}</td>
    <td class="num">${e.amount == null ? "" : fmtMoney(e.amount)}</td>
    <td class="note">${noteCell(e)}</td>
    <td class="actions">
      <button type="button" class="btn-link" data-act="edit">Edit</button>
      <button type="button" class="btn-link danger" data-act="delete">Delete</button>
    </td>
  </tr>`;
}

function editRow(e) {
  const v = (x) => (x == null ? "" : esc(x));
  const id = e.id;
  return `<tr data-id="${id}" class="editing">
    <td><input aria-label="Date" name="date" type="date" value="${v(e.date)}"></td>
    <td><select aria-label="Type" name="kind">${KINDS.map(([k, l]) =>
      `<option value="${k}"${k === e.kind ? " selected" : ""}>${l}</option>`).join("")}</select></td>
    <td><input aria-label="Ticker" name="ticker" type="text" value="${v(e.ticker)}" size="7"></td>
    <td><input aria-label="Shares" name="shares" type="number" step="any" min="0" value="${v(e.shares)}"></td>
    <td><input aria-label="Price" name="price" type="number" step="any" min="0" value="${v(e.price)}"></td>
    <td><input aria-label="Amount" name="amount" type="number" step="any" min="0" value="${v(e.amount)}"></td>
    <td class="note">
      <input aria-label="Note" name="note" type="text" value="${v(e.note)}" placeholder="Note">
      <input aria-label="Reason" name="reason" type="text" value="${v(e.reason)}" placeholder="Reason">
      <input aria-label="Thesis" name="thesis" type="text" value="${v(e.thesis)}" placeholder="Thesis">
    </td>
    <td class="actions">
      <button type="button" class="btn-link" data-act="save">Save</button>
      <button type="button" class="btn-link" data-act="cancel">Cancel</button>
    </td>
  </tr>
  <tr class="row-error" data-error-for="${id}" hidden><td colspan="8"></td></tr>`;
}

function renderLog() {
  const box = $("#log");
  if (!entries.length) {
    box.innerHTML = `<p class="muted">No trades yet.</p>`;
    return;
  }
  const sorted = [...entries].sort((a, b) => (b.date.localeCompare(a.date) || b.id - a.id));
  box.innerHTML = `<table class="data-table log-table">
    <thead><tr><th>Date</th><th>Type</th><th>Ticker</th><th class="num">Shares</th><th class="num">Price</th>
      <th class="num">Amount</th><th>Note</th><th><span class="sr-only">Actions</span></th></tr></thead>
    <tbody>${sorted.map(viewRow).join("")}</tbody></table>`;
  box.querySelector("tbody").addEventListener("click", onLogClick);
}

function syncEditKind(tr) {
  const trade = isTrade(tr.querySelector('[name="kind"]').value);
  ["ticker", "shares", "price"].forEach((n) => { tr.querySelector(`[name="${n}"]`).disabled = !trade; });
  tr.querySelector('[name="amount"]').disabled = trade;
  const ticker = tr.querySelector('[name="ticker"]').value;
  const price = tr.querySelector('[name="price"]');
  price.title = trade ? priceHint(ticker) : "";
  price.placeholder = trade && ticker.trim().toUpperCase().endsWith(".L") ? "pence (GBp)" : "";
}

function rowError(id, msg) {
  const r = root.querySelector(`[data-error-for="${id}"]`);
  if (!r) { showError(msg); return; }
  r.hidden = !msg;
  r.querySelector("td").textContent = msg || "";
}

async function onLogClick(ev) {
  const btn = ev.target.closest("button[data-act]");
  if (!btn) return;
  const tr = btn.closest("tr");
  const id = Number(tr.dataset.id);
  const e = entries.find((x) => x.id === id);
  if (!e) return;
  const act = btn.dataset.act;
  if (act === "edit") {
    tr.outerHTML = editRow(e);
    const row = root.querySelector(`tr.editing[data-id="${id}"]`);
    row.querySelector('[name="kind"]').addEventListener("change", () => syncEditKind(row));
    row.querySelector('[name="ticker"]').addEventListener("input", () => syncEditKind(row));
    syncEditKind(row);
  } else if (act === "cancel") {
    root.querySelector(`[data-error-for="${id}"]`)?.remove();
    tr.outerHTML = viewRow(e);
  } else if (act === "save") {
    const f = (n) => tr.querySelector(`[name="${n}"]`).value;
    const kind = f("kind");
    const trade = isTrade(kind);
    const body = {
      date: f("date"), kind,
      ticker: trade ? f("ticker").trim() || null : null,
      shares: trade ? numOrNull(f("shares")) : null,
      price: trade ? numOrNull(f("price")) : null,
      amount: trade ? null : numOrNull(f("amount")),
      note: f("note").trim(), reason: f("reason").trim(), thesis: f("thesis").trim(),
    };
    btn.disabled = true;
    try {
      await send("PUT", `/api/entries/${id}`, body);
    } catch (err) {
      rowError(id, err.message);
      btn.disabled = false;
      return;
    }
    toast("Entry updated");
    await loadAll();
  } else if (act === "delete") {
    const label = `${e.date} ${KIND_LABEL[e.kind] || e.kind}${e.ticker ? " " + e.ticker : ""}`;
    if (!confirm(`Delete ${label}?`)) return;
    try {
      await send("DELETE", `/api/entries/${id}`);
    } catch (err) {
      root.querySelector(`[data-error-for="${id}"]`)?.remove();
      tr.insertAdjacentHTML("afterend",
        `<tr class="row-error" data-error-for="${id}"><td colspan="8">${esc(err.message)}</td></tr>`);
      return;
    }
    toast("Entry deleted");
    await loadAll();
  }
}

// ---------------------------------------------------------------- CSV import
function wireImport() {
  $("#csv-file").addEventListener("change", onFileChosen);
}

async function onFileChosen(ev) {
  const file = ev.target.files[0];
  const box = $("#import-preview");
  preview = null;
  if (!file) { box.replaceChildren(); return; }
  box.innerHTML = `<p class="muted">Checking ${esc(file.name)}…</p>`;
  try {
    preview = (await upload("/api/import/preview", file)).rows;
  } catch (err) {
    box.innerHTML = `<p class="form-msg error">${esc(err.message)}</p>`;
    return;
  } finally {
    ev.target.value = ""; // so re-picking the same (fixed) file fires `change` again
  }
  renderPreview();
}

function importCount() {
  const checked = new Set([...root.querySelectorAll("#import-preview input[data-dup]:checked")]
    .map((c) => Number(c.dataset.dup)));
  return preview.filter((r) => !r.error && (!r.duplicate || checked.has(r.row))).length;
}

function renderPreview() {
  const box = $("#import-preview");
  if (!preview.length) {
    box.innerHTML = `<p class="muted">The file has no trade rows.</p>`;
    return;
  }
  const hasErrors = preview.some((r) => r.error);
  const rows = preview.map((r) => {
    const e = r.entry || {};
    let status;
    if (r.error) status = `<span class="loss">${esc(r.error)}</span>`;
    else if (r.duplicate) status = `<label class="dup">duplicate <input type="checkbox" data-dup="${r.row}"> import anyway</label>`;
    else status = `<span class="gain">ok</span>`;
    return `<tr class="${r.error ? "has-error" : ""}">
      <td class="num">${r.row}</td><td>${esc(e.date || "")}</td>
      <td>${esc(KIND_LABEL[e.kind] || e.kind || "")}</td><td>${esc(e.ticker || "")}</td>
      <td class="num">${e.shares == null ? "" : fmtShares(e.shares)}</td>
      <td class="num">${e.price == null ? "" : fmtNumber(e.price)}</td>
      <td class="num">${e.amount == null ? "" : fmtMoney(e.amount)}</td>
      <td>${status}</td></tr>`;
  }).join("");
  box.innerHTML = `<div class="table-wrap"><table class="data-table">
      <thead><tr><th class="num">Row</th><th>Date</th><th>Type</th><th>Ticker</th><th class="num">Shares</th>
        <th class="num">Price</th><th class="num">Amount</th><th>Status</th></tr></thead>
      <tbody>${rows}</tbody></table></div>
    <p class="muted small">Duplicates are matched against trades already saved, not within the file.</p>
    <div class="form-footer">
      <button type="button" id="import-commit" class="btn"></button>
      <span id="import-msg" class="form-msg error" role="alert">${hasErrors ? "Fix the errors in your file and upload again" : ""}</span>
    </div>`;
  const btn = $("#import-commit");
  const update = () => {
    const n = importCount();
    btn.textContent = `Import ${n} trade${n === 1 ? "" : "s"}`;
    btn.disabled = hasErrors || n === 0;
  };
  box.querySelectorAll("input[data-dup]").forEach((c) => c.addEventListener("change", update));
  btn.addEventListener("click", commitImport);
  update();
}

async function commitImport() {
  const checked = new Set([...root.querySelectorAll("#import-preview input[data-dup]:checked")]
    .map((c) => Number(c.dataset.dup)));
  const anyChecked = checked.size > 0;
  const rows = anyChecked ? preview.filter((r) => !r.duplicate || checked.has(r.row)) : preview;
  const btn = $("#import-commit");
  btn.disabled = true;
  let added;
  try {
    added = (await send("POST", "/api/import/commit", { rows, import_duplicates: anyChecked })).added;
  } catch (err) {
    $("#import-msg").textContent = err.message;
    btn.disabled = false;
    return;
  }
  preview = null;
  $("#import-preview").replaceChildren();
  $("#csv-file").value = "";
  toast(`Imported ${added} trade${added === 1 ? "" : "s"}`);
  await loadAll();
}
