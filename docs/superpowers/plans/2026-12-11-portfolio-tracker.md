# Portfolio Tracker & Weights Solver Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local website (FastAPI + vanilla JS) where Cassia logs her real trades and sees her portfolio's risk/return profile and optimized weights, computed with FINA4335 Final Project and FINA4219 workbook methods.

**Architecture:** One Python process: FastAPI serves a JSON API and the static frontend on 127.0.0.1:8000. Pure-function engine modules (`app/engine/`) do all math on pandas objects; a `MarketData` class is the only thing that touches the network (yfinance, Ken French) and caches to `data/cache/`; a SQLite `Store` holds entries, tags and targets. Two orchestrators (`profile.py`, `solver.py`) assemble page payloads. Tests inject a deterministic `FakeMarket`.

**Tech Stack:** Python 3.12+ (machine has 3.14), FastAPI, uvicorn, pandas ≥ 3, numpy, scipy, statsmodels, yfinance, pandas_datareader, pytest, httpx; frontend: plain HTML/CSS/ES modules + Chart.js 4 (CDN).

**Spec:** `docs/superpowers/specs/2026-12-11-portfolio-tracker-design.md` — read it in full; the "Decisions from builder review" and "Additions from the FINA4219 workbook" sections override earlier text where they conflict.

## Global Constraints

- Binds to `127.0.0.1` only; single user; no auth.
- **Public repo:** nothing under `data/`, no `*.db`, no real trades, no screenshots of real data is ever committed. `examples/example_trades.csv` holds made-up trades only.
- Commit after every task **and `git push`** (owner's standing preference). Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Math must match class: Sharpe `(ex.mean()/ex.std())*sqrt(k)`; ann. vol `std*sqrt(k)`; total return `(1+r).prod()-1`; max drawdown `(v/v.cummax()-1).min()`; optimizer `sco.minimize(neg_SR, x0=1/N, bounds, constraints={'type':'eq','fun': lambda w: w.sum()-1})`; Carhart `smf.ols('ex ~ MKTRF + SMB + HML + UMD')` in percent. `k` = 12 monthly, 52 weekly.
- Optimized weights (NOBD, BD, GMVP, ROLL_*) are clipped at 0 and rounded to 2 decimals **before** computing returns (Final Project Q6/Q8/Q11); turnover rescales targets to sum to 1 (Q14).
- Solver page shows verbatim: "Historical optimization for learning purposes — not investment advice. Past optimal weights are not predictions."
- In-sample vs out-of-sample results are labeled as such in the UI.
- Empty-state thresholds (periods at the chosen frequency): vol/Sharpe ≥ 6, beta/Treynor/TE/IR ≥ 12, Carhart ≥ 24 monthly. Below threshold → `null` value + `reason` string, never an exception.
- Diversification read: avg corr < 0.2 "Strong", 0.2–0.5 "Moderate", > 0.5 "Weak".
- Cap buckets default: market cap ≥ $10B Large, $2–10B Mid, < $2B Small; non-US listing → International.
- No Node/npm; frontend has no build step.

## Review Focus

1. **Brokerage-export CSV quirks** — `$1,234.50` prices, `MM/DD/YYYY` dates, ` aapl ` tickers, `Buy`/`buy`/`B`/`Bought` sides must import cleanly. Test in Task 6.
2. **Trade on a weekend/holiday** — adjusted close is taken from the last trading day on or before the trade date; a date before the ticker's first price is a row error, not a crash. Test in Task 7.
3. **Fully sold ticker** — disappears from current holdings and the solver universe, but its history still counts in portfolio returns. Tests in Tasks 7 and 10.
4. **One holding, or cap < 1/N** — solver returns a message (`{"error": ...}` with HTTP 200 payload field), not a 500. Test in Task 10.
5. **Yahoo unreachable / delisted ticker** — cached data is used if present; otherwise the API returns HTTP 503 with a readable `detail`, and the page shows it. Test in Task 11.

---

## File Structure

```
app/main.py                 create_app(store, market) + module-level `app`
app/api.py                  all API routes (APIRouter)
app/store.py                SQLite: entries, tags, targets
app/ingest.py               entry validation, CSV parse/preview/commit
app/engine/market.py        MarketData (yfinance + French + FX + meta + cache)
app/engine/metrics.py       return/risk metrics, ratios, concentration, turnover
app/engine/optimize.py      neg_sharpe, max_sharpe, gmvp, clean, rolling, frontier, two_fund
app/engine/factors.py       capm_beta, carhart
app/engine/risk.py          risk contribution, correlation, diversification read
app/engine/ledger.py        entries → units, cash, values, period returns, holdings table
app/engine/attribution.py   contribution by position, Brinson, look-through sectors
app/engine/profile.py       build_profile → My Portfolio payload
app/engine/solver.py        run_solver → Weights Solver payload
static/index.html, static/css/style.css
static/js/api.js, charts.js, trades.js, portfolio.js, solver.js, main.js
tests/fakes.py              FakeMarket
tests/test_*.py             one per module
examples/example_trades.csv
run.sh, requirements.txt, pytest.ini, README.md
```

Shared types (defined in `app/engine/ledger.py`, imported elsewhere):

```python
Kind = Literal["BUY", "SELL", "DEPOSIT", "WITHDRAW"]

@dataclass(frozen=True)
class Entry:
    date: datetime.date
    kind: Kind
    ticker: str | None = None      # None for DEPOSIT/WITHDRAW
    shares: float | None = None    # > 0 for BUY/SELL
    price: float | None = None     # local currency, > 0 for BUY/SELL
    amount: float | None = None    # USD, > 0 for DEPOSIT/WITHDRAW
    note: str = ""
    reason: str = ""
    thesis: str = ""
    id: int | None = None
```

---

### Task 1: Scaffold + metrics

**Files:**
- Create: `requirements.txt`, `pytest.ini` (`testpaths = tests`, `pythonpath = .`), `app/__init__.py`, `app/engine/__init__.py`, `app/engine/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces (all in `metrics.py`; `r` is a Series or DataFrame of simple period returns, `rf` a Series aligned on the same index, `k` periods/year):
  - `total_return(r)`, `ann_return(r, k)` = `(1+r).prod()**(k/len(r))-1`, `ann_mean(r, k)` = `r.mean()*k`, `ann_vol(r, k)`, `sharpe(r, rf, k)`, `max_drawdown(r)`
  - `beta(r: Series, bench: Series) -> float` = `cov/var` (sample, ddof=1 both)
  - `treynor(r, rf, bench, k) -> float` = `(ann_mean(r)-ann_mean(rf))/beta`
  - `tracking_error(r, bench, k)` = `(r-bench).std()*sqrt(k)`; `information_ratio(r, bench, k)` = `(ann_mean(r)-ann_mean(bench))/TE`
  - `performance_table(portfolios: DataFrame, rf: Series, k: int) -> DataFrame` columns `Total_Return, Ann_Volatility, Sharpe_Ratio, Max_Drawdown`
  - `concentration(weights: Series) -> dict` keys `hhi, effective_n, largest_ticker, largest_weight, top5, top10`
  - `turnover(targets: DataFrame, returns: DataFrame) -> Series` (index = targets.index[1:])

- [ ] **Step 1: Write failing tests** in `tests/test_metrics.py`:
  - `test_sharpe_matches_class_formula`: r=[0.01,0.02,-0.01,0.03], rf=0.001 each → `sharpe == ((r-rf).mean()/(r-rf).std())*sqrt(12)` (pytest.approx).
  - `test_max_drawdown`: r=[0.10,-0.20,0.05] → `-0.20`.
  - `test_total_and_ann_return`: r=[0.1,0.1] → total `0.21`; `ann_return(r,12)` = `1.21**6-1`.
  - `test_beta_of_benchmark_is_one` and `test_beta_of_2x_is_two`.
  - `test_tracking_error_zero_when_identical`; `test_information_ratio_sign` (r = bench+0.001 constant noise-free → TE≈0 handled: return `None` when TE == 0).
  - `test_concentration`: w=[0.5,0.3,0.2] → hhi 0.38, effective_n 1/0.38, largest "A"/0.5, top5 1.0.
  - `test_turnover_q14`: two assets, targets constant [0.5,0.5], returns month1 [0.1,0.0] → month-2 turnover `= |0.5-0.55/1.05| + |0.5-0.5/1.05|`.
  - `test_performance_table_columns`.
- [ ] **Step 2:** Run `pytest tests/test_metrics.py -v` → FAIL (module not found).
- [ ] **Step 3: Implement** `metrics.py`. Turnover algorithm:
  ```python
  t = targets.div(targets.sum(axis=1), axis=0)
  drift = t.shift(1) * (1 + returns.reindex(t.index).shift(1))
  drift = drift.div(drift.sum(axis=1), axis=0)
  return (t - drift).abs().sum(axis=1).iloc[1:]
  ```
  `requirements.txt`: `fastapi uvicorn[standard] pandas>=3 numpy scipy statsmodels yfinance pandas_datareader python-multipart pytest httpx` (unpinned names, then `pip freeze` is not committed).
- [ ] **Step 4:** `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pytest tests/test_metrics.py -v` → all PASS.
- [ ] **Step 5:** Commit `feat: scaffold project and metrics module`, push.

---

### Task 2: Optimizer

**Files:** Create `app/engine/optimize.py`; Test `tests/test_optimize.py`

**Interfaces:**
- Consumes: `metrics.sharpe` (not required; neg_sharpe may compute inline).
- Produces:
  - `neg_sharpe(w: np.ndarray, returns: DataFrame, rf: Series, k: int = 12) -> float`
  - `max_sharpe(returns, rf, cap: float = 1.0, allow_short: bool = False) -> pd.Series` (raw weights, index = tickers)
  - `gmvp(returns, cap: float = 1.0) -> pd.Series` (min `w'Σw`, bounds (0, cap))
  - `clean(w: pd.Series) -> pd.Series` = `w.clip(lower=0).round(2)`
  - `rolling(returns, rf, window: int, cap: float = 1.0) -> DataFrame` — row labeled by the window's **last** date, cleaned weights; caller applies `shift(1)`.
  - `frontier(returns, n_points: int = 30, cap: float = 1.0, k: int = 12) -> DataFrame` columns `ann_ret, ann_vol` (long-only, from GMVP return to max asset mean)
  - `two_fund(er_s, sd_s, er_b, sd_b, cov_sb, rf) -> dict` keys `max_sharpe_bond_w, min_var_bond_w` (BKM Eq. 6.10; min-var `= (sd_s² − cov)/(sd_s² + sd_b² − 2cov)`)
  - `check_cap(n: int, cap: float) -> None` raises `ValueError("cap must be at least 1/N = …")` if `cap < 1/n - 1e-9`

- [ ] **Step 1: Failing tests:**
  - `test_max_sharpe_matches_closed_form_with_shorts`: seeded random 4-asset monthly returns (120 rows), rf const 0.002; `max_sharpe(..., allow_short=True)` ≈ `Σ⁻¹(μ−rf)` normalized to sum 1 (atol 1e-3).
  - `test_bd_respects_cap_and_sums_to_one`: cap 0.3 → all `<= 0.3+1e-6`, sum ≈ 1.
  - `test_gmvp_two_assets_closed_form`: uncorrelated, sd 0.1 and 0.2 → w1 = 0.8.
  - `test_clean_rounds_and_clips`: `[-0.001, 0.334, 0.667]` → `[0.0, 0.33, 0.67]`.
  - `test_rolling_index_is_window_end`: 70 rows, window 60 → 11 rows, first index == returns.index[59].
  - `test_frontier_monotone_vol_above_gmvp`.
  - `test_two_fund_min_var`; `test_check_cap_raises`.
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3:** Implement. `allow_short=True` → `bounds=None`. Use SLSQP defaults (match class).
- [ ] **Step 4:** run → PASS.
- [ ] **Step 5:** Commit `feat: optimizer (max-Sharpe, GMVP, rolling, frontier, two-fund)`, push.

---

### Task 3: Factor regressions + risk decomposition

**Files:** Create `app/engine/factors.py`, `app/engine/risk.py`; Test `tests/test_factors.py`, `tests/test_risk.py`

**Interfaces:**
- `factors.capm_beta(excess: Series, mktrf: Series) -> float`
- `factors.carhart(excess: Series, fac: DataFrame) -> dict | None` — `fac` has `MKTRF, SMB, HML, UMD` (decimals); multiplies both by 100; returns keys `alpha, alpha_p, MKTRF, MKTRF_p, SMB, SMB_p, HML, HML_p, UMD, UMD_p, adj_r2, n`; `None` if fewer than 24 aligned rows.
- `risk.risk_contribution(w: Series, cov: DataFrame) -> Series` = `w*(cov@w)/(w@cov@w)`, sorted descending.
- `risk.correlation(returns: DataFrame) -> DataFrame`
- `risk.avg_correlation(corr: DataFrame) -> float` (mean of off-diagonal)
- `risk.diversification_read(avg: float) -> str` per Global Constraints.

- [ ] **Step 1: Failing tests:** carhart recovers known betas from synthetic `ex = 0.5 + 1.2*MKTRF + 0.3*SMB` (percent) within 0.05; carhart returns None with 23 rows; capm_beta equals `cov/var`; risk contributions sum to 1; equal-weight uncorrelated equal-vol → all equal; diversification_read(0.1/0.3/0.6) → Strong/Moderate/Weak.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement with `statsmodels.formula.api.ols`. **Step 4:** run → PASS.
- [ ] **Step 5:** Commit `feat: factor regressions and risk decomposition`, push.

---

### Task 4: Market data + FakeMarket

**Files:** Create `app/engine/market.py`, `tests/fakes.py`; Test `tests/test_market.py`

**Interfaces (both `MarketData` and `FakeMarket` implement these exactly):**
- `__init__(self, cache_dir: Path)` (FakeMarket: `__init__(self, prices: DataFrame | None = None, meta: dict | None = None, fail: bool = False)`)
- `daily_close_local(tickers: list[str], start: date, end: date) -> DataFrame` — adjusted close, local currency, business-day index, ffill limited to 5 days.
- `fx_to_usd(tickers, start, end) -> DataFrame` — same shape; 1.0 for USD tickers; `{CCY}USD=X` close otherwise.
- `daily_close_usd(tickers, start, end) -> DataFrame` = local × fx.
- `returns(tickers, start, end, freq: Literal["M","W"]) -> DataFrame` — from USD close, `resample('ME'|'W-FRI').last().pct_change()`, first row dropped.
- `factors(start, end, freq) -> DataFrame` columns `MKTRF, SMB, HML, UMD, RF, stand_in` (decimals, period-end index). Monthly: FF3 + `F-F_Momentum_Factor` via pandas_datareader; months after the last published French month filled with RF = `^IRX`/100/12 and MKTRF = VTI return − RF, SMB/HML/UMD = NaN, `stand_in=True`. Weekly: RF = `(1+RF_m)**(12/52)-1` forward-filled onto weeks, MKTRF = VTI weekly − RF, others NaN.
- `splits(ticker) -> Series` (date → ratio)
- `meta(ticker) -> dict` keys `name, quote_type, category, sector, market_cap, currency, country` — `sector` mapped to GICS names via `GICS_MAP` (spec Decision 5; Technology→Information Technology, Consumer Cyclical→Consumer Discretionary, Financial Services→Financials, Basic Materials→Materials, Healthcare→Health Care, Consumer Defensive→Consumer Staples; Industrials, Energy, Utilities, Real Estate, Communication Services unchanged); funds → `"ETF/Fund"`.
- `fund_sectors(ticker) -> dict[str, float]` (GICS-mapped keys, weights sum ≈ 1; `{}` when unavailable)
- `ticker_exists(ticker) -> bool`
- `refresh() -> None` (deletes cache files)
- Errors: raise `MarketDataError(str)` when network fails and no cache exists.

**Cache:** one CSV per (kind, ticker) under `cache_dir`, plus `meta.json`; re-download if file mtime is older than today's date. Price cache always downloads from 2000-01-01 so any later range is a slice.

- [ ] **Step 1: Failing tests** (no network: monkeypatch `yfinance.download`, `yf.Ticker`, and the French fetch function `_french_monthly`): returns monthly from a known daily series; HK ticker multiplied by FX; factors fills months after French data with `stand_in=True`; GICS mapping of "Consumer Cyclical"; cache hit avoids a second download call; download failure with empty cache → `MarketDataError`. Also `tests/test_fakes.py::test_fake_market_shapes` asserting FakeMarket returns the same columns/types.
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3:** Implement. If `import pandas_datareader` fails in the venv, implement `_french_monthly` by downloading the zip from `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip` and parsing the monthly block — same numbers. FakeMarket: seeded random-walk prices for any ticker asked (seed = hash of ticker), currency USD except `*.HK`, meta from a small dict, `fail=True` raises `MarketDataError` everywhere.
- [ ] **Step 4:** run → PASS.
- [ ] **Step 5:** Commit `feat: market data with cache, FX, factor stand-ins`, push.

---

### Task 5: Store

**Files:** Create `app/store.py`; Test `tests/test_store.py`

**Interfaces:**
- `Store(path: Path)` creates tables if absent:
  - `entries(id INTEGER PK, date TEXT, kind TEXT, ticker TEXT, shares REAL, price REAL, amount REAL, note TEXT, reason TEXT, thesis TEXT, created_at TEXT)`
  - `tags(ticker TEXT PK, asset_type TEXT, cap_bucket TEXT)`
  - `targets(bucket TEXT PK, weight REAL)` — buckets: Large Cap, Mid Cap, Small Cap, International, Emerging Markets, Bond, Cash
- Methods: `add(e: Entry) -> int`, `add_many(es: list[Entry]) -> list[int]` (one transaction), `list() -> list[Entry]` (date, id order), `get(id) -> Entry | None`, `update(id, e) -> None`, `delete(id) -> None`, `tags() -> dict[str, dict]`, `set_tag(ticker, asset_type, cap_bucket)`, `targets() -> dict[str, float]`, `set_targets(d: dict[str, float])` (replaces all).

- [ ] Steps 1–4: tests for round-trip add/list/update/delete, `add_many` rollback when one insert raises, tags/targets round-trip, file created at a tmp path. FAIL → implement with `sqlite3` → PASS.
- [ ] **Step 5:** Commit `feat: SQLite store`, push.

---

### Task 6: Ingest (validation + CSV)

**Files:** Create `app/ingest.py`; Test `tests/test_ingest.py`

**Interfaces:**
- `normalize_row(raw: dict[str, str]) -> Entry` raises `ValueError(msg)`: ticker `strip().upper()`; side map `{buy,b,bought}→BUY, {sell,s,sold}→SELL, deposit→DEPOSIT, withdraw|withdrawal→WITHDRAW` (case-insensitive); dates accept `YYYY-MM-DD`, `MM/DD/YYYY`, `M/D/YY`; numbers strip `$`, `,`, spaces.
- `validate(existing: list[Entry], new: list[Entry], exists: Callable[[str], bool], today: date) -> list[str | None]` — per new entry: future date; unknown ticker (each ticker checked once); BUY/SELL need shares>0, price>0; DEPOSIT/WITHDRAW need amount>0; SELL exceeding shares held — computed over `existing + new` **sorted by date**, comparing raw share sums (no splits; my call, splits are rare in a sell check and handled in ledger).
- `TEMPLATE_CSV: str` = `"date,ticker,side,shares,price,amount,note,reason,thesis\n2024-01-15,AAPL,BUY,10,185.50,,,,\n2024-01-02,,DEPOSIT,,,5000,,,\n"`
- `preview(csv_text: str, existing: list[Entry], exists, today) -> list[dict]` — each row `{row: int, entry: dict | None, error: str | None, duplicate: bool}`; duplicate = same date, kind, ticker, shares, price, amount as an existing entry.
- `commit(store: Store, rows: list[dict], import_duplicates: bool) -> int` — refuses (ValueError) if any row has an error; skips duplicates unless flag; uses `store.add_many`.

- [ ] **Step 1: Failing tests** including Review Focus 1: a CSV with `" aapl "`, `"$1,234.50"`, `"01/15/2024"`, `"Bought"` previews with no error; SELL listed above its BUY in the file but later in date passes; SELL exceeding holdings fails with message containing "only 10 shares held"; future date fails; duplicate flagged; commit all-or-nothing.
- [ ] Steps 2–4: FAIL → implement (`csv.DictReader`, headers lower-cased and stripped) → PASS.
- [ ] **Step 5:** Commit `feat: trade validation and CSV import`, push.

---

### Task 7: Ledger (positions, cash, returns, holdings)

**Files:** Create `app/engine/ledger.py` (also holds `Entry`, `Kind`); Test `tests/test_ledger.py`

**Interfaces:**
- `with_units(entries: list[Entry], close_local: DataFrame) -> list[tuple[Entry, float]]` — units = shares×price ÷ adjusted close on the last trading day ≤ entry date; raises `ValueError(f"No price for {t} on or before {d}")` if none.
- `daily_state(entries, close_local: DataFrame, fx: DataFrame) -> DataFrame` — business-day index from first entry to last price date; columns `value` (holdings USD + cash), `cash`, `flow` (deposits − withdrawals + implied deposits that day). Cash rules per spec "Additions → Trades page": BUY −shares×price×fx, SELL +…; if cash < 0 after a day's entries, implied deposit = shortfall. Cash earns 0 (my call).
- `period_returns(state: DataFrame, freq: Literal["M","W"]) -> Series` — `V = value.resample(...).last()`, `F = flow.resample(...).sum()`, `r_t = (V_t − F_t)/V_{t−1} − 1`; drop periods where `V_{t−1} == 0`.
- `current_holdings(entries, close_local, fx, splits: dict[str, Series]) -> DataFrame` index ticker, columns `shares, avg_cost_usd, last_price_usd, market_value, weight, unrealized_gain`; weight over holdings + cash (cash row labeled `CASH`); fully sold tickers excluded. Shares split-adjusted: each entry's shares × product of split ratios dated after it. Average-cost method; SELL reduces cost basis proportionally.
- `current_weights(holdings: DataFrame, include_cash: bool = False) -> Series`

- [ ] **Step 1: Failing tests:**
  - `test_buy_only_log_return_equals_price_return`: one BUY of 10 sh at 100 on month 1; prices 100 → 110 at month 2 end → month-2 return 0.10.
  - `test_deposit_is_not_return`: DEPOSIT 1000 mid-month with flat prices → return 0.
  - `test_split_does_not_change_value`: 2:1 split, adjusted prices already halved historically → no value jump; holdings show 20 shares.
  - `test_weekend_trade_uses_prior_friday` (Review Focus 2) and `test_trade_before_history_raises`.
  - `test_fully_sold_ticker_excluded_from_holdings_but_in_returns` (Review Focus 3).
  - `test_hk_ticker_converted_to_usd`.
- [ ] Steps 2–4: FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: ledger with cash, splits, TWR`, push.

---

### Task 8: Attribution

**Files:** Create `app/engine/attribution.py`; Test `tests/test_attribution.py`

**Interfaces:**
- `contribution(weights: Series, period_returns: Series) -> DataFrame` columns `weight, return, contribution`, plus `total` attr on the frame or returned tuple `(df, total)` — use the tuple.
- `bucket_of(ticker: str, tags: dict) -> Literal["Equity","Bonds","Cash"]` (asset_type Bond → Bonds; CASH → Cash; else Equity)
- `brinson(wp: dict, rp: dict, wb: dict, rb: dict) -> DataFrame` index Equity/Bonds/Cash, columns `wp, wb, rp, rb, allocation, selection, interaction, total`; formulas from spec (allocation uses `Rb_i − Rb_total`).
- `benchmark_weights(targets: dict[str, float]) -> dict` — Large/Mid/Small/International/Emerging Markets summed → Equity; Bond → Bonds; Cash → Cash; normalized to 1.
- `look_through(weights: Series, meta: dict[str, dict], fund_sectors: dict[str, dict]) -> Series` — stocks contribute to their sector; funds spread by their sector weights; bond funds excluded; funds without data → `"ETF/Fund (no look-through)"`; renormalized over included weight.

- [ ] Steps 1–4: tests that contributions sum to portfolio return; Brinson allocation+selection+interaction sums to `Rp − Rb`; benchmark_weights from a target dict; look_through of 50% stock (Energy) + 50% fund (60% IT/40% Financials) → Energy .5, IT .3, Fin .2. FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: return contribution, Brinson, look-through sectors`, push.

---

### Task 9: Profile orchestrator (My Portfolio payload)

**Files:** Create `app/engine/profile.py`; Test `tests/test_profile.py`

**Interfaces:**
- Consumes: Tasks 1, 3, 4, 7, 8.
- `build_profile(entries: list[Entry], market, tags: dict, targets: dict, freq: Literal["M","W"] = "M", start: date | None = None, today: date | None = None) -> dict` with keys:
  - `holdings` (records from `current_holdings`), `value_series` `[{date, value}]`, `cumulative` `{dates, portfolio, spy, mkt}`
  - `metrics` `{total_return, ann_return, ann_vol, sharpe, max_drawdown, beta, treynor, tracking_error, information_ratio}` — each `{value: float|None, reason: str|None}`
  - `benchmark` `{portfolio, spy, excess, start, end}`
  - `contribution`, `concentration`, `asset_class` (`{Equity, Bonds, Cash}` weights)
  - `risk_contribution` (records), `correlation` `{tickers, matrix, avg, read}`
  - `sectors` (simple sector weights) and `look_through` (Task 8)
  - `brinson` (records) or `{error: "Set target allocation to see attribution"}`
  - `carhart` dict or `{error: "Needs 24 monthly returns (have N)"}` — always monthly regardless of `freq`
  - `allocation` `[{bucket, target, actual}]`
  - `stand_in_periods` list of dates using RF/MKT stand-ins
  - Σ for risk contribution/correlation: trailing 60 monthly returns of current holdings (shorter if unavailable; `notes` list says so).
- Empty entries → `{"empty": True}`.

- [ ] Steps 1–4: with FakeMarket and a 3-year example log: all keys present; JSON-serializable (`json.dumps` with no NaN — convert NaN→None); short log (4 months) gives `sharpe.value is None` with a reason; `freq="W"` uses k=52. FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: portfolio profile orchestrator`, push.

---

### Task 10: Solver orchestrator

**Files:** Create `app/engine/solver.py`; Test `tests/test_solver.py`

**Interfaces:**
- `run_solver(returns: DataFrame, factors: DataFrame, spy: Series, current: Series, sectors: dict[str, str], cap: float | None = None, window: int = 60, bond_tickers: list[str] = []) -> dict` (`returns` monthly, holdings only).
  - Errors as payload: fewer than 2 tickers → `{"error": "Need at least 2 holdings to optimize"}`; `check_cap` failure → `{"error": "<message>"}` (Review Focus 4).
  - Default cap `max(0.25, 1.5/N)`.
  - Common history = `returns.dropna()`; train = first half, test = second half; `w_eff = min(window, len(train))`; if `w_eff < 36` → ROLL omitted with a note.
  - Strategies on the test period: YOURS (current, fixed), NOBD, BD, GMVP (all trained on train, cleaned), ROLL_NOBD/ROLL_BD (rolling over full history, `shift(1)`, sliced to test), EW, MKT (`MKTRF+RF`).
  - Returns keys: `weights` (ticker × strategy, ROLL = time-average), `today` (NOBD/BD/GMVP trained on the last `w_eff` months), `cumulative`, `performance` (with `sample: "out-of-sample"` label per row), `sector_weights`, `turnover` (mean monthly per strategy), `carhart` (per strategy, None if < 24), `assets` (`ann_mean, ann_vol, beta_spy` per ticker), `frontier` + `points` (NOBD, GMVP, YOURS, EW, each asset) + `cal` (rf→NOBD line, extended 1.5×), `two_fund` (only if `bond_tickers` non-empty), `train_period`, `test_period`, `notes`, `disclaimer` (verbatim string).
- A ticker no longer held is never in `returns` (caller passes current holdings only) — test asserts the solver universe equals `current.index`.

- [ ] Steps 1–4: tests with FakeMarket returns for 4 tickers over 10 years: all strategy columns present; BD weights ≤ cap; YOURS performance equals `metrics.performance_table` of `test.dot(current)`; 1 ticker → error payload; cap 0.1 with 4 tickers → error payload; 5-year history → ROLL window shrinks to 30 → ROLL omitted with note. FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: weights solver orchestrator`, push.

---

### Task 11: API

**Files:** Create `app/main.py`, `app/api.py`; Test `tests/test_api.py`

**Interfaces:**
- `create_app(store: Store, market) -> FastAPI`; module-level `app = create_app(Store(DATA/"trades.db"), MarketData(DATA/"cache"))` where `DATA = Path(os.environ.get("PT_DATA_DIR", "data"))`. Static mounted at `/` (html=True) after API routes.
- Routes (JSON; entries serialized with ISO dates):
  - `GET /api/entries` · `POST /api/entries` · `PUT /api/entries/{id}` · `DELETE /api/entries/{id}` — POST/PUT run `ingest.validate`; 422 with `detail` on error.
  - `GET /api/template.csv` (text/csv, attachment)
  - `POST /api/import/preview` (multipart file) → preview rows · `POST /api/import/commit` body `{rows, import_duplicates}`
  - `GET /api/holdings` · `GET /api/tags` · `PUT /api/tags/{ticker}` · `GET /api/targets` · `PUT /api/targets`
  - `GET /api/profile?freq=M|W&start=YYYY-MM-DD`
  - `GET /api/solver?years=10&cap=0.25&window=60`
  - `POST /api/refresh`
  - `MarketDataError` → 503 with `detail` (exception handler).
- Default tags on first sight of a ticker: from `market.meta` per spec bucket rules, saved via `store.set_tag`.

- [ ] Steps 1–4: `TestClient(create_app(Store(tmp), FakeMarket()))`: add BUY → `/api/holdings` lists it; invalid SELL → 422; import preview + commit; `/api/profile` and `/api/solver` return 200 with expected keys; `FakeMarket(fail=True)` → 503 with readable detail (Review Focus 5). FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: FastAPI routes`, push.

---

### Task 12: Frontend shell + Trades page

**Files:** Create `static/index.html`, `static/css/style.css`, `static/js/api.js`, `static/js/charts.js`, `static/js/main.js`, `static/js/trades.js`

**Interfaces:**
- `api.js`: `get(path)`, `send(method, path, body)`, `upload(path, file)` — throw `Error(detail)` on non-2xx.
- `charts.js`: `lineChart(canvas, {labels, series:{name:values}})`, `barChart(canvas, …, {horizontal})`, `donut(canvas, labels, values)`, `scatter(canvas, datasets)`, `heatTable(el, labels, matrix)` (HTML table, diverging color −1 blue → 0 white → +1 red); each destroys any previous chart on that canvas.
- `main.js`: hash router `#trades` (default) `#portfolio` `#solver`; global error banner showing API `detail`; a "Refresh data" button in the nav calling `POST /api/refresh` then reloading the current page.
- Trades page: entry form (kind toggles ticker/shares/price vs amount; currency hint when ticker has a `.` suffix; reason/thesis fields), entries table with edit/delete, CSV import (template download link, file picker → preview table with per-row errors and duplicate checkboxes → "Import N trades"), holdings table with editable tag dropdowns, target-allocation form with a running total that must equal 100%.
- Style: clean finance-dashboard look — white cards on light grey, one accent color, tabular numbers (`font-variant-numeric: tabular-nums`), percentages to 2 dp, money with thousands separators.

- [ ] **Step 1:** Start with `PT_DATA_DIR=/tmp/pt-demo .venv/bin/uvicorn app.main:app --port 8000`, import `examples/example_trades.csv` (create it now: ~15 made-up trades in 5 well-known US tickers + 1 deposit, 2019–2025).
- [ ] **Step 2:** Verify in the browser: add, edit, delete a trade; invalid sell shows the error; CSV preview flags a duplicate; holdings show tags; targets reject a total ≠ 100%. No console errors.
- [ ] **Step 3:** Commit `feat: frontend shell and trades page`, push.

---

### Task 13: My Portfolio page

**Files:** Create `static/js/portfolio.js`

- Sections in order: KPI tiles (`metrics`, each showing value or its `reason`); frequency toggle (M/W) and start-date picker; value + cumulative vs SPY/MKT line chart; benchmark comparison card; current weights donut + asset-class split; contribution table; concentration card; risk contribution bar (horizontal, sorted); correlation heat table + avg + read; sector bar (simple vs look-through toggle); target vs actual allocation bars; Brinson table; Carhart table; footnote listing `stand_in_periods`.
- [ ] **Step 1:** Load with example data; verify every section renders, M↔W toggle changes Sharpe, empty states show reasons when start date is set to 3 months ago. No console errors.
- [ ] **Step 2:** Commit `feat: my portfolio page`, push.

---

### Task 14: Weights Solver page

**Files:** Create `static/js/solver.js`

- Controls: years (5/10/15/20), cap slider (min = 1/N, shows current value), window (36–120). Disclaimer banner (verbatim). Train/test period labels. Weights table (strategies as columns, YOURS first) + "today's weights" table; cumulative chart; performance table (labels in/out-of-sample); efficient frontier scatter with CAL line and labeled points; per-asset table; sector weights bar; turnover table; Carhart table; two-fund card if present; `notes` list. Error payload → message card instead of charts.
- [ ] **Step 1:** Verify with example data: moving the cap re-solves; cap below 1/N is impossible via slider; with only one holding the page shows "Need at least 2 holdings to optimize". No console errors.
- [ ] **Step 2:** Commit `feat: weights solver page`, push.

---

### Task 15: Launcher, README, public-repo check

**Files:** Create `run.sh`, `README.md`

- `run.sh` (chmod +x): create `.venv` and install requirements if missing; `mkdir -p data`; start `uvicorn app.main:app --host 127.0.0.1 --port 8000`; `open http://127.0.0.1:8000` after the port answers.
- README: what it is; setup and `./run.sh`; how to import trades (template + example); methods summary (Final Project strategies, FINA4219 analytics) crediting FINA4335 and FINA4219; data privacy note (trades live only in `data/`); disclaimer.
- [ ] **Step 1:** Fresh clone into `/tmp/pt-clone`, run `./run.sh` → site opens; `.venv/bin/pytest` → all pass.
- [ ] **Step 2:** `git ls-files | grep -E '^data/|\.db$'` → no output. `git status --ignored` shows `data/` ignored.
- [ ] **Step 3:** Commit `docs: README and launcher`, push.
