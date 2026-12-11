# Portfolio Tracker & Weights Solver — Design

_Date: 2026-12-11 · Status: draft, awaiting approval_

## Intent

Cassia wants a local website to track her own real stock portfolio. She logs trades; the site shows her portfolio's risk/return profile and compares her actual weights to optimized weights, using the same methods from FINA4335 (Computational Methods) — specifically the Final Project (`project/Final_Project.ipynb`): max-Sharpe optimization with and without a per-stock cap, rolling 60-month re-optimization, equal weight, market benchmark, performance table, sector weights, turnover, and Carhart 4-factor regressions.

She does not want to write the code herself. She wants a working tool she opens on her Mac, with the numbers matching what her class notebooks would produce.

## Goals

1. Enter, view, edit and delete trades (date, ticker, buy/sell, shares, price per share, optional note).
2. Derive current holdings and portfolio history from the trade log.
3. Show her portfolio's risk/return profile.
4. Run the weights solver on the tickers she holds and compare strategies side by side.
5. One command (or double-click launcher) starts the site and opens it in the browser.
6. Code lives in a GitHub repo; her trade data never does.

## Non-goals (v1)

- Hosting online, logins, multiple users, phone access.
- Brokerage connections or importing statements/screenshots.
- Dividends as separate cash events (adjusted prices already include them — see below), taxes, fees, options, shorts, crypto.
- Placing trades or producing buy/sell instructions.

## Anti-goals (failure even if it "works")

- Numbers that disagree with the class methods (e.g. a Sharpe ratio computed differently than `excess.mean()/excess.std()*sqrt(12)`).
- Her trades or her real portfolio's charts ending up on GitHub.
- Presenting optimized weights as advice. The solver page carries a plain note: "Historical optimization for learning purposes — not investment advice. Past optimal weights are not predictions."
- In-sample results passed off as performance: optimizer results must be labeled in-sample vs out-of-sample.

## Constraints

- Runs locally on macOS, Python 3.11+ (machine has 3.14). Single-user.
- Free data only: `yfinance` (adjusted close, `auto_adjust=True`) and Ken French data library via `pandas_datareader` (FF3 + momentum, monthly).
- Monthly frequency for all risk/return and optimization math, matching the class (`resample('ME').last().pct_change()`).
- Repo: GitHub account `cassieyue`, repo `portfolio-tracker`, **public** (Cassia's choice — doubles as a portfolio piece). Because it's public, no real trade data, cached prices of her holdings, or screenshots of her real portfolio may ever be committed.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Streamlit app | Least code, math reused directly; generic "app" look, page reruns on every click. |
| **B (chosen)** | **FastAPI backend + custom HTML/JS frontend** | Full control of look and feel, a "real" website; ~2–3× the code of A, charts in JavaScript. |
| C | Pure browser JS | Rejected: browser can't fetch Yahoo/French data (CORS), and the optimizer/regressions would have to be rewritten — no longer her class methods. |

Cassia picked **B**.

## Design

### Architecture

One Python process. FastAPI serves both the JSON API and the static frontend, so there is a single start command (`./run.sh` → `uvicorn app.main:app` on `127.0.0.1:8000`, then opens the browser). Binding to 127.0.0.1 only, so nothing is reachable from the network.

```
portfolio-tracker/
  app/
    main.py          FastAPI app, routes, serves static/
    db.py            SQLite access (trades table)
    engine/
      data.py        price + Fama-French download, on-disk cache
      holdings.py    trades → positions over time, portfolio value, monthly TWR
      optimize.py    neg_SR, max-Sharpe (NOBD / BD cap), rolling, EW
      metrics.py     total return, ann. vol, Sharpe, max drawdown, turnover
      factors.py     CAPM beta, Carhart 4-factor regression
  static/            index.html, css, js (vanilla JS + Chart.js via CDN, no build step)
  tests/             pytest for engine/
  data/              (gitignored) trades.db, cache/
  run.sh
  requirements.txt
  README.md
```

**My calls (builder may revisit):** vanilla JS + Chart.js rather than React — no Node toolchain to install or maintain for a non-coder owner. SQLite rather than CSV so edits/deletes are safe.

### Data model

`trades(id, date, ticker, side['BUY'|'SELL'], shares>0, price>0, note, created_at)`.

Validation on entry: ticker must resolve in yfinance (checked once, on save); a SELL may not exceed shares held as of that date; date not in the future.

Sector for each ticker from `yfinance` `.info['sector']`, cached; ETFs/funds with no sector are labeled "ETF/Fund".

### Pages

**1. Trades** — form to add a trade; table of all trades with edit/delete; current holdings summary (ticker, shares, avg cost, last price, market value, weight, unrealized gain).

**2. My Portfolio (risk/return profile)**
- Value over time chart, cumulative return vs market (MKT = Mkt-RF + RF).
- Metrics: total return, annualized return, annualized volatility, Sharpe, max drawdown, CAPM beta.
- Current weights donut + sector weights bar.
- Carhart 4-factor table for her portfolio (alpha, betas, p-values, adj R²), shown only once there are ≥ 24 monthly returns; otherwise a message saying why.

**3. Weights Solver** — universe = tickers she currently holds (≥ 2 required).
- Controls: history length (default 10 years), BD cap (default `max(0.25, 1.5/N)`; must be ≥ 1/N or the problem is infeasible — UI enforces), rolling window (default 60 months).
- Strategies, as in the Final Project:
  - **YOURS** — her current weights, held fixed (rebalanced monthly), so it's comparable.
  - **NOBD** — max Sharpe, bounds (0, 1).
  - **BD** — max Sharpe, bounds (0, cap).
  - **ROLL_NOBD / ROLL_BD** — re-optimized each month on trailing window, applied next month (`shift(1)`).
  - **EW** — 1/N.
  - **MKT** — benchmark.
- Train/test split like the Final Project: NOBD/BD trained on the first half of the history, evaluated on the second half (out-of-sample). ROLL strategies are inherently out-of-sample. Labels say which.
- Outputs: weights table (all strategies) + "today's" NOBD/BD weights trained on the most recent window; cumulative return chart; performance table (Total_Return, Ann_Volatility, Sharpe_Ratio, Max_Drawdown); sector weights bar chart; turnover table; Carhart table per strategy.

### Math (must match class)

- Monthly simple returns from adjusted close.
- Sharpe: `(excess.mean()/excess.std()) * sqrt(12)`, excess over FF `RF`.
- Optimizer: `scipy.optimize.minimize(neg_SR, x0=1/N, bounds, constraints={'type':'eq','fun': w.sum()-1})` (SLSQP default). Weights rounded to 2 decimals for display only.
- Max drawdown: `(value/value.cummax()-1).min()`.
- Turnover: sum of |target − previous drifted weights|, initial purchase excluded, as in Final Project Q14.
- Carhart: `smf.ols('ex ~ MKTRF + SMB + HML + UMD')` with returns in percent.
- **Her actual portfolio's return** is time-weighted monthly: holdings valued at month-end adjusted prices, with that month's net trade cash treated as an external flow (`r = (V_end − flow) / V_start − 1`, flows assumed at month-end; my call, simple and consistent with monthly data). Because adjusted prices are used, dividends show up as return rather than cash.
- Tickers with shorter history than the chosen window: the common window is shortened to the shortest-history ticker, and the UI says so.

### Data caching

Prices and French factors cached to `data/cache/` (parquet or CSV) with a daily refresh; a "Refresh data" button forces it. The site works offline on cached data.

### Repo hygiene

- `.gitignore` in the first commit: `data/`, `*.db`, `.venv/`, `__pycache__/`.
- `README.md`: what it is, setup (`python3 -m venv .venv && pip install -r requirements.txt`), `./run.sh`, methods summary with credit to the course.
- Public GitHub repo, pushed after each commit (her standing preference).
- `data/example_trades.csv`-style sample lives outside `data/` (e.g. `examples/example_trades.csv`) with made-up trades, so anyone cloning it can import and try the site.
- README screenshots, if any, are taken with the example trades loaded, never her real ones.
- Before the first push, verify with `git ls-files` that nothing under `data/` and no `*.db` is tracked.

### Testing

- Engine unit tests (pytest) on synthetic data: metrics vs hand-computed values; with shorts allowed, `sco.minimize` tangency matches closed-form `Σ⁻¹μ` normalized; BD weights respect cap and sum to 1; TWR is correct across a mid-month buy; SELL validation.
- One smoke test of the API (add trade → holdings → solver endpoint returns all strategies) with data fetch mocked.
- Manual check in the browser before calling it done.

## Decisions from builder review (my calls unless noted)

1. **Weight rounding follows the notebook, not display-only.** NOBD/BD/ROLL weights are clipped and rounded to 2 decimals *before* computing portfolio returns, Sharpe and Carhart, exactly as Final Project Q6/Q8/Q11; turnover rescales rounded targets to sum to 1 (Q14). Matching class numbers wins. (Supersedes "display only" above.)
2. **Splits/dividends:** each trade is stored as entered (real shares, real price) and additionally converted internally to *adjusted units* = (shares × price) ÷ adjusted close on the trade date. All valuation and return math uses adjusted units × adjusted close, so splits and dividends are handled consistently. The holdings table shows real share counts (sum of entered shares, split-adjusted via yfinance `.splits`) and her own average cost.
3. **Ken French lag (1–2 months):** factor regressions (CAPM beta, Carhart) end at the last published French month. Performance metrics and charts run to the latest month-end, filling missing RF with the 13-week T-bill (`^IRX`/100/12) and missing MKT with VTI's return; the UI notes which months use stand-ins.
4. **Short shared history:** the test period is the second half of the common history; the rolling window shrinks to fit (`min(60, first half)`), with a floor of 36 months — below that, ROLL strategies are hidden with a message. All strategies (incl. YOURS, EW, MKT) are measured on the same test period so the table compares like with like.
5. **Sector names:** Yahoo sectors are mapped to the 11 GICS names used in class via a small fixed table (e.g. Technology→Information Technology, Consumer Cyclical→Consumer Discretionary, Financial Services→Financials, Basic Materials→Materials, Healthcare→Health Care, Consumer Defensive→Consumer Staples, Communication Services→Communication Services). Unmapped/ETFs → "ETF/Fund".
6. **Empty states:** every metric on My Portfolio has a "not enough data yet" state (e.g. Sharpe/vol need ≥ 6 monthly returns, beta ≥ 12, Carhart ≥ 24). The Weights Solver does not depend on her trade history — it uses the tickers' full price history — so it is useful from day one.

7. **Backfill (Cassia's answer: she'll enter past trades).** The Trades page gets a CSV upload: columns `date,ticker,side,shares,price[,note]`. Upload flow: parse → validate every row (same rules as the form, SELLs checked in date order) → preview table with per-row errors → "Import N trades" commits all-or-nothing. A downloadable template CSV is provided. Duplicate detection: a row identical to an existing trade (same date, ticker, side, shares, price) is flagged in the preview and skipped unless she ticks "import anyway".

## Left to the builder

API route shapes, exact page styling (clean, readable, finance-dashboard feel), chart details, error message wording, cache file format, how the launcher is packaged.
