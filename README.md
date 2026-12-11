# Portfolio Tracker

A local, single-user portfolio tracker and weights solver. Log your trades, see how your portfolio is doing and how it is built, and experiment with the portfolio-optimization strategies from class on your own holdings. It runs entirely on your machine (FastAPI + a static, build-free frontend).

## Screens

- **Trades** – add, edit and delete trades and cash deposits/withdrawals; import a CSV with a preview before committing; download the CSV template.
- **My Portfolio** – current holdings, performance and risk statistics, concentration, risk contribution, correlation and diversification read, attribution against a target allocation, ETF look-through, and tags/target allocation settings.
- **Weights Solver** – runs the course strategies on your holdings with a train/test split and compares in-sample and out-of-sample results, plus the efficient frontier and capital allocation line.

## Quick start

```bash
git clone https://github.com/cassieyue/portfolio-tracker.git
cd portfolio-tracker
./run.sh
```

`run.sh` creates `.venv`, installs `requirements.txt` (Python 3.11+), starts the server on `127.0.0.1:8000` and opens <http://127.0.0.1:8000>. Set `PORT=<n>` to change the port or `PT_NO_OPEN=1` to skip opening the browser.

## Importing trades

On the Trades page use **Download template** (or fetch `/api/template.csv`). Columns:

`date, ticker, side, shares, price, amount, note, reason, thesis`

- `side` is BUY, SELL, DEPOSIT or WITHDRAW. BUY/SELL use `shares` and `price`; DEPOSIT/WITHDRAW use `amount` (no ticker).
- Dates: `YYYY-MM-DD`, `MM/DD/YYYY`, `M/D/YYYY` or `M/D/YY`. `note`, `reason`, `thesis` are optional.
- `examples/example_trades.csv` is a made-up file you can import to try the app.
- Re-importing rows that already exist is flagged as duplicates in the preview.
- Foreign tickers are priced in their local currency and converted to USD via FX rates.
- London tickers (`.L`): enter the price in pence (GBp), as Yahoo quotes it — e.g. 2,450 for £24.50.

## Methods

**Final Project strategies** (Northeastern FINA4335 Computational Methods): NOBD (max-Sharpe, long-only, no per-asset cap), BD (max-Sharpe with a per-asset cap), GMVP (minimum variance), rolling-window max-Sharpe (ROLL_NOBD, ROLL_BD), EW (equal weight) and YOURS (your actual portfolio), fit on a training window and evaluated on a held-out test window. Statistics follow the class formulas: Sharpe ratio `(mean excess / std) * sqrt(k)`, annualized volatility `std * sqrt(k)`, total return `(1+r).prod() - 1`, max drawdown `(v / v.cummax() - 1).min()`, turnover, and Carhart four-factor regression (MKT-RF, SMB, HML, UMD). `k` is 12 for monthly and 52 for weekly data. Optimization uses `scipy.optimize.minimize` on the negative Sharpe ratio with a fully-invested constraint. MKT is the market benchmark (Fama-French market return), shown for comparison and not optimized.

**Portfolio analytics** (Northeastern FINA4219): concentration, risk contribution, correlation and diversification read, Brinson attribution against a target allocation, ETF look-through, efficient frontier with capital allocation line, and a two-fund split.

Statistics that need more history than you have return an empty state with a reason instead of an error.

## Data sources

Prices and fundamentals come from Yahoo Finance via `yfinance`; factor and risk-free data from the Kenneth French Data Library. Where French data is not yet published for recent months, `^IRX` (risk-free) and `VTI` (market) stand in.

## Privacy

Your trades and cached market data live only in `data/`, which is gitignored (as are `*.db` files). The server binds to `127.0.0.1` only and rejects requests whose `Host` header is not `127.0.0.1` or `localhost`, refuses changes that come from other websites, and only runs scripts it serves itself (Chart.js 4.6.3 is included in `static/vendor/`). Outbound requests:

- **Yahoo Finance** (via `yfinance`): the ticker symbols you trade, FX symbols such as `GBPUSD=X`, and the benchmark/stand-in symbols (`SPY`, `AGG`, `VTI`, `^IRX`) — for prices, splits and metadata.
- **Kenneth French Data Library**: a download of the published factor files (nothing about you is sent).

No portfolio data — shares, prices, amounts, notes or values — is sent anywhere. Never commit real trades to a public repo.

## Running tests

```bash
.venv/bin/pytest
```

Tests do not use the network.

## Disclaimer

Historical optimization for learning purposes — not investment advice. Past optimal weights are not predictions. Not investment advice.
