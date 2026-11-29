# Stock Analytics Platform

- **Live Production Dashboard:** [https://stock-analytics-platform-one.vercel.app/ui/](https://stock-analytics-platform-one.vercel.app/ui/)
- **Deployment Platform:** Vercel (Hobby / Free Tier)

A stock market analytics application combining a FastAPI REST backend, a local SQLite historical data caching and validation pipeline, a financial and technical analytics engine, transaction-based portfolio analysis, and an interactive Plotly.js visualization dashboard.

## Why I Built This

I started this project to learn backend engineering beyond small practice CRUD APIs by working with real-world financial market data. What began as a simple script to download historical prices from Yahoo Finance evolved step by step through several engineering milestones:

1. **Core API & Technical Indicators:** Exposing historical data over FastAPI and computing returns, moving averages, RSI, MACD, and Bollinger Bands with plain-language interpretations.
2. **Comparison & Portfolio Workflows:** Adding time-period comparisons, multi-stock comparisons, and transaction-level portfolio valuation and return attribution.
3. **Data Engineering & Persistence:** Introducing strict OHLCV data validation, a SQLite repository with date-range coverage tracking, selective missing-gap fetching, TTL freshness checks with stale-cache fallback, and atomic CSV exports.
4. **Quantitative Risk Metrics:** Expanding the analytics layer with Compound Annual Growth Rate (CAGR), annualized volatility, Sharpe ratio, Sortino ratio, and Calmar ratio.
5. **Interactive Visualization Dashboard & Cloud Deployment:** Upgrading the frontend into a dark-theme single-stock analytics dashboard with six synchronized Plotly.js chart panels and deploying the application to Vercel.

---

## Live Deployment & Serverless Notes

The application is deployed and publicly accessible on **Vercel (Hobby / Free Tier)**:

- **Interactive Dashboard (`/ui/`):** [https://stock-analytics-platform-one.vercel.app/ui/](https://stock-analytics-platform-one.vercel.app/ui/)
- **Root Endpoint (`/`):** Redirects automatically to `/ui/`
- **Health Check (`/health`):** Returns `{"status": "ok"}`

### Serverless Storage Considerations

In local development or on a persistent VM, the SQLite database (`data/market_data.db`) and exported CSV files (`data/<SYMBOL>.csv`) persist on disk across restarts. On Vercel Hobby's serverless runtime, the filesystem is ephemeral across cold starts and read-only outside `/tmp` (configurable via `MARKET_DATA_DB_PATH` and `CSV_EXPORT_DIR`). In production on Vercel, SQLite acts as an opportunistic, reconstructible cache within warm function instances, and any uncached date ranges are transparently fetched and validated from Yahoo Finance on demand.

---

## Data Architecture & Engineering Workflow

All market data requests—whether triggered by predefined period presets or custom start/end dates—flow through a unified retrieval and persistence pipeline in `app/services/stock_service.py`, `app/services/data_validator.py`, and `app/services/market_data_repository.py`.

```text
Client / Dashboard Request
        │
        ▼
Symbol & Date/Period Validation (stock_service.py)
        │  Clamps end date to last completed UTC calendar day
        ▼
SQLite Coverage & Freshness Check (market_data_repository.py)
        ├── Fully covered & fresh ─────────────────────────┐
        │                                                  │
        ├── Missing date intervals (get_missing_ranges)    │
        │   or expired recent-edge TTL                     │
        ▼                                                  │
Selective Fetch from Yahoo Finance (yfinance)              │
        │  Coalesces fragmented gaps when > 3 intervals    │
        ▼                                                  │
OHLCV Validation & Normalization (data_validator.py)       │
        │  Schema, types, date normalization, OHLC bounds  │
        ▼                                                  │
Atomic SQLite Upsert & Interval Merge                      │
        │  Updates daily_prices, ingestion_metadata,       │
        │  and merges contiguous cached_ranges             │
        ▼                                                  │
Atomic Full-History CSV Export (& Optional S3 Upload)      │
        │                                                  │
        ▼◄─────────────────────────────────────────────────┘
Canonical OHLCV DataFrame → Analytics Service / API Response
```

### Key Pipeline Components

- **Unified Period and Date-Range Resolution:** Supports custom `start` and `end` dates (`YYYY-MM-DD`) as well as 10 predefined periods (`1d`, `5d`, `1mo`, `3mo`, `6mo`, `1y`, `2y`, `5y`, `10y`, `max`). Calendar periods (`1mo`–`10y`) translate into date ranges anchored to the last completed UTC calendar day (`_last_completed_date()`) so incomplete intraday bars are never persisted as final daily closes.
- **OHLCV Validation & Normalization (`data_validator.py`):** Raw provider DataFrames pass through `validate_and_normalize_stock_data` before reaching storage or analytics:
  - Enforces required columns (`Open`, `High`, `Low`, `Close`, `Volume`) and defaults optional corporate-action columns (`Dividends`, `Stock Splits`) to `0.0`.
  - Normalizes timestamps to timezone-naive midnight calendar dates (`Date` index), rejecting numeric strings or unparseable dates.
  - Rejects boolean values, `NaN`/`inf`, non-positive prices (`<= 0`), negative or fractional volumes, and volumes exceeding 64-bit signed integer limits.
  - Enforces OHLC price-envelope invariants (`Low <= Open, Close <= High`): tiny floating-point discrepancies within `1e-6` are minimally clamped, while rows violating the envelope beyond tolerance are dropped and logged.
  - Performs a stable chronological sort and deduplicates repeated dates, keeping the latest record.
- **SQLite Persistence & Coverage Tracking (`market_data_repository.py`):** Uses SQLite (with WAL mode enabled) across three tables:
  - `daily_prices`: Canonical daily OHLCV rows keyed by `(symbol, trade_date)`.
  - `ingestion_metadata`: Per-symbol tracking of `min_date`, `max_date`, `row_count`, `has_full_history`, `last_synced_at`, and `last_refreshed_at`.
  - `cached_ranges`: Contiguous covered date intervals `(symbol, start_date, end_date)`. When new spans are inserted, overlapping or adjacent intervals are automatically merged.
- **Selective Gap Fetching:** When a requested `[start, end]` range is only partially cached, `get_missing_ranges` computes the exact uncovered sub-intervals and fetches only those missing dates from `yfinance`. If a range contains more than `MAX_SELECTIVE_GAPS` (`3`) separate gaps, the service coalesces them into a single bounding fetch to avoid excessive upstream round-trips.
  - Short bar-count presets (`1d`, `5d`) check whether covered cache data within a lookback window already contains the required number of trading bars before calling the provider.
  - `max` history requests record `has_full_history = 1` on initial ingestion and subsequently reuse the date-range pipeline from `min_date` to `last_completed`.
- **Freshness TTL & Stale-Cache Fallback:** When a query is fully covered up to the latest completed calendar day, the service checks `last_refreshed_at` against `CACHE_FRESHNESS_TTL_SECONDS` (default `3600` seconds / 1 hour). If the cache is stale, it refreshes the recent edge; if the upstream provider call fails, it logs a warning and falls back to serving the cached data rather than failing the request.
- **Atomic CSV Export & Optional S3 Sync:** Whenever new rows are persisted, the symbol's full cached history is written to a temporary file in `CSV_EXPORT_DIR` (default `data/`), flushed with `os.fsync`, and atomically swapped into `<SYMBOL>.csv` via `os.replace`. If `S3_SYNC_ENABLED=true` and `AWS_BUCKET_NAME` is set, the file is uploaded to Amazon S3 (`data/<SYMBOL>.csv`) using `boto3`.

---

## Analytics Capabilities

Implemented in `app/services/analytics_service.py`, the analytics layer computes summary statistics, risk-adjusted performance metrics, and technical indicators without mutating input DataFrames. Undefined or statistically invalid metrics (such as zero-variance denominators or insufficient sample sizes) safely return `null` (`None`) rather than `NaN` or `Infinity`.

### Price, Volume & Trading-Day Breadth

- **Price & Volume Summary:** `latest_price`, `highest_price`, `lowest_price`, `average_close`, and `highest_volume`.
- **Returns:** Daily percentage returns (`Daily Return`), `total_return_percent` (first to last valid close), and `average_daily_return`.
- **Market Breadth:** Counts of advancing (`up_days`), declining (`down_days`), and flat (`unchanged_days`) sessions, along with their percentage shares (`up_day_percent`, `down_day_percent`, `unchanged_day_percent`).

### Risk & Risk-Adjusted Performance Metrics

- **Daily & Annualized Volatility:**
  - `volatility`: Sample standard deviation (`ddof=1`) of daily percentage returns (requires at least 2 valid daily returns).
  - `annualized_volatility`: Daily sample standard deviation scaled by `sqrt(252)` trading days per year.
- **Compound Annual Growth Rate (`annualized_return_percent` / CAGR):**
  - Computed from the first and last valid positive closing prices over actual elapsed calendar days using `365.25` days per year:
    ```text
    CAGR = (end_price / start_price) ^ (365.25 / elapsed_calendar_days) - 1
    ```
  - Enforces a minimum span of **30 calendar days**; shorter windows return `null` to prevent extreme annualized extrapolations from a few days of trading.
- **Maximum Drawdown (`max_drawdown`):**
  - Worst peak-to-trough percentage decline measured from the running cumulative maximum close.
- **Sharpe Ratio (`sharpe_ratio`):**
  - Annualized excess return divided by the sample standard deviation (`ddof=1`) of daily excess returns, scaled by `sqrt(252)`. Converts the annual `risk_free_rate` (default `0.0`) geometrically to a daily rate: `(1 + risk_free_rate) ^ (1 / 252) - 1`.
- **Sortino Ratio (`sortino_ratio`):**
  - Annualized mean daily excess return divided by target downside deviation across all valid daily return observations (`sqrt(mean(min(0, daily_excess_return)^2))`), scaled by `sqrt(252)`. Returns `null` when there is zero downside deviation.
- **Calmar Ratio (`calmar_ratio`):**
  - Computed from unrounded decimal CAGR divided by the absolute unrounded decimal maximum drawdown (`CAGR / |Max Drawdown|`). Returns `null` if CAGR is unavailable (`< 30` calendar days) or drawdown is zero.

### Technical Indicators & Automated Interpretations

`enrich_with_technical_indicators` adds indicator series to the historical records returned by `GET /stock`, while `calculate_summary` extracts the latest values and rule-based interpretations:

- **20-Period Moving Average (`Moving Average 20`):** 20-trading-day rolling mean of closing prices.
- **Relative Strength Index (`RSI`, 14-period):** 14-day rolling average gain vs. average loss on daily returns (explicitly handling all-gain `RSI = 100` and flat `RSI = 50` windows). Surfaced as `latest_rsi` with a five-tier `rsi_interpretation` ("Very strong upward momentum" for `> 70`, "Strong upward momentum" for `> 55`, "Neutral momentum" for `45–55`, "Weak downward momentum" for `30–45`, and "Strong downward momentum" for `< 30`).
- **MACD (`12, 26, 9`):** 12-period EMA (`EMA 12`), 26-period EMA (`EMA 26`), `MACD` line, 9-period `Signal Line`, and `Histogram`. Surfaced as `latest_macd`, `latest_signal`, `latest_histogram`, and `macd_interpretation`, which distinguishes steady bullish/bearish alignment from fresh **bullish or bearish crossovers** when the histogram flips sign on the latest bar.
- **Bollinger Bands (`20-period, 2σ`):** 20-day moving average plus or minus 2 times the 20-day rolling standard deviation (`Upper Band`, `Lower Band`, and `Band Width`). Surfaced with two interpretations:
  - `bollinger_interpretation`: Whether the latest close is above the upper band (potential overbought), below the lower band (potential oversold), or within recent volatility bounds.
  - `bandwidth_interpretation`: Whether bands are expanding (volatility increasing), contracting (volatility decreasing), or stable relative to the prior trading day.

---

## REST API Endpoints

### GET /stock

Retrieves validated historical daily records enriched with technical indicators alongside the full `summary` analytics object.

- **Query Parameters:**
  - `symbol` (required): Ticker symbol (e.g., `RELIANCE.NS`, `TCS.NS`, `AAPL`).
  - `period` (optional): One of `1d`, `5d`, `1mo`, `3mo`, `6mo`, `1y`, `2y`, `5y`, `10y`, `max` (defaults to `1mo` if neither `period` nor `start`/`end` is supplied).
  - `start`, `end` (optional): Custom ISO dates (`YYYY-MM-DD`). Both must be provided together and cannot be combined with `period`.

Examples:

```text
GET /stock?symbol=RELIANCE.NS&period=1y
GET /stock?symbol=RELIANCE.NS&start=2025-01-01&end=2025-06-30
```

### GET /compare — Time-Period Comparison

Compares two distinct historical date ranges (`Period A` vs. `Period B`) for the same stock symbol.

- **Query Parameters:** `symbol`, `start_a`, `end_a`, `start_b`, `end_b` (all ISO `YYYY-MM-DD` dates).
- **Constraints:** Validates `start <= end` for both windows and rejects identical periods (`start_a == start_b` and `end_a == end_b`).
- **Returned Analytics:** Returns the full summary for `period_a` and `period_b` plus a `comparison` object computing `Period B - Period A` deltas for:
  - `total_return_difference`
  - `annualized_return_difference`
  - `average_daily_return_difference`
  - `volatility_difference`
  - `max_drawdown_difference`
  - `sharpe_ratio_difference`

Example:

```text
GET /compare?symbol=RELIANCE.NS&start_a=2024-01-01&end_a=2024-06-30&start_b=2024-07-01&end_b=2024-12-31
```

### GET /compare-stocks — Multi-Stock Comparison

Evaluates and ranks multiple stocks over a shared historical date window.

- **Query Parameters:**
  - `symbols`: List of **2 to 5** stock symbols (e.g., `symbols=RELIANCE.NS&symbols=TCS.NS&symbols=INFY.NS`).
  - `start`, `end`: Shared ISO date range (`YYYY-MM-DD`).
- **Returned Analytics:** Returns each symbol's complete `summary` under `stocks`, plus a `comparison` summary identifying the leading symbol across key dimensions:
  - `highest_return` (`total_return_percent`)
  - `highest_average_daily_return`
  - `lowest_volatility`
  - `best_drawdown` (least negative `max_drawdown`)
  - `highest_sharpe_ratio`
  - `interpretation`: Plain-language summary of the return, volatility, and drawdown leaders.

Example:

```text
GET /compare-stocks?symbols=RELIANCE.NS&symbols=TCS.NS&start=2025-01-01&end=2025-06-30
```

### POST /portfolio — Transaction-Based Portfolio Analysis

Evaluates a multi-transaction equity portfolio against latest market prices (`app/services/portfolio_service.py`).

- **Input Schema (`Portfolio`):** A JSON object with a non-empty `transactions` list. Each transaction is validated via Pydantic:
  - `symbol` (string)
  - `quantity` (float > 0)
  - `purchase_price` (float > 0)
  - `purchase_date` (ISO date `YYYY-MM-DD`)
  - `charges` (float >= 0, default `0`)
- **Execution & Price Reuse:** Latest closing prices (`period="1d"`) are fetched once per unique symbol and reused across all lots in the request.
- **Returned Portfolio Analytics (rounded to 2 decimal places):**
  - **Per-Transaction Arrays:** `transaction_costs` (`quantity * purchase_price + charges`), `current_values`, `profit_losses`, `profit_loss_percentages`, `initial_weights` (% of total capital invested), and `current_weights` (% of current portfolio value).
  - **Per-Symbol Return Attribution (`contributions`):** Aggregates `(initial_weight * profit_loss_percentage) / 100` by ticker symbol so multiple purchase lots of the same stock combine into a single portfolio return contribution figure.
  - **Portfolio Totals:** `total_invested`, `total_current_value`, `total_profit_loss`, and `total_profit_loss_percentage`.

---

## Single-Stock Visualization Dashboard (/ui/)

The frontend (`prototype_ui/index.html`, `prototype_ui/styles.css`, `prototype_ui/app.js`) is a responsive, dark-theme single-stock analytics workspace powered by vanilla JavaScript and Plotly.js `2.35.2` that consumes `GET /stock`.

### What You Can Analyze

- **Symbol & Timeframe Exploration:**
  - Query any Yahoo Finance stock symbol (defaults to `RELIANCE.NS` on load).
  - Switch between 9 preset horizons (`5D`, `1M`, `3M`, `6M`, `1Y`, `2Y`, `5Y`, `10Y`, `Max`) or select **Custom** to inspect a specific calendar date window with client-side validation.
  - Displays the active symbol, selected timeframe badge, and exact **Data as of** date derived from the latest valid closing bar.
- **Performance & Risk Overview (8 KPI Cards):**
  - Highlights **Latest Price**, **Total Return**, **CAGR**, **Annualized Volatility**, **Sharpe Ratio**, **Sortino Ratio**, **Calmar Ratio**, and **Max Drawdown**.
  - Cards apply semantic positive/negative color cues and explain when a metric is unavailable on short windows (for example, noting that CAGR and Calmar require at least 30 calendar days).
- **Summary Statistics, Market Breadth & Technical Read-outs:**
  - **Statistics & Breadth Panel:** Lists average, highest, and lowest close, compact-formatted peak volume (`K`/`M`/`B`), and up/down/unchanged day counts and shares accompanied by a proportional 3-segment visual breadth bar.
  - **Technical Read-outs Panel:** Summarizes the latest numerical values and backend interpretations for **RSI (14)**, **MACD (12, 26, 9)**, and **Bollinger Bands (20, 2σ)**.
- **Six Synchronized Interactive Chart Panels:**
  1. **Price & Overlays:** Toggle seamlessly between a **Line** (`Close`) chart and an OHLC **Candles** (`Candlestick`) chart. Includes the **20-day Moving Average** trace and an interactive **Bollinger Bands** checkbox that overlays shaded upper/lower volatility bands.
  2. **Volume:** Daily volume bars color-coded by whether the session closed higher or lower.
  3. **Daily Returns (%):** Session-by-session percentage return bars around a zero baseline.
  4. **Drawdown (% from running peak):** Client-computed underwater curve (`computeDrawdown`) illustrating the depth and duration of pullbacks from prior peak closes.
  5. **RSI (14):** Fixed `0–100` momentum chart with shaded overbought (`70–100`) and oversold (`0–30`) zones and dashed reference lines.
  6. **MACD (12, 26, 9):** Combined view of the MACD line, Signal line, and color-coded momentum Histogram.
- **Interactive & Defensive UI Behavior:**
  - **Synchronized X-Axis Zoom:** Zooming or resetting the time axis on any chart (`plotly_relayout`) automatically synchronizes the visible date window across all six panels, with weekend calendar gaps hidden (`rangebreaks`).
  - **Per-Panel Graceful Degradation:** If a short timeframe (such as `5D`) has enough data for Price, Volume, Returns, and Drawdown but fewer than the 14 or 20 bars needed for RSI or Bollinger Bands, each affected panel displays a clear explanation without breaking the rest of the dashboard.
  - **Race-Condition & Stale-Data Protection:** Rapid symbol or period switching aborts superseded requests via `AbortController`, tracks a monotonic request sequence counter, and purges previous Plotly instances before rendering new data.

---

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── main.py                          # FastAPI app, route handlers, static /ui mount
│   └── services/
│       ├── analytics_service.py         # Summary metrics, risk ratios, indicators, comparisons
│       ├── data_validator.py            # OHLCV schema, numeric, date, and envelope validation
│       ├── market_data_repository.py    # SQLite persistence, metadata, and coverage intervals
│       ├── portfolio_service.py         # Transaction valuation, weights, and return attribution
│       └── stock_service.py             # Unified retrieval, gap fetching, TTL, CSV/S3 export
├── prototype_ui/
│   ├── index.html                       # Dashboard HTML structure and controls
│   ├── styles.css                       # Responsive dark-theme layout and component styles
│   └── app.js                           # Pure data/formatting helpers, state, and Plotly charts
├── tests/
│   ├── test_analytics_service.py        # Unit tests for financial/risk metrics and indicators
│   ├── test_api.py                      # FastAPI endpoint, redirect, and error contract tests
│   ├── test_data_validator.py           # OHLCV normalization and malformed-data rejection tests
│   ├── test_market_data_repository.py   # SQLite upsert, metadata, and interval-merging tests
│   ├── test_portfolio_service.py        # Portfolio cost, weight, and contribution tests
│   └── test_stock_service.py            # Cache reuse, selective gap fetching, TTL, and export tests
├── data/                                # Local SQLite DB and exported CSVs (gitignored)
├── .python-version                      # Pinned Python version (3.14)
├── requirements.txt                     # Runtime Python dependencies
└── requirements-dev.txt                 # Test dependencies (pytest, httpx)
```

---

## Tech Stack

- **Backend Framework:** Python, FastAPI, Uvicorn, Pydantic
- **Data Processing & Quantitative Analytics:** Pandas, NumPy, `yfinance`
- **Persistence & Storage:** SQLite (`sqlite3` with WAL mode), local atomic CSV exports, optional Amazon S3 sync (`boto3`)
- **Frontend & Visualization:** Vanilla HTML5, CSS3, JavaScript (ES6+), Plotly.js `2.35.2`
- **Testing:** `pytest`, `httpx` (FastAPI `TestClient`)
- **Deployment:** Vercel (Hobby Tier)

---

## Running Locally

### 1. Clone and set up a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 3. Start the development server

```bash
uvicorn app.main:app --reload
```

- **Analytics Dashboard:** `http://127.0.0.1:8000/ui/` (or `http://127.0.0.1:8000/`)
- **Interactive Swagger API Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

### Optional Environment Variables

Configuration can be provided via environment variables or a `.env` file:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MARKET_DATA_DB_PATH` | `data/market_data.db` | Path to the SQLite market data cache database |
| `CSV_EXPORT_DIR` | `data` | Directory for exported per-symbol full-history CSV files |
| `CACHE_FRESHNESS_TTL_SECONDS` | `3600` | Freshness TTL (in seconds) before refreshing the latest completed trading day |
| `S3_SYNC_ENABLED` | `false` | Set to `true` (`1` / `yes`) to upload exported CSV files to Amazon S3 |
| `AWS_BUCKET_NAME` | None | Target S3 bucket name when `S3_SYNC_ENABLED=true` |
| `AWS_REGION` | None | AWS region for the S3 client |

---

## Testing & Reliability

Run the automated test suite with `pytest`:

```bash
pytest
```

The test suite spans six focused modules under `tests/`, verifying:

- **Input & Data Integrity (`test_data_validator.py`):** Rejects boolean values masquerading as numbers, non-positive prices, negative/fractional/overflowing volumes, duplicate columns, numeric date strings, and broken OHLC envelopes while preserving exchange-local calendar dates.
- **SQLite Repository Invariants (`test_market_data_repository.py`):** Verifies idempotent upserts, monotonic `has_full_history` promotion, empty-DataFrame no-ops, and interval merging across overlapping or adjacent `cached_ranges`.
- **Caching, Gap Fetching & Recovery (`test_stock_service.py`):** Tests cold vs. warm cache paths, selective gap fetching (`MAX_SELECTIVE_GAPS = 3`), bar-count sufficiency fast paths (`1d`, `5d`), TTL expiration, stale-cache fallback on provider failure, symbol path-traversal rejection, and atomic CSV/S3 exports.
- **Mathematical & Edge-Case Accuracy (`test_analytics_service.py`, `test_portfolio_service.py`):** Validates CAGR 30-day minimum span rules, sample standard deviation (`ddof=1`) annualization, geometric risk-free rate conversion, target downside deviation for Sortino, unrounded Calmar ratio precision, non-mutating indicator enrichment, and multi-lot portfolio return attribution.
- **API Contracts (`test_api.py`):** Covers `GET /`, `GET /health`, `GET /stock`, `GET /compare`, `GET /compare-stocks`, and `POST /portfolio` validation and error responses.

Pure JavaScript helpers in `prototype_ui/app.js`—including number/date formatting, series extraction, drawdown calculation, and request validation—are also structured with a CommonJS export guard so they can be verified outside a browser environment.

---

## What’s Next (Roadmap)

With the SQLite caching pipeline, risk-adjusted analytics engine, single-stock Visualization V2 dashboard, and Vercel deployment complete, future iterations are focused on:

- **Multi-Stock & Time-Period Comparison UI:** Surfacing the existing `GET /compare` and `GET /compare-stocks` backend endpoints in the web dashboard with normalized multi-series performance charts and side-by-side metric tables.
- **Interactive Portfolio Workspace:** Adding a frontend view for `POST /portfolio` to build transaction lots, visualize allocation weights, and inspect per-symbol return attribution.
- **Managed External Database Persistence:** Connecting an optional managed Postgres / cloud database adapter so cached historical market data persists permanently across serverless cold starts.
- **Benchmark-Relative & Corporate-Action Analytics:** Adding benchmark comparison metrics (alpha, beta, tracking error, information ratio against indices such as NIFTY 50 or S&P 500) and dividend/split-adjusted total return series.

---

## Disclaimer

This project is built for software engineering practice, quantitative data exploration, and educational purposes. The analytics, technical indicators, and rule-based interpretations provided by the platform are not financial advice and should not be used as the basis for investment decisions.
