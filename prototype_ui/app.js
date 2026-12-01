/* ==========================================================================
   Stock Analytics dashboard
   - Consumes the existing GET /stock endpoint (summary + history)
   - Pure helpers (formatting, series building, drawdown) are kept separate
     from DOM/Plotly code so they can be unit-tested outside a browser.
   ========================================================================== */

(function (root) {
    'use strict';

    // ------------------------------------------------------------------
    // Constants
    // ------------------------------------------------------------------

    const NA = 'N/A';
    const DEFAULT_SYMBOL = 'RELIANCE.NS';
    const DEFAULT_PERIOD = '1mo';

    const PERIOD_LABELS = {
        '5d': '5 days',
        '1mo': '1 month',
        '3mo': '3 months',
        '6mo': '6 months',
        '1y': '1 year',
        '2y': '2 years',
        '5y': '5 years',
        '10y': '10 years',
        'max': 'Max history',
    };

    const COLORS = {
        up: '#34d399',
        down: '#f87171',
        upSoft: 'rgba(52, 211, 153, 0.55)',
        downSoft: 'rgba(248, 113, 113, 0.55)',
        neutralSoft: 'rgba(139, 149, 167, 0.5)',
        accent: '#60a5fa',
        amber: '#fbbf24',
        violet: '#a78bfa',
        violetSoft: 'rgba(167, 139, 250, 0.08)',
        muted: '#8b95a7',
        text: '#cbd5e1',
        grid: 'rgba(148, 163, 184, 0.12)',
        axis: 'rgba(148, 163, 184, 0.28)',
    };

    // ------------------------------------------------------------------
    // Pure helpers: numbers and formatting
    // ------------------------------------------------------------------

    /** Returns the value if it is a finite number, otherwise null. */
    function toNum(value) {
        return typeof value === 'number' && Number.isFinite(value) ? value : null;
    }

    function roundedOrZero(n, digits) {
        // Avoid showing "-0.00" for values that round to zero.
        return Number(n.toFixed(digits)) === 0 ? 0 : n;
    }

    function fmtNumber(value, digits = 2) {
        let n = toNum(value);
        if (n === null) return NA;
        n = roundedOrZero(n, digits);
        return n.toLocaleString('en-US', {
            minimumFractionDigits: digits,
            maximumFractionDigits: digits,
        });
    }

    function fmtPercent(value, digits = 2, signed = false) {
        let n = toNum(value);
        if (n === null) return NA;
        n = roundedOrZero(n, digits);
        const sign = signed && n > 0 ? '+' : '';
        return sign + fmtNumber(n, digits) + '%';
    }

    function fmtInteger(value) {
        const n = toNum(value);
        return n === null ? NA : Math.round(n).toLocaleString('en-US');
    }

    function fmtCompact(value) {
        const n = toNum(value);
        if (n === null) return NA;
        const abs = Math.abs(n);
        if (abs >= 1e9) return (n / 1e9).toFixed(2) + 'B';
        if (abs >= 1e6) return (n / 1e6).toFixed(2) + 'M';
        if (abs >= 1e3) return (n / 1e3).toFixed(2) + 'K';
        return Math.round(n).toLocaleString('en-US');
    }

    /** CSS tone class for a signed metric: positive / negative / neutral; null -> muted. */
    function toneClass(value) {
        const n = toNum(value);
        if (n === null) return 'is-muted';
        if (n > 0) return 'is-positive';
        if (n < 0) return 'is-negative';
        return '';
    }

    // ------------------------------------------------------------------
    // Pure helpers: dates
    // ------------------------------------------------------------------

    /**
     * Extracts a calendar date key "YYYY-MM-DD" from an API timestamp such as
     * "2025-01-29T00:00:00". Using the string avoids any timezone shifting.
     * Returns null for anything that is not a real calendar date.
     */
    function parseDateKey(value) {
        if (typeof value !== 'string') return null;
        const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(value.trim());
        if (!m) return null;
        const year = Number(m[1]);
        const month = Number(m[2]);
        const day = Number(m[3]);
        const d = new Date(Date.UTC(year, month - 1, day));
        if (d.getUTCFullYear() !== year || d.getUTCMonth() !== month - 1 || d.getUTCDate() !== day) {
            return null;
        }
        return `${m[1]}-${m[2]}-${m[3]}`;
    }

    function fmtDateKey(key) {
        const parsed = parseDateKey(key);
        if (!parsed) return NA;
        const [y, mo, d] = parsed.split('-').map(Number);
        return new Date(Date.UTC(y, mo - 1, d)).toLocaleDateString('en-GB', {
            day: '2-digit',
            month: 'short',
            year: 'numeric',
            timeZone: 'UTC',
        });
    }

    // ------------------------------------------------------------------
    // Pure helpers: data processing
    // ------------------------------------------------------------------

    function hasValues(arr) {
        return Array.isArray(arr) && arr.some((v) => v !== null);
    }

    /**
     * Drawdown (%) from running peak, aligned 1:1 with `closes`.
     *   running_peak = max(previous peak, close)
     *   drawdown     = (close / running_peak - 1) * 100
     * Invalid (non-finite / non-positive) closes yield null and never update the peak.
     */
    function computeDrawdown(closes) {
        const out = new Array(closes.length);
        let peak = null;
        for (let i = 0; i < closes.length; i++) {
            const c = toNum(closes[i]);
            if (c === null || c <= 0) {
                out[i] = null;
                continue;
            }
            peak = peak === null ? c : Math.max(peak, c);
            out[i] = (c / peak - 1) * 100;
        }
        return out;
    }

    /**
     * Converts the API `history` records into column arrays, once per response.
     * Rows with an unparseable date are dropped; rows are ordered chronologically.
     */
    function buildSeries(history) {
        const rows = [];
        (Array.isArray(history) ? history : []).forEach((rec) => {
            if (!rec || typeof rec !== 'object') return;
            const date = parseDateKey(rec.Date);
            if (date) rows.push({ date, rec });
        });
        rows.sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0));

        const col = (field) => rows.map((r) => toNum(r.rec[field]));
        const series = {
            dates: rows.map((r) => r.date),
            open: col('Open'),
            high: col('High'),
            low: col('Low'),
            close: col('Close'),
            volume: col('Volume'),
            ret: col('Daily Return'),
            ma20: col('Moving Average 20'),
            upper: col('Upper Band'),
            lower: col('Lower Band'),
            rsi: col('RSI'),
            macd: col('MACD'),
            signal: col('Signal Line'),
            hist: col('Histogram'),
        };
        series.drawdown = computeDrawdown(series.close);
        return series;
    }

    /** Date key of the most recent row that has a valid close, or null. */
    function lastValidDate(series) {
        for (let i = series.dates.length - 1; i >= 0; i--) {
            if (series.close[i] !== null) return series.dates[i];
        }
        return null;
    }

    /** Human-readable message from a FastAPI error body. */
    function extractDetail(body, status) {
        if (body && typeof body === 'object') {
            if (typeof body.detail === 'string' && body.detail.trim()) return body.detail.trim();
            if (Array.isArray(body.detail) && body.detail.length) {
                const msgs = body.detail
                    .map((d) => (d && typeof d.msg === 'string' ? d.msg : null))
                    .filter(Boolean);
                if (msgs.length) return msgs.join('; ');
            }
        }
        if (status >= 500) return `The server encountered an error (HTTP ${status}).`;
        return `The request failed (HTTP ${status}).`;
    }

    /**
     * Validates the user's selection. Returns { error } or { request }.
     * Period and start/end are never sent together.
     */
    function validateRequest({ symbol, mode, start, end }) {
        const sym = (symbol || '').trim().toUpperCase();
        if (!sym) return { error: 'Enter a stock symbol.' };
        if (mode === 'custom') {
            if (!start || !end) return { error: 'Choose both a start and an end date.' };
            if (parseDateKey(start) === null || parseDateKey(end) === null) {
                return { error: 'Enter valid dates.' };
            }
            if (start > end) return { error: 'The start date must be on or before the end date.' };
            return { request: { symbol: sym, mode: 'custom', start, end } };
        }
        return { request: { symbol: sym, mode, period: mode } };
    }

    function buildUrl(request) {
        const params = new URLSearchParams({ symbol: request.symbol });
        if (request.mode === 'custom') {
            params.set('start', request.start);
            params.set('end', request.end);
        } else {
            params.set('period', request.period);
        }
        return `/stock?${params.toString()}`;
    }

    // ------------------------------------------------------------------
    // Pure helpers: Compare Stocks
    // ------------------------------------------------------------------

    const DEFAULT_COMPARE_SYMBOLS = ['RELIANCE.NS', 'TCS.NS'];
    const MIN_COMPARE_STOCKS = 2;
    const MAX_COMPARE_STOCKS = 5;

    function toIsoDateUtc(d) {
        const y = d.getUTCFullYear();
        const m = String(d.getUTCMonth() + 1).padStart(2, '0');
        const day = String(d.getUTCDate()).padStart(2, '0');
        return `${y}-${m}-${day}`;
    }

    /**
     * Computes a { start, end } ISO date range ending on the last completed UTC
     * calendar day (yesterday UTC) and starting `months` calendar months earlier.
     */
    function computePresetDateRange(months, nowDate = new Date()) {
        const end = new Date(Date.UTC(
            nowDate.getUTCFullYear(),
            nowDate.getUTCMonth(),
            nowDate.getUTCDate() - 1
        ));
        const targetMonth = end.getUTCMonth() - months;
        const start = new Date(Date.UTC(end.getUTCFullYear(), targetMonth, 1));
        const maxDay = new Date(Date.UTC(start.getUTCFullYear(), start.getUTCMonth() + 1, 0)).getUTCDate();
        start.setUTCDate(Math.min(end.getUTCDate(), maxDay));
        return { start: toIsoDateUtc(start), end: toIsoDateUtc(end) };
    }

    /**
     * Validates Compare Stocks inputs before calling GET /compare-stocks.
     * Mirrors backend rules: 2–5 distinct symbols (case/whitespace-insensitive),
     * valid ISO start/end dates, and start <= end.
     */
    function validateCompareStocksRequest({ symbols, start, end }) {
        const rawList = Array.isArray(symbols) ? symbols : [];
        const cleaned = rawList
            .map((s) => (typeof s === 'string' ? s.trim().toUpperCase() : ''))
            .filter(Boolean);

        if (cleaned.length < MIN_COMPARE_STOCKS || cleaned.length > MAX_COMPARE_STOCKS) {
            return { error: `Select between ${MIN_COMPARE_STOCKS} and ${MAX_COMPARE_STOCKS} stocks to compare.` };
        }

        const seen = new Set();
        for (const sym of cleaned) {
            if (seen.has(sym)) {
                return { error: `Duplicate stock symbol: ${sym}.` };
            }
            seen.add(sym);
        }

        if (!start || !end) {
            return { error: 'Choose both a start and an end date.' };
        }
        if (parseDateKey(start) === null || parseDateKey(end) === null) {
            return { error: 'Enter valid dates.' };
        }
        if (start > end) {
            return { error: 'The start date must be on or before the end date.' };
        }

        return { request: { symbols: cleaned, start, end } };
    }

    function buildCompareStocksUrl(request) {
        const params = new URLSearchParams();
        request.symbols.forEach((sym) => params.append('symbols', sym));
        params.set('start', request.start);
        params.set('end', request.end);
        return `/compare-stocks?${params.toString()}`;
    }

    /**
     * Sorts comparison rows by `sortKey` ('symbol' or a numeric metric field).
     * Null / non-finite metric values are always placed at the bottom.
     */
    function sortComparisonRows(rows, sortKey, sortDir = 'desc') {
        const dir = sortDir === 'asc' ? 1 : -1;
        return rows.slice().sort((a, b) => {
            if (sortKey === 'symbol') {
                return a.symbol.localeCompare(b.symbol) * dir;
            }
            const av = toNum(a.summary && a.summary[sortKey]);
            const bv = toNum(b.summary && b.summary[sortKey]);
            if (av === null && bv === null) return a.symbol.localeCompare(b.symbol);
            if (av === null) return 1;
            if (bv === null) return -1;
            if (av === bv) return a.symbol.localeCompare(b.symbol);
            return (av - bv) * dir;
        });
    }

    // ------------------------------------------------------------------
    // Export for tests (Node) and stop here when there is no DOM.
    // ------------------------------------------------------------------

    const pure = {
        toNum, fmtNumber, fmtPercent, fmtInteger, fmtCompact, toneClass,
        parseDateKey, fmtDateKey, hasValues, computeDrawdown, buildSeries,
        lastValidDate, extractDetail, validateRequest, buildUrl,
        computePresetDateRange, validateCompareStocksRequest,
        buildCompareStocksUrl, sortComparisonRows,
    };

    if (typeof module === 'object' && module.exports) {
        module.exports = pure;
    }
    if (typeof document === 'undefined') return;

    // ==================================================================
    // Browser-only code
    // ==================================================================

    const $ = (id) => document.getElementById(id);

    const els = {
        modeSwitcher: $('mode-switcher'),
        viewSingle: $('view-single'),
        viewCompareStocks: $('view-compare-stocks'),
        viewComparePeriods: $('view-compare-periods'),
        form: $('search-form'),
        symbol: $('symbol'),
        loadButton: $('load-button'),
        periodGroup: $('period-group'),
        customRange: $('custom-range'),
        startDate: $('start-date'),
        endDate: $('end-date'),
        applyRange: $('apply-range'),
        formError: $('form-error'),
        state: $('state'),
        dashboard: $('dashboard'),
        viewSymbol: $('view-symbol'),
        viewRange: $('view-range'),
        asOf: $('as-of'),
        kpiPrimary: $('kpi-primary'),
        statsList: $('stats-list'),
        breadth: $('breadth'),
        technical: $('technical'),
        toggleBands: $('toggle-bands'),
        csSymbolList: $('cs-symbol-list'),
        csSymbolCount: $('cs-symbol-count'),
        csAddForm: $('cs-add-form'),
        csSymbolInput: $('cs-symbol-input'),
        csAddBtn: $('cs-add-btn'),
        csPresets: $('cs-presets'),
        csStartDate: $('cs-start-date'),
        csEndDate: $('cs-end-date'),
        csCompareBtn: $('cs-compare-btn'),
        csFormError: $('cs-form-error'),
        csState: $('cs-state'),
        csResults: $('cs-results'),
        csViewTitle: $('cs-view-title'),
        csViewRange: $('cs-view-range'),
        csInterpretation: $('cs-interpretation'),
        csWinners: $('cs-winners'),
        csTableHead: $('cs-table-head'),
        csTableBody: $('cs-table-body'),
    };

    const VIEW_CONTAINERS = {
        single: els.viewSingle,
        'compare-stocks': els.viewCompareStocks,
        'compare-periods': els.viewComparePeriods,
    };

    const viewRequests = {
        single: { seq: 0, inflight: null },
        'compare-stocks': { seq: 0, inflight: null },
        'compare-periods': { seq: 0, inflight: null },
    };

    const CHART_KEYS = ['price', 'volume', 'returns', 'drawdown', 'rsi', 'macd'];
    const CS_CHART_KEYS = ['cs-returns', 'cs-ratios'];
    const PLOT_CONFIG = {
        responsive: true,
        displaylogo: false,
        scrollZoom: false,
        modeBarButtonsToRemove: ['select2d', 'lasso2d', 'autoScale2d'],
    };
    const COARSE_POINTER = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches;

    const app = {
        activeView: 'single',        // 'single' | 'compare-stocks' | 'compare-periods'
        singleAborted: false,        // true if an in-flight Single Stock fetch was aborted by a mode switch
        mode: DEFAULT_PERIOD,        // a period value or 'custom'
        chartMode: 'line',           // 'line' | 'candles'
        showBands: false,
        series: null,                // processed columns for the symbol on screen
        summary: null,
        sharedRange: null,           // shared x-axis zoom across charts
        syncing: false,
    };

    const compareStocks = {
        symbols: DEFAULT_COMPARE_SYMBOLS.slice(),
        data: null,
        request: null,
        sortKey: 'total_return_percent',
        sortDir: 'desc',
        aborted: false,
    };

    // ---------------- DOM helpers (textContent only, never innerHTML) ----------------

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function setState(kind, title, message) {
        els.state.className = `state state--${kind}`;
        els.state.querySelector('.state__title').textContent = title;
        els.state.querySelector('.state__message').textContent = message || '';
        els.state.hidden = false;
    }

    function hideState() {
        els.state.hidden = true;
    }

    function showFormError(message) {
        els.formError.textContent = message;
        els.formError.hidden = !message;
    }

    function setBusy(busy) {
        els.loadButton.disabled = busy;
        els.loadButton.textContent = busy ? 'Loading…' : 'Load';
        els.form.setAttribute('aria-busy', busy ? 'true' : 'false');
    }

    // ---------------- Mode switching & per-view request lifecycle ----------------

    function abortViewRequest(viewKey) {
        const slot = viewRequests[viewKey];
        if (!slot) return false;
        const hadInflight = Boolean(slot.inflight);
        slot.seq += 1;
        if (slot.inflight) {
            slot.inflight.controller.abort();
            slot.inflight = null;
        }
        if (viewKey === 'single') {
            setBusy(false);
        } else if (viewKey === 'compare-stocks') {
            setCsBusy(false);
        }
        return hadInflight;
    }

    function resizeCharts(keys, isViewActive) {
        if (typeof Plotly === 'undefined' || !Plotly.Plots || typeof Plotly.Plots.resize !== 'function') return;
        requestAnimationFrame(() => {
            if (!isViewActive()) return;
            keys.forEach((key) => {
                const node = $(`chart-${key}`);
                if (node && node.data && !node.hidden) {
                    try { Plotly.Plots.resize(node); } catch (_) { /* ignore */ }
                }
            });
        });
    }

    function resizeSingleCharts() {
        resizeCharts(CHART_KEYS, () => app.activeView === 'single' && !els.dashboard.hidden);
    }

    function resizeCompareStocksCharts() {
        resizeCharts(CS_CHART_KEYS, () => app.activeView === 'compare-stocks' && !els.csResults.hidden);
    }

    function setView(view) {
        if (!VIEW_CONTAINERS[view]) return;
        const prevView = app.activeView;
        if (prevView !== view) {
            const aborted = abortViewRequest(prevView);
            if (prevView === 'single' && aborted) {
                app.singleAborted = true;
            } else if (prevView === 'compare-stocks' && aborted) {
                compareStocks.aborted = true;
            }
        }
        app.activeView = view;

        if (els.modeSwitcher) {
            els.modeSwitcher.querySelectorAll('[data-view]').forEach((btn) => {
                const active = btn.dataset.view === view;
                btn.classList.toggle('is-active', active);
                btn.setAttribute('aria-pressed', String(active));
            });
        }

        Object.entries(VIEW_CONTAINERS).forEach(([key, container]) => {
            if (container) container.hidden = key !== view;
        });

        els.form.hidden = view !== 'single';

        if (view === 'single' && prevView !== 'single') {
            if (app.singleAborted) {
                app.singleAborted = false;
                loadStock();
            } else if (app.series && !els.dashboard.hidden) {
                resizeSingleCharts();
            }
        } else if (view === 'compare-stocks' && prevView !== 'compare-stocks') {
            if (compareStocks.aborted) {
                compareStocks.aborted = false;
                loadCompareStocks();
            } else if (compareStocks.data && !els.csResults.hidden) {
                resizeCompareStocksCharts();
            }
        }
    }

    // ---------------- Clearing (stale-data protection) ----------------

    function safePurge(node) {
        if (node && typeof Plotly !== 'undefined') {
            try { Plotly.purge(node); } catch (_) { /* ignore */ }
        }
    }

    function clearDashboard() {
        CHART_KEYS.forEach((key) => {
            safePurge($(`chart-${key}`));
            $(`chart-${key}`).hidden = false;
            $(`empty-${key}`).hidden = true;
        });
        els.kpiPrimary.replaceChildren();
        els.statsList.replaceChildren();
        els.technical.replaceChildren();
        els.breadth.hidden = true;
        els.viewSymbol.textContent = '';
        els.viewRange.textContent = '';
        els.asOf.textContent = '';
        els.dashboard.hidden = true;
        app.series = null;
        app.summary = null;
        app.sharedRange = null;
    }

    // ---------------- KPI / stats / technical rendering ----------------

    function kpiCard({ label, value, tone, hint, lead }) {
        const card = el('div', lead ? 'kpi kpi--lead' : 'kpi');
        card.appendChild(el('div', 'kpi__label', label));
        card.appendChild(el('div', `kpi__value ${tone || ''}`.trim(), value));
        card.appendChild(el('div', 'kpi__hint', hint || ''));
        return card;
    }

    function renderKpis(summary, symbol) {
        const s = summary || {};
        const pct = (v) => fmtPercent(v, 2, true);
        const unavailable = (v, text) => (toNum(v) === null ? text : '');

        const cards = [
            { label: 'Latest price', value: fmtNumber(s.latest_price), hint: `Latest close · ${symbol}`, lead: true },
            { label: 'Total return', value: pct(s.total_return_percent), tone: toneClass(s.total_return_percent), hint: 'Over the selected range' },
            {
                label: 'CAGR', value: pct(s.annualized_return_percent), tone: toneClass(s.annualized_return_percent),
                hint: unavailable(s.annualized_return_percent, 'Needs at least 30 calendar days') || 'Annualized, calendar-time',
            },
            {
                label: 'Annualized volatility', value: fmtPercent(s.annualized_volatility),
                hint: unavailable(s.annualized_volatility, 'Needs at least 2 daily returns') || 'Daily σ × √252',
            },
            {
                label: 'Sharpe ratio', value: fmtNumber(s.sharpe_ratio), tone: toneClass(s.sharpe_ratio),
                hint: unavailable(s.sharpe_ratio, 'Not enough data, or no variance') || 'Risk-free rate 0%',
            },
            {
                label: 'Sortino ratio', value: fmtNumber(s.sortino_ratio), tone: toneClass(s.sortino_ratio),
                hint: unavailable(s.sortino_ratio, 'Not enough data, or no downside days') || 'Downside deviation, rate 0%',
            },
            {
                label: 'Calmar ratio', value: fmtNumber(s.calmar_ratio), tone: toneClass(s.calmar_ratio),
                hint: unavailable(s.calmar_ratio, 'Needs 30+ days and a drawdown') || 'CAGR ÷ max drawdown',
            },
            { label: 'Max drawdown', value: fmtPercent(s.max_drawdown), tone: toneClass(s.max_drawdown), hint: 'Worst peak-to-trough close' },
        ];

        els.kpiPrimary.replaceChildren(...cards.map(kpiCard));
    }

    function renderStats(summary) {
        const s = summary || {};
        const rows = [
            ['Average close', fmtNumber(s.average_close)],
            ['Highest close', fmtNumber(s.highest_price)],
            ['Lowest close', fmtNumber(s.lowest_price)],
            ['Highest volume', fmtCompact(s.highest_volume)],
            ['Up days', fmtInteger(s.up_days)],
            ['Down days', fmtInteger(s.down_days)],
            ['Unchanged days', fmtInteger(s.unchanged_days)],
            ['Up-day share', fmtPercent(s.up_day_percent, 1)],
            ['Down-day share', fmtPercent(s.down_day_percent, 1)],
        ];
        els.statsList.replaceChildren(
            ...rows.map(([label, value]) => {
                const row = el('div', 'stats__row');
                row.appendChild(el('dt', '', label));
                row.appendChild(el('dd', '', value));
                return row;
            })
        );

        const up = toNum(s.up_day_percent);
        const down = toNum(s.down_day_percent);
        const flat = toNum(s.unchanged_day_percent);
        if (up !== null && down !== null && flat !== null) {
            $('breadth-up').style.width = `${Math.max(0, up)}%`;
            $('breadth-flat').style.width = `${Math.max(0, flat)}%`;
            $('breadth-down').style.width = `${Math.max(0, down)}%`;
            els.breadth.hidden = false;
        } else {
            els.breadth.hidden = true;
        }
    }

    function techCard(name, values, text, subText) {
        const card = el('div', 'tech');
        const head = el('div', 'tech__head');
        head.appendChild(el('span', 'tech__name', name));
        head.appendChild(el('span', 'tech__values', values));
        card.appendChild(head);
        if (text) {
            card.appendChild(el('p', 'tech__text', text));
        } else {
            card.appendChild(el('p', 'tech__text is-muted', 'Not enough data for this indicator in the selected range.'));
        }
        if (subText) card.appendChild(el('p', 'tech__text tech__text--sub', subText));
        return card;
    }

    function renderTechnical(summary) {
        const s = summary || {};
        const str = (v) => (typeof v === 'string' && v.trim() ? v.trim() : null);
        els.technical.replaceChildren(
            techCard('RSI (14)', `RSI ${fmtNumber(s.latest_rsi)}`, str(s.rsi_interpretation)),
            techCard(
                'MACD (12, 26, 9)',
                `MACD ${fmtNumber(s.latest_macd)} · Signal ${fmtNumber(s.latest_signal)} · Hist ${fmtNumber(s.latest_histogram)}`,
                str(s.macd_interpretation)
            ),
            techCard(
                'Bollinger Bands (20, 2σ)',
                `Upper ${fmtNumber(s.latest_upper_band)} · Lower ${fmtNumber(s.latest_lower_band)} · Width ${fmtNumber(s.latest_band_width)}`,
                str(s.bollinger_interpretation),
                str(s.bandwidth_interpretation)
            )
        );
    }

    // ---------------- Plotly layout helpers ----------------

    function xAxis() {
        const axis = {
            type: 'date',
            showgrid: false,
            zeroline: false,
            showline: true,
            linecolor: COLORS.axis,
            tickfont: { size: 11, color: COLORS.muted },
            hoverformat: '%a, %d %b %Y',
            rangebreaks: [{ bounds: ['sat', 'mon'] }], // hide weekend gaps
            rangeslider: { visible: false },
        };
        if (app.sharedRange) {
            axis.range = app.sharedRange;
            axis.autorange = false;
        } else {
            axis.autorange = true;
        }
        return axis;
    }

    function yAxis(extra) {
        return Object.assign({
            gridcolor: COLORS.grid,
            zeroline: false,
            fixedrange: true,
            tickfont: { size: 11, color: COLORS.muted },
        }, extra || {});
    }

    function baseLayout(extra) {
        return Object.assign({
            autosize: true,
            margin: { l: 64, r: 20, t: 26, b: 36 },
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            font: { family: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif', size: 12, color: COLORS.text },
            hovermode: 'x unified',
            hoverlabel: { bgcolor: '#182033', bordercolor: '#31405c', font: { color: '#e6eaf2', size: 12 } },
            legend: { orientation: 'h', x: 0, y: 1.12, font: { size: 11 } },
            dragmode: COARSE_POINTER ? false : 'zoom',
            xaxis: xAxis(),
            yaxis: yAxis(),
        }, extra || {});
    }

    const zeroLine = { zeroline: true, zerolinecolor: 'rgba(203, 213, 225, 0.35)', zerolinewidth: 1 };

    // ---------------- Zoom synchronisation ----------------

    function onRelayout(sourceKey, ev) {
        if (app.syncing || !ev) return;
        let update = null;
        if ('xaxis.range[0]' in ev && 'xaxis.range[1]' in ev) {
            app.sharedRange = [ev['xaxis.range[0]'], ev['xaxis.range[1]']];
            update = { 'xaxis.range': app.sharedRange };
        } else if (Array.isArray(ev['xaxis.range'])) {
            app.sharedRange = ev['xaxis.range'].slice();
            update = { 'xaxis.range': app.sharedRange };
        } else if (ev['xaxis.autorange']) {
            app.sharedRange = null;
            update = { 'xaxis.autorange': true };
        }
        if (!update) return;

        app.syncing = true;
        const jobs = CHART_KEYS
            .filter((key) => key !== sourceKey)
            .map((key) => $(`chart-${key}`))
            .filter((node) => node && node.data && !node.hidden)
            .map((node) => Plotly.relayout(node, update));
        Promise.allSettled(jobs).then(() => { app.syncing = false; });
    }

    // ---------------- Chart drawing ----------------

    /**
     * Draws one chart panel. A failure or missing data in one panel
     * only affects that panel's message — never the rest of the dashboard.
     */
    function drawChart(key, isAvailable, unavailableMessage, build) {
        const node = $(`chart-${key}`);
        const emptyNode = $(`empty-${key}`);
        safePurge(node);

        const showMessage = (msg) => {
            node.hidden = true;
            emptyNode.textContent = msg;
            emptyNode.hidden = false;
        };

        if (typeof Plotly === 'undefined') {
            showMessage('The chart library could not be loaded. Check your connection and reload.');
            return;
        }
        if (!isAvailable) {
            showMessage(unavailableMessage);
            return;
        }

        node.hidden = false;
        emptyNode.hidden = true;
        try {
            const { data, layout } = build();
            Plotly.newPlot(node, data, layout, PLOT_CONFIG).then(() => {
                node.on('plotly_relayout', (ev) => onRelayout(key, ev));
            });
        } catch (err) {
            console.error(`Failed to render ${key} chart`, err);
            showMessage('This chart could not be rendered.');
        }
    }

    function renderPrice() {
        const s = app.series;
        const hasOhlc = ['open', 'high', 'low', 'close'].every((k) => hasValues(s[k]));
        const hasBands = hasValues(s.upper) && hasValues(s.lower);

        drawChart('price', hasValues(s.close), 'Price data is unavailable for this range.', () => {
            const traces = [];
            if (app.chartMode === 'candles' && hasOhlc) {
                traces.push({
                    type: 'candlestick',
                    x: s.dates, open: s.open, high: s.high, low: s.low, close: s.close,
                    name: 'OHLC',
                    increasing: { line: { color: COLORS.up }, fillcolor: COLORS.up },
                    decreasing: { line: { color: COLORS.down }, fillcolor: COLORS.down },
                });
            } else {
                traces.push({
                    type: 'scatter', mode: 'lines', x: s.dates, y: s.close, name: 'Close',
                    line: { color: COLORS.accent, width: 2 },
                    hovertemplate: 'Close: %{y:,.2f}<extra></extra>',
                });
            }
            if (hasValues(s.ma20)) {
                traces.push({
                    type: 'scatter', mode: 'lines', x: s.dates, y: s.ma20, name: 'MA 20',
                    line: { color: COLORS.amber, width: 1.5 },
                    hovertemplate: 'MA 20: %{y:,.2f}<extra></extra>',
                });
            }
            if (app.showBands && hasBands) {
                // Upper must immediately precede lower so 'tonexty' shades the band between them.
                traces.push({
                    type: 'scatter', mode: 'lines', x: s.dates, y: s.upper, name: 'Upper band',
                    line: { color: COLORS.violet, width: 1 },
                    hovertemplate: 'Upper band: %{y:,.2f}<extra></extra>',
                });
                traces.push({
                    type: 'scatter', mode: 'lines', x: s.dates, y: s.lower, name: 'Lower band',
                    line: { color: COLORS.violet, width: 1 },
                    fill: 'tonexty', fillcolor: COLORS.violetSoft,
                    hovertemplate: 'Lower band: %{y:,.2f}<extra></extra>',
                });
            }
            return { data: traces, layout: baseLayout({ yaxis: yAxis({ tickformat: ',.2f' }) }) };
        });
    }

    function renderVolume() {
        const s = app.series;
        drawChart('volume', hasValues(s.volume), 'Volume data is unavailable for this range.', () => {
            const colors = s.ret.map((r) => (r === null ? COLORS.neutralSoft : r >= 0 ? COLORS.upSoft : COLORS.downSoft));
            return {
                data: [{
                    type: 'bar', x: s.dates, y: s.volume, name: 'Volume',
                    marker: { color: colors },
                    hovertemplate: 'Volume: %{y:,.0f}<extra></extra>',
                }],
                layout: baseLayout({ showlegend: false, yaxis: yAxis({ tickformat: '~s' }) }),
            };
        });
    }

    function renderReturns() {
        const s = app.series;
        drawChart('returns', hasValues(s.ret), 'Daily returns are unavailable for this range.', () => {
            const colors = s.ret.map((r) => (r === null ? COLORS.neutralSoft : r >= 0 ? COLORS.up : COLORS.down));
            return {
                data: [{
                    type: 'bar', x: s.dates, y: s.ret, name: 'Daily return',
                    marker: { color: colors },
                    hovertemplate: 'Daily return: %{y:.2f}%<extra></extra>',
                }],
                layout: baseLayout({ showlegend: false, yaxis: yAxis(Object.assign({ ticksuffix: '%' }, zeroLine)) }),
            };
        });
    }

    function renderDrawdown() {
        const s = app.series;
        drawChart('drawdown', hasValues(s.drawdown), 'Drawdown cannot be computed for this range.', () => ({
            data: [{
                type: 'scatter', mode: 'lines', x: s.dates, y: s.drawdown, name: 'Drawdown',
                line: { color: COLORS.down, width: 1.5 },
                fill: 'tozeroy', fillcolor: 'rgba(248, 113, 113, 0.18)',
                hovertemplate: 'Drawdown: %{y:.2f}%<extra></extra>',
            }],
            layout: baseLayout({
                showlegend: false,
                yaxis: yAxis(Object.assign({ ticksuffix: '%', rangemode: 'tozero' }, zeroLine)),
            }),
        }));
    }

    function renderRsi() {
        const s = app.series;
        drawChart('rsi', hasValues(s.rsi), 'RSI is unavailable for this range (it needs at least 14 daily returns).', () => ({
            data: [{
                type: 'scatter', mode: 'lines', x: s.dates, y: s.rsi, name: 'RSI',
                line: { color: COLORS.violet, width: 1.8 },
                hovertemplate: 'RSI: %{y:.1f}<extra></extra>',
            }],
            layout: baseLayout({
                showlegend: false,
                yaxis: yAxis({ range: [0, 100], tickvals: [0, 30, 50, 70, 100] }),
                shapes: [
                    { type: 'rect', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 70, y1: 100, fillcolor: 'rgba(248,113,113,0.08)', line: { width: 0 }, layer: 'below' },
                    { type: 'rect', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 0, y1: 30, fillcolor: 'rgba(52,211,153,0.08)', line: { width: 0 }, layer: 'below' },
                    { type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 70, y1: 70, line: { color: COLORS.down, width: 1, dash: 'dash' } },
                    { type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 30, y1: 30, line: { color: COLORS.up, width: 1, dash: 'dash' } },
                ],
                annotations: [
                    { xref: 'paper', x: 0.995, xanchor: 'right', yref: 'y', y: 94, yanchor: 'middle', text: 'Overbought · 70', showarrow: false, font: { size: 10, color: COLORS.down } },
                    { xref: 'paper', x: 0.995, xanchor: 'right', yref: 'y', y: 6, yanchor: 'middle', text: 'Oversold · 30', showarrow: false, font: { size: 10, color: COLORS.up } },
                ],
            }),
        }));
    }

    function renderMacd() {
        const s = app.series;
        const available = hasValues(s.macd) || hasValues(s.signal) || hasValues(s.hist);
        drawChart('macd', available, 'MACD is unavailable for this range.', () => {
            const histColors = s.hist.map((v) => (v === null ? COLORS.neutralSoft : v >= 0 ? COLORS.upSoft : COLORS.downSoft));
            return {
                data: [
                    {
                        type: 'bar', x: s.dates, y: s.hist, name: 'Histogram',
                        marker: { color: histColors },
                        hovertemplate: 'Histogram: %{y:.3f}<extra></extra>',
                    },
                    {
                        type: 'scatter', mode: 'lines', x: s.dates, y: s.macd, name: 'MACD',
                        line: { color: COLORS.accent, width: 1.6 },
                        hovertemplate: 'MACD: %{y:.3f}<extra></extra>',
                    },
                    {
                        type: 'scatter', mode: 'lines', x: s.dates, y: s.signal, name: 'Signal',
                        line: { color: COLORS.amber, width: 1.4 },
                        hovertemplate: 'Signal: %{y:.3f}<extra></extra>',
                    },
                ],
                layout: baseLayout({ yaxis: yAxis(zeroLine) }),
            };
        });
    }

    function renderAllCharts() {
        renderPrice();
        renderVolume();
        renderReturns();
        renderDrawdown();
        renderRsi();
        renderMacd();
    }

    // ---------------- Controls ----------------

    function syncChartControls() {
        const s = app.series;
        const hasOhlc = s && ['open', 'high', 'low', 'close'].every((k) => hasValues(s[k]));
        const hasBands = s && hasValues(s.upper) && hasValues(s.lower);

        document.querySelectorAll('[data-chart-mode]').forEach((btn) => {
            const isCandles = btn.dataset.chartMode === 'candles';
            btn.disabled = isCandles && !hasOhlc;
            const active = (btn.dataset.chartMode === app.chartMode) && !(isCandles && !hasOhlc);
            btn.classList.toggle('is-active', active);
            btn.setAttribute('aria-pressed', String(active));
        });
        els.toggleBands.disabled = !hasBands;
        els.toggleBands.checked = Boolean(hasBands && app.showBands);
    }

    function setMode(mode) {
        app.mode = mode;
        els.periodGroup.querySelectorAll('[data-period]').forEach((btn) => {
            const active = btn.dataset.period === mode;
            btn.classList.toggle('is-active', active);
            btn.setAttribute('aria-pressed', String(active));
        });
        els.customRange.hidden = mode !== 'custom';
        showFormError('');
    }

    function rangeLabel(request) {
        if (request.mode === 'custom') {
            return `${fmtDateKey(request.start)} – ${fmtDateKey(request.end)}`;
        }
        return PERIOD_LABELS[request.period] || request.period;
    }

    // ---------------- Loading ----------------

    function readRequest() {
        return validateRequest({
            symbol: els.symbol.value,
            mode: app.mode,
            start: els.startDate.value,
            end: els.endDate.value,
        });
    }

    function renderDashboard(body, request) {
        const series = buildSeries(body.history);
        if (series.dates.length === 0 || !hasValues(series.close)) {
            clearDashboard();
            setState('empty', `No trading data for ${request.symbol}`,
                'The server returned no usable price history for this selection. Try a longer period or a different date range.');
            return;
        }

        app.series = series;
        app.summary = body.summary && typeof body.summary === 'object' ? body.summary : null;
        app.sharedRange = null;

        const returnedSymbol = body.stock && typeof body.stock.symbol === 'string' && body.stock.symbol.trim()
            ? body.stock.symbol.trim().toUpperCase()
            : request.symbol;

        els.viewSymbol.textContent = returnedSymbol;
        els.viewRange.textContent = rangeLabel(request);
        els.viewRange.className = request.mode === 'custom' ? 'pill pill--custom' : 'pill';
        const asOf = lastValidDate(series);
        els.asOf.textContent = `Data as of ${asOf ? fmtDateKey(asOf) : NA}`;

        renderKpis(app.summary, returnedSymbol);
        renderStats(app.summary);
        renderTechnical(app.summary);

        hideState();
        els.dashboard.hidden = false; // must be visible before Plotly measures containers
        syncChartControls();
        renderAllCharts();
    }

    async function loadStock() {
        const parsed = readRequest();
        if (parsed.error) {
            showFormError(parsed.error);
            return;
        }
        showFormError('');
        const request = parsed.request;
        const url = buildUrl(request);
        const slot = viewRequests.single;

        // Same request already in flight: don't duplicate it.
        if (slot.inflight && slot.inflight.url === url) return;
        // A different request supersedes the one in flight.
        if (slot.inflight) slot.inflight.controller.abort();

        const token = ++slot.seq;
        const controller = new AbortController();
        slot.inflight = { url, controller };
        app.singleAborted = false;

        // Clear first so the previous symbol's data can never be mistaken for this one.
        clearDashboard();
        setState('loading', `Loading ${request.symbol}…`, rangeLabel(request));
        setBusy(true);

        try {
            const response = await fetch(url, { signal: controller.signal, headers: { Accept: 'application/json' } });
            let body = null;
            let parsedOk = true;
            try {
                body = await response.json();
            } catch (_) {
                parsedOk = false;
            }
            if (token !== slot.seq || app.activeView !== 'single') return; // superseded or switched view

            if (!response.ok) {
                const err = new Error(extractDetail(parsedOk ? body : null, response.status));
                err.isApi = true;
                throw err;
            }
            if (!parsedOk || !body || typeof body !== 'object' || !Array.isArray(body.history)) {
                const err = new Error('The server returned an unexpected response.');
                err.isApi = true;
                throw err;
            }
            renderDashboard(body, request);
        } catch (err) {
            if (token !== slot.seq || (err && err.name === 'AbortError') || app.activeView !== 'single') return;
            console.error('Failed to load stock data', err);
            clearDashboard();
            const message = err && err.isApi
                ? err.message
                : (err instanceof TypeError
                    ? 'Could not reach the server. Check your connection and try again.'
                    : 'Something went wrong while displaying the data.');
            setState('error', `Could not load ${request.symbol}`, message);
        } finally {
            if (token === slot.seq) {
                slot.inflight = null;
                setBusy(false);
            }
        }
    }

    // ==================================================================
    // Compare Stocks view (GET /compare-stocks)
    // ==================================================================

    const CS_COLUMNS = [
        { key: 'symbol', label: 'Symbol' },
        { key: 'total_return_percent', label: 'Total return', fmt: (v) => fmtPercent(v, 2, true), signed: true, winnerKey: 'highest_return' },
        { key: 'annualized_return_percent', label: 'CAGR', fmt: (v) => fmtPercent(v, 2, true), signed: true },
        { key: 'average_daily_return', label: 'Avg daily', fmt: (v) => fmtPercent(v, 2, true), signed: true, winnerKey: 'highest_average_daily_return' },
        { key: 'volatility', label: 'Daily vol', fmt: (v) => fmtPercent(v), winnerKey: 'lowest_volatility' },
        { key: 'annualized_volatility', label: 'Ann. vol', fmt: (v) => fmtPercent(v) },
        { key: 'sharpe_ratio', label: 'Sharpe', fmt: (v) => fmtNumber(v), signed: true, winnerKey: 'highest_sharpe_ratio' },
        { key: 'sortino_ratio', label: 'Sortino', fmt: (v) => fmtNumber(v), signed: true },
        { key: 'calmar_ratio', label: 'Calmar', fmt: (v) => fmtNumber(v), signed: true },
        { key: 'max_drawdown', label: 'Max drawdown', fmt: (v) => fmtPercent(v), signed: true, winnerKey: 'best_drawdown' },
        { key: 'up_day_percent', label: 'Up-day %', fmt: (v) => fmtPercent(v, 1) },
        { key: 'latest_rsi', label: 'RSI (14)', fmt: (v) => fmtNumber(v) },
    ];

    function setCsState(kind, title, message) {
        if (!els.csState) return;
        els.csState.className = kind ? `state state--${kind}` : 'state';
        els.csState.querySelector('.state__title').textContent = title;
        els.csState.querySelector('.state__message').textContent = message || '';
        els.csState.hidden = false;
    }

    function hideCsState() {
        if (els.csState) els.csState.hidden = true;
    }

    function showCsFormError(message) {
        if (!els.csFormError) return;
        els.csFormError.textContent = message;
        els.csFormError.hidden = !message;
    }

    function setCsBusy(busy) {
        if (!els.csCompareBtn) return;
        els.csCompareBtn.disabled = busy;
        els.csCompareBtn.textContent = busy ? 'Comparing…' : 'Compare';
    }

    function clearCompareStocksResults() {
        CS_CHART_KEYS.forEach((key) => {
            safePurge($(`chart-${key}`));
            const node = $(`chart-${key}`);
            const emptyNode = $(`empty-${key}`);
            if (node) node.hidden = false;
            if (emptyNode) emptyNode.hidden = true;
        });
        if (els.csWinners) els.csWinners.replaceChildren();
        if (els.csTableHead) els.csTableHead.replaceChildren();
        if (els.csTableBody) els.csTableBody.replaceChildren();
        if (els.csInterpretation) {
            els.csInterpretation.textContent = '';
            els.csInterpretation.hidden = true;
        }
        if (els.csViewTitle) els.csViewTitle.textContent = '';
        if (els.csViewRange) els.csViewRange.textContent = '';
        if (els.csResults) els.csResults.hidden = true;
        compareStocks.data = null;
        compareStocks.request = null;
    }

    function renderCompareStocksChips() {
        if (!els.csSymbolList) return;
        const nodes = compareStocks.symbols.map((sym, idx) => {
            const chip = el('span', 'chip');
            chip.appendChild(el('span', '', sym));
            const rm = el('button', 'chip__remove', '×');
            rm.type = 'button';
            rm.dataset.removeIndex = String(idx);
            rm.setAttribute('aria-label', `Remove ${sym}`);
            chip.appendChild(rm);
            return chip;
        });
        els.csSymbolList.replaceChildren(...nodes);

        const count = compareStocks.symbols.length;
        if (els.csSymbolCount) els.csSymbolCount.textContent = `${count} / ${MAX_COMPARE_STOCKS}`;
        const atMax = count >= MAX_COMPARE_STOCKS;
        if (els.csAddBtn) els.csAddBtn.disabled = atMax;
        if (els.csSymbolInput) {
            els.csSymbolInput.disabled = atMax;
            els.csSymbolInput.placeholder = atMax ? 'Maximum 5 stocks reached' : 'Add symbol, e.g. INFY.NS';
        }
    }

    function addCompareSymbols(rawInput) {
        const tokens = (rawInput || '')
            .split(/[\s,]+/)
            .map((s) => s.trim().toUpperCase())
            .filter(Boolean);

        if (!tokens.length) {
            showCsFormError('Enter a stock symbol to add.');
            return;
        }

        const existing = new Set(compareStocks.symbols.map((s) => s.trim().toUpperCase()));
        const toAdd = [];
        for (const sym of tokens) {
            if (existing.has(sym)) {
                showCsFormError(`${sym} is already in the comparison list.`);
                return;
            }
            if (compareStocks.symbols.length + toAdd.length >= MAX_COMPARE_STOCKS) {
                showCsFormError(`You can compare at most ${MAX_COMPARE_STOCKS} stocks at once.`);
                return;
            }
            existing.add(sym);
            toAdd.push(sym);
        }

        compareStocks.symbols.push(...toAdd);
        if (els.csSymbolInput) els.csSymbolInput.value = '';
        showCsFormError('');
        renderCompareStocksChips();
    }

    function removeCompareSymbol(index) {
        if (index < 0 || index >= compareStocks.symbols.length) return;
        compareStocks.symbols.splice(index, 1);
        showCsFormError('');
        renderCompareStocksChips();
    }

    function applyCsPreset(months) {
        const range = computePresetDateRange(months);
        if (els.csStartDate) els.csStartDate.value = range.start;
        if (els.csEndDate) els.csEndDate.value = range.end;
        if (els.csPresets) {
            els.csPresets.querySelectorAll('[data-cs-months]').forEach((btn) => {
                const active = Number(btn.dataset.csMonths) === months;
                btn.classList.toggle('is-active', active);
                btn.setAttribute('aria-pressed', String(active));
            });
        }
        showCsFormError('');
    }

    function clearCsPresetActive() {
        if (!els.csPresets) return;
        els.csPresets.querySelectorAll('[data-cs-months]').forEach((btn) => {
            btn.classList.remove('is-active');
            btn.setAttribute('aria-pressed', 'false');
        });
    }

    function renderCompareStocksWinners(stocks, comparison) {
        const c = comparison || {};
        const pick = (sym, field) => (sym && stocks[sym] ? stocks[sym][field] : null);

        const cards = [
            {
                label: 'Highest return',
                value: c.highest_return || NA,
                tone: c.highest_return ? toneClass(pick(c.highest_return, 'total_return_percent')) : 'is-muted',
                hint: c.highest_return
                    ? `Total return ${fmtPercent(pick(c.highest_return, 'total_return_percent'), 2, true)}`
                    : 'Not available for this range',
                lead: true,
            },
            {
                label: 'Lowest volatility',
                value: c.lowest_volatility || NA,
                tone: c.lowest_volatility ? '' : 'is-muted',
                hint: c.lowest_volatility
                    ? `Daily σ ${fmtPercent(pick(c.lowest_volatility, 'volatility'))}`
                    : 'Needs at least 2 daily returns',
            },
            {
                label: 'Best drawdown',
                value: c.best_drawdown || NA,
                tone: c.best_drawdown ? '' : 'is-muted',
                hint: c.best_drawdown
                    ? `Max drawdown ${fmtPercent(pick(c.best_drawdown, 'max_drawdown'))}`
                    : 'Not available for this range',
            },
            {
                label: 'Highest Sharpe',
                value: c.highest_sharpe_ratio || NA,
                tone: c.highest_sharpe_ratio ? toneClass(pick(c.highest_sharpe_ratio, 'sharpe_ratio')) : 'is-muted',
                hint: c.highest_sharpe_ratio
                    ? `Sharpe ${fmtNumber(pick(c.highest_sharpe_ratio, 'sharpe_ratio'))}`
                    : 'Not enough variance or data',
            },
        ];

        els.csWinners.replaceChildren(...cards.map(kpiCard));
    }

    function renderCompareStocksTable() {
        if (!compareStocks.data || !els.csTableHead || !els.csTableBody) return;
        const { stocks, comparison } = compareStocks.data;
        const comp = comparison || {};

        const headRow = el('tr');
        CS_COLUMNS.forEach((col) => {
            const th = el('th');
            const isSorted = compareStocks.sortKey === col.key;
            if (isSorted) {
                th.setAttribute('aria-sort', compareStocks.sortDir === 'asc' ? 'ascending' : 'descending');
            }
            const arrow = isSorted ? (compareStocks.sortDir === 'asc' ? ' ↑' : ' ↓') : '';
            const btn = el('button', isSorted ? 'sort-btn is-sorted' : 'sort-btn', `${col.label}${arrow}`);
            btn.type = 'button';
            btn.dataset.sortKey = col.key;
            th.appendChild(btn);
            headRow.appendChild(th);
        });
        els.csTableHead.replaceChildren(headRow);

        const rawRows = Object.entries(stocks).map(([symbol, summary]) => ({ symbol, summary: summary || {} }));
        const sortedRows = sortComparisonRows(rawRows, compareStocks.sortKey, compareStocks.sortDir);

        const bodyRows = sortedRows.map(({ symbol, summary }) => {
            const tr = el('tr');
            CS_COLUMNS.forEach((col) => {
                if (col.key === 'symbol') {
                    tr.appendChild(el('td', 'data-table__symbol', symbol));
                    return;
                }
                const val = summary[col.key];
                const isWinner = Boolean(col.winnerKey && comp[col.winnerKey] === symbol && toNum(val) !== null);
                const classes = [];
                if (col.signed) {
                    const tone = toneClass(val);
                    if (tone) classes.push(tone);
                } else if (toNum(val) === null) {
                    classes.push('is-muted');
                }
                if (isWinner) classes.push('is-winner');
                tr.appendChild(el('td', classes.join(' '), col.fmt(val)));
            });
            return tr;
        });
        els.csTableBody.replaceChildren(...bodyRows);
    }

    function drawCompareBarChart(key, isAvailable, unavailableMessage, build) {
        const node = $(`chart-${key}`);
        const emptyNode = $(`empty-${key}`);
        safePurge(node);

        const showMessage = (msg) => {
            if (node) node.hidden = true;
            if (emptyNode) {
                emptyNode.textContent = msg;
                emptyNode.hidden = false;
            }
        };

        if (typeof Plotly === 'undefined') {
            showMessage('The chart library could not be loaded. Check your connection and reload.');
            return;
        }
        if (!isAvailable) {
            showMessage(unavailableMessage);
            return;
        }

        if (node) node.hidden = false;
        if (emptyNode) emptyNode.hidden = true;
        try {
            const { data, layout } = build();
            Plotly.newPlot(node, data, layout, PLOT_CONFIG);
        } catch (err) {
            console.error(`Failed to render ${key} chart`, err);
            showMessage('This chart could not be rendered.');
        }
    }

    function renderCompareStocksCharts(stocks) {
        const symbols = Object.keys(stocks);
        const metricSeries = (field) => symbols.map((sym) => toNum(stocks[sym] && stocks[sym][field]));

        const totalRet = metricSeries('total_return_percent');
        const cagr = metricSeries('annualized_return_percent');
        const maxDd = metricSeries('max_drawdown');
        const hasReturns = hasValues(totalRet) || hasValues(cagr) || hasValues(maxDd);

        const catXAxis = {
            type: 'category',
            showgrid: false,
            zeroline: false,
            showline: true,
            linecolor: COLORS.axis,
            tickfont: { size: 11, color: COLORS.muted },
        };

        drawCompareBarChart('cs-returns', hasReturns, 'Return and drawdown metrics are unavailable for this range.', () => {
            const traces = [];
            if (hasValues(totalRet)) {
                traces.push({
                    type: 'bar', x: symbols, y: totalRet, name: 'Total return',
                    marker: { color: COLORS.accent },
                    hovertemplate: '%{x} · Total return: %{y:.2f}%<extra></extra>',
                });
            }
            if (hasValues(cagr)) {
                traces.push({
                    type: 'bar', x: symbols, y: cagr, name: 'CAGR',
                    marker: { color: COLORS.up },
                    hovertemplate: '%{x} · CAGR: %{y:.2f}%<extra></extra>',
                });
            }
            if (hasValues(maxDd)) {
                traces.push({
                    type: 'bar', x: symbols, y: maxDd, name: 'Max drawdown',
                    marker: { color: COLORS.down },
                    hovertemplate: '%{x} · Max drawdown: %{y:.2f}%<extra></extra>',
                });
            }
            return {
                data: traces,
                layout: baseLayout({
                    barmode: 'group',
                    hovermode: 'closest',
                    xaxis: catXAxis,
                    yaxis: yAxis(Object.assign({ ticksuffix: '%' }, zeroLine)),
                }),
            };
        });

        const sharpe = metricSeries('sharpe_ratio');
        const sortino = metricSeries('sortino_ratio');
        const calmar = metricSeries('calmar_ratio');
        const hasRatios = hasValues(sharpe) || hasValues(sortino) || hasValues(calmar);

        drawCompareBarChart(
            'cs-ratios',
            hasRatios,
            'Risk-adjusted ratios are unavailable for this range (requires sufficient return variance or 30+ days for Calmar).',
            () => {
                const traces = [];
                if (hasValues(sharpe)) {
                    traces.push({
                        type: 'bar', x: symbols, y: sharpe, name: 'Sharpe',
                        marker: { color: COLORS.accent },
                        hovertemplate: '%{x} · Sharpe: %{y:.2f}<extra></extra>',
                    });
                }
                if (hasValues(sortino)) {
                    traces.push({
                        type: 'bar', x: symbols, y: sortino, name: 'Sortino',
                        marker: { color: COLORS.violet },
                        hovertemplate: '%{x} · Sortino: %{y:.2f}<extra></extra>',
                    });
                }
                if (hasValues(calmar)) {
                    traces.push({
                        type: 'bar', x: symbols, y: calmar, name: 'Calmar',
                        marker: { color: COLORS.amber },
                        hovertemplate: '%{x} · Calmar: %{y:.2f}<extra></extra>',
                    });
                }
                return {
                    data: traces,
                    layout: baseLayout({
                        barmode: 'group',
                        hovermode: 'closest',
                        xaxis: catXAxis,
                        yaxis: yAxis(zeroLine),
                    }),
                };
            }
        );
    }

    function renderCompareStocks(body, request) {
        const stocks = body && body.stocks && typeof body.stocks === 'object' ? body.stocks : null;
        const symbols = stocks ? Object.keys(stocks) : [];
        if (!symbols.length) {
            clearCompareStocksResults();
            setCsState('empty', 'No comparison data returned', 'Try a different date range or stock selection.');
            return;
        }

        compareStocks.data = { stocks, comparison: body.comparison || {} };
        compareStocks.request = request;

        els.csViewTitle.textContent = symbols.join(' · ');
        els.csViewRange.textContent = `${fmtDateKey(request.start)} – ${fmtDateKey(request.end)}`;

        const interp = body.comparison && typeof body.comparison.interpretation === 'string'
            ? body.comparison.interpretation.trim()
            : '';
        if (interp) {
            els.csInterpretation.textContent = interp;
            els.csInterpretation.hidden = false;
        } else {
            els.csInterpretation.textContent = '';
            els.csInterpretation.hidden = true;
        }

        renderCompareStocksWinners(stocks, body.comparison);
        renderCompareStocksTable();

        hideCsState();
        els.csResults.hidden = false; // must be visible before Plotly measures containers
        renderCompareStocksCharts(stocks);
    }

    async function loadCompareStocks() {
        const parsed = validateCompareStocksRequest({
            symbols: compareStocks.symbols,
            start: els.csStartDate ? els.csStartDate.value : '',
            end: els.csEndDate ? els.csEndDate.value : '',
        });
        if (parsed.error) {
            showCsFormError(parsed.error);
            return;
        }
        showCsFormError('');
        const request = parsed.request;
        const url = buildCompareStocksUrl(request);
        const slot = viewRequests['compare-stocks'];

        if (slot.inflight && slot.inflight.url === url) return;
        if (slot.inflight) slot.inflight.controller.abort();

        const token = ++slot.seq;
        const controller = new AbortController();
        slot.inflight = { url, controller };
        compareStocks.aborted = false;

        clearCompareStocksResults();
        setCsState(
            'loading',
            `Comparing ${request.symbols.join(', ')}…`,
            `${fmtDateKey(request.start)} – ${fmtDateKey(request.end)}`
        );
        setCsBusy(true);

        try {
            const response = await fetch(url, { signal: controller.signal, headers: { Accept: 'application/json' } });
            let body = null;
            let parsedOk = true;
            try {
                body = await response.json();
            } catch (_) {
                parsedOk = false;
            }
            if (token !== slot.seq || app.activeView !== 'compare-stocks') return;

            if (!response.ok) {
                const err = new Error(extractDetail(parsedOk ? body : null, response.status));
                err.isApi = true;
                throw err;
            }
            if (!parsedOk || !body || typeof body !== 'object' || !body.stocks || typeof body.stocks !== 'object') {
                const err = new Error('The server returned an unexpected response.');
                err.isApi = true;
                throw err;
            }
            renderCompareStocks(body, request);
        } catch (err) {
            if (token !== slot.seq || (err && err.name === 'AbortError') || app.activeView !== 'compare-stocks') return;
            console.error('Failed to compare stocks', err);
            clearCompareStocksResults();
            const message = err && err.isApi
                ? err.message
                : (err instanceof TypeError
                    ? 'Could not reach the server. Check your connection and try again.'
                    : 'Something went wrong while displaying the comparison.');
            setCsState('error', 'Could not compare stocks', message);
        } finally {
            if (token === slot.seq) {
                slot.inflight = null;
                setCsBusy(false);
            }
        }
    }

    // ---------------- Events ----------------

    function bindEvents() {
        if (els.modeSwitcher) {
            els.modeSwitcher.addEventListener('click', (ev) => {
                const btn = ev.target.closest('[data-view]');
                if (!btn) return;
                setView(btn.dataset.view);
            });
        }

        // Enter in the symbol field and the Load button both submit this form.
        els.form.addEventListener('submit', (ev) => {
            ev.preventDefault();
            loadStock();
        });

        els.periodGroup.addEventListener('click', (ev) => {
            const btn = ev.target.closest('[data-period]');
            if (!btn) return;
            const mode = btn.dataset.period;
            setMode(mode);
            if (mode === 'custom') {
                els.startDate.focus();
            } else {
                loadStock();
            }
        });

        els.applyRange.addEventListener('click', loadStock);
        [els.startDate, els.endDate].forEach((input) => {
            input.addEventListener('keydown', (ev) => {
                if (ev.key === 'Enter') {
                    ev.preventDefault();
                    loadStock();
                }
            });
        });

        document.querySelectorAll('[data-chart-mode]').forEach((btn) => {
            btn.addEventListener('click', () => {
                if (btn.disabled || !app.series) return;
                app.chartMode = btn.dataset.chartMode;
                syncChartControls();
                renderPrice();
            });
        });

        els.toggleBands.addEventListener('change', () => {
            app.showBands = els.toggleBands.checked;
            if (app.series) renderPrice();
        });

        // Compare Stocks events
        if (els.csAddForm) {
            els.csAddForm.addEventListener('submit', (ev) => {
                ev.preventDefault();
                addCompareSymbols(els.csSymbolInput ? els.csSymbolInput.value : '');
            });
        }

        if (els.csSymbolList) {
            els.csSymbolList.addEventListener('click', (ev) => {
                const btn = ev.target.closest('[data-remove-index]');
                if (!btn) return;
                removeCompareSymbol(Number(btn.dataset.removeIndex));
            });
        }

        if (els.csPresets) {
            els.csPresets.addEventListener('click', (ev) => {
                const btn = ev.target.closest('[data-cs-months]');
                if (!btn) return;
                applyCsPreset(Number(btn.dataset.csMonths));
            });
        }

        [els.csStartDate, els.csEndDate].forEach((input) => {
            if (!input) return;
            input.addEventListener('change', clearCsPresetActive);
            input.addEventListener('keydown', (ev) => {
                if (ev.key === 'Enter') {
                    ev.preventDefault();
                    loadCompareStocks();
                }
            });
        });

        if (els.csCompareBtn) {
            els.csCompareBtn.addEventListener('click', loadCompareStocks);
        }

        if (els.csTableHead) {
            els.csTableHead.addEventListener('click', (ev) => {
                const btn = ev.target.closest('[data-sort-key]');
                if (!btn) return;
                const key = btn.dataset.sortKey;
                if (compareStocks.sortKey === key) {
                    compareStocks.sortDir = compareStocks.sortDir === 'asc' ? 'desc' : 'asc';
                } else {
                    compareStocks.sortKey = key;
                    compareStocks.sortDir = key === 'symbol' ? 'asc' : 'desc';
                }
                renderCompareStocksTable();
            });
        }
    }

    function init() {
        els.symbol.value = DEFAULT_SYMBOL;
        setMode(DEFAULT_PERIOD);
        renderCompareStocksChips();
        applyCsPreset(6);
        setView('single');
        bindEvents();
        loadStock();
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})(typeof window !== 'undefined' ? window : globalThis);
