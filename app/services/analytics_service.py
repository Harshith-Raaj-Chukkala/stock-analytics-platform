import math
import numpy as np
import pandas as pd

CALENDAR_DAYS_PER_YEAR = 365.25
MIN_CAGR_CALENDAR_DAYS = 30
TRADING_DAYS_PER_YEAR = 252
ZERO_TOLERANCE = 1e-12


def _finite_float(value) -> float | None:
    if (
        value is None
        or isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.number))
    ):
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return fval


def _finite_round(value, ndigits: int = 2) -> float | None:
    fval = _finite_float(value)
    if fval is None:
        return None
    return round(fval, ndigits)


def _clean_daily_returns_decimal(daily_returns_pct: pd.Series) -> np.ndarray:
    if not isinstance(daily_returns_pct, pd.Series):
        return np.array([], dtype="float64")
    coerced = pd.to_numeric(daily_returns_pct, errors="coerce")
    arr = coerced.to_numpy(dtype="float64", na_value=np.nan)
    finite_arr = arr[np.isfinite(arr)]
    return finite_arr / 100.0


def _validate_and_convert_daily_rf(risk_free_rate: float) -> float | None:
    rf = _finite_float(risk_free_rate)
    if rf is None or rf <= -1.0:
        return None
    try:
        daily_rf = math.pow(1.0 + rf, 1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(daily_rf):
        return None
    return daily_rf


def calculate_cagr(prices: pd.Series) -> float | None:
    """
    Calculate price-based Compound Annual Growth Rate (CAGR) as an unrounded decimal
    using actual elapsed calendar days (365.25 days/year) and a 30-calendar-day minimum span.
    """
    if not isinstance(prices, pd.Series) or not isinstance(
        prices.index, pd.DatetimeIndex
    ):
        return None

    coerced = pd.to_numeric(prices, errors="coerce")
    valid_mask = (~prices.index.isna()) & coerced.notna() & np.isfinite(coerced)
    valid_prices = coerced.loc[valid_mask]

    if len(valid_prices) < 2:
        return None

    start_price = _finite_float(valid_prices.iloc[0])
    end_price = _finite_float(valid_prices.iloc[-1])
    if (
        start_price is None
        or end_price is None
        or start_price <= 0.0
        or end_price <= 0.0
    ):
        return None

    start_ts = valid_prices.index[0]
    end_ts = valid_prices.index[-1]
    elapsed_calendar_days = (end_ts - start_ts).total_seconds() / 86400.0

    if (
        not math.isfinite(elapsed_calendar_days)
        or elapsed_calendar_days < MIN_CAGR_CALENDAR_DAYS
    ):
        return None

    try:
        price_ratio = end_price / start_price
        if not math.isfinite(price_ratio) or price_ratio <= 0.0:
            return None
        exponent = CALENDAR_DAYS_PER_YEAR / elapsed_calendar_days
        cagr = math.pow(price_ratio, exponent) - 1.0
    except (OverflowError, ValueError, ZeroDivisionError):
        return None

    if not math.isfinite(cagr):
        return None
    return float(cagr)


def calculate_annualized_volatility(
    daily_returns_pct: pd.Series,
) -> float | None:
    """
    Calculate annualized volatility as an unrounded percentage from percentage-point
    daily returns using sample standard deviation (ddof=1) and sqrt(252).
    """
    r_dec = _clean_daily_returns_decimal(daily_returns_pct)
    if len(r_dec) < 2:
        return None

    daily_std_dec = _finite_float(np.std(r_dec, ddof=1))
    if daily_std_dec is None or daily_std_dec < 0.0:
        return None
    if daily_std_dec <= ZERO_TOLERANCE:
        return 0.0

    ann_vol_pct = daily_std_dec * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
    if not math.isfinite(ann_vol_pct):
        return None
    return float(ann_vol_pct)


def calculate_sharpe_ratio(
    daily_returns_pct: pd.Series,
    risk_free_rate: float = 0.0,
) -> float | None:
    """
    Calculate annualized Sharpe Ratio from percentage-point daily returns and an
    annualized decimal risk-free rate (converted geometrically over 252 trading days).
    """
    daily_rf = _validate_and_convert_daily_rf(risk_free_rate)
    if daily_rf is None:
        return None

    r_dec = _clean_daily_returns_decimal(daily_returns_pct)
    if len(r_dec) < 2:
        return None

    excess = r_dec - daily_rf
    mean_excess = _finite_float(np.mean(excess))
    std_excess = _finite_float(np.std(excess, ddof=1))

    if (
        mean_excess is None
        or std_excess is None
        or std_excess <= ZERO_TOLERANCE
    ):
        return None

    sharpe = (mean_excess / std_excess) * math.sqrt(TRADING_DAYS_PER_YEAR)
    if not math.isfinite(sharpe):
        return None
    return float(sharpe)


def calculate_sortino_ratio(
    daily_returns_pct: pd.Series,
    risk_free_rate: float = 0.0,
) -> float | None:
    """
    Calculate annualized Sortino Ratio using target downside deviation across all
    valid daily return observations against the daily risk-free target rate.
    """
    daily_rf = _validate_and_convert_daily_rf(risk_free_rate)
    if daily_rf is None:
        return None

    r_dec = _clean_daily_returns_decimal(daily_returns_pct)
    if len(r_dec) < 2:
        return None

    excess = r_dec - daily_rf
    downside = np.minimum(0.0, excess)
    downside_sq_mean = _finite_float(np.mean(np.square(downside)))
    if downside_sq_mean is None or downside_sq_mean < 0.0:
        return None

    downside_deviation = math.sqrt(downside_sq_mean)
    mean_excess = _finite_float(np.mean(excess))

    if (
        mean_excess is None
        or not math.isfinite(downside_deviation)
        or downside_deviation <= ZERO_TOLERANCE
    ):
        return None

    sortino = (mean_excess / downside_deviation) * math.sqrt(
        TRADING_DAYS_PER_YEAR
    )
    if not math.isfinite(sortino):
        return None
    return float(sortino)


def calculate_calmar_ratio(
    cagr_decimal: float | None,
    max_drawdown_decimal: float | None,
) -> float | None:
    """
    Calculate Calmar Ratio from unrounded decimal CAGR and unrounded decimal maximum drawdown.
    """
    cagr_val = _finite_float(cagr_decimal)
    dd_val = _finite_float(max_drawdown_decimal)
    if cagr_val is None or dd_val is None:
        return None

    abs_dd = abs(dd_val)
    if abs_dd <= ZERO_TOLERANCE:
        return None

    calmar = cagr_val / abs_dd
    if not math.isfinite(calmar):
        return None
    return float(calmar)


def enrich_with_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of `data` enriched with Moving Average 20, MACD, Bollinger Bands,
    and RSI columns without mutating the caller's DataFrame.
    """
    df = data.copy()

    df["Moving Average 20"] = df["Close"].rolling(20).mean()

    df["EMA 12"] = df["Close"].ewm(span=12, adjust=False).mean()
    df["EMA 26"] = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = df["EMA 12"] - df["EMA 26"]
    df["Signal Line"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["Histogram"] = df["MACD"] - df["Signal Line"]

    df["Standard Deviation 20"] = df["Close"].rolling(window=20).std()
    df["Upper Band"] = df["Moving Average 20"] + (
        df["Standard Deviation 20"] * 2
    )
    df["Lower Band"] = df["Moving Average 20"] - (
        df["Standard Deviation 20"] * 2
    )
    df["Band Width"] = df["Upper Band"] - df["Lower Band"]

    gains = df["Daily Return"].clip(lower=0)
    losses = df["Daily Return"].clip(upper=0).abs()

    average_gain = gains.rolling(14).mean()
    average_loss = losses.rolling(14).mean()

    rs = average_gain / average_loss
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100)
    rsi = rsi.mask((average_loss == 0) & (average_gain == 0), 50)
    df["RSI"] = rsi

    return df


def calculate_summary(data: pd.DataFrame, risk_free_rate: float = 0.0) -> dict:
    df = enrich_with_technical_indicators(data)

    latest_price = df["Close"].iloc[-1]
    highest_price = df["Close"].max()
    lowest_price = df["Close"].min()
    average_price = df["Close"].mean()
    highest_volume = df["Volume"].max()
    first_close = df["Close"].iloc[0]
    last_close = df["Close"].iloc[-1]

    daily_returns = df["Daily Return"].dropna()
    daily_returns = daily_returns[np.isfinite(daily_returns)]

    running_peak = df["Close"].cummax()
    drawdown = (df["Close"] - running_peak) / running_peak * 100
    max_drawdown = _finite_float(drawdown.min())

    if daily_returns.empty:
        average_daily_return = None
    else:
        average_daily_return = _finite_float(daily_returns.mean())

    if len(daily_returns) > 0:
        up_days = int((daily_returns > 0).sum())
        down_days = int((daily_returns < 0).sum())
        unchanged_days = int((daily_returns == 0).sum())

        total_valid_days = len(daily_returns)
        up_day_percent = _finite_round((up_days / total_valid_days) * 100, 2)
        down_day_percent = _finite_round(
            (down_days / total_valid_days) * 100, 2
        )
        unchanged_day_percent = _finite_round(
            (unchanged_days / total_valid_days) * 100, 2
        )
    else:
        up_days = None
        down_days = None
        unchanged_days = None

        up_day_percent = None
        down_day_percent = None
        unchanged_day_percent = None

    valid_rsi = df["RSI"].dropna()

    if valid_rsi.empty:
        latest_rsi = None
        rsi_interpretation = None
    else:
        latest_rsi = _finite_float(valid_rsi.iloc[-1])

        if latest_rsi is None:
            rsi_interpretation = None
        elif latest_rsi > 70:
            rsi_interpretation = "Very strong upward momentum"
        elif latest_rsi > 55:
            rsi_interpretation = "Strong upward momentum"
        elif latest_rsi >= 45:
            rsi_interpretation = "Neutral momentum"
        elif latest_rsi >= 30:
            rsi_interpretation = "Weak downward momentum"
        else:
            rsi_interpretation = "Strong downward momentum"

    valid_macd = df.dropna(subset=["MACD", "Signal Line"])

    if valid_macd.empty:
        latest_macd = None
        latest_signal = None
        latest_histogram = None
        macd_interpretation = None
    else:
        latest_macd = _finite_float(valid_macd["MACD"].iloc[-1])
        latest_signal = _finite_float(valid_macd["Signal Line"].iloc[-1])
        latest_histogram = _finite_float(valid_macd["Histogram"].iloc[-1])

        prev_histogram = (
            _finite_float(valid_macd["Histogram"].iloc[-2])
            if len(valid_macd) > 1
            else None
        )

        if latest_macd is None or latest_signal is None:
            macd_interpretation = None
        elif latest_macd > latest_signal:
            if (
                prev_histogram is not None
                and latest_histogram is not None
                and prev_histogram < 0
                and latest_histogram > 0
            ):
                macd_interpretation = "Bullish crossover - momentum turning up"
            else:
                macd_interpretation = "Bullish - MACD above signal"
        elif latest_macd < latest_signal:
            if (
                prev_histogram is not None
                and latest_histogram is not None
                and prev_histogram > 0
                and latest_histogram < 0
            ):
                macd_interpretation = (
                    "Bearish crossover - momentum turning down"
                )
            else:
                macd_interpretation = "Bearish - MACD below signal"
        else:
            macd_interpretation = "Neutral - MACD equals signal"

    valid_bollinger = df.dropna(
        subset=["Upper Band", "Lower Band", "Band Width"]
    )

    if valid_bollinger.empty:
        latest_upper_band = None
        latest_lower_band = None
        latest_band_width = None
        prev_band_width = None
        bollinger_interpretation = None
        bandwidth_interpretation = None
    else:
        latest_upper_band = _finite_float(
            valid_bollinger["Upper Band"].iloc[-1]
        )
        latest_lower_band = _finite_float(
            valid_bollinger["Lower Band"].iloc[-1]
        )
        latest_band_width = _finite_float(
            valid_bollinger["Band Width"].iloc[-1]
        )

        prev_band_width = (
            _finite_float(valid_bollinger["Band Width"].iloc[-2])
            if len(valid_bollinger) > 1
            else None
        )

        if latest_upper_band is None or latest_lower_band is None:
            bollinger_interpretation = None
        elif latest_price > latest_upper_band:
            bollinger_interpretation = (
                "Unusually high relative to recent volatility - "
                "potential overbought"
            )
        elif latest_price < latest_lower_band:
            bollinger_interpretation = (
                "Unusually low relative to recent volatility - "
                "potential oversold"
            )
        else:
            bollinger_interpretation = (
                "Price within bands - within recent volatility range"
            )

        if prev_band_width is None or latest_band_width is None:
            bandwidth_interpretation = None
        elif latest_band_width > prev_band_width:
            bandwidth_interpretation = (
                "Bands expanding - volatility increasing"
            )
        elif latest_band_width < prev_band_width:
            bandwidth_interpretation = (
                "Bands contracting - volatility decreasing"
            )
        else:
            bandwidth_interpretation = "Bands stable - volatility unchanged"

    total_return = (last_close - first_close) / first_close * 100

    if len(daily_returns) < 2:
        volatility = None
    else:
        volatility = _finite_float(daily_returns.std())

    cagr_decimal = calculate_cagr(df["Close"])
    annualized_return_percent = (
        _finite_round(cagr_decimal * 100.0, 2)
        if cagr_decimal is not None
        else None
    )
    annualized_volatility = _finite_round(
        calculate_annualized_volatility(df["Daily Return"]), 2
    )
    sharpe_ratio = _finite_round(
        calculate_sharpe_ratio(
            df["Daily Return"], risk_free_rate=risk_free_rate
        ),
        2,
    )
    sortino_ratio = _finite_round(
        calculate_sortino_ratio(
            df["Daily Return"], risk_free_rate=risk_free_rate
        ),
        2,
    )
    max_drawdown_decimal = (
        (max_drawdown / 100.0) if max_drawdown is not None else None
    )
    calmar_ratio = _finite_round(
        calculate_calmar_ratio(cagr_decimal, max_drawdown_decimal),
        2,
    )

    return {
        "latest_price": _finite_float(latest_price),
        "highest_price": _finite_float(highest_price),
        "lowest_price": _finite_float(lowest_price),
        "average_close": _finite_float(average_price),
        "highest_volume": int(highest_volume),
        "total_return_percent": _finite_round(total_return, 2),
        "annualized_return_percent": annualized_return_percent,
        "average_daily_return": _finite_round(average_daily_return, 2),
        "volatility": _finite_round(volatility, 2),
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "calmar_ratio": calmar_ratio,
        "max_drawdown": _finite_round(max_drawdown, 2),
        "latest_rsi": _finite_round(latest_rsi, 2),
        "rsi_interpretation": (
            rsi_interpretation if rsi_interpretation is not None else None
        ),
        "latest_macd": _finite_round(latest_macd, 2),
        "latest_signal": _finite_round(latest_signal, 2),
        "latest_histogram": _finite_round(latest_histogram, 2),
        "macd_interpretation": (
            macd_interpretation if macd_interpretation is not None else None
        ),
        "latest_upper_band": _finite_round(latest_upper_band, 2),
        "latest_lower_band": _finite_round(latest_lower_band, 2),
        "latest_band_width": _finite_round(latest_band_width, 2),
        "bollinger_interpretation": bollinger_interpretation,
        "bandwidth_interpretation": (
            bandwidth_interpretation
            if bandwidth_interpretation is not None
            else None
        ),
        "up_days": up_days,
        "down_days": down_days,
        "unchanged_days": unchanged_days,
        "up_day_percent": up_day_percent,
        "down_day_percent": down_day_percent,
        "unchanged_day_percent": unchanged_day_percent,
    }


def compare_summaries(summary_a, summary_b):
    comparison = {}

    if (
        summary_a.get("total_return_percent") is not None
        and summary_b.get("total_return_percent") is not None
    ):
        comparison["total_return_difference"] = _finite_round(
            summary_b["total_return_percent"]
            - summary_a["total_return_percent"],
            2,
        )
    else:
        comparison["total_return_difference"] = None

    if (
        summary_a.get("annualized_return_percent") is not None
        and summary_b.get("annualized_return_percent") is not None
    ):
        comparison["annualized_return_difference"] = _finite_round(
            summary_b["annualized_return_percent"]
            - summary_a["annualized_return_percent"],
            2,
        )
    else:
        comparison["annualized_return_difference"] = None

    if (
        summary_a.get("average_daily_return") is not None
        and summary_b.get("average_daily_return") is not None
    ):
        comparison["average_daily_return_difference"] = _finite_round(
            summary_b["average_daily_return"]
            - summary_a["average_daily_return"],
            2,
        )
    else:
        comparison["average_daily_return_difference"] = None

    if (
        summary_a.get("volatility") is not None
        and summary_b.get("volatility") is not None
    ):
        comparison["volatility_difference"] = _finite_round(
            summary_b["volatility"] - summary_a["volatility"],
            2,
        )
    else:
        comparison["volatility_difference"] = None

    if (
        summary_a.get("max_drawdown") is not None
        and summary_b.get("max_drawdown") is not None
    ):
        comparison["max_drawdown_difference"] = _finite_round(
            summary_b["max_drawdown"] - summary_a["max_drawdown"],
            2,
        )
    else:
        comparison["max_drawdown_difference"] = None

    if (
        summary_a.get("sharpe_ratio") is not None
        and summary_b.get("sharpe_ratio") is not None
    ):
        comparison["sharpe_ratio_difference"] = _finite_round(
            summary_b["sharpe_ratio"] - summary_a["sharpe_ratio"],
            2,
        )
    else:
        comparison["sharpe_ratio_difference"] = None

    return comparison


def compare_stock_summaries(summaries):
    comparison = {}

    valid_returns = {
        symbol: summary["total_return_percent"]
        for symbol, summary in summaries.items()
        if summary.get("total_return_percent") is not None
    }

    valid_average_returns = {
        symbol: summary["average_daily_return"]
        for symbol, summary in summaries.items()
        if summary.get("average_daily_return") is not None
    }

    valid_volatility = {
        symbol: summary["volatility"]
        for symbol, summary in summaries.items()
        if summary.get("volatility") is not None
    }

    valid_drawdown = {
        symbol: summary["max_drawdown"]
        for symbol, summary in summaries.items()
        if summary.get("max_drawdown") is not None
    }

    valid_sharpe = {
        symbol: summary["sharpe_ratio"]
        for symbol, summary in summaries.items()
        if _finite_float(summary.get("sharpe_ratio")) is not None
    }

    comparison["highest_return"] = (
        max(valid_returns, key=valid_returns.get) if valid_returns else None
    )

    comparison["highest_average_daily_return"] = (
        max(valid_average_returns, key=valid_average_returns.get)
        if valid_average_returns
        else None
    )

    comparison["lowest_volatility"] = (
        min(valid_volatility, key=valid_volatility.get)
        if valid_volatility
        else None
    )

    comparison["best_drawdown"] = (
        max(valid_drawdown, key=valid_drawdown.get) if valid_drawdown else None
    )

    comparison["highest_sharpe_ratio"] = (
        max(valid_sharpe, key=valid_sharpe.get) if valid_sharpe else None
    )

    if (
        comparison["highest_return"]
        and comparison["lowest_volatility"]
        and comparison["best_drawdown"]
    ):
        comparison["interpretation"] = (
            f"{comparison['highest_return']} had the highest return, while "
            f"{comparison['lowest_volatility']} had the lowest volatility and "
            f"{comparison['best_drawdown']} had the best drawdown."
        )
    else:
        comparison["interpretation"] = None

    return comparison
