import math
import numpy as np
import pandas as pd
import pytest

from app.services.analytics_service import (
    calculate_annualized_volatility,
    calculate_cagr,
    calculate_calmar_ratio,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_summary,
    compare_stock_summaries,
    compare_summaries,
)
from app.services.stock_service import calculate_daily_returns


def make_price_df(closes: list[float], volumes: list[int] | None = None) -> pd.DataFrame:
    """Build a deterministic OHLCV DataFrame indexed by business dates."""
    if volumes is None:
        volumes = [1000] * len(closes)

    dates = pd.date_range(start="2025-01-01", periods=len(closes), freq="B")
    df = pd.DataFrame(
        {
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": [float(c) for c in closes],
            "Volume": volumes,
        },
        index=dates,
    )
    df.index.name = "Date"
    return calculate_daily_returns(df)


def test_calculate_summary_core_price_return_and_drawdown_metrics():
    # 5 trading days:
    # Prices: 100 -> 120 (+20%) -> 90 (-25%) -> 90 (0%) -> 110 (+22.2222%)
    # Peak reaches 120 on day 2, drops to 90 on day 3 -> max drawdown = (90 - 120) / 120 = -25.0%
    # Total return = (110 - 100) / 100 = +10.0%
    df = make_price_df(
        closes=[100.0, 120.0, 90.0, 90.0, 110.0],
        volumes=[1000, 2500, 1500, 1200, 1800],
    )

    summary = calculate_summary(df)

    assert summary["latest_price"] == 110.0
    assert summary["highest_price"] == 120.0
    assert summary["lowest_price"] == 90.0
    assert summary["average_close"] == pytest.approx(102.0)
    assert summary["highest_volume"] == 2500

    assert summary["total_return_percent"] == 10.0
    # Mean of [20.0, -25.0, 0.0, 22.22222222222222] = 4.305555... -> rounded to 4.31
    assert summary["average_daily_return"] == 4.31
    # Sample std (ddof=1) of [20.0, -25.0, 0.0, 22.22222222222222] = 21.9444... -> rounded to 21.94
    assert summary["volatility"] == 21.94
    assert summary["max_drawdown"] == -25.0

    # 4 valid daily returns: 2 up, 1 down, 1 unchanged
    assert summary["up_days"] == 2
    assert summary["down_days"] == 1
    assert summary["unchanged_days"] == 1
    assert summary["up_day_percent"] == pytest.approx(50.0)
    assert summary["down_day_percent"] == pytest.approx(25.0)
    assert summary["unchanged_day_percent"] == pytest.approx(25.0)

    # Fewer than 14 daily returns and fewer than 20 closes -> RSI and Bollinger metrics are None
    assert summary["latest_rsi"] is None
    assert summary["rsi_interpretation"] is None
    assert summary["latest_upper_band"] is None
    assert summary["latest_lower_band"] is None
    assert summary["latest_band_width"] is None
    assert summary["bollinger_interpretation"] is None
    assert summary["bandwidth_interpretation"] is None


def test_calculate_summary_single_row_insufficient_data():
    df = make_price_df(closes=[150.0], volumes=[5000])

    summary = calculate_summary(df)

    assert summary["latest_price"] == 150.0
    assert summary["highest_price"] == 150.0
    assert summary["lowest_price"] == 150.0
    assert summary["average_close"] == 150.0
    assert summary["highest_volume"] == 5000
    assert summary["total_return_percent"] == 0.0
    assert summary["max_drawdown"] == 0.0

    # No valid daily returns on a 1-row DataFrame
    assert summary["average_daily_return"] is None
    assert summary["volatility"] is None
    assert summary["up_days"] is None
    assert summary["down_days"] is None
    assert summary["unchanged_days"] is None
    assert summary["up_day_percent"] is None
    assert summary["down_day_percent"] is None
    assert summary["unchanged_day_percent"] is None

    # Windowed indicators requiring 14 returns / 20 closes are None
    assert summary["latest_rsi"] is None
    assert summary["rsi_interpretation"] is None
    assert summary["latest_upper_band"] is None
    assert summary["latest_lower_band"] is None
    assert summary["latest_band_width"] is None
    assert summary["bollinger_interpretation"] is None
    assert summary["bandwidth_interpretation"] is None

    # EWM uses min_periods=0 by default, so EMA 12 == EMA 26 == 150.0 and MACD == 0.0
    assert summary["latest_macd"] == 0.0
    assert summary["latest_signal"] == 0.0
    assert summary["latest_histogram"] == 0.0
    assert summary["macd_interpretation"] == "Neutral - MACD equals signal"


def test_calculate_summary_rsi_all_gains_and_flat_series():
    # 15 closes produce 14 non-NaN Daily Return values (needed for rolling(14).mean())
    rising_closes = [100.0 + i * 2.0 for i in range(15)]
    rising_summary = calculate_summary(make_price_df(rising_closes))

    assert rising_summary["latest_rsi"] == 100.0
    assert rising_summary["rsi_interpretation"] == "Very strong upward momentum"

    # Flat prices -> all 14 daily returns are 0.0 -> average_gain == 0 and average_loss == 0 -> masked to 50
    flat_closes = [100.0] * 15
    flat_summary = calculate_summary(make_price_df(flat_closes))

    assert flat_summary["latest_rsi"] == 50.0
    assert flat_summary["rsi_interpretation"] == "Neutral momentum"


def test_calculate_summary_technical_indicators_on_25_days():
    # 25 days of alternating/trending prices so 20-day Bollinger Bands, 14-day RSI, and MACD are all populated
    closes = [
        100.0, 102.0, 101.0, 104.0, 103.0,
        106.0, 105.0, 108.0, 107.0, 110.0,
        109.0, 112.0, 111.0, 114.0, 113.0,
        116.0, 115.0, 118.0, 117.0, 120.0,
        119.0, 122.0, 121.0, 124.0, 125.0,
    ]
    df = make_price_df(closes)
    summary = calculate_summary(df)

    # Independently calculated Bollinger Bands on last 20 closes:
    # MA20 = 114.60, sample std = 6.0819 -> Upper = 126.76, Lower = 102.44, Band Width = 24.33
    assert summary["latest_upper_band"] == 126.76
    assert summary["latest_lower_band"] == 102.44
    assert summary["latest_band_width"] == 24.33
    assert summary["bollinger_interpretation"] == "Price within bands - within recent volatility range"
    assert summary["bandwidth_interpretation"] == "Bands contracting - volatility decreasing"

    # Independently calculated 14-day RSI (78.81) and MACD (12, 26, 9):
    # MACD = 5.24, Signal = 4.45, Histogram = 0.79
    assert summary["latest_rsi"] == 78.81
    assert summary["rsi_interpretation"] == "Very strong upward momentum"
    assert summary["latest_macd"] == 5.24
    assert summary["latest_signal"] == 4.45
    assert summary["latest_histogram"] == 0.79
    assert summary["macd_interpretation"] == "Bullish - MACD above signal"


def test_compare_summaries_differences_and_none_propagation():
    # Period A: 100 -> 105 -> 110 (+10.0% total return, avg daily return 4.88%, volatility 0.17%, 0.0% max drawdown)
    # Period B: 100 -> 120 -> 90 (-10.0% total return, avg daily return -2.5%, volatility 31.82%, -25.0% max drawdown)
    summary_a = calculate_summary(make_price_df([100.0, 105.0, 110.0]))
    summary_b = calculate_summary(make_price_df([100.0, 120.0, 90.0]))

    comparison = compare_summaries(summary_a, summary_b)

    # Difference is calculated as Period B - Period A
    assert comparison["total_return_difference"] == -20.0
    assert comparison["average_daily_return_difference"] == -7.38
    assert comparison["volatility_difference"] == 31.65
    assert comparison["max_drawdown_difference"] == -25.0

    # When one period has insufficient data (1 row -> average_daily_return and volatility are None),
    # those difference fields must return None while valid fields still compute.
    single_day_summary = calculate_summary(make_price_df([100.0]))
    partial_comparison = compare_summaries(single_day_summary, summary_b)

    assert partial_comparison["total_return_difference"] == -10.0
    assert partial_comparison["max_drawdown_difference"] == -25.0
    assert partial_comparison["average_daily_return_difference"] is None
    assert partial_comparison["volatility_difference"] is None


def test_compare_stock_summaries_rankings_and_missing_metric_fallback():
    # Stock A: steady gain (+10% total, low volatility, 0% drawdown)
    # Stock B: high gain with dip (+25% total, higher volatility, -10% drawdown)
    # Stock C: loss (-15% total, medium volatility, -20% drawdown)
    summaries = {
        "STOCK_A": {
            "total_return_percent": 10.0,
            "average_daily_return": 1.2,
            "volatility": 0.8,
            "max_drawdown": -2.0,
        },
        "STOCK_B": {
            "total_return_percent": 25.0,
            "average_daily_return": 3.1,
            "volatility": 4.5,
            "max_drawdown": -10.0,
        },
        "STOCK_C": {
            "total_return_percent": -15.0,
            "average_daily_return": -1.8,
            "volatility": 2.2,
            "max_drawdown": -20.0,
        },
    }

    result = compare_stock_summaries(summaries)

    assert result["highest_return"] == "STOCK_B"
    assert result["highest_average_daily_return"] == "STOCK_B"
    assert result["lowest_volatility"] == "STOCK_A"
    # best_drawdown uses max(), selecting the least negative drawdown (-2.0)
    assert result["best_drawdown"] == "STOCK_A"
    assert result["interpretation"] == (
        "STOCK_B had the highest return, while STOCK_A had the lowest volatility "
        "and STOCK_A had the best drawdown."
    )

    # If volatility is None for all stocks (e.g. 1-day range), lowest_volatility and interpretation are None
    no_vol_summaries = {
        "STOCK_A": {
            "total_return_percent": 0.0,
            "average_daily_return": None,
            "volatility": None,
            "max_drawdown": 0.0,
        },
        "STOCK_B": {
            "total_return_percent": 0.0,
            "average_daily_return": None,
            "volatility": None,
            "max_drawdown": 0.0,
        },
    }
    no_vol_result = compare_stock_summaries(no_vol_summaries)
    assert no_vol_result["highest_average_daily_return"] is None
    assert no_vol_result["lowest_volatility"] is None
    assert no_vol_result["interpretation"] is None


def test_calculate_cagr_calendar_math_30_day_boundary_and_edge_cases():
    # 1. Exact 4-year calendar span: 2021-01-01 to 2025-01-01 is 1461 days = 4 * 365.25 days
    # 100.0 -> 207.36 (1.20^4 = 2.0736) => exact CAGR = 0.20 (20.0%)
    four_year_prices = pd.Series(
        [100.0, 150.0, 207.36],
        index=pd.DatetimeIndex(["2021-01-01", "2023-01-01", "2025-01-01"], name="Date"),
    )
    assert calculate_cagr(four_year_prices) == pytest.approx(0.20, rel=1e-12)

    # 2. 90-calendar-day span (2025-01-01 to 2025-04-01 = 90 days): 100 -> 110
    # CAGR = (1.10 ** (365.25 / 90)) - 1 = 0.47236544...
    ninety_day_prices = pd.Series(
        [100.0, 105.0, 110.0],
        index=pd.DatetimeIndex(["2025-01-01", "2025-02-15", "2025-04-01"], name="Date"),
    )
    expected_90d = math.pow(1.10, 365.25 / 90.0) - 1.0
    assert calculate_cagr(ninety_day_prices) == pytest.approx(expected_90d, rel=1e-12)

    # 3. Exact 30-calendar-day boundary (2025-01-01 to 2025-01-31 = 30 days) -> valid
    thirty_day_prices = pd.Series(
        [100.0, 105.0],
        index=pd.DatetimeIndex(["2025-01-01", "2025-01-31"], name="Date"),
    )
    expected_30d = math.pow(1.05, 365.25 / 30.0) - 1.0
    assert calculate_cagr(thirty_day_prices) == pytest.approx(expected_30d, rel=1e-12)

    # 4. Under-30-calendar-day boundary (2025-01-01 to 2025-01-30 = 29 days) -> None
    twenty_nine_day_prices = pd.Series(
        [100.0, 105.0],
        index=pd.DatetimeIndex(["2025-01-01", "2025-01-30"], name="Date"),
    )
    assert calculate_cagr(twenty_nine_day_prices) is None

    # 5. Insufficient observations (< 2 valid prices) -> None
    assert calculate_cagr(pd.Series(dtype=float)) is None
    assert calculate_cagr(
        pd.Series([100.0], index=pd.DatetimeIndex(["2025-01-01"]))
    ) is None
    assert calculate_cagr(
        pd.Series([100.0, np.nan], index=pd.DatetimeIndex(["2025-01-01", "2025-03-01"]))
    ) is None

    # 6. Invalid / non-positive / non-finite prices -> None
    for start_p, end_p in [(0.0, 110.0), (-100.0, 110.0), (100.0, 0.0), (100.0, -5.0)]:
        bad_prices = pd.Series(
            [start_p, end_p],
            index=pd.DatetimeIndex(["2025-01-01", "2025-03-01"]),
        )
        assert calculate_cagr(bad_prices) is None

    # Leading/trailing NaN or Inf values are skipped to first/last valid finite observations
    padded_prices = pd.Series(
        [np.nan, 100.0, 105.0, np.inf],
        index=pd.DatetimeIndex(
            ["2020-01-01", "2021-01-01", "2025-01-01", "2026-01-01"]
        ),
    )
    assert calculate_cagr(padded_prices) == pytest.approx(
        math.pow(1.05, 365.25 / 1461.0) - 1.0, rel=1e-12
    )

    # 7. Invalid timestamps (RangeIndex, NaT index, zero/negative elapsed time) -> None
    assert calculate_cagr(pd.Series([100.0, 110.0], index=[0, 100])) is None
    assert calculate_cagr(
        pd.Series([100.0, 110.0], index=pd.DatetimeIndex(["2025-03-01", "2025-01-01"]))
    ) is None
    assert calculate_cagr(
        pd.Series([100.0, 110.0], index=pd.DatetimeIndex(["2025-01-01", pd.NaT]))
    ) is None

    # 8. Overflow protection on extreme growth ratio over 30 days -> None (never inf)
    overflow_prices = pd.Series(
        [1e-300, 1e300],
        index=pd.DatetimeIndex(["2025-01-01", "2025-01-31"]),
    )
    assert calculate_cagr(overflow_prices) is None


def test_calculate_annualized_volatility_hand_verified_and_edge_cases():
    # 1. Known series: [+1.0%, -1.0%, +1.0%, -1.0%]
    # In decimals: [0.01, -0.01, 0.01, -0.01], sample std (ddof=1) = 0.02 / sqrt(3)
    # Annualized volatility (%) = (0.02 / sqrt(3)) * sqrt(252) * 100 = 2 * sqrt(84) = 18.3303027798...
    returns_pct = pd.Series([1.0, -1.0, 1.0, -1.0])
    expected_vol = 2.0 * math.sqrt(84.0)
    assert calculate_annualized_volatility(returns_pct) == pytest.approx(
        expected_vol, rel=1e-12
    )

    # 2. Flat series (all 0.0% returns, >= 2 observations) -> 0.0 (not None)
    flat_returns = pd.Series([0.0, 0.0, 0.0, 0.0])
    assert calculate_annualized_volatility(flat_returns) == 0.0

    # 3. Insufficient observations (< 2 valid returns) -> None
    assert calculate_annualized_volatility(pd.Series(dtype=float)) is None
    assert calculate_annualized_volatility(pd.Series([1.5])) is None
    assert calculate_annualized_volatility(pd.Series([np.nan, 1.5, np.inf, -np.inf])) is None

    # 4. Non-finite values are filtered safely without contaminating valid observations
    noisy_returns = pd.Series([np.nan, 1.0, np.inf, -1.0, -np.inf, 1.0, -1.0])
    assert calculate_annualized_volatility(noisy_returns) == pytest.approx(
        expected_vol, rel=1e-12
    )


def test_calculate_sharpe_ratio_zero_and_nonzero_rf_and_edge_cases():
    # 1. Zero risk-free rate (rf = 0.0):
    # Returns in % points: [2.0, 0.0, 2.0, 0.0] -> decimals [0.02, 0.0, 0.02, 0.0]
    # Mean = 0.01, sample std (ddof=1) = 0.02 / sqrt(3)
    # Sharpe = (0.01 / (0.02 / sqrt(3))) * sqrt(252) = 0.5 * sqrt(756) = 13.74772708486752
    returns_pct = pd.Series([2.0, 0.0, 2.0, 0.0])
    expected_sharpe_rf0 = 0.5 * math.sqrt(756.0)
    assert calculate_sharpe_ratio(returns_pct, risk_free_rate=0.0) == pytest.approx(
        expected_sharpe_rf0, rel=1e-12
    )

    # 2. Non-zero risk-free rate (rf = 0.05 -> 5% annualized decimal):
    # daily_rf = (1.05 ** (1 / 252)) - 1
    # Note: shifting all returns by a constant daily_rf shifts the mean by -daily_rf
    # while leaving sample std unchanged!
    daily_rf = math.pow(1.05, 1.0 / 252.0) - 1.0
    expected_sharpe_rf5 = (
        (0.01 - daily_rf) / (0.02 / math.sqrt(3.0))
    ) * math.sqrt(252.0)
    assert calculate_sharpe_ratio(returns_pct, risk_free_rate=0.05) == pytest.approx(
        expected_sharpe_rf5, rel=1e-12
    )
    assert calculate_sharpe_ratio(returns_pct, risk_free_rate=0.05) < expected_sharpe_rf0

    # 3. Negative performance produces negative Sharpe
    neg_returns_pct = pd.Series([-2.0, 0.0, -2.0, 0.0])
    assert calculate_sharpe_ratio(neg_returns_pct, risk_free_rate=0.0) == pytest.approx(
        -expected_sharpe_rf0, rel=1e-12
    )

    # 4. Zero volatility (flat returns) and constant daily returns with floating-point noise -> None
    assert calculate_sharpe_ratio(pd.Series([0.0, 0.0, 0.0])) is None
    assert calculate_sharpe_ratio(pd.Series([1.0, 1.0, 1.0, 1.0])) is None
    # Constant 1% compound growth series whose pct_change() produces ~1e-14% float noise
    compounded_closes = pd.Series([100.0 * (1.01 ** i) for i in range(10)])
    noisy_const_returns = compounded_closes.pct_change() * 100.0
    assert calculate_sharpe_ratio(noisy_const_returns) is None

    # 5. Insufficient observations and invalid risk-free inputs -> None
    assert calculate_sharpe_ratio(pd.Series([1.0])) is None
    for bad_rf in [-1.0, -1.5, np.nan, np.inf, -np.inf, None, "0.05", True]:
        assert calculate_sharpe_ratio(returns_pct, risk_free_rate=bad_rf) is None


def test_calculate_sortino_ratio_all_observation_downside_formula_and_edge_cases():
    # 1. Deterministic hand-calculated case with EXACTLY ONE downside observation out of N=4:
    # Returns in % points: [2.0, 2.0, 2.0, -2.0] -> decimals [0.02, 0.02, 0.02, -0.02]
    # At rf = 0.0:
    #   mean_excess = (0.02 + 0.02 + 0.02 - 0.02) / 4 = 0.01
    #   downside = [0.0, 0.0, 0.0, -0.02]
    #   downside_deviation = sqrt((0 + 0 + 0 + 0.0004) / 4) = sqrt(0.0001) = 0.01
    #   Sortino = (0.01 / 0.01) * sqrt(252) = sqrt(252) = 15.874507866387544
    # (Notice: an incorrect negative_returns.std(ddof=1) implementation would return None/NaN here!)
    one_down_day_pct = pd.Series([2.0, 2.0, 2.0, -2.0])
    assert calculate_sortino_ratio(one_down_day_pct, risk_free_rate=0.0) == pytest.approx(
        math.sqrt(252.0), rel=1e-12
    )

    # 2. Mixed positive and negative returns (2 up, 2 down): [3.0, -1.0, 1.0, -3.0] (%)
    # Decimals: [0.03, -0.01, 0.01, -0.03] -> mean = 0.0
    # Negative mean case: [-3.0, -1.0, 1.0, -1.0] (%) -> decimals [-0.03, -0.01, 0.01, -0.01]
    # mean = -0.01; downside = [-0.03, -0.01, 0.0, -0.01]
    # downside_dev = sqrt((0.0009 + 0.0001 + 0.0 + 0.0001) / 4) = sqrt(0.0011 / 4)
    neg_series_pct = pd.Series([-3.0, -1.0, 1.0, -1.0])
    expected_down_dev = math.sqrt(0.0011 / 4.0)
    expected_neg_sortino = (-0.01 / expected_down_dev) * math.sqrt(252.0)
    assert calculate_sortino_ratio(neg_series_pct, risk_free_rate=0.0) == pytest.approx(
        expected_neg_sortino, rel=1e-12
    )

    # 3. No downside observations (varying positive returns [1.0%, 2.0%, 3.0%], rf=0.0):
    # Sortino is None (zero downside deviation), while Sharpe is valid positive
    all_pos_pct = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert calculate_sortino_ratio(all_pos_pct, risk_free_rate=0.0) is None
    assert calculate_sharpe_ratio(all_pos_pct, risk_free_rate=0.0) is not None

    # 4. Non-zero risk-free rate creates downside even when raw returns are positive:
    # At rf = 0.10 (10% annual), daily_rf = 1.10**(1/252) - 1 ≈ 0.000378286 (0.03783%)
    # Raw return of +0.01% (0.0001 decimal) is below daily_rf, so it counts as downside!
    sub_rf_pct = pd.Series([0.01, 0.10, 0.15, 0.20])
    daily_rf_10 = math.pow(1.10, 1.0 / 252.0) - 1.0
    r_dec = np.array([0.0001, 0.0010, 0.0015, 0.0020])
    excess = r_dec - daily_rf_10
    downside = np.minimum(0.0, excess)
    expected_sortino_rf10 = (
        np.mean(excess) / math.sqrt(np.mean(downside ** 2))
    ) * math.sqrt(252.0)
    assert calculate_sortino_ratio(sub_rf_pct, risk_free_rate=0.10) == pytest.approx(
        expected_sortino_rf10, rel=1e-12
    )

    # 5. Insufficient observations and invalid risk-free rate -> None
    assert calculate_sortino_ratio(pd.Series([-1.0])) is None
    assert calculate_sortino_ratio(one_down_day_pct, risk_free_rate=-1.0) is None


def test_calculate_calmar_ratio_unrounded_math_and_edge_cases():
    # 1. Known positive and negative CAGR with drawdown
    assert calculate_calmar_ratio(0.20, -0.10) == pytest.approx(2.0, rel=1e-12)
    assert calculate_calmar_ratio(-0.15, -0.30) == pytest.approx(-0.5, rel=1e-12)

    # 2. Zero drawdown or tiny drawdown within epsilon (<= 1e-12) -> None
    assert calculate_calmar_ratio(0.20, 0.0) is None
    assert calculate_calmar_ratio(0.20, -1e-13) is None

    # 3. None or non-finite inputs -> None
    assert calculate_calmar_ratio(None, -0.10) is None
    assert calculate_calmar_ratio(0.20, None) is None
    assert calculate_calmar_ratio(np.nan, -0.10) is None
    assert calculate_calmar_ratio(0.20, np.inf) is None


def test_calculate_summary_m51_integration_immutability_and_no_stdout(capsys):
    # 1. 45-business-day series (~63 calendar days >= 30 days) with a small drawdown (-0.004% = -0.00004 decimal)
    # Note: -0.004% rounds to -0.0 (0.0) in max_drawdown summary output, but unrounded Calmar must still compute!
    dates = pd.date_range("2025-01-01", periods=35, freq="B")
    # Starts at 100.0, dips slightly on day 2 to 99.996 (-0.004% drawdown), then rises to 110.0
    closes = [100.0, 99.996] + [100.0 + (10.0 * i / 32.0) for i in range(1, 34)]
    df = pd.DataFrame(
        {
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": [float(c) for c in closes],
            "Volume": [1000] * len(closes),
        },
        index=dates,
    )
    df.index.name = "Date"
    df = calculate_daily_returns(df)
    snapshot = df.copy(deep=True)

    capsys.readouterr()
    summary = calculate_summary(df)
    captured = capsys.readouterr()

    # No debug print output
    assert captured.out == ""

    # Input DataFrame is not mutated
    pd.testing.assert_frame_equal(df, snapshot)
    assert "EMA 12" not in df.columns
    assert "RSI" not in df.columns

    # All 5 new M5.1 metrics are present and finite
    assert summary["annualized_return_percent"] is not None
    assert summary["annualized_volatility"] is not None
    assert summary["sharpe_ratio"] is not None
    assert summary["sortino_ratio"] is not None
    assert summary["calmar_ratio"] is not None

    # Verify Calmar used unrounded drawdown (-0.00004) even though rounded max_drawdown is -0.0
    assert summary["max_drawdown"] == 0.0
    expected_cagr = calculate_cagr(df["Close"])
    expected_calmar = round(expected_cagr / 0.00004, 2)
    assert summary["calmar_ratio"] == expected_calmar

    # Verify flat-price series >= 30 calendar days:
    # CAGR = 0.0, annualized_volatility = 0.0, Sharpe = None, Sortino = None, Calmar = None
    flat_df = pd.DataFrame(
        {
            "Open": [100.0] * 35,
            "High": [100.0] * 35,
            "Low": [100.0] * 35,
            "Close": [100.0] * 35,
            "Volume": [1000] * 35,
        },
        index=dates,
    )
    flat_df.index.name = "Date"
    flat_df = calculate_daily_returns(flat_df)
    flat_summary = calculate_summary(flat_df)

    assert flat_summary["annualized_return_percent"] == 0.0
    assert flat_summary["annualized_volatility"] == 0.0
    assert flat_summary["sharpe_ratio"] is None
    assert flat_summary["sortino_ratio"] is None
    assert flat_summary["calmar_ratio"] is None

    # Verify under-30-calendar-day series (e.g. 5 business days = 6 calendar days):
    # CAGR = None, Calmar = None, while volatility/Sharpe/Sortino are computed
    short_df = make_price_df([100.0, 120.0, 90.0, 90.0, 110.0])
    short_summary = calculate_summary(short_df)
    assert short_summary["annualized_return_percent"] is None
    assert short_summary["calmar_ratio"] is None
    assert short_summary["annualized_volatility"] is not None
    assert short_summary["sharpe_ratio"] is not None
    assert short_summary["sortino_ratio"] is not None


def test_compare_summaries_and_compare_stock_summaries_m51_metrics():
    # 1. compare_summaries: Period B minus Period A for annualized_return_difference & sharpe_ratio_difference
    summary_a = {
        "total_return_percent": 10.0,
        "annualized_return_percent": 12.5,
        "average_daily_return": 0.05,
        "volatility": 1.0,
        "max_drawdown": -5.0,
        "sharpe_ratio": 1.2,
    }
    summary_b = {
        "total_return_percent": 25.0,
        "annualized_return_percent": 20.0,
        "average_daily_return": 0.08,
        "volatility": 1.5,
        "max_drawdown": -8.0,
        "sharpe_ratio": 1.85,
    }
    comp = compare_summaries(summary_a, summary_b)
    assert comp["annualized_return_difference"] == 7.5
    assert comp["sharpe_ratio_difference"] == 0.65

    # When Period A is under 30 days (annualized_return_percent is None), difference is None
    summary_a_short = {**summary_a, "annualized_return_percent": None, "sharpe_ratio": None}
    comp_partial = compare_summaries(summary_a_short, summary_b)
    assert comp_partial["annualized_return_difference"] is None
    assert comp_partial["sharpe_ratio_difference"] is None

    # 2. compare_stock_summaries: highest_sharpe_ratio ranking, None handling, negative Sharpe vs None, and ties
    stocks_mixed = {
        "FLAT_STOCK": {
            "total_return_percent": 0.0,
            "average_daily_return": 0.0,
            "volatility": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": None,
        },
        "NEG_STOCK": {
            "total_return_percent": -5.0,
            "average_daily_return": -0.1,
            "volatility": 1.2,
            "max_drawdown": -10.0,
            "sharpe_ratio": -0.45,
        },
    }
    # Must select NEG_STOCK (-0.45) rather than treating FLAT_STOCK's None as 0.0
    mixed_res = compare_stock_summaries(stocks_mixed)
    assert mixed_res["highest_sharpe_ratio"] == "NEG_STOCK"

    # Tie handling is deterministic (first stock in order with tied max Sharpe)
    stocks_tied = {
        "FIRST.NS": {
            "total_return_percent": 15.0,
            "average_daily_return": 0.1,
            "volatility": 1.0,
            "max_drawdown": -3.0,
            "sharpe_ratio": 1.5,
        },
        "SECOND.NS": {
            "total_return_percent": 15.0,
            "average_daily_return": 0.1,
            "volatility": 1.0,
            "max_drawdown": -3.0,
            "sharpe_ratio": 1.5,
        },
    }
    assert compare_stock_summaries(stocks_tied)["highest_sharpe_ratio"] == "FIRST.NS"

    # All Sharpe values None -> highest_sharpe_ratio is None
    stocks_all_none = {
        "A": {**stocks_mixed["FLAT_STOCK"]},
        "B": {**stocks_mixed["FLAT_STOCK"]},
    }
    assert compare_stock_summaries(stocks_all_none)["highest_sharpe_ratio"] is None


