from datetime import date, datetime, timedelta, timezone
import logging
import os
from pathlib import Path
import re
import tempfile
import threading
import boto3
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from app.services.data_validator import validate_and_normalize_stock_data
from app.services.market_data_repository import (
    DEFAULT_DB_PATH,
    MarketDataRepository,
    SymbolMetadata,
    _normalize_query_date,
)


load_dotenv()

logger = logging.getLogger(__name__)

AWS_REGION = os.getenv("AWS_REGION")
AWS_BUCKET_NAME = os.getenv("AWS_BUCKET_NAME")
S3_SYNC_ENABLED = os.getenv("S3_SYNC_ENABLED", "false").strip().lower() in (
    "true",
    "1",
    "yes",
)
DB_PATH = os.getenv("MARKET_DATA_DB_PATH", str(DEFAULT_DB_PATH))
CSV_EXPORT_DIR = os.getenv("CSV_EXPORT_DIR", "data")
MAX_SELECTIVE_GAPS = 3
CACHE_FRESHNESS_TTL_SECONDS = int(
    os.getenv("CACHE_FRESHNESS_TTL_SECONDS", "3600")
)
SUPPORTED_PERIODS = frozenset(
    {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"}
)
_CALENDAR_PERIOD_OFFSETS: dict[str, pd.DateOffset] = {
    "1mo": pd.DateOffset(months=1),
    "3mo": pd.DateOffset(months=3),
    "6mo": pd.DateOffset(months=6),
    "1y": pd.DateOffset(years=1),
    "2y": pd.DateOffset(years=2),
    "5y": pd.DateOffset(years=5),
    "10y": pd.DateOffset(years=10),
}
_RECENT_BAR_PERIOD_CONFIG: dict[str, tuple[int, int]] = {
    "1d": (1, 14),
    "5d": (5, 21),
}

_SYMBOL_PATTERN = re.compile(r"^\^?[A-Z0-9][A-Z0-9.&=\-]{0,29}$")

_repository: MarketDataRepository | None = None
_repository_path: Path | None = None
_repository_lock = threading.Lock()


def _get_repository() -> MarketDataRepository:
    global _repository, _repository_path
    with _repository_lock:
        target_path = Path(DB_PATH).resolve()
        if _repository is None or _repository_path != target_path:
            _repository = MarketDataRepository(db_path=target_path)
            _repository_path = target_path
        return _repository


def _validate_and_normalize_symbol(symbol: str) -> str:
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("Symbol must be a non-empty string.")
    norm_symbol = symbol.strip().upper()
    if (
        ".." in norm_symbol
        or "/" in norm_symbol
        or "\\" in norm_symbol
        or not _SYMBOL_PATTERN.match(norm_symbol)
    ):
        raise ValueError(f"Invalid or unsafe stock symbol: {symbol!r}")
    return norm_symbol


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _last_completed_date() -> str:
    return (_utc_now().date() - timedelta(days=1)).isoformat()


def _is_cache_fresh(
    meta: SymbolMetadata | None,
    now_utc: datetime,
    ttl_seconds: int,
) -> bool:
    if meta is None or not meta.last_refreshed_at or not isinstance(meta.last_refreshed_at, str):
        return False
    if ttl_seconds is None or ttl_seconds <= 0 or not isinstance(now_utc, datetime):
        return False

    raw_ts = meta.last_refreshed_at.strip()
    if not raw_ts:
        return False

    try:
        refreshed_dt = datetime.fromisoformat(raw_ts)
    except (ValueError, TypeError):
        return False

    if refreshed_dt.tzinfo is None:
        refreshed_utc = refreshed_dt.replace(tzinfo=timezone.utc)
    else:
        refreshed_utc = refreshed_dt.astimezone(timezone.utc)

    if now_utc.tzinfo is None:
        now_utc_norm = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc_norm = now_utc.astimezone(timezone.utc)

    age_seconds = (now_utc_norm - refreshed_utc).total_seconds()
    if age_seconds < 0:
        return False

    return age_seconds <= ttl_seconds


def _validate_and_normalize_period(period: str) -> str:
    if not isinstance(period, str):
        raise ValueError("Period must be a non-empty string.")
    norm_period = period.strip().lower()
    if not norm_period or norm_period not in SUPPORTED_PERIODS:
        raise ValueError(f"Unsupported period: {period!r}")
    return norm_period


def _fetch_and_cache_date_range(
    repo: MarketDataRepository,
    norm_symbol: str,
    req_start: str,
    req_end: str,
    last_completed: str,
) -> tuple[pd.DataFrame, bool]:
    missing_gaps = repo.get_missing_ranges(norm_symbol, req_start, req_end)
    is_stale_edge_refresh = False

    if not missing_gaps:
        if req_end == last_completed:
            meta = repo.get_metadata(norm_symbol)
            if _is_cache_fresh(
                meta, _utc_now(), CACHE_FRESHNESS_TTL_SECONDS
            ):
                return (
                    repo.get_stock_data(
                        norm_symbol, start=req_start, end=req_end
                    ),
                    False,
                )
            fetch_gaps = [(last_completed, last_completed)]
            is_stale_edge_refresh = True
        else:
            return (
                repo.get_stock_data(
                    norm_symbol, start=req_start, end=req_end
                ),
                False,
            )
    elif len(missing_gaps) > MAX_SELECTIVE_GAPS:
        fetch_gaps = [(missing_gaps[0][0], missing_gaps[-1][1])]
    else:
        fetch_gaps = missing_gaps

    ticker = yf.Ticker(norm_symbol)
    persisted_any = False

    for gap_start, gap_end in fetch_gaps:
        yf_end = (date.fromisoformat(gap_end) + timedelta(days=1)).isoformat()
        try:
            gap_data = ticker.history(start=gap_start, end=yf_end)
        except Exception as exc:
            if is_stale_edge_refresh:
                logger.warning(
                    "Stale recent-edge refresh failed for %s (%s); serving cached data: %s",
                    norm_symbol,
                    gap_start,
                    exc,
                )
                continue
            raise
        gap_data = validate_and_normalize_stock_data(
            gap_data, symbol=norm_symbol
        )
        gap_data = gap_data.loc[
            (gap_data.index >= pd.Timestamp(gap_start))
            & (gap_data.index <= pd.Timestamp(gap_end))
        ].copy()

        if gap_data.empty:
            continue

        completed_end = min(gap_end, last_completed)
        if completed_end < gap_start:
            continue

        gap_data = gap_data.loc[
            gap_data.index <= pd.Timestamp(completed_end)
        ].copy()

        if gap_data.empty:
            continue

        gap_data.index = gap_data.index.normalize()
        gap_data.index.name = "Date"

        qualifies_as_refresh = gap_end >= last_completed

        repo.upsert_stock_data(
            symbol=norm_symbol,
            df=gap_data,
            mark_full_history=False,
            synced_at=_utc_now(),
            coverage_start=gap_start,
            coverage_end=completed_end,
            mark_refreshed=qualifies_as_refresh,
        )
        persisted_any = True

    data = repo.get_stock_data(norm_symbol, start=req_start, end=req_end)
    return data, persisted_any


def _fetch_and_cache_recent_bars(
    repo: MarketDataRepository,
    norm_symbol: str,
    target_bars: int,
    lookback_days: int,
    last_completed: str,
) -> tuple[pd.DataFrame, bool]:
    lookback_start = (
        date.fromisoformat(last_completed) - timedelta(days=lookback_days)
    ).isoformat()

    cached_recent = repo.get_stock_data(
        norm_symbol, start=lookback_start, end=last_completed
    )
    if len(cached_recent) >= target_bars:
        candidate_bars = cached_recent.tail(target_bars)
        earliest_candidate_date = candidate_bars.index[0].strftime("%Y-%m-%d")
        if repo.is_range_covered(
            norm_symbol, earliest_candidate_date, last_completed
        ):
            window_df, persisted_any = _fetch_and_cache_date_range(
                repo,
                norm_symbol,
                earliest_candidate_date,
                last_completed,
                last_completed,
            )
            return window_df.tail(target_bars).copy(), persisted_any

    window_df, persisted_any = _fetch_and_cache_date_range(
        repo,
        norm_symbol,
        lookback_start,
        last_completed,
        last_completed,
    )
    return window_df.tail(target_bars).copy(), persisted_any


def _fetch_and_cache_max_history(
    repo: MarketDataRepository,
    norm_symbol: str,
    last_completed: str,
) -> tuple[pd.DataFrame, bool]:
    meta = repo.get_metadata(norm_symbol)
    if (
        meta is not None
        and meta.has_full_history
        and meta.row_count > 0
        and meta.min_date
        and meta.min_date <= last_completed
    ):
        return _fetch_and_cache_date_range(
            repo,
            norm_symbol,
            meta.min_date,
            last_completed,
            last_completed,
        )

    ticker = yf.Ticker(norm_symbol)
    raw_data = ticker.history(period="max")
    validated = validate_and_normalize_stock_data(raw_data, symbol=norm_symbol)
    clamped = validated.loc[
        validated.index <= pd.Timestamp(last_completed)
    ].copy()

    if clamped.empty:
        return clamped, False

    clamped.index = clamped.index.normalize()
    clamped.index.name = "Date"
    min_persisted_date = clamped.index.min().strftime("%Y-%m-%d")

    repo.upsert_stock_data(
        symbol=norm_symbol,
        df=clamped,
        mark_full_history=True,
        synced_at=_utc_now(),
        coverage_start=min_persisted_date,
        coverage_end=last_completed,
        mark_refreshed=True,
    )
    return repo.get_stock_data(norm_symbol, end=last_completed), True


def _export_full_history_csv_and_s3(
    repo: MarketDataRepository,
    norm_symbol: str,
    raw_symbol: str,
) -> None:
    full_history = repo.get_stock_data(norm_symbol)
    if full_history.empty:
        return

    configured_dir = (
        CSV_EXPORT_DIR
        if CSV_EXPORT_DIR != "data"
        else os.getenv("CSV_EXPORT_DIR", CSV_EXPORT_DIR)
    )
    raw_dir_str = (
        str(configured_dir).strip()
        if configured_dir is not None and str(configured_dir).strip()
        else "data"
    )
    data_dir = Path(raw_dir_str).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = (data_dir / f"{norm_symbol}.csv").resolve()
    if csv_path.parent != data_dir:
        raise ValueError(
            f"CSV path escapes data directory for symbol: {raw_symbol!r}"
        )

    tmp_fd, tmp_raw_path = tempfile.mkstemp(
        prefix=f".{norm_symbol}.",
        suffix=".csv.tmp",
        dir=str(data_dir),
    )
    tmp_path = Path(tmp_raw_path)
    fd_closed = False
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8", newline="") as tmp_file:
            fd_closed = True
            full_history.to_csv(tmp_file)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, csv_path)
    except Exception:
        if not fd_closed:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    s3_key = f"data/{norm_symbol}.csv"
    local_upload_path = s3_key if raw_dir_str == "data" else str(csv_path)
    if S3_SYNC_ENABLED:
        if not AWS_BUCKET_NAME:
            logger.warning(
                "S3_SYNC_ENABLED is true, but AWS_BUCKET_NAME is not set. Skipping S3 upload for %s.",
                s3_key,
            )
        else:
            try:
                s3 = boto3.client("s3", region_name=AWS_REGION)
                s3.upload_file(local_upload_path, AWS_BUCKET_NAME, s3_key)
            except Exception as exc:
                logger.warning("S3 upload failed for %s: %s", s3_key, exc)


def download_stock_data(symbol, period="1mo", start=None, end=None):
    norm_symbol = _validate_and_normalize_symbol(symbol)

    if (start is None) != (end is None):
        raise ValueError("Both start and end dates must be provided together.")

    if start is not None and end is not None:
        req_start = _normalize_query_date(start, "start")
        req_end = _normalize_query_date(end, "end")
        if req_start > req_end:
            raise ValueError("start date must be before or equal to end date.")

        repo = _get_repository()
        last_completed = _last_completed_date()
        data, persisted_any = _fetch_and_cache_date_range(
            repo, norm_symbol, req_start, req_end, last_completed
        )
    else:
        norm_period = _validate_and_normalize_period(period)
        repo = _get_repository()
        last_completed = _last_completed_date()

        if norm_period in _CALENDAR_PERIOD_OFFSETS:
            end_ts = pd.Timestamp(last_completed)
            start_ts = (
                end_ts - _CALENDAR_PERIOD_OFFSETS[norm_period]
            ).normalize()
            req_start = start_ts.strftime("%Y-%m-%d")
            data, persisted_any = _fetch_and_cache_date_range(
                repo, norm_symbol, req_start, last_completed, last_completed
            )
        elif norm_period in _RECENT_BAR_PERIOD_CONFIG:
            target_bars, lookback_days = _RECENT_BAR_PERIOD_CONFIG[norm_period]
            data, persisted_any = _fetch_and_cache_recent_bars(
                repo,
                norm_symbol,
                target_bars,
                lookback_days,
                last_completed,
            )
        else:
            data, persisted_any = _fetch_and_cache_max_history(
                repo, norm_symbol, last_completed
            )

    if not persisted_any:
        return data

    _export_full_history_csv_and_s3(repo, norm_symbol, symbol)
    return data 
 
def calculate_daily_returns (data): 
     data["Daily Return"] = data["Close"].pct_change() * 100
     return data 
     

 