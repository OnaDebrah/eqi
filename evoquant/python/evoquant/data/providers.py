"""Minimal clients for documented historical-data APIs.

These clients preserve provider payloads. They do not infer historical
availability, adjust prices, or convert provider responses into backtest-ready
observations. Callers must retain request parameters and the retrieval time.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from http.client import HTTPException
import json
import logging
import os
import time
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from ..errors import ProviderError

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedPayload:
    provider: str
    fetched_at: datetime
    request_parameters: Mapping[str, str]
    payload: Mapping[str, Any]


class YahooFinanceClient:
    """Fetch Yahoo Finance history through the community ``yfinance`` client.

    This is a working client route, not a Yahoo-documented Finance API. The
    ``yfinance`` package and pandas are optional dependencies and must be
    installed by the caller. The returned DataFrame is kept provider-native;
    callers decide how to normalize it and must separately establish rights.
    """

    def __init__(self, timeout: float = 30.0):
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.timeout = timeout

    def stock_history(
        self,
        symbol: str,
        *,
        period: str = "1y",
        interval: str = "1d",
        start: Any = None,
        end: Any = None,
        auto_adjust: bool = False,
        actions: bool = True,
    ) -> RetrievedPayload:
        if not symbol.strip() or not interval.strip():
            raise ValueError("symbol and interval are required")
        try:
            import yfinance as yf
        except ImportError:
            raise ProviderError("Yahoo needs the yfinance package; run: pip install -e .[experiments]") from None

        # yfinance rejects period together with start/end; follow the caller's
        # supplied range when either explicit bound is present.
        use_period = None if start is not None or end is not None else period
        params = {
            "symbol": symbol,
            "period": "" if use_period is None else str(use_period),
            "interval": interval,
            "start": "" if start is None else str(start),
            "end": "" if end is None else str(end),
            "auto_adjust": str(bool(auto_adjust)).lower(),
            "actions": str(bool(actions)).lower(),
        }
        began = time.monotonic()
        try:
            frame = yf.Ticker(symbol).history(
                period=use_period,
                interval=interval,
                start=start,
                end=end,
                auto_adjust=auto_adjust,
                actions=actions,
                timeout=self.timeout,
            )
        except Exception as exc:
            log.warning("Yahoo %s: request failed (%s)", symbol, type(exc).__name__)
            raise ProviderError(f"Yahoo history request failed: {type(exc).__name__}") from None
        if frame is None or frame.empty:   # Yahoo answers an unknown ticker with an empty table
            log.warning("Yahoo %s: no prices returned", symbol)
            raise ProviderError(f"Yahoo returned no prices for {symbol!r}; check the ticker and the dates")
        log.info("Yahoo %s: %d rows in %.1f s", symbol, len(frame), time.monotonic() - began)
        return RetrievedPayload(
            provider="yahoo_finance_yfinance",
            fetched_at=datetime.now(timezone.utc),
            request_parameters=params,
            payload={"symbol": symbol, "bars": frame},
        )


def _read_json(url: str, headers: Mapping[str, str], timeout: float) -> Mapping[str, Any]:
    request = Request(url, headers=dict(headers), method="GET")
    where = url.split("?")[0]   # never log the query string: FRED puts the key there
    began = time.monotonic()
    try:
        with urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        # Do not include the URL: some vendors permit credentials in query strings.
        log.warning("%s: HTTP %s", where, exc.code)
        raise ProviderError(f"provider returned HTTP {exc.code}") from None
    except (URLError, TimeoutError, OSError, HTTPException) as exc:
        log.warning("%s: request failed (%s)", where, type(exc).__name__)
        raise ProviderError(f"provider request failed: {type(exc).__name__}") from None
    except (UnicodeDecodeError, json.JSONDecodeError):
        log.warning("%s: the response is not JSON", where)
        raise ProviderError("provider returned invalid JSON") from None
    if not isinstance(data, dict):
        raise ProviderError("provider response must be a JSON object")
    log.info("%s: answered in %.1f s", where, time.monotonic() - began)
    return data


class FinnhubClient:
    """Fetch Finnhub stock candles using a token from the process environment."""

    base_url = "https://finnhub.io/api/v1"

    def __init__(self, token: str | None = None, timeout: float = 30.0):
        self._token = token or os.environ.get("FINNHUB_API_KEY")
        if not self._token:
            raise ProviderError("FINNHUB_API_KEY is not configured")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.timeout = timeout

    def stock_candles(
        self, symbol: str, resolution: str, start_epoch: int, end_epoch: int
    ) -> RetrievedPayload:
        if not symbol.strip() or not resolution.strip():
            raise ValueError("symbol and resolution are required")
        if start_epoch < 0 or end_epoch <= start_epoch:
            raise ValueError("require 0 <= start_epoch < end_epoch")
        params = {
            "symbol": symbol,
            "resolution": resolution,
            "from": str(start_epoch),
            "to": str(end_epoch),
        }
        url = f"{self.base_url}/stock/candle?{urlencode(params)}"
        payload = _read_json(
            url,
            {"X-Finnhub-Token": self._token, "Accept": "application/json"},
            self.timeout,
        )
        status = payload.get("s")
        if status not in {"ok", "no_data"}:
            raise ProviderError(f"Finnhub candle response status: {status!r}")
        if status == "ok":
            columns = [payload.get(k) for k in ("t", "o", "h", "l", "c", "v")]
            if any(not isinstance(col, list) for col in columns) or len({len(c) for c in columns}) != 1:
                raise ProviderError("Finnhub candle response has inconsistent columns")
        return RetrievedPayload(
            provider="finnhub",
            fetched_at=datetime.now(timezone.utc),
            request_parameters=params,
            payload=payload,
        )


class FREDClient:
    """Fetch FRED/ALFRED series observations, including historical vintages."""

    base_url = "https://api.stlouisfed.org/fred/series/observations"

    def __init__(self, api_key: str | None = None, timeout: float = 30.0):
        self._api_key = api_key or os.environ.get("FRED_API_KEY")
        if not self._api_key:
            raise ProviderError("FRED_API_KEY is not configured")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.timeout = timeout

    def series_observations(
        self,
        series_id: str,
        observation_start: str,
        observation_end: str,
        *,
        realtime_start: str = "1776-07-04",
        realtime_end: str = "9999-12-31",
        output_type: int = 1,
    ) -> RetrievedPayload:
        if not series_id.strip():
            raise ValueError("series_id is required")
        dates = (observation_start, observation_end, realtime_start, realtime_end)
        try:
            parsed = [datetime.strptime(d, "%Y-%m-%d").date() for d in dates]
        except ValueError:
            raise ValueError("FRED dates must use YYYY-MM-DD") from None
        if parsed[0] > parsed[1] or parsed[2] > parsed[3]:
            raise ValueError("date ranges must be ordered")
        if output_type not in {1, 2, 3, 4}:
            raise ValueError("output_type must be 1, 2, 3, or 4")

        params = {
            "series_id": series_id,
            "observation_start": observation_start,
            "observation_end": observation_end,
            "realtime_start": realtime_start,
            "realtime_end": realtime_end,
            "output_type": str(output_type),
            "file_type": "json",
        }
        url = f"{self.base_url}?{urlencode({**params, 'api_key': self._api_key})}"
        payload = _read_json(url, {"Accept": "application/json"}, self.timeout)
        observations = payload.get("observations")
        if not isinstance(observations, list):
            raise ProviderError("FRED response is missing its observations array")
        return RetrievedPayload(
            provider="fred_alfred",
            fetched_at=datetime.now(timezone.utc),
            request_parameters=params,
            payload=payload,
        )


class AlpacaMarketDataClient:
    """Fetch paginated Alpaca historical stock bars, preserving the raw response."""

    base_url = "https://data.alpaca.markets/v2"

    def __init__(
        self,
        key_id: str | None = None,
        secret_key: str | None = None,
        timeout: float = 30.0,
    ):
        self._key_id = key_id or os.environ.get("ALPACA_API_KEY_ID") or os.environ.get("ALPACA_API_KEY")
        self._secret_key = secret_key or os.environ.get("ALPACA_API_SECRET_KEY") or os.environ.get("ALPACA_SECRET")
        if not self._key_id or not self._secret_key:
            raise ProviderError("Alpaca API key and secret are required")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.timeout = timeout

    def stock_bars(
        self,
        symbol: str,
        timeframe: str,
        start: str,
        end: str,
        *,
        feed: str = "iex",
        adjustment: str = "raw",
        limit: int = 10000,
    ) -> RetrievedPayload:
        if not symbol.strip() or not timeframe.strip():
            raise ValueError("symbol and timeframe are required")
        if not start or not end or start >= end:
            raise ValueError("start and end must define a nonempty interval")
        if feed not in {"iex", "sip"}:
            raise ValueError("feed must be iex or sip")
        if adjustment not in {"raw", "split", "dividend", "all", "spin-off"}:
            raise ValueError("unsupported adjustment value")
        if not 1 <= limit <= 10000:
            raise ValueError("limit must be between 1 and 10000")

        params = {
            "timeframe": timeframe,
            "start": start,
            "end": end,
            "feed": feed,
            "adjustment": adjustment,
            "limit": str(limit),
        }
        bars: list[Any] = []
        page_token: str | None = None
        while True:
            query = dict(params)
            if page_token:
                query["page_token"] = page_token
            url = f"{self.base_url}/stocks/{quote(symbol, safe='')}/bars?{urlencode(query)}"
            payload = _read_json(
                url,
                {
                    "APCA-API-KEY-ID": self._key_id,
                    "APCA-API-SECRET-KEY": self._secret_key,
                    "Accept": "application/json",
                },
                self.timeout,
            )
            page = payload.get("bars")
            if page is None and "bars" in payload:   # Alpaca sends null when there are no bars
                page = []
            if not isinstance(page, list):
                raise ProviderError("Alpaca bars response is missing its bars array")
            bars.extend(page)
            page_token = payload.get("next_page_token")
            if page_token is None:
                break
        if not bars:
            raise ProviderError(f"Alpaca returned no prices for {symbol!r}; check the ticker and the dates")

        return RetrievedPayload(
            provider="alpaca",
            fetched_at=datetime.now(timezone.utc),
            request_parameters=params,
            payload={"symbol": symbol, "bars": bars},
        )
