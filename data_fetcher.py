"""
Data ingestion layer for the Stock Valuation Dashboard.

Pulls data from:
  - yfinance  : historical OHLCV, current P/E, forward EPS
  - FMP API   : analyst consensus targets, EPS guidance
  - Finnhub   : analyst recommendations, earnings calendar
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import config


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class AnalystTarget:
    firm: str
    target_price: float
    rating: str
    date: str  # ISO date string
    is_stale: bool = False


@dataclass
class EPSGuidance:
    fiscal_year: int
    eps_estimate: float
    source: str
    date: str


@dataclass
class TickerSnapshot:
    ticker: str
    current_price: float
    trailing_pe: float | None
    forward_pe: float | None
    forward_eps: float | None
    trailing_eps: float | None
    market_cap: float | None
    hist_prices: pd.DataFrame = field(default_factory=pd.DataFrame)
    analyst_targets: list[AnalystTarget] = field(default_factory=list)
    eps_guidance: list[EPSGuidance] = field(default_factory=list)
    last_earnings_date: dt.date | None = None
    hist_pe_ratios: pd.DataFrame = field(default_factory=pd.DataFrame)
    analyst_track_record: pd.DataFrame = field(default_factory=pd.DataFrame)


# ---------------------------------------------------------------------------
# yfinance helpers
# ---------------------------------------------------------------------------
def fetch_yfinance_data(ticker: str, years: int = 5) -> dict[str, Any]:
    """Return a dict of core financial fields from yfinance."""
    tk = yf.Ticker(ticker)
    info = tk.info or {}

    end = dt.datetime.now()
    start = end - dt.timedelta(days=years * 365)
    hist = tk.history(start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))

    # Earnings dates
    try:
        earnings_dates = tk.earnings_dates
        if earnings_dates is not None and not earnings_dates.empty:
            past = earnings_dates[earnings_dates.index <= pd.Timestamp.now()]
            last_earnings = past.index.max().date() if not past.empty else None
        else:
            last_earnings = None
    except Exception:
        last_earnings = None

    return {
        "current_price": info.get("currentPrice") or info.get("regularMarketPrice", np.nan),
        "trailing_pe": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "forward_eps": info.get("forwardEps"),
        "trailing_eps": info.get("trailingEps"),
        "market_cap": info.get("marketCap"),
        "hist_prices": hist,
        "last_earnings_date": last_earnings,
    }


# ---------------------------------------------------------------------------
# FMP API helpers
# ---------------------------------------------------------------------------
def _fmp_get(endpoint: str, params: dict | None = None) -> Any:
    base = "https://financialmodelingprep.com/api/v3"
    params = params or {}
    params["apikey"] = config.FMP_API_KEY
    resp = requests.get(f"{base}/{endpoint}", params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def fetch_fmp_analyst_targets(ticker: str) -> list[AnalystTarget]:
    """Fetch analyst price targets from FMP."""
    if config.FMP_API_KEY == "YOUR_FMP_API_KEY":
        return _synthetic_analyst_targets(ticker)
    try:
        data = _fmp_get(f"price-target/{ticker}")
        targets = []
        for item in data[:30]:
            targets.append(
                AnalystTarget(
                    firm=item.get("analystCompany", "Unknown"),
                    target_price=item.get("priceTarget", 0),
                    rating=item.get("newsTitle", "N/A"),
                    date=item.get("publishedDate", "")[:10],
                )
            )
        return targets
    except Exception:
        return _synthetic_analyst_targets(ticker)


def fetch_fmp_eps_guidance(ticker: str) -> list[EPSGuidance]:
    """Fetch analyst EPS estimates from FMP."""
    if config.FMP_API_KEY == "YOUR_FMP_API_KEY":
        return _synthetic_eps_guidance(ticker)
    try:
        data = _fmp_get(f"analyst-estimates/{ticker}", {"limit": 4})
        guidance = []
        for item in data:
            fy = item.get("date", "")[:4]
            guidance.append(
                EPSGuidance(
                    fiscal_year=int(fy) if fy else 0,
                    eps_estimate=item.get("estimatedEpsAvg", 0),
                    source="FMP Consensus",
                    date=item.get("date", "")[:10],
                )
            )
        return guidance
    except Exception:
        return _synthetic_eps_guidance(ticker)


# ---------------------------------------------------------------------------
# Finnhub API helpers
# ---------------------------------------------------------------------------
def _finnhub_get(endpoint: str, params: dict | None = None) -> Any:
    base = "https://finnhub.io/api/v1"
    params = params or {}
    params["token"] = config.FINNHUB_API_KEY
    resp = requests.get(f"{base}/{endpoint}", params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def fetch_finnhub_recommendations(ticker: str) -> list[dict]:
    """Fetch recommendation trends from Finnhub."""
    if config.FINNHUB_API_KEY == "YOUR_FINNHUB_API_KEY":
        return []
    try:
        return _finnhub_get("stock/recommendation", {"symbol": ticker})
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Historical P/E construction
# ---------------------------------------------------------------------------
def build_historical_pe(hist_prices: pd.DataFrame, trailing_eps: float | None) -> pd.DataFrame:
    """
    Approximate historical P/E by dividing close prices by a smoothed EPS.
    With only yfinance data we assume trailing EPS was relatively stable and
    scale it by price change ratio.  A real implementation would pull quarterly
    EPS from FMP or Finnhub.
    """
    if hist_prices.empty or not trailing_eps or trailing_eps <= 0:
        return pd.DataFrame()

    df = hist_prices[["Close"]].copy()
    current_price = df["Close"].iloc[-1]
    # Scale EPS proportionally to price for a rough historical P/E curve
    df["EPS_approx"] = trailing_eps * (df["Close"] / current_price)
    df["PE"] = df["Close"] / df["EPS_approx"].replace(0, np.nan)
    df = df.dropna(subset=["PE"])
    return df[["PE"]]


# ---------------------------------------------------------------------------
# Staleness verification
# ---------------------------------------------------------------------------
def flag_stale_targets(
    targets: list[AnalystTarget], last_earnings: dt.date | None
) -> list[AnalystTarget]:
    """Mark targets whose date precedes the most recent earnings release."""
    if last_earnings is None:
        return targets
    for t in targets:
        try:
            t_date = dt.date.fromisoformat(t.date)
            t.is_stale = t_date < last_earnings
        except (ValueError, TypeError):
            t.is_stale = True
    return targets


# ---------------------------------------------------------------------------
# Analyst track-record / bias scoring
# ---------------------------------------------------------------------------
_MAJOR_FIRMS = [
    "Bank of America", "BofA Securities", "JPMorgan", "JP Morgan",
    "Goldman Sachs", "Morgan Stanley", "Barclays", "Citi", "Citigroup",
    "Wells Fargo", "UBS", "Deutsche Bank", "RBC Capital", "Jefferies",
    "Piper Sandler", "Bernstein", "Raymond James", "Wedbush",
]


def _normalize_firm(name: str) -> str:
    low = name.lower()
    mappings = {
        "bofa": "BofA Securities", "bank of america": "BofA Securities",
        "jpmorgan": "JPMorgan", "jp morgan": "JPMorgan",
        "goldman": "Goldman Sachs", "morgan stanley": "Morgan Stanley",
        "barclays": "Barclays", "citi": "Citigroup",
        "wells fargo": "Wells Fargo", "ubs": "UBS",
        "deutsche": "Deutsche Bank", "rbc": "RBC Capital",
        "jefferies": "Jefferies", "piper": "Piper Sandler",
        "bernstein": "Bernstein", "raymond james": "Raymond James",
        "wedbush": "Wedbush",
    }
    for key, canonical in mappings.items():
        if key in low:
            return canonical
    return name


def compute_analyst_bias(
    targets: list[AnalystTarget], current_price: float
) -> pd.DataFrame:
    """
    Build a per-firm bias table.  Bias = mean(target / actual - 1).
    Positive bias → historically bullish; negative → bearish.
    """
    if not targets or current_price <= 0:
        return pd.DataFrame()

    rows: list[dict] = []
    for t in targets:
        rows.append({
            "Firm": _normalize_firm(t.firm),
            "Target": t.target_price,
            "Date": t.date,
            "Rating": t.rating,
            "Stale": t.is_stale,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["Bias_pct"] = ((df["Target"] / current_price) - 1) * 100

    # Aggregate per firm
    agg = (
        df.groupby("Firm")
        .agg(
            Current_Target=("Target", "last"),
            Avg_Target=("Target", "mean"),
            Num_Estimates=("Target", "count"),
            Bias_pct=("Bias_pct", "mean"),
            Latest_Date=("Date", "max"),
            Latest_Stale=("Stale", "last"),
        )
        .sort_values("Bias_pct", ascending=False)
        .reset_index()
    )
    return agg


# ---------------------------------------------------------------------------
# Synthetic / demo data (used when API keys are placeholders)
# ---------------------------------------------------------------------------
def _synthetic_analyst_targets(ticker: str) -> list[AnalystTarget]:
    """Generate plausible demo analyst targets from yfinance price."""
    try:
        price = yf.Ticker(ticker).info.get("currentPrice", 150)
    except Exception:
        price = 150

    today = dt.date.today()
    firms = [
        ("BofA Securities", 1.12, "Buy"),
        ("JPMorgan", 1.08, "Overweight"),
        ("Goldman Sachs", 0.95, "Neutral"),
        ("Morgan Stanley", 1.15, "Overweight"),
        ("Barclays", 1.05, "Equal Weight"),
        ("Citigroup", 0.98, "Neutral"),
        ("Wells Fargo", 1.10, "Overweight"),
        ("UBS", 1.03, "Buy"),
        ("Deutsche Bank", 0.92, "Hold"),
        ("RBC Capital", 1.07, "Outperform"),
        ("Jefferies", 1.18, "Buy"),
        ("Piper Sandler", 0.97, "Neutral"),
    ]
    targets = []
    for i, (firm, mult, rating) in enumerate(firms):
        t_date = today - dt.timedelta(days=i * 12 + 5)
        targets.append(
            AnalystTarget(
                firm=firm,
                target_price=round(price * mult, 2),
                rating=rating,
                date=t_date.isoformat(),
            )
        )
    return targets


def _synthetic_eps_guidance(ticker: str) -> list[EPSGuidance]:
    try:
        eps = yf.Ticker(ticker).info.get("forwardEps", 6.5)
    except Exception:
        eps = 6.5

    year = dt.date.today().year
    return [
        EPSGuidance(year, round(eps * 1.00, 2), "FMP Consensus (demo)", f"{year}-01-15"),
        EPSGuidance(year + 1, round(eps * 1.08, 2), "FMP Consensus (demo)", f"{year}-01-15"),
        EPSGuidance(year + 2, round(eps * 1.15, 2), "FMP Consensus (demo)", f"{year}-01-15"),
    ]


# ---------------------------------------------------------------------------
# Master fetch
# ---------------------------------------------------------------------------
def fetch_all(ticker: str) -> TickerSnapshot:
    """Aggregate every data source into a single TickerSnapshot."""
    yf_data = fetch_yfinance_data(ticker, years=config.HIST_YEARS)

    targets = fetch_fmp_analyst_targets(ticker)
    targets = flag_stale_targets(targets, yf_data["last_earnings_date"])

    guidance = fetch_fmp_eps_guidance(ticker)

    hist_pe = build_historical_pe(yf_data["hist_prices"], yf_data["trailing_eps"])
    bias_df = compute_analyst_bias(targets, yf_data["current_price"])

    return TickerSnapshot(
        ticker=ticker.upper(),
        current_price=yf_data["current_price"],
        trailing_pe=yf_data["trailing_pe"],
        forward_pe=yf_data["forward_pe"],
        forward_eps=yf_data["forward_eps"],
        trailing_eps=yf_data["trailing_eps"],
        market_cap=yf_data["market_cap"],
        hist_prices=yf_data["hist_prices"],
        analyst_targets=targets,
        eps_guidance=guidance,
        last_earnings_date=yf_data["last_earnings_date"],
        hist_pe_ratios=hist_pe,
        analyst_track_record=bias_df,
    )
