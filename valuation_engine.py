"""
Valuation engine — computes three price-target methodologies and builds
the forward projection data used by the Plotly chart cone.

Methodologies
─────────────
1. Analyst Consensus   : high / low / mean of Wall Street targets
2. EPS Implied Target  : Forward EPS Guidance × Current P/E
3. Historical Reversion: Forward EPS × 5-year Historical Average P/E
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_fetcher import TickerSnapshot


@dataclass
class ValuationResult:
    """Container for the three valuation method outputs."""

    # Analyst consensus
    analyst_high: float
    analyst_low: float
    analyst_mean: float

    # EPS-implied
    eps_implied_targets: list[float]  # one per forward year
    eps_implied_years: list[int]

    # Historical reversion
    hist_reversion_targets: list[float]
    hist_reversion_years: list[int]
    hist_avg_pe: float

    # Projection dates (for charting)
    projection_dates: list[dt.date] = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Core calculations
# ---------------------------------------------------------------------------
def analyst_consensus(snap: TickerSnapshot) -> tuple[float, float, float]:
    """Return (high, low, mean) of non-stale analyst targets."""
    prices = [t.target_price for t in snap.analyst_targets if t.target_price > 0]
    if not prices:
        p = snap.current_price
        return (p, p, p)
    return (max(prices), min(prices), np.mean(prices))


def eps_implied_target(
    snap: TickerSnapshot,
) -> tuple[list[float], list[int]]:
    """
    Forward EPS Guidance × Current P/E for each guidance year.
    Falls back to trailing P/E if forward P/E is unavailable.
    """
    pe = snap.forward_pe or snap.trailing_pe
    if pe is None or pe <= 0:
        pe = 20.0  # reasonable fallback

    targets: list[float] = []
    years: list[int] = []

    if snap.eps_guidance:
        for g in snap.eps_guidance:
            targets.append(round(g.eps_estimate * pe, 2))
            years.append(g.fiscal_year)
    else:
        # Fallback: grow forward EPS at 8 % CAGR
        fwd = snap.forward_eps or (snap.trailing_eps or 5.0)
        base_year = dt.date.today().year
        for i in range(1, 4):
            targets.append(round(fwd * (1.08**i) * pe, 2))
            years.append(base_year + i)

    return targets, years


def historical_reversion_target(
    snap: TickerSnapshot,
) -> tuple[list[float], list[int], float]:
    """
    Forward EPS × 5-year Historical Average P/E for each guidance year.
    """
    if not snap.hist_pe_ratios.empty:
        avg_pe = float(snap.hist_pe_ratios["PE"].mean())
    elif snap.trailing_pe:
        avg_pe = snap.trailing_pe
    else:
        avg_pe = 18.0

    targets: list[float] = []
    years: list[int] = []

    if snap.eps_guidance:
        for g in snap.eps_guidance:
            targets.append(round(g.eps_estimate * avg_pe, 2))
            years.append(g.fiscal_year)
    else:
        fwd = snap.forward_eps or (snap.trailing_eps or 5.0)
        base_year = dt.date.today().year
        for i in range(1, 4):
            targets.append(round(fwd * (1.08**i) * avg_pe, 2))
            years.append(base_year + i)

    return targets, years, round(avg_pe, 2)


# ---------------------------------------------------------------------------
# Projection timeline builder
# ---------------------------------------------------------------------------
def _projection_dates(years: list[int]) -> list[dt.date]:
    """Map fiscal years to mid-year dates for chart placement."""
    return [dt.date(y, 6, 30) for y in years]


# ---------------------------------------------------------------------------
# Build cone DataFrame for Plotly
# ---------------------------------------------------------------------------
def build_cone_df(snap: TickerSnapshot, vr: ValuationResult) -> pd.DataFrame:
    """
    Return a DataFrame with columns for each target series suitable for
    Plotly line / fill traces.

    Columns: Date, Analyst_High, Analyst_Low, Analyst_Mean,
             EPS_Implied, Hist_Reversion
    """
    today = dt.date.today()
    proj_dates = vr.projection_dates or _projection_dates(vr.eps_implied_years)

    # Anchor all series at the current price on today's date
    rows: list[dict] = [
        {
            "Date": pd.Timestamp(today),
            "Analyst_High": snap.current_price,
            "Analyst_Low": snap.current_price,
            "Analyst_Mean": snap.current_price,
            "EPS_Implied": snap.current_price,
            "Hist_Reversion": snap.current_price,
        }
    ]

    n = len(proj_dates)

    # Analyst targets are a single number – interpolate linearly to each year
    for i, d in enumerate(proj_dates):
        frac = (i + 1) / max(n, 1)
        rows.append(
            {
                "Date": pd.Timestamp(d),
                "Analyst_High": snap.current_price + (vr.analyst_high - snap.current_price) * frac,
                "Analyst_Low": snap.current_price + (vr.analyst_low - snap.current_price) * frac,
                "Analyst_Mean": snap.current_price + (vr.analyst_mean - snap.current_price) * frac,
                "EPS_Implied": vr.eps_implied_targets[i] if i < len(vr.eps_implied_targets) else np.nan,
                "Hist_Reversion": vr.hist_reversion_targets[i]
                if i < len(vr.hist_reversion_targets)
                else np.nan,
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Master compute
# ---------------------------------------------------------------------------
def compute_valuations(snap: TickerSnapshot) -> ValuationResult:
    """Run all three valuation methods and return a ValuationResult."""
    a_high, a_low, a_mean = analyst_consensus(snap)
    eps_targets, eps_years = eps_implied_target(snap)
    hr_targets, hr_years, avg_pe = historical_reversion_target(snap)

    proj_dates = _projection_dates(eps_years)

    return ValuationResult(
        analyst_high=round(a_high, 2),
        analyst_low=round(a_low, 2),
        analyst_mean=round(a_mean, 2),
        eps_implied_targets=eps_targets,
        eps_implied_years=eps_years,
        hist_reversion_targets=hr_targets,
        hist_reversion_years=hr_years,
        hist_avg_pe=avg_pe,
        projection_dates=proj_dates,
    )
