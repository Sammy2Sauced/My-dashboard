"""
Stock Valuation & Price-Target Dashboard
─────────────────────────────────────────
Palantir-style dark UI  •  Streamlit + Plotly
Launch:  streamlit run app.py
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from data_fetcher import fetch_all, TickerSnapshot
from valuation_engine import compute_valuations, build_cone_df, ValuationResult

# ───────────────────────────────────────────────────────────────────────────
# Page config & global CSS (Palantir dark theme)
# ───────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Valuation Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CSS = """
<style>
/* ── base dark canvas ────────────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    background-color: #0a0e17;
    color: #c8d6e5;
}
[data-testid="stSidebar"] {
    background-color: #0d1220;
    border-right: 1px solid #1a2332;
}
[data-testid="stHeader"] {
    background-color: #0a0e17;
}

/* ── monospace for financial data ────────────────────────────────── */
.stMetric, .stDataFrame, code, pre, .stTable {
    font-family: 'JetBrains Mono', 'Fira Code', 'Cascadia Code', monospace !important;
}

/* ── metric cards ────────────────────────────────────────────────── */
[data-testid="stMetricValue"] {
    color: #00e5ff;
    font-size: 1.4rem !important;
    font-family: 'JetBrains Mono', monospace !important;
}
[data-testid="stMetricLabel"] {
    color: #7f8fa6;
    text-transform: uppercase;
    font-size: 0.7rem !important;
    letter-spacing: 0.12em;
}
[data-testid="stMetricDelta"] > div {
    font-family: 'JetBrains Mono', monospace !important;
}

/* ── section separators ──────────────────────────────────────────── */
hr {
    border-color: #1a2332;
}

/* ── sidebar inputs ──────────────────────────────────────────────── */
.stTextInput > div > div > input {
    background-color: #111827;
    color: #00e5ff;
    border: 1px solid #1e3a5f;
    font-family: 'JetBrains Mono', monospace;
}
.stCheckbox label span {
    color: #c8d6e5 !important;
}

/* ── dataframe styling ───────────────────────────────────────────── */
.stDataFrame {
    border: 1px solid #1a2332;
    border-radius: 4px;
}

/* ── pane borders ────────────────────────────────────────────────── */
[data-testid="column"] {
    border: 1px solid #1a2332;
    border-radius: 6px;
    padding: 0.5rem;
    background-color: #0d1220;
}

/* ── neon heading accents ────────────────────────────────────────── */
h1, h2, h3 { color: #00e5ff; }
h4, h5, h6 { color: #ffab00; }
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)


# ───────────────────────────────────────────────────────────────────────────
# Plotly template (shared across all charts)
# ───────────────────────────────────────────────────────────────────────────
_PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#0a0e17",
    plot_bgcolor="#0d1220",
    font=dict(family="JetBrains Mono, Fira Code, monospace", color="#c8d6e5", size=11),
    margin=dict(l=50, r=30, t=40, b=40),
    legend=dict(
        bgcolor="rgba(13,18,32,0.85)",
        bordercolor="#1a2332",
        borderwidth=1,
        font=dict(size=10),
    ),
    xaxis=dict(gridcolor="#1a2332", zerolinecolor="#1a2332"),
    yaxis=dict(gridcolor="#1a2332", zerolinecolor="#1a2332", tickprefix="$"),
)

CYAN = "#00e5ff"
AMBER = "#ffab00"
MAGENTA = "#ff4081"
GREEN = "#00e676"
MUTED = "#546e7a"


# ───────────────────────────────────────────────────────────────────────────
# Sidebar
# ───────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("## ⬡ VALUATION TERMINAL")
st.sidebar.markdown("---")
ticker_input = st.sidebar.text_input(
    "TICKER", value=config.DEFAULT_TICKER, max_chars=10
).upper().strip()

st.sidebar.markdown("#### Projection Overlays")
show_analyst = st.sidebar.checkbox("Analyst Consensus Cone", value=True)
show_eps = st.sidebar.checkbox("EPS-Implied Target", value=True)
show_hist = st.sidebar.checkbox("Historical Reversion Target", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown("#### Data Sources")
st.sidebar.caption("• yfinance — historical OHLCV, P/E, EPS")
st.sidebar.caption("• FMP — analyst targets, EPS guidance")
st.sidebar.caption("• Finnhub — recommendations (optional)")
if config.FMP_API_KEY == "YOUR_FMP_API_KEY":
    st.sidebar.warning("FMP key not set — using demo data")
if config.FINNHUB_API_KEY == "YOUR_FINNHUB_API_KEY":
    st.sidebar.info("Finnhub key not set — some features limited")


# ───────────────────────────────────────────────────────────────────────────
# Data load (cached)
# ───────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner="Pulling market data …")
def load(ticker: str):
    snap = fetch_all(ticker)
    vr = compute_valuations(snap)
    cone = build_cone_df(snap, vr)
    return snap, vr, cone


if not ticker_input:
    st.warning("Enter a ticker in the sidebar to begin.")
    st.stop()

try:
    snap, vr, cone_df = load(ticker_input)
except Exception as exc:
    st.error(f"Failed to load data for **{ticker_input}**: {exc}")
    st.stop()


# ───────────────────────────────────────────────────────────────────────────
# Header row — key metrics
# ───────────────────────────────────────────────────────────────────────────
st.markdown(f"# {snap.ticker}")
mcap_str = (
    f"${snap.market_cap / 1e9:.1f}B" if snap.market_cap and snap.market_cap > 1e9
    else f"${snap.market_cap / 1e6:.0f}M" if snap.market_cap else "N/A"
)

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Price", f"${snap.current_price:,.2f}")
c2.metric("Trailing P/E", f"{snap.trailing_pe:.1f}" if snap.trailing_pe else "N/A")
c3.metric("Forward P/E", f"{snap.forward_pe:.1f}" if snap.forward_pe else "N/A")
c4.metric("Fwd EPS", f"${snap.forward_eps:.2f}" if snap.forward_eps else "N/A")
c5.metric("Hist Avg P/E", f"{vr.hist_avg_pe:.1f}")
c6.metric("Market Cap", mcap_str)

# Earnings staleness banner
if snap.last_earnings_date:
    days_since = (dt.date.today() - snap.last_earnings_date).days
    st.caption(
        f"Last earnings: **{snap.last_earnings_date.isoformat()}** "
        f"({days_since}d ago)"
    )
    stale_count = sum(1 for t in snap.analyst_targets if t.is_stale)
    if stale_count:
        st.warning(
            f"⚠ {stale_count} analyst estimate(s) pre-date the most recent "
            f"earnings report and are flagged **Stale**."
        )

st.markdown("---")

# ───────────────────────────────────────────────────────────────────────────
# Primary chart: historical price + forward cone
# ───────────────────────────────────────────────────────────────────────────
st.markdown("### Price History & Forward Valuation Cone")

fig = go.Figure()
fig.update_layout(**_PLOTLY_LAYOUT, height=520)

# Historical price
if not snap.hist_prices.empty:
    fig.add_trace(
        go.Scatter(
            x=snap.hist_prices.index,
            y=snap.hist_prices["Close"],
            mode="lines",
            name="Close",
            line=dict(color=CYAN, width=1.5),
        )
    )

# ── Analyst consensus cone ──────────────────────────────────────────────
if show_analyst and not cone_df.empty:
    fig.add_trace(
        go.Scatter(
            x=cone_df["Date"], y=cone_df["Analyst_High"],
            mode="lines", name="Analyst High",
            line=dict(color=AMBER, width=1, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cone_df["Date"], y=cone_df["Analyst_Low"],
            mode="lines", name="Analyst Low",
            line=dict(color=AMBER, width=1, dash="dash"),
            fill="tonexty",
            fillcolor="rgba(255,171,0,0.08)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cone_df["Date"], y=cone_df["Analyst_Mean"],
            mode="lines+markers", name="Analyst Mean",
            line=dict(color=AMBER, width=2),
            marker=dict(size=5),
        )
    )

# ── EPS-implied target ──────────────────────────────────────────────────
if show_eps and not cone_df.empty:
    fig.add_trace(
        go.Scatter(
            x=cone_df["Date"], y=cone_df["EPS_Implied"],
            mode="lines+markers", name="EPS-Implied",
            line=dict(color=MAGENTA, width=2),
            marker=dict(size=6, symbol="diamond"),
        )
    )

# ── Historical reversion target ─────────────────────────────────────────
if show_hist and not cone_df.empty:
    fig.add_trace(
        go.Scatter(
            x=cone_df["Date"], y=cone_df["Hist_Reversion"],
            mode="lines+markers", name="Hist Reversion",
            line=dict(color=GREEN, width=2, dash="dot"),
            marker=dict(size=6, symbol="square"),
        )
    )

# Current price reference line
fig.add_hline(
    y=snap.current_price, line_dash="dot", line_color=MUTED,
    annotation_text=f"Current ${snap.current_price:,.2f}",
    annotation_font_color=MUTED,
)

st.plotly_chart(fig, use_container_width=True)

# ───────────────────────────────────────────────────────────────────────────
# Valuation summary table
# ───────────────────────────────────────────────────────────────────────────
st.markdown("### Valuation Summary")
left, right = st.columns(2)

with left:
    st.markdown("#### Analyst Consensus")
    ac1, ac2, ac3 = st.columns(3)
    ac1.metric("High", f"${vr.analyst_high:,.2f}",
               delta=f"{(vr.analyst_high / snap.current_price - 1) * 100:+.1f}%")
    ac2.metric("Mean", f"${vr.analyst_mean:,.2f}",
               delta=f"{(vr.analyst_mean / snap.current_price - 1) * 100:+.1f}%")
    ac3.metric("Low", f"${vr.analyst_low:,.2f}",
               delta=f"{(vr.analyst_low / snap.current_price - 1) * 100:+.1f}%")

with right:
    st.markdown("#### Model Targets (by year)")
    rows = []
    for i, yr in enumerate(vr.eps_implied_years):
        eps_t = vr.eps_implied_targets[i] if i < len(vr.eps_implied_targets) else None
        hr_t = vr.hist_reversion_targets[i] if i < len(vr.hist_reversion_targets) else None
        rows.append({
            "Year": yr,
            "EPS-Implied": f"${eps_t:,.2f}" if eps_t else "—",
            "Hist Reversion": f"${hr_t:,.2f}" if hr_t else "—",
            "Δ EPS-Impl": f"{(eps_t / snap.current_price - 1) * 100:+.1f}%" if eps_t else "—",
            "Δ Hist-Rev": f"{(hr_t / snap.current_price - 1) * 100:+.1f}%" if hr_t else "—",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.markdown("---")

# ───────────────────────────────────────────────────────────────────────────
# Analyst track record / bias table
# ───────────────────────────────────────────────────────────────────────────
st.markdown("### Analyst Track Record & Bias")

if snap.analyst_track_record.empty:
    st.info("No analyst track-record data available.")
else:
    display_df = snap.analyst_track_record.copy()
    display_df["Current_Target"] = display_df["Current_Target"].map("${:,.2f}".format)
    display_df["Avg_Target"] = display_df["Avg_Target"].map("${:,.2f}".format)
    display_df["Bias_pct"] = display_df["Bias_pct"].map("{:+.1f}%".format)
    display_df["Latest_Stale"] = display_df["Latest_Stale"].map(
        lambda x: "⚠ STALE" if x else "✓"
    )
    display_df = display_df.rename(columns={
        "Firm": "Firm",
        "Current_Target": "Current Target",
        "Avg_Target": "Avg Target",
        "Num_Estimates": "# Est",
        "Bias_pct": "Bias %",
        "Latest_Date": "Last Updated",
        "Latest_Stale": "Status",
    })

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Bias %": st.column_config.TextColumn(help="Positive = historically bullish vs realized price"),
            "Status": st.column_config.TextColumn(help="STALE = estimate pre-dates latest earnings"),
        },
    )

st.markdown("---")

# ───────────────────────────────────────────────────────────────────────────
# Historical P/E chart
# ───────────────────────────────────────────────────────────────────────────
st.markdown("### Historical P/E Ratio")

if snap.hist_pe_ratios.empty:
    st.info("Insufficient data for historical P/E chart.")
else:
    pe_fig = go.Figure()
    pe_fig.update_layout(**_PLOTLY_LAYOUT, height=300, yaxis_tickprefix="")

    pe_fig.add_trace(
        go.Scatter(
            x=snap.hist_pe_ratios.index,
            y=snap.hist_pe_ratios["PE"],
            mode="lines",
            name="Trailing P/E",
            line=dict(color=CYAN, width=1.2),
        )
    )
    pe_fig.add_hline(
        y=vr.hist_avg_pe, line_dash="dash", line_color=AMBER,
        annotation_text=f"5yr Avg {vr.hist_avg_pe:.1f}",
        annotation_font_color=AMBER,
    )

    st.plotly_chart(pe_fig, use_container_width=True)

# ───────────────────────────────────────────────────────────────────────────
# EPS Guidance table
# ───────────────────────────────────────────────────────────────────────────
st.markdown("### EPS Guidance")

if snap.eps_guidance:
    eps_rows = [
        {
            "Fiscal Year": g.fiscal_year,
            "EPS Estimate": f"${g.eps_estimate:.2f}",
            "Source": g.source,
            "Date": g.date,
        }
        for g in snap.eps_guidance
    ]
    st.dataframe(pd.DataFrame(eps_rows), use_container_width=True, hide_index=True)
else:
    st.info("No EPS guidance available.")

# ───────────────────────────────────────────────────────────────────────────
# Footer
# ───────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Data from yfinance, Financial Modeling Prep, and Finnhub. "
    "Not financial advice. Estimates may be delayed or stale."
)
