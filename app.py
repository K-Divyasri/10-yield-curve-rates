"""Streamlit UI for the Yield-Curve Builder + Rates Scenario Engine.

    streamlit run app.py

Build a zero curve from Treasury par yields, fit Nelson-Siegel(-Svensson), price
a bond book with duration/convexity/DV01, shock the curve from an FOMC statement,
and simulate a short-rate scenario fan.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def _load_dotenv() -> None:
    """Populate os.environ from a local .env, if present (no dependency)."""
    env = Path(__file__).with_name(".env")
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip())


_load_dotenv()

from rates.bond import Bond, price_portfolio, scenario_pnl
from rates.curve import (NelsonSiegel, NelsonSiegelSvensson,
                         bootstrap_zero_curve, fit_rmse)
from rates.data import make_synthetic_curve, load_fred_curve
from rates.scenario import SAMPLE_STATEMENTS, make_scenario
from rates.short_rate import build_model, fan_percentiles

st.set_page_config(page_title="Yield-Curve & Rates Engine", page_icon="📈",
                   layout="wide")
st.title("📈 Yield-Curve Builder + Rates Scenario Engine")
st.caption(
    "Bootstrap a zero curve from Treasury par yields, price a bond book off it, "
    "and stress it against rate scenarios. Educational, not financial advice."
)

GRID = np.linspace(0.1, 30.0, 200)  # smooth tenor grid for plotting


# --------------------------------------------------------------------------- #
# Sidebar — data source
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Curve data")
    source = st.radio("Source", ["Demo (synthetic)", "FRED (live Treasury)"],
                      index=0)
    if source == "FRED (live Treasury)":
        as_of = st.text_input("As of (YYYY-MM-DD, blank = latest)", "").strip()
    else:
        level = st.slider("Long-run level", 0.01, 0.07, 0.040, 0.0025,
                          format="%.4f")
        slope = st.slider("Short-end spread", -0.04, 0.02, -0.015, 0.0025,
                          format="%.4f",
                          help="Negative = upward-sloping (normal) curve.")
        seed = st.number_input("Random seed", 0, 9999, 42)

    st.header("Parametric fit")
    fit_choice = st.radio("Model", ["Nelson-Siegel-Svensson", "Nelson-Siegel"],
                          index=0)


@st.cache_data(show_spinner=False)
def _load_curve(source, **kw) -> pd.Series:
    if source == "FRED (live Treasury)":
        return load_fred_curve(kw.get("as_of") or None)
    return make_synthetic_curve(level=kw["level"], slope=kw["slope"],
                                seed=kw["seed"])


try:
    if source == "FRED (live Treasury)":
        par = _load_curve(source, as_of=as_of)
    else:
        par = _load_curve(source, level=level, slope=slope, seed=seed)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load curve data: {exc}")
    st.stop()

curve = bootstrap_zero_curve(par)
Model = (NelsonSiegelSvensson if fit_choice.startswith("Nelson-Siegel-S")
         else NelsonSiegel)
fitted = Model.fit(curve.tenors, curve.zero_rates)
rmse = fit_rmse(fitted, curve.tenors, curve.zero_rates)


# --------------------------------------------------------------------------- #
# 1. The curve
# --------------------------------------------------------------------------- #
st.subheader("1 · The curve")
c1, c2 = st.columns([3, 1])

with c1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=par.index, y=par.values * 100, name="Par yield",
                             mode="markers", marker=dict(size=8, color="#888")))
    fig.add_trace(go.Scatter(x=curve.tenors, y=curve.zero_rates * 100,
                             name="Bootstrapped zero", mode="lines+markers",
                             line=dict(color="#2E86DE")))
    fig.add_trace(go.Scatter(x=GRID, y=fitted(GRID) * 100, name=fit_choice,
                             line=dict(color="#E67E22", dash="dash")))
    fig.update_layout(height=420, xaxis_title="Maturity (years)",
                      yaxis_title="Rate (%)", legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.metric("Fit RMSE", f"{rmse:.2f} bp",
              help="How closely the parametric model tracks the zero curve.")
    st.metric("2s10s slope",
              f"{(curve.zero_rate(10) - curve.zero_rate(2)) * 1e4:+.0f} bp",
              help="10y minus 2y zero rate — negative means inverted.")
    st.caption("**Fitted parameters**")
    st.json({k: round(v, 4) for k, v in fitted.params.items()})

st.caption(
    "The *par* curve quotes the coupon that prices a bond to par at each tenor; "
    "bootstrapping strips out the coupons to recover *zero* rates, which is what "
    "actually discounts a cashflow. The dashed line is the smooth model fit."
)


# --------------------------------------------------------------------------- #
# 2. Bond portfolio
# --------------------------------------------------------------------------- #
st.subheader("2 · Bond portfolio & rate risk")
st.caption("Edit the book — each bond is priced off the bootstrapped zero curve.")

default_book = pd.DataFrame({
    "Maturity": [2.0, 5.0, 10.0, 30.0],
    "Coupon %": [3.0, 3.5, 4.0, 4.5],
    "Position": [100.0, 100.0, 100.0, 50.0],
})
edited = st.data_editor(default_book, num_rows="dynamic",
                        use_container_width=True, key="book")
edited = edited.dropna(subset=["Maturity", "Coupon %"])

if edited.empty:
    st.info("Add at least one bond to price the book.")
    st.stop()

book = [Bond(float(r["Maturity"]), float(r["Coupon %"]) / 100.0,
             label=f"{r['Coupon %']:g}% {r['Maturity']:g}y")
        for _, r in edited.iterrows()]
positions = [float(r.get("Position") or 1.0) for _, r in edited.iterrows()]

table = price_portfolio(book, curve, positions)
show = table.copy()
show["Coupon"] = (show["Coupon"] * 100).round(3)
show["YTM"] = (show["YTM"] * 100).round(3)
for col in ["Price", "Mod. Duration", "Convexity", "DV01", "Mkt Value"]:
    show[col] = show[col].round(2)
st.dataframe(show, use_container_width=True, hide_index=True)

total = table.iloc[-1]
m1, m2, m3 = st.columns(3)
m1.metric("Portfolio value", f"{total['Mkt Value']:,.0f}")
m2.metric("Portfolio DV01", f"{total['DV01']:,.2f}",
          help="Value gained per 1bp fall in rates (lost per 1bp rise).")
m3.metric("Duration (wtd)", f"{total['Mod. Duration']:.2f} yrs")


# --------------------------------------------------------------------------- #
# 3. FOMC scenario
# --------------------------------------------------------------------------- #
st.subheader("3 · FOMC statement → curve scenario")
gate = make_scenario("auto")
backend = "LLM (Anthropic)" if gate.source == "llm" else "Heuristic (offline)"
st.caption(f"Scenario backend: **{backend}**. "
           "Set `ANTHROPIC_API_KEY` to use the LLM; otherwise a transparent "
           "keyword model maps tone to a curve shift.")

preset = st.selectbox("Sample statement", list(SAMPLE_STATEMENTS), index=0)
text = st.text_area("FOMC statement", SAMPLE_STATEMENTS[preset], height=160)

if st.button("Map statement to scenario", type="primary"):
    shift = gate.map(text)
    shocked = shift.apply(curve)
    pnl = scenario_pnl(book, curve, shocked, positions)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Level", f"{shift.level_bp:+.0f} bp")
    s2.metric("Slope", f"{shift.slope_bp:+.0f} bp")
    s3.metric("Curvature", f"{shift.curvature_bp:+.0f} bp")
    s4.metric("Portfolio P&L", f"{pnl['pnl']:+,.0f}", f"{pnl['pnl_pct']:+.2%}")
    st.info(shift.rationale)

    sf = go.Figure()
    sf.add_trace(go.Scatter(x=curve.tenors, y=curve.zero_rates * 100,
                            name="Current", line=dict(color="#2E86DE")))
    sf.add_trace(go.Scatter(x=shocked.tenors, y=shocked.zero_rates * 100,
                            name="Scenario", line=dict(color="#E74C3C")))
    sf.update_layout(height=360, xaxis_title="Maturity (years)",
                     yaxis_title="Zero rate (%)", legend=dict(orientation="h"))
    st.plotly_chart(sf, use_container_width=True)


# --------------------------------------------------------------------------- #
# 4. Short-rate scenario fan
# --------------------------------------------------------------------------- #
st.subheader("4 · Short-rate scenario fan")
st.caption("Simulate where the short rate could drift, with a percentile fan.")

f1, f2, f3 = st.columns(3)
with f1:
    model_name = st.selectbox("Model", ["Vasicek", "CIR", "Hull-White"])
    horizon = st.slider("Horizon (years)", 1, 10, 5)
with f2:
    a = st.slider("Mean-reversion speed a", 0.05, 1.0, 0.30, 0.05)
    sigma = st.slider("Volatility σ", 0.002, 0.10, 0.012, 0.002, format="%.3f")
with f3:
    n_paths = st.select_slider("Paths", [200, 500, 1000, 2000], value=500)
    if model_name != "Hull-White":
        b = st.slider("Long-run mean b", 0.0, 0.08, 0.04, 0.005)

r0 = float(curve.zero_rate(0.1))
kw = dict(a=a, sigma=sigma)
if model_name == "Hull-White":
    model = build_model(model_name, curve=curve, **kw)
else:
    model = build_model(model_name, a=a, b=b, sigma=sigma, r0=r0)

times, paths = model.simulate(T=horizon, n_steps=252, n_paths=int(n_paths), seed=7)
fan = fan_percentiles(paths)

ff = go.Figure()
ff.add_trace(go.Scatter(x=times, y=fan[50] * 100, name="median",
                        line=dict(color="#2E86DE")))
for lo, hi, shade in [(25, 75, "rgba(46,134,222,0.30)"),
                      (5, 95, "rgba(46,134,222,0.15)")]:
    ff.add_trace(go.Scatter(x=times, y=fan[hi] * 100, line=dict(width=0),
                            showlegend=False, hoverinfo="skip"))
    ff.add_trace(go.Scatter(x=times, y=fan[lo] * 100, fill="tonexty",
                            fillcolor=shade, line=dict(width=0),
                            name=f"{lo}–{hi}%", hoverinfo="skip"))
ff.update_layout(height=380, xaxis_title="Years ahead",
                 yaxis_title="Short rate (%)", legend=dict(orientation="h"))
st.plotly_chart(ff, use_container_width=True)

if model_name == "CIR" and not model.feller_ok:
    st.warning("Feller condition 2ab ≥ σ² is violated — paths can hit zero.")

st.divider()
st.caption(
    "Bootstrapped on continuous compounding · no-lookahead scenario shifts · "
    "short-rate parameters are illustrative, not calibrated. See the spec in "
    "../project-specs/10-yield-curve-rates.md."
)
