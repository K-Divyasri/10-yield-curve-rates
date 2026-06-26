"""End-to-end check on synthetic data — no internet, no API key needed.

    python smoke_test.py

Bootstraps a curve, fits Nelson-Siegel(-Svensson), prices a bond book, applies
an FOMC-driven scenario, and simulates a short-rate fan — asserting the numbers
are finite and internally consistent at each step.
"""

import numpy as np

from rates.bond import Bond, price_portfolio, scenario_pnl
from rates.curve import (NelsonSiegel, NelsonSiegelSvensson,
                         bootstrap_zero_curve, fit_rmse)
from rates.data import make_synthetic_curve
from rates.scenario import SAMPLE_STATEMENTS, make_scenario
from rates.short_rate import Vasicek, build_model, fan_percentiles


def main() -> None:
    # --- curve ------------------------------------------------------------ #
    par = make_synthetic_curve()
    curve = bootstrap_zero_curve(par)
    print("=== Curve (par vs bootstrapped zero) ===")
    for t in [0.5, 1, 2, 5, 10, 30]:
        print(f"  {t:>4}y  par {par.reindex([t]).iloc[0]*100:6.3f}%   "
              f"zero {curve.zero_rate(t)*100:6.3f}%")

    # Re-pricing a par bond off the bootstrapped curve should return ~par.
    repriced = Bond(maturity=10, coupon=float(par.loc[10]), freq=2).price(curve)
    print(f"\n10y par bond repriced off zero curve: {repriced:.4f} (expect ~100)")
    assert abs(repriced - 100.0) < 0.5, "bootstrap not self-consistent"

    # --- parametric fit --------------------------------------------------- #
    ns = NelsonSiegel.fit(curve.tenors, curve.zero_rates)
    nss = NelsonSiegelSvensson.fit(curve.tenors, curve.zero_rates)
    rmse_ns = fit_rmse(ns, curve.tenors, curve.zero_rates)
    rmse_nss = fit_rmse(nss, curve.tenors, curve.zero_rates)
    print(f"\n=== Parametric fit RMSE ===\n  NS  {rmse_ns:5.2f} bp"
          f"\n  NSS {rmse_nss:5.2f} bp")
    assert rmse_nss < 15, "NSS fit is implausibly poor"

    # --- portfolio + risk ------------------------------------------------- #
    book = [
        Bond(2, 0.03, label="2y 3%"),
        Bond(5, 0.035, label="5y 3.5%"),
        Bond(10, 0.04, label="10y 4%"),
        Bond(30, 0.045, label="30y 4.5%"),
    ]
    positions = [100, 100, 100, 50]
    table = price_portfolio(book, curve, positions)
    print("\n=== Portfolio ===")
    print(table.round(4).to_string(index=False))

    total = table.iloc[-1]
    assert total["Bond"] == "TOTAL"
    # Longer bonds must carry more duration than shorter ones.
    durs = table.iloc[:-1].set_index("Bond")["Mod. Duration"]
    assert durs["30y 4.5%"] > durs["2y 3%"], "duration not monotone in maturity"
    # DV01 is the price gain per 1bp fall in rates (a positive magnitude); the
    # P&L checks below confirm the economic direction (rates up -> a loss).
    assert total["DV01"] > 0, "portfolio DV01 should be a positive magnitude"

    # --- FOMC scenario ---------------------------------------------------- #
    scen = make_scenario("heuristic")
    print("\n=== FOMC scenarios (heuristic) ===")
    for name, text in SAMPLE_STATEMENTS.items():
        shift = scen.map(text)
        shocked = shift.apply(curve)
        pnl = scenario_pnl(book, curve, shocked, positions)
        print(f"  {name:13s} level {shift.level_bp:+5.0f}bp  "
              f"slope {shift.slope_bp:+5.0f}bp  ->  P&L {pnl['pnl']:+9.2f} "
              f"({pnl['pnl_pct']:+.2%})")

    hawk = scen.map(SAMPLE_STATEMENTS["Hawkish hold"])
    dove = scen.map(SAMPLE_STATEMENTS["Dovish pivot"])
    assert hawk.level_bp > 0 > dove.level_bp, "tone mapping has the wrong sign"
    # Rates up should cost the long book money; rates down should help it.
    assert scenario_pnl(book, curve, hawk.apply(curve), positions)["pnl"] < 0
    assert scenario_pnl(book, curve, dove.apply(curve), positions)["pnl"] > 0

    # --- short-rate fan --------------------------------------------------- #
    vas = build_model("Vasicek", a=0.3, b=0.04, sigma=0.01, r0=0.03)
    times, paths = vas.simulate(T=5, n_steps=252, n_paths=300, seed=1)
    fan = fan_percentiles(paths)
    print("\n=== Vasicek 5y short-rate fan (terminal) ===")
    for lv in (5, 50, 95):
        print(f"  p{lv:<2d}  {fan[lv][-1]*100:5.2f}%")
    assert np.all(np.isfinite(paths)), "non-finite short-rate paths"
    assert fan[95][-1] > fan[5][-1], "fan percentiles inverted"
    # Vasicek analytic discount factor must be in (0, 1].
    assert 0 < vas.discount_factor(10) <= 1

    print("\nAll smoke-test assertions passed. [OK]")


if __name__ == "__main__":
    main()
