"""Bond pricing and rate risk.

A bond is a stream of fixed cashflows. Price it by discounting each one on a
:class:`~rates.curve.Curve`; everything else — yield to maturity, duration,
convexity, DV01 — falls out of that price. Risk numbers are reported two ways:
analytically from the bond's own yield (the textbook formulas) and, for DV01, in
dollars per basis point so they add up across a portfolio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq


@dataclass
class Bond:
    """A fixed-rate coupon bond.

    ``coupon`` is the annual rate as a decimal (``0.04`` = 4%); ``freq`` is the
    number of coupons per year; ``maturity`` is in years.
    """

    maturity: float
    coupon: float
    face: float = 100.0
    freq: int = 2
    label: str = ""

    def cashflows(self):
        """Return ``(times, amounts)`` for every remaining payment."""
        n = max(1, int(round(self.maturity * self.freq)))
        times = self.maturity - np.arange(n)[::-1] / self.freq
        times = times[times > 1e-9]
        amounts = np.full(len(times), self.coupon / self.freq * self.face)
        amounts[-1] += self.face
        return times, amounts

    # -- pricing ----------------------------------------------------------- #
    def price(self, curve) -> float:
        """Present value of the cashflows discounted on ``curve``."""
        t, cf = self.cashflows()
        return float(np.sum(cf * curve.discount_factor(t)))

    def price_from_yield(self, y: float) -> float:
        """Price at a flat continuously-compounded yield ``y``."""
        t, cf = self.cashflows()
        return float(np.sum(cf * np.exp(-y * t)))

    def ytm(self, price: float) -> float:
        """Yield to maturity (continuous comp) that reproduces ``price``."""
        return float(brentq(lambda y: self.price_from_yield(y) - price, -0.5, 2.0))

    # -- rate risk --------------------------------------------------------- #
    def modified_duration(self, y: float) -> float:
        """Sensitivity of price to yield, ``-(1/P) dP/dy`` (years)."""
        t, cf = self.cashflows()
        pv = cf * np.exp(-y * t)
        return float(np.sum(t * pv) / pv.sum())

    def convexity(self, y: float) -> float:
        t, cf = self.cashflows()
        pv = cf * np.exp(-y * t)
        return float(np.sum(t ** 2 * pv) / pv.sum())

    def dv01(self, curve) -> float:
        """Dollar value of one basis point: price drop for a +1bp parallel shift."""
        up = self.price(curve.shift(level_bp=1.0))
        down = self.price(curve.shift(level_bp=-1.0))
        return (down - up) / 2.0


def price_portfolio(bonds, curve, positions=None) -> pd.DataFrame:
    """Price a book of bonds off one curve and tabulate per-bond rate risk.

    ``positions`` is the holding (face units) per bond; it scales market value
    and DV01 so the row totals describe the whole book. A ``TOTAL`` row is
    appended with the aggregate value, DV01, and value-weighted duration.
    """
    if positions is None:
        positions = [1.0] * len(bonds)

    rows = []
    for bond, qty in zip(bonds, positions):
        price = bond.price(curve)
        y = bond.ytm(price)
        mod_dur = bond.modified_duration(y)
        mv = price * qty
        rows.append({
            "Bond": bond.label or f"{bond.coupon:.2%} {bond.maturity:g}y",
            "Maturity": bond.maturity,
            "Coupon": bond.coupon,
            "Price": price,
            "YTM": y,
            "Mod. Duration": mod_dur,
            "Convexity": bond.convexity(y),
            "DV01": bond.dv01(curve) * qty,
            "Position": qty,
            "Mkt Value": mv,
        })

    df = pd.DataFrame(rows)
    total_mv = df["Mkt Value"].sum()
    total = {
        "Bond": "TOTAL",
        "Maturity": np.nan,
        "Coupon": np.nan,
        "Price": np.nan,
        "YTM": np.nan,
        "Mod. Duration": float(np.average(df["Mod. Duration"], weights=df["Mkt Value"]))
        if total_mv else np.nan,
        "Convexity": np.nan,
        "DV01": df["DV01"].sum(),
        "Position": np.nan,
        "Mkt Value": total_mv,
    }
    return pd.concat([df, pd.DataFrame([total])], ignore_index=True)


def scenario_pnl(bonds, base_curve, shocked_curve, positions=None) -> dict:
    """Reprice the book under a shocked curve and report the P&L."""
    if positions is None:
        positions = [1.0] * len(bonds)
    base = sum(b.price(base_curve) * q for b, q in zip(bonds, positions))
    shocked = sum(b.price(shocked_curve) * q for b, q in zip(bonds, positions))
    return {
        "base_value": base,
        "shocked_value": shocked,
        "pnl": shocked - base,
        "pnl_pct": (shocked - base) / base if base else 0.0,
    }
