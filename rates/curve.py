"""Yield-curve construction.

The Treasury par (constant-maturity) curve quotes the *coupon rate* that prices a
bond to par at each tenor. To value an arbitrary bond you instead need *zero*
(spot) rates — the rate that discounts a single cashflow at one date.
``bootstrap_zero_curve`` recovers those one maturity at a time; ``NelsonSiegel``
and ``NelsonSiegelSvensson`` then fit a smooth, low-parameter model on top so the
curve interpolates between quotes and extrapolates past the long end sensibly.

All rates here are continuously compounded, so a discount factor is simply
``exp(-z(t) * t)``. The short-end T-bill quotes (tenors under half a year) are
treated directly as zero rates — a minor approximation that keeps the whole curve
on one compounding convention.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


class Curve:
    """A zero (spot) curve, stored as continuously-compounded rates per tenor.

    Rates between the stored tenors are linearly interpolated; outside the range
    the nearest endpoint is held flat (``np.interp`` default).
    """

    def __init__(self, tenors, zero_rates):
        order = np.argsort(np.asarray(tenors, float))
        self.tenors = np.asarray(tenors, float)[order]
        self.zero_rates = np.asarray(zero_rates, float)[order]

    def zero_rate(self, t):
        return np.interp(t, self.tenors, self.zero_rates)

    def discount_factor(self, t):
        t = np.asarray(t, float)
        return np.exp(-self.zero_rate(t) * t)

    def forward_rate(self, t1, t2):
        """Continuously-compounded forward rate between ``t1`` and ``t2``."""
        df1, df2 = self.discount_factor(t1), self.discount_factor(t2)
        return np.log(df1 / df2) / (t2 - t1)

    def par_yield(self, t, freq: int = 2):
        """The coupon rate that prices a ``freq``-pay bond maturing at ``t`` to par."""
        times = np.arange(1.0 / freq, t + 1e-9, 1.0 / freq)
        dfs = self.discount_factor(times)
        return freq * (1.0 - self.discount_factor(t)) / dfs.sum()

    def shift(self, level_bp: float = 0.0, slope_bp: float = 0.0,
              curvature_bp: float = 0.0) -> "Curve":
        """Return a new curve under a level / slope / curvature scenario shift.

        Shifts are given in basis points and applied with interpretable loadings:

          * **level** moves every tenor in parallel,
          * **slope** is a steepener — short rates down, long rates up,
          * **curvature** is a butterfly — the belly moves against the wings.
        """
        t = self.tenors
        x = (t - t.min()) / (t.max() - t.min()) if t.max() > t.min() else np.zeros_like(t)
        level_load = np.ones_like(t)
        slope_load = 2.0 * x - 1.0               # -1 short ... +1 long
        curv_load = 1.0 - 2.0 * np.abs(2.0 * x - 1.0)  # +1 belly ... -1 wings
        delta = (level_bp * level_load
                 + slope_bp * slope_load
                 + curvature_bp * curv_load) / 1e4
        return Curve(t, self.zero_rates + delta)

    def to_frame(self):
        import pandas as pd
        return pd.DataFrame({"tenor": self.tenors, "zero_rate": self.zero_rates})


def bootstrap_zero_curve(par_yields, freq: int = 2) -> Curve:
    """Bootstrap a zero curve from a par-yield curve.

    ``par_yields`` is a pandas Series of par (coupon) yields indexed by tenor in
    years (e.g. ``0.25, 0.5, 1, 2, ..., 30``), as decimals. Coupon-bearing
    tenors are interpolated onto a regular ``freq``-per-year grid and the discount
    factors are solved forward; very short tenors are taken as zero-coupon bills.
    """
    par = par_yields.sort_index()
    tenors = par.index.values.astype(float)
    yields = par.values.astype(float)
    dt = 1.0 / freq

    grid = np.round(np.arange(dt, tenors[-1] + 1e-9, dt), 6)
    par_grid = np.interp(grid, tenors, yields)

    dfs = np.empty(len(grid))
    running = 0.0  # sum of discount factors at earlier coupon dates
    for k, c in enumerate(par_grid):
        cpn = c / freq
        dfs[k] = (1.0 - cpn * running) / (1.0 + cpn)
        running += dfs[k]
    zero_grid = -np.log(dfs) / grid

    # Tenors below the first coupon date: treat the quote as the zero rate.
    short_mask = tenors < grid[0]
    all_t = np.concatenate([tenors[short_mask], grid])
    all_z = np.concatenate([yields[short_mask], zero_grid])
    return Curve(all_t, all_z)


# --------------------------------------------------------------------------- #
# Nelson-Siegel family
# --------------------------------------------------------------------------- #
def _ns_terms(t, lam):
    """The Nelson-Siegel slope and curvature loadings at tenor ``t``."""
    x = np.asarray(t, float) / lam
    slope = (1.0 - np.exp(-x)) / x
    curv = slope - np.exp(-x)
    return slope, curv


class NelsonSiegel:
    """Three-factor Nelson-Siegel curve: level, slope, curvature + one decay.

    ``y(t) = b0 + b1·slope(t) + b2·curv(t)`` — b0 is the long-run level, b1 the
    short-end spread, b2 the hump, and ``lam`` sets where the hump sits.
    """

    def __init__(self, b0, b1, b2, lam):
        self.b0, self.b1, self.b2, self.lam = b0, b1, b2, lam

    @property
    def params(self):
        return {"beta0": self.b0, "beta1": self.b1, "beta2": self.b2, "lambda": self.lam}

    def __call__(self, t):
        slope, curv = _ns_terms(t, self.lam)
        return self.b0 + self.b1 * slope + self.b2 * curv

    @classmethod
    def fit(cls, tenors, rates) -> "NelsonSiegel":
        tenors = np.asarray(tenors, float)
        rates = np.asarray(rates, float)
        long_level = rates[-1]

        def resid(p):
            b0, b1, b2, lam = p
            slope, curv = _ns_terms(tenors, lam)
            return b0 + b1 * slope + b2 * curv - rates

        p0 = [long_level, rates[0] - long_level, 0.0, 2.0]
        sol = least_squares(resid, p0,
                            bounds=([-1, -1, -1, 0.05], [1, 1, 1, 30.0]))
        return cls(*sol.x)


class NelsonSiegelSvensson:
    """Nelson-Siegel with a second hump (Svensson, 1994) — the curve central
    banks publish, since it captures both a short and a long hump."""

    def __init__(self, b0, b1, b2, b3, lam1, lam2):
        self.b0, self.b1, self.b2, self.b3 = b0, b1, b2, b3
        self.lam1, self.lam2 = lam1, lam2

    @property
    def params(self):
        return {"beta0": self.b0, "beta1": self.b1, "beta2": self.b2,
                "beta3": self.b3, "lambda1": self.lam1, "lambda2": self.lam2}

    def __call__(self, t):
        slope1, curv1 = _ns_terms(t, self.lam1)
        _, curv2 = _ns_terms(t, self.lam2)
        return self.b0 + self.b1 * slope1 + self.b2 * curv1 + self.b3 * curv2

    @classmethod
    def fit(cls, tenors, rates) -> "NelsonSiegelSvensson":
        tenors = np.asarray(tenors, float)
        rates = np.asarray(rates, float)
        long_level = rates[-1]

        def resid(p):
            b0, b1, b2, b3, lam1, lam2 = p
            slope1, curv1 = _ns_terms(tenors, lam1)
            _, curv2 = _ns_terms(tenors, lam2)
            return b0 + b1 * slope1 + b2 * curv1 + b3 * curv2 - rates

        p0 = [long_level, rates[0] - long_level, 0.0, 0.0, 1.5, 8.0]
        sol = least_squares(
            resid, p0,
            bounds=([-1, -1, -1, -1, 0.05, 0.05], [1, 1, 1, 1, 30.0, 30.0]))
        return cls(*sol.x)


def fit_rmse(model, tenors, rates) -> float:
    """Root-mean-square fit error of a parametric model, in basis points."""
    pred = model(np.asarray(tenors, float))
    return float(np.sqrt(np.mean((pred - np.asarray(rates, float)) ** 2)) * 1e4)
