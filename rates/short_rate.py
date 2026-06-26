"""Short-rate models for rate-scenario fans.

These describe how the instantaneous short rate evolves, which lets us simulate
where the curve could go and draw a fan chart of plausible paths:

  * **Vasicek** — Gaussian mean reversion; simple, can go negative, closed-form
    bond prices.
  * **CIR** — square-root diffusion that keeps rates non-negative (when the
    Feller condition holds), also closed-form.
  * **Hull-White** — Vasicek with a time-dependent drift fitted so the model
    reprices today's curve exactly; the natural choice when you start from a
    real curve.

Parameters are illustrative (set by the user), not calibrated to historical rate
moves — the goal is an honest scenario fan, not a point forecast.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Vasicek:
    """``dr = a(b - r)dt + sigma dW`` — ``a`` reversion speed, ``b`` long mean."""

    a: float = 0.3
    b: float = 0.04
    sigma: float = 0.01
    r0: float = 0.03

    def simulate(self, T: float = 5.0, n_steps: int = 252, n_paths: int = 500,
                 seed: int = 0):
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        r = np.empty((n_paths, n_steps + 1))
        r[:, 0] = self.r0
        sqrt_dt = np.sqrt(dt)
        for k in range(n_steps):
            dw = rng.normal(0.0, sqrt_dt, n_paths)
            r[:, k + 1] = r[:, k] + self.a * (self.b - r[:, k]) * dt + self.sigma * dw
        times = np.linspace(0.0, T, n_steps + 1)
        return times, r

    def _AB(self, tau):
        a, sig = self.a, self.sigma
        B = (1.0 - np.exp(-a * tau)) / a
        A = np.exp((self.b - sig ** 2 / (2 * a ** 2)) * (B - tau)
                   - sig ** 2 * B ** 2 / (4 * a))
        return A, B

    def discount_factor(self, tau, r=None):
        r = self.r0 if r is None else r
        A, B = self._AB(tau)
        return A * np.exp(-B * r)

    def zero_rate(self, tau, r=None):
        return -np.log(self.discount_factor(tau, r)) / tau


@dataclass
class CIR:
    """``dr = a(b - r)dt + sigma sqrt(r) dW`` — non-negative under Feller."""

    a: float = 0.3
    b: float = 0.04
    sigma: float = 0.06
    r0: float = 0.03

    @property
    def feller_ok(self) -> bool:
        return 2 * self.a * self.b >= self.sigma ** 2

    def simulate(self, T: float = 5.0, n_steps: int = 252, n_paths: int = 500,
                 seed: int = 0):
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        r = np.empty((n_paths, n_steps + 1))
        r[:, 0] = self.r0
        sqrt_dt = np.sqrt(dt)
        for k in range(n_steps):
            dw = rng.normal(0.0, sqrt_dt, n_paths)
            rk = np.maximum(r[:, k], 0.0)  # full-truncation keeps the sqrt real
            r[:, k + 1] = rk + self.a * (self.b - rk) * dt + self.sigma * np.sqrt(rk) * dw
        return np.linspace(0.0, T, n_steps + 1), np.maximum(r, 0.0)

    def discount_factor(self, tau, r=None):
        r = self.r0 if r is None else r
        a, b, sig = self.a, self.b, self.sigma
        h = np.sqrt(a ** 2 + 2 * sig ** 2)
        e = np.exp(h * tau) - 1.0
        A = ((2 * h * np.exp((a + h) * tau / 2)) / (2 * h + (a + h) * e)) ** (2 * a * b / sig ** 2)
        B = 2 * e / (2 * h + (a + h) * e)
        return A * np.exp(-B * r)

    def zero_rate(self, tau, r=None):
        return -np.log(self.discount_factor(tau, r)) / tau


@dataclass
class HullWhite:
    """Hull-White: ``dr = (theta(t) - a r)dt + sigma dW`` fitted to a curve.

    ``theta(t)`` is reconstructed from the curve's instantaneous forward rate so
    simulated paths are, on average, consistent with today's term structure.
    """

    a: float
    sigma: float
    times: np.ndarray
    theta: np.ndarray
    r0: float

    @classmethod
    def from_curve(cls, curve, a: float = 0.1, sigma: float = 0.01,
                   T: float = 30.0, n: int = 360) -> "HullWhite":
        grid = np.linspace(1e-4, T, n)
        h = grid[1] - grid[0]
        # Instantaneous forward f(0,t) and its slope, by finite difference.
        f = curve.forward_rate(np.maximum(grid - h / 2, 1e-5), grid + h / 2)
        dfdt = np.gradient(f, grid)
        theta = dfdt + a * f + (sigma ** 2) / (2 * a) * (1.0 - np.exp(-2 * a * grid))
        return cls(a, sigma, grid, theta, r0=float(curve.zero_rate(grid[0])))

    def simulate(self, T: float = 5.0, n_steps: int = 252, n_paths: int = 500,
                 seed: int = 0):
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)
        r = np.empty((n_paths, n_steps + 1))
        r[:, 0] = self.r0
        for k in range(n_steps):
            t = k * dt
            theta_t = np.interp(t, self.times, self.theta)
            dw = rng.normal(0.0, sqrt_dt, n_paths)
            r[:, k + 1] = r[:, k] + (theta_t - self.a * r[:, k]) * dt + self.sigma * dw
        return np.linspace(0.0, T, n_steps + 1), r


def fan_percentiles(paths, levels=(5, 25, 50, 75, 95)):
    """Cross-sectional percentiles of simulated paths, for a fan chart."""
    return {lv: np.percentile(paths, lv, axis=0) for lv in levels}


def build_model(name: str, curve=None, **kw):
    """Construct a short-rate model by name (``"Vasicek"``/``"CIR"``/``"Hull-White"``)."""
    name = name.lower()
    if name.startswith("vasicek"):
        return Vasicek(**kw)
    if name.startswith("cir"):
        return CIR(**kw)
    if name.startswith("hull"):
        if curve is None:
            raise ValueError("Hull-White needs a curve to fit theta(t).")
        return HullWhite.from_curve(curve, a=kw.get("a", 0.1),
                                    sigma=kw.get("sigma", 0.01))
    raise ValueError(f"Unknown model {name!r}.")
