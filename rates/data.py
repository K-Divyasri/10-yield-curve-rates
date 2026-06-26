"""Curve data: a synthetic par curve (offline) and the live FRED Treasury curve.

Both return a pandas Series of par (constant-maturity) yields as decimals,
indexed by tenor in years — exactly what :func:`rates.curve.bootstrap_zero_curve`
expects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Standard constant-maturity tenors and the FRED series that quote them.
FRED_SERIES = {
    "DGS1MO": 1 / 12, "DGS3MO": 0.25, "DGS6MO": 0.5, "DGS1": 1.0, "DGS2": 2.0,
    "DGS3": 3.0, "DGS5": 5.0, "DGS7": 7.0, "DGS10": 10.0, "DGS20": 20.0,
    "DGS30": 30.0,
}
TENORS = np.array(sorted(FRED_SERIES.values()))


def make_synthetic_curve(level: float = 0.040, slope: float = -0.015,
                         curv: float = 0.020, lam: float = 2.0,
                         noise: float = 0.0004, seed: int = 42) -> pd.Series:
    """A realistic upward-sloping par curve built from Nelson-Siegel factors.

    Defaults give a ~2.5% front end rising to ~4% long end with a gentle hump —
    a normal, non-inverted curve. A touch of noise keeps the parametric fit
    downstream from being suspiciously perfect.
    """
    rng = np.random.default_rng(seed)
    x = TENORS / lam
    term = (1.0 - np.exp(-x)) / x
    y = level + slope * term + curv * (term - np.exp(-x))
    y = y + rng.normal(0.0, noise, len(TENORS))
    return pd.Series(y, index=TENORS, name="par_yield")


def load_fred_curve(date: str | None = None, lookback_days: int = 12) -> pd.Series:
    """Pull the Treasury par curve from FRED for ``date`` (latest if ``None``).

    Uses ``pandas_datareader`` (no API key required). Returns the most recent
    quoted business day at or before ``date``; yields are converted from FRED's
    percent to decimals.
    """
    from pandas_datareader import data as pdr

    end = pd.Timestamp(date) if date else pd.Timestamp.today()
    start = end - pd.Timedelta(days=lookback_days)

    raw = pdr.DataReader(list(FRED_SERIES), "fred", start, end)
    raw = raw.dropna(how="all")
    if raw.empty:
        raise ValueError("FRED returned no data for that date range.")
    latest = raw.ffill().iloc[-1]

    pairs = {FRED_SERIES[code]: latest[code] / 100.0
             for code in FRED_SERIES if pd.notna(latest.get(code))}
    if not pairs:
        raise ValueError("No tenors available on the latest FRED date.")
    s = pd.Series(pairs).sort_index()
    s.name = "par_yield"
    return s
