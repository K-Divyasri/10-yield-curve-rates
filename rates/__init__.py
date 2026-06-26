"""
Yield-Curve Builder + Rates Scenario Engine.

Bootstrap a zero curve from Treasury par yields, fit a smooth Nelson-Siegel(
-Svensson) model, price a bond book with duration/convexity/DV01, simulate
short-rate scenario fans, and map an FOMC statement to a curve-shift scenario.

Public API
----------
    from rates.data import make_synthetic_curve, load_fred_curve
    from rates.curve import bootstrap_zero_curve, NelsonSiegelSvensson
    from rates.bond import Bond, price_portfolio, scenario_pnl
    from rates.short_rate import build_model, fan_percentiles
    from rates.scenario import make_scenario
"""

from .curve import (Curve, NelsonSiegel, NelsonSiegelSvensson,
                    bootstrap_zero_curve, fit_rmse)
from .bond import Bond, price_portfolio, scenario_pnl

__all__ = [
    "Curve", "NelsonSiegel", "NelsonSiegelSvensson", "bootstrap_zero_curve",
    "fit_rmse", "Bond", "price_portfolio", "scenario_pnl",
]
__version__ = "0.1.0"
