# 📈 Yield-Curve Builder + Rates Scenario Engine

Price any bond consistently off a clean curve, then stress the book against rate
scenarios — the bread-and-butter of a fixed-income desk. This app **bootstraps a
zero curve from Treasury par yields, fits Nelson-Siegel(-Svensson), prices a bond
portfolio with duration/convexity/DV01, maps an FOMC statement to a curve shift,
and simulates a short-rate scenario fan.**

> ⚠️ **Educational project, not financial advice.**

---

## Why it's built this way

A quoted *par* yield is the coupon that prices a bond to par at one tenor — you
can't discount an arbitrary cashflow with it. So the curve is **bootstrapped** to
*zero* (spot) rates first, and every bond is priced off those. Two checks keep it
honest:

- A par bond repriced off the bootstrapped curve returns to **100** (round-trip
  consistency — verified in the smoke test).
- Risk is reported the way a desk reads it: modified duration and convexity from
  each bond's own yield, plus **DV01** in dollars so it sums across the book.

---

## What it does

1. **Curve** — bootstrap zero rates from par yields, overlay a smooth
   **Nelson-Siegel** or **Nelson-Siegel-Svensson** fit, and report the fit error
   and 2s10s slope.
2. **Portfolio** — an editable bond book priced off the curve, with per-bond
   YTM, modified duration, convexity, DV01, and value-weighted totals.
3. **FOMC scenario** — paste a statement; a level/slope/curvature shift is
   derived and the book is repriced for the scenario P&L.
4. **Short-rate fan** — simulate **Vasicek / CIR / Hull-White** paths and draw a
   percentile fan of where the short rate could go.

---

## The FOMC → curve mapping (two backends)

A policy statement is read as a number: hawkish language → rates up and a flatter
front end; dovish → rates down and a steeper curve.

- **Heuristic** (default, offline, free): a transparent hawkish/dovish keyword
  score. No key, no network, deterministic — so it hosts on a free tier and the
  smoke test is reproducible.
- **LLM** (optional): set `ANTHROPIC_API_KEY` and Claude returns a
  schema-validated, reasoned `{level, slope, curvature}` shift instead.

The app picks the LLM automatically when the key is present, the heuristic
otherwise — no code change needed.

---

## Project structure

```
10-yield-curve-rates/
├── app.py                # Streamlit UI: curve, portfolio, scenario, fan
├── requirements.txt
├── .env.example          # ANTHROPIC_API_KEY (optional)
├── smoke_test.py         # offline end-to-end check (synthetic data)
└── rates/
    ├── data.py           # synthetic par curve + FRED Treasury loader
    ├── curve.py          # bootstrap + Nelson-Siegel(-Svensson)
    ├── bond.py           # pricing, duration, convexity, DV01, portfolio
    ├── short_rate.py     # Vasicek / CIR / Hull-White simulation
    └── scenario.py       # FOMC statement -> curve shift (heuristic + LLM)
```

---

## Run it locally

```bash
cd 10-yield-curve-rates

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt

python smoke_test.py            # offline sanity check
streamlit run app.py            # UI at http://localhost:8501
```

Leave the source on **Demo (synthetic)** for a guaranteed first run, then switch
to **FRED (live Treasury)** for the real curve (no API key needed).

To enable the LLM scenario backend, copy `.env.example` to `.env`, add your key,
and the app will use it automatically.

---

## Use it from code

```python
from rates.data import make_synthetic_curve
from rates.curve import bootstrap_zero_curve, NelsonSiegelSvensson, fit_rmse
from rates.bond import Bond, price_portfolio, scenario_pnl
from rates.scenario import make_scenario

par = make_synthetic_curve()                 # or load_fred_curve()
curve = bootstrap_zero_curve(par)

book = [Bond(2, 0.03), Bond(10, 0.04), Bond(30, 0.045)]
print(price_portfolio(book, curve, positions=[100, 100, 50]))

shift = make_scenario("heuristic").map("...inflation remains elevated...")
print(scenario_pnl(book, curve, shift.apply(curve), [100, 100, 50]))
```

---

## Relationship to the rest of the repo

This is project **#10** in `../project-specs/`. It shares the conventions of the
other quant apps here (clean `src/`-style package + `app.py`, synthetic-first so
it runs offline) and the same optional LLM pattern as the **#01 pairs-trading**
regime gate.

## Honest limitations

- The short end (under 6 months) is treated as zero-coupon and the whole curve
  uses continuous compounding — a small approximation versus exact day-count and
  semiannual conventions.
- Short-rate parameters are user-set and illustrative, **not** calibrated to
  historical rate moves — the fan is a scenario tool, not a forecast.
- The heuristic FOMC mapping is intentionally simple; the LLM backend is the
  richer reading. Neither predicts the next meeting.

## License
MIT — do whatever you like, no warranty.
