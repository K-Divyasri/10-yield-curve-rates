"""Turn an FOMC statement into a curve-shift scenario.

A policy statement isn't a number, but a fixed-income desk reads it as one: more
hawkish language means higher rates (and usually a flatter or inverted front
end); dovish language means lower rates (and a steeper curve as cuts get priced
in). This module maps the *words* to a :class:`CurveShift` — level, slope, and
curvature moves in basis points — which the rest of the app applies to the curve
and reprices the book against.

Two backends, one interface (mirroring the project's other LLM components):

  * **LLM scenario** (when ``ANTHROPIC_API_KEY`` is set): Claude reads the
    statement and returns a schema-validated, reasoned shift.
  * **Heuristic scenario** (default, offline, free): a transparent hawkish/dovish
    keyword score. No key, no network, deterministic — so the app hosts on a free
    tier and the smoke test is reproducible.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

MODEL = "claude-opus-4-8"

# Language a desk reads as tightening (rates up) vs easing (rates down).
_HAWKISH = (
    "raise", "raising", "hike", "tighten", "tightening", "restrictive",
    "additional firming", "elevated", "persistent", "above target",
    "strong job gains", "robust", "overheating", "further increases",
)
_DOVISH = (
    "cut", "cutting", "lower", "ease", "easing", "accommodative", "softening",
    "moderating", "cooling", "slowdown", "weaker", "below target",
    "downside risks", "pause", "patient",
)


@dataclass
class CurveShift:
    """A parameterized parallel/twist/butterfly shift, in basis points.

    ``level_bp`` moves the whole curve, ``slope_bp`` steepens (positive) or
    flattens (negative), ``curvature_bp`` bends the belly. ``rationale`` and
    ``source`` (``"llm"`` / ``"heuristic"``) make every scenario auditable.
    """

    level_bp: float = 0.0
    slope_bp: float = 0.0
    curvature_bp: float = 0.0
    rationale: str = ""
    source: str = "none"
    evidence: list = field(default_factory=list)

    def apply(self, curve):
        return curve.shift(self.level_bp, self.slope_bp, self.curvature_bp)


class HeuristicScenario:
    """Hawkish/dovish keyword score — no API key, no network, deterministic."""

    source = "heuristic"

    def map(self, statement: str) -> CurveShift:
        if not statement or not statement.strip():
            return CurveShift(source=self.source, rationale="Empty statement.")

        low = statement.lower()
        hawk = [w for w in _HAWKISH if w in low]
        dove = [w for w in _DOVISH if w in low]
        net = len(hawk) - len(dove)

        # Each net hit nudges the level ~10bp, capped; a hawkish tilt also
        # flattens the curve (front end leads), a dovish tilt steepens it.
        level = float(max(-75, min(75, 12 * net)))
        slope = float(-6 * net)        # hawkish -> flatter, dovish -> steeper
        curv = float(2 * net)
        tone = "hawkish" if net > 0 else "dovish" if net < 0 else "balanced"
        rationale = (f"Tone read as {tone} (hawkish hits: {len(hawk)}, "
                     f"dovish hits: {len(dove)}). Level {level:+.0f}bp, "
                     f"slope {slope:+.0f}bp.")
        return CurveShift(level, slope, curv, rationale, self.source,
                          evidence=hawk + dove)


class LLMScenario:
    """Anthropic-backed mapping with schema-validated output.

    Falls back to a flat (no-op) shift on any API error, so a transient failure
    never invents a scenario it can't justify.
    """

    source = "llm"

    def __init__(self, model: str = MODEL):
        import anthropic  # imported lazily so the heuristic path needs no SDK

        self.model = model
        self.client = anthropic.Anthropic()

    def map(self, statement: str) -> CurveShift:
        if not statement or not statement.strip():
            return CurveShift(source=self.source, rationale="Empty statement.")

        from pydantic import BaseModel, Field

        class _Shift(BaseModel):
            level_bp: float = Field(description="parallel shift, basis points")
            slope_bp: float = Field(description="steepener(+)/flattener(-), bp")
            curvature_bp: float = Field(description="butterfly/belly move, bp")
            rationale: str = Field(description="one or two sentences of reasoning")

        prompt = (
            "You are a rates strategist. Read this FOMC statement and translate "
            "the policy stance into an expected US Treasury curve move over the "
            "next few weeks. Express it as three basis-point numbers: a parallel "
            "LEVEL shift, a SLOPE shift (positive = steepening, negative = "
            "flattening), and a CURVATURE shift (belly vs wings). Hawkish "
            "language pushes the level up and usually flattens; dovish language "
            "pushes it down and steepens. Keep magnitudes realistic for a single "
            "meeting (tens of bp, not hundreds).\n\n"
            f"Statement:\n{statement}\n"
        )
        try:
            resp = self.client.messages.parse(
                model=self.model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
                output_format=_Shift,
            )
            s = resp.parsed_output
            return CurveShift(float(s.level_bp), float(s.slope_bp),
                              float(s.curvature_bp), s.rationale, self.source)
        except Exception:  # noqa: BLE001 - never let an API hiccup break the app
            return CurveShift(source=self.source,
                              rationale="LLM unavailable; no shift applied.")


def make_scenario(mode: str = "auto"):
    """Build a scenario mapper. ``mode`` is ``"auto"`` / ``"llm"`` / ``"heuristic"``.

    ``auto`` uses the LLM when ``ANTHROPIC_API_KEY`` is set and the SDK imports,
    otherwise the heuristic.
    """
    if mode == "heuristic":
        return HeuristicScenario()
    if mode == "llm" or (mode == "auto" and os.getenv("ANTHROPIC_API_KEY")):
        try:
            return LLMScenario()
        except Exception:  # noqa: BLE001 - SDK missing or client init failed
            if mode == "llm":
                raise
    return HeuristicScenario()


# A couple of statement-style snippets so the demo works fully offline.
SAMPLE_STATEMENTS = {
    "Hawkish hold": (
        "Recent indicators suggest that economic activity has continued to "
        "expand at a solid pace. Job gains have remained strong and inflation "
        "remains elevated and persistent, above the Committee's 2 percent "
        "objective. The Committee judges that additional firming may be "
        "appropriate to return inflation to target and will keep policy "
        "restrictive for some time."
    ),
    "Dovish pivot": (
        "Economic activity has shown signs of cooling and the labor market has "
        "come into better balance. Inflation has been moderating toward the "
        "Committee's 2 percent objective. In light of softening data and downside "
        "risks to growth, the Committee judges it appropriate to begin easing the "
        "stance of policy and to lower the target range."
    ),
    "Balanced": (
        "The Committee decided to maintain the target range for the federal funds "
        "rate. Recent data have been mixed, and the Committee will continue to "
        "assess incoming information and the balance of risks before making "
        "further adjustments to policy."
    ),
}
