"""Tile geometry and the tile answer rules measured in accuracy round 8 (partial AI edits).

Both photo models judge the whole picture, so a small AI-edited area barely moves the
score. Scoring overlapping square tiles lets an edited area fill more of a model's view.
This module holds only the pure parts (no models, no onnxruntime), so they can be tested
and later mirrored in Kotlin:

- tile_boxes: where the tiles go;
- band: the app's three answers from a calibrated P(AI);
- rule_lift (rule L): a whole-photo "Likely not" becomes "Uncertain" when some tile looks
  AI. It never creates a "Likely AI" answer;
- rule_high (rule H, measured only): a whole-photo "Uncertain" becomes "Likely AI" when
  at least `count` tiles are very confident.

tools/tile_eval.py scores the tiles; tools/tile_report.py applies these rules.
"""
from __future__ import annotations

import math

# Keep in sync with tools/evaluate.py (LOW_THRESHOLD, HIGH_THRESHOLD) and EvidenceWeights.kt.
LOW = 0.15
HIGH = 0.90

BAND_LOW, BAND_UNCERTAIN, BAND_HIGH = "low", "uncertain", "high"


def tile_boxes(width: int, height: int, grid: int = 3, frac: float = 0.5) -> list[tuple[int, int, int, int]]:
    """Square boxes (left, top, right, bottom) of side `frac` x the short edge: at least
    `grid` along each axis, and more along a long edge if `grid` tiles can't span it (a 16:9
    photo at the defaults gets 3 x 4). On each axis they are spread evenly, the first starting
    at 0 and the last ending at the far edge, so together they cover every pixel. Row by row,
    top-left first."""
    if width <= 0 or height <= 0:
        raise ValueError(f"empty image {width}x{height}")
    if grid < 1 or not 0 < frac <= 1:
        raise ValueError(f"bad grid {grid} / frac {frac}")
    side = max(1, int(round(frac * min(width, height))))

    def starts(extent: int) -> list[int]:
        count = max(grid, math.ceil(extent / side))
        if count == 1:
            return [(extent - side) // 2]
        span = extent - side
        return [int(round(i * span / (count - 1))) for i in range(count)]

    return [(x, y, x + side, y + side) for y in starts(height) for x in starts(width)]


def band(p: float, low: float = LOW, high: float = HIGH) -> str:
    """The app's answer for a calibrated P(AI): HIGH from `high`, LOW below `low`."""
    if math.isnan(p):
        return BAND_UNCERTAIN
    if p >= high:
        return BAND_HIGH
    if p < low:
        return BAND_LOW
    return BAND_UNCERTAIN


def rule_lift(whole_p: float, tile_ps: list[float], threshold: float) -> str:
    """Rule L: the whole photo's answer, except that "Likely not" becomes "Uncertain" when the
    highest tile P(AI) reaches `threshold`. HIGH and Uncertain answers never change."""
    answer = band(whole_p)
    if answer == BAND_LOW and tile_ps and max(tile_ps) >= threshold:
        return BAND_UNCERTAIN
    return answer


def rule_high(whole_p: float, tile_ps: list[float], threshold: float, count: int = 2) -> str:
    """Rule H: the whole photo's answer, except that "Uncertain" becomes "Likely AI" when at
    least `count` tiles reach `threshold`. LOW and HIGH answers never change."""
    answer = band(whole_p)
    if answer == BAND_UNCERTAIN and sum(p >= threshold for p in tile_ps) >= count:
        return BAND_HIGH
    return answer


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def standardized(gap: float, cf: float, params: dict) -> tuple[float, float]:
    """(zd, zc): each model's logit standardized with the photo constants (EnsembleConfig)."""
    return (gap - params["mean_d"]) / params["std_d"], (cf - params["mean_c"]) / params["std_c"]


VARIANTS = ("ensemble", "commfor", "bundled")


def tile_probability(gap: float, cf: float, params: dict, variant: str = "ensemble") -> float:
    """A tile's calibrated P(AI).

    - "ensemble": exactly the app's photo score (EnsembleConfig.combinePhoto + photoProbability);
    - "commfor" / "bundled": one model's standardized logit put through the same photo
      calibration, so a phone could score tiles with that model alone. Thresholds then mean
      roughly the same thing as for the ensemble, but the sweep is what decides.
    """
    zd, zc = standardized(gap, cf, params)
    slope, intercept = params["photo"]
    if variant == "ensemble":
        w = params.get("weight_cf", 0.5)
        s = (zd + zc) / 2.0 if w == 0.5 else (1.0 - w) * zd + w * zc
    elif variant == "commfor":
        s = zc
    elif variant == "bundled":
        s = zd
    else:
        raise ValueError(f"unknown variant {variant}")
    return sigmoid(slope * s + intercept)
