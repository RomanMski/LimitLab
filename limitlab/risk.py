"""Transparent expert scorecard used as one side of the model challenge."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp

import numpy as np
import pandas as pd


SECTOR_RISK = {
    "Manufacturing": 0.00,
    "Retail": 0.35,
    "Construction": 0.55,
    "Technology": 0.10,
    "Wholesale": 0.25,
    "Energy": 0.05,
    "Logistics": 0.20,
    "Food": 0.10,
}

COUNTRY_RISK = {
    "Germany": 0.00,
    "Netherlands": 0.02,
    "France": 0.05,
    "Spain": 0.12,
    "Italy": 0.18,
    "Poland": 0.15,
    "UK": 0.08,
    "Sweden": 0.02,
    "Czechia": 0.12,
}


SCORECARD_SPECS = {
    "equity_ratio": {"label": "Equity ratio", "weight": 15.0, "low": 0.05, "high": 0.45, "direction": "higher"},
    "net_debt_ebitda": {"label": "Net debt / EBITDA", "weight": 15.0, "low": 1.0, "high": 6.0, "direction": "lower"},
    "interest_coverage": {"label": "Interest coverage", "weight": 15.0, "low": 0.5, "high": 8.0, "direction": "higher"},
    "current_ratio": {"label": "Current ratio", "weight": 10.0, "low": 0.70, "high": 2.0, "direction": "higher"},
    "ocf_to_debt": {"label": "Operating cash flow / debt", "weight": 15.0, "low": -0.10, "high": 0.50, "direction": "higher"},
    "ebitda_margin": {"label": "EBITDA margin", "weight": 10.0, "low": 0.00, "high": 0.20, "direction": "higher"},
    "revenue_growth": {"label": "Revenue trend", "weight": 7.5, "low": -0.20, "high": 0.10, "direction": "growth"},
    "dso_change": {"label": "Change in debtor days", "weight": 7.5, "low": 0.0, "high": 30.0, "direction": "lower"},
    "fcf_margin": {"label": "Free cash flow margin", "weight": 5.0, "low": -0.10, "high": 0.10, "direction": "higher"},
}


@dataclass(frozen=True)
class ScorecardResult:
    score: float
    rating: str
    pd: float
    components: pd.DataFrame


def rating_from_pd(pd_value: float) -> str:
    """Map a one-year PD to a compact demonstration rating scale."""

    if pd_value < 0.005:
        return "A"
    if pd_value < 0.012:
        return "BBB"
    if pd_value < 0.030:
        return "BB"
    if pd_value < 0.070:
        return "B"
    if pd_value < 0.150:
        return "CCC"
    if pd_value < 0.250:
        return "CC"
    return "C"


def _linear_health(value: float, low: float, high: float, direction: str) -> float:
    if direction == "higher":
        return float(np.clip((value - low) / (high - low), 0.0, 1.0))
    if direction == "lower":
        return float(np.clip((high - value) / (high - low), 0.0, 1.0))
    raise ValueError(f"Unsupported direction: {direction}")


def _growth_health(value: float) -> float:
    """Reward sustainable growth while penalising contraction and extreme expansion."""

    if value < -0.20:
        return 0.0
    if value < 0.0:
        return float((value + 0.20) / 0.20 * 0.75)
    if value <= 0.15:
        return 1.0
    if value <= 0.35:
        return float(1.0 - 0.35 * (value - 0.15) / 0.20)
    return 0.55


def pd_from_score(score: float) -> float:
    """Convert expert points to a smooth, explicitly heuristic PD."""

    return float(np.clip(1.0 / (1.0 + exp(-(2.70 - 0.10 * score))), 0.002, 0.45))


def run_scorecard(ratios: dict[str, float]) -> ScorecardResult:
    """Apply the expert scorecard and retain an auditable component table."""

    rows: list[dict] = []
    for feature, spec in SCORECARD_SPECS.items():
        raw_value = float(ratios[feature])
        if spec["direction"] == "growth":
            health = _growth_health(raw_value)
        else:
            health = _linear_health(raw_value, spec["low"], spec["high"], spec["direction"])
        points = health * spec["weight"]
        rows.append(
            {
                "feature": feature,
                "label": spec["label"],
                "raw_value": raw_value,
                "health": health,
                "points": points,
                "max_points": spec["weight"],
                "deduction": spec["weight"] - points,
            }
        )
    components = pd.DataFrame(rows)
    score = float(components["points"].sum())
    pd_value = pd_from_score(score)
    return ScorecardResult(score=score, rating=rating_from_pd(pd_value), pd=pd_value, components=components)


def model_feature_row(ratios: dict[str, float], sector: str, country: str) -> dict[str, float]:
    """Convert ratio output to the challenger model's explicit feature schema."""

    return {
        "equity_ratio": ratios["equity_ratio"],
        "net_debt_ebitda": ratios["net_debt_ebitda"],
        "interest_coverage": ratios["interest_coverage"],
        "current_ratio": ratios["current_ratio"],
        "ocf_to_debt": ratios["ocf_to_debt"],
        "ebitda_margin": ratios["ebitda_margin"],
        "revenue_growth": ratios["revenue_growth"],
        "dso_change": ratios["dso_change"],
        "fcf_margin": ratios["fcf_margin"],
        "sector_risk": SECTOR_RISK.get(sector, 0.25),
        "country_risk": COUNTRY_RISK.get(country, 0.12),
        "negative_ocf": float(ratios["ocf_to_debt"] < 0),
        "high_growth": float(ratios["revenue_growth"] > 0.30),
    }
