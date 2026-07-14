"""Limit sizing and decision policy for the demonstration."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor

import numpy as np
import pandas as pd

from .risk import rating_from_pd


@dataclass(frozen=True)
class CreditDecision:
    action: str
    recommended_limit_m: float
    requested_limit_m: float
    committee_pd: float
    rating: str
    expected_loss_m: float
    risk_factor: float
    concentration_multiplier: float
    base_capacity_m: float
    capacity_components: dict[str, float]
    model_disagreement_pp: float


def blend_probabilities(expert_pd: float, model_pd: float) -> float:
    """Combine independent views without hiding either input."""

    return float(np.clip(0.55 * expert_pd + 0.45 * model_pd, 0.001, 0.60))


def risk_limit_factor(pd_value: float) -> float:
    """Translate PD into a transparent capacity haircut."""

    pd_knots = np.array([0.000, 0.005, 0.010, 0.025, 0.050, 0.100, 0.200, 0.400, 0.600])
    factor_knots = np.array([1.05, 1.00, 0.90, 0.75, 0.55, 0.35, 0.15, 0.05, 0.00])
    return float(np.interp(pd_value, pd_knots, factor_knots))


def concentration_adjustment(
    portfolio: pd.DataFrame,
    sector: str,
    country: str,
    proposed_limit_m: float,
) -> float:
    """Apply a modest haircut when a new limit deepens portfolio concentrations."""

    total_after = float(portfolio["exposure_m"].sum() + proposed_limit_m)
    if total_after <= 0:
        return 1.0
    sector_after = float(portfolio.loc[portfolio["sector"] == sector, "exposure_m"].sum() + proposed_limit_m)
    country_after = float(portfolio.loc[portfolio["country"] == country, "exposure_m"].sum() + proposed_limit_m)
    sector_share = sector_after / total_after
    country_share = country_after / total_after
    sector_penalty = max(0.0, sector_share - 0.25) * 1.20
    country_penalty = max(0.0, country_share - 0.35) * 0.90
    return float(np.clip(1.0 - sector_penalty - country_penalty, 0.65, 1.0))


def _round_down_limit(value_m: float, increment_m: float = 0.05) -> float:
    return max(0.0, floor((value_m + 1e-9) / increment_m) * increment_m)


def make_credit_decision(
    latest: pd.Series,
    requested_limit_m: float,
    expert_score: float,
    expert_pd: float,
    model_pd: float,
    lgd: float,
    concentration_multiplier: float = 1.0,
) -> CreditDecision:
    """Size an insured limit from capacity, risk and concentration constraints."""

    committee_pd = blend_probabilities(expert_pd, model_pd)
    risk_factor = risk_limit_factor(committee_pd)
    capacity_components = {
        "3% of annual revenue": max(0.0, 0.03 * float(latest["revenue"])),
        "12% of equity": max(0.0, 0.12 * float(latest["equity"])),
        "15% of current assets": max(0.0, 0.15 * float(latest["current_assets"])),
    }
    base_capacity = min(capacity_components.values())
    raw_recommendation = min(
        requested_limit_m,
        base_capacity * risk_factor * concentration_multiplier,
    )
    recommendation = _round_down_limit(raw_recommendation)
    disagreement = abs(expert_pd - model_pd)
    coverage = recommendation / requested_limit_m if requested_limit_m > 0 else 0.0

    if committee_pd >= 0.25 or expert_score < 30 or recommendation < 0.10:
        action = "DECLINE"
    elif disagreement >= 0.075:
        action = "REFER"
    elif coverage >= 0.90 and committee_pd < 0.07:
        action = "APPROVE"
    elif coverage >= 0.25:
        action = "REDUCE"
    else:
        action = "REFER"

    return CreditDecision(
        action=action,
        recommended_limit_m=recommendation,
        requested_limit_m=float(requested_limit_m),
        committee_pd=committee_pd,
        rating=rating_from_pd(committee_pd),
        expected_loss_m=recommendation * committee_pd * lgd,
        risk_factor=risk_factor,
        concentration_multiplier=float(concentration_multiplier),
        base_capacity_m=base_capacity,
        capacity_components=capacity_components,
        model_disagreement_pp=disagreement * 100.0,
    )
