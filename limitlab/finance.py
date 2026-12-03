"""Financial statement ratios and internally consistent stress transformations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StressScenario:
    """A downside scenario applied to the latest financial year."""

    revenue_change_pct: float = 0.0
    margin_change_pp: float = 0.0
    dso_change_days: float = 0.0
    rate_change_bps: float = 0.0


def safe_div(numerator: float, denominator: float, fallback: float = 0.0) -> float:
    """Divide while keeping dashboard calculations finite."""

    if denominator is None or not np.isfinite(denominator) or abs(denominator) < 1e-9:
        return fallback
    value = numerator / denominator
    return float(value) if np.isfinite(value) else fallback


LEVERAGE_CAP = 10.0
FULL_DEBT_COVER = 1.0


def net_debt_to_ebitda(net_debt: float, ebitda: float) -> float:
    """Net debt / EBITDA.

    With zero or negative EBITDA the quotient has no meaning. A buyer with net debt is then
    set to 10x and a buyer with net cash to zero.
    """

    if np.isfinite(ebitda) and ebitda > 1e-9:
        return safe_div(net_debt, ebitda, fallback=LEVERAGE_CAP)
    return 0.0 if net_debt <= 0 else LEVERAGE_CAP


def cash_flow_to_debt(operating_cash_flow: float, total_debt: float) -> float:
    """Operating cash flow / debt.

    A buyer without debt is set to where the ratio goes as debt gets small: full cover
    with positive cash flow, the opposite with negative cash flow.
    """

    if np.isfinite(total_debt) and total_debt > 1e-9:
        return safe_div(operating_cash_flow, total_debt)
    if operating_cash_flow > 0:
        return FULL_DEBT_COVER
    return -FULL_DEBT_COVER if operating_cash_flow < 0 else 0.0


def compute_ratios(history: pd.DataFrame) -> dict[str, float]:
    """Calculate credit ratios from at least two years of financial statements."""

    ordered = history.sort_values("year").reset_index(drop=True)
    if len(ordered) < 2:
        raise ValueError("At least two periods are required to compute trend ratios.")
    latest = ordered.iloc[-1]
    previous = ordered.iloc[-2]

    latest_dso = safe_div(latest["receivables"] * 365.0, latest["revenue"])
    previous_dso = safe_div(previous["receivables"] * 365.0, previous["revenue"])
    net_debt = latest["total_debt"] - latest["cash"]
    net_working_capital = latest["current_assets"] - latest["current_liabilities"]
    free_cash_flow = latest["operating_cash_flow"] - latest["capex"]

    ratios = {
        "equity_ratio": safe_div(latest["equity"], latest["total_assets"]),
        "net_debt_ebitda": net_debt_to_ebitda(net_debt, latest["ebitda"]),
        "interest_coverage": safe_div(latest["ebit"], latest["interest_expense"], fallback=10.0),
        "current_ratio": safe_div(latest["current_assets"], latest["current_liabilities"]),
        "ocf_to_debt": cash_flow_to_debt(latest["operating_cash_flow"], latest["total_debt"]),
        "ebitda_margin": safe_div(latest["ebitda"], latest["revenue"]),
        "revenue_growth": safe_div(latest["revenue"], previous["revenue"], fallback=1.0) - 1.0,
        "ebitda_growth": safe_div(latest["ebitda"], previous["ebitda"], fallback=1.0) - 1.0,
        "dso": latest_dso,
        "dso_change": latest_dso - previous_dso,
        "ocf_margin": safe_div(latest["operating_cash_flow"], latest["revenue"]),
        "fcf_margin": safe_div(free_cash_flow, latest["revenue"]),
        "working_capital_to_assets": safe_div(net_working_capital, latest["total_assets"]),
        "net_debt": float(net_debt),
        "free_cash_flow": float(free_cash_flow),
    }
    # Altman Z'' is shown as a benchmark, not treated as a production rating.
    ratios["altman_z_double_prime"] = (
        6.56 * ratios["working_capital_to_assets"]
        + 3.26 * safe_div(latest["retained_earnings"], latest["total_assets"])
        + 6.72 * safe_div(latest["ebit"], latest["total_assets"])
        + 1.05 * safe_div(latest["equity"], latest["total_liabilities"])
    )
    return ratios


def stress_latest_period(latest: pd.Series, scenario: StressScenario) -> pd.Series:
    """Create a simplified stressed period from the latest statement."""

    stressed = latest.copy().astype(float)
    revenue_multiplier = max(0.25, 1.0 + scenario.revenue_change_pct / 100.0)
    original_margin = safe_div(latest["ebitda"], latest["revenue"])
    stressed_margin = max(-0.12, original_margin + scenario.margin_change_pp / 100.0)
    depreciation = max(0.0, latest["ebitda"] - latest["ebit"])

    stressed["revenue"] = latest["revenue"] * revenue_multiplier
    stressed["ebitda"] = stressed["revenue"] * stressed_margin
    stressed["ebit"] = stressed["ebitda"] - depreciation
    stressed["interest_expense"] = latest["interest_expense"] + latest["total_debt"] * scenario.rate_change_bps / 10_000.0

    original_dso = safe_div(latest["receivables"] * 365.0, latest["revenue"])
    stressed_dso = max(1.0, original_dso + scenario.dso_change_days)
    stressed["receivables"] = stressed["revenue"] * stressed_dso / 365.0
    stressed["inventory"] = max(0.0, latest["inventory"] * (1.0 + 0.45 * scenario.revenue_change_pct / 100.0))

    working_capital_change = (
        stressed["receivables"]
        - latest["receivables"]
        + stressed["inventory"]
        - latest["inventory"]
    )
    ebitda_change = stressed["ebitda"] - latest["ebitda"]
    stressed["operating_cash_flow"] = latest["operating_cash_flow"] + 0.75 * ebitda_change - working_capital_change
    pre_tax_earnings_delta = (
        stressed["ebit"]
        - latest["ebit"]
        - (stressed["interest_expense"] - latest["interest_expense"])
    )
    stressed["net_income"] = latest["net_income"] + 0.75 * pre_tax_earnings_delta

    funding_gap = max(0.0, -stressed["operating_cash_flow"])
    stressed["cash"] = max(0.0, latest["cash"] - 0.40 * funding_gap)
    stressed["total_debt"] = latest["total_debt"] + 0.60 * funding_gap

    current_asset_change = (
        stressed["receivables"]
        - latest["receivables"]
        + stressed["inventory"]
        - latest["inventory"]
        + stressed["cash"]
        - latest["cash"]
    )
    stressed["current_assets"] = max(0.1, latest["current_assets"] + current_asset_change)
    stressed["total_liabilities"] = latest["total_liabilities"] + stressed["total_debt"] - latest["total_debt"]
    earnings_delta = stressed["net_income"] - latest["net_income"]
    stressed["equity"] = latest["equity"] + earnings_delta
    stressed["retained_earnings"] = latest["retained_earnings"] + earnings_delta
    stressed["total_assets"] = stressed["total_liabilities"] + stressed["equity"]
    return stressed


def stress_history(history: pd.DataFrame, scenario: StressScenario) -> pd.DataFrame:
    """Replace the latest period in a history with a stressed period."""

    stressed_history = history.sort_values("year").copy().reset_index(drop=True)
    stressed_latest = stress_latest_period(stressed_history.iloc[-1], scenario)
    stressed_latest["year"] = stressed_history.iloc[-1]["year"]
    stressed_history.iloc[-1] = stressed_latest[stressed_history.columns]
    return stressed_history
