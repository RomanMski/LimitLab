import pandas as pd

from limitlab.data import get_buyer_cases
from limitlab.finance import StressScenario, compute_ratios, stress_history
from limitlab.risk import run_scorecard


def test_nordlicht_exposes_growth_cash_conversion_divergence():
    buyer = get_buyer_cases()["Nordlicht Retail Imports GmbH"]
    ratios = compute_ratios(buyer["financials"])
    assert ratios["revenue_growth"] > 0.15
    assert ratios["fcf_margin"] < 0
    assert ratios["dso_change"] > 10


def test_zero_stress_is_identity():
    history = get_buyer_cases()["HanseMach Components GmbH"]["financials"]
    result = stress_history(history, StressScenario())
    pd.testing.assert_frame_equal(result, history)


def test_severe_stress_reduces_score_and_preserves_balance_sheet_identity():
    history = get_buyer_cases()["HanseMach Components GmbH"]["financials"]
    base_score = run_scorecard(compute_ratios(history)).score
    stressed = stress_history(history, StressScenario(-25, -5, 45, 400))
    stressed_score = run_scorecard(compute_ratios(stressed)).score
    latest = stressed.iloc[-1]
    assert stressed_score < base_score
    assert abs(latest["total_assets"] - latest["total_liabilities"] - latest["equity"]) < 1e-9


def test_more_severe_stress_does_not_improve_expert_score():
    history = get_buyer_cases()["Nordlicht Retail Imports GmbH"]["financials"]
    mild = stress_history(history, StressScenario(-5, -1, 10, 100))
    severe = stress_history(history, StressScenario(-25, -5, 45, 400))
    assert run_scorecard(compute_ratios(severe)).score <= run_scorecard(compute_ratios(mild)).score


def test_loss_making_buyer_with_debt_gets_no_leverage_points():
    history = get_buyer_cases()["HanseMach Components GmbH"]["financials"].copy()
    last = history.index[-1]
    history.loc[last, "ebitda"] = -abs(history.loc[last, "ebitda"])
    ratios = compute_ratios(history)
    assert history.loc[last, "total_debt"] > history.loc[last, "cash"]
    assert ratios["net_debt_ebitda"] == 10.0
    components = run_scorecard(ratios).components.set_index("feature")
    assert components.loc["net_debt_ebitda", "points"] == 0.0


def test_debt_free_buyer_with_positive_cash_flow_gets_full_cover_points():
    history = get_buyer_cases()["HanseMach Components GmbH"]["financials"].copy()
    last = history.index[-1]
    history.loc[last, "total_debt"] = 0.0
    ratios = compute_ratios(history)
    assert history.loc[last, "operating_cash_flow"] > 0
    components = run_scorecard(ratios).components.set_index("feature")
    assert components.loc["ocf_to_debt", "points"] == components.loc["ocf_to_debt", "max_points"]


def test_debt_free_buyer_with_negative_cash_flow_gets_no_cover_points():
    history = get_buyer_cases()["HanseMach Components GmbH"]["financials"].copy()
    last = history.index[-1]
    history.loc[last, "total_debt"] = 0.0
    history.loc[last, "operating_cash_flow"] = -abs(history.loc[last, "operating_cash_flow"])
    components = run_scorecard(compute_ratios(history)).components.set_index("feature")
    assert components.loc["ocf_to_debt", "points"] == 0.0
