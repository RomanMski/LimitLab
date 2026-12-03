import numpy as np

from limitlab.data import get_buyer_cases
from limitlab.finance import StressScenario, compute_ratios, stress_history
from limitlab.model import FEATURE_NAMES, feature_contributions, predict_pd, train_challenger_model
from limitlab.risk import model_feature_row


def test_model_training_is_reproducible_and_has_useful_holdout_quality():
    first = train_challenger_model()
    second = train_challenger_model()
    assert first.metrics == second.metrics
    np.testing.assert_allclose(
        first.pipeline.named_steps["model"].coef_,
        second.pipeline.named_steps["model"].coef_,
    )
    assert first.metrics["roc_auc"] > 0.80
    assert first.metrics["brier_score"] < 0.10


def test_model_uses_declared_features_and_contributions_reconcile_log_odds():
    model = train_challenger_model()
    buyer = get_buyer_cases()["Solara Distribution S.L."]
    row = model_feature_row(compute_ratios(buyer["financials"]), buyer["sector"], buyer["country"])
    contributions = feature_contributions(model, row)
    assert set(contributions["feature"]) == set(FEATURE_NAMES)

    intercept = model.pipeline.named_steps["model"].intercept_[0]
    log_odds = intercept + contributions["contribution"].sum()
    reconciled_pd = 1 / (1 + np.exp(-log_odds))
    assert abs(reconciled_pd - predict_pd(model, row)) < 1e-10


def test_severe_stress_increases_challenger_pd():
    model = train_challenger_model()
    buyer = get_buyer_cases()["HanseMach Components GmbH"]
    base_row = model_feature_row(compute_ratios(buyer["financials"]), buyer["sector"], buyer["country"])
    stressed_history = stress_history(buyer["financials"], StressScenario(-25, -5, 45, 400))
    stressed_row = model_feature_row(compute_ratios(stressed_history), buyer["sector"], buyer["country"])
    assert predict_pd(model, stressed_row) > predict_pd(model, base_row)


def test_ratios_beyond_the_training_range_are_scored_at_its_edge():
    model = train_challenger_model()
    buyer = get_buyer_cases()["HanseMach Components GmbH"]
    row = model_feature_row(compute_ratios(buyer["financials"]), buyer["sector"], buyer["country"])
    at_edge = {**row, "net_debt_ebitda": 9.5, "ocf_to_debt": -0.45}
    far_out = {**row, "net_debt_ebitda": 119.0, "ocf_to_debt": -300.0}
    assert predict_pd(model, far_out) == predict_pd(model, at_edge)
