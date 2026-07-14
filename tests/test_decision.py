from limitlab.data import get_buyer_cases, make_portfolio
from limitlab.decision import concentration_adjustment, make_credit_decision, risk_limit_factor
from limitlab.finance import compute_ratios
from limitlab.model import predict_pd, train_challenger_model
from limitlab.risk import model_feature_row, run_scorecard


def _decision(case_name: str):
    buyer = get_buyer_cases()[case_name]
    history = buyer["financials"]
    ratios = compute_ratios(history)
    score = run_scorecard(ratios)
    model = train_challenger_model()
    model_pd = predict_pd(model, model_feature_row(ratios, buyer["sector"], buyer["country"]))
    portfolio = make_portfolio()
    concentration = concentration_adjustment(
        portfolio, buyer["sector"], buyer["country"], buyer["requested_limit_m"]
    )
    return make_credit_decision(
        history.iloc[-1], buyer["requested_limit_m"], score.score, score.pd, model_pd, 0.60, concentration
    )


def test_risk_factor_is_monotonically_decreasing():
    pds = [0.001, 0.005, 0.01, 0.025, 0.05, 0.10, 0.20, 0.40]
    factors = [risk_limit_factor(value) for value in pds]
    assert all(left >= right for left, right in zip(factors, factors[1:]))


def test_healthy_case_is_approved_and_weak_case_declined():
    healthy = _decision("HanseMach Components GmbH")
    weak = _decision("BalticBuild Projects sp. z o.o.")
    assert healthy.action == "APPROVE"
    assert healthy.recommended_limit_m == healthy.requested_limit_m
    assert weak.action == "DECLINE"
    assert weak.recommended_limit_m < weak.requested_limit_m


def test_expected_loss_identity():
    decision = _decision("Solara Distribution S.L.")
    assert abs(decision.expected_loss_m - decision.recommended_limit_m * decision.committee_pd * 0.60) < 1e-12


def test_concentration_adjustment_stays_inside_policy_bounds():
    portfolio = make_portfolio()
    value = concentration_adjustment(portfolio, "Retail", "Germany", 4.0)
    assert 0.65 <= value <= 1.0
