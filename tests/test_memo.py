from limitlab.data import get_buyer_cases, make_portfolio
from limitlab.decision import concentration_adjustment, make_credit_decision
from limitlab.finance import compute_ratios
from limitlab.memo import build_committee_memo
from limitlab.model import predict_pd, train_challenger_model
from limitlab.risk import model_feature_row, run_scorecard


def test_analyst_override_is_recorded_in_committee_memo():
    buyer = get_buyer_cases()["Solara Distribution S.L."]
    ratios = compute_ratios(buyer["financials"])
    scorecard = run_scorecard(ratios)
    model = train_challenger_model()
    model_pd = predict_pd(model, model_feature_row(ratios, buyer["sector"], buyer["country"]))
    portfolio = make_portfolio()
    concentration = concentration_adjustment(
        portfolio, buyer["sector"], buyer["country"], buyer["requested_limit_m"]
    )
    decision = make_credit_decision(
        buyer["financials"].iloc[-1],
        buyer["requested_limit_m"],
        scorecard.score,
        scorecard.pd,
        model_pd,
        0.60,
        concentration,
    )
    memo = build_committee_memo(
        buyer=buyer,
        ratios=ratios,
        scorecard=scorecard,
        model_pd=model_pd,
        decision=decision,
        lgd=0.60,
        questions=["What would trigger an early review?"],
        analyst_action="REDUCE",
        analyst_limit_m=0.80,
        analyst_rationale="Customer concentration requires additional caution.",
    )
    assert "Analyst override recorded" in memo
    assert "final analyst view is REDUCE at €0.80m" in memo
    assert "Customer concentration requires additional caution" in memo
    assert "\n- " not in memo
