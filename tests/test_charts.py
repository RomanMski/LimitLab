from types import SimpleNamespace

from limitlab.charts import (
    cash_conversion_index,
    exposure_pareto,
    financial_overview,
    limit_bridge,
    portfolio_scatter,
    prediction_distribution,
)
from limitlab.data import get_buyer_cases, make_portfolio
from limitlab.model import train_challenger_model


def test_financial_chart_contains_reported_series():
    history = get_buyer_cases()["HanseMach Components GmbH"]["financials"]
    figure = financial_overview(history)
    assert {trace.name for trace in figure.data} == {"Revenue", "EBITDA", "Operating cash flow"}


def test_portfolio_scatter_has_enough_observations_for_relationship_view():
    portfolio = make_portfolio()
    figure = portfolio_scatter(portfolio)
    assert sum(len(trace.x) for trace in figure.data) == len(portfolio)
    assert len(portfolio) >= 20


def test_cash_conversion_chart_indexes_all_four_series():
    history = get_buyer_cases()["Nordlicht Retail Imports GmbH"]["financials"]
    figure = cash_conversion_index(history)
    assert {trace.name for trace in figure.data} == {
        "Revenue",
        "Receivables",
        "Inventory",
        "Operating cash flow",
    }
    assert all(float(trace.y[0]) == 100.0 for trace in figure.data)


def test_limit_bridge_reconciles_to_recommendation():
    decision = SimpleNamespace(
        base_capacity_m=2.0,
        risk_factor=0.75,
        concentration_multiplier=0.90,
        requested_limit_m=1.2,
        recommended_limit_m=1.2,
    )
    figure = limit_bridge(decision)
    assert float(figure.data[0].y[-1]) == decision.recommended_limit_m
    assert round(sum(float(value) for value in figure.data[0].y[1:5]), 8) == 0.8


def test_prediction_distribution_uses_the_full_holdout_sample():
    model = train_challenger_model()
    figure = prediction_distribution(model.test_predictions)
    assert {trace.name for trace in figure.data} == {"Default", "Did not default"}
    assert sum(len(trace.x) for trace in figure.data) == int(model.metrics["test_rows"])


def test_pareto_chart_cumulative_share_is_bounded():
    figure = exposure_pareto(make_portfolio())
    cumulative = figure.data[1].y
    assert all(0 < float(value) <= 1 for value in cumulative)
    assert all(float(right) >= float(left) for left, right in zip(cumulative, cumulative[1:]))
