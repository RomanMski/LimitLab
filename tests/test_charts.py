from limitlab.charts import financial_overview, portfolio_scatter
from limitlab.data import get_buyer_cases, make_portfolio


def test_financial_chart_contains_reported_series():
    history = get_buyer_cases()["HanseMach Components GmbH"]["financials"]
    figure = financial_overview(history)
    assert {trace.name for trace in figure.data} == {"Revenue", "EBITDA", "Operating cash flow"}


def test_portfolio_scatter_has_enough_observations_for_relationship_view():
    portfolio = make_portfolio()
    figure = portfolio_scatter(portfolio)
    assert sum(len(trace.x) for trace in figure.data) == len(portfolio)
    assert len(portfolio) >= 20
