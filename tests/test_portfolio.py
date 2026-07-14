import numpy as np

from limitlab.data import make_portfolio
from limitlab.portfolio import loss_metrics, portfolio_metrics, simulate_correlated_losses


def test_portfolio_metrics_reconcile():
    portfolio = make_portfolio()
    metrics = portfolio_metrics(portfolio)
    expected_loss = (portfolio["exposure_m"] * portfolio["pd"] * portfolio["lgd"]).sum()
    assert abs(metrics["total_exposure_m"] - portfolio["exposure_m"].sum()) < 1e-12
    assert abs(metrics["expected_loss_m"] - expected_loss) < 1e-12
    assert 0 <= metrics["sector_hhi"] <= 1


def test_correlated_loss_simulation_is_reproducible_and_ordered():
    portfolio = make_portfolio()
    first = simulate_correlated_losses(portfolio, simulations=2_000, seed=7)
    second = simulate_correlated_losses(portfolio, simulations=2_000, seed=7)
    np.testing.assert_array_equal(first, second)
    metrics = loss_metrics(first)
    assert metrics["var_99_m"] >= metrics["var_95_m"] >= metrics["mean_loss_m"]


def test_higher_pd_multiplier_increases_average_loss():
    portfolio = make_portfolio()
    base = simulate_correlated_losses(portfolio, simulations=5_000, seed=11, pd_multiplier=1.0)
    stress = simulate_correlated_losses(portfolio, simulations=5_000, seed=11, pd_multiplier=1.8)
    assert stress.mean() > base.mean()
