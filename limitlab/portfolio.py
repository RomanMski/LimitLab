"""Portfolio concentration and correlated loss simulation."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd


def add_candidate(
    portfolio: pd.DataFrame,
    *,
    buyer: str,
    country: str,
    sector: str,
    exposure_m: float,
    pd_value: float,
    lgd: float,
    annual_revenue_m: float,
) -> pd.DataFrame:
    """Return the portfolio with a proposed buyer appended."""

    if exposure_m <= 0:
        return portfolio.copy()
    row = {
        "buyer": buyer,
        "country": country,
        "sector": sector,
        "exposure_m": exposure_m,
        "insured_limit_m": exposure_m,
        "pd": pd_value,
        "lgd": lgd,
        "annual_revenue_m": annual_revenue_m,
        "watchlist": bool(pd_value >= 0.075),
        "expected_loss_m": exposure_m * pd_value * lgd,
    }
    return pd.concat([portfolio, pd.DataFrame([row])], ignore_index=True)


def portfolio_metrics(portfolio: pd.DataFrame) -> dict[str, float]:
    """Calculate exposure-weighted risk and concentration indicators."""

    total = float(portfolio["exposure_m"].sum())
    if total <= 0:
        return {
            "total_exposure_m": 0.0,
            "expected_loss_m": 0.0,
            "weighted_pd": 0.0,
            "top_name_share": 0.0,
            "sector_hhi": 0.0,
            "country_hhi": 0.0,
            "watchlist_share": 0.0,
        }
    exposure_weights = portfolio["exposure_m"] / total
    sector_shares = portfolio.groupby("sector")["exposure_m"].sum() / total
    country_shares = portfolio.groupby("country")["exposure_m"].sum() / total
    return {
        "total_exposure_m": total,
        "expected_loss_m": float((portfolio["exposure_m"] * portfolio["pd"] * portfolio["lgd"]).sum()),
        "weighted_pd": float((exposure_weights * portfolio["pd"]).sum()),
        "top_name_share": float(portfolio["exposure_m"].max() / total),
        "sector_hhi": float((sector_shares**2).sum()),
        "country_hhi": float((country_shares**2).sum()),
        "watchlist_share": float(portfolio.loc[portfolio["watchlist"], "exposure_m"].sum() / total),
    }


def simulate_correlated_losses(
    portfolio: pd.DataFrame,
    *,
    simulations: int = 10_000,
    seed: int = 20260714,
    macro_correlation: float = 0.12,
    sector_correlation: float = 0.10,
    pd_multiplier: float = 1.0,
) -> np.ndarray:
    """Run a transparent Gaussian one-factor-plus-sector loss simulation."""

    if macro_correlation + sector_correlation >= 1.0:
        raise ValueError("Correlation weights must sum to less than one.")
    rng = np.random.default_rng(seed)
    n_names = len(portfolio)
    sectors = sorted(portfolio["sector"].unique())
    sector_index = {sector: idx for idx, sector in enumerate(sectors)}
    name_sector = np.array([sector_index[value] for value in portfolio["sector"]], dtype=int)

    macro = rng.normal(size=(simulations, 1))
    sector = rng.normal(size=(simulations, len(sectors)))
    idiosyncratic = rng.normal(size=(simulations, n_names))
    latent = (
        np.sqrt(macro_correlation) * macro
        + np.sqrt(sector_correlation) * sector[:, name_sector]
        + np.sqrt(1.0 - macro_correlation - sector_correlation) * idiosyncratic
    )

    pds = np.clip(portfolio["pd"].to_numpy(dtype=float) * pd_multiplier, 0.0001, 0.60)
    thresholds = np.array([NormalDist().inv_cdf(float(pd_value)) for pd_value in pds])
    defaults = latent < thresholds
    loss_given_default = portfolio["exposure_m"].to_numpy(dtype=float) * portfolio["lgd"].to_numpy(dtype=float)
    return (defaults * loss_given_default).sum(axis=1)


def loss_metrics(losses: np.ndarray) -> dict[str, float]:
    """Summarize a simulated portfolio loss distribution."""

    expected = float(np.mean(losses))
    var_95 = float(np.quantile(losses, 0.95))
    var_99 = float(np.quantile(losses, 0.99))
    return {
        "mean_loss_m": expected,
        "var_95_m": var_95,
        "var_99_m": var_99,
        "unexpected_loss_99_m": max(0.0, var_99 - expected),
    }
