"""Deterministic fictional data used by the LimitLab demonstration."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd


FINANCIAL_COLUMNS = [
    "year",
    "revenue",
    "ebitda",
    "ebit",
    "interest_expense",
    "net_income",
    "cash",
    "receivables",
    "inventory",
    "current_assets",
    "current_liabilities",
    "total_assets",
    "total_debt",
    "total_liabilities",
    "equity",
    "operating_cash_flow",
    "capex",
    "retained_earnings",
]


BUYER_CASES = {
    "HanseMach Components GmbH": {
        "name": "HanseMach Components GmbH",
        "country": "Germany",
        "sector": "Manufacturing",
        "description": (
            "A profitable precision components manufacturer with improving leverage, "
            "stable cash conversion and diversified industrial customers."
        ),
        "requested_limit_m": 1.80,
        "terms_days": 60,
        "financials": [
            [2023, 82.0, 8.6, 6.5, 1.1, 3.8, 6.0, 14.0, 10.0, 36.0, 20.0, 78.0, 22.0, 48.0, 30.0, 7.6, 3.5, 16.0],
            [2024, 89.0, 9.9, 7.4, 1.1, 4.5, 7.2, 15.0, 11.0, 39.0, 21.0, 84.0, 21.0, 50.0, 34.0, 8.8, 3.8, 20.0],
            [2025, 96.0, 10.8, 8.1, 1.2, 5.0, 8.1, 16.0, 12.0, 43.0, 23.0, 91.0, 20.0, 52.0, 39.0, 9.5, 4.1, 25.0],
        ],
    },
    "Nordlicht Retail Imports GmbH": {
        "name": "Nordlicht Retail Imports GmbH",
        "country": "Germany",
        "sector": "Retail",
        "description": (
            "A fast growing consumer goods importer. Sales look impressive, but working "
            "capital, leverage and cash conversion have deteriorated sharply."
        ),
        "requested_limit_m": 1.50,
        "terms_days": 75,
        "financials": [
            [2023, 54.0, 4.6, 3.6, 0.8, 1.9, 5.5, 8.0, 9.0, 25.0, 14.0, 48.0, 12.0, 31.0, 17.0, 4.0, 1.5, 8.0],
            [2024, 67.0, 5.0, 3.8, 1.1, 1.7, 4.5, 12.5, 14.0, 34.0, 21.0, 62.0, 18.0, 42.0, 20.0, 2.0, 2.6, 9.0],
            [2025, 81.0, 5.1, 3.7, 1.5, 1.0, 3.2, 18.0, 21.0, 44.0, 30.0, 78.0, 25.0, 55.0, 23.0, 0.4, 3.5, 11.0],
        ],
    },
    "BalticBuild Projects sp. z o.o.": {
        "name": "BalticBuild Projects sp. z o.o.",
        "country": "Poland",
        "sector": "Construction",
        "description": (
            "A project contractor facing declining orders, margin compression and rising "
            "debt. The case tests whether a weak buyer should be reduced or declined."
        ),
        "requested_limit_m": 1.20,
        "terms_days": 90,
        "financials": [
            [2023, 95.0, 9.5, 7.5, 1.5, 4.0, 7.0, 18.0, 8.0, 40.0, 26.0, 90.0, 25.0, 58.0, 32.0, 6.1, 3.2, 18.0],
            [2024, 88.0, 6.2, 4.0, 2.1, 1.3, 5.0, 19.0, 9.0, 39.0, 29.0, 88.0, 29.0, 60.0, 28.0, 2.2, 2.8, 18.0],
            [2025, 76.0, 2.8, 0.5, 3.0, -1.8, 2.5, 20.0, 10.0, 36.0, 34.0, 85.0, 36.0, 64.0, 21.0, -1.8, 2.1, 16.0],
        ],
    },
    "Solara Distribution S.L.": {
        "name": "Solara Distribution S.L.",
        "country": "Spain",
        "sector": "Wholesale",
        "description": (
            "A growing renewable components distributor with acceptable profitability, "
            "moderate leverage and some sensitivity to slower customer payments."
        ),
        "requested_limit_m": 1.35,
        "terms_days": 60,
        "financials": [
            [2023, 64.0, 5.8, 4.4, 1.0, 2.5, 4.8, 11.0, 8.0, 29.0, 17.0, 55.0, 15.0, 35.0, 20.0, 4.7, 1.9, 11.0],
            [2024, 72.0, 6.7, 5.1, 1.2, 2.9, 5.2, 13.0, 9.5, 33.0, 19.0, 62.0, 17.0, 39.0, 23.0, 5.3, 2.2, 14.0],
            [2025, 79.0, 7.4, 5.6, 1.4, 3.1, 5.6, 15.0, 10.5, 36.5, 21.5, 68.0, 19.0, 42.0, 26.0, 5.5, 2.5, 17.0],
        ],
    },
}


def get_buyer_cases() -> dict[str, dict]:
    """Return fresh buyer dictionaries with financial histories as data frames."""

    cases = deepcopy(BUYER_CASES)
    for case in cases.values():
        case["financials"] = pd.DataFrame(case["financials"], columns=FINANCIAL_COLUMNS)
    return cases


def upload_template() -> pd.DataFrame:
    """Return the financial statement template used by the uploader."""

    return get_buyer_cases()["Nordlicht Retail Imports GmbH"]["financials"].copy()


def validate_financial_upload(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize an uploaded financial statement frame."""

    normalized = frame.copy()
    normalized.columns = [str(column).strip().lower() for column in normalized.columns]
    missing = sorted(set(FINANCIAL_COLUMNS) - set(normalized.columns))
    if missing:
        raise ValueError(f"These columns are missing. {', '.join(missing)}")
    normalized = normalized[FINANCIAL_COLUMNS].copy()
    for column in FINANCIAL_COLUMNS:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    if normalized.isna().any().any():
        bad = normalized.columns[normalized.isna().any()].tolist()
        raise ValueError(f"These columns contain a blank or non numeric value. {', '.join(bad)}")
    if len(normalized) < 2:
        raise ValueError("At least two annual observations are required.")
    if normalized["year"].duplicated().any():
        raise ValueError("Each year must appear once.")
    if (normalized[["revenue", "total_assets", "equity"]] <= 0).any().any():
        raise ValueError("Revenue, total assets and equity must be positive.")
    balance_gap = (normalized["total_assets"] - normalized["total_liabilities"] - normalized["equity"]).abs()
    if (balance_gap > 0.15).any():
        raise ValueError("The balance sheet does not balance. Assets must equal liabilities plus equity.")
    return normalized.sort_values("year").reset_index(drop=True)


def make_portfolio(seed: int = 91, n: int = 36) -> pd.DataFrame:
    """Generate a deterministic fictional trade credit portfolio."""

    rng = np.random.default_rng(seed)
    prefixes = [
        "Aster", "Berg", "Cobalt", "Delta", "Elbe", "Fjord", "Galen", "Helio", "Ion", "Jade",
        "Kern", "Lumen", "Mare", "Nova", "Orion", "Penta", "Quartz", "Riva", "Saxon", "Terra",
        "Union", "Vela", "Weser", "Xeno", "Yara", "Zenith", "Alba", "Brio", "Cirrus", "Doria",
        "Eon", "Faro", "Grain", "Hansa", "Isar", "Juniper",
    ]
    suffixes = ["Industries", "Trading", "Systems", "Foods", "Logistics", "Works"]
    sectors = np.array(["Manufacturing", "Retail", "Construction", "Technology", "Wholesale", "Energy", "Logistics", "Food"])
    countries = np.array(["Germany", "Netherlands", "France", "Spain", "Italy", "Poland", "UK", "Sweden", "Czechia"])
    sector_base = {
        "Manufacturing": 0.018, "Retail": 0.045, "Construction": 0.065, "Technology": 0.022,
        "Wholesale": 0.032, "Energy": 0.018, "Logistics": 0.030, "Food": 0.020,
    }
    country_add = {
        "Germany": 0.000, "Netherlands": 0.001, "France": 0.003, "Spain": 0.008,
        "Italy": 0.012, "Poland": 0.010, "UK": 0.005, "Sweden": 0.001, "Czechia": 0.008,
    }

    rows: list[dict] = []
    for idx in range(n):
        sector = str(rng.choice(sectors, p=[0.20, 0.12, 0.12, 0.10, 0.15, 0.08, 0.11, 0.12]))
        country = str(rng.choice(countries, p=[0.28, 0.08, 0.11, 0.09, 0.08, 0.11, 0.09, 0.07, 0.09]))
        pd_value = float(np.clip(sector_base[sector] + country_add[country] + rng.normal(0, 0.014), 0.002, 0.18))
        exposure = float(np.clip(rng.lognormal(mean=-0.10, sigma=0.58), 0.18, 3.20))
        limit_value = exposure * float(rng.uniform(1.05, 1.45))
        lgd = float(np.clip(rng.normal(0.58, 0.07), 0.40, 0.75))
        revenue = float(np.clip(rng.lognormal(mean=4.25, sigma=0.65), 18, 420))
        rows.append(
            {
                "buyer": f"{prefixes[idx % len(prefixes)]} {rng.choice(suffixes)}",
                "country": country,
                "sector": sector,
                "exposure_m": round(exposure, 3),
                "insured_limit_m": round(limit_value, 3),
                "pd": pd_value,
                "lgd": lgd,
                "annual_revenue_m": round(revenue, 1),
                "watchlist": bool(pd_value >= 0.075),
            }
        )
    portfolio = pd.DataFrame(rows)
    portfolio["expected_loss_m"] = portfolio["exposure_m"] * portfolio["pd"] * portfolio["lgd"]
    return portfolio
