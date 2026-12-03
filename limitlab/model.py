"""Reproducible interpretable challenger model trained on synthetic firms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_NAMES = [
    "equity_ratio",
    "net_debt_ebitda",
    "interest_coverage",
    "current_ratio",
    "ocf_to_debt",
    "ebitda_margin",
    "revenue_growth",
    "dso_change",
    "fcf_margin",
    "sector_risk",
    "country_risk",
    "negative_ocf",
    "high_growth",
]

FEATURE_LABELS = {
    "equity_ratio": "Equity ratio",
    "net_debt_ebitda": "Net debt / EBITDA",
    "interest_coverage": "Interest coverage",
    "current_ratio": "Current ratio",
    "ocf_to_debt": "Operating cash flow / debt",
    "ebitda_margin": "EBITDA margin",
    "revenue_growth": "Revenue growth",
    "dso_change": "Change in debtor days",
    "fcf_margin": "Free cash flow margin",
    "sector_risk": "Sector risk factor",
    "country_risk": "Country risk factor",
    "negative_ocf": "Negative operating cash flow",
    "high_growth": "Growth above 30%",
}


@dataclass
class ChallengerModel:
    pipeline: Pipeline
    metrics: dict[str, float]
    calibration: pd.DataFrame
    test_predictions: pd.DataFrame


# Range of each ratio in the synthetic training data. A buyer outside a range is scored at its
# edge, because the model has seen nothing beyond it.
TRAINING_RANGE = {
    "equity_ratio": (0.01, 0.68),
    "net_debt_ebitda": (-0.5, 9.5),
    "interest_coverage": (-2.0, 20.0),
    "current_ratio": (0.35, 3.8),
    "ocf_to_debt": (-0.45, 0.85),
    "ebitda_margin": (-0.10, 0.35),
    "revenue_growth": (-0.55, 0.80),
    "dso_change": (-50.0, 85.0),
    "fcf_margin": (-0.32, 0.30),
}


def _model_inputs(feature_row: dict[str, float]) -> pd.DataFrame:
    row = {feature: float(feature_row[feature]) for feature in FEATURE_NAMES}
    for feature, (low, high) in TRAINING_RANGE.items():
        row[feature] = float(np.clip(row[feature], low, high))
    return pd.DataFrame([row])


def generate_synthetic_training_data(n: int = 8_000, seed: int = 20260714) -> pd.DataFrame:
    """Generate plausible ratio relationships and stochastic annual defaults."""

    rng = np.random.default_rng(seed)
    health = rng.normal(0.0, 1.0, n)
    equity_ratio = np.clip(0.25 + 0.09 * health + rng.normal(0, 0.055, n), *TRAINING_RANGE["equity_ratio"])
    net_debt_ebitda = np.clip(3.0 - 1.15 * health + rng.normal(0, 0.95, n), *TRAINING_RANGE["net_debt_ebitda"])
    interest_coverage = np.clip(3.2 + 2.1 * health + rng.normal(0, 1.6, n), *TRAINING_RANGE["interest_coverage"])
    current_ratio = np.clip(1.22 + 0.33 * health + rng.normal(0, 0.27, n), *TRAINING_RANGE["current_ratio"])
    ocf_to_debt = np.clip(0.14 + 0.11 * health + rng.normal(0, 0.09, n), *TRAINING_RANGE["ocf_to_debt"])
    ebitda_margin = np.clip(0.09 + 0.035 * health + rng.normal(0, 0.045, n), *TRAINING_RANGE["ebitda_margin"])
    revenue_growth = np.clip(0.05 + 0.025 * health + rng.normal(0, 0.16, n), *TRAINING_RANGE["revenue_growth"])
    dso_change = np.clip(-2.0 * health + rng.normal(0, 15.0, n), *TRAINING_RANGE["dso_change"])
    fcf_margin = np.clip(0.025 + 0.045 * health + rng.normal(0, 0.055, n), *TRAINING_RANGE["fcf_margin"])
    sector_risk = rng.choice([0.00, 0.05, 0.10, 0.20, 0.25, 0.35, 0.55], n, p=[0.17, 0.09, 0.20, 0.14, 0.15, 0.13, 0.12])
    country_risk = rng.choice([0.00, 0.02, 0.05, 0.08, 0.12, 0.15, 0.18], n, p=[0.30, 0.11, 0.14, 0.10, 0.14, 0.12, 0.09])
    negative_ocf = (ocf_to_debt < 0).astype(float)
    high_growth = (revenue_growth > 0.30).astype(float)

    latent = (
        -3.50
        + 3.50 * (0.25 - equity_ratio)
        + 0.35 * (net_debt_ebitda - 3.0)
        - 0.16 * (interest_coverage - 3.0)
        - 0.65 * (current_ratio - 1.2)
        - 2.50 * ocf_to_debt
        - 2.80 * fcf_margin
        - 1.60 * ebitda_margin
        - 0.40 * revenue_growth
        + 0.025 * dso_change
        + sector_risk
        + country_risk
        + 0.70 * negative_ocf
        + 0.35 * high_growth
        + rng.normal(0, 0.40, n)
    )
    true_pd = 1.0 / (1.0 + np.exp(-latent))
    default = rng.binomial(1, true_pd)

    frame = pd.DataFrame(
        {
            "equity_ratio": equity_ratio,
            "net_debt_ebitda": net_debt_ebitda,
            "interest_coverage": interest_coverage,
            "current_ratio": current_ratio,
            "ocf_to_debt": ocf_to_debt,
            "ebitda_margin": ebitda_margin,
            "revenue_growth": revenue_growth,
            "dso_change": dso_change,
            "fcf_margin": fcf_margin,
            "sector_risk": sector_risk,
            "country_risk": country_risk,
            "negative_ocf": negative_ocf,
            "high_growth": high_growth,
            "default": default,
            "true_pd": true_pd,
        }
    )
    return frame


def train_challenger_model(seed: int = 20260714) -> ChallengerModel:
    """Train and validate a scaled logistic regression model."""

    data = generate_synthetic_training_data(seed=seed)
    train, test = train_test_split(data, test_size=0.25, random_state=seed, stratify=data["default"])
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=0.75, max_iter=2_000, random_state=seed)),
        ]
    )
    pipeline.fit(train[FEATURE_NAMES], train["default"])
    predicted = pipeline.predict_proba(test[FEATURE_NAMES])[:, 1]

    observed, mean_predicted = calibration_curve(test["default"], predicted, n_bins=10, strategy="quantile")
    calibration = pd.DataFrame({"predicted_pd": mean_predicted, "observed_rate": observed})
    predictions = test[["default"]].copy()
    predictions["predicted_pd"] = predicted
    metrics = {
        "roc_auc": float(roc_auc_score(test["default"], predicted)),
        "brier_score": float(brier_score_loss(test["default"], predicted)),
        "test_default_rate": float(test["default"].mean()),
        "test_rows": float(len(test)),
        "training_rows": float(len(train)),
    }
    return ChallengerModel(pipeline=pipeline, metrics=metrics, calibration=calibration, test_predictions=predictions)


def predict_pd(model: ChallengerModel, feature_row: dict[str, float]) -> float:
    """Return the model probability of default within one year."""

    frame = _model_inputs(feature_row)
    return float(model.pipeline.predict_proba(frame)[0, 1])


def feature_contributions(model: ChallengerModel, feature_row: dict[str, float]) -> pd.DataFrame:
    """Calculate standardized log odds contributions for one observation."""

    frame = _model_inputs(feature_row)
    scaled = model.pipeline.named_steps["scale"].transform(frame)[0]
    coefficients = model.pipeline.named_steps["model"].coef_[0]
    contributions = scaled * coefficients
    result = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "label": [FEATURE_LABELS[name] for name in FEATURE_NAMES],
            "raw_value": [feature_row[name] for name in FEATURE_NAMES],
            "contribution": contributions,
        }
    )
    result["effect"] = np.where(result["contribution"] >= 0, "Raises risk", "Lowers risk")
    result["magnitude"] = result["contribution"].abs()
    return result.sort_values("magnitude", ascending=False).reset_index(drop=True)


def coefficient_table(model: ChallengerModel) -> pd.DataFrame:
    """Expose the global standardized model coefficients."""

    coefficients = model.pipeline.named_steps["model"].coef_[0]
    result = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "label": [FEATURE_LABELS[name] for name in FEATURE_NAMES],
            "coefficient": coefficients,
        }
    )
    result["magnitude"] = result["coefficient"].abs()
    return result.sort_values("magnitude", ascending=False).reset_index(drop=True)
