# LimitLab methodology

This note makes every important calculation inspectable. The system is a portfolio project and teaching aid, not a production underwriting framework.

## 1. Financial evidence

All statement values are annual EUR millions. LimitLab requires at least two periods and calculates:

| Measure | Definition |
|---|---|
| Equity ratio | Equity / total assets |
| Net debt / EBITDA | (Total debt − cash) / EBITDA |
| Interest coverage | EBIT / interest expense |
| Current ratio | Current assets / current liabilities |
| OCF / debt | Operating cash flow / total debt |
| EBITDA margin | EBITDA / revenue |
| Revenue growth | Latest revenue / prior revenue − 1 |
| Debtor days | Receivables / revenue × 365 |
| Free cash flow margin | (Operating cash flow − capex) / revenue |

The app also displays Altman Z'' as an external-style benchmark:

```text
Z'' = 6.56 × working capital / assets
    + 3.26 × retained earnings / assets
    + 6.72 × EBIT / assets
    + 1.05 × equity / liabilities
```

It does not drive the limit decision.

## 2. Expert scorecard

The scorecard assigns 100 maximum points. Each metric is converted to a bounded `0–1` health value using visible lower and upper anchors, then multiplied by its weight.

| Component | Weight |
|---|---:|
| Equity ratio | 15.0 |
| Net debt / EBITDA | 15.0 |
| Interest coverage | 15.0 |
| Current ratio | 10.0 |
| Operating cash flow / debt | 15.0 |
| EBITDA margin | 10.0 |
| Revenue trend | 7.5 |
| Change in debtor days | 7.5 |
| Free cash flow margin | 5.0 |

Revenue growth is deliberately non-monotonic: sustainable growth receives full credit, contraction is penalised and growth above 35% is treated cautiously.

The expert PD is a heuristic logistic mapping:

```text
Expert PD = logistic(2.70 − 0.10 × score)
```

It is bounded between 0.2% and 45%.

## 3. Statistical challenger

The challenger is a standardized logistic regression trained on 8,000 synthetic firms generated from a fixed seed. The data generator creates correlated financial health, leverage, coverage, liquidity, profitability, cash-flow and trend variables. Defaults are stochastic Bernoulli outcomes drawn from a documented latent probability.

Validation uses a stratified 75/25 split. The scaler and regression are fitted together in one training-only pipeline. The Model Card reports:

- Holdout ROC-AUC
- Brier score
- Holdout default rate
- Decile calibration
- Standardized global coefficients
- Observation-level log-odds contributions

The model is intentionally interpretable. The exact contribution for feature `j` is:

```text
contribution_j = standardized_value_j × logistic_coefficient_j
```

The intercept plus every contribution reconciles to the displayed model PD.

## 4. Committee PD and referral

The committee view retains both independent estimates:

```text
Committee PD = 55% × expert PD + 45% × model PD
```

If the two PDs differ by at least 7.5 percentage points, the case is referred rather than allowing the blend to conceal uncertainty.

## 5. Limit sizing

The initial capacity is:

```text
base capacity = min(
    3% × revenue,
    12% × equity,
    15% × current assets
)
```

A piecewise-linear PD factor reduces this capacity from approximately 100% for very low risk to zero near 60% PD. A concentration multiplier between 65% and 100% applies modest additional haircuts when the proposed buyer pushes sector exposure above 25% or country exposure above 35%.

```text
recommended limit = min(
    requested limit,
    base capacity × PD factor × concentration multiplier
)
```

Limits are rounded down to EUR 50,000 increments.

## 6. Expected loss

```text
Expected loss = recommended limit × committee PD × LGD
```

LGD is adjustable by the reviewer. The default is 60%.

## 7. Stress engine

The latest period is replaced by a pro-forma alternative. The user controls:

- Revenue change
- EBITDA-margin change
- Increase in debtor days
- Interest-rate increase

Revenue and margin determine stressed EBITDA. Fixed depreciation links EBITDA to EBIT. The interest shock applies to total debt. Receivables are rebuilt from stressed revenue and debtor days. Operating cash flow moves with 75% of the EBITDA change and the change in receivables plus inventory. A negative cash-flow funding gap is split 40% to cash depletion and 60% to incremental debt.

Equity and retained earnings change by the difference between stressed and reported net income; assets remain equal to liabilities plus equity.

The fragility heatmap evaluates 42 revenue/DSO combinations while retaining the selected margin and rate shocks.

## 8. Portfolio simulation

The fictional portfolio contains 36 buyers. Portfolio analytics include weighted PD, expected loss, top-name share and Herfindahl–Hirschman concentration indices.

The loss simulation uses 10,000 seeded Gaussian paths:

```text
latent credit variable =
    sqrt(12%) × macro factor
  + sqrt(10%) × sector factor
  + sqrt(78%) × idiosyncratic factor
```

A buyer defaults when its latent variable falls below the normal threshold implied by its PD. Loss equals exposure × LGD. The app reports mean loss and 95%/99% loss quantiles.

## 9. Governance boundary

The numerical path contains no generative-AI output. Committee questions and memo text are deterministic transformations of calculated evidence. A future LLM could improve wording, but it should receive structured facts, cite them and remain outside the rating/limit calculation.
