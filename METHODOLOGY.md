# How the calculations work

This note explains the numerical path from the company accounts to the suggested amount of cover. The rules are intentionally simple enough to inspect. They are not meant to reproduce an insurer model.

## Financial ratios

All statement values are annual EUR millions. The app needs at least two years so that it can compare the latest year with the year before it.

| Measure | Calculation |
|---|---|
| Equity ratio | Equity divided by total assets |
| Net debt to EBITDA | Total debt less cash, divided by EBITDA |
| Interest cover | EBIT divided by interest expense |
| Current ratio | Current assets divided by current liabilities |
| Operating cash flow to debt | Operating cash flow divided by total debt |
| EBITDA margin | EBITDA divided by revenue |
| Revenue growth | Latest revenue divided by prior revenue, less one |
| Debtor days | Receivables divided by revenue, multiplied by 365 |
| Free cash flow margin | Operating cash flow less capital expenditure, divided by revenue |

If EBITDA is zero or negative, net debt to EBITDA is set to 10x for a buyer with net debt and to zero for a buyer with net cash. A buyer without debt gets full cash flow cover if operating cash flow is positive and none if it is negative. The logistic model scores a ratio outside the range of its training data at the edge of that range.

Altman Z double prime is shown as a reference. It does not drive the suggested limit.

```text
Z = 6.56 × working capital / assets
  + 3.26 × retained earnings / assets
  + 6.72 × EBIT / assets
  + 1.05 × equity / liabilities
```

## Scorecard

The scorecard has 100 possible points. Each ratio is converted to a value between zero and one using fixed lower and upper anchors. That value is multiplied by the weight below.

| Measure | Points |
|---|---:|
| Equity ratio | 15.0 |
| Net debt to EBITDA | 15.0 |
| Interest cover | 15.0 |
| Current ratio | 10.0 |
| Operating cash flow to debt | 15.0 |
| EBITDA margin | 10.0 |
| Revenue growth | 7.5 |
| Change in debtor days | 7.5 |
| Free cash flow margin | 5.0 |

Very fast growth does not automatically receive a perfect score. Growth above 35 percent is treated with some caution because it may put pressure on working capital.

The score is mapped to an illustrative probability with the formula below. The result is limited to a range from 0.2 percent to 45 percent.

```text
Scorecard PD = logistic(2.70 − 0.10 × score)
```

## Logistic model

The second risk estimate comes from a standardized logistic regression. It is trained on 6,000 of 8,000 synthetic firms and tested on the other 2,000. The firms are generated with a fixed seed. The generator creates related values for leverage, cover, liquidity, profitability, cash flow and growth. Defaults are then drawn from the probability implied by those values.

The data is split into a 75 percent training sample and a 25 percent holdout sample. Scaling and fitting happen inside one pipeline using only the training sample. ROC AUC checks the ranking. The Brier score and the calibration chart check the probabilities. The coefficient chart shows the overall direction of each input. The contribution chart shows how the selected company moves away from the model intercept.

```text
company contribution = standardized value × logistic coefficient
```

I wrote the formula that generates the defaults myself, and the logistic model has the same form as that formula. The model reaches an AUC of 0.895 on the holdout sample and the generating formula itself reaches 0.899. So the test shows that the fit recovers my formula. It does not show how the model would rank real companies.

Adding the intercept and every company contribution gives the displayed model probability.

## Combining the two estimates

The scorecard receives a weight of 55 percent and the model receives 45 percent.

```text
Combined PD = 55% × scorecard PD + 45% × model PD
```

If the two estimates differ by at least 7.5 percentage points, the case is referred. The blend is still shown, but it is not allowed to hide a large disagreement.

## Sizing the limit

The first capacity figure is the lowest of three simple checks.

```text
Base capacity = minimum of
3% of revenue
12% of equity
15% of current assets
```

A PD factor then reduces the capacity as risk rises. A concentration factor can reduce it again if the new buyer pushes sector exposure above 25 percent or country exposure above 35 percent. The final amount cannot exceed the amount requested and is rounded down to the nearest €50,000.

```text
Suggested limit = minimum of
requested limit
base capacity × PD factor × concentration factor
```

Expected loss uses the suggested amount of cover.

```text
Expected loss = suggested limit × combined PD × loss given default
```

## Stress calculation

Stress replaces the latest year with a simple alternative. The reviewer changes revenue, EBITDA margin, debtor days and the interest rate. Revenue and margin set stressed EBITDA. Depreciation links EBITDA to EBIT. The interest shock is applied to total debt. Receivables are rebuilt from stressed revenue and debtor days.

Operating cash flow changes with 75 percent of the EBITDA movement and the change in receivables and inventory. If this creates a funding gap, 40 percent is taken from cash and 60 percent is added to debt. Equity and retained earnings move with the change in net income. The balance sheet is kept in balance.

The heatmap runs 42 combinations of revenue and debtor day shocks while keeping the selected margin and interest shocks fixed.

## Portfolio loss

The fictional portfolio contains 36 buyers. The app calculates exposure weighted PD, expected loss, the largest name share and concentration by sector and country.

The loss simulation runs 10,000 seeded paths. Each buyer is affected by a common market factor, a sector factor and its own company factor.

```text
Credit variable =
sqrt(12%) × market factor
+ sqrt(10%) × sector factor
+ sqrt(78%) × company factor
```

A buyer defaults when its simulated credit variable falls below the threshold implied by its PD. The loss is exposure multiplied by loss given default. The app reports the average loss and the 95 percent and 99 percent loss levels.

## Boundary

The questions and memo are fixed transformations of the calculated evidence. Real underwriting would still require verified information and human authority.
