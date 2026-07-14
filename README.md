# LimitLab

![LimitLab interface preview](assets/limitlab-overview.svg)

LimitLab is a trade-credit buyer review built for a Credit Analyst interview. It turns three years of company financials and a requested insured limit into an auditable recommendation, then tests the buyer under stress and inside a fictional insurance portfolio.

[Open the local app](http://localhost:8501) · [View the public repository](https://github.com/RomanMski/LimitLab) · [Deploy on Streamlit Community Cloud](https://share.streamlit.io/)

## The 30-second explanation

A supplier often delivers goods before the customer pays. Trade-credit insurance protects that supplier if the customer later fails to pay. The insurer's credit analyst therefore has to answer two questions:

1. **How likely is this customer to fail?**
2. **How much exposure should we safely insure?**

LimitLab demonstrates that workflow with fictional data. It analyses the customer's accounts, compares two independent risk methods, proposes an insured limit and shows what happens under financial stress. It then checks whether adding the customer would create too much concentration in the insurer's entire portfolio.

It is best understood as a **decision-support and interview-demonstration tool**, not an automated approval system.

The project deliberately avoids an opaque “AI says approve” workflow. It keeps three layers separate:

1. **Evidence:** reported financials, ratios, trends and portfolio exposure.
2. **Policy:** a transparent expert scorecard and limit-sizing rules.
3. **Challenge:** an interpretable logistic model whose disagreements are referred to a human committee.

All included companies, exposures and outcomes are fictional. The statistical model is trained on clearly labelled synthetic firms and is not production calibrated.

## What each screen does

| Screen | Plain-English purpose |
|---|---|
| **Buyer Review** | Reads the selected buyer's accounts, shows the main financial risks and proposes an insured limit. This is the default view. |
| **Downside** | Applies a downturn and reveals where the rating or proposed limit stops being defensible. |
| **Portfolio** | Checks whether the buyer adds too much sector, country or single-name concentration. |
| **Model Review** | Shows how the statistical model was validated, explained and deliberately limited. |
| **Guide** | Explains the trade-credit problem, the workflow and every important term. |

## What the main outputs mean

- **PD — probability of default:** estimated one-year chance that the buyer fails.
- **LGD — loss given default:** percentage of exposure expected not to be recovered after failure.
- **Expected loss:** `PD × LGD × exposure`.
- **Insured limit:** maximum buyer exposure the insurer is willing to cover.
- **Debtor days / DSO:** how long customers take to pay; a sharp increase can warn of collection problems.
- **HHI:** concentration score; higher means risk is clustered in fewer sectors or countries.
- **Loss VaR:** a severe simulated portfolio-loss percentile, used to understand downside beyond the average.
- **ROC-AUC:** how well the model ranks riskier firms above safer ones.
- **Brier score:** probability-forecast error; lower is better.

## What the demo does

- Analyses liquidity, leverage, profitability, debt service and cash conversion
- Indexes revenue, receivables, inventory and operating cash flow to expose growth that is consuming working capital
- Compares an expert scorecard with an interpretable statistical challenger
- Sizes a trade-credit limit from financial capacity, PD and concentration haircuts
- Reconciles every sizing step in an exact insured-limit bridge
- Calculates expected loss as `PD × LGD × recommended exposure`
- Applies interactive revenue, margin, debtor-day and interest-rate shocks
- Draws a two-dimensional fragility map showing where the proposed limit collapses
- Adds the buyer to a 36-name fictional portfolio
- Measures sector/country concentration, HHI and largest-name exposure
- Shows a buyer-level Pareto view of cumulative portfolio concentration
- Runs a seeded 10,000-path correlated default-loss simulation
- Compares holdout prediction distributions for defaults and non-defaults
- Produces evidence-linked committee questions and a downloadable memo
- Records analyst overrides and their rationale in the exported audit trail
- Accepts a user-supplied CSV or XLSX financial statement template

## Run locally

```powershell
cd D:\codex\limitlab_trade_credit
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Recommended three-minute interview demo

1. Open **Nordlicht Retail Imports GmbH**.
2. Point out that revenue grew 21%, while free cash flow remained negative and debtor days increased.
3. Show the scorecard/model disagreement and the `REFER` recommendation.
4. Open **Downside** and press **Apply severe case**.
5. Show the rating migration, reduced limit and fragility heatmap.
6. Open **Portfolio** and explain why a buyer-level decision also depends on concentration.
7. Finish on **Model Review** and explain why synthetic model evidence is labelled and cannot replace analyst judgment.

The central interview line is:

> I built the system to expose disagreement and fragility, not to automate away the credit analyst.

## Decision design

The expert scorecard allocates 100 points across:

- Equity ratio
- Net debt / EBITDA
- Interest coverage
- Current ratio
- Operating cash flow / debt
- EBITDA margin
- Revenue trend
- Change in debtor days
- Free cash flow margin

The statistical challenger is a standardized logistic regression. The app shows both observation-level log-odds contributions and global coefficients. A large difference between the expert and model PD forces committee referral.

The initial capacity is the minimum of:

- 3% of annual revenue
- 12% of equity
- 15% of current assets

That capacity is reduced by the blended PD risk factor and a portfolio concentration multiplier. The exact rules are documented in [METHODOLOGY.md](METHODOLOGY.md).

## Reproducibility and validation

```powershell
python -m pytest -q
```

The test suite covers:

- Financial-statement validation and accounting identities
- Ratio and stress calculations
- Stress monotonicity
- Model reproducibility, holdout quality and contribution reconciliation
- Limit-policy behaviour and expected-loss identities
- Portfolio metric reconciliation
- Reproducible correlated loss simulation
- Chart data sufficiency
- Smoke tests across every interactive application view

The random seeds, synthetic data generator, model pipeline and scenario transformations are version-controlled. No external API or secret is required.

## Publish the browser version

The repository is deployment-ready and needs no secrets. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app with:

```text
Repository  RomanMski/LimitLab
Branch      main
Entry file  app.py
App URL     limitlab-trade-credit
```

After deployment, replace the local link near the top of this page with the assigned `streamlit.app` address.

## Project structure

```text
app.py                         Streamlit interface
limitlab/data.py               Fictional cases, upload validation, portfolio generator
limitlab/finance.py            Ratios and stress transformations
limitlab/risk.py               Expert scorecard and rating mapping
limitlab/model.py              Synthetic data and logistic challenger
limitlab/decision.py           Limit sizing and decision policy
limitlab/portfolio.py          Concentration and loss simulation
limitlab/memo.py               Committee challenge and memo export
limitlab/charts.py             Plotly visual system
tests/                         Automated validation suite
examples/                      Upload-ready financial template
```

## Important limitations

- No real insurer claims, payment-performance or policy data are used.
- The PDs, rating bands, LGDs, correlations and limit policy are illustrative.
- The simplified stress model is a teaching tool, not a full integrated financial forecast.
- Real decisions require verified accounts, bureau information, payment history, management assessment, policy terms and human authority.
- Altman Z'' is displayed only as a benchmark and is not treated as the decision model.

## Why this is relevant

The project demonstrates financial-statement analysis, computer-assisted ratings, credit-committee preparation, portfolio analysis, Excel/CSV workflows and tool improvement—the core responsibilities described for the Hamburg Trade Credit Analyst role.
