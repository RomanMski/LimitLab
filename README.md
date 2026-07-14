# LimitLab

**Underwrite. Stress. Defend.**

LimitLab is an interactive trade-credit decision simulator built for a Credit Analyst interview. It turns three years of company financials and a requested insured limit into an auditable recommendation, then lets the reviewer stress the buyer and portfolio until the decision breaks.

The project deliberately avoids an opaque “AI says approve” workflow. It keeps three layers separate:

1. **Evidence:** reported financials, ratios, trends and portfolio exposure.
2. **Policy:** a transparent expert scorecard and limit-sizing rules.
3. **Challenge:** an interpretable logistic model whose disagreements are referred to a human committee.

All included companies, exposures and outcomes are fictional. The statistical model is trained on clearly labelled synthetic firms and is not production calibrated.

## What the demo does

- Analyses liquidity, leverage, profitability, debt service and cash conversion
- Compares an expert scorecard with an interpretable statistical challenger
- Sizes a trade-credit limit from financial capacity, PD and concentration haircuts
- Calculates expected loss as `PD × LGD × recommended exposure`
- Applies interactive revenue, margin, debtor-day and interest-rate shocks
- Draws a two-dimensional fragility map showing where the proposed limit collapses
- Adds the buyer to a 36-name fictional portfolio
- Measures sector/country concentration, HHI and largest-name exposure
- Runs a seeded 10,000-path correlated default-loss simulation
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
4. Open **Stress Lab** and press **Break this decision**.
5. Show the rating migration, reduced limit and fragility heatmap.
6. Open **Portfolio** and explain why a buyer-level decision also depends on concentration.
7. Finish on **Model Card** and explain why synthetic model evidence is labelled and cannot replace analyst judgment.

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
