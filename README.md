# LimitLab

![LimitLab interface preview](assets/limitlab-overview.svg)

I built LimitLab as a small trade credit case review for a Credit Analyst interview. I did not want a generic model that prints approve or decline. I wanted something I could use to talk through the accounts, explain where I was unsure, size a limit and show what would make me change my mind.

You can [open the local app](http://localhost:8501), read the [methodology](METHODOLOGY.md) or view the [public repository](https://github.com/RomanMski/LimitLab).

## What happens in the app

The Review page starts with one buyer and a requested amount of cover. It calculates leverage, liquidity, profitability and cash conversion from three years of accounts. A fixed scorecard and a logistic model produce separate default estimates. If those estimates are too far apart, the case is referred instead of hiding the disagreement inside an average.

The suggested limit starts with the lowest of three capacity checks based on revenue, equity and current assets. Default risk and portfolio concentration can reduce that amount. The bridge chart shows every step from the first capacity figure to the final rounded limit.

Stress changes the latest year for sales, margin, debtor days and interest costs. Portfolio adds the buyer to a fictional book and recalculates concentration and simulated loss. Model shows the holdout results, calibration and coefficients. About explains the project in plain language.

## The Nordlicht example

Nordlicht is the case I would use in the interview. Revenue grows from €54m to €81m, which looks good at first. Over the same period receivables rise from €8m to €18m, inventory rises from €9m to €21m and operating cash flow falls from €4m to €0.4m. The expert scorecard reacts more strongly than the logistic model, so the app refers the case for manual review and cuts the requested cover.

That gives me a useful discussion rather than a perfect answer. I can explain why fast growth may still create credit risk, why two methods disagree and why the final amount of cover also depends on the existing portfolio.

## The model

The model is a standardized logistic regression trained on 8,000 synthetic firms. It uses a fixed seed and a stratified train and holdout split. ROC AUC checks whether it ranks risk sensibly. The Brier score and calibration chart check the probabilities. The app also shows the coefficients and the contribution made by each input for the selected buyer.

The model is deliberately limited. It has no real insurer claims, payment history, bureau data or management assessment. It is a transparent second opinion, not a production rating engine.

## Run it

```powershell
cd D:\codex\limitlab_trade_credit
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens at [http://localhost:8501](http://localhost:8501).

## Test it

```powershell
python -m pytest -q
python -m ruff check .
```

The tests cover the accounting identities, upload validation, scorecard and model behaviour, stress calculations, limit policy, portfolio simulation, chart inputs and every page of the Streamlit app. The interaction test also changes the stress controls and checks that the portfolio switch reruns without an error.

## Project layout

```text
app.py                  Streamlit interface
limitlab/data.py        Fictional companies and upload checks
limitlab/finance.py     Ratios and stress calculations
limitlab/risk.py        Scorecard and rating map
limitlab/model.py       Synthetic data and logistic model
limitlab/decision.py    Limit sizing rules
limitlab/portfolio.py   Concentration and loss simulation
limitlab/memo.py        Review questions and memo export
limitlab/charts.py      Plotly charts
tests                   Automated checks
```

## Put it online

The repository is ready for Streamlit Community Cloud and does not need secrets. The repository is `RomanMski/LimitLab`, the branch is `main` and the entry file is `app.py`. Streamlit requires the repository owner to connect GitHub once before it can create the public browser address.

## What this is not

This is not live underwriting software. All companies, exposures and outcomes are fictional. The rating bands, default probabilities, recovery assumptions, correlations and limit rules are illustrative. A real review would also need verified accounts, payment behaviour, external credit information, management assessment, policy wording and the authority of a human analyst.
