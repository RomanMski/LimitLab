"""LimitLab trade credit review app."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from limitlab.charts import (
    calibration_chart,
    cash_conversion_index,
    coefficient_chart,
    contribution_chart,
    exposure_pareto,
    financial_overview,
    fragility_heatmap,
    limit_bridge,
    loss_distribution,
    pd_comparison,
    prediction_distribution,
    portfolio_scatter,
    score_waterfall,
    scorecard_deductions,
    sector_concentration,
)
from limitlab.data import get_buyer_cases, make_portfolio, upload_template, validate_financial_upload
from limitlab.decision import concentration_adjustment, make_credit_decision
from limitlab.finance import StressScenario, compute_ratios, stress_history
from limitlab.memo import build_committee_memo, committee_questions
from limitlab.model import coefficient_table, feature_contributions, predict_pd, train_challenger_model
from limitlab.portfolio import add_candidate, loss_metrics, portfolio_metrics, simulate_correlated_losses
from limitlab.risk import COUNTRY_RISK, SECTOR_RISK, model_feature_row, run_scorecard


st.set_page_config(
    page_title="LimitLab trade credit review",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');
:root {
  --bg: #0a0f15;
  --panel: #111922;
  --panel-2: #151f2a;
  --line: #26313c;
  --ink: #f4f1ea;
  --muted: #93a0ae;
  --orange: #ff8a34;
  --blue: #70a5ff;
  --gold: #e6b85c;
}
.stApp { background: var(--bg); color: var(--ink); font-family: 'DM Sans', sans-serif; }
[data-testid="stSidebar"] { background: #0d141c; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] * { font-family: 'DM Sans', sans-serif; }
[data-testid="stHeader"] { background: rgba(10,15,21,.72); }
.block-container { padding-top: 1rem; padding-bottom: 4rem; max-width: 1480px; }
h1,h2,h3 { font-family: 'DM Sans', sans-serif !important; letter-spacing: -0.03em; color: var(--ink) !important; }
p,li,label { color: #cbd2d9; }
.eyebrow { font-family: 'IBM Plex Mono', monospace; font-size: .72rem; letter-spacing: .16em; text-transform: uppercase; color: var(--orange); margin-bottom: .5rem; }
.hero { border-bottom: 1px solid var(--line); padding: 0 0 .7rem; margin-bottom: .75rem; }
.hero h1 { color: #f4f1ea !important; font-size: 1.85rem; line-height: 1.05; margin: 0; }
.hero p { max-width: 840px; color: var(--muted); font-size: .88rem; margin: .35rem 0 0 0; }
.case-strip { display: flex; justify-content: space-between; gap: 1rem; align-items: center; background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: .62rem .85rem; margin: .55rem 0 .65rem 0; }
.case-strip h2 { font-size: 1.12rem; margin: 0; }
.case-strip p { margin: 0; color: var(--muted); max-width: 790px; font-size: .86rem; }
.case-meta { font-family: 'IBM Plex Mono', monospace; color: #cbd2d9; font-size: .78rem; white-space: nowrap; padding-top: .2rem; }
.decision-banner { display: grid; grid-template-columns: minmax(150px,.6fr) 2fr; gap: .8rem; align-items: center; border: 1px solid var(--line); border-left: 5px solid var(--orange); background: var(--panel); border-radius: 10px; padding: .85rem 1rem; margin: .25rem 0 .75rem 0; }
.decision-banner.action-approve { border-left-color: var(--blue); }
.decision-banner.action-reduce { border-left-color: var(--gold); }
.decision-banner.action-refer { border-left-color: var(--orange); }
.decision-banner.action-decline { border-left-color: #d991b6; }
.decision-banner.action-approve .decision-action { color: var(--blue); }
.decision-banner.action-reduce .decision-action { color: var(--gold); }
.decision-banner.action-refer .decision-action { color: var(--orange); }
.decision-banner.action-decline .decision-action { color: #d991b6; }
.decision-action { font-family: 'IBM Plex Mono', monospace; font-size: 1.4rem; font-weight: 600; letter-spacing: .04em; color: var(--orange); }
.decision-copy { color: #d7dde3; }
.decision-copy b { color: var(--ink); }
.metric-card { min-height: 80px; position: relative; overflow: hidden; background: var(--panel); border: 1px solid var(--line); border-radius: 9px; padding: .62rem .72rem; }
.metric-card::before { content: ''; position: absolute; left: 0; right: 0; top: 0; height: 2px; background: var(--blue); opacity: .72; }
.metric-label { color: var(--muted); font-size: .76rem; text-transform: uppercase; letter-spacing: .08em; }
.metric-value { font-family: 'IBM Plex Mono', monospace; color: var(--ink); font-size: 1.28rem; margin-top: .25rem; }
.metric-detail { color: var(--muted); font-size: .7rem; margin-top: .18rem; }
.section-kicker { font-family: 'IBM Plex Mono', monospace; color: var(--orange); font-size: .7rem; letter-spacing: .14em; text-transform: uppercase; margin-top: 1.6rem; }
.question { border-left: 2px solid var(--gold); background: var(--panel); padding: .78rem .95rem; margin: .5rem 0; border-radius: 0 8px 8px 0; color: #d7dde3; }
.callout { border: 1px solid var(--line); background: var(--panel-2); padding: 1rem 1.1rem; border-radius: 12px; color: #d7dde3; }
.callout strong { color: var(--orange); }
.plain-answer { border: 1px solid #3c4a58; border-left: 5px solid var(--blue); background: #101923; padding: 1rem 1.15rem; border-radius: 12px; margin: .75rem 0 1rem 0; color: #d7dde3; }
.plain-answer strong { color: var(--blue); }
.explain-card { min-height: 185px; background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 1rem 1.05rem; }
.explain-number { font-family: 'IBM Plex Mono', monospace; color: var(--orange); font-size: .75rem; letter-spacing: .1em; }
.explain-card h3 { font-size: 1.05rem; margin: .55rem 0 .5rem 0; }
.explain-card p { font-size: .88rem; color: var(--muted); margin: 0; }
.glossary-term { font-family: 'IBM Plex Mono', monospace; color: var(--gold); font-size: .8rem; }
.governance { border: 1px dashed #536171; background: #0d151e; padding: .85rem 1rem; border-radius: 10px; color: var(--muted); font-size: .84rem; }
.small-mono { font-family: 'IBM Plex Mono', monospace; color: var(--muted); font-size: .73rem; }
[data-testid="stMetric"] { background: var(--panel); border: 1px solid var(--line); padding: .8rem 1rem; border-radius: 12px; }
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
[data-testid="stPlotlyChart"] { border-radius: 12px; overflow: hidden; box-shadow: 0 14px 36px rgba(0,0,0,.12); }
div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input { background: var(--panel) !important; border-color: var(--line) !important; }
.stButton button, .stDownloadButton button { border-radius: 9px; border-color: #465361; background: var(--panel); color: var(--ink); }
.stButton button:hover, .stDownloadButton button:hover { border-color: var(--orange); color: var(--orange); }
[data-testid="stSegmentedControl"] button { font-family: 'IBM Plex Mono', monospace; }
@media (max-width: 760px) {
  .case-strip { flex-direction: column; }
  .case-meta { white-space: normal; }
  .decision-banner { grid-template-columns: 1fr; }
}
</style>
"""


@st.cache_resource(show_spinner="Training the logistic model")
def load_model():
    return train_challenger_model()


@st.cache_data
def load_portfolio():
    return make_portfolio()


def metric_card(label: str, value: str, detail: str) -> None:
    st.markdown(
        f"""<div class="metric-card"><div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div><div class="metric-detail">{detail}</div></div>""",
        unsafe_allow_html=True,
    )


def plot(fig) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})


def parse_uploaded_file(uploaded_file) -> pd.DataFrame:
    if uploaded_file.name.lower().endswith(".xlsx"):
        return pd.read_excel(BytesIO(uploaded_file.getvalue()))
    return pd.read_csv(BytesIO(uploaded_file.getvalue()))


def sidebar_inputs(cases: dict[str, dict]) -> tuple[dict, float, int, float]:
    st.sidebar.markdown('<div class="eyebrow">Inputs</div>', unsafe_allow_html=True)
    selected_name = st.sidebar.selectbox("Buyer case", list(cases), index=1)
    buyer = cases[selected_name]

    show_upload = st.sidebar.checkbox("Upload my own financials")
    if show_upload:
        st.caption("Upload the supplied CSV or Excel format. Financial values are annual €m.")
        st.download_button(
            "Download input template",
            upload_template().to_csv(index=False).encode("utf-8"),
            file_name="limitlab_financial_input_template.csv",
            mime="text/csv",
            width="stretch",
        )
        uploaded = st.file_uploader("Financial statements", type=["csv", "xlsx"], label_visibility="collapsed")
        if uploaded is not None:
            try:
                financials = validate_financial_upload(parse_uploaded_file(uploaded))
                buyer = {
                    "name": st.text_input("Buyer name", value=Path(uploaded.name).stem.replace("_", " ").title()),
                    "country": st.selectbox("Country", list(COUNTRY_RISK), index=0),
                    "sector": st.selectbox("Sector", list(SECTOR_RISK), index=0),
                    "description": "Uploaded financial statements. External information and source verification are still required.",
                    "requested_limit_m": 1.0,
                    "terms_days": 60,
                    "financials": financials,
                }
                st.success("Financial statements validated.")
            except Exception as exc:  # user-facing validation boundary
                st.error(str(exc))

    requested_limit = st.sidebar.slider(
        "Requested cover (€m)",
        min_value=0.10,
        max_value=5.00,
        value=float(buyer["requested_limit_m"]),
        step=0.05,
    )
    terms_days = st.sidebar.select_slider(
        "Payment terms",
        options=[30, 45, 60, 75, 90, 120],
        value=int(buyer["terms_days"]),
        format_func=lambda value: f"{value} days",
    )
    lgd = st.sidebar.slider("Loss if the buyer defaults", 30, 90, 60, 5) / 100.0
    st.sidebar.markdown(
        '<div class="governance">This is a demo using fictional companies, a fictional portfolio and synthetic model data. A real decision still needs analyst review.</div>',
        unsafe_allow_html=True,
    )
    return buyer, requested_limit, terms_days, lgd


def analyze_case(buyer: dict, history: pd.DataFrame, requested_limit: float, lgd: float, model, portfolio: pd.DataFrame) -> dict:
    ratios = compute_ratios(history)
    scorecard = run_scorecard(ratios)
    features = model_feature_row(ratios, buyer["sector"], buyer["country"])
    model_pd = predict_pd(model, features)
    concentration = concentration_adjustment(portfolio, buyer["sector"], buyer["country"], requested_limit)
    decision = make_credit_decision(
        history.sort_values("year").iloc[-1],
        requested_limit,
        scorecard.score,
        scorecard.pd,
        model_pd,
        lgd,
        concentration,
    )
    return {
        "ratios": ratios,
        "scorecard": scorecard,
        "features": features,
        "model_pd": model_pd,
        "decision": decision,
        "contributions": feature_contributions(model, features),
    }


def portfolio_sector_share(portfolio: pd.DataFrame, sector: str, proposed_limit: float) -> float:
    total = float(portfolio["exposure_m"].sum() + proposed_limit)
    sector_total = float(portfolio.loc[portfolio["sector"] == sector, "exposure_m"].sum() + proposed_limit)
    return sector_total / total if total else 0.0


def ratio_table(analysis: dict) -> pd.DataFrame:
    r = analysis["ratios"]
    components = analysis["scorecard"].components.set_index("feature")

    def signal(feature: str) -> str:
        health = components.loc[feature, "health"]
        return "Strong" if health >= 0.72 else "Watch" if health >= 0.40 else "Weak"

    return pd.DataFrame(
        [
            ["Revenue growth", f"{r['revenue_growth']:.1%}", signal("revenue_growth")],
            ["EBITDA margin", f"{r['ebitda_margin']:.1%}", signal("ebitda_margin")],
            ["Net debt / EBITDA", f"{r['net_debt_ebitda']:.2f}x", signal("net_debt_ebitda")],
            ["Interest coverage", f"{r['interest_coverage']:.2f}x", signal("interest_coverage")],
            ["Current ratio", f"{r['current_ratio']:.2f}x", signal("current_ratio")],
            ["Operating cash flow / debt", f"{r['ocf_to_debt']:.1%}", signal("ocf_to_debt")],
            ["Debtor days", f"{r['dso']:.0f} days", "Watch" if r["dso_change"] > 5 else "Stable"],
            ["Annual change in debtor days", f"{r['dso_change']:+.0f} days", signal("dso_change")],
            ["Free cash flow margin", f"{r['fcf_margin']:.1%}", signal("fcf_margin")],
            ["Altman Z'' benchmark", f"{r['altman_z_double_prime']:.2f}", "Reference only"],
        ],
        columns=["Measure", "Latest", "Signal"],
    )


def render_case_header(buyer: dict, terms_days: int) -> None:
    st.markdown(
        f"""<div class="case-strip"><div><h2>{buyer['name']}</h2></div>
        <div class="case-meta">{buyer['country']} | {buyer['sector']} | {terms_days} day terms</div></div>""",
        unsafe_allow_html=True,
    )


def render_decision_summary(analysis: dict) -> None:
    decision = analysis["decision"]
    st.markdown(
        f"""<div class="decision-banner action-{decision.action.lower()}"><div class="decision-action">{decision.action}</div>
        <div class="decision-copy"><b>Suggested cover €{decision.recommended_limit_m:.2f}m</b> from a €{decision.requested_limit_m:.2f}m request.
        The blended PD is {decision.committee_pd:.2%}, the rating is {decision.rating}, and expected loss is €{decision.expected_loss_m * 1000:.0f}k.</div></div>""",
        unsafe_allow_html=True,
    )
    cols = st.columns(5)
    values = [
        ("Internal rating", decision.rating, "Illustrative demo band"),
        ("Expert score", f"{analysis['scorecard'].score:.1f}/100", f"Heuristic PD {analysis['scorecard'].pd:.2%}"),
        ("Model PD", f"{analysis['model_pd']:.2%}", "Logistic model using synthetic data"),
        ("Recommended limit", f"€{decision.recommended_limit_m:.2f}m", f"Requested €{decision.requested_limit_m:.2f}m"),
        ("Expected loss", f"€{decision.expected_loss_m * 1000:.0f}k", "PD × LGD × recommended limit"),
    ]
    for column, (label, value, detail) in zip(cols, values):
        with column:
            metric_card(label, value, detail)


def analyst_read(analysis: dict) -> str:
    decision = analysis["decision"]
    explanations = {
        "APPROVE": "The requested amount fits the buyer's financial capacity and the current portfolio rules.",
        "REDUCE": "The buyer remains insurable, but the requested amount exceeds the supported risk capacity.",
        "REFER": "Hold the automatic decision. The scorecard and logistic model disagree enough to require manual review.",
        "DECLINE": "The current evidence does not support a meaningful insured limit under the illustrative policy.",
    }
    return (
        f"<strong>My read</strong><br>{explanations[decision.action]} "
        f"System limit €{decision.recommended_limit_m:.2f}m against a €{decision.requested_limit_m:.2f}m request."
    )


def about_page(buyer: dict, analysis: dict) -> None:
    st.header("Why I built this")
    st.write(
        "I wanted a project I could actually discuss in a credit interview. A supplier may wait months to be paid, so the job is not only to estimate whether a buyer might fail. It is also to decide how much exposure makes sense and what would make that view change."
    )
    st.write(
        "The app reads a small set of company accounts, compares a simple scorecard with a logistic model, sizes a limit, applies a downside case and checks the result against a fictional portfolio. The final decision stays with the analyst."
    )

    st.subheader("How the review works")
    cards = st.columns(4)
    content = [
        ("Financials", "Read the accounts", "Look at leverage, liquidity, margins and whether growth is turning into cash."),
        ("Risk", "Compare two estimates", "Keep the scorecard and model separate so a disagreement is easy to spot."),
        ("Limit", "Size the exposure", "Start with financial capacity, then allow for default risk and portfolio concentration."),
        ("Downside", "Change the assumptions", "Stress sales, margins, payment delays and interest costs before accepting the base case."),
    ]
    for column, (number, title, description) in zip(cards, content):
        with column:
            st.markdown(
                f'<div class="explain-card"><div class="explain-number">{number}</div><h3>{title}</h3><p>{description}</p></div>',
                unsafe_allow_html=True,
            )

    st.subheader(f"Current example with {buyer['name']}")
    st.markdown(f'<div class="plain-answer">{analyst_read(analysis)}</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    worked_values = [
        ("Requested", f"€{analysis['decision'].requested_limit_m:.2f}m", "Cover requested by the supplier"),
        ("Suggested", f"€{analysis['decision'].recommended_limit_m:.2f}m", "Limit supported by the demo rules"),
        ("Default estimate", f"{analysis['decision'].committee_pd:.2%}", "Estimated chance of default in one year"),
        ("Expected loss", f"€{analysis['decision'].expected_loss_m * 1000:.0f}k", "Probability times severity times exposure"),
    ]
    for column, item in zip(cols, worked_values):
        with column:
            metric_card(*item)

    st.subheader("How I would show it in the interview")
    st.write(
        "I would keep Nordlicht selected. Revenue grows from €54m to €81m, but operating cash flow falls from €4m to €0.4m while receivables and inventory climb. That gives me a concrete reason to question the headline growth. I would then open Stress, apply the severe case, and finish with Portfolio and Model."
    )
    st.info("The numbers are fictional. The point is the reasoning, the audit trail and how the decision changes when the assumptions move.")

    st.subheader("Terms used in the app")
    glossary = [
        ("PD", "Probability of default. The estimated chance that the buyer fails within one year."),
        ("LGD", "Loss given default. The share of exposure the insurer expects not to recover after a failure."),
        ("Expected loss", "PD × LGD × exposure. The long run average loss implied by the assumptions."),
        ("Insured limit", "The maximum buyer exposure the insurer is willing to cover."),
        ("Debtor days / DSO", "How long customers take to pay. A sharp increase can signal collection problems."),
        ("Internal rating", "A compact risk band that translates a probability into labels such as BBB, B or CCC."),
        ("HHI", "A concentration measure. Higher values mean more portfolio exposure is clustered in fewer sectors or countries."),
        ("Loss VaR", "A high percentile simulated loss. It is a severe outcome rather than the average expected loss."),
        ("ROC AUC", "How well the model ranks safer firms below riskier firms. It does not prove the probabilities are calibrated."),
        ("Brier score", "The average squared error of probability forecasts. Lower is better."),
    ]
    glossary_cols = st.columns(2)
    for index, (term, explanation) in enumerate(glossary):
        with glossary_cols[index % 2]:
            st.markdown(f'<div class="question"><span class="glossary-term">{term}</span><br>{explanation}</div>', unsafe_allow_html=True)


def underwrite_page(buyer: dict, history: pd.DataFrame, requested_limit: float, terms_days: int, lgd: float, analysis: dict, portfolio: pd.DataFrame) -> None:
    render_case_header(buyer, terms_days)
    render_decision_summary(analysis)

    left, right = st.columns(2)
    with left:
        plot(financial_overview(history))
    with right:
        plot(cash_conversion_index(history))

    st.markdown(f'<div class="plain-answer">{analyst_read(analysis)}</div>', unsafe_allow_html=True)
    st.caption(buyer["description"])

    left, right = st.columns([1.0, 1.15])
    with left:
        st.markdown('<div class="section-kicker">Credit snapshot</div>', unsafe_allow_html=True)
        st.dataframe(ratio_table(analysis), hide_index=True, width="stretch", height=385)
    with right:
        plot(limit_bridge(analysis["decision"]))

    left, right = st.columns(2)
    with left:
        plot(scorecard_deductions(analysis["scorecard"].components))
    with right:
        plot(contribution_chart(analysis["contributions"]))

    st.caption(
        "The scorecard uses fixed rules. The logistic model learned a second view from synthetic companies. Orange model contributions raise the estimate and blue contributions lower it."
    )

    left, right = st.columns([1.0, 1.15])
    with left:
        plot(pd_comparison(analysis["scorecard"].pd, analysis["model_pd"], analysis["decision"].committee_pd))
        decision = analysis["decision"]
        st.caption(
            f"The binding capacity is €{decision.base_capacity_m:.2f}m. The PD factor is {decision.risk_factor:.0%} and the concentration factor is {decision.concentration_multiplier:.0%}."
        )
    with right:
        sector_share = portfolio_sector_share(portfolio, buyer["sector"], analysis["decision"].recommended_limit_m)
        questions = committee_questions(
            analysis["ratios"], analysis["scorecard"], analysis["decision"], sector_share=sector_share
        )
        st.subheader("Questions for review")
        for question in questions:
            st.markdown(f'<div class="question">{question}</div>', unsafe_allow_html=True)

        st.subheader("Analyst decision")
        action_options = [analysis["decision"].action] + [
            action for action in ["APPROVE", "REDUCE", "REFER", "DECLINE"] if action != analysis["decision"].action
        ]
        analyst_action = st.selectbox("Final decision", action_options)
        analyst_limit = st.number_input(
            "Final cover (€m)",
            min_value=0.0,
            max_value=float(requested_limit),
            value=float(analysis["decision"].recommended_limit_m),
            step=0.05,
        )
        analyst_rationale = st.text_area(
            "Reason",
            placeholder="Explain any change from the suggested decision",
        )
        override_used = (
            analyst_action != analysis["decision"].action
            or abs(analyst_limit - analysis["decision"].recommended_limit_m) > 1e-9
        )
        if override_used and not analyst_rationale.strip():
            st.warning("Add a reason so the change is recorded in the memo.")

        memo = build_committee_memo(
            buyer=buyer,
            ratios=analysis["ratios"],
            scorecard=analysis["scorecard"],
            model_pd=analysis["model_pd"],
            decision=analysis["decision"],
            lgd=lgd,
            questions=questions,
            analyst_action=analyst_action,
            analyst_limit_m=analyst_limit,
            analyst_rationale=analyst_rationale.strip(),
        )
        st.download_button(
            "Download committee memo",
            memo.encode("utf-8"),
            file_name=f"{buyer['name'].lower().replace(' ', '_')}_credit_memo.md",
            mime="text/markdown",
            width="stretch",
        )


def build_fragility_grid(buyer: dict, history: pd.DataFrame, requested_limit: float, lgd: float, model, portfolio: pd.DataFrame, margin_change: float, rate_change: float) -> pd.DataFrame:
    rows = []
    for dso_change in [0, 10, 20, 30, 45, 60]:
        for revenue_change in [0, -5, -10, -15, -20, -25, -30]:
            scenario = StressScenario(revenue_change, margin_change, dso_change, rate_change)
            stressed = stress_history(history, scenario)
            result = analyze_case(buyer, stressed, requested_limit, lgd, model, portfolio)
            rows.append(
                {
                    "dso_change_days": dso_change,
                    "revenue_change_pct": revenue_change,
                    "recommended_limit_m": result["decision"].recommended_limit_m,
                    "committee_pd": result["decision"].committee_pd,
                }
            )
    return pd.DataFrame(rows)


def stress_page(buyer: dict, history: pd.DataFrame, requested_limit: float, terms_days: int, lgd: float, base: dict, model, portfolio: pd.DataFrame) -> None:
    render_case_header(buyer, terms_days)
    st.subheader("Stress the latest year")
    st.caption("The prior year stays unchanged so the trend ratios still have a comparison point.")
    st.markdown(
        """<div class="plain-answer"><strong>What this does</strong><br>It shows how much protection remains if sales fall, margins contract, customers pay later or borrowing costs rise.</div>""",
        unsafe_allow_html=True,
    )

    for key, default in {"stress_revenue": -10, "stress_margin": -2.0, "stress_dso": 15, "stress_rate": 150}.items():
        st.session_state.setdefault(key, default)
    c1, c2, spacer = st.columns([1, 1, 3])
    if c1.button("Apply severe case", width="stretch"):
        st.session_state.update(stress_revenue=-25, stress_margin=-5.0, stress_dso=45, stress_rate=400)
        st.rerun()
    if c2.button("Clear shocks", width="stretch"):
        st.session_state.update(stress_revenue=0, stress_margin=0.0, stress_dso=0, stress_rate=0)
        st.rerun()

    controls = st.columns(4)
    revenue_change = controls[0].slider("Revenue change", -40, 0, key="stress_revenue", format="%d%%")
    margin_change = controls[1].slider("EBITDA margin change", -10.0, 0.0, step=0.5, key="stress_margin", format="%.1f pp")
    dso_change = controls[2].slider("Increase in debtor days", 0, 90, step=5, key="stress_dso", format="%d days")
    rate_change = controls[3].slider("Interest rate shock", 0, 600, step=50, key="stress_rate", format="%d bps")

    scenario = StressScenario(revenue_change, margin_change, dso_change, rate_change)
    stressed_history = stress_history(history, scenario)
    stressed = analyze_case(buyer, stressed_history, requested_limit, lgd, model, portfolio)

    cols = st.columns(5)
    values = [
        ("Decision", stressed["decision"].action, f"Base {base['decision'].action}"),
        ("Rating", stressed["decision"].rating, f"Base {base['decision'].rating}"),
        ("Committee PD", f"{stressed['decision'].committee_pd:.2%}", f"Base {base['decision'].committee_pd:.2%}"),
        ("Recommended limit", f"€{stressed['decision'].recommended_limit_m:.2f}m", f"Base €{base['decision'].recommended_limit_m:.2f}m"),
        ("Operating cash flow", f"€{stressed_history.iloc[-1]['operating_cash_flow']:.2f}m", f"Base €{history.iloc[-1]['operating_cash_flow']:.2f}m"),
    ]
    for column, item in zip(cols, values):
        with column:
            metric_card(*item)

    left, right = st.columns([1.0, 1.15])
    with left:
        plot(score_waterfall(base["scorecard"].score, base["scorecard"].components, stressed["scorecard"].components))
    with right:
        grid = build_fragility_grid(
            buyer, history, requested_limit, lgd, model, portfolio, margin_change, rate_change
        )
        plot(fragility_heatmap(grid))

    left, right = st.columns([1.15, 1.0])
    with left:
        plot(pd_comparison(stressed["scorecard"].pd, stressed["model_pd"], stressed["decision"].committee_pd))
    with right:
        sector_share = portfolio_sector_share(portfolio, buyer["sector"], stressed["decision"].recommended_limit_m)
        questions = committee_questions(
            stressed["ratios"], stressed["scorecard"], stressed["decision"], sector_share=sector_share
        )
        st.subheader("Questions after the stress")
        for question in questions:
            st.markdown(f'<div class="question">{question}</div>', unsafe_allow_html=True)
        summary = (
            f"Revenue {revenue_change:+.0f}%, EBITDA margin {margin_change:+.1f}pp, "
            f"debtor days +{dso_change:.0f}, rates +{rate_change:.0f}bps. "
            f"The decision moves from {base['decision'].action} / €{base['decision'].recommended_limit_m:.2f}m "
            f"to {stressed['decision'].action} / €{stressed['decision'].recommended_limit_m:.2f}m."
        )
        st.markdown(f'<div class="callout"><strong>Result</strong><br>{summary}</div>', unsafe_allow_html=True)


def portfolio_page(buyer: dict, analysis: dict, lgd: float, portfolio: pd.DataFrame) -> None:
    st.subheader("Check the buyer against the portfolio")
    st.markdown(
        '<div class="plain-answer"><strong>Why this matters</strong><br>A buyer can look acceptable on its own and still be the wrong exposure if the insurer already has too much risk in the same sector, country or large name.</div>',
        unsafe_allow_html=True,
    )
    include = st.toggle("Add the current recommendation to the portfolio", value=True)
    current = portfolio.copy()
    highlighted = None
    if include:
        highlighted = buyer["name"]
        current = add_candidate(
            current,
            buyer=buyer["name"],
            country=buyer["country"],
            sector=buyer["sector"],
            exposure_m=analysis["decision"].recommended_limit_m,
            pd_value=analysis["decision"].committee_pd,
            lgd=lgd,
            annual_revenue_m=float(buyer["financials"].sort_values("year").iloc[-1]["revenue"]),
        )
    metrics = portfolio_metrics(current)
    losses = simulate_correlated_losses(current)
    loss_summary = loss_metrics(losses)

    cols = st.columns(6)
    values = [
        ("Total exposure", f"€{metrics['total_exposure_m']:.1f}m", f"{len(current)} buyers"),
        ("Weighted PD", f"{metrics['weighted_pd']:.2%}", "Exposure weighted"),
        ("Expected loss", f"€{metrics['expected_loss_m']:.2f}m", "Sum of PD × LGD × EAD"),
        ("99% loss VaR", f"€{loss_summary['var_99_m']:.2f}m", "Correlated simulation"),
        ("Largest buyer share", f"{metrics['top_name_share']:.1%}", "Largest exposure divided by total exposure"),
        ("Sector HHI", f"{metrics['sector_hhi']:.3f}", "Lower is more diversified"),
    ]
    for column, item in zip(cols, values):
        with column:
            metric_card(*item)

    left, right = st.columns([1.2, 1.0])
    with left:
        plot(portfolio_scatter(current, highlighted))
    with right:
        plot(sector_concentration(current))

    left, right = st.columns([1.2, 1.0])
    with left:
        plot(loss_distribution(losses, loss_summary["mean_loss_m"], loss_summary["var_99_m"]))
    with right:
        plot(exposure_pareto(current))

    st.subheader("Largest expected loss contributors")
    top = current.copy()
    top["PD"] = top["pd"].map(lambda value: f"{value:.2%}")
    top["Exposure"] = top["exposure_m"].map(lambda value: f"€{value:.2f}m")
    top["Expected loss"] = (top["exposure_m"] * top["pd"] * top["lgd"]).map(lambda value: f"€{value * 1000:.0f}k")
    top = top.sort_values("expected_loss_m", ascending=False).head(10)
    st.dataframe(top[["buyer", "sector", "country", "PD", "Exposure", "Expected loss"]], hide_index=True, width="stretch", height=386)
    st.caption("The loss chart uses 10,000 seeded simulations with common market and sector factors. Recoveries and correlations are illustrative.")


def model_card_page(model) -> None:
    st.subheader("What the model can and cannot tell us")
    st.markdown(
        '<div class="plain-answer"><strong>What is shown here</strong><br>The model was trained on synthetic companies and tested on data it did not see during training. The charts show whether it ranks risk sensibly, whether the probabilities are calibrated and which variables carry the most weight.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="governance">This model is not calibrated to Brown & Brown or any insurer claims history. It is here to show how I would validate a model, not to support a live decision.</div>',
        unsafe_allow_html=True,
    )

    metrics = model.metrics
    cols = st.columns(5)
    values = [
        ("Holdout ROC AUC", f"{metrics['roc_auc']:.3f}", "Ranking discrimination"),
        ("Brier score", f"{metrics['brier_score']:.4f}", "Lower means better probability accuracy"),
        ("Test default rate", f"{metrics['test_default_rate']:.2%}", "Synthetic outcome rate"),
        ("Training rows", f"{metrics['training_rows']:,.0f}", "Firms generated with a fixed seed"),
        ("Holdout rows", f"{metrics['test_rows']:,.0f}", "Never used in fitting"),
    ]
    for column, item in zip(cols, values):
        with column:
            metric_card(*item)

    left, right = st.columns(2)
    with left:
        plot(calibration_chart(model.calibration))
    with right:
        plot(prediction_distribution(model.test_predictions))

    plot(coefficient_chart(coefficient_table(model)))

    left, middle, right = st.columns(3)
    with left:
        st.markdown("### What it learns")
        st.write("A scaled logistic relationship between financial ratios, trend signals, sector and country factors and default outcomes within one year.")
    with middle:
        st.markdown("### How I check it")
        st.write("An independent expert scorecard remains visible. Large PD disagreement forces referral instead of silently averaging away uncertainty.")
    with right:
        st.markdown("### What is missing")
        st.write("Real claims, payment behaviour, external bureau data, industry cycles, management quality, policy wording and production calibration.")

    st.caption(
        "The data generator uses a fixed seed. The split is stratified and scaling is fitted only on the training sample. ROC AUC checks ranking. The Brier score and calibration chart check the probabilities. No numerical decision uses an LLM."
    )


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    cases = get_buyer_cases()
    model = load_model()
    portfolio = load_portfolio()
    buyer, requested_limit, terms_days, lgd = sidebar_inputs(cases)
    history = buyer["financials"].copy()
    analysis = analyze_case(buyer, history, requested_limit, lgd, model, portfolio)

    st.markdown(
        """<div class="hero"><div class="brand-lockup"><span class="brand-mark"><i></i><i></i><i></i><i></i></span>LIMITLAB</div>
        <h1>Trade credit review</h1>
        <p>Pick a buyer, set the requested cover and see what the accounts support. The data is fictional and the final call stays with the analyst.</p></div>""",
        unsafe_allow_html=True,
    )
    view = st.segmented_control(
        "Navigation",
        options=["Review", "Stress", "Portfolio", "Model", "About"],
        default="Review",
        label_visibility="collapsed",
    )

    if view == "About":
        about_page(buyer, analysis)
    elif view == "Stress":
        stress_page(buyer, history, requested_limit, terms_days, lgd, analysis, model, portfolio)
    elif view == "Portfolio":
        portfolio_page(buyer, analysis, lgd, portfolio)
    elif view == "Model":
        model_card_page(model)
    else:
        underwrite_page(buyer, history, requested_limit, terms_days, lgd, analysis, portfolio)

    st.markdown(
        '<div class="small-mono" style="margin-top:2.5rem;border-top:1px solid #26313c;padding-top:1rem;">Fictional data. Demo only. Analyst review still required.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
