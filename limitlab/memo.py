"""Evidence-linked committee questions and exportable memo text."""

from __future__ import annotations

from datetime import date

from .decision import CreditDecision
from .risk import ScorecardResult


def committee_questions(
    ratios: dict[str, float],
    scorecard: ScorecardResult,
    decision: CreditDecision,
    *,
    sector_share: float,
) -> list[str]:
    """Generate deterministic challenge questions from observed risk flags."""

    questions: list[str] = []
    if ratios["ocf_margin"] < 0:
        questions.append(
            f"Operating cash flow is negative ({ratios['ocf_margin']:.1%} of sales). What is consuming cash, and when should it reverse?"
        )
    if ratios["dso_change"] > 5:
        questions.append(
            f"Debtor days increased by {ratios['dso_change']:.0f} days. Is this customer mix, disputed invoices or weaker collections?"
        )
    if ratios["net_debt_ebitda"] > 3.0:
        questions.append(
            f"Net debt / EBITDA is {ratios['net_debt_ebitda']:.1f}x. What liquidity headroom and refinancing protection are available?"
        )
    if ratios["interest_coverage"] < 2.5:
        questions.append(
            f"Interest coverage is only {ratios['interest_coverage']:.1f}x. How resilient is debt service under a margin shock?"
        )
    if ratios["revenue_growth"] > 0.15 and ratios["fcf_margin"] < 0:
        questions.append(
            "Sales growth is above 15% while free cash flow is negative. Is growth creating value or merely financing working capital?"
        )
    if decision.model_disagreement_pp >= 3.0:
        questions.append(
            f"Expert and statistical PDs differ by {decision.model_disagreement_pp:.1f} percentage points. Which assumptions explain the gap?"
        )
    if sector_share > 0.25:
        questions.append(
            f"The sector would represent {sector_share:.1%} of portfolio exposure. Is the incremental concentration justified?"
        )
    if not questions:
        questions.append("What event would cause us to reduce or cancel this limit before the next scheduled review?")
    return questions[:5]


def build_committee_memo(
    *,
    buyer: dict,
    ratios: dict[str, float],
    scorecard: ScorecardResult,
    model_pd: float,
    decision: CreditDecision,
    lgd: float,
    questions: list[str],
    stress_summary: str = "Base case only; no user-selected stress applied.",
    analyst_action: str | None = None,
    analyst_limit_m: float | None = None,
    analyst_rationale: str = "",
) -> str:
    """Build a concise Markdown credit-committee memo."""

    final_action = analyst_action or decision.action
    final_limit = decision.recommended_limit_m if analyst_limit_m is None else analyst_limit_m
    final_expected_loss = final_limit * decision.committee_pd * lgd
    override_used = final_action != decision.action or abs(final_limit - decision.recommended_limit_m) > 1e-9
    judgment_note = (
        f"Analyst override recorded. System recommendation: {decision.action} at €{decision.recommended_limit_m:.2f}m. "
        f"Final analyst view: {final_action} at €{final_limit:.2f}m. Rationale: {analyst_rationale or 'Not supplied.'}"
        if override_used
        else "No override recorded; the analyst retained the system recommendation."
    )
    weakest = scorecard.components.sort_values("deduction", ascending=False).head(3)
    risk_lines = "\n".join(
        f"- {row.label}: {row.points:.1f}/{row.max_points:.1f} scorecard points"
        for row in weakest.itertuples()
    )
    question_lines = "\n".join(f"- {question}" for question in questions)
    conditions = (
        "- Quarterly financial reporting and immediate notification of material arrears\n"
        "- Re-review if debtor days rise by more than 15 days or operating cash flow turns negative\n"
        "- No automatic increase without a refreshed financial and portfolio assessment"
    )
    return f"""# Credit Committee Memo — {buyer['name']}

- **Prepared:** {date.today().isoformat()}
- **Decision:** {final_action}
- **Requested limit:** €{decision.requested_limit_m:.2f}m
- **Recommended limit:** €{final_limit:.2f}m
- **Demo internal rating:** {decision.rating}

## Executive recommendation

{final_action} the requested trade-credit exposure at **€{final_limit:.2f}m**. The blended one-year probability of default is **{decision.committee_pd:.2%}**, producing base expected loss of **€{final_expected_loss * 1_000:.0f}k** at **{lgd:.0%} LGD**.

## Analyst judgment and override record

{judgment_note}

## Company and evidence

- Country / sector: {buyer['country']} / {buyer['sector']}
- Revenue growth: {ratios['revenue_growth']:.1%}
- EBITDA margin: {ratios['ebitda_margin']:.1%}
- Net debt / EBITDA: {ratios['net_debt_ebitda']:.1f}x
- Interest coverage: {ratios['interest_coverage']:.1f}x
- Current ratio: {ratios['current_ratio']:.2f}x
- Operating cash flow / debt: {ratios['ocf_to_debt']:.1%}
- Debtor days and annual movement: {ratios['dso']:.0f} days / {ratios['dso_change']:+.0f} days
- Free cash flow margin: {ratios['fcf_margin']:.1%}

## Model challenge

- Expert scorecard: {scorecard.score:.1f}/100, rating {scorecard.rating}, heuristic PD {scorecard.pd:.2%}
- Statistical challenger: PD {model_pd:.2%}
- Blended committee PD: {decision.committee_pd:.2%}
- Model disagreement: {decision.model_disagreement_pp:.1f} percentage points

Largest scorecard deductions:

{risk_lines}

## Stress view

{stress_summary}

## Committee challenge questions

{question_lines}

## Proposed conditions and monitoring

{conditions}

## Governance note

LimitLab is a demonstration decision-support tool. Its statistical challenger is trained on clearly labelled synthetic firms, and its scorecard, PD mapping and limit policy are illustrative rather than production-calibrated. Calculations support—rather than replace—analyst judgment and verified external information.
"""
