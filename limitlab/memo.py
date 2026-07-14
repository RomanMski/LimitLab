"""Review questions and exportable credit memo."""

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
    stress_summary: str = "Only the base case is included. No separate stress was selected.",
    analyst_action: str | None = None,
    analyst_limit_m: float | None = None,
    analyst_rationale: str = "",
) -> str:
    """Build a concise credit memo in Markdown."""

    final_action = analyst_action or decision.action
    final_limit = decision.recommended_limit_m if analyst_limit_m is None else analyst_limit_m
    final_expected_loss = final_limit * decision.committee_pd * lgd
    override_used = final_action != decision.action or abs(final_limit - decision.recommended_limit_m) > 1e-9
    judgment_note = (
        f"Analyst override recorded. The system suggested {decision.action} at €{decision.recommended_limit_m:.2f}m. "
        f"The final analyst view is {final_action} at €{final_limit:.2f}m. "
        f"The reason given was {analyst_rationale or 'not supplied'}."
        if override_used
        else "No override was recorded. The analyst kept the system suggestion."
    )
    weakest = scorecard.components.sort_values("deduction", ascending=False).head(3)
    risk_lines = "\n".join(
        f"{row.label} received {row.points:.1f} of {row.max_points:.1f} available points."
        for row in weakest.itertuples()
    )
    question_lines = "\n\n".join(questions)
    return f"""# Credit review

## {buyer['name']}

Prepared {date.today().isoformat()}

Decision {final_action}

Requested cover €{decision.requested_limit_m:.2f}m

Suggested cover €{final_limit:.2f}m

Demo rating {decision.rating}

## Recommendation

The suggested cover is €{final_limit:.2f}m. The blended probability of default within one year is {decision.committee_pd:.2%}. At a loss given default of {lgd:.0%}, the expected loss is €{final_expected_loss * 1_000:.0f}k.

## Analyst judgment

{judgment_note}

## Company figures

| Measure | Value |
|---|---:|
| Country | {buyer['country']} |
| Sector | {buyer['sector']} |
| Revenue growth | {ratios['revenue_growth']:.1%} |
| EBITDA margin | {ratios['ebitda_margin']:.1%} |
| Net debt to EBITDA | {ratios['net_debt_ebitda']:.1f}x |
| Interest cover | {ratios['interest_coverage']:.1f}x |
| Current ratio | {ratios['current_ratio']:.2f}x |
| Operating cash flow to debt | {ratios['ocf_to_debt']:.1%} |
| Debtor days | {ratios['dso']:.0f} days |
| Change in debtor days | {ratios['dso_change']:+.0f} days |
| Free cash flow margin | {ratios['fcf_margin']:.1%} |

## Risk estimates

The scorecard gives {scorecard.score:.1f} points, a {scorecard.rating} rating and a PD of {scorecard.pd:.2%}. The logistic model gives a PD of {model_pd:.2%}. The blended PD is {decision.committee_pd:.2%}. The gap between the two estimates is {decision.model_disagreement_pp:.1f} percentage points.

The largest score deductions were as follows.

{risk_lines}

## Stress

{stress_summary}

## Questions for review

{question_lines}

## Monitoring

Ask for quarterly financial reporting and immediate notice of material arrears. Review the limit early if debtor days rise by more than 15 days or operating cash flow turns negative. Do not increase the limit without updated company and portfolio figures.

## Important note

LimitLab is a demo using synthetic model data and fictional cases. The scorecard, PD mapping and limit rules are illustrative. The calculations support analyst judgment but do not replace verified information or underwriting authority.
"""
