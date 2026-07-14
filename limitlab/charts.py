"""Plotly chart factory for the LimitLab dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


INK = "#F4F1EA"
MUTED = "#93A0AE"
GRID = "#26313C"
PANEL = "#111922"
ORANGE = "#FF8A34"
ORANGE_LIGHT = "#FFD5B6"
BLUE = "#70A5FF"
BLUE_LIGHT = "#BFD6FF"
GOLD = "#E6B85C"
PINK = "#D991B6"
OLIVE = "#A8B66A"

SECTOR_COLORS = {
    "Manufacturing": BLUE,
    "Retail": ORANGE,
    "Construction": GOLD,
    "Technology": PINK,
    "Wholesale": OLIVE,
    "Energy": "#7FC8A9",
    "Logistics": "#A99FE8",
    "Food": "#D69C72",
}


def _layout(fig: go.Figure, title: str, subtitle: str = "", height: int = 390) -> go.Figure:
    fig.update_layout(
        title={
            "text": f"<b>{title}</b><br><span style='font-size:12px;color:{MUTED}'>{subtitle}</span>",
            "x": 0.02,
            "xanchor": "left",
        },
        height=height,
        margin=dict(l=28, r=22, t=76, b=36),
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(family="Arial, sans-serif", color=INK, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#1A2530", bordercolor=GRID, font=dict(color=INK)),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    return fig


def financial_overview(history: pd.DataFrame) -> go.Figure:
    """Discrete annual bars avoid implying a dense time trend from three observations."""

    ordered = history.sort_values("year")
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Revenue", "Profit and cash conversion"), horizontal_spacing=0.16)
    fig.add_trace(
        go.Bar(x=ordered["year"].astype(str), y=ordered["revenue"], name="Revenue", marker_color=ORANGE),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=ordered["year"].astype(str), y=ordered["ebitda"], name="EBITDA", marker_color=BLUE),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(x=ordered["year"].astype(str), y=ordered["operating_cash_flow"], name="Operating cash flow", marker_color=GOLD),
        row=1,
        col=2,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="€m", row=1, col=1, rangemode="tozero")
    fig.update_yaxes(title_text="€m", row=1, col=2, zeroline=True, zerolinewidth=1.5)
    return _layout(fig, "Financial development", "Annual values in €m using fictional case data", 390)


def cash_conversion_index(history: pd.DataFrame) -> go.Figure:
    """Compare discrete growth in sales with the working capital needed to support it."""

    ordered = history.sort_values("year").copy()
    series = {
        "Revenue": ("revenue", ORANGE),
        "Receivables": ("receivables", BLUE),
        "Inventory": ("inventory", GOLD),
        "Operating cash flow": ("operating_cash_flow", PINK),
    }
    fig = go.Figure()
    for label, (column, color) in series.items():
        base = float(ordered[column].iloc[0])
        indexed = ordered[column] / base * 100.0 if abs(base) > 1e-9 else ordered[column] * 0.0
        fig.add_trace(
            go.Bar(
                x=ordered["year"].astype(str),
                y=indexed,
                name=label,
                marker=dict(color=color, line=dict(color=PANEL, width=0.6)),
                hovertemplate=f"{label}<br>%{{x}} index %{{y:.0f}}<extra></extra>",
            )
        )
    fig.add_hline(y=100, line_color=MUTED, line_dash="dot", line_width=1)
    fig.update_layout(barmode="group", bargap=0.16, bargroupgap=0.04)
    fig.update_xaxes(title="Financial year")
    fig.update_yaxes(title="Index", ticksuffix="", zeroline=True, zerolinewidth=1.2)
    return _layout(
        fig,
        "Growth and cash conversion",
        "The first year equals 100. Receivables and inventory growing faster than sales can absorb cash",
        410,
    )


def limit_bridge(decision) -> go.Figure:
    """Build an exact additive bridge from financial capacity to the final limit."""

    base = float(decision.base_capacity_m)
    after_pd = base * float(decision.risk_factor)
    after_concentration = after_pd * float(decision.concentration_multiplier)
    after_request = min(after_concentration, float(decision.requested_limit_m))
    recommended = float(decision.recommended_limit_m)
    levels = [base, after_pd, after_concentration, after_request, recommended]
    deltas = [after_pd - base, after_concentration - after_pd, after_request - after_concentration, recommended - after_request]
    labels = ["Base capacity", "PD adjustment", "Portfolio fit", "Request cap", "Rounding", "Recommended"]
    heights = [base] + [abs(value) for value in deltas] + [recommended]
    bases = [0.0]
    colors = ["#647280"]
    text = [f"€{base:.2f}m"]
    custom = [f"Starting capacity €{base:.2f}m"]
    for previous, current, delta in zip(levels[:-1], levels[1:], deltas):
        bases.append(min(previous, current))
        colors.append(BLUE if delta >= 0 else ORANGE)
        text.append(f"{delta:+.2f}")
        custom.append(f"Change {delta:+.2f}m. New level €{current:.2f}m")
    bases.append(0.0)
    colors.append("#647280")
    text.append(f"€{recommended:.2f}m")
    custom.append(f"Final recommendation €{recommended:.2f}m")

    fig = go.Figure(
        go.Bar(
            x=list(range(len(labels))),
            y=heights,
            base=bases,
            marker=dict(color=colors, line=dict(color=PANEL, width=0.8)),
            text=text,
            textposition="outside",
            cliponaxis=False,
            customdata=custom,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )
    cumulative = levels
    for index, level in enumerate(cumulative):
        fig.add_shape(
            type="line",
            x0=index + 0.36,
            x1=index + 0.64,
            y0=level,
            y1=level,
            line=dict(color=MUTED, width=1, dash="dot"),
        )
    fig.update_xaxes(tickmode="array", tickvals=list(range(len(labels))), ticktext=labels, tickangle=-22)
    fig.update_yaxes(title="Insured limit (€m)", rangemode="tozero")
    return _layout(
        fig,
        "How the limit was cut",
        "The bridge starts with financial capacity and ends at the rounded suggested limit",
        410,
    )


def scorecard_deductions(components: pd.DataFrame) -> go.Figure:
    plot = components.sort_values("deduction", ascending=True).copy()
    fig = go.Figure(
        go.Bar(
            x=plot["deduction"],
            y=plot["label"],
            orientation="h",
            marker=dict(color=ORANGE, line=dict(color=ORANGE_LIGHT, width=0.6)),
            customdata=np.c_[plot["points"], plot["max_points"]],
            hovertemplate="%{y}<br>Deduction %{x:.1f} points<br>Earned %{customdata[0]:.1f} of %{customdata[1]:.1f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Points deducted", rangemode="tozero")
    return _layout(fig, "Where the score lost points", "Larger bars show the main weaknesses in the fixed scorecard", 430)


def contribution_chart(contributions: pd.DataFrame, top_n: int = 8) -> go.Figure:
    plot = contributions.head(top_n).sort_values("contribution").copy()
    colors = np.where(plot["contribution"] >= 0, ORANGE, BLUE)
    fig = go.Figure(
        go.Bar(
            x=plot["contribution"],
            y=plot["label"],
            orientation="h",
            marker=dict(color=colors),
            customdata=np.c_[plot["raw_value"], plot["effect"]],
            hovertemplate="%{y}<br>Log odds contribution %{x:+.2f}<br>Raw value %{customdata[0]:.3f}<br>%{customdata[1]}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    fig.update_xaxes(title="Contribution to default log odds")
    return _layout(fig, "What moved the model", "Orange raises the estimate and blue lowers it. Values are standardized log odds contributions", 430)


def pd_comparison(expert_pd: float, model_pd: float, committee_pd: float) -> go.Figure:
    frame = pd.DataFrame(
        {
            "view": ["Scorecard", "Logistic model", "Blended estimate"],
            "pd": [expert_pd, model_pd, committee_pd],
            "color": [GOLD, BLUE, ORANGE],
        }
    )
    fig = go.Figure(
        go.Bar(
            x=frame["pd"],
            y=frame["view"],
            orientation="h",
            marker_color=frame["color"],
            text=[f"{value:.2%}" for value in frame["pd"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:.2%}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Probability of default within one year", tickformat=".0%", range=[0, max(frame["pd"].max() * 1.35, 0.03)])
    return _layout(fig, "Scorecard and model PD", "The two estimates stay visible so a large disagreement cannot be hidden", 310)


def score_waterfall(base_score: float, base_components: pd.DataFrame, stressed_components: pd.DataFrame) -> go.Figure:
    merged = base_components[["label", "points"]].merge(
        stressed_components[["label", "points"]], on="label", suffixes=("_base", "_stress")
    )
    merged["change"] = merged["points_stress"] - merged["points_base"]
    merged = merged.loc[merged["change"].abs() > 0.02].sort_values("change")
    stressed_score = base_score + merged["change"].sum()
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["absolute"] + ["relative"] * len(merged) + ["total"],
            x=["Base score"] + merged["label"].tolist() + ["Stressed score"],
            y=[base_score] + merged["change"].tolist() + [stressed_score],
            text=[f"{base_score:.1f}"] + [f"{value:+.1f}" for value in merged["change"]] + [f"{stressed_score:.1f}"],
            textposition="outside",
            connector={"line": {"color": MUTED, "width": 1}},
            increasing={"marker": {"color": BLUE}},
            decreasing={"marker": {"color": ORANGE}},
            totals={"marker": {"color": "#647280"}},
        )
    )
    fig.update_yaxes(title="Scorecard points")
    fig.update_xaxes(tickangle=-28)
    return _layout(fig, "Score migration under stress", "Component changes bridge the base and stressed expert scores", 420)


def fragility_heatmap(grid: pd.DataFrame) -> go.Figure:
    pivot = grid.pivot(index="dso_change_days", columns="revenue_change_pct", values="recommended_limit_m").sort_index(ascending=False)
    text = pivot.map(lambda value: f"€{value:.2f}m").to_numpy()
    fig = go.Figure(
        go.Heatmap(
            x=[f"{value:.0f}%" for value in pivot.columns],
            y=[f"+{value:.0f}d" for value in pivot.index],
            z=pivot.to_numpy(),
            text=text,
            texttemplate="%{text}",
            colorscale=[[0.0, "#5A2D1C"], [0.45, ORANGE], [1.0, BLUE]],
            colorbar=dict(title=dict(text="Limit €m", font=dict(color=MUTED)), tickfont=dict(color=MUTED)),
            hovertemplate="Revenue shock: %{x}<br>DSO shock: %{y}<br>Recommended limit: %{text}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Revenue change")
    fig.update_yaxes(title="Increase in debtor days")
    return _layout(fig, "Decision fragility map", "Recommended insured limit across simultaneous revenue and collection shocks", 450)


def portfolio_scatter(portfolio: pd.DataFrame, highlighted_buyer: str | None = None) -> go.Figure:
    plot = portfolio.copy()
    plot["pd_pct"] = plot["pd"] * 100.0
    plot["marker_symbol"] = np.where(plot["buyer"] == highlighted_buyer, "diamond", "circle")
    fig = px.scatter(
        plot,
        x="pd_pct",
        y="exposure_m",
        color="sector",
        symbol="marker_symbol",
        hover_name="buyer",
        hover_data={"country": True, "pd_pct": ":.2f", "exposure_m": ":.2f", "annual_revenue_m": ":.1f", "marker_symbol": False},
        color_discrete_map=SECTOR_COLORS,
        labels={"pd_pct": "PD within one year (%)", "exposure_m": "Exposure (€m)", "sector": "Sector"},
    )
    fig.update_traces(marker=dict(size=10, line=dict(width=0.8, color=PANEL)), opacity=0.86)
    return _layout(fig, "Exposure and default risk", "Each point is one buyer. The proposed buyer uses a diamond marker", 440)


def sector_concentration(portfolio: pd.DataFrame) -> go.Figure:
    grouped = portfolio.groupby("sector", as_index=False)["exposure_m"].sum().sort_values("exposure_m", ascending=True)
    colors = [SECTOR_COLORS.get(value, BLUE) for value in grouped["sector"]]
    fig = go.Figure(
        go.Bar(
            x=grouped["exposure_m"],
            y=grouped["sector"],
            orientation="h",
            marker_color=colors,
            text=[f"€{value:.1f}m" for value in grouped["exposure_m"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: €%{x:.2f}m<extra></extra>",
        )
    )
    fig.update_xaxes(title="Exposure (€m)", rangemode="tozero")
    return _layout(fig, "Sector concentration", "Current exposure aggregated by sector", 440)


def exposure_pareto(portfolio: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Show how quickly the largest buyer exposures accumulate."""

    ordered = portfolio.sort_values("exposure_m", ascending=False).reset_index(drop=True).copy()
    ordered["cumulative_share"] = ordered["exposure_m"].cumsum() / ordered["exposure_m"].sum()
    plot = ordered.head(top_n)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=plot["buyer"],
            y=plot["exposure_m"],
            name="Exposure",
            marker=dict(color=BLUE, line=dict(color=BLUE_LIGHT, width=0.6)),
            hovertemplate="%{x}<br>Exposure €%{y:.2f}m<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=plot["buyer"],
            y=plot["cumulative_share"],
            name="Cumulative share",
            mode="lines+markers",
            line=dict(color=ORANGE, width=2.2),
            marker=dict(color=PANEL, line=dict(color=ORANGE, width=2), size=7, symbol="diamond"),
            hovertemplate="%{x}<br>Cumulative share %{y:.1%}<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.update_xaxes(tickangle=-30, title="Buyer ranked by exposure")
    fig.update_yaxes(title_text="Exposure (€m)", rangemode="tozero", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative portfolio share", tickformat=".0%", range=[0, 1.05], secondary_y=True)
    return _layout(
        fig,
        "Largest buyer concentration",
        f"Top {min(top_n, len(ordered))} of {len(ordered)} buyers. The line shows their cumulative share of total exposure",
        440,
    )


def loss_distribution(losses: np.ndarray, mean_loss: float, var_99: float) -> go.Figure:
    fig = go.Figure(
        go.Histogram(
            x=losses,
            nbinsx=45,
            marker=dict(color=BLUE, line=dict(color=BLUE_LIGHT, width=0.4)),
            hovertemplate="Loss: €%{x:.2f}m<br>Simulations: %{y}<extra></extra>",
        )
    )
    fig.add_vline(x=mean_loss, line_color=GOLD, line_width=2, annotation_text="Mean", annotation_font_color=GOLD)
    fig.add_vline(x=var_99, line_color=ORANGE, line_width=2, line_dash="dash", annotation_text="99% VaR", annotation_font_color=ORANGE)
    fig.update_xaxes(title="Simulated portfolio loss (€m)")
    fig.update_yaxes(title="Simulation count")
    return _layout(fig, "Simulated portfolio loss", "10,000 runs using common market and sector factors with illustrative loss rates", 430)


def calibration_chart(calibration: pd.DataFrame) -> go.Figure:
    upper = max(calibration[["predicted_pd", "observed_rate"]].max().max() * 1.12, 0.05)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, upper],
            y=[0, upper],
            mode="lines",
            name="Perfect calibration",
            line=dict(color=MUTED, dash="dash", width=1.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=calibration["predicted_pd"],
            y=calibration["observed_rate"],
            mode="lines+markers",
            name="Holdout deciles",
            line=dict(color=ORANGE, width=2),
            marker=dict(color=ORANGE, size=8),
            hovertemplate="Mean predicted: %{x:.2%}<br>Observed: %{y:.2%}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Mean predicted PD", tickformat=".0%", range=[0, upper])
    fig.update_yaxes(title="Observed default rate", tickformat=".0%", range=[0, upper])
    return _layout(fig, "Holdout calibration", "Ten equally sized probability groups from the synthetic test sample", 420)


def prediction_distribution(test_predictions: pd.DataFrame) -> go.Figure:
    """Compare holdout probability distributions by observed outcome."""

    non_default = test_predictions.loc[test_predictions["default"] == 0, "predicted_pd"]
    default = test_predictions.loc[test_predictions["default"] == 1, "predicted_pd"]
    upper = float(max(test_predictions["predicted_pd"].max(), 0.15))
    bin_size = upper / 24.0
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=non_default,
            name="Did not default",
            histnorm="probability",
            xbins=dict(start=0, end=upper, size=bin_size),
            marker=dict(color=BLUE, line=dict(color=BLUE_LIGHT, width=0.7)),
            opacity=0.62,
            hovertemplate="Predicted PD %{x:.1%}<br>Share of firms that did not default %{y:.1%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Histogram(
            x=default,
            name="Default",
            histnorm="probability",
            xbins=dict(start=0, end=upper, size=bin_size),
            marker=dict(color=ORANGE, line=dict(color=ORANGE_LIGHT, width=0.9), pattern=dict(shape="/")),
            opacity=0.72,
            hovertemplate="Predicted PD %{x:.1%}<br>Share of defaults %{y:.1%}<extra></extra>",
        )
    )
    fig.update_layout(barmode="overlay", bargap=0.05)
    fig.update_xaxes(title="Predicted PD within one year", tickformat=".0%", range=[0, upper])
    fig.update_yaxes(title="Share within outcome group", tickformat=".0%", rangemode="tozero")
    return _layout(
        fig,
        "Holdout prediction separation",
        f"The test sample has {len(default)} defaults and {len(non_default)} firms that did not default. Each group sums to 100%",
        420,
    )


def coefficient_chart(coefficients: pd.DataFrame, top_n: int = 10) -> go.Figure:
    plot = coefficients.head(top_n).sort_values("coefficient").copy()
    colors = np.where(plot["coefficient"] >= 0, ORANGE, BLUE)
    fig = go.Figure(
        go.Bar(
            x=plot["coefficient"],
            y=plot["label"],
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>%{x:+.2f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    fig.update_xaxes(title="Standardized logistic coefficient")
    return _layout(fig, "Model coefficients", "Orange raises modelled risk and blue lowers it", 440)
