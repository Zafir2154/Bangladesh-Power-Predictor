"""Plotly figure builders (no Streamlit code here, so they are easy to test)."""
import plotly.graph_objects as go

from ui_common import COLORS, style_figure


def forecast_chart(hist, path, value_col, name, color, band_color, ytitle,
                   peak_date, hover_extra=None, zero_base=False):
    """
    History (grey) + forecast (colour) + shaded likely range.
    hist : Series of recorded values; path : forecast DataFrame with lower/upper columns.
    hover_extra : optional (column, label, formatter) to show in the tooltip.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=path.index, y=path["lower"], mode="lines", line=dict(width=0),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=path.index, y=path["upper"], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=band_color, hoverinfo="skip",
                             name="Likely range (about 80%)"))
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, mode="lines", name="Recorded",
                             line=dict(color=COLORS["hist"], width=1.6),
                             hovertemplate="%{y:,.0f} MW"))

    custom = path[["lower", "upper"]].to_numpy()
    tip = "%{y:,.0f} MW  (range %{customdata[0]:,.0f} to %{customdata[1]:,.0f})"
    if hover_extra:
        col, label = hover_extra
        custom = path[["lower", "upper", col]].to_numpy()
        tip += f"<br>{label}: " + "%{customdata[2]:.0%}"
    fig.add_trace(go.Scatter(x=path.index, y=path[value_col], mode="lines", name=name,
                             line=dict(color=color, width=2.4), customdata=custom,
                             hovertemplate=tip))
    if peak_date in path.index:
        fig.add_trace(go.Scatter(x=[peak_date], y=[path.loc[peak_date, value_col]],
                                 mode="markers", name="Peak", hoverinfo="skip",
                                 marker=dict(size=11, color=COLORS["sel"],
                                             line=dict(color="white", width=2))))
    fig = style_figure(fig, ytitle, height=420)
    fig.update_xaxes(tickformat="%d %b")
    if zero_base:
        fig.update_yaxes(rangemode="tozero")
    return fig


def probability_chart(prob):
    colors = [COLORS["high"] if p >= 0.6 else COLORS["mod"] if p >= 0.3 else COLORS["low"]
              for p in prob.values]
    fig = go.Figure(go.Bar(x=prob.index, y=prob.values * 100, marker_color=colors,
                           hovertemplate="%{y:.0f}%"))
    fig = style_figure(fig, "Chance of shedding", height=260, legend=False)
    fig.update_yaxes(range=[0, 100], ticksuffix="%")
    fig.update_xaxes(tickformat="%d %b")
    return fig


def validation_chart(dates, actual, predicted, predicted_name, color, zero_base=False):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=actual, mode="lines", name="Actual",
                             line=dict(color=COLORS["hist"], width=1.5), hovertemplate="%{y:,.0f} MW"))
    fig.add_trace(go.Scatter(x=dates, y=predicted, mode="lines", name=predicted_name,
                             line=dict(color=color, width=2.2), hovertemplate="%{y:,.0f} MW"))
    fig = style_figure(fig, "MW", height=300)
    fig.update_xaxes(tickformat="%d %b")
    if zero_base:
        fig.update_yaxes(rangemode="tozero")
    return fig


def comparison_chart(regions, forecast_vals, recent_vals, selected, forecast_name,
                     recent_name, color, ytitle):
    colors = [COLORS["sel"] if r == selected else color for r in regions]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=regions, y=forecast_vals, name=forecast_name, marker_color=colors,
                         hovertemplate="%{y:,.0f} MW"))
    fig.add_trace(go.Bar(x=regions, y=recent_vals, name=recent_name, marker_color=COLORS["grey"],
                         hovertemplate="%{y:,.0f} MW"))
    fig = style_figure(fig, ytitle, height=340)
    fig.update_layout(barmode="group", hovermode="closest")
    return fig
