"""Shared helpers for the page views: formatting, colours, plotly layout, notes."""
import pandas as pd

COLORS = {
    "hist": "#44525b", "green": "#0b6b4d", "green_band": "rgba(11,107,77,0.15)",
    "amber": "#b85c00", "amber_band": "rgba(184,92,0,0.15)", "grey": "#b9c4be",
    "low": "#8fb8a5", "mod": "#d9a21b", "high": "#c8372d", "sel": "#c8372d",
}


def fmt(n):
    return f"{round(n):,}"


def pct(p):
    return f"{round(p * 100)}%"


def pretty(d):
    """'2026-08-04' or a Timestamp -> '4 Aug 2026'."""
    d = pd.Timestamp(d)
    return f"{d.day} {d:%b %Y}"


def style_figure(fig, ytitle, height=380, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
        yaxis_title=ytitle, showlegend=legend,
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0),
    )
    fig.update_xaxes(showgrid=False)
    return fig
