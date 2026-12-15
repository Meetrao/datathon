"""Shared visual theme: chart palette and the Plotly template every chart uses."""
import plotly.graph_objects as go
import plotly.io as pio

# Text and chrome
INK = "#0F172A"
INK_2 = "#475569"
INK_3 = "#94A3B8"
GRID = "#EEF0F3"
AXIS = "#D5D9E0"
SURFACE = "#FFFFFF"
FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"

# Categorical series colours, in a fixed colour-blind-safe order. Assign them in this
# order, never cycled. Scatter-type charts stay readable for the first three only; past
# that, pair colour with a second cue (marker symbol).
SERIES = ["#257DE0", "#F47230", "#00B894", "#F2A600", "#EE7FAC", "#008A17", "#6A4CE2", "#EC4647"]
PRIMARY = SERIES[0]

# Status colours: only for states (good / critical), never as a series colour.
STATUS_GOOD = "#0AAC23"
STATUS_CRITICAL = "#DC3C3D"

# Diverging scale for correlations: red (negative) <-> grey (zero) <-> blue (positive)
DIVERGING = [[0.0, "#EC4647"], [0.5, "#EFEFEF"], [1.0, "#257DE0"]]

TEMPLATE = "insight"

_axis = dict(
    showgrid=True,
    gridcolor=GRID,
    gridwidth=1,
    zeroline=False,
    showline=False,
    ticks="",
    tickfont=dict(size=11, color=INK_2),
    title=dict(font=dict(size=12, color=INK_2), standoff=10),
    automargin=True,
)

pio.templates[TEMPLATE] = go.layout.Template(
    layout=dict(
        font=dict(family=FONT, size=12, color=INK_2),
        title=dict(
            x=0, xanchor="left", xref="container", pad=dict(l=20),
            y=0.97, yanchor="top",
            font=dict(family=FONT, size=15, color=INK, weight=600),
            subtitle=dict(font=dict(size=12, color=INK_3)),
        ),
        colorway=SERIES,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        margin=dict(l=20, r=24, t=72, b=16),
        xaxis=dict(_axis, showgrid=False, showline=True, linecolor=AXIS),
        yaxis=_axis,
        legend=dict(
            orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom",
            font=dict(size=12, color=INK_2), title=dict(font=dict(size=12, color=INK_2)),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(
            bgcolor=SURFACE, bordercolor=AXIS,
            font=dict(family=FONT, size=12, color=INK),
        ),
        hovermode="closest",
        bargap=0.28,
        barcornerradius=4,
        coloraxis=dict(colorbar=dict(outlinewidth=0, thickness=10, tickfont=dict(size=11, color=INK_2))),
        scene=dict(
            xaxis=dict(backgroundcolor=SURFACE, gridcolor=GRID, zerolinecolor=AXIS),
            yaxis=dict(backgroundcolor=SURFACE, gridcolor=GRID, zerolinecolor=AXIS),
            zaxis=dict(backgroundcolor=SURFACE, gridcolor=GRID, zerolinecolor=AXIS),
        ),
    ),
    data=dict(
        scatter=[go.Scatter(line=dict(width=2), marker=dict(size=8, line=dict(width=1, color=SURFACE)))],
        bar=[go.Bar(marker=dict(line=dict(width=0)))],
        histogram=[go.Histogram(marker=dict(line=dict(width=1, color=SURFACE)))],
        pie=[go.Pie(marker=dict(line=dict(width=2, color=SURFACE)))],
    ),
)
pio.templates.default = TEMPLATE


def set_title(fig: go.Figure, title: str, subtitle: str = "") -> go.Figure:
    """Gives a chart a bold title with an optional grey subtitle, and leaves room for a legend under them."""
    legend_items = sum(1 for tr in fig.data if tr.showlegend or (tr.showlegend is None and len(fig.data) > 1))
    fig.update_layout(
        title=dict(text=title, subtitle=dict(text=subtitle)),
        margin=dict(t=104 if legend_items > 1 else 72),
    )
    return fig
