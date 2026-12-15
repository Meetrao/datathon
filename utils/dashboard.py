import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.theme import (
    TEMPLATE as THEME_TEMPLATE, SERIES, PRIMARY, INK, INK_2, STATUS_CRITICAL, DIVERGING, set_title
)

CLUSTER_PALETTE = SERIES
CLUSTER_SYMBOLS = ['circle', 'diamond', 'square', 'triangle-up', 'x', 'cross', 'star', 'hexagon']

def plot_numeric_distribution(df: pd.DataFrame, col: str) -> go.Figure:
    """Histogram of one numeric column, with a box plot above it and the mean marked."""
    fig = px.histogram(
        df,
        x=col,
        marginal='box',
        color_discrete_sequence=[PRIMARY],
        template=THEME_TEMPLATE,
        nbins=30
    )
    set_title(fig, f"{col} distribution", "Histogram with box plot · 30 bins")

    mean_val = df[col].mean()
    fig.add_shape(
        type="line", x0=mean_val, x1=mean_val, xref="x", y0=0, y1=1, yref="y domain",
        line=dict(dash="dot", width=1.5, color=INK_2)
    )
    fig.add_annotation(
        x=mean_val, xref="x", y=1, yref="y domain", text=f"Mean {mean_val:,.2f}",
        showarrow=False, xanchor="left", yanchor="top", xshift=4, font=dict(size=11, color=INK_2)
    )
    fig.update_layout(yaxis_title="Count", xaxis_title=col)
    return fig

def plot_categorical_counts(df: pd.DataFrame, col: str, top_n: int = 7) -> go.Figure:
    """Ranked bars of the most common values of one column, labelled with their share."""
    val_counts = df[col].value_counts().head(top_n).reset_index()
    val_counts.columns = [col, 'Count']
    total = len(df)
    val_counts['Share %'] = (val_counts['Count'] / total * 100).map('{:.1f}%'.format)

    fig = px.bar(
        val_counts,
        x='Count',
        y=col,
        text='Share %',
        orientation='h',
        color_discrete_sequence=[PRIMARY],
        template=THEME_TEMPLATE
    )
    set_title(fig, f"Top {min(top_n, len(val_counts))} {col}", "Record count · label shows share of all rows")
    fig.update_traces(textposition='outside', textfont=dict(size=11, color=INK_2), cliponaxis=False)
    fig.update_layout(
        yaxis=dict(autorange="reversed", showgrid=False, title=None),
        xaxis=dict(showgrid=True, showline=False, title=None, range=[0, val_counts['Count'].max() * 1.18]),
        bargap=0.35
    )
    return fig

def plot_date_trend(df: pd.DataFrame, date_col: str, numeric_col: str = None) -> go.Figure:
    """Average of a numeric column (or row count) over time, bucketed by day, month or year."""
    temp_df = df.dropna(subset=[date_col]).copy()
    temp_df[date_col] = pd.to_datetime(temp_df[date_col])

    date_range_days = (temp_df[date_col].max() - temp_df[date_col].min()).days
    freq = 'D' if date_range_days <= 60 else ('ME' if date_range_days <= 730 else 'YE')
    period = {'D': 'Daily', 'ME': 'Monthly', 'YE': 'Yearly'}[freq]

    try:
        if numeric_col and numeric_col in temp_df.columns:
            trend = temp_df.set_index(date_col).resample(freq)[numeric_col].mean().reset_index()
            title, subtitle = f"{numeric_col} over time", f"{period} average · by {date_col}"
        else:
            trend = temp_df.set_index(date_col).resample(freq).size().reset_index(name='Volume')
            title, subtitle = "Records over time", f"{period} count · by {date_col}"
    except Exception:
        # Defensive fallback for legacy or non-standard date ranges
        temp_df['Date_Group'] = temp_df[date_col].dt.date
        if numeric_col and numeric_col in temp_df.columns:
            trend = temp_df.groupby('Date_Group')[numeric_col].mean().reset_index()
            trend.columns = [date_col, numeric_col]
            title, subtitle = f"{numeric_col} over time", f"Daily average · by {date_col}"
        else:
            trend = temp_df.groupby('Date_Group').size().reset_index(name='Volume')
            trend.columns = [date_col, 'Volume']
            title, subtitle = "Records over time", f"Daily count · by {date_col}"

    fig = px.area(
        trend,
        x=date_col,
        y=trend.columns[1],
        color_discrete_sequence=[PRIMARY],
        template=THEME_TEMPLATE
    )
    set_title(fig, title, subtitle)
    fig.update_traces(line=dict(width=2), fillcolor='rgba(37, 125, 224, 0.10)')
    fig.update_layout(hovermode="x unified", xaxis_title=None, yaxis_title=trend.columns[1])
    return fig

def plot_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Annotated Pearson correlation matrix on a red (negative) to blue (positive) scale."""
    z_vals = corr_df.values
    x_labels = list(corr_df.columns)
    y_labels = list(corr_df.index)

    annotations = []
    for i, row in enumerate(y_labels):
        for j, col in enumerate(x_labels):
            val = z_vals[i][j]
            val_str = f"{val:+.2f}" if val != 1.0 else "1.00"
            # Light text on strong fills, dark text on pale ones
            font_col = "#FFFFFF" if abs(val) >= 0.8 else INK
            annotations.append(dict(
                x=col, y=row,
                text=val_str,
                font=dict(color=font_col, size=11, family="JetBrains Mono, ui-monospace, monospace"),
                showarrow=False
            ))

    fig = go.Figure(data=go.Heatmap(
        z=z_vals, x=x_labels, y=y_labels,
        colorscale=DIVERGING,
        zmin=-1, zmax=1,
        xgap=2, ygap=2,
        hovertemplate="%{y} × %{x}<br>r = %{z:+.2f}<extra></extra>",
        colorbar=dict(title=dict(text="r", side="top"), thickness=10, len=0.8, tickvals=[-1, 0, 1], outlinewidth=0)
    ))
    fig.update_layout(
        annotations=annotations,
        template=THEME_TEMPLATE,
        xaxis=dict(showgrid=False, showline=False),
        yaxis=dict(showgrid=False, autorange="reversed")
    )
    set_title(fig, "Correlation matrix", "Pearson r between numeric columns")
    return fig

def _cluster_order(labels) -> list:
    """Cluster labels look like 'Cluster 2: Title'; order them by number so colours follow the cluster."""
    def num(label):
        try:
            return int(str(label).split()[1].rstrip(':'))
        except (IndexError, ValueError):
            return 0
    return sorted(pd.unique(labels), key=num)

def plot_cluster_scatter(pca_df: pd.DataFrame) -> go.Figure:
    """K-means clusters projected onto two PCA dimensions, with cluster centres marked."""
    order = _cluster_order(pca_df['Cluster'])
    fig = px.scatter(
        pca_df,
        x='PCA1',
        y='PCA2',
        color='Cluster',
        symbol='Cluster',
        category_orders={'Cluster': order},
        hover_data=['Persona'] + [c for c in pca_df.columns if c not in ['PCA1', 'PCA2', 'Cluster', 'Persona']],
        color_discrete_sequence=CLUSTER_PALETTE,
        symbol_sequence=CLUSTER_SYMBOLS,
        template=THEME_TEMPLATE
    )
    fig.update_traces(marker=dict(size=9, opacity=0.85, line=dict(width=1, color="#FFFFFF")))

    centroids = pca_df.groupby('Cluster')[['PCA1', 'PCA2']].mean().reset_index()
    fig.add_trace(go.Scatter(
        x=centroids['PCA1'],
        y=centroids['PCA2'],
        mode='markers',
        marker=dict(size=14, color='#FFFFFF', line=dict(width=2.5, color=INK), symbol='circle'),
        name='Cluster centre',
        hoverinfo='skip'
    ))
    set_title(fig, "Customer segments", "K-means clusters on two PCA dimensions")
    fig.update_layout(xaxis_title="PCA 1", yaxis_title="PCA 2", xaxis_showgrid=True, legend_title_text=None)
    return fig

def plot_outlier_scatter(outlier_df: pd.DataFrame, x_col: str, y_col: str) -> go.Figure:
    """Isolation Forest result: normal points in blue, anomalies in red."""
    fig = px.scatter(
        outlier_df,
        x=x_col,
        y=y_col,
        color='Is_Outlier',
        symbol='Is_Outlier',
        color_discrete_map={'Inlier': PRIMARY, 'Isolated Anomaly': STATUS_CRITICAL},
        symbol_map={'Inlier': 'circle', 'Isolated Anomaly': 'x'},
        template=THEME_TEMPLATE
    )
    fig.update_traces(marker=dict(size=8, opacity=0.85))
    set_title(fig, "Anomalies", f"Isolation Forest · {x_col} vs {y_col}")
    fig.update_layout(xaxis_showgrid=True, legend_title_text=None)
    return fig

def plot_custom_user_chart(df: pd.DataFrame, chart_type: str, x_col: str, y_col: str = None, color_col: str = None, agg_func: str = "Mean", z_col: str = None) -> go.Figure:
    """
    Builds custom user-requested visualizations dynamically.
    Supports: Scatter, Bar (Aggregated), Line, Box, Violin, Histogram, Pie/Donut, 3D Scatter.
    """
    color_param = color_col if color_col and color_col != "None" else None
    y_param = y_col if y_col and y_col != "None" else None
    z_param = z_col if z_col and z_col != "None" else None

    title_str = f"{x_col}" + (f" vs {y_param}" if y_param else "")
    subtitle_str = chart_type + (f" · grouped by {color_param}" if color_param else "")

    if chart_type == "Scatter Plot":
        fig = px.scatter(df, x=x_col, y=y_param, color=color_param, template=THEME_TEMPLATE, color_discrete_sequence=CLUSTER_PALETTE)
        fig.update_traces(marker=dict(size=8, opacity=0.85))

    elif chart_type == "Bar Chart (Aggregated)":
        # Keep the colour column as a group key so it survives aggregation
        group_keys = [x_col] + ([color_param] if color_param and color_param not in (x_col, y_param) else [])
        bar_color = color_param if color_param in group_keys else None
        if y_param and y_param != x_col:
            effective_agg = agg_func
            # Sum/Mean/Median only make sense on numbers; count anything else
            if agg_func != "Count" and not pd.api.types.is_numeric_dtype(df[y_param]):
                effective_agg = "Count"
            grouped = df.groupby(group_keys)[y_param]
            if effective_agg == "Sum":
                agg_df = grouped.sum().reset_index()
            elif effective_agg == "Count":
                agg_df = grouped.count().reset_index()
            elif effective_agg == "Median":
                agg_df = grouped.median().reset_index()
            else:
                agg_df = grouped.mean().reset_index()
            fig = px.bar(agg_df, x=x_col, y=y_param, color=bar_color, template=THEME_TEMPLATE, color_discrete_sequence=CLUSTER_PALETTE)
        else:
            val_counts = df.groupby(group_keys).size().reset_index(name='Count')
            fig = px.bar(val_counts, x=x_col, y='Count', color=bar_color, template=THEME_TEMPLATE, color_discrete_sequence=CLUSTER_PALETTE)

    elif chart_type == "Line Chart":
        fig = px.line(df, x=x_col, y=y_param, color=color_param, template=THEME_TEMPLATE, color_discrete_sequence=CLUSTER_PALETTE)

    elif chart_type == "Box Plot":
        fig = px.box(df, x=x_col, y=y_param, color=color_param, template=THEME_TEMPLATE, color_discrete_sequence=CLUSTER_PALETTE)

    elif chart_type == "Violin Plot":
        fig = px.violin(df, x=x_col, y=y_param, color=color_param, box=True, points="all", template=THEME_TEMPLATE, color_discrete_sequence=CLUSTER_PALETTE)

    elif chart_type == "Histogram":
        fig = px.histogram(df, x=x_col, y=y_param, color=color_param, marginal="rug", template=THEME_TEMPLATE, color_discrete_sequence=CLUSTER_PALETTE)

    elif chart_type == "Pie / Donut Chart":
        if y_param:
            fig = px.pie(df, names=x_col, values=y_param, color=color_param, hole=0.4, template=THEME_TEMPLATE, color_discrete_sequence=CLUSTER_PALETTE)
        else:
            fig = px.pie(df, names=x_col, hole=0.4, template=THEME_TEMPLATE, color_discrete_sequence=CLUSTER_PALETTE)

    elif chart_type == "3D Scatter Plot" and z_param:
        fig = px.scatter_3d(df, x=x_col, y=y_param, z=z_param, color=color_param, template=THEME_TEMPLATE, color_discrete_sequence=CLUSTER_PALETTE)
    else:
        fig = px.scatter(df, x=x_col, y=y_param, color=color_param, template=THEME_TEMPLATE, color_discrete_sequence=CLUSTER_PALETTE)

    return fig

