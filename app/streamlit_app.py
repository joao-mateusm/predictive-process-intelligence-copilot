"""
streamlit_app.py  Predictive Process Intelligence Copilot Dashboard.

A four-tab Streamlit application showcasing Process Mining insights,
Machine Learning results, and an executive summary.

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

#  Ensure the project root is on sys.path 
# This allows `from src.xxx import ...` to work regardless of
# where Streamlit is launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import logging

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import DELAY_THRESHOLD_DAYS
from src.data_loader import load_event_log
from src.feature_engineering import build_case_features, get_feature_columns
from src.insights import generate_executive_summary
from src.model import get_feature_importance, load_metrics, load_model, train_model
from src.process_mining import (
    get_activity_frequencies,
    get_bottleneck_analysis,
    get_case_durations,
    get_process_kpis,
    get_variant_statistics,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

# 
# Page Config
# 

st.set_page_config(
    page_title="Predictive Process Intelligence Copilot",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 
# Custom CSS  Premium Dark Theme
# 

st.markdown("""
<style>
    /*  Import Google Font  */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /*  Global  */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /*  Main background  */
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    }

    /*  Sidebar  */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
        border-right: 1px solid rgba(99, 102, 241, 0.2);
    }

    /*  KPI Metric Cards  */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.1), rgba(139, 92, 246, 0.05));
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 12px;
        padding: 16px 20px;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: rgba(99, 102, 241, 0.5);
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.15);
    }
    div[data-testid="stMetric"] label {
        color: #a5b4fc !important;
        font-weight: 500;
        font-size: 0.85rem;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #e0e7ff !important;
        font-weight: 700;
        font-size: 1.8rem;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricDelta"] {
        color: #818cf8 !important;
    }

    /*  Tab styling  */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(15, 15, 26, 0.5);
        border-radius: 12px;
        padding: 4px;
        border: 1px solid rgba(99, 102, 241, 0.15);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 500;
        color: #94a3b8;
        transition: all 0.3s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #e0e7ff;
        background: rgba(99, 102, 241, 0.1);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
        color: white !important;
        font-weight: 600;
    }

    /*  Headers  */
    h1 {
        background: linear-gradient(135deg, #818cf8, #a78bfa, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    h2, h3 {
        color: #c7d2fe !important;
        font-weight: 600;
    }

    /*  Expander  */
    .streamlit-expanderHeader {
        background: rgba(99, 102, 241, 0.08);
        border-radius: 8px;
        color: #a5b4fc;
        font-weight: 500;
    }

    /*  Dataframe  */
    .stDataFrame {
        border: 1px solid rgba(99, 102, 241, 0.15);
        border-radius: 8px;
    }

    /*  Divider  */
    hr {
        border-color: rgba(99, 102, 241, 0.15);
    }

    /*  Smooth scrollbar  */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0f0f1a; }
    ::-webkit-scrollbar-thumb { background: #4f46e5; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# 
# Plotly Theme
# 

_BASE_PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#c7d2fe"),
    margin=dict(l=40, r=40, t=50, b=40),
    hoverlabel=dict(
        bgcolor="#1e1b4b",
        font_size=13,
        font_family="Inter",
        font_color="#e0e7ff",
        bordercolor="#4f46e5",
    ),
)

_GRID_STYLE = dict(gridcolor="rgba(99,102,241,0.1)", zerolinecolor="rgba(99,102,241,0.1)")


def _plotly_layout(**overrides) -> dict:
    """Build a Plotly layout dict, merging base theme with overrides.

    Properly merges nested dicts like xaxis/yaxis so callers can
    pass e.g. yaxis=dict(autorange='reversed') without conflicting
    with the base grid styling.
    """
    layout = {**_BASE_PLOTLY_LAYOUT}
    base_x = {**_GRID_STYLE}
    base_x.update(overrides.pop("xaxis", {}))
    layout["xaxis"] = base_x
    base_y = {**_GRID_STYLE}
    base_y.update(overrides.pop("yaxis", {}))
    layout["yaxis"] = base_y
    layout.update(overrides)
    return layout


GRADIENT_COLORS = [
    "#818cf8", "#7c3aed", "#6d28d9", "#5b21b6",
    "#4c1d95", "#4338ca", "#3730a3", "#312e81",
]


# 
# Data Loading (cached)
# 


@st.cache_data(show_spinner="Loading event log...")
def _load_data():
    return load_event_log()


@st.cache_data(show_spinner="Building features...")
def _load_features(_df):
    return build_case_features(_df)


@st.cache_data(show_spinner="Computing KPIs...")
def _load_kpis(_df):
    return get_process_kpis(_df, DELAY_THRESHOLD_DAYS)


@st.cache_data(show_spinner="Analyzing bottlenecks...")
def _load_bottlenecks(_df):
    return get_bottleneck_analysis(_df)


@st.cache_data(show_spinner="Analyzing variants...")
def _load_variants(_df):
    return get_variant_statistics(_df)


@st.cache_data(show_spinner="Computing activity frequencies...")
def _load_activity_freq(_df):
    return get_activity_frequencies(_df)


@st.cache_data(show_spinner="Computing case durations...")
def _load_durations(_df):
    return get_case_durations(_df)


@st.cache_resource(show_spinner="Training model...")
def _train_or_load_model(_features_df):
    feat_cols = get_feature_columns(_features_df)
    try:
        model = load_model()
        metrics = load_metrics()
        if metrics.get("feature_columns") != feat_cols:
            raise ValueError("Saved model feature schema is stale.")
    except (FileNotFoundError, ValueError):
        model, metrics = train_model(_features_df)
    fi = get_feature_importance(model, feat_cols)
    return model, metrics, fi


# 
# Sidebar
# 

with st.sidebar:
    st.markdown("## PPI Copilot")
    st.markdown(
        "**Predictive Process Intelligence Copilot** - combining Process Mining, "
        "ML, and AI to analyze business processes."
    )
    st.divider()

    st.markdown("### Configuration")
    st.markdown(f"**Delay threshold:** `{DELAY_THRESHOLD_DAYS}` days")
    st.markdown("**Dataset:** BPI 2020 - Request For Payment")

    st.divider()

    st.markdown("### Tech Stack")
    st.markdown("""
    `Python` | `pandas` | `scikit-learn`
    `pm4py` | `Plotly` | `Streamlit`
    """)

    st.divider()

    if st.button("Clear Cache & Reload", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

    st.divider()
    st.caption("Built as a Data Science portfolio project.")


# 
# Load all data
# 

df = _load_data()
features = _load_features(df)
kpis = _load_kpis(df)
bottlenecks = _load_bottlenecks(df)
variants = _load_variants(df)
activity_freq = _load_activity_freq(df)
durations = _load_durations(df)
model, metrics, fi = _train_or_load_model(features)


# 
# Main Title
# 

st.markdown("# Predictive Process Intelligence Copilot")
st.markdown(
    "*Analyzing the BPI Challenge 2020 - Request For Payment process with "
    "Process Mining, Machine Learning, and AI-driven insights.*"
)

# 
# Tabs
# 

tab1, tab2, tab3, tab4 = st.tabs([
    "Overview",
    "Process Analysis",
    "Delay Prediction",
    "Executive Summary",
])


# 
# TAB 1: Overview
# 

with tab1:
    st.markdown("## Process Overview")
    st.markdown("High-level KPIs and distributions for the Request For Payment process.")

    # KPI Cards  Row 1
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Cases", f"{kpis['total_cases']:,}")
    with col2:
        st.metric("Total Events", f"{kpis['total_events']:,}")
    with col3:
        st.metric("Unique Activities", kpis["unique_activities"])
    with col4:
        st.metric("Observation Period",
                  f"{kpis['date_start'][:4]}{kpis['date_end'][:4]}")

    # KPI Cards  Row 2
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Avg Duration", f"{kpis['avg_duration_days']} days")
    with col2:
        st.metric("Median Duration", f"{kpis['median_duration_days']} days")
    with col3:
        st.metric("Delayed Cases", f"{kpis['delayed_cases']:,}",
                  delta=f"{kpis['delayed_pct']}% of total",
                  delta_color="inverse")
    with col4:
        st.metric("Delay Threshold", f"{DELAY_THRESHOLD_DAYS} days")

    st.markdown("")  # spacing

    # Charts
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### Case Duration Distribution")
        fig_hist = px.histogram(
            durations,
            x="duration_days",
            nbins=60,
            color_discrete_sequence=["#818cf8"],
            labels={"duration_days": "Duration (days)", "count": "Cases"},
        )
        fig_hist.add_vline(
            x=DELAY_THRESHOLD_DAYS, line_dash="dash",
            line_color="#f87171", line_width=2,
            annotation_text=f"Delay threshold ({DELAY_THRESHOLD_DAYS}d)",
            annotation_font_color="#f87171",
        )
        fig_hist.update_layout(**_plotly_layout(), title="")
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
        st.markdown("### Cases Over Time")
        # Monthly case start count
        df_monthly = df.copy()
        df_monthly["month"] = df_monthly["timestamp"].dt.to_period("M").dt.to_timestamp()
        monthly_cases = (
            df_monthly.groupby("month")["case_id"]
            .nunique()
            .reset_index()
        )
        monthly_cases.columns = ["month", "cases"]
        fig_line = px.area(
            monthly_cases, x="month", y="cases",
            color_discrete_sequence=["#818cf8"],
            labels={"month": "Month", "cases": "Unique Cases"},
        )
        fig_line.update_layout(**_plotly_layout(), title="")
        fig_line.update_traces(
            fill="tozeroy",
            fillcolor="rgba(129, 140, 248, 0.15)",
            line=dict(width=2),
        )
        st.plotly_chart(fig_line, use_container_width=True)

    # Delayed vs On-Time pie
    col_left2, col_right2 = st.columns(2)
    with col_left2:
        st.markdown("### Delay Distribution")
        delay_df = pd.DataFrame({
            "Status": ["On Time", "Delayed"],
            "Count": [
                kpis["total_cases"] - kpis["delayed_cases"],
                kpis["delayed_cases"],
            ],
        })
        fig_pie = px.pie(
            delay_df, names="Status", values="Count",
            color_discrete_sequence=["#818cf8", "#f87171"],
            hole=0.55,
        )
        fig_pie.update_layout(**_plotly_layout(), title="",
                              showlegend=True, legend=dict(
                                  orientation="h", yanchor="bottom",
                                  y=-0.2, xanchor="center", x=0.5))
        fig_pie.update_traces(
            textinfo="percent+label",
            textfont_size=13,
            marker=dict(line=dict(color="#0f0f1a", width=2)),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right2:
        st.markdown("### Top 10 Activities")
        fig_act = px.bar(
            activity_freq.head(10),
            y="activity", x="count",
            orientation="h",
            color="count",
            color_continuous_scale=["#312e81", "#818cf8", "#c084fc"],
            labels={"activity": "", "count": "Occurrences"},
        )
        fig_act.update_layout(**_plotly_layout(yaxis=dict(autorange="reversed")),
                              title="",
                              coloraxis_showscale=False)
        st.plotly_chart(fig_act, use_container_width=True)


# 
# TAB 2: Process Analysis
# 

with tab2:
    st.markdown("## Process Analysis")
    st.markdown("Bottleneck identification and process variant analysis.")

    # Bottleneck chart
    st.markdown("### Top Bottlenecks (Slowest Transitions)")
    bn_display = bottlenecks.copy()
    bn_display["transition"] = (
        bn_display["source"].str[:35] + " -> " + bn_display["target"].str[:35]
    )
    bn_display["median_wait_days"] = (bn_display["median_wait_hours"] / 24).round(1)

    fig_bn = px.bar(
        bn_display.head(10),
        y="transition",
        x="median_wait_hours",
        orientation="h",
        color="median_wait_hours",
        color_continuous_scale=["#4338ca", "#818cf8", "#f87171"],
        labels={"transition": "", "median_wait_hours": "Median Wait (hours)"},
        hover_data={"count": True, "mean_wait_hours": ":.1f",
                    "median_wait_days": True},
    )
    fig_bn.update_layout(
        **_plotly_layout(yaxis=dict(autorange="reversed")),
        title="",
        height=450,
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig_bn, use_container_width=True)

    # High-impact bottlenecks (volume  wait)
    col_bn1, col_bn2 = st.columns(2)

    with col_bn1:
        st.markdown("### Bottleneck Impact Matrix")
        st.markdown(
            "*Bubble size = occurrences. Top-right corner = highest impact.*"
        )
        fig_scatter = px.scatter(
            bottlenecks,
            x="count",
            y="median_wait_hours",
            size="count",
            color="median_wait_hours",
            color_continuous_scale=["#4338ca", "#818cf8", "#f87171"],
            hover_data={"source": True, "target": True},
            labels={
                "count": "Occurrences",
                "median_wait_hours": "Median Wait (hours)",
            },
        )
        fig_scatter.update_layout(**_plotly_layout(), title="",
                                   coloraxis_showscale=False)
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col_bn2:
        st.markdown("### Top Process Variants")
        st.markdown(
            "*A variant is a unique end-to-end activity sequence.*"
        )
        # Shorten variant names for display
        variants_display = variants.copy()
        variants_display["variant_short"] = variants_display["variant"].apply(
            lambda v: "  ".join(
                [a.split(" ")[-1] if "by" in a.lower() else a[:20]
                 for a in v.split(" -> ")]
            )[:80] + "..."
        )

        fig_var = px.bar(
            variants_display,
            y="variant_short",
            x="case_count",
            orientation="h",
            color="percentage",
            color_continuous_scale=["#312e81", "#818cf8", "#c084fc"],
            labels={"variant_short": "", "case_count": "Cases",
                    "percentage": "% of Total"},
        )
        fig_var.update_layout(**_plotly_layout(yaxis=dict(autorange="reversed")),
                              title="",
                              coloraxis_showscale=False)
        st.plotly_chart(fig_var, use_container_width=True)

    # Detailed bottleneck table
    with st.expander("Full Bottleneck Data Table"):
        st.dataframe(
            bottlenecks.style.format({
                "median_wait_hours": "{:.1f}",
                "mean_wait_hours": "{:.1f}",
                "count": "{:,}",
            }),
            use_container_width=True,
            hide_index=True,
        )


# 
# TAB 3: Delay Prediction
# 

with tab3:
    st.markdown("## Delay Prediction Model")
    st.markdown(
        "Random Forest classifier predicting whether a case will exceed "
        f"**{DELAY_THRESHOLD_DAYS} days** duration."
    )

    # Model metric cards
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    with col2:
        st.metric("Precision", f"{metrics['precision']:.1%}")
    with col3:
        st.metric("Recall", f"{metrics['recall']:.1%}")
    with col4:
        st.metric("F1 Score", f"{metrics['f1']:.1%}")
    with col5:
        roc_auc = metrics.get("roc_auc")
        st.metric("ROC AUC", "N/A" if roc_auc is None else f"{roc_auc:.1%}")

    validation = metrics.get("validation_strategy", "unknown").replace("_", " ").title()
    if metrics.get("train_start") and metrics.get("test_start"):
        st.caption(
            f"Validation: {validation}. Train period: {metrics['train_start']} to "
            f"{metrics['train_end']}. Test period: {metrics['test_start']} to "
            f"{metrics['test_end']}."
        )
    else:
        st.caption(f"Validation: {validation}.")

    st.markdown("")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### Feature Importance")
        st.markdown("*What the model learned - top predictors of delay.*")
        fi_top = fi.head(10).copy()
        fi_top["pct"] = (fi_top["importance"] * 100).round(1)

        fig_fi = px.bar(
            fi_top,
            y="feature",
            x="pct",
            orientation="h",
            color="pct",
            color_continuous_scale=["#312e81", "#818cf8", "#c084fc"],
            labels={"feature": "", "pct": "Importance (%)"},
            text="pct",
        )
        fig_fi.update_layout(**_plotly_layout(yaxis=dict(autorange="reversed")),
                             title="",
                             coloraxis_showscale=False)
        fig_fi.update_traces(
            texttemplate="%{text:.1f}%", textposition="outside",
            textfont_size=12, textfont_color="#a5b4fc",
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    with col_right:
        st.markdown("### Confusion Matrix")
        st.markdown("*How well the model classifies test cases.*")
        cm = np.array(metrics["confusion_matrix"])
        labels = ["On Time", "Delayed"]

        fig_cm = go.Figure(data=go.Heatmap(
            z=cm,
            x=[f"Predicted<br>{l}" for l in labels],
            y=[f"Actual<br>{l}" for l in labels],
            text=cm,
            texttemplate="%{text:,}",
            textfont=dict(size=18, color="white"),
            colorscale=[[0, "#1e1b4b"], [0.5, "#4338ca"], [1, "#818cf8"]],
            showscale=False,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        ))
        fig_cm.update_layout(
            **_plotly_layout(
                xaxis=dict(side="bottom", gridcolor="rgba(0,0,0,0)"),
                yaxis=dict(autorange="reversed", gridcolor="rgba(0,0,0,0)"),
            ),
            title="",
            height=400,
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    # Interpretation
    st.markdown("### Model Interpretation")
    cm_list = metrics["confusion_matrix"]
    tn, fp, fn, tp = cm_list[0][0], cm_list[0][1], cm_list[1][0], cm_list[1][1]

    col_i1, col_i2, col_i3 = st.columns(3)
    with col_i1:
        st.markdown(
            f"""
            **Correctly Identified**
            - **{tn:,}** on-time cases (True Negatives)
            - **{tp:,}** delayed cases (True Positives)
            """
        )
    with col_i2:
        st.markdown(
            f"""
            **Errors**
            - **{fp:,}** false alarms (False Positives)
            - **{fn:,}** missed delays (False Negatives)
            """
        )
    with col_i3:
        st.markdown(
            """
            **Key Insight**

            Wait-time features dominate predictions.
            Delays are driven by **idle time between
            activities**, not process complexity.
            """
        )

    with st.expander("Full Classification Report"):
        st.code(metrics["classification_report"], language=None)


# 
# TAB 4: Executive Summary
# 

with tab4:
    st.markdown("## Executive Summary")
    st.markdown("*Auto-generated report combining all analysis results.*")
    st.divider()

    summary = generate_executive_summary(
        kpis=kpis,
        bottlenecks=bottlenecks,
        model_metrics=metrics,
        feature_importance=fi,
        variant_stats=variants,
    )

    st.markdown(summary)
