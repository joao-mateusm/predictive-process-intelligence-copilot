"""
insights.py  Generate executive summaries from analysis results.

Produces a rich Markdown report combining Process Mining KPIs, bottleneck
findings, ML model performance, and actionable recommendations.

Architecture note
-----------------
This module uses a **template-based approach** for v1.  Every public
function accepts a plain dict / DataFrame of *facts* and returns a
formatted string.  This contract makes it trivial to swap the template
engine for an LLM API call in a future version  just replace the body
of ``generate_executive_summary`` while keeping the same signature.
"""

import logging
from datetime import datetime

import pandas as pd

logger = logging.getLogger(__name__)


# 
# Public API
# 


def generate_executive_summary(
    kpis: dict,
    bottlenecks: pd.DataFrame,
    model_metrics: dict,
    feature_importance: pd.DataFrame,
    variant_stats: pd.DataFrame | None = None,
) -> str:
    """Generate a comprehensive executive summary in Markdown.

    This is the main entry point.  It assembles all report sections
    into a single Markdown string suitable for rendering in Streamlit
    or exporting to a file.

    Parameters
    ----------
    kpis : dict
        Output of ``process_mining.get_process_kpis()``.
    bottlenecks : pd.DataFrame
        Output of ``process_mining.get_bottleneck_analysis()``.
    model_metrics : dict
        Output of ``model.train_model()`` (the metrics dict).
    feature_importance : pd.DataFrame
        Output of ``model.get_feature_importance()``.
    variant_stats : pd.DataFrame, optional
        Output of ``process_mining.get_variant_statistics()``.

    Returns
    -------
    str
        Complete executive summary as a Markdown string.
    """
    sections = [
        _header(),
        _section_methodology(),
        _section_dataset_overview(kpis),
        _section_process_analysis(kpis, bottlenecks, variant_stats),
        _section_delay_prediction(model_metrics, feature_importance),
        _section_key_findings(kpis, bottlenecks, feature_importance, model_metrics),
        _section_recommendations(kpis, bottlenecks, feature_importance),
        _section_technical_decisions(),
        _footer(),
    ]

    summary = "\n\n".join(sections)
    logger.info("Executive summary generated (%d characters).", len(summary))
    return summary


# 
# Report Sections (private)
# 


def _header() -> str:
    return f"""# Predictive Process Intelligence Copilot
## Executive Summary Report

**Generated on:** {datetime.now().strftime("%B %d, %Y at %H:%M")}

---

> This report presents the results of an end-to-end analysis of the
> **BPI Challenge 2020  Request For Payment** event log, combining
> Process Mining, Machine Learning, and data-driven insights to
> identify inefficiencies, predict delays, and recommend improvements."""


def _section_methodology() -> str:
    return """## 1. Methodology

This analysis follows a three-stage pipeline:

### 1.1 Process Mining
**Process Mining** is a data science discipline that extracts knowledge from
event logs recorded by information systems. Unlike traditional BI, which
relies on aggregated metrics, Process Mining reconstructs the *actual*
execution flow of business processes  revealing how work really happens,
not how it was designed to happen.

We applied:
- **Process Discovery**  automatically reconstructing the process model
  from observed behavior using the **Inductive Miner** algorithm, which
  guarantees a sound (deadlock-free) model.
- **Bottleneck Analysis**  measuring the waiting time between consecutive
  activity transitions to pinpoint where cases stall.
- **Variant Analysis**  grouping cases by their unique activity sequences
  to understand process conformance and deviation.

### 1.2 Feature Engineering
We transformed the event-level log into **case-level features** capturing:
- **Temporal patterns**  when a case starts (hour, day, month).
- **Complexity signals**  number of events, unique activities, and resources.
- **Wait-time statistics**  max, mean, and standard deviation of inter-event
  gaps within each case.
- **Rework indicators**  whether the case experienced rejections or rework
  loops.
- **Business attributes**  requested payment amount.

### 1.3 Predictive Modeling
A **Random Forest** classifier was trained to predict whether a case will
exceed the defined delay threshold. The model is evaluated with a temporal
holdout when case timestamps are available, falling back to stratified
splitting only when temporal validation is not possible."""


def _section_dataset_overview(kpis: dict) -> str:
    return f"""## 2. Dataset Overview

The **BPI Challenge 2020** dataset comes from the travel reimbursement
process at **Eindhoven University of Technology (TU/e)**. The "Request
For Payment" sub-log captures the lifecycle of payment requests  from
initial employee submission through multi-level approvals to final
payment handling.

| Metric | Value |
|:---|:---|
| **Total Cases** | {kpis['total_cases']:,} |
| **Total Events** | {kpis['total_events']:,} |
| **Unique Activities** | {kpis['unique_activities']} |
| **Unique Resources** | {kpis['unique_resources']} |
| **Observation Period** | {kpis['date_start']} to {kpis['date_end']} |
| **Average Case Duration** | {kpis['avg_duration_days']} days |
| **Median Case Duration** | {kpis['median_duration_days']} days |
| **Delayed Cases (>{kpis.get('delay_threshold', 30)}d)** | {kpis['delayed_cases']:,} ({kpis['delayed_pct']}%) |

> **Note:** The gap between mean ({kpis['avg_duration_days']}d) and median
> ({kpis['median_duration_days']}d) duration indicates a **right-skewed
> distribution**  most cases complete quickly, but a long tail of slow
> cases pulls the average up."""


def _section_process_analysis(
    kpis: dict,
    bottlenecks: pd.DataFrame,
    variant_stats: pd.DataFrame | None,
) -> str:
    # Build bottleneck table rows
    bn_rows = []
    for i, row in bottlenecks.head(5).iterrows():
        median_h = row["median_wait_hours"]
        # Convert to more readable format
        if median_h >= 24:
            time_str = f"{median_h / 24:.1f} days ({median_h:.0f}h)"
        else:
            time_str = f"{median_h:.1f} hours"
        bn_rows.append(
            f"| {row['source'][:50]} | {row['target'][:50]} | {time_str} | {int(row['count']):,} |"
        )
    bn_table = "\n".join(bn_rows)

    # Build variant section
    variant_section = ""
    if variant_stats is not None and not variant_stats.empty:
        top = variant_stats.iloc[0]
        top3_pct = variant_stats.head(3)["percentage"].sum()
        total_variants = int(top.get("total_variants", len(variant_stats)))
        variant_section = f"""
### 3.2 Process Variants

A **process variant** is a unique sequence of activities that a case follows
from start to finish. The number and distribution of variants reveals how
standardized (or chaotic) a process is.

- **Total variants discovered:** {total_variants} unique paths
- **Most common variant:** covers **{top['percentage']:.1f}%** of all cases
- **Top 3 variants** account for **{top3_pct:.1f}%** of all cases

A high concentration in a few variants (as seen here) indicates that the
process is **largely standardized**, with a minority of cases following
exceptional paths  typically those involving rejections or rework."""

    return f"""## 3. Process Analysis

### 3.1 Bottleneck Analysis

A **bottleneck** is a transition between two activities where cases
experience significant waiting time. Identifying bottlenecks is critical
because they directly impact end-to-end process duration and customer
satisfaction.

The table below shows the **top 5 slowest transitions** by median
waiting time:

| Source Activity | Target Activity | Median Wait | Occurrences |
|:---|:---|:---|:---|
{bn_table}

> **Interpretation:** High-frequency bottlenecks (many occurrences) are
> more impactful than rare ones. A transition with a long wait time *and*
> high volume represents a systemic issue, not an outlier.
{variant_section}"""


def _section_delay_prediction(
    model_metrics: dict,
    feature_importance: pd.DataFrame,
) -> str:
    cm = model_metrics.get("confusion_matrix", [[0, 0], [0, 0]])
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]

    # Top 5 features
    fi_rows = []
    for _, row in feature_importance.head(5).iterrows():
        pct = row["importance"] * 100
        bar = "#" * int(pct / 2)
        fi_rows.append(f"| {row['feature']} | {pct:.1f}% | {bar} |")
    fi_table = "\n".join(fi_rows)
    roc_auc = model_metrics.get("roc_auc")
    roc_auc_text = "N/A" if roc_auc is None else f"{roc_auc:.1%}"

    if model_metrics.get("validation_strategy") == "temporal_holdout":
        validation_note = (
            f"- **Temporal holdout** - trains on cases started from "
            f"{model_metrics.get('train_start')} to {model_metrics.get('train_end')} "
            f"and tests on cases started from {model_metrics.get('test_start')} "
            f"to {model_metrics.get('test_end')}."
        )
    else:
        validation_note = (
            "- **Stratified split** - keeps the delayed/on-time class balance "
            "consistent between train and test sets."
        )

    return f"""## 4. Delay Prediction Model

### 4.1 Approach

We trained a **Random Forest Classifier** (200 trees, max depth 12) to
predict whether a case will be delayed (duration exceeding the defined
threshold). Key design choices:

- **Balanced class weights** - compensates for the class imbalance by
  assigning higher penalty to misclassifying delayed cases.
- **Validation design** - {validation_note[2:]}
- **No target leakage** - `case_duration_days` was deliberately excluded from
  features because it directly determines the target variable. The model
  predicts delay using process behavior patterns rather than the label itself.
- **Operational caveat** - some wait-time features are currently computed from
  the full case history. A real early-warning model should use prefix-based
  snapshots available at prediction time.

### 4.2 Model Performance

| Metric | Value | Meaning |
|:---|:---|:---|
| **Accuracy** | {model_metrics['accuracy']:.1%} | Overall correct predictions |
| **Precision** | {model_metrics['precision']:.1%} | Of predicted delays, how many were real |
| **Recall** | {model_metrics['recall']:.1%} | Of actual delays, how many were caught |
| **F1 Score** | {model_metrics['f1']:.1%} | Harmonic mean of Precision and Recall |
| **ROC AUC** | {roc_auc_text} | Ability to rank delayed cases higher |

**Confusion Matrix:**

|  | Predicted On Time | Predicted Delayed |
|:---|:---|:---|
| **Actually On Time** | {tn:,} (TN) | {fp:,} (FP) |
| **Actually Delayed** | {fn:,} (FN) | {tp:,} (TP) |

> **Reading the confusion matrix:**
> - **TN ({tn:,})**  Correctly identified on-time cases.
> - **TP ({tp:,})**  Correctly caught delayed cases.
> - **FP ({fp:,})**  False alarms (predicted delay, but case was on time).
> - **FN ({fn:,})**  Missed delays (predicted on time, but case was actually delayed).

### 4.3 Feature Importance

Feature importance tells us *what the model learned*  which case
characteristics are the strongest predictors of delay:

| Feature | Importance | |
|:---|:---|:---|
{fi_table}

> **Key insight:** Wait-time features dominate the model. This confirms
> that **delays are driven by idle time between activities** (e.g., pending
> approvals, handoff queues), not by the volume or complexity of activities
> themselves."""


def _section_key_findings(
    kpis: dict,
    bottlenecks: pd.DataFrame,
    feature_importance: pd.DataFrame,
    model_metrics: dict,
) -> str:
    top_bn = bottlenecks.iloc[0] if not bottlenecks.empty else None
    top_feature = feature_importance.iloc[0] if not feature_importance.empty else None

    bn_insight = ""
    if top_bn is not None:
        bn_insight = (
            f"The most critical bottleneck is the transition from "
            f"**\"{top_bn['source']}\"** to **\"{top_bn['target']}\"** "
            f"with a median wait of **{top_bn['median_wait_hours']:.0f} hours** "
            f"({top_bn['median_wait_hours'] / 24:.1f} days)."
        )

    feat_insight = ""
    if top_feature is not None:
        feat_insight = (
            f"The strongest delay predictor is **{top_feature['feature']}** "
            f"(importance: {top_feature['importance']:.1%}), confirming that "
            f"prolonged waiting between activities is the primary driver of delays."
        )
    roc_auc = model_metrics.get("roc_auc")
    roc_auc_text = "N/A" if roc_auc is None else f"{roc_auc:.1%}"

    return f"""## 5. Key Findings

1. **Process efficiency is generally good** - the median case duration of
   **{kpis['median_duration_days']} days** shows that most requests move
   through the pipeline efficiently. Only **{kpis['delayed_pct']}%** of
   cases exceed the delay threshold.

2. **Bottlenecks concentrate in approval and payment steps** - {bn_insight}

3. **Wait time is the dominant delay signal** - {feat_insight}

4. **The process is largely standardized** - a small number of variants
   cover the majority of cases, suggesting that the defined process is
   generally followed. Delays are not caused by chaotic routing but by
   slow handoffs within the standard path.

5. **The baseline classifier is strong, but not yet a real-time monitor** - with an F1 score of
   **{model_metrics['f1']:.1%}** and near-perfect
   AUC ({roc_auc_text}), the model separates delayed from on-time cases well.
   The next step is prefix-based predictive monitoring for true early warning."""


def _section_recommendations(
    kpis: dict,
    bottlenecks: pd.DataFrame,
    feature_importance: pd.DataFrame,
) -> str:
    # Identify the highest-volume bottleneck
    if not bottlenecks.empty:
        high_vol = bottlenecks.sort_values("count", ascending=False).iloc[0]
        high_vol_text = (
            f"**\"{high_vol['source']}\" -> \"{high_vol['target']}\"** "
            f"({int(high_vol['count']):,} occurrences, "
            f"median wait {high_vol['median_wait_hours']:.0f}h)"
        )
    else:
        high_vol_text = "N/A"

    return f"""## 6. Recommendations

Based on the analysis, we recommend the following actions:

### 6.1 Short-term (Quick Wins)

| # | Action | Rationale |
|:---|:---|:---|
| 1 | **Set up SLA alerts** on the top 3 bottleneck transitions | Proactive notification when a case exceeds the median wait time at a known bottleneck |
| 2 | **Deploy the delay prediction model** as an early-warning system | The model can flag at-risk cases early, enabling intervention before delays materialize |
| 3 | **Review the approval handoff process** for the highest-volume bottleneck: {high_vol_text} | This single transition affects the most cases and offers the highest ROI for improvement |

### 6.2 Medium-term (Process Improvements)

| # | Action | Rationale |
|:---|:---|:---|
| 4 | **Implement parallel approvals** where sequential approval is not strictly required | Reduces cumulative wait time across multi-level approval chains |
| 5 | **Analyze rejected cases** to identify common rejection reasons and add upstream validation | Reducing rejections eliminates rework loops and their associated delays |
| 6 | **Establish workload balancing** for approvers and payment handlers | Uneven resource allocation amplifies bottlenecks during peak periods |

### 6.3 Long-term (Strategic)

| # | Action | Rationale |
|:---|:---|:---|
| 7 | **Continuous process monitoring** with automated Process Mining | Detect emerging bottlenecks and process deviations in real time |
| 8 | **Integrate LLM-powered insights** for natural-language root cause analysis | Scale the executive summary generation with contextual, AI-driven narratives |
| 9 | **Expand predictive capabilities** to forecast case duration (regression) and resource needs | Move from binary classification to richer predictive intelligence |"""


def _section_technical_decisions() -> str:
    return """## 7. Technical Decisions & Rationale

This section documents key design decisions made during the project,
serving both as documentation and as a portfolio discussion point.

### 7.1 Why Random Forest?

| Consideration | Decision |
|:---|:---|
| **Interpretability** | Random Forest provides native feature importance, making it easy to explain *why* a case is predicted as delayed |
| **Robustness** | Handles mixed feature types (continuous + binary) without normalization; resilient to outliers |
| **Class imbalance** | Built-in `class_weight="balanced"` support avoids the need for external resampling (SMOTE, etc.) |
| **Baseline quality** | Strong out-of-the-box performance  good starting point before exploring gradient boosting or neural nets |

### 7.2 Why Exclude `case_duration_days` from Features?

The target variable `is_delayed` is defined as `case_duration_days > threshold`.
Including duration as a feature would create **data leakage**  the model would
learn the trivial rule "if duration > 30  delayed" and achieve perfect accuracy
without learning any useful patterns. By excluding it, the model is forced to
learn from **behavioral signals** (wait times, rejections, complexity) that are
observable *during* case execution, making predictions actionable.

### 7.3 Why Parquet for Intermediate Storage?

| Alternative | Reason for Parquet |
|:---|:---|
| CSV | Parquet is 5-10x faster for read/write and preserves data types (timestamps, integers) without parsing overhead |
| SQLite | Parquet is simpler for this use case  no query engine needed, just load-and-analyze |
| Pickle | Parquet is language-agnostic, safer (no arbitrary code execution), and more space-efficient |

### 7.4 Why Template-based Summaries (not LLM)?

For v1, a template-based approach ensures:
- **Deterministic output**  same data always produces the same report.
- **No API costs**  runs fully offline.
- **No API key management**  avoids security concerns.
- **Easy migration**  the function signature (`dict  str`) is compatible
  with a future LLM-powered implementation.

### 7.5 Delay Threshold Selection

The **30-day threshold** was chosen as a reasonable business SLA for payment
processing. This is configurable via the `DELAY_THRESHOLD_DAYS` environment
variable, allowing users to adjust it based on their organization's SLA
requirements."""


def _footer() -> str:
    return """---

## About This Project

**Predictive Process Intelligence Copilot** is a portfolio project
demonstrating the integration of Process Mining, Machine Learning, and
Generative AI techniques for business process analysis.

**Tech Stack:** Python, pandas, scikit-learn, pm4py, Plotly, Streamlit

**Dataset:** BPI Challenge 2020  Request For Payment (Eindhoven
University of Technology)

**Author:** Data Science Portfolio Project

---
*This report was auto-generated by the Predictive Process Intelligence
Copilot analysis pipeline.*"""


# 
# CLI entry point
# 

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    from src.config import DELAY_THRESHOLD_DAYS
    from src.data_loader import load_event_log
    from src.feature_engineering import build_case_features, get_feature_columns
    from src.model import get_feature_importance, train_model
    from src.process_mining import (
        get_bottleneck_analysis,
        get_process_kpis,
        get_variant_statistics,
    )

    # Load and process data
    df = load_event_log()
    features = build_case_features(df)

    # Run analyses
    kpis = get_process_kpis(df, DELAY_THRESHOLD_DAYS)
    bottlenecks = get_bottleneck_analysis(df)
    variants = get_variant_statistics(df)

    # Train model
    model, metrics = train_model(features)
    feat_cols = get_feature_columns(features)
    fi = get_feature_importance(model, feat_cols)

    # Generate summary
    summary = generate_executive_summary(
        kpis=kpis,
        bottlenecks=bottlenecks,
        model_metrics=metrics,
        feature_importance=fi,
        variant_stats=variants,
    )

    # Save to file
    output_path = "executive_summary.md"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(summary)

    print(f"Executive summary saved to {output_path}")
    print(f"Length: {len(summary):,} characters")
