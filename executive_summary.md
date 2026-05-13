# Predictive Process Intelligence Copilot
## Executive Summary Report

**Generated on:** May 12, 2026 at 21:16

---

> This report presents the results of an end-to-end analysis of the
> **BPI Challenge 2020  Request For Payment** event log, combining
> Process Mining, Machine Learning, and data-driven insights to
> identify inefficiencies, predict delays, and recommend improvements.

## 1. Methodology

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
splitting only when temporal validation is not possible.

## 2. Dataset Overview

The **BPI Challenge 2020** dataset comes from the travel reimbursement
process at **Eindhoven University of Technology (TU/e)**. The "Request
For Payment" sub-log captures the lifecycle of payment requests  from
initial employee submission through multi-level approvals to final
payment handling.

| Metric | Value |
|:---|:---|
| **Total Cases** | 6,886 |
| **Total Events** | 36,796 |
| **Unique Activities** | 19 |
| **Unique Resources** | 2 |
| **Observation Period** | 2017-01-09 to 2019-08-08 |
| **Average Case Duration** | 12.0 days |
| **Median Case Duration** | 8.2 days |
| **Delayed Cases (>30d)** | 373 (5.4%) |

> **Note:** The gap between mean (12.0d) and median
> (8.2d) duration indicates a **right-skewed
> distribution**  most cases complete quickly, but a long tail of slow
> cases pulls the average up.

## 3. Process Analysis

### 3.1 Bottleneck Analysis

A **bottleneck** is a transition between two activities where cases
experience significant waiting time. Identifying bottlenecks is critical
because they directly impact end-to-end process duration and customer
satisfaction.

The table below shows the **top 5 slowest transitions** by median
waiting time:

| Source Activity | Target Activity | Median Wait | Occurrences |
|:---|:---|:---|:---|
| Request For Payment SUBMITTED by EMPLOYEE | Request For Payment FOR_APPROVAL by ADMINISTRATION | 49.8 days (1194h) | 1 |
| Request For Payment FINAL_APPROVED by SUPERVISOR | Payment Handled | 27.3 days (655h) | 6 |
| Payment Handled | Request Payment | 12.8 days (308h) | 2 |
| Request For Payment FINAL_APPROVED by BUDGET OWNER | Payment Handled | 8.9 days (213h) | 1 |
| Request For Payment APPROVED by BUDGET OWNER | Request For Payment REJECTED by SUPERVISOR | 5.9 days (142h) | 38 |

> **Interpretation:** High-frequency bottlenecks (many occurrences) are
> more impactful than rare ones. A transition with a long wait time *and*
> high volume represents a systemic issue, not an outlier.

### 3.2 Process Variants

A **process variant** is a unique sequence of activities that a case follows
from start to finish. The number and distribution of variants reveals how
standardized (or chaotic) a process is.

- **Total variants discovered:** 89 unique paths
- **Most common variant:** covers **43.7%** of all cases
- **Top 3 variants** account for **77.8%** of all cases

A high concentration in a few variants (as seen here) indicates that the
process is **largely standardized**, with a minority of cases following
exceptional paths  typically those involving rejections or rework.

## 4. Delay Prediction Model

### 4.1 Approach

We trained a **Random Forest Classifier** (200 trees, max depth 12) to
predict whether a case will be delayed (duration exceeding the defined
threshold). Key design choices:

- **Balanced class weights** - compensates for the class imbalance by
  assigning higher penalty to misclassifying delayed cases.
- **Validation design** - **Temporal holdout** - trains on cases started from 2017-01-09 to 2018-10-19 and tests on cases started from 2018-10-19 to 2018-12-29.
- **No target leakage** - `case_duration_days` was deliberately excluded from
  features because it directly determines the target variable. The model
  predicts delay using process behavior patterns rather than the label itself.
- **Operational caveat** - some wait-time features are currently computed from
  the full case history. A real early-warning model should use prefix-based
  snapshots available at prediction time.

### 4.2 Model Performance

| Metric | Value | Meaning |
|:---|:---|:---|
| **Accuracy** | 99.1% | Overall correct predictions |
| **Precision** | 92.0% | Of predicted delays, how many were real |
| **Recall** | 93.1% | Of actual delays, how many were caught |
| **F1 Score** | 92.6% | Harmonic mean of Precision and Recall |
| **ROC AUC** | 99.8% | Ability to rank delayed cases higher |

**Confusion Matrix:**

|  | Predicted On Time | Predicted Delayed |
|:---|:---|:---|
| **Actually On Time** | 1,284 (TN) | 7 (FP) |
| **Actually Delayed** | 6 (FN) | 81 (TP) |

> **Reading the confusion matrix:**
> - **TN (1,284)**  Correctly identified on-time cases.
> - **TP (81)**  Correctly caught delayed cases.
> - **FP (7)**  False alarms (predicted delay, but case was on time).
> - **FN (6)**  Missed delays (predicted on time, but case was actually delayed).

### 4.3 Feature Importance

Feature importance tells us *what the model learned*  which case
characteristics are the strongest predictors of delay:

| Feature | Importance | |
|:---|:---|:---|
| max_wait_hours | 39.2% | ################### |
| avg_wait_hours | 25.3% | ############ |
| std_wait_hours | 25.0% | ############ |
| num_events | 3.8% | # |
| num_unique_activities | 2.4% | # |

> **Key insight:** Wait-time features dominate the model. This confirms
> that **delays are driven by idle time between activities** (e.g., pending
> approvals, handoff queues), not by the volume or complexity of activities
> themselves.

## 5. Key Findings

1. **Process efficiency is generally good** - the median case duration of
   **8.2 days** shows that most requests move
   through the pipeline efficiently. Only **5.4%** of
   cases exceed the delay threshold.

2. **Bottlenecks concentrate in approval and payment steps** - The most critical bottleneck is the transition from **"Request For Payment SUBMITTED by EMPLOYEE"** to **"Request For Payment FOR_APPROVAL by ADMINISTRATION"** with a median wait of **1194 hours** (49.8 days).

3. **Wait time is the dominant delay signal** - The strongest delay predictor is **max_wait_hours** (importance: 39.2%), confirming that prolonged waiting between activities is the primary driver of delays.

4. **The process is largely standardized** - a small number of variants
   cover the majority of cases, suggesting that the defined process is
   generally followed. Delays are not caused by chaotic routing but by
   slow handoffs within the standard path.

5. **The baseline classifier is strong, but not yet a real-time monitor** - with an F1 score of
   **92.6%** and near-perfect
   AUC (99.8%), the model separates delayed from on-time cases well.
   The next step is prefix-based predictive monitoring for true early warning.

## 6. Recommendations

Based on the analysis, we recommend the following actions:

### 6.1 Short-term (Quick Wins)

| # | Action | Rationale |
|:---|:---|:---|
| 1 | **Set up SLA alerts** on the top 3 bottleneck transitions | Proactive notification when a case exceeds the median wait time at a known bottleneck |
| 2 | **Deploy the delay prediction model** as an early-warning system | The model can flag at-risk cases early, enabling intervention before delays materialize |
| 3 | **Review the approval handoff process** for the highest-volume bottleneck: **"Request Payment" -> "Payment Handled"** (6,300 occurrences, median wait 78h) | This single transition affects the most cases and offers the highest ROI for improvement |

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
| 9 | **Expand predictive capabilities** to forecast case duration (regression) and resource needs | Move from binary classification to richer predictive intelligence |

## 7. Technical Decisions & Rationale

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
requirements.

---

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
Copilot analysis pipeline.*