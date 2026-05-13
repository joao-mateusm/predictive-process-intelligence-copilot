# Predictive Process Intelligence Copilot

Portfolio project combining Process Mining and Machine Learning to analyze the
BPI Challenge 2020 Request For Payment event log, identify process
bottlenecks, and estimate delay risk.

## Why This Project Exists

Many operational processes look healthy in aggregate dashboards while still
containing hidden handoff delays, rework loops, and exceptional variants. This
project demonstrates how event-log data can be transformed into:

- Process KPIs and bottleneck diagnostics.
- Variant analysis for understanding process standardization.
- Case-level features for delay prediction.
- An executive dashboard for communicating findings to business stakeholders.

## Dataset

The project uses the BPI Challenge 2020 Request For Payment event log from the
travel reimbursement process at Eindhoven University of Technology.

Current processed dataset:

- 6,886 cases
- 36,796 events
- 19 unique activities
- Observation period from 2017-01-09 to 2019-08-08
- Delay threshold configurable through `DELAY_THRESHOLD_DAYS`

## Project Structure

```text
app/
  streamlit_app.py          Streamlit dashboard
src/
  config.py                 Paths and project settings
  data_loader.py            XES loading and Parquet preprocessing
  feature_engineering.py    Case-level feature generation
  process_mining.py         KPIs, bottlenecks, variants, discovery helpers
  model.py                  Training, validation, persistence, prediction
  insights.py               Markdown executive summary generator
data/
  raw/                      Raw XES log
  processed/                Cached Parquet artifacts
models/                     Saved model and metrics
```

## How To Run

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Build the processed data and train the model:

```bash
python -m src.data_loader
python -m src.feature_engineering
python -m src.model
```

Launch the dashboard:

```bash
streamlit run app/streamlit_app.py
```

## Current Capabilities

- Loads and standardizes a XES event log with `pm4py`.
- Caches processed data in Parquet for faster iteration.
- Computes duration, activity, resource, rework, wait-time, and business
  attribute features.
- Preserves single-event cases during feature generation.
- Evaluates the classifier with a temporal holdout when case start timestamps
  are available.
- Persists both the trained model and the metrics used by the dashboard.
- Generates a deterministic executive summary in Markdown.

## Modeling Note

The current model is useful as an analytical baseline for identifying what
signals correlate with delayed cases. Some wait-time features are computed from
the full case history, so the model should not yet be presented as a true
real-time early-warning system.

The next modeling step is to create prefix-based snapshots, for example:

- After the first event.
- After submission.
- After the first approval.
- After each handoff.

That would allow the project to answer a more operational question: "Given what
we know right now, how likely is this case to breach SLA?"

## Portfolio Roadmap

- Add prefix-based predictive monitoring.
- Add conformance checking metrics such as fitness and precision.
- Visualize directly-follows graphs or Petri nets in the dashboard.
- Add tests for preprocessing, features, KPIs, and model validation.
- Add CI for linting and smoke tests.
- Deploy the Streamlit app publicly.

## Tech Stack

Python, pandas, scikit-learn, pm4py, Plotly, Streamlit, PyArrow, joblib.
