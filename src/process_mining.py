"""
process_mining.py  Process discovery, bottleneck analysis, and variant statistics.

All public functions receive a preprocessed event-log DataFrame
(as produced by data_loader.load_event_log) and return analysis results
as DataFrames or pm4py objects ready for visualization.
"""

import logging

import pandas as pd
import pm4py

from src.config import COLUMN_MAP

logger = logging.getLogger(__name__)

# 
# Column aliases (clean names used throughout the project)
# 
_CASE = COLUMN_MAP["case:concept:name"]       # "case_id"
_ACTIVITY = COLUMN_MAP["concept:name"]         # "activity"
_TIMESTAMP = COLUMN_MAP["time:timestamp"]      # "timestamp"
_RESOURCE = COLUMN_MAP.get("org:resource", "resource")


# 
# 1. Process Discovery
# 


def discover_process_map(df: pd.DataFrame):
    """Discover a Petri net using the Inductive Miner.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed event log.

    Returns
    -------
    tuple (net, initial_marking, final_marking)
        pm4py PetriNet objects suitable for visualization.
    """
    # pm4py expects the standard XES column names for discovery.
    df_pm = _to_pm4py_format(df)
    net, im, fm = pm4py.discover_petri_net_inductive(df_pm)
    logger.info("Process map discovered (%d places, %d transitions).",
                len(net.places), len(net.transitions))
    return net, im, fm


# 
# 2. Activity Frequencies
# 


def get_activity_frequencies(df: pd.DataFrame) -> pd.DataFrame:
    """Count occurrences of each activity.

    Returns
    -------
    pd.DataFrame
        Columns: activity, count  sorted descending by count.
    """
    freq = (
        df[_ACTIVITY]
        .value_counts()
        .reset_index()
    )
    freq.columns = ["activity", "count"]
    return freq


# 
# 3. Case Durations
# 


def get_case_durations(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the total duration (in days) of each case.

    Returns
    -------
    pd.DataFrame
        Columns: case_id, start, end, duration_days.
    """
    grouped = df.groupby(_CASE)[_TIMESTAMP].agg(["min", "max"])
    grouped.columns = ["start", "end"]
    grouped["duration_days"] = (grouped["end"] - grouped["start"]).dt.total_seconds() / 86_400
    result = grouped.reset_index().rename(columns={"index": _CASE})
    result = result.sort_values("duration_days", ascending=False).reset_index(drop=True)
    logger.info(
        "Case durations  median: %.1f days, mean: %.1f days, max: %.1f days.",
        result["duration_days"].median(),
        result["duration_days"].mean(),
        result["duration_days"].max(),
    )
    return result


# 
# 4. Bottleneck Analysis
# 


def get_bottleneck_analysis(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Identify the slowest transitions between consecutive activities.

    For every pair of consecutive events within a case, compute the
    waiting time.  Then aggregate by (source  target) activity pair.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed event log (must be sorted by case_id, timestamp).
    top_n : int
        Number of slowest transitions to return.

    Returns
    -------
    pd.DataFrame
        Columns: source, target, median_wait_hours, mean_wait_hours,
        count  sorted descending by median_wait_hours.
    """
    # Ensure sorted
    df = df.sort_values([_CASE, _TIMESTAMP]).reset_index(drop=True)

    # Compute transition times within each case
    df["_next_activity"] = df.groupby(_CASE)[_ACTIVITY].shift(-1)
    df["_next_timestamp"] = df.groupby(_CASE)[_TIMESTAMP].shift(-1)
    df["_wait_hours"] = (df["_next_timestamp"] - df[_TIMESTAMP]).dt.total_seconds() / 3600

    # Drop rows where there is no next event (last event in case)
    transitions = df.dropna(subset=["_next_activity"]).copy()

    # Aggregate by (source, target)
    agg = (
        transitions
        .groupby([_ACTIVITY, "_next_activity"])["_wait_hours"]
        .agg(["median", "mean", "count"])
        .reset_index()
    )
    agg.columns = ["source", "target", "median_wait_hours", "mean_wait_hours", "count"]
    agg = agg.sort_values("median_wait_hours", ascending=False).reset_index(drop=True)

    # Clean up temporary columns
    df.drop(columns=["_next_activity", "_next_timestamp", "_wait_hours"],
            inplace=True, errors="ignore")

    logger.info("Bottleneck analysis: %d unique transitions found.", len(agg))
    return agg.head(top_n)


# 
# 5. Process Variant Statistics
# 


def get_variant_statistics(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Compute the frequency of each process variant (unique activity sequence).

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed event log.
    top_n : int
        Number of top variants to return.

    Returns
    -------
    pd.DataFrame
        Columns: variant, case_count, percentage.
    """
    # Build the activity sequence string for each case
    variants = (
        df.sort_values([_CASE, _TIMESTAMP])
        .groupby(_CASE)[_ACTIVITY]
        .apply(lambda acts: " -> ".join(acts))
        .reset_index()
    )
    variants.columns = [_CASE, "variant"]

    # Count how many cases follow each variant
    variant_counts = (
        variants["variant"]
        .value_counts()
        .reset_index()
    )
    variant_counts.columns = ["variant", "case_count"]

    total_cases = variant_counts["case_count"].sum()
    variant_counts["percentage"] = (
        (variant_counts["case_count"] / total_cases * 100).round(2)
    )
    variant_counts["cumulative_percentage"] = variant_counts["percentage"].cumsum().round(2)
    variant_counts["variant_rank"] = range(1, len(variant_counts) + 1)
    variant_counts["total_variants"] = len(variant_counts)

    logger.info(
        "Found %d unique variants. Top variant covers %.1f%% of cases.",
        len(variant_counts),
        variant_counts["percentage"].iloc[0],
    )
    return variant_counts.head(top_n)


# 
# 6. Summary KPIs
# 


def get_process_kpis(df: pd.DataFrame, delay_threshold_days: int = 30) -> dict:
    """Compute high-level process KPIs.

    Returns
    -------
    dict with keys:
        total_cases, total_events, unique_activities, unique_resources,
        avg_duration_days, median_duration_days, delayed_cases,
        delayed_pct, date_start, date_end.
    """
    durations = get_case_durations(df)

    total_cases = durations.shape[0]
    delayed = (durations["duration_days"] > delay_threshold_days).sum()

    return {
        "total_cases": total_cases,
        "total_events": len(df),
        "unique_activities": df[_ACTIVITY].nunique(),
        "unique_resources": df[_RESOURCE].nunique() if _RESOURCE in df.columns else 0,
        "avg_duration_days": round(durations["duration_days"].mean(), 1),
        "median_duration_days": round(durations["duration_days"].median(), 1),
        "delayed_cases": int(delayed),
        "delayed_pct": round(delayed / total_cases * 100, 1),
        "date_start": str(df[_TIMESTAMP].min().date()),
        "date_end": str(df[_TIMESTAMP].max().date()),
    }


# 
# Internal helpers
# 


def _to_pm4py_format(df: pd.DataFrame) -> pd.DataFrame:
    """Rename clean columns back to XES standard names for pm4py functions."""
    reverse_map = {v: k for k, v in COLUMN_MAP.items() if v in df.columns}
    return df.rename(columns=reverse_map)


# 
# CLI entry point  quick smoke test
# 

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    from src.data_loader import load_event_log
    from src.config import DELAY_THRESHOLD_DAYS

    df = load_event_log()

    print("\n=== PROCESS KPIs ===")
    kpis = get_process_kpis(df, DELAY_THRESHOLD_DAYS)
    for k, v in kpis.items():
        print(f"  {k:25s}: {v}")

    print("\n=== ACTIVITY FREQUENCIES ===")
    print(get_activity_frequencies(df).to_string(index=False))

    print("\n=== TOP BOTTLENECKS ===")
    print(get_bottleneck_analysis(df).to_string(index=False))

    print("\n=== TOP VARIANTS ===")
    variants = get_variant_statistics(df)
    for _, row in variants.iterrows():
        print(f"  [{row['case_count']:4d} cases | {row['percentage']:5.1f}%] {row['variant'][:100]}...")
