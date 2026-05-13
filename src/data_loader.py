"""
data_loader.py  Load and preprocess the BPI Challenge 2020 event log.

Workflow:
    1. If a processed Parquet file exists, load it directly (fast).
    2. Otherwise, read the raw XES file with pm4py, clean and
       standardize it, then persist to Parquet for future runs.
"""

import logging

import pandas as pd
import pm4py

from src.config import (
    COLUMN_MAP,
    PROCESSED_DATA_DIR,
    PROCESSED_EVENT_LOG_PATH,
    RAW_XES_PATH,
)

logger = logging.getLogger(__name__)


# 
# Public API
# 


def load_event_log(force_reload: bool = False) -> pd.DataFrame:
    """Load the event log, using the Parquet cache when available.

    Parameters
    ----------
    force_reload : bool
        If True, re-read from the raw XES file even when the Parquet
        cache already exists.

    Returns
    -------
    pd.DataFrame
        Cleaned event log with standardized column names, sorted by
        (case_id, timestamp).
    """
    if not force_reload and PROCESSED_EVENT_LOG_PATH.exists():
        logger.info("Loading processed event log from %s", PROCESSED_EVENT_LOG_PATH)
        return pd.read_parquet(PROCESSED_EVENT_LOG_PATH)

    logger.info("Reading raw XES file from %s ", RAW_XES_PATH)
    df = _read_xes(RAW_XES_PATH)
    df = _preprocess(df)
    _save_parquet(df, PROCESSED_EVENT_LOG_PATH)
    return df


# 
# Internal helpers
# 


def _read_xes(path) -> pd.DataFrame:
    """Read a .xes or .xes.gz file and return a DataFrame."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw event log not found at {path}.\n"
            "Please download the BPI Challenge 2020 'Request For Payment' "
            "dataset and place the .xes(.gz) file in data/raw/."
        )
    log = pm4py.read_xes(str(path))
    df = pm4py.convert_to_dataframe(log)
    logger.info("Loaded %d events from XES file.", len(df))
    return df


def _preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize the raw event log DataFrame.

    Steps:
        1. Rename XES columns to clean names.
        2. Parse timestamps and remove timezone info for consistency.
        3. Sort by (case_id, timestamp).
        4. Reset the index.
        5. Log a summary of the result.
    """
    # --- 1. Rename known columns -----------------------------------------
    rename_map = {k: v for k, v in COLUMN_MAP.items() if k in df.columns}
    df = df.rename(columns=rename_map)

    # Keep any extra columns that were not in COLUMN_MAP (case attributes, etc.)
    # but clean their names: lowercase + replace special chars with underscores.
    df.columns = [
        _clean_column_name(c) if c not in rename_map.values() else c
        for c in df.columns
    ]

    # --- 2. Timestamp handling -------------------------------------------
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        # Remove timezone info so downstream code doesn't need to worry about it.
        df["timestamp"] = df["timestamp"].dt.tz_localize(None)

    # --- 3. Sort -----------------------------------------------------------
    if "case_id" in df.columns and "timestamp" in df.columns:
        df = df.sort_values(["case_id", "timestamp"]).reset_index(drop=True)

    # --- 4. Log summary ---------------------------------------------------
    n_cases = df["case_id"].nunique() if "case_id" in df.columns else "?"
    n_activities = df["activity"].nunique() if "activity" in df.columns else "?"
    logger.info(
        "Preprocessing complete  %d events, %s cases, %s unique activities.",
        len(df),
        n_cases,
        n_activities,
    )

    return df


def _clean_column_name(name: str) -> str:
    """Convert a raw column name to a clean snake_case identifier.

    Example: 'case:RequestedAmount'  'case_requestedamount'
    """
    return name.lower().replace(":", "_").replace(" ", "_").replace("-", "_")


def _save_parquet(df: pd.DataFrame, path) -> None:
    """Persist a DataFrame to Parquet, creating directories as needed."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.info("Saved processed event log to %s (%d rows).", path, len(df))


# 
# CLI entry point  run this module directly to test the pipeline
# 

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df = load_event_log(force_reload=True)
    print(f"\n{'='*60}")
    print(f"Event log shape : {df.shape}")
    print(f"Columns         : {list(df.columns)}")
    print(f"Cases           : {df['case_id'].nunique()}")
    print(f"Activities      : {df['activity'].nunique()}")
    print(f"Date range      : {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"{'='*60}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nActivity value counts:\n{df['activity'].value_counts()}")
