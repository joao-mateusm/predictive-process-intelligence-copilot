"""
feature_engineering.py  Build case-level features for delay prediction.

Transforms the event-level DataFrame into a single row per case with
engineered features suitable for machine learning.
"""

import logging

import numpy as np
import pandas as pd

from src.config import (
    CASE_FEATURES_PATH,
    COLUMN_MAP,
    DELAY_THRESHOLD_DAYS,
    PROCESSED_DATA_DIR,
)

logger = logging.getLogger(__name__)
FEATURE_SCHEMA_VERSION = 2

# 
# Column aliases
# 
_CASE = COLUMN_MAP["case:concept:name"]       # "case_id"
_ACTIVITY = COLUMN_MAP["concept:name"]         # "activity"
_TIMESTAMP = COLUMN_MAP["time:timestamp"]      # "timestamp"
_RESOURCE = COLUMN_MAP.get("org:resource", "resource")


# 
# Public API
# 


def build_case_features(
    df: pd.DataFrame,
    delay_threshold_days: int = DELAY_THRESHOLD_DAYS,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Build case-level features from the event log.

    If a cached Parquet file exists and force_rebuild is False,
    loads from cache instead of recomputing.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed event log (sorted by case_id, timestamp).
    delay_threshold_days : int
        Cases exceeding this duration are labeled is_delayed = 1.
    force_rebuild : bool
        If True, recompute even when a cache exists.

    Returns
    -------
    pd.DataFrame
        One row per case with engineered features and the target column.
    """
    if not force_rebuild and CASE_FEATURES_PATH.exists():
        cached = pd.read_parquet(CASE_FEATURES_PATH)
        cache_version = cached.get("feature_schema_version")
        cache_threshold = cached.get("delay_threshold_days")
        is_current_cache = (
            cache_version is not None
            and cache_threshold is not None
            and int(cache_version.iloc[0]) == FEATURE_SCHEMA_VERSION
            and int(cache_threshold.iloc[0]) == delay_threshold_days
        )
        if is_current_cache:
            logger.info("Loading cached case features from %s", CASE_FEATURES_PATH)
            return cached
        logger.info("Ignoring stale feature cache at %s; rebuilding.", CASE_FEATURES_PATH)

    logger.info("Building case-level features (threshold = %d days)...", delay_threshold_days)

    # Ensure proper sort order
    df = df.sort_values([_CASE, _TIMESTAMP]).reset_index(drop=True)

    # Build individual feature groups, then merge them all
    features = _temporal_features(df)
    features = features.merge(_event_count_features(df), on=_CASE, how="left")
    features = features.merge(_wait_time_features(df), on=_CASE, how="left")
    features = features.merge(_rejection_features(df), on=_CASE, how="left")
    features = features.merge(_case_attribute_features(df), on=_CASE, how="left")

    zero_fill_cols = [
        "num_events",
        "num_unique_activities",
        "num_unique_resources",
        "max_wait_hours",
        "avg_wait_hours",
        "std_wait_hours",
        "has_rejection",
        "num_rejections",
        "requested_amount",
    ]
    for col in zero_fill_cols:
        if col in features.columns:
            features[col] = features[col].fillna(0)

    if "cost_type" in features.columns:
        features["cost_type"] = features["cost_type"].fillna(-1)

    #  Target variable 
    features["is_delayed"] = (
        features["case_duration_days"] > delay_threshold_days
    ).astype(int)
    features["delay_threshold_days"] = delay_threshold_days
    features["feature_schema_version"] = FEATURE_SCHEMA_VERSION

    #  Save to Parquet 
    _save(features)

    #  Log summary 
    n_delayed = features["is_delayed"].sum()
    logger.info(
        "Features built  %d cases, %d features, %d delayed (%.1f%%).",
        len(features),
        features.shape[1] - 2,  # exclude case_id and target
        n_delayed,
        n_delayed / len(features) * 100,
    )
    return features


def get_feature_columns(features_df: pd.DataFrame) -> list[str]:
    """Return the list of feature column names (excludes case_id, target, and leaky features).

    Note: case_duration_days is excluded because it directly determines
    the target variable (is_delayed = duration > threshold), which would
    cause data leakage.
    """
    exclude = {
        _CASE,
        "is_delayed",
        "case_duration_days",
        "case_start_time",
        "case_end_time",
        "delay_threshold_days",
        "feature_schema_version",
    }
    return [c for c in features_df.columns if c not in exclude]


# 
# Feature groups (private)
# 


def _temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Duration, start hour, start day of week."""
    grouped = df.groupby(_CASE)[_TIMESTAMP]
    first = grouped.first().rename("_start")
    last = grouped.last().rename("_end")

    temp = pd.concat([first, last], axis=1).reset_index()
    temp["case_start_time"] = temp["_start"]
    temp["case_end_time"] = temp["_end"]
    temp["case_duration_days"] = (
        (temp["_end"] - temp["_start"]).dt.total_seconds() / 86_400
    )
    temp["start_hour"] = temp["_start"].dt.hour
    temp["start_dayofweek"] = temp["_start"].dt.dayofweek  # 0=Mon  6=Sun
    temp["start_month"] = temp["_start"].dt.month

    return temp[
        [
            _CASE,
            "case_start_time",
            "case_end_time",
            "case_duration_days",
            "start_hour",
            "start_dayofweek",
            "start_month",
        ]
    ]


def _event_count_features(df: pd.DataFrame) -> pd.DataFrame:
    """Number of events, unique activities, and unique resources per case."""
    agg = df.groupby(_CASE).agg(
        num_events=(_ACTIVITY, "count"),
        num_unique_activities=(_ACTIVITY, "nunique"),
    )
    if _RESOURCE in df.columns:
        agg["num_unique_resources"] = df.groupby(_CASE)[_RESOURCE].nunique()
    else:
        agg["num_unique_resources"] = 0

    return agg.reset_index()


def _wait_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Min / max / mean / std of inter-event waiting times per case."""
    df = df.copy()
    df["_prev_ts"] = df.groupby(_CASE)[_TIMESTAMP].shift(1)
    df["_wait_h"] = (df[_TIMESTAMP] - df["_prev_ts"]).dt.total_seconds() / 3600

    agg = (
        df.dropna(subset=["_wait_h"])
        .groupby(_CASE)["_wait_h"]
        .agg(["max", "mean", "std"])
        .rename(columns={
            "max": "max_wait_hours",
            "mean": "avg_wait_hours",
            "std": "std_wait_hours",
        })
    )
    agg["std_wait_hours"] = agg["std_wait_hours"].fillna(0)
    return agg.reset_index()


def _rejection_features(df: pd.DataFrame) -> pd.DataFrame:
    """Whether the case contains any rejection or rework activity."""
    rejection_keywords = ["REJECTED", "SAVED"]

    df_rej = df.copy()
    df_rej["_is_rejection"] = df_rej[_ACTIVITY].str.contains(
        "|".join(rejection_keywords), case=False, na=False
    )

    agg = df_rej.groupby(_CASE).agg(
        has_rejection=("_is_rejection", "any"),
        num_rejections=("_is_rejection", "sum"),
    )
    agg["has_rejection"] = agg["has_rejection"].astype(int)
    agg["num_rejections"] = agg["num_rejections"].astype(int)
    return agg.reset_index()


def _case_attribute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract case-level attributes that are constant within each case."""
    case_cols = {
        "case_requestedamount": "requested_amount",
        "case_cost_type": "cost_type",
    }

    # Keep only columns that exist in the DataFrame
    available = {k: v for k, v in case_cols.items() if k in df.columns}

    if not available:
        # Return an empty frame with just case_id
        return df[[_CASE]].drop_duplicates().reset_index(drop=True)

    agg = df.groupby(_CASE)[list(available.keys())].first().reset_index()
    agg = agg.rename(columns=available)

    # Fill NaN amounts with 0
    if "requested_amount" in agg.columns:
        agg["requested_amount"] = agg["requested_amount"].fillna(0)

    return agg


# 
# Helpers
# 


def _save(features: pd.DataFrame) -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    features.to_parquet(CASE_FEATURES_PATH, index=False, engine="pyarrow")
    logger.info("Saved case features to %s (%d rows).", CASE_FEATURES_PATH, len(features))


# 
# CLI entry point
# 

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    from src.data_loader import load_event_log

    df = load_event_log()
    features = build_case_features(df, force_rebuild=True)

    print(f"\n{'='*60}")
    print(f"Shape          : {features.shape}")
    print(f"Feature columns: {get_feature_columns(features)}")
    print(f"Target dist    :")
    print(features["is_delayed"].value_counts().to_string())
    print(f"\nDescriptive stats:")
    print(features.describe().round(2).to_string())
    print(f"\nFirst 5 rows:")
    print(features.head().to_string())
    print(f"{'='*60}")
