"""
model.py  Train and evaluate a delay-prediction model.

Uses a Random Forest classifier with stratified splitting and
balanced class weights to handle the imbalanced target (~5.5% delayed).
"""

import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.config import (
    DELAY_MODEL_METRICS_PATH,
    DELAY_MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.feature_engineering import get_feature_columns

logger = logging.getLogger(__name__)


# 
# Public API
# 


def train_model(
    features_df: pd.DataFrame,
) -> tuple[RandomForestClassifier, dict]:
    """Train a Random Forest to predict delayed cases.

    Parameters
    ----------
    features_df : pd.DataFrame
        Output of feature_engineering.build_case_features().

    Returns
    -------
    (model, metrics)
        model : fitted RandomForestClassifier
        metrics : dict with accuracy, precision, recall, f1, roc_auc,
                  confusion_matrix, and classification_report.
    """
    feature_cols = get_feature_columns(features_df)
    X = features_df[feature_cols]
    y = features_df["is_delayed"]

    logger.info(
        "Training model  %d samples, %d features, target balance: %d delayed / %d total (%.1f%%).",
        len(X), len(feature_cols), y.sum(), len(y), y.mean() * 100,
    )

    #  Train / Test split (stratified) 
    split = _make_train_test_split(features_df, X, y)
    X_train = split["X_train"]
    X_test = split["X_test"]
    y_train = split["y_train"]
    y_test = split["y_test"]

    logger.info(
        "Validation strategy: %s (%d train / %d test).",
        split["strategy"],
        len(X_train),
        len(X_test),
    )

    #  Model definition 
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    logger.info("Model trained successfully.")

    #  Evaluation 
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = _compute_metrics(y_test, y_pred, y_proba)
    metrics.update(split["metadata"])

    logger.info(
        "Evaluation  Accuracy: %.3f | F1: %.3f | AUC: %.3f | Precision: %.3f | Recall: %.3f",
        metrics["accuracy"], metrics["f1"], metrics["roc_auc"],
        metrics["precision"], metrics["recall"],
    )

    #  Persist model 
    _save_model(model)
    _save_metrics(metrics, feature_cols)

    return model, metrics


def load_model() -> RandomForestClassifier:
    """Load a previously saved model from disk.

    Raises
    ------
    FileNotFoundError
        If no saved model is found.
    """
    if not DELAY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No saved model found at {DELAY_MODEL_PATH}. "
            "Please run train_model() first."
        )
    model = joblib.load(DELAY_MODEL_PATH)
    logger.info("Model loaded from %s", DELAY_MODEL_PATH)
    return model


def load_metrics() -> dict:
    """Load metrics saved alongside the trained model."""
    if not DELAY_MODEL_METRICS_PATH.exists():
        raise FileNotFoundError(
            f"No saved model metrics found at {DELAY_MODEL_METRICS_PATH}. "
            "Please run train_model() first."
        )
    with open(DELAY_MODEL_METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    logger.info("Model metrics loaded from %s", DELAY_MODEL_METRICS_PATH)
    return metrics


def get_feature_importance(
    model: RandomForestClassifier,
    feature_names: list[str],
) -> pd.DataFrame:
    """Extract and rank feature importances.

    Returns
    -------
    pd.DataFrame
        Columns: feature, importance  sorted descending.
    """
    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    })
    importance = importance.sort_values("importance", ascending=False).reset_index(drop=True)
    return importance


def predict(model: RandomForestClassifier, X: pd.DataFrame) -> np.ndarray:
    """Predict delay risk (0/1) for a set of cases.

    Parameters
    ----------
    model : RandomForestClassifier
        Fitted model.
    X : pd.DataFrame
        Feature matrix (same columns as training data).

    Returns
    -------
    np.ndarray
        Binary predictions (0 = on time, 1 = delayed).
    """
    return model.predict(X)


def predict_proba(model: RandomForestClassifier, X: pd.DataFrame) -> np.ndarray:
    """Predict delay probability for a set of cases.

    Returns
    -------
    np.ndarray
        Probability of delay (class 1) for each case.
    """
    return model.predict_proba(X)[:, 1]


# 
# Internal helpers
# 


def _make_train_test_split(features_df: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> dict:
    """Prefer temporal validation; fall back to stratified random splitting."""
    if "case_start_time" in features_df.columns and features_df["case_start_time"].notna().all():
        ordered = features_df.sort_values("case_start_time")
        split_idx = int(len(ordered) * (1 - TEST_SIZE))
        split_idx = max(1, min(split_idx, len(ordered) - 1))

        train_idx = ordered.index[:split_idx]
        test_idx = ordered.index[split_idx:]
        y_train = y.loc[train_idx]
        y_test = y.loc[test_idx]

        if y_train.nunique() > 1 and y_test.nunique() > 1:
            return {
                "strategy": "temporal_holdout",
                "X_train": X.loc[train_idx],
                "X_test": X.loc[test_idx],
                "y_train": y_train,
                "y_test": y_test,
                "metadata": {
                    "validation_strategy": "temporal_holdout",
                    "train_start": str(ordered.loc[train_idx, "case_start_time"].min().date()),
                    "train_end": str(ordered.loc[train_idx, "case_start_time"].max().date()),
                    "test_start": str(ordered.loc[test_idx, "case_start_time"].min().date()),
                    "test_end": str(ordered.loc[test_idx, "case_start_time"].max().date()),
                    "train_samples": int(len(train_idx)),
                    "test_samples": int(len(test_idx)),
                    "train_delayed_pct": round(float(y_train.mean() * 100), 2),
                    "test_delayed_pct": round(float(y_test.mean() * 100), 2),
                },
            }

        logger.warning(
            "Temporal split produced a single-class train or test set; falling back to stratified random split."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return {
        "strategy": "stratified_random",
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "metadata": {
            "validation_strategy": "stratified_random",
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "train_delayed_pct": round(float(y_train.mean() * 100), 2),
            "test_delayed_pct": round(float(y_test.mean() * 100), 2),
        },
    }


def _compute_metrics(y_true, y_pred, y_proba) -> dict:
    """Compute a comprehensive set of classification metrics."""
    try:
        roc_auc = round(roc_auc_score(y_true, y_proba), 4)
    except ValueError:
        roc_auc = None

    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, zero_division=0),
    }


def _save_model(model: RandomForestClassifier) -> None:
    """Persist the trained model to disk."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, DELAY_MODEL_PATH)
    logger.info("Model saved to %s", DELAY_MODEL_PATH)


def _save_metrics(metrics: dict, feature_cols: list[str]) -> None:
    """Persist model metrics and the feature schema used for training."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {**metrics, "feature_columns": feature_cols}
    with open(DELAY_MODEL_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Model metrics saved to %s", DELAY_MODEL_METRICS_PATH)


# 
# CLI entry point
# 

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    from src.data_loader import load_event_log
    from src.feature_engineering import build_case_features

    # Load data and build features
    df = load_event_log()
    features = build_case_features(df)

    # Train and evaluate
    model, metrics = train_model(features)

    # Print results
    print(f"\n{'='*60}")
    print("MODEL EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"  Accuracy  : {metrics['accuracy']}")
    print(f"  Precision : {metrics['precision']}")
    print(f"  Recall    : {metrics['recall']}")
    print(f"  F1 Score  : {metrics['f1']}")
    print(f"  ROC AUC   : {metrics['roc_auc']}")
    print(f"\nConfusion Matrix:")
    cm = metrics["confusion_matrix"]
    print(f"  TN={cm[0][0]:5d}  FP={cm[0][1]:5d}")
    print(f"  FN={cm[1][0]:5d}  TP={cm[1][1]:5d}")
    print(f"\nClassification Report:\n{metrics['classification_report']}")

    # Feature importance
    feature_cols = get_feature_columns(features)
    importance = get_feature_importance(model, feature_cols)
    print("Feature Importances:")
    for _, row in importance.iterrows():
        bar = "#" * int(row["importance"] * 50)
        print(f"  {row['feature']:30s} {row['importance']:.4f} {bar}")
    print(f"{'='*60}")
