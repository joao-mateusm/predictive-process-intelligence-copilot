"""
config.py  Central configuration for the Predictive Process Intelligence Copilot.

All paths are relative to the project root.
Override settings via a .env file (see .env.example).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# 
# Load .env (if present)
# 
load_dotenv()

# 
# Project Root
# 
# Assumes config.py lives in <root>/src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 
# Data Paths
# 
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

RAW_XES_PATH = RAW_DATA_DIR / "RequestForPayment.xes.gz"
PROCESSED_EVENT_LOG_PATH = PROCESSED_DATA_DIR / "event_log.parquet"
CASE_FEATURES_PATH = PROCESSED_DATA_DIR / "case_features.parquet"

# 
# Model Paths
# 
MODELS_DIR = PROJECT_ROOT / "models"
DELAY_MODEL_PATH = MODELS_DIR / "delay_model.joblib"
DELAY_MODEL_METRICS_PATH = MODELS_DIR / "delay_model_metrics.json"

# 
# Analysis Parameters
# 
# Cases exceeding this duration (in days) are labeled as "delayed".
DELAY_THRESHOLD_DAYS = int(os.getenv("DELAY_THRESHOLD_DAYS", "30"))

# Random seed for reproducibility.
RANDOM_STATE = 42

# Train/test split ratio.
TEST_SIZE = 0.2

# 
# XES Standard Column Mapping
# 
# Maps the verbose XES attribute names to clean column names
# used throughout the project.
COLUMN_MAP = {
    "case:concept:name": "case_id",
    "concept:name": "activity",
    "time:timestamp": "timestamp",
    "org:resource": "resource",
}

# 
# Optional  LLM API Key (for future use)
# 
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", None)
