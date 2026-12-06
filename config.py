from pathlib import Path

# Define Root Directory
ROOT_DIR = Path(__file__).resolve().parent

# Define Data Directories
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INGESTED_DIR = DATA_DIR / "processed"

# Dataset Configuration
FILEPATH = 'preventative_maintainance_dataset.csv'

RAW_DATA_PATH = RAW_DIR/FILEPATH
INGESTED_DATA_PATH = INGESTED_DIR / "Ingested.csv"

# Drop Columns
DROP_COL = [
    "record_id",
    "timestamp",
    "mine_id",
    "conveyor_id",
    "idler_id",
    "id"
]

# Target Column
TARGET_COL = "failure_within_7_days"

# Data Preprocessing Configurations
RANDOM_STATE = 1
TEST_SIZE = 0.3

# AutoML Configuration
TIME_BUDGET = 120 # In Seconds
METRIC = "f1"
TASK = "classification"

ESTIMATOR_LIST = [
    "lgbm",
    "xgboost",
    "rf",
    "extra_tree",
    "lrl1"
]

VERBOSE = 1

# Model Artifacts Directory
MODEL_DIR = ROOT_DIR / "models"

MODEL_PATH = MODEL_DIR / "best_model.pkl"
TRANSFORMER_PATH = MODEL_DIR / "transformer.pkl"

# Logging Configuration
LOG_DIR = ROOT_DIR / "logs"
LOG_RETENTION = "10 days"
