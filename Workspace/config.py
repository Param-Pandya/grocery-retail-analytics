from __future__ import annotations

from pathlib import Path
from typing import Dict, List

# Project directories
WORKSPACE_DIR: Path = Path(__file__).resolve().parent
BASE_DIR: Path = WORKSPACE_DIR.parent

DATA_DIR: Path = BASE_DIR / "Data"
MODELS_DIR: Path = BASE_DIR / "models"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
CSV_DIR: Path = OUTPUTS_DIR / "csv"
IMAGES_DIR: Path = OUTPUTS_DIR / "images"

# Raw dataset paths
CUSTOMERS_PATH: Path = DATA_DIR / "customers.csv"
PRODUCTS_PATH: Path = DATA_DIR / "products.csv"
TRANSACTIONS_PATH: Path = DATA_DIR / "transactions.csv"

_CHURN_CANONICAL: Path = DATA_DIR / "churn_label.csv"
_CHURN_TYPO: Path = DATA_DIR / "chrun_label.csv"
CHURN_LABEL_PATH: Path = _CHURN_CANONICAL if _CHURN_CANONICAL.exists() else _CHURN_TYPO

# Output paths
SUMMARY_JSON_PATH: Path = OUTPUTS_DIR / "pipeline_summary.json"
PIPELINE_LOG_PATH: Path = OUTPUTS_DIR / "pipeline.log"

MODEL_PATHS: Dict[str, Path] = {
    "segmentation_preprocessor": MODELS_DIR / "segmentation_preprocessor.joblib",
    "segmentation_kmeans": MODELS_DIR / "segmentation_kmeans.joblib",
    "churn_pipeline": MODELS_DIR / "churn_best_pipeline.joblib",
    "spend_forecast_pipeline": MODELS_DIR / "spend_forecast_best_pipeline.joblib",
}

# Reproducibility and logging
RANDOM_SEED: int = 42
LOG_FORMAT: str = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"

# Date formats
SIGNUP_DATE_FORMAT: str = "%d-%m-%y"
TRANSACTION_TIMESTAMP_FORMAT: str = "%d-%m-%y %H:%M"

# Validation rules
MIN_CUSTOMER_AGE: int = 18
MAX_CUSTOMER_AGE: int = 100
MIN_QUANTITY: float = 0.0        # Strict > 0 enforced
MIN_UNIT_PRICE: float = 0.0      # Strict > 0 enforced
MIN_UNIT_COST: float = 0.0       # >= 0 enforced

VALID_CHURN_VALUES: List[int] = [0, 1]
MEMBERSHIP_TIER_ORDER: List[str] = ["Bronze", "Silver", "Gold", "Platinum"]

# Feature Engineering Settings
# Columns disallowed in exposed feature table
FORBIDDEN_EXPOSED_FEATURES: List[str] = [
    "order_count",
    "total_orders",
    "frequency",
    "total_spend",
    "monetary",
    "total_revenue",
    "total_profit",
]

# Segmentation settings
KMEANS_K_RANGE: List[int] = list(range(2, 11))
KMEANS_N_INIT: int = 20
KMEANS_MAX_ITER: int = 500

# Churn settings
CHURN_TEST_SIZE: float = 0.20
CHURN_CV_FOLDS: int = 5
CHURN_BOOTSTRAP_ITERS: int = 500
CHURN_EVAL_THRESHOLDS: List[float] = [0.40, 0.50, 0.70]
CHURN_RISK_TIERS: Dict[str, float] = {
    "High": 0.70,
    "Medium": 0.40,
    "Low": 0.00,
}

# Spend forecast settings
# Cutoff: features before 2025-12-01, target is Dec 2025
FORECAST_CUTOFF_DATE: str = "2025-12-01"
FORECAST_TEST_SIZE: float = 0.20
FORECAST_CV_FOLDS: int = 5
FORECAST_PRE_CUTOFF_MONTHS: int = 11  # Jan–Nov 2025 window for diagnostic hist avg

# Market basket settings
BASKET_CATEGORY_MIN_SUPPORT: float = 0.05
BASKET_CATEGORY_MIN_CONFIDENCE: float = 0.15
BASKET_CATEGORY_MIN_LIFT: float = 1.00

BASKET_PRODUCT_MIN_SUPPORT: float = 0.002
BASKET_PRODUCT_MIN_CONFIDENCE: float = 0.10
BASKET_PRODUCT_MIN_LIFT: float = 1.10

BASKET_MIN_ACTIONABLE_INVOICES: int = 10  # >=10 invoices = Actionable, else Exploratory
BASKET_TOP_N_RULES: int = 20
BASKET_TOP_PRODUCTS_MATRIX_SAVE: int = 600  # Save full product matrix (600 cols)

# Non-purchaser label (avoids pandas NaN parsing)
NON_PURCHASER_CATEGORY_LABEL: str = "No_Purchase"

# Visualization Theme Settings
PLOT_DPI: int = 150
PLOT_STYLE: str = "seaborn-v0_8-whitegrid"
PALETTE_PRIMARY: str = "#1B4F72"
PALETTE_SECONDARY: str = "#2E86AB"
PALETTE_ACCENT: str = "#E07A5F"
PALETTE_SUCCESS: str = "#2A9D8F"
PALETTE_WARNING: str = "#E9C46A"
PALETTE_DANGER: str = "#C0392B"
PALETTE_MUTED: str = "#7F8C8D"
SEGMENT_COLORS: List[str] = [
    "#1B4F72",
    "#2A9D8F",
    "#E07A5F",
    "#E9C46A",
    "#6C5CE7",
    "#00B894",
    "#D63031",
    "#0984E3",
    "#636E72",
    "#FDCB6E",
]


def ensure_directories() -> None:
    for directory in (MODELS_DIR, OUTPUTS_DIR, CSV_DIR, IMAGES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
