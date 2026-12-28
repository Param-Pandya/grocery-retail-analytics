# Grocery Retail Analytics — Capstone Project
  
End-to-end, reproducible Python analytics pipeline answering four core retail business questions across full-year 2025 transaction data (2,000 customers, 600 products, 5,000 transaction line items, 1,442 invoices):

| # | Business Question | Approach |
|---|-------------------|----------|
| 1 | Who are our customers? | Customer Segmentation (KMeans) |
| 2 | Which customers are likely to churn? | Churn Prediction (Classification) |
| 3 | How much will each customer spend next month? | Spend Forecast (Regression) |
| 4 | Which products are bought together? | Market Basket Analysis (Apriori) |

---

## 1. Project Structure

```text
.
├── Data/                              Raw input datasets (unchanged)
│   ├── customers.csv                  Customer demographics, signup date, tier
│   ├── products.csv                   Product catalogue, category, unit cost
│   ├── transactions.csv               Invoice line items (Jan–Dec 2025)
│   └── chrun_label.csv                Churn flag (auto-resolved in config.py)
│
├── Workspace/                         All modular Python source files
│   ├── __init__.py                    Package marker
│   ├── config.py                      Central configuration (paths, seed, params)
│   ├── data_engineering.py            Section 1: Load, validate, clean, enrich, EDA
│   ├── feature_engineering.py         Section 2: Ratios, preferences, tenure
│   ├── segmentation.py                Section 3: Scaling, auto-K KMeans, profiles
│   ├── churn_prediction.py            Section 4: Stratified split, CV, refit, risk
│   ├── spend_forecast.py              Section 5: Leakage-safe cutoff, RidgeCV/GLM
│   ├── market_basket.py               Section 6: Category & product Apriori rules
│   ├── main.py                        Section 7.1: Single-command orchestrator
│   └── validate_outputs.py            Read-only automated validation suite
│
├── models/                            Persisted trained models & transformers
│   ├── segmentation_preprocessor.joblib
│   ├── segmentation_kmeans.joblib
│   ├── churn_best_pipeline.joblib
│   └── spend_forecast_best_pipeline.joblib
│
├── outputs/                           All generated deliverables
│   ├── pipeline_summary.json          Run metadata, timings, and headline metrics
│   ├── pipeline.log                   Detailed timestamped execution log
│   ├── csv/                           22 analytical CSV tables & metrics
│   └── images/                        14 high-resolution PNG visualizations (01–13, 02b)
│
├── requirements.txt                   Python dependencies
└── README.md                          This file
```

---

## 2. Environment Setup

Recommended Python: **3.10–3.13** (tested on Anaconda Python 3.13.9, scikit-learn 1.7.2).

Install dependencies from the project root:

```bash
pip install -r requirements.txt
```

---

## 3. How to Run & Validate

From the project root directory:

```bash
python Workspace/main.py
python Workspace/validate_outputs.py
```

- **Pipeline runtime:** ~35 seconds end-to-end.
- **Reproducibility:** Fixed `RANDOM_SEED = 42` in `Workspace/config.py`.
- Every path in `Workspace/*.py` is resolved dynamically relative to `config.py` (zero hardcoded machine paths), so commands run reliably from any directory.

---

## 4. Key Pipeline Results (Full-Year 2025)

### Data & Commercial Overview (Sections 1 & 2)

- **Clean tables:** 2,000 customers | 600 products | 5,000 transactions | 1,442 invoices
- **FY 2025 Revenue:** `$153,500.79` | **Gross Profit:** `$53,992.88` (35.17% margin)
- **Non-purchasers preserved:** 1,252 customers (62.6%)
- **Pre-signup transactions:** 140 rows (42 customers, `$4,910.86` revenue) retained provisionally (hypothesis: guest checkout / delayed signup or synthetic timestamps — not confirmed). Sensitivity comparison vs. 4,860-row excluded dataset saved in `outputs/csv/pre_signup_sensitivity_summary.csv`.
- **Other noted patterns:** 344 negative-profit lines (`-$280.80` total, price/cost ratio 0.919–0.999) and 425 unique product names across 600 `product_id`s (all repeated names share category and differ in `unit_cost`).
- **Churn file note:** `Data/chrun_label.csv` is auto-detected (falls back to `Data/churn_label.csv` if renamed).

### Feature Engineering (Section 2)

- Single consolidated customer feature table (**2,000 rows × 24 columns**), zero nulls under default `pd.read_csv()` (non-purchaser sentinel: `"No_Purchase"`).
- Order counts and total spend are used strictly as private intermediates to compute `avg_order_value` and `avg_basket_size`; forbidden frequency/monetary totals are asserted absent before output.
- Includes 10 category spend shares, `dominant_category`, `category_hhi`, normalized `category_entropy`, `is_non_purchaser`, and `tenure_days`.

### Customer Segmentation (Section 3)

- Full-customer KMeans auto-selected **K = 6** (overall silhouette = **0.5081**; drops to 0.2451 at K = 7).
- **Limitation diagnostic (active buyers only, n = 748):**
  - Active-only silhouette (existing 5 active clusters): `0.1729` (Calinski-Harabasz = `94.79`, Davies-Bouldin = `1.8065`)
  - Independent active-only core-feature peak: **K = 2**, silhouette = `0.2556`
  - Full K = 6 is preserved for completeness; high overall silhouette is largely driven by separating the 1,252 Dormant / No-Purchase customers.

| Segment | Customers | Share | Avg AOV / Notes |
|---------|-----------|-------|-----------------|
| Premium PersonalCare Shoppers | 217 | 10.85% | `$143.68` |
| High-Value Explorers | 199 | 9.95% | `$128.40` (5.05 avg categories) |
| Mid-Value Multi-Category | 131 | 6.55% | `$83.83` |
| Budget Beverages Specialists | 147 | 7.35% | `$66.49` |
| Budget Pantry Specialists | 54 | 2.70% | `$57.59` |
| Dormant / No-Purchase | 1,252 | 62.60% | Non-purchasers |

### Churn Prediction (Section 4)

- Stratified 80/20 split; preprocessing fit strictly inside CV/train pipelines.
- **Selected model:** Logistic Regression (5-fold CV ROC-AUC = **0.8285**)
- **Held-out test evaluation (n = 400, train-only model):**
  - ROC-AUC: **0.8260** (95% bootstrap CI: `0.7841 – 0.8662`) | PR-AUC: **0.7514**
  - Accuracy: `0.7700` | F1: `0.7965` | Recall: `0.9231` | Precision: `0.7004`

| Threshold | Precision | Recall | F1 | Flagged |
|-----------|-----------|--------|----|---------|
| 0.40 | 0.7038 | 0.9385 | 0.8044 | 260 |
| 0.50 | 0.7004 | 0.9231 | 0.7965 | 257 |
| 0.70 | 0.7427 | 0.6513 | 0.6940 | 171 |

- **Operational scoring** (refitted on all n = 2,000 eligible customers with fixed hyperparameters; `actual_churned` and `dataset_split` excluded from output):
  - **High:** 884 (877 non-purchasers, 7 active buyers)
  - **Medium:** 415 (375 non-purchasers, 40 active buyers)
  - **Low:** 701 (0 non-purchasers, 701 active buyers)
- **Top 3 churn drivers (permutation importance, test set):**
  1. `avg_order_value`
  2. `membership_tier`
  3. `n_distinct_products`

### Next-Month Spend Forecast (Section 5)

- **Leakage-safe cutoff:** `2025-12-01` (one row per customer: 2,000 × 25 frame)
  - Features built strictly from Jan–Nov 2025 (`ref_date = 2025-11-30`)
  - Target: actual December 2025 spend (182 buyers, `$19,752.67` total; 90.9% zeros)
- **Candidates compared strictly on 5-fold Stratified CV (n = 1,600 training rows):** RidgeCV (Direct, L2-Tuned), Tweedie GLM (`p=1.5`), Ridge (`log1p` + Smearing), Two-Stage Hurdle (LR + Ridge Smear), Random Forest (`log1p` + Smearing), Gradient Boosting (`log1p` + Smearing), Ridge (`log1p`, raw `expm1`), and Dummy Mean.
- **Selected model:** RidgeCV (Direct, L2-Tuned; chosen `alpha_ = 1184.91`)
  - CV RMSE: `$40.12` | CV R²: `0.0298`
  - Held-out Test (n = 400, 36 positive buyers): MAE = `$18.33` | RMSE = `$50.22` | R² = `0.0238`
  - Full December Forecast (all 2,000 customers): **`$19,227.08`** vs. **`$19,752.67`** actual (`-2.66%`)
- **Note:** Individual-level R² reflects the genuine ~3% signal ceiling of sparse single-customer monthly spend; aggregate revenue calibration is well-aligned.

### Market Basket Analysis (Section 6)

- Pure NumPy/Pandas Apriori & association rule mining (zero extra packages).
- **One-hot matrices:** Category (1,442 × 10) & Product (1,442 × 600, keyed by `product_id`).
- **Thresholds:** Category (`min_support=0.05`, `min_confidence=0.15`); Product (`min_support=0.002`, `min_confidence=0.10`, reflecting SKU sparsity).
- **Rules discovered:**
  - **38 category rules** — Actionable (≥10 invoices; actual range 85–226)
    - Top rule: `Meat + Pantry -> Produce` (n=89, Lift **2.93×**, Confidence 62.24%)
  - **28 product rules** — Exploratory (<10 invoices; only 3–4 invoice co-occurrences)
    - Top rule: `P0375:Choice Wipes -> P0168:Choice Wipes` (n=4/9, Lift **40.06×**)
    - Treat product-level rules as exploratory hypotheses, not confirmed bundles.

---

## 5. Output Artifacts Index

### CSVs (`outputs/csv/` — 22 files)

| File | Description |
|------|-------------|
| `data_quality_summary.csv` | Audit log of validation & sanity checks |
| `pre_signup_sensitivity_summary.csv` | 5,000 vs. 4,860 post-signup comparison |
| `enriched_transactions.csv` | Transactions + product attrs + rev/profit/dates |
| `customer_features.csv` | Consolidated feature table (2,000 × 24) |
| `segmentation_metrics.csv` | Full KMeans metrics `k=2..10` + active sil |
| `segmentation_active_metrics.csv` | Active-only (n=748) diagnostic metrics `k=2..10` |
| `segment_profiles.csv` | Cluster profiles + dynamic business labels |
| `customer_segments.csv` | Customer-level segment assignments |
| `churn_cv_results.csv` | 5-fold Stratified CV model comparison |
| `churn_test_metrics.csv` | Held-out test metrics + 95% bootstrap AUC CI |
| `churn_threshold_metrics.csv` | Test P/R/F1/flagged at thresholds 0.40 / 0.50 / 0.70 |
| `churn_test_predictions.csv` | Held-out test audit predictions (n=400) |
| `churn_feature_importance.csv` | Test-set permutation importance ranking |
| `churn_risk_ranking.csv` | Operational 2,000-customer list (no `actual_churned`) |
| `spend_forecast_features.csv` | Leakage-safe pre-cutoff frame (2,000 × 25) |
| `spend_forecast_cv_results.csv` | 5-fold Stratified CV regression comparison |
| `spend_forecast_test_metrics.csv` | Test MAE/RMSE/R² + Zero & Hist Avg benchmarks |
| `spend_forecast_predictions.csv` | Next-month spend forecast per customer |
| `basket_matrix_category.csv` | One-hot invoice × category matrix |
| `basket_matrix_product.csv` | One-hot invoice × `product_id` matrix |
| `association_rules_category.csv` | Ranked category rules (+counts & `strength_tier`) |
| `association_rules_product.csv` | Ranked product rules (+counts & `strength_tier`) |

### Visualizations (`outputs/images/` — 14 PNG charts)

- `01_data_overview_monthly_revenue.png`
- `02_category_revenue_profit.png`
- `02b_eda_distributions_and_outliers.png`
- `03_segmentation_k_selection.png`
- `04_segmentation_pca_clusters.png`
- `05_segmentation_profiles.png`
- `06_churn_model_comparison_roc_pr.png`
- `07_churn_confusion_matrix_calibration.png`
- `08_churn_feature_importance.png`
- `09_churn_risk_distribution.png`
- `10_forecast_actual_vs_predicted.png`
- `11_forecast_residuals.png`
- `12_basket_category_rules_lift.png`
- `13_basket_product_rules_lift.png`

### Metadata & Logs (`outputs/`)

- `pipeline_summary.json` — Machine-readable run summary
- `pipeline.log` — Detailed timestamped execution log

### Persisted Models (`models/`)

| File | Description |
|------|-------------|
| `segmentation_preprocessor.joblib` | Fitted `ColumnTransformer` |
| `segmentation_kmeans.joblib` | Fitted `KMeans` (`k=6`) |
| `churn_best_pipeline.joblib` | Operational Logistic Regression `Pipeline` (n=2,000) |
| `spend_forecast_best_pipeline.joblib` | Fitted `RidgeCV` `Pipeline` (standard sklearn) |

---

## 6. Loading the Saved Models

All four persisted models are standard scikit-learn objects and load directly with `joblib` (no custom class import is required for the saved `RidgeCV` Pipeline):

```python
import joblib

seg_prep = joblib.load("models/segmentation_preprocessor.joblib")
seg_km   = joblib.load("models/segmentation_kmeans.joblib")
churn    = joblib.load("models/churn_best_pipeline.joblib")
forecast = joblib.load("models/spend_forecast_best_pipeline.joblib")
```
