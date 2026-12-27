from __future__ import annotations

import os

# Avoid Windows MKL thread warning before numpy/sklearn import
os.environ.setdefault("OMP_NUM_THREADS", "3")

import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

# Allow sibling imports from Workspace/
_WORKSPACE_DIR = Path(__file__).resolve().parent
if str(_WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_DIR))

import config
from churn_prediction import ChurnResult, run_churn_prediction
from data_engineering import DataBundle, run_data_engineering
from feature_engineering import run_feature_engineering
from market_basket import MarketBasketResult, run_market_basket_analysis
from segmentation import SegmentationResult, run_segmentation
from spend_forecast import SpendForecastResult, run_spend_forecast


def _configure_logging() -> logging.Logger:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    formatter = logging.Formatter(config.LOG_FORMAT, datefmt=config.LOG_DATE_FORMAT)

    file_handler = logging.FileHandler(config.PIPELINE_LOG_PATH, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)

    root.addHandler(file_handler)
    root.addHandler(console_handler)
    return logging.getLogger("main")


def _print_dashboard(
    data_bundle: DataBundle,
    seg_result: SegmentationResult,
    churn_result: ChurnResult,
    forecast_result: SpendForecastResult,
    basket_result: MarketBasketResult,
    total_time: float,
) -> None:
    enriched = data_bundle.enriched_transactions
    revenue = float(enriched["line_revenue"].sum())
    profit = float(enriched["line_profit"].sum())
    margin_pct = (profit / revenue * 100.0) if revenue > 0 else 0.0

    churn_row = churn_result.test_metrics[
        churn_result.test_metrics["model"] == churn_result.best_model_name
    ].iloc[0]

    actual_total = float(forecast_result.actual_total_dec)
    pred_total = float(forecast_result.predicted_total_all)
    agg_bias_pct = ((pred_total - actual_total) / actual_total * 100.0) if actual_total > 0 else 0.0

    actionable_cat = basket_result.category_rules[
        basket_result.category_rules["strength_tier"].str.startswith("Actionable")
    ]
    if not actionable_cat.empty:
        top_cat = actionable_cat.iloc[0]
        top_cat_summary = f"{top_cat['lift']:.2f}x ({top_cat['rule']}, n={int(top_cat['co_occurrence_count'])})"
    else:
        top_cat_summary = "None"

    csv_count = len(list(config.CSV_DIR.glob("*.csv")))
    chart_count = len(list(config.IMAGES_DIR.glob("*.png")))
    model_count = len(list(config.MODELS_DIR.glob("*.joblib")))

    rel_summary = (
        config.SUMMARY_JSON_PATH.relative_to(config.BASE_DIR)
        if config.SUMMARY_JSON_PATH.is_relative_to(config.BASE_DIR)
        else config.SUMMARY_JSON_PATH
    )
    rel_log = (
        config.PIPELINE_LOG_PATH.relative_to(config.BASE_DIR)
        if config.PIPELINE_LOG_PATH.is_relative_to(config.BASE_DIR)
        else config.PIPELINE_LOG_PATH
    )

    bar = "=" * 72
    sep = "-" * 72
    lines = [
        "",
        bar,
        "  GROCERY RETAIL ANALYTICS — EXECUTION SUMMARY DASHBOARD",
        bar,
        "  DATA ENGINEERING",
        f"    Customers / Products / Tx : {len(data_bundle.customers):,} / {len(data_bundle.products):,} / {len(enriched):,}",
        f"    Revenue / Profit / Margin : ${revenue:,.2f} / ${profit:,.2f} / {margin_pct:.2f}%",
        sep,
        "  CUSTOMER SEGMENTATION",
        f"    Algorithm / Optimal K     : KMeans / K = {seg_result.best_k}",
        f"    Silhouette (All / Active) : {seg_result.best_silhouette:.4f} / {seg_result.active_only_silhouette:.4f}",
        sep,
        "  CHURN PREDICTION (Held-Out Test Set, n=400)",
        f"    Selected Model            : {churn_result.best_model_name}",
        f"    Accuracy / Precision      : {float(churn_row['test_accuracy']) * 100:.2f}% / {float(churn_row['test_precision']):.4f}",
        f"    Recall / F1 / ROC-AUC     : {float(churn_row['test_recall']):.4f} / {float(churn_row['test_f1']):.4f} / {float(churn_row['test_roc_auc']):.4f}",
        sep,
        f"  NEXT-MONTH SPEND FORECAST (Target: {forecast_result.target_month})",
        f"    Selected Model            : {forecast_result.best_model_name}",
        f"    MAE / RMSE / R²           : ${forecast_result.best_test_mae:.2f} / ${forecast_result.best_test_rmse:.2f} / {forecast_result.best_test_r2:.4f}",
        f"    Pred / Actual / Agg Bias  : ${pred_total:,.2f} / ${actual_total:,.2f} / {agg_bias_pct:+.2f}%",
        sep,
        "  MARKET BASKET ANALYSIS",
        f"    Rules (Category / Product): {len(basket_result.category_rules)} / {len(basket_result.product_rules)}",
        f"    Top Supported Cat Lift    : {top_cat_summary}",
        sep,
        "  OUTPUTS",
        f"    CSVs / Charts / Models    : {csv_count} / {chart_count} / {model_count}",
        f"    Summary JSON              : {rel_summary}",
        f"    Detailed Log              : {rel_log}",
        sep,
        f"  STATUS: SUCCESS    |    RUNTIME: {total_time:.2f} s    |    SEED: {config.RANDOM_SEED}",
        bar,
        "",
    ]
    print("\n".join(lines))


def main() -> int:
    np.random.seed(config.RANDOM_SEED)
    config.ensure_directories()
    logger = _configure_logging()

    t_start = time.perf_counter()
    stage_times: Dict[str, float] = {}

    try:
        logger.info("=" * 72)
        logger.info("GROCERY RETAIL ANALYTICS CAPSTONE PIPELINE STARTED (seed=%d)", config.RANDOM_SEED)
        logger.info("Data dir   : %s", config.DATA_DIR)
        logger.info("Models dir : %s", config.MODELS_DIR)
        logger.info("Outputs dir: %s", config.OUTPUTS_DIR)
        logger.info("Log file   : %s", config.PIPELINE_LOG_PATH)
        logger.info("=" * 72)

        # Section 1: Data Engineering & Ingestion
        t0 = time.perf_counter()
        logger.info("[1/6] Running Section 1: Data Engineering & Ingestion...")
        data_bundle = run_data_engineering()
        stage_times["1_data_engineering_sec"] = round(time.perf_counter() - t0, 2)

        # Section 2: Feature Engineering
        t0 = time.perf_counter()
        logger.info("[2/6] Running Section 2: Feature Engineering...")
        customer_features = run_feature_engineering(
            customers=data_bundle.customers,
            products=data_bundle.products,
            enriched_tx=data_bundle.enriched_transactions,
        )
        stage_times["2_feature_engineering_sec"] = round(time.perf_counter() - t0, 2)

        # Section 3: Customer Segmentation
        t0 = time.perf_counter()
        logger.info("[3/6] Running Section 3: Customer Segmentation...")
        seg_result = run_segmentation(customer_features)
        stage_times["3_segmentation_sec"] = round(time.perf_counter() - t0, 2)

        # Section 4: Churn Prediction
        t0 = time.perf_counter()
        logger.info("[4/6] Running Section 4: Churn Prediction...")
        churn_result = run_churn_prediction(
            customer_features=customer_features,
            churn_labels=data_bundle.churn_labels,
            customer_segments=seg_result.customer_segments,
        )
        stage_times["4_churn_prediction_sec"] = round(time.perf_counter() - t0, 2)

        # Section 5: Next-Month Spend Forecast
        t0 = time.perf_counter()
        logger.info("[5/6] Running Section 5: Next-Month Spend Forecast...")
        forecast_result = run_spend_forecast(
            customers=data_bundle.customers,
            products=data_bundle.products,
            enriched_tx=data_bundle.enriched_transactions,
        )
        stage_times["5_spend_forecast_sec"] = round(time.perf_counter() - t0, 2)

        # Section 6: Market Basket Analysis
        t0 = time.perf_counter()
        logger.info("[6/6] Running Section 6: Market Basket Analysis...")
        basket_result = run_market_basket_analysis(
            enriched_tx=data_bundle.enriched_transactions,
            products=data_bundle.products,
        )
        stage_times["6_market_basket_sec"] = round(time.perf_counter() - t0, 2)

        total_time = round(time.perf_counter() - t_start, 2)

        # Persist machine-readable run summary
        summary = {
            "random_seed": config.RANDOM_SEED,
            "total_runtime_sec": total_time,
            "stage_runtimes_sec": stage_times,
            "data": {
                "churn_source_file": config.CHURN_LABEL_PATH.name,
                "customers": int(len(data_bundle.customers)),
                "products": int(len(data_bundle.products)),
                "transactions": int(len(data_bundle.enriched_transactions)),
                "invoices": int(data_bundle.enriched_transactions["invoice_id"].nunique()),
                "total_revenue_usd": round(float(data_bundle.enriched_transactions["line_revenue"].sum()), 2),
                "total_profit_usd": round(float(data_bundle.enriched_transactions["line_profit"].sum()), 2),
                "non_purchasers": int(customer_features["is_non_purchaser"].sum()),
                "date_min": str(data_bundle.enriched_transactions["order_date"].min().date()),
                "date_max": str(data_bundle.enriched_transactions["order_date"].max().date()),
            },
            "segmentation": {
                "best_k": seg_result.best_k,
                "best_silhouette_score": round(seg_result.best_silhouette, 4),
                "active_only_silhouette_selected_k": seg_result.active_only_silhouette,
                "active_only_ch_selected_k": seg_result.active_only_ch,
                "active_only_db_selected_k": seg_result.active_only_db,
                "active_core_best_k": seg_result.active_core_best_k,
                "active_core_best_silhouette": seg_result.active_core_best_silhouette,
                "segments": seg_result.profiles_df[["segment_label", "customer_count", "customer_share_pct"]].to_dict(orient="records"),
            },
            "churn_prediction": {
                "best_model": churn_result.best_model_name,
                "test_roc_auc": churn_result.best_test_roc_auc,
                "roc_auc_95_ci": [churn_result.roc_auc_ci_low, churn_result.roc_auc_ci_high],
                "operational_model_refit_n": int(len(customer_features)),
                "operational_ranking_exposes_actual_churned": "actual_churned" in churn_result.risk_ranking.columns,
                "top_3_drivers": churn_result.feature_importance.head(3)["feature"].tolist(),
                "risk_tier_counts": churn_result.risk_ranking["risk_tier"].value_counts().to_dict(),
                "high_risk_non_purchasers": int(
                    ((churn_result.risk_ranking["risk_tier"] == "High") & (churn_result.risk_ranking["is_non_purchaser"] == 1)).sum()
                ),
                "high_risk_active_buyers": int(
                    ((churn_result.risk_ranking["risk_tier"] == "High") & (churn_result.risk_ranking["is_non_purchaser"] == 0)).sum()
                ),
            },
            "spend_forecast": {
                "cutoff_date": forecast_result.cutoff_date,
                "target_month": forecast_result.target_month,
                "best_model": forecast_result.best_model_name,
                "test_mae_usd": forecast_result.best_test_mae,
                "test_rmse_usd": forecast_result.best_test_rmse,
                "test_r2": forecast_result.best_test_r2,
                "actual_target_total_usd": forecast_result.actual_total_dec,
                "predicted_all_customers_total_usd": forecast_result.predicted_total_all,
            },
            "market_basket": {
                "n_invoices": basket_result.n_invoices,
                "category_rules_found": int(len(basket_result.category_rules)),
                "product_rules_found": int(len(basket_result.product_rules)),
                "top_category_rule": (
                    basket_result.category_rules.iloc[0]["rule"]
                    if not basket_result.category_rules.empty else None
                ),
                "top_product_rule": (
                    basket_result.product_rules.iloc[0]["rule"]
                    if not basket_result.product_rules.empty else None
                ),
            },
            "artifacts": {
                "summary_json": str(config.SUMMARY_JSON_PATH),
                "log_file": str(config.PIPELINE_LOG_PATH),
                "models_dir": str(config.MODELS_DIR),
                "csv_dir": str(config.CSV_DIR),
                "images_dir": str(config.IMAGES_DIR),
            },
        }

        with open(config.SUMMARY_JSON_PATH, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

        logger.info("=" * 72)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY IN %.2f SECONDS", total_time)
        logger.info("Summary JSON : %s", config.SUMMARY_JSON_PATH)
        logger.info("=" * 72)

        _print_dashboard(
            data_bundle=data_bundle,
            seg_result=seg_result,
            churn_result=churn_result,
            forecast_result=forecast_result,
            basket_result=basket_result,
            total_time=total_time,
        )
        return 0

    except Exception as exc:
        logger.exception("Pipeline failed with unexpected error: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
