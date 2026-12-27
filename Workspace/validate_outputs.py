from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split

WORKSPACE_DIR = Path(__file__).resolve().parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

import config  # noqa: E402


RESULTS: List[Tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(condition), detail))
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))


def main() -> int:
    # Raw datasets untouched & present
    cust = pd.read_csv(config.CUSTOMERS_PATH)
    prod = pd.read_csv(config.PRODUCTS_PATH)
    tx = pd.read_csv(config.TRANSACTIONS_PATH)
    ch = pd.read_csv(config.CHURN_LABEL_PATH)
    check(
        "raw_datasets_present_and_shaped",
        (len(cust) == 2000 and len(prod) == 600 and len(tx) == 5000 and len(ch) == 2000),
        f"cust={len(cust)}, prod={len(prod)}, tx={len(tx)}, churn={len(ch)}",
    )

    # Enriched transactions & sensitivity table
    enr = pd.read_csv(config.CSV_DIR / "enriched_transactions.csv")
    rev_diff = float((enr["line_revenue"] - (enr["quantity"] * enr["unit_price"]).round(2)).abs().max())
    cost_diff = float((enr["line_cost"] - (enr["quantity"] * enr["unit_cost"]).round(2)).abs().max())
    prof_diff = float((enr["line_profit"] - (enr["line_revenue"] - enr["line_cost"]).round(2)).abs().max())
    check("enriched_row_count", len(enr) == 5000, f"rows={len(enr)}")
    check("enriched_no_dup_inv_prod", int(enr.duplicated(["invoice_id", "product_id"]).sum()) == 0)
    check(
        "enriched_referential_integrity",
        len(set(enr["customer_id"]) - set(cust["customer_id"])) == 0
        and len(set(enr["product_id"]) - set(prod["product_id"])) == 0,
    )
    check(
        "enriched_math_exact",
        max(rev_diff, cost_diff, prof_diff) == 0.0,
        f"max_diff=({rev_diff}, {cost_diff}, {prof_diff})",
    )
    check(
        "enriched_sanity_bounds",
        bool((enr["quantity"] > 0).all() and (enr["unit_price"] > 0).all() and (enr["unit_cost"] >= 0).all()),
    )
    sens_path = config.CSV_DIR / "pre_signup_sensitivity_summary.csv"
    check("pre_signup_sensitivity_csv_exists", sens_path.exists())
    if sens_path.exists():
        sens = pd.read_csv(sens_path)
        check("pre_signup_sensitivity_rows", len(sens) == 2, f"rows={len(sens)}")

    # Feature engineering table (default read_csv NA safety + forbidden cols)
    cf = pd.read_csv(config.CSV_DIR / "customer_features.csv")
    check("customer_features_shape", cf.shape == (2000, 24), f"shape={cf.shape}")
    check("customer_features_unique_ids", cf["customer_id"].nunique() == 2000)
    check(
        "customer_features_zero_nulls_default_read",
        int(cf.isna().sum().sum()) == 0,
        f"nulls={int(cf.isna().sum().sum())}",
    )
    forbidden = set(config.FORBIDDEN_EXPOSED_FEATURES)
    leaked = sorted(set(c.lower() for c in cf.columns) & forbidden)
    check("customer_features_no_forbidden_fm_cols", len(leaked) == 0, f"leaked={leaked}")
    share_cols = [c for c in cf.columns if c.startswith("cat_share_")]
    act_sums = cf.loc[cf["is_non_purchaser"] == 0, share_cols].sum(axis=1)
    non_max = float(
        cf.loc[
            cf["is_non_purchaser"] == 1,
            ["avg_order_value", "avg_basket_size", "n_distinct_products", "n_distinct_categories", "category_hhi", "category_entropy"] + share_cols,
        ].abs().max().max()
    )
    check(
        "customer_features_share_sum_and_non_buyer_zeros",
        bool(act_sums.between(0.999, 1.001).all() and non_max == 0.0),
        f"active_sum=[{act_sums.min():.4f}, {act_sums.max():.4f}], non_buyer_max={non_max}",
    )

    # Segmentation diagnostics
    seg = pd.read_csv(config.CSV_DIR / "customer_segments.csv")
    seg_m = pd.read_csv(config.CSV_DIR / "segmentation_metrics.csv")
    seg_act_m = pd.read_csv(config.CSV_DIR / "segmentation_active_metrics.csv")
    check("segmentation_2000_unique", seg["customer_id"].nunique() == 2000 and len(seg) == 2000)
    check(
        "segmentation_reports_active_only_silhouette",
        "active_only_silhouette_selected_k" in seg_m.columns
        and seg_m["active_only_silhouette_selected_k"].notna().sum() == 1
        and len(seg_act_m) == len(config.KMEANS_K_RANGE),
    )

    # Churn prediction hygiene & threshold verification
    rk = pd.read_csv(config.CSV_DIR / "churn_risk_ranking.csv")
    tp = pd.read_csv(config.CSV_DIR / "churn_test_predictions.csv")
    tm_thr = pd.read_csv(config.CSV_DIR / "churn_threshold_metrics.csv")
    check("churn_ranking_2000_unique", len(rk) == 2000 and rk["customer_id"].nunique() == 2000)
    check(
        "churn_ranking_no_actual_churned_or_split",
        ("actual_churned" not in rk.columns) and ("dataset_split" not in rk.columns),
        f"cols_checked={('actual_churned' in rk.columns, 'dataset_split' in rk.columns)}",
    )
    check("churn_test_predictions_400_rows", len(tp) == 400 and tp["customer_id"].nunique() == 400)
    thr_ok = True
    for _, row in tm_thr.iterrows():
        thr = float(row["threshold"])
        yp = (tp["churn_probability"].values >= thr).astype(int)
        yt = tp["actual_churned"].values
        p = round(float(precision_score(yt, yp, zero_division=0)), 4)
        r = round(float(recall_score(yt, yp, zero_division=0)), 4)
        f = round(float(f1_score(yt, yp, zero_division=0)), 4)
        if not (np.isclose(p, row["test_precision"], atol=1e-3) and np.isclose(r, row["test_recall"], atol=1e-3) and np.isclose(f, row["test_f1"], atol=1e-3)):
            thr_ok = False
    check("churn_threshold_metrics_recompute_exact", thr_ok)
    auc_chk = float(roc_auc_score(tp["actual_churned"], tp["churn_probability"]))
    pr_chk = float(average_precision_score(tp["actual_churned"], tp["churn_probability"]))
    check("churn_test_auc_valid", 0.5 < auc_chk <= 1.0 and 0.5 < pr_chk <= 1.0, f"AUC={auc_chk:.4f}, PR={pr_chk:.4f}")

    # Spend forecast leakage-safety & one-row-per-customer
    ff = pd.read_csv(config.CSV_DIR / "spend_forecast_features.csv")
    fp = pd.read_csv(config.CSV_DIR / "spend_forecast_predictions.csv")
    ftm = pd.read_csv(config.CSV_DIR / "spend_forecast_test_metrics.csv")
    check("forecast_one_row_per_customer_2000", len(ff) == 2000 and ff["customer_id"].nunique() == 2000)
    check("forecast_no_nulls_default_read", int(ff.isna().sum().sum()) == 0)
    check("forecast_no_churned_leak", "churned" not in ff.columns)
    enr["ts"] = pd.to_datetime(enr["timestamp"])
    dec_sum = enr[enr["ts"] >= config.FORECAST_CUTOFF_DATE].groupby("customer_id")["line_revenue"].sum().round(2)
    t_chk = ff[["customer_id", "next_month_spend"]].merge(dec_sum.rename("dec_chk"), on="customer_id", how="left")
    t_chk["dec_chk"] = t_chk["dec_chk"].fillna(0.0)
    t_diff = float((t_chk["next_month_spend"] - t_chk["dec_chk"]).abs().max())
    check("forecast_target_exact_dec_2025", t_diff == 0.0, f"max_diff={t_diff}")
    check(
        "forecast_predictions_valid_non_negative",
        len(fp) == 2000 and int(fp.isna().sum().sum()) == 0 and bool((fp["predicted_next_month_spend"] >= 0).all()),
    )
    check(
        "forecast_includes_zero_and_hist_benchmarks",
        ftm["model"].str.contains("Always Zero").any() and ftm["model"].str.contains("Hist Avg").any(),
    )

    # Persisted models load cleanly (+ smearing factor train-only check)
    loaded = {}
    all_loaded = True
    for key, path in config.MODEL_PATHS.items():
        try:
            loaded[key] = joblib.load(path)
        except Exception as exc:
            all_loaded = False
            print(f"       Failed loading {path.name}: {exc}")
    check("all_four_models_load_cleanly", all_loaded and len(loaded) == 4, f"loaded={list(loaded.keys())}")

    if "spend_forecast_pipeline" in loaded:
        fc_model = loaded["spend_forecast_pipeline"]
        if hasattr(fc_model, "named_steps") and "regressor" in fc_model.named_steps:
            reg = fc_model.named_steps["regressor"]
            alpha_val = getattr(reg, "alpha_", None)
            is_ridgecv = type(reg).__name__ == "RidgeCV"
            check(
                "forecast_model_is_ridgecv_expected_alpha",
                bool(
                    is_ridgecv
                    and alpha_val is not None
                    and np.isfinite(alpha_val)
                    and alpha_val > 0
                    and np.isclose(alpha_val, 1184.91, rtol=0.05)
                ),
                f"regressor={type(reg).__name__}, alpha_={float(alpha_val):.2f}" if alpha_val is not None else f"regressor={type(reg).__name__}",
            )
        elif hasattr(fc_model, "smearing_factor_") and not hasattr(fc_model, "classifier_"):
            X_ff = ff.drop(columns=["customer_id", "next_month_spend"])
            y_ff = ff["next_month_spend"]
            X_tr, _, y_tr, _ = train_test_split(
                X_ff, y_ff, test_size=config.FORECAST_TEST_SIZE,
                stratify=(y_ff > 0).astype("int8"), random_state=config.RANDOM_SEED,
            )
            p_tr_log = fc_model.regressor_.predict(X_tr)
            s_chk = float(np.mean(np.exp(np.clip(np.log1p(y_tr.values) - p_tr_log, -10.0, 10.0))))
            check(
                "forecast_smearing_factor_train_only",
                bool(np.isclose(fc_model.smearing_factor_, s_chk, atol=1e-6)),
                f"saved={fc_model.smearing_factor_:.6f}, train_only={s_chk:.6f}",
            )

    # Market basket matrices & rules exactness
    bc = pd.read_csv(config.CSV_DIR / "basket_matrix_category.csv", index_col=0)
    bp = pd.read_csv(config.CSV_DIR / "basket_matrix_product.csv", index_col=0)
    rc = pd.read_csv(config.CSV_DIR / "association_rules_category.csv")
    rp = pd.read_csv(config.CSV_DIR / "association_rules_product.csv")
    check("basket_matrix_shapes", bc.shape == (1442, 10) and bp.shape == (1442, 600), f"cat={bc.shape}, prod={bp.shape}")
    check(
        "basket_rules_have_counts_and_tier",
        all(c in rc.columns for c in ["co_occurrence_count", "strength_tier"])
        and all(c in rp.columns for c in ["co_occurrence_count", "strength_tier"]),
    )
    # Verify formulas on top rule in each table
    m_p = (bc["Meat"] > 0) & (bc["Pantry"] > 0)
    pr_p = bc["Produce"] > 0
    c_sup = (m_p & pr_p).mean()
    c_conf = (m_p & pr_p).sum() / m_p.sum()
    c_lift = c_conf / pr_p.mean()
    top_c = rc[rc["rule"].str.startswith("Meat + Pantry")].iloc[0]
    check(
        "basket_category_rule_math_exact",
        np.isclose(c_sup, top_c["support"], atol=1e-4)
        and np.isclose(c_conf, top_c["confidence"], atol=1e-4)
        and np.isclose(c_lift, top_c["lift"], atol=1e-4),
    )

    # Summary JSON & EDA distribution chart present and consistent
    eda_dist_path = config.IMAGES_DIR / "02b_eda_distributions_and_outliers.png"
    check("eda_distributions_chart_exists", eda_dist_path.exists() and eda_dist_path.stat().st_size > 20_000)
    summary = json.loads(config.SUMMARY_JSON_PATH.read_text(encoding="utf-8"))
    check(
        "summary_matches_csv_headline_metrics",
        summary["data"]["transactions"] == len(enr)
        and summary["churn_prediction"]["operational_ranking_exposes_actual_churned"] is False
        and np.isclose(summary["spend_forecast"]["actual_target_total_usd"], float(ff["next_month_spend"].sum()), atol=0.05),
    )

    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print("-" * 72)
    print(f"VALIDATION SUMMARY: {n_pass}/{len(RESULTS)} checks PASSED, {n_fail} FAILED")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
