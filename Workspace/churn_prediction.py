from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import config

logger = logging.getLogger(__name__)


@dataclass
class ChurnResult:

    best_model_name: str
    cv_results: pd.DataFrame
    test_metrics: pd.DataFrame
    threshold_metrics: pd.DataFrame
    best_test_roc_auc: float
    roc_auc_ci_low: float
    roc_auc_ci_high: float
    feature_importance: pd.DataFrame
    risk_ranking: pd.DataFrame
    pipeline: Pipeline


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    ordinal_cols = ["membership_tier"]
    nominal_cols = ["gender", "city", "dominant_category"]
    numeric_cols = [c for c in X.columns if c not in ordinal_cols + nominal_cols]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "ord",
                OrdinalEncoder(
                    categories=[config.MEMBERSHIP_TIER_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ordinal_cols,
            ),
            (
                "nom",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                nominal_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _get_candidate_models() -> Dict[str, object]:
    return {
        "Baseline (Dummy Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=1.0,
            random_state=config.RANDOM_SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=config.RANDOM_SEED,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.85,
            random_state=config.RANDOM_SEED,
        ),
    }


def _bootstrap_roc_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_iters: int = 500,
    seed: int = 42,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    aucs: List[float] = []
    n = len(y_true)
    for _ in range(n_iters):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(float(roc_auc_score(y_true[idx], y_prob[idx])))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def _assign_risk_tier(prob: float) -> str:
    if prob >= config.CHURN_RISK_TIERS["High"]:
        return "High"
    if prob >= config.CHURN_RISK_TIERS["Medium"]:
        return "Medium"
    return "Low"


def _recommend_action(row: pd.Series) -> str:
    tier = row["risk_tier"]
    non_buy = int(row["is_non_purchaser"])
    if tier == "High" and non_buy == 1:
        return "First-order activation coupon + onboarding SMS/email"
    if tier == "High":
        return "Urgent win-back offer + personalized category bundle"
    if tier == "Medium" and non_buy == 1:
        return "Nudge with top-seller starter basket & free delivery"
    if tier == "Medium":
        return "Loyalty points reminder + cross-sell recommendation"
    return "Standard engagement & referral program"


def _plot_churn_diagnostics(
    fitted_pipelines: Dict[str, Pipeline],
    best_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feat_imp: pd.DataFrame,
    risk_df: pd.DataFrame,
) -> List[str]:
    plt.style.use(config.PLOT_STYLE)
    saved: List[str] = []

    # Chart 6: ROC Curve & Precision-Recall Curve across all candidates
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12.6, 5.2))
    palette = {
        "Baseline (Dummy Most Frequent)": config.PALETTE_MUTED,
        "Logistic Regression": config.PALETTE_SECONDARY,
        "Random Forest": config.PALETTE_SUCCESS,
        "Gradient Boosting": config.PALETTE_ACCENT,
    }
    for name, pipe in fitted_pipelines.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_val = roc_auc_score(y_test, y_prob)
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        pr_val = average_precision_score(y_test, y_prob)
        lw = 2.6 if name == best_name else 1.7
        ls = "--" if "Baseline" in name else "-"
        tag = " [BEST]" if name == best_name else ""
        ax_roc.plot(fpr, tpr, label=f"{name}{tag} (AUC={roc_val:.3f})",
                    color=palette.get(name, "#333333"), linewidth=lw, linestyle=ls)
        ax_pr.plot(rec, prec, label=f"{name}{tag} (AP={pr_val:.3f})",
                   color=palette.get(name, "#333333"), linewidth=lw, linestyle=ls)

    ax_roc.plot([0, 1], [0, 1], "k:", linewidth=1, alpha=0.5)
    ax_roc.set_title("ROC Curves (Held-Out Test Set)", fontsize=11.5, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate", fontsize=10, fontweight="bold")
    ax_roc.set_ylabel("True Positive Rate", fontsize=10, fontweight="bold")
    ax_roc.legend(loc="lower right", fontsize=8.3, frameon=True)

    prevalence = float(y_test.mean())
    ax_pr.axhline(prevalence, color="k", linestyle=":", linewidth=1, alpha=0.5,
                  label=f"Prevalence ({prevalence:.2f})")
    ax_pr.set_title("Precision-Recall Curves (Held-Out Test Set)", fontsize=11.5, fontweight="bold")
    ax_pr.set_xlabel("Recall", fontsize=10, fontweight="bold")
    ax_pr.set_ylabel("Precision", fontsize=10, fontweight="bold")
    ax_pr.legend(loc="lower left", fontsize=8.3, frameon=True)

    fig.suptitle("Churn Classifier Comparison on Held-Out Customers", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p6 = config.IMAGES_DIR / "06_churn_model_comparison_roc_pr.png"
    fig.savefig(p6, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p6))

    # Chart 7: Confusion Matrix + Calibration Curve (Best Model)
    best_pipe = fitted_pipelines[best_name]
    y_pred = best_pipe.predict(X_test)
    y_prob = best_pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    fig, (ax_cm, ax_cal) = plt.subplots(1, 2, figsize=(11.8, 4.9))
    im = ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Retained (0)", "Churned (1)"], fontsize=9.5)
    ax_cm.set_yticklabels(["Retained (0)", "Churned (1)"], fontsize=9.5)
    ax_cm.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")
    ax_cm.set_ylabel("Actual Label", fontsize=10, fontweight="bold")
    ax_cm.set_title(f"Confusion Matrix — {best_name}", fontsize=11.2, fontweight="bold")
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / cm[i].sum() * 100.0
            color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
            ax_cm.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)",
                       ha="center", va="center", color=color, fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    # Calibration curve using numpy bins
    bin_edges = np.linspace(0.0, 1.0, 9)
    bin_ids = np.clip(np.digitize(y_prob, bin_edges[1:-1], right=False), 0, 7)
    prob_true, prob_pred = [], []
    for b in range(8):
        mask = bin_ids == b
        if mask.any():
            prob_true.append(float(np.mean(y_test.values[mask])))
            prob_pred.append(float(np.mean(y_prob[mask])))
    ax_cal.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
    ax_cal.plot(prob_pred, prob_true, marker="o", linewidth=2.2,
                color=config.PALETTE_PRIMARY, label=best_name)
    ax_cal.set_title("Probability Calibration Curve (Test Set)", fontsize=11.2, fontweight="bold")
    ax_cal.set_xlabel("Mean Predicted Churn Probability", fontsize=10, fontweight="bold")
    ax_cal.set_ylabel("Observed Churn Rate", fontsize=10, fontweight="bold")
    ax_cal.legend(loc="upper left", frameon=True, fontsize=9)

    fig.suptitle("Selected Churn Model Diagnostics", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p7 = config.IMAGES_DIR / "07_churn_confusion_matrix_calibration.png"
    fig.savefig(p7, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p7))

    # Chart 8: Top 15 Churn Drivers (Permutation Importance on Held-Out Test Set)
    top_fi = feat_imp.head(15).sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    colors = [
        config.PALETTE_ACCENT if v > 0 else config.PALETTE_MUTED
        for v in top_fi["importance_mean"]
    ]
    ax.barh(top_fi["feature"], top_fi["importance_mean"],
            xerr=top_fi["importance_std"], color=colors, capsize=3, height=0.68)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("Mean Drop in Test ROC-AUC When Permuted (±1 SD)", fontsize=10, fontweight="bold")
    ax.set_title(f"Top 15 Churn Drivers — Permutation Importance ({best_name})",
                 fontsize=12.5, fontweight="bold", pad=10)
    fig.tight_layout()
    p8 = config.IMAGES_DIR / "08_churn_feature_importance.png"
    fig.savefig(p8, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p8))

    # Chart 9: Churn Risk Distribution & Tier Counts
    fig, (ax_h, ax_t) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    ax_h.hist(risk_df["churn_probability"], bins=25, color=config.PALETTE_PRIMARY,
              edgecolor="white", alpha=0.88)
    ax_h.axvline(config.CHURN_RISK_TIERS["High"], color=config.PALETTE_DANGER,
                 linestyle="--", linewidth=1.8, label=f"High Risk (>= {config.CHURN_RISK_TIERS['High']:.2f})")
    ax_h.axvline(config.CHURN_RISK_TIERS["Medium"], color=config.PALETTE_WARNING,
                 linestyle="--", linewidth=1.8, label=f"Medium Risk (>= {config.CHURN_RISK_TIERS['Medium']:.2f})")
    ax_h.set_title("Customer Churn Probability Distribution", fontsize=11.5, fontweight="bold")
    ax_h.set_xlabel("Predicted Churn Probability", fontsize=10, fontweight="bold")
    ax_h.set_ylabel("Number of Customers", fontsize=10, fontweight="bold")
    ax_h.legend(frameon=True, fontsize=8.8)

    tier_order = ["High", "Medium", "Low"]
    tier_counts = risk_df["risk_tier"].value_counts().reindex(tier_order, fill_value=0)
    tier_colors = [config.PALETTE_DANGER, config.PALETTE_WARNING, config.PALETTE_SUCCESS]
    bars = ax_t.bar(tier_order, tier_counts.values, color=tier_colors, width=0.58)
    for bar, val in zip(bars, tier_counts.values):
        ax_t.text(bar.get_x() + bar.get_width() / 2, val + max(tier_counts.values) * 0.02,
                  f"{val}\n({val / len(risk_df) * 100:.1f}%)",
                  ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax_t.set_ylim(0, max(tier_counts.values) * 1.22)
    ax_t.set_title("Customers by Churn Risk Tier", fontsize=11.5, fontweight="bold")
    ax_t.set_ylabel("Number of Customers", fontsize=10, fontweight="bold")

    fig.suptitle("Retention Targeting Portfolio (All 2,000 Customers)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p9 = config.IMAGES_DIR / "09_churn_risk_distribution.png"
    fig.savefig(p9, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p9))

    return saved


def run_churn_prediction(
    customer_features: pd.DataFrame,
    churn_labels: pd.DataFrame,
    customer_segments: pd.DataFrame | None = None,
) -> ChurnResult:
    data = customer_features.merge(churn_labels, on="customer_id", how="inner")
    feature_cols = [c for c in customer_features.columns if c != "customer_id"]

    X = data[feature_cols].copy()
    y = data["churned"].astype("int64").copy()

    # Stratified train/test split before preprocessing
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X,
        y,
        data["customer_id"],
        test_size=config.CHURN_TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_SEED,
    )
    logger.info(
        "Churn split: train=%d (pos=%.1f%%), test=%d (pos=%.1f%%)",
        len(X_train), y_train.mean() * 100.0, len(X_test), y_test.mean() * 100.0,
    )

    # Train and cross-validate candidate models
    cv = StratifiedKFold(
        n_splits=config.CHURN_CV_FOLDS,
        shuffle=True,
        random_state=config.RANDOM_SEED,
    )
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": make_scorer(f1_score, zero_division=0),
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "accuracy": "accuracy",
    }

    cv_rows: List[Dict[str, object]] = []
    test_rows: List[Dict[str, object]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}

    for name, estimator in _get_candidate_models().items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(X_train)),
                ("classifier", estimator),
            ]
        )
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
        )
        cv_rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
                "cv_roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
                "cv_pr_auc_mean": round(float(scores["test_pr_auc"].mean()), 4),
                "cv_f1_mean": round(float(scores["test_f1"].mean()), 4),
                "cv_precision_mean": round(float(scores["test_precision"].mean()), 4),
                "cv_recall_mean": round(float(scores["test_recall"].mean()), 4),
                "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            }
        )

        # Fit on train split and score test split
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        ci_lo, ci_hi = _bootstrap_roc_auc_ci(
            y_test.values, y_prob, n_iters=config.CHURN_BOOTSTRAP_ITERS, seed=config.RANDOM_SEED
        )

        test_rows.append(
            {
                "model": name,
                "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
                "roc_auc_ci_95_low": round(ci_lo, 4),
                "roc_auc_ci_95_high": round(ci_hi, 4),
                "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
                "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            }
        )

    cv_results = pd.DataFrame(cv_rows).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)
    test_metrics = pd.DataFrame(test_rows).sort_values("test_roc_auc", ascending=False).reset_index(drop=True)

    # Pick best model by CV ROC-AUC
    real_cv = cv_results[~cv_results["model"].str.contains("Baseline")]
    best_model_name = str(real_cv.iloc[0]["model"])
    best_pipeline = fitted_pipelines[best_model_name]

    best_test_row = test_metrics[test_metrics["model"] == best_model_name].iloc[0]
    best_test_auc = float(best_test_row["test_roc_auc"])
    ci_low = float(best_test_row["roc_auc_ci_95_low"])
    ci_high = float(best_test_row["roc_auc_ci_95_high"])

    logger.info(
        "Selected best churn model: %s | CV ROC-AUC=%.4f | Test ROC-AUC=%.4f (95%% CI: %.4f–%.4f)",
        best_model_name,
        float(real_cv.iloc[0]["cv_roc_auc_mean"]),
        best_test_auc,
        ci_low,
        ci_high,
    )

    # Test metrics across operational thresholds
    y_test_prob = best_pipeline.predict_proba(X_test)[:, 1]
    thr_rows: List[Dict[str, object]] = []
    for thr in config.CHURN_EVAL_THRESHOLDS:
        yp_thr = (y_test_prob >= thr).astype(int)
        thr_rows.append(
            {
                "threshold": float(thr),
                "test_flagged_count": int(yp_thr.sum()),
                "test_flagged_pct": round(float(yp_thr.mean() * 100.0), 2),
                "test_non_purchasers_flagged": int(((yp_thr == 1) & (X_test["is_non_purchaser"].values == 1)).sum()),
                "test_active_buyers_flagged": int(((yp_thr == 1) & (X_test["is_non_purchaser"].values == 0)).sum()),
                "test_precision": round(float(precision_score(y_test, yp_thr, zero_division=0)), 4),
                "test_recall": round(float(recall_score(y_test, yp_thr, zero_division=0)), 4),
                "test_f1": round(float(f1_score(y_test, yp_thr, zero_division=0)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, y_test_prob)), 4),
                "test_pr_auc": round(float(average_precision_score(y_test, y_test_prob)), 4),
            }
        )
    threshold_metrics = pd.DataFrame(thr_rows)
    threshold_metrics.to_csv(config.CSV_DIR / "churn_threshold_metrics.csv", index=False)

    # Save held-out test predictions for auditing
    test_preds_df = pd.DataFrame(
        {
            "customer_id": id_test.values,
            "actual_churned": y_test.values,
            "churn_probability": np.round(y_test_prob, 6),
            "is_non_purchaser": X_test["is_non_purchaser"].values,
            "risk_tier": [_assign_risk_tier(p) for p in y_test_prob],
        }
    ).sort_values("churn_probability", ascending=False).reset_index(drop=True)
    test_preds_df.to_csv(config.CSV_DIR / "churn_test_predictions.csv", index=False)

    # Permutation importance on held-out test set
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
    )
    feat_imp = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "importance_mean": np.round(perm.importances_mean, 5),
                "importance_std": np.round(perm.importances_std, 5),
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    # Refit selected model on all 2,000 customers for operational scoring
    operational_pipeline = clone(best_pipeline)
    operational_pipeline.fit(X, y)
    full_probs = operational_pipeline.predict_proba(X)[:, 1]

    risk_df = pd.DataFrame(
        {
            "customer_id": data["customer_id"],
            "churn_probability": np.round(full_probs, 6),
            "is_non_purchaser": data["is_non_purchaser"].values,
            "outreach_cohort": [
                "Non-Purchaser Activation" if flag == 1 else "Active-Buyer Retention"
                for flag in data["is_non_purchaser"].values
            ],
            "tenure_days": data["tenure_days"].values,
            "avg_order_value": data["avg_order_value"].values,
            "n_distinct_categories": data["n_distinct_categories"].values,
            "membership_tier": data["membership_tier"].astype(str).values,
            "dominant_category": data["dominant_category"].astype(str).values,
        }
    )
    if customer_segments is not None:
        risk_df = risk_df.merge(
            customer_segments[["customer_id", "segment_label"]],
            on="customer_id",
            how="left",
        )
    risk_df["risk_tier"] = risk_df["churn_probability"].apply(_assign_risk_tier)
    risk_df["recommended_action"] = risk_df.apply(_recommend_action, axis=1)
    risk_df = risk_df.sort_values("churn_probability", ascending=False).reset_index(drop=True)
    risk_df.insert(0, "risk_rank", np.arange(1, len(risk_df) + 1))

    # Save model and CSV outputs
    joblib.dump(operational_pipeline, config.MODEL_PATHS["churn_pipeline"])
    cv_results.to_csv(config.CSV_DIR / "churn_cv_results.csv", index=False)
    test_metrics.to_csv(config.CSV_DIR / "churn_test_metrics.csv", index=False)
    feat_imp.to_csv(config.CSV_DIR / "churn_feature_importance.csv", index=False)
    risk_df.to_csv(config.CSV_DIR / "churn_risk_ranking.csv", index=False)

    _plot_churn_diagnostics(fitted_pipelines, best_model_name, X_test, y_test, feat_imp, risk_df)

    logger.info(
        "Operational churn ranking refit on full eligible base (n=%d); "
        "actual_churned excluded from churn_risk_ranking.csv",
        len(X),
    )
    return ChurnResult(
        best_model_name=best_model_name,
        cv_results=cv_results,
        test_metrics=test_metrics,
        threshold_metrics=threshold_metrics,
        best_test_roc_auc=best_test_auc,
        roc_auc_ci_low=ci_low,
        roc_auc_ci_high=ci_high,
        feature_importance=feat_imp,
        risk_ranking=risk_df,
        pipeline=operational_pipeline,
    )
