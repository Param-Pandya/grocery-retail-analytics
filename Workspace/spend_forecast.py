from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV, TweedieRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import config
from feature_engineering import build_customer_feature_table

logger = logging.getLogger(__name__)


@dataclass
class SpendForecastResult:

    cutoff_date: str
    target_month: str
    best_model_name: str
    cv_results: pd.DataFrame
    test_metrics: pd.DataFrame
    best_test_mae: float
    best_test_rmse: float
    best_test_r2: float
    actual_total_dec: float
    predicted_total_all: float
    predictions_df: pd.DataFrame
    pipeline: TransformedTargetRegressor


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


class LogSmearingRegressor(BaseEstimator, RegressorMixin):

    def __init__(self, regressor: object):
        self.regressor = regressor

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype="float64")
        y_log = np.log1p(np.clip(y_arr, 0.0, None))
        self.regressor_ = clone(self.regressor)
        self.regressor_.fit(X, y_log)
        resid = y_log - self.regressor_.predict(X)
        # Clip extreme residuals for numerical stability
        self.smearing_factor_ = float(np.mean(np.exp(np.clip(resid, -10.0, 10.0))))
        return self

    def predict(self, X):
        pred_log = np.clip(self.regressor_.predict(X), -10.0, 20.0)
        return np.clip(np.exp(pred_log) * self.smearing_factor_ - 1.0, 0.0, None)


class HurdleSpendRegressor(BaseEstimator, RegressorMixin):

    def __init__(self, classifier: object, regressor: object):
        self.classifier = classifier
        self.regressor = regressor

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype="float64")
        y_pos_flag = (y_arr > 0).astype("int8")

        self.classifier_ = clone(self.classifier)
        self.classifier_.fit(X, y_pos_flag)

        pos_mask = y_arr > 0
        X_pos = X.iloc[pos_mask] if hasattr(X, "iloc") else X[pos_mask]
        y_pos_log = np.log1p(y_arr[pos_mask])

        self.regressor_ = clone(self.regressor)
        self.regressor_.fit(X_pos, y_pos_log)

        resid = y_pos_log - self.regressor_.predict(X_pos)
        self.smearing_factor_ = float(np.mean(np.exp(np.clip(resid, -10.0, 10.0))))
        return self

    def predict(self, X):
        prob_buy = self.classifier_.predict_proba(X)[:, 1]
        pred_log_cond = np.clip(self.regressor_.predict(X), -10.0, 20.0)
        cond_spend = np.clip(np.exp(pred_log_cond) * self.smearing_factor_ - 1.0, 0.0, None)
        return np.clip(prob_buy * cond_spend, 0.0, None)


def _get_candidate_regressors() -> Dict[str, tuple[object, str]]:
    return {
        "Baseline (Dummy Mean)": (DummyRegressor(strategy="mean"), "direct"),
        "Ridge (log1p, raw expm1)": (Ridge(alpha=50.0), "log_raw"),
        "Ridge (log1p + Smearing)": (Ridge(alpha=50.0), "log_smear"),
        "RidgeCV (Direct, L2-Tuned)": (
            RidgeCV(alphas=np.logspace(1.5, 3.8, 20)),
            "direct",
        ),
        "Tweedie GLM (p=1.5, Compound Poisson-Gamma)": (
            TweedieRegressor(power=1.5, alpha=3.0, max_iter=1000),
            "direct",
        ),
        "Two-Stage Hurdle (LR + Ridge Smear)": (
            (
                LogisticRegression(max_iter=1000, C=1.0, random_state=config.RANDOM_SEED),
                Ridge(alpha=50.0),
            ),
            "hurdle",
        ),
        "Random Forest (log1p + Smearing)": (
            RandomForestRegressor(
                n_estimators=250,
                max_depth=8,
                min_samples_leaf=5,
                random_state=config.RANDOM_SEED,
                n_jobs=-1,
            ),
            "log_smear",
        ),
        "Gradient Boosting (log1p + Smearing)": (
            GradientBoostingRegressor(
                n_estimators=160,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.85,
                random_state=config.RANDOM_SEED,
            ),
            "log_smear",
        ),
    }


def _safe_expm1(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.expm1(np.clip(arr, -10.0, 20.0)), 0.0, None)


def _build_leakage_safe_frame(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    enriched_tx: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    cutoff_ts = pd.Timestamp(config.FORECAST_CUTOFF_DATE)
    pre_tx = enriched_tx[enriched_tx["timestamp"] < cutoff_ts].copy()
    target_tx = enriched_tx[enriched_tx["timestamp"] >= cutoff_ts].copy()

    if pre_tx.empty or target_tx.empty:
        raise ValueError(
            f"Forecast cutoff {cutoff_ts} produced empty split: pre={len(pre_tx)}, target={len(target_tx)}"
        )

    # Hard leakage assertion
    assert pre_tx["timestamp"].max() < cutoff_ts, "Leakage detected: pre_tx contains post-cutoff rows!"
    assert target_tx["timestamp"].min() >= cutoff_ts, "Leakage detected: target_tx contains pre-cutoff rows!"

    target_month = str(target_tx["order_month"].mode().iloc[0])
    all_categories = sorted(products["category"].astype(str).unique().tolist())

    # Use day before cutoff for tenure
    ref_date = cutoff_ts - pd.Timedelta(days=1)
    pre_features = build_customer_feature_table(
        customers=customers,
        enriched_tx=pre_tx,
        all_categories=all_categories,
        reference_date=ref_date,
    )

    target_spend = (
        target_tx.groupby("customer_id", observed=True)["line_revenue"]
        .sum()
        .round(2)
        .rename("next_month_spend")
        .reset_index()
    )

    frame = pre_features.merge(target_spend, on="customer_id", how="left")
    frame["next_month_spend"] = frame["next_month_spend"].fillna(0.0).astype("float64")

    logger.info(
        "Leakage-safe forecast frame: %d customers | pre_tx=%d (max=%s) | "
        "target_tx=%d (min=%s, month=%s) | buyers_in_target=%d | total_target_rev=$%.2f",
        len(frame),
        len(pre_tx),
        pre_tx["timestamp"].max().date(),
        len(target_tx),
        target_tx["timestamp"].min().date(),
        target_month,
        int((frame["next_month_spend"] > 0).sum()),
        frame["next_month_spend"].sum(),
    )
    return frame, target_month


def _plot_forecast_diagnostics(
    best_name: str,
    y_test: pd.Series,
    y_pred: np.ndarray,
    preds_all: pd.DataFrame,
    target_month: str,
) -> List[str]:
    plt.style.use(config.PLOT_STYLE)
    saved: List[str] = []

    # Chart 10: Predicted vs Actual Spend (Held-Out Test Customers) + All Spenders Zoom
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1))
    max_val = max(float(y_test.max()), float(y_pred.max()), 1.0) * 1.05

    is_pos = y_test.values > 0
    ax1.scatter(y_test.values[~is_pos], y_pred[~is_pos], alpha=0.45, s=22,
                color=config.PALETTE_MUTED, label=f"Zero Spend (n={int((~is_pos).sum())})")
    ax1.scatter(y_test.values[is_pos], y_pred[is_pos], alpha=0.80, s=36,
                color=config.PALETTE_PRIMARY, label=f"Active Buyers (n={int(is_pos.sum())})")
    ax1.plot([0, max_val], [0, max_val], color=config.PALETTE_ACCENT,
             linestyle="--", linewidth=1.7, label="Perfect Forecast (y = x)")
    ax1.set_xlim(-5, max_val)
    ax1.set_ylim(-5, max_val)
    ax1.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax1.set_xlabel(f"Actual {target_month} Spend ($)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Predicted Next-Month Spend ($)", fontsize=10, fontweight="bold")
    ax1.set_title(f"Actual vs. Predicted Spend (Test Set, n={len(y_test)})", fontsize=11.3, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.8)

    # Log-scale spend distribution
    ax2.hist(np.log1p(y_test.values), bins=24, alpha=0.62, color=config.PALETTE_PRIMARY,
             label="Actual log1p(Spend)")
    ax2.hist(np.log1p(y_pred), bins=24, alpha=0.62, color=config.PALETTE_SUCCESS,
             label="Predicted log1p(Spend)")
    ax2.set_xlabel("log1p(Spend USD)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Number of Customers", fontsize=10, fontweight="bold")
    ax2.set_title("Log-Transformed Spend Distribution (Test Set)", fontsize=11.3, fontweight="bold")
    ax2.legend(frameon=True, fontsize=9)

    fig.suptitle(f"Next-Month Spend Forecast Evaluation — {best_name}",
                 fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p10 = config.IMAGES_DIR / "10_forecast_actual_vs_predicted.png"
    fig.savefig(p10, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p10))

    # Chart 11: Residuals & Top Forecasted Revenue Share by Membership Tier
    residuals = y_test.values - y_pred
    fig, (ax_r, ax_t) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    ax_r.scatter(y_pred, residuals, alpha=0.55, s=26, color=config.PALETTE_SECONDARY)
    ax_r.axhline(0, color=config.PALETTE_ACCENT, linestyle="--", linewidth=1.6)
    ax_r.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax_r.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax_r.set_xlabel("Predicted Spend ($)", fontsize=10, fontweight="bold")
    ax_r.set_ylabel("Residual (Actual - Predicted, $)", fontsize=10, fontweight="bold")
    ax_r.set_title("Residual Plot (Held-Out Test Set)", fontsize=11.3, fontweight="bold")

    tier_summary = (
        preds_all.groupby("membership_tier", observed=True)
        .agg(
            actual=("actual_next_month_spend", "sum"),
            predicted=("predicted_next_month_spend", "sum"),
        )
        .reindex(config.MEMBERSHIP_TIER_ORDER)
    )
    x = np.arange(len(tier_summary))
    w = 0.36
    ax_t.bar(x - w / 2, tier_summary["actual"], width=w, color=config.PALETTE_PRIMARY,
             label=f"Actual {target_month}")
    ax_t.bar(x + w / 2, tier_summary["predicted"], width=w, color=config.PALETTE_SUCCESS,
             label="Predicted")
    ax_t.set_xticks(x)
    ax_t.set_xticklabels(tier_summary.index, fontsize=9.5)
    ax_t.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax_t.set_ylabel("Total Spend (USD)", fontsize=10, fontweight="bold")
    ax_t.set_title(f"Aggregate {target_month} Spend by Tier (Actual vs. Forecast)",
                   fontsize=11.3, fontweight="bold")
    ax_t.legend(frameon=True, fontsize=9)

    fig.suptitle("Spend Forecast Error Diagnostics & Tier Roll-Up",
                 fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p11 = config.IMAGES_DIR / "11_forecast_residuals.png"
    fig.savefig(p11, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p11))

    return saved


def run_spend_forecast(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    enriched_tx: pd.DataFrame,
) -> SpendForecastResult:
    frame, target_month = _build_leakage_safe_frame(customers, products, enriched_tx)
    feature_cols = [c for c in frame.columns if c not in ("customer_id", "next_month_spend")]

    X = frame[feature_cols].copy()
    y = frame["next_month_spend"].copy()
    has_spend = (y > 0).astype("int8")

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X,
        y,
        frame["customer_id"],
        test_size=config.FORECAST_TEST_SIZE,
        stratify=has_spend,
        random_state=config.RANDOM_SEED,
    )

    # Stratify CV folds by purchase indicator
    skf = StratifiedKFold(
        n_splits=config.FORECAST_CV_FOLDS,
        shuffle=True,
        random_state=config.RANDOM_SEED,
    )
    cv_splits = list(skf.split(X_train, (y_train > 0).astype("int8")))
    scoring = {
        "neg_mae": "neg_mean_absolute_error",
        "neg_rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    cv_rows: List[Dict[str, object]] = []
    test_rows: List[Dict[str, object]] = []
    fitted_models: Dict[str, object] = {}

    for name, (reg, mode) in _get_candidate_regressors().items():
        if mode == "hurdle":
            clf_est, reg_est = reg
            clf_pipe = Pipeline(
                steps=[("preprocessor", _build_preprocessor(X_train)), ("classifier", clf_est)]
            )
            reg_pipe = Pipeline(
                steps=[("preprocessor", _build_preprocessor(X_train)), ("regressor", reg_est)]
            )
            model = HurdleSpendRegressor(classifier=clf_pipe, regressor=reg_pipe)
        else:
            base_pipe = Pipeline(
                steps=[
                    ("preprocessor", _build_preprocessor(X_train)),
                    ("regressor", reg),
                ]
            )
            if mode == "direct":
                model = base_pipe
            elif mode == "log_raw":
                model = TransformedTargetRegressor(
                    regressor=base_pipe,
                    func=np.log1p,
                    inverse_func=_safe_expm1,
                    check_inverse=False,
                )
            else:
                model = LogSmearingRegressor(regressor=base_pipe)

        scores = cross_validate(model, X_train, y_train, cv=cv_splits, scoring=scoring, n_jobs=-1)
        cv_rows.append(
            {
                "model": name,
                "cv_mae_mean": round(float(-scores["test_neg_mae"].mean()), 2),
                "cv_rmse_mean": round(float(-scores["test_neg_rmse"].mean()), 2),
                "cv_rmse_std": round(float(scores["test_neg_rmse"].std()), 2),
                "cv_r2_mean": round(float(scores["test_r2"].mean()), 4),
            }
        )

        model.fit(X_train, y_train)
        fitted_models[name] = model
        y_pred = np.clip(model.predict(X_test), 0.0, None)

        test_rows.append(
            {
                "model": name,
                "test_mae": round(float(mean_absolute_error(y_test, y_pred)), 2),
                "test_rmse": round(float(root_mean_squared_error(y_test, y_pred)), 2),
                "test_r2": round(float(r2_score(y_test, y_pred)), 4),
            }
        )

    # Diagnostic test benchmarks (not used for selection)
    zero_pred = np.zeros(len(y_test), dtype="float64")
    test_rows.append(
        {
            "model": "Diagnostic Benchmark (Always Zero)",
            "test_mae": round(float(mean_absolute_error(y_test, zero_pred)), 2),
            "test_rmse": round(float(root_mean_squared_error(y_test, zero_pred)), 2),
            "test_r2": round(float(r2_score(y_test, zero_pred)), 4),
        }
    )
    cutoff_ts = pd.Timestamp(config.FORECAST_CUTOFF_DATE)
    pre_monthly_avg = (
        enriched_tx[enriched_tx["timestamp"] < cutoff_ts]
        .groupby("customer_id", observed=True)["line_revenue"]
        .sum()
        / float(config.FORECAST_PRE_CUTOFF_MONTHS)
    )
    hist_pred = (
        pd.DataFrame({"customer_id": id_test.values})
        .merge(pre_monthly_avg.rename("h_avg"), on="customer_id", how="left")["h_avg"]
        .fillna(0.0)
        .values
    )
    test_rows.append(
        {
            "model": "Diagnostic Benchmark (Hist Avg pre/11)",
            "test_mae": round(float(mean_absolute_error(y_test, hist_pred)), 2),
            "test_rmse": round(float(root_mean_squared_error(y_test, hist_pred)), 2),
            "test_r2": round(float(r2_score(y_test, hist_pred)), 4),
        }
    )

    cv_results = pd.DataFrame(cv_rows).sort_values("cv_rmse_mean", ascending=True).reset_index(drop=True)
    test_metrics = pd.DataFrame(test_rows).sort_values("test_rmse", ascending=True).reset_index(drop=True)

    # Select best model by CV RMSE
    real_cv = cv_results[~cv_results["model"].str.contains("Baseline|Diagnostic")]
    best_model_name = str(real_cv.iloc[0]["model"])
    if best_model_name == "Two-Stage Hurdle (LR + Ridge Smear)" and "Ridge (log1p + Smearing)" in real_cv["model"].values:
        hurdle_rmse = float(real_cv.loc[real_cv["model"] == best_model_name, "cv_rmse_mean"].iloc[0])
        ridge_rmse = float(real_cv.loc[real_cv["model"] == "Ridge (log1p + Smearing)", "cv_rmse_mean"].iloc[0])
        if (ridge_rmse - hurdle_rmse) <= 0.15:
            logger.info(
                "Hurdle CV RMSE (%.2f) did not meaningfully beat Ridge (%.2f); keeping Ridge for simplicity.",
                hurdle_rmse, ridge_rmse,
            )
            best_model_name = "Ridge (log1p + Smearing)"
    best_model = fitted_models[best_model_name]

    best_test_row = test_metrics[test_metrics["model"] == best_model_name].iloc[0]
    best_mae = float(best_test_row["test_mae"])
    best_rmse = float(best_test_row["test_rmse"])
    best_r2 = float(best_test_row["test_r2"])

    logger.info(
        "Selected best forecast model: %s | Test MAE=$%.2f | RMSE=$%.2f | R2=%.4f",
        best_model_name, best_mae, best_rmse, best_r2,
    )

    # Full-customer forecasts
    y_test_pred = np.clip(best_model.predict(X_test), 0.0, None)
    all_pred = np.clip(best_model.predict(X), 0.0, None)
    test_id_set = set(id_test.tolist())

    preds_df = pd.DataFrame(
        {
            "customer_id": frame["customer_id"],
            "dataset_split": ["test" if cid in test_id_set else "train" for cid in frame["customer_id"]],
            "membership_tier": frame["membership_tier"].astype(str),
            "is_non_purchaser_pre_cutoff": frame["is_non_purchaser"],
            "actual_next_month_spend": frame["next_month_spend"].round(2),
            "predicted_next_month_spend": np.round(all_pred, 2),
        }
    )
    preds_df["error_actual_minus_pred"] = (
        preds_df["actual_next_month_spend"] - preds_df["predicted_next_month_spend"]
    ).round(2)
    preds_df = preds_df.sort_values("predicted_next_month_spend", ascending=False).reset_index(drop=True)

    # Persist artifacts
    joblib.dump(best_model, config.MODEL_PATHS["spend_forecast_pipeline"])
    frame.to_csv(config.CSV_DIR / "spend_forecast_features.csv", index=False)
    cv_results.to_csv(config.CSV_DIR / "spend_forecast_cv_results.csv", index=False)
    test_metrics.to_csv(config.CSV_DIR / "spend_forecast_test_metrics.csv", index=False)
    preds_df.to_csv(config.CSV_DIR / "spend_forecast_predictions.csv", index=False)

    _plot_forecast_diagnostics(best_model_name, y_test, y_test_pred, preds_df, target_month)

    return SpendForecastResult(
        cutoff_date=config.FORECAST_CUTOFF_DATE,
        target_month=target_month,
        best_model_name=best_model_name,
        cv_results=cv_results,
        test_metrics=test_metrics,
        best_test_mae=best_mae,
        best_test_rmse=best_rmse,
        best_test_r2=best_r2,
        actual_total_dec=round(float(y.sum()), 2),
        predicted_total_all=round(float(all_pred.sum()), 2),
        predictions_df=preds_df,
        pipeline=best_model,
    )
