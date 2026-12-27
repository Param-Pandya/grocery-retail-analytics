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
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import config

logger = logging.getLogger(__name__)


@dataclass
class SegmentationResult:

    best_k: int
    best_silhouette: float
    active_only_silhouette: float
    active_only_ch: float
    active_only_db: float
    active_core_best_k: int
    active_core_best_silhouette: float
    metrics_df: pd.DataFrame
    active_metrics_df: pd.DataFrame
    profiles_df: pd.DataFrame
    customer_segments: pd.DataFrame
    preprocessor: ColumnTransformer
    model: KMeans


def _build_preprocessor(feature_df: pd.DataFrame) -> Tuple[ColumnTransformer, List[str]]:
    # Numeric clustering features
    numeric_cols = [
        "age",
        "tenure_days",
        "avg_order_value",
        "avg_basket_size",
        "n_distinct_products",
        "n_distinct_categories",
        "category_hhi",
        "category_entropy",
        "is_non_purchaser",
    ]
    cat_share_cols = sorted([c for c in feature_df.columns if c.startswith("cat_share_")])
    ordinal_cols = ["membership_tier"]
    # Compact categorical feature for clustering
    nominal_cols = ["dominant_category"]

    all_used_cols = numeric_cols + cat_share_cols + ordinal_cols + nominal_cols

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols + cat_share_cols),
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
    return preprocessor, all_used_cols


def _select_optimal_kmeans(
    X_processed: np.ndarray,
) -> Tuple[KMeans, int, float, pd.DataFrame]:
    rows: List[Dict[str, float]] = []
    fitted_models: Dict[int, KMeans] = {}

    for k in config.KMEANS_K_RANGE:
        km = KMeans(
            n_clusters=k,
            n_init=config.KMEANS_N_INIT,
            max_iter=config.KMEANS_MAX_ITER,
            random_state=config.RANDOM_SEED,
        )
        labels = km.fit_predict(X_processed)
        sil = float(silhouette_score(X_processed, labels))
        ch = float(calinski_harabasz_score(X_processed, labels))
        db = float(davies_bouldin_score(X_processed, labels))

        rows.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(sil, 4),
                "calinski_harabasz": round(ch, 2),
                "davies_bouldin": round(db, 4),
            }
        )
        fitted_models[k] = km
        logger.info("KMeans k=%2d | silhouette=%.4f | inertia=%.1f | DB=%.3f", k, sil, km.inertia_, db)

    metrics_df = pd.DataFrame(rows)
    best_row = metrics_df.loc[metrics_df["silhouette_score"].idxmax()]
    best_k = int(best_row["k"])
    best_sil = float(best_row["silhouette_score"])
    best_model = fitted_models[best_k]

    logger.info("Selected optimal k=%d (silhouette=%.4f)", best_k, best_sil)
    return best_model, best_k, best_sil, metrics_df


def _assign_business_labels(profiles_df: pd.DataFrame) -> Dict[int, str]:
    labels_map: Dict[int, str] = {}
    used_names: Dict[str, int] = {}

    active = profiles_df[profiles_df["non_purchaser_pct"] < 50.0].copy()
    if not active.empty:
        max_breadth_cid = int(active.loc[active["n_distinct_categories_mean"].idxmax(), "cluster_id"])
        q70_aov = float(active["avg_order_value_mean"].quantile(0.70))
        q35_aov = float(active["avg_order_value_mean"].quantile(0.35))
        med_cats = float(active["n_distinct_categories_mean"].median())
    else:
        max_breadth_cid = -1
        q70_aov = q35_aov = med_cats = 0.0

    # Label highest-value clusters first
    ordered = profiles_df.sort_values(
        ["non_purchaser_pct", "avg_order_value_mean"], ascending=[True, False]
    )
    for _, row in ordered.iterrows():
        cid = int(row["cluster_id"])
        non_buy = float(row["non_purchaser_pct"])
        aov = float(row["avg_order_value_mean"])
        cats = float(row["n_distinct_categories_mean"])
        dom_cat = str(row["top_dominant_category"])

        if non_buy >= 80.0:
            base = "Dormant / No-Purchase"
        elif non_buy >= 50.0:
            base = "Mostly Inactive / At-Risk"
        elif cid == max_breadth_cid and aov >= q35_aov:
            base = "High-Value Explorers"
        elif aov >= q70_aov and dom_cat != config.NON_PURCHASER_CATEGORY_LABEL:
            base = f"Premium {dom_cat} Shoppers"
        elif aov >= q35_aov and cats >= med_cats:
            base = "Mid-Value Multi-Category"
        elif aov >= q35_aov:
            base = (
                f"Mid-Value {dom_cat} Focus"
                if dom_cat != config.NON_PURCHASER_CATEGORY_LABEL
                else "Mid-Value Focused"
            )
        elif dom_cat != config.NON_PURCHASER_CATEGORY_LABEL:
            base = f"Budget {dom_cat} Specialists"
        else:
            base = "Budget Focused"

        count = used_names.get(base, 0)
        used_names[base] = count + 1
        labels_map[cid] = (
            base
            if count == 0
            else f"{base} ({dom_cat})"
            if dom_cat != config.NON_PURCHASER_CATEGORY_LABEL
            else f"{base} #{count + 1}"
        )

    return labels_map


def _build_profiles(df_seg: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[int, str]]:
    total_customers = len(df_seg)

    def _mode_str(s: pd.Series) -> str:
        vc = s.value_counts()
        return str(vc.index[0]) if not vc.empty else "None"

    profiles = (
        df_seg.groupby("cluster_id", observed=True)
        .agg(
            customer_count=("customer_id", "count"),
            age_mean=("age", "mean"),
            tenure_days_mean=("tenure_days", "mean"),
            non_purchaser_pct=("is_non_purchaser", lambda s: float(s.mean() * 100.0)),
            avg_order_value_mean=("avg_order_value", "mean"),
            avg_basket_size_mean=("avg_basket_size", "mean"),
            n_distinct_products_mean=("n_distinct_products", "mean"),
            n_distinct_categories_mean=("n_distinct_categories", "mean"),
            category_hhi_mean=("category_hhi", "mean"),
            category_entropy_mean=("category_entropy", "mean"),
            top_membership_tier=("membership_tier", _mode_str),
            top_dominant_category=("dominant_category", _mode_str),
        )
        .reset_index()
    )
    profiles["customer_share_pct"] = (profiles["customer_count"] / total_customers * 100.0).round(2)

    label_map = _assign_business_labels(profiles)
    profiles["segment_label"] = profiles["cluster_id"].map(label_map)

    # Round numeric summary columns cleanly
    round_cols = [
        "age_mean", "tenure_days_mean", "non_purchaser_pct", "avg_order_value_mean",
        "avg_basket_size_mean", "n_distinct_products_mean", "n_distinct_categories_mean",
        "category_hhi_mean", "category_entropy_mean",
    ]
    profiles[round_cols] = profiles[round_cols].round(2)

    ordered_cols = [
        "cluster_id", "segment_label", "customer_count", "customer_share_pct",
        "non_purchaser_pct", "avg_order_value_mean", "avg_basket_size_mean",
        "n_distinct_products_mean", "n_distinct_categories_mean",
        "category_hhi_mean", "category_entropy_mean", "tenure_days_mean",
        "age_mean", "top_membership_tier", "top_dominant_category",
    ]
    profiles = profiles[ordered_cols].sort_values("avg_order_value_mean", ascending=False).reset_index(drop=True)
    return profiles, label_map


def _plot_segmentation(
    metrics_df: pd.DataFrame,
    best_k: int,
    X_processed: np.ndarray,
    df_seg: pd.DataFrame,
    profiles_df: pd.DataFrame,
) -> List[str]:
    plt.style.use(config.PLOT_STYLE)
    saved: List[str] = []

    # Chart 3: K Selection (Elbow + Silhouette)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.plot(metrics_df["k"], metrics_df["inertia"], marker="o", linewidth=2.2,
             color=config.PALETTE_PRIMARY)
    ax1.axvline(best_k, color=config.PALETTE_ACCENT, linestyle="--", linewidth=1.6,
                label=f"Selected k = {best_k}")
    ax1.set_title("Elbow Curve (Within-Cluster Inertia)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Number of Clusters (k)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Inertia", fontsize=10, fontweight="bold")
    ax1.set_xticks(metrics_df["k"])
    ax1.legend(frameon=True)

    best_sil = float(metrics_df.loc[metrics_df["k"] == best_k, "silhouette_score"].iloc[0])
    ax2.plot(metrics_df["k"], metrics_df["silhouette_score"], marker="s", linewidth=2.2,
             color=config.PALETTE_SUCCESS)
    ax2.axvline(best_k, color=config.PALETTE_ACCENT, linestyle="--", linewidth=1.6,
                label=f"Max Silhouette = {best_sil:.3f} (k={best_k})")
    ax2.scatter([best_k], [best_sil], color=config.PALETTE_ACCENT, s=110, zorder=5)
    ax2.set_title("Silhouette Score vs. Number of Clusters", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Number of Clusters (k)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Silhouette Score", fontsize=10, fontweight="bold")
    ax2.set_xticks(metrics_df["k"])
    ax2.legend(frameon=True)

    fig.suptitle("Automatic KMeans Cluster Count Selection", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p3 = config.IMAGES_DIR / "03_segmentation_k_selection.png"
    fig.savefig(p3, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # Chart 4: 2D PCA projection (by Segment & by Membership Tier)
    pca = PCA(n_components=2, random_state=config.RANDOM_SEED)
    coords = pca.fit_transform(X_processed)
    var_exp = pca.explained_variance_ratio_ * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))
    seg_labels_ordered = profiles_df["segment_label"].tolist()
    for idx, label in enumerate(seg_labels_ordered):
        mask = df_seg["segment_label"] == label
        ax1.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=28,
            alpha=0.72,
            color=config.SEGMENT_COLORS[idx % len(config.SEGMENT_COLORS)],
            label=f"{label} (n={int(mask.sum())})",
            edgecolors="none",
        )
    ax1.set_title("PCA Projection Colored by Segment", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel(f"PC1 ({var_exp[0]:.1f}% variance)", fontsize=10)
    ax1.set_ylabel(f"PC2 ({var_exp[1]:.1f}% variance)", fontsize=10)
    ax1.legend(loc="best", fontsize=8, frameon=True, markerscale=1.4)

    tier_palette = {
        "Bronze": "#CD7F32",
        "Silver": "#7F8C8D",
        "Gold": "#D4AC0D",
        "Platinum": "#1B4F72",
    }
    for tier in config.MEMBERSHIP_TIER_ORDER:
        mask = df_seg["membership_tier"].astype(str) == tier
        if mask.any():
            ax2.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=28,
                alpha=0.68,
                color=tier_palette.get(tier, "#333333"),
                label=f"{tier} (n={int(mask.sum())})",
                edgecolors="none",
            )
    ax2.set_title("PCA Projection Colored by Membership Tier", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel(f"PC1 ({var_exp[0]:.1f}% variance)", fontsize=10)
    ax2.set_ylabel(f"PC2 ({var_exp[1]:.1f}% variance)", fontsize=10)
    ax2.legend(loc="best", fontsize=8.5, frameon=True, markerscale=1.4)

    fig.suptitle("Customer Segments in 2D PCA Feature Space", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p4 = config.IMAGES_DIR / "04_segmentation_pca_clusters.png"
    fig.savefig(p4, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4))

    # Chart 5: Normalized Segment Profile Heatmap + Customer Size vs Avg Order Value
    heat_cols = {
        "avg_order_value_mean": "Avg Order\nValue ($)",
        "avg_basket_size_mean": "Avg Basket\nSize",
        "n_distinct_products_mean": "Distinct\nProducts",
        "n_distinct_categories_mean": "Distinct\nCategories",
        "category_entropy_mean": "Category\nEntropy",
        "tenure_days_mean": "Tenure\n(days)",
        "non_purchaser_pct": "Non-Purchaser\n(%)",
    }
    raw_mat = profiles_df[list(heat_cols.keys())].copy()
    raw_mat.index = profiles_df["segment_label"].values
    raw_mat.columns = list(heat_cols.values())

    # Column-wise min-max normalization for visual contrast
    norm_mat = (raw_mat - raw_mat.min()) / (raw_mat.max() - raw_mat.min()).replace(0, 1)

    fig, (ax_h, ax_b) = plt.subplots(1, 2, figsize=(13.6, max(4.6, len(profiles_df) * 0.72 + 2.0)),
                                     gridspec_kw={"width_ratios": [1.55, 1.0]})
    sns.heatmap(
        norm_mat,
        annot=raw_mat.round(1),
        fmt="g",
        cmap="YlGnBu",
        cbar_kws={"label": "Relative Score (0=Min, 1=Max)"},
        linewidths=0.6,
        ax=ax_h,
    )
    ax_h.set_title("Segment Behavioral Profile Matrix (Actual Values Annotated)",
                   fontsize=11.5, fontweight="bold")
    ax_h.set_ylabel("")

    y = np.arange(len(profiles_df))
    bars = ax_b.barh(
        y,
        profiles_df["customer_count"],
        color=[config.SEGMENT_COLORS[i % len(config.SEGMENT_COLORS)] for i in range(len(profiles_df))],
        height=0.62,
    )
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(profiles_df["segment_label"], fontsize=9)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Number of Customers", fontsize=10, fontweight="bold")
    ax_b.set_title("Segment Size Distribution", fontsize=11.5, fontweight="bold")
    for bar, (_, r) in zip(bars, profiles_df.iterrows()):
        ax_b.text(
            bar.get_width() + max(profiles_df["customer_count"]) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{int(r['customer_count'])} ({r['customer_share_pct']:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    ax_b.set_xlim(0, max(profiles_df["customer_count"]) * 1.28)

    fig.suptitle("Customer Segment Profiles & Population Share", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p5 = config.IMAGES_DIR / "05_segmentation_profiles.png"
    fig.savefig(p5, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p5))

    return saved


def _evaluate_active_only_diagnostics(
    customer_features: pd.DataFrame,
    X_full_processed: np.ndarray,
    full_labels: np.ndarray,
) -> Tuple[float, float, float, pd.DataFrame]:
    mask_act = (customer_features["is_non_purchaser"] == 0).values
    act_X_existing = X_full_processed[mask_act]
    act_labels_existing = full_labels[mask_act]

    act_sil_existing = float(silhouette_score(act_X_existing, act_labels_existing))
    act_ch_existing = float(calinski_harabasz_score(act_X_existing, act_labels_existing))
    act_db_existing = float(davies_bouldin_score(act_X_existing, act_labels_existing))

    # Active-only clustering diagnostics
    cat_share_cols = sorted([c for c in customer_features.columns if c.startswith("cat_share_")])
    num_act_full = [
        "age", "tenure_days", "avg_order_value", "avg_basket_size",
        "n_distinct_products", "n_distinct_categories", "category_hhi",
        "category_entropy",
    ] + cat_share_cols
    pre_act_full = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_act_full),
            ("ord", OrdinalEncoder(categories=[config.MEMBERSHIP_TIER_ORDER]), ["membership_tier"]),
            ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["dominant_category"]),
        ],
        remainder="drop",
    )
    X_act_full = pre_act_full.fit_transform(
        customer_features.loc[mask_act, num_act_full + ["membership_tier", "dominant_category"]]
    )

    core_cols = [
        "avg_order_value", "avg_basket_size", "n_distinct_products",
        "n_distinct_categories", "category_hhi", "category_entropy", "tenure_days",
    ]
    pre_act_core = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), core_cols),
            ("ord", OrdinalEncoder(categories=[config.MEMBERSHIP_TIER_ORDER]), ["membership_tier"]),
        ],
        remainder="drop",
    )
    X_act_core = pre_act_core.fit_transform(
        customer_features.loc[mask_act, core_cols + ["membership_tier"]]
    )

    rows: List[Dict[str, object]] = []
    for k in config.KMEANS_K_RANGE:
        km_f = KMeans(n_clusters=k, n_init=config.KMEANS_N_INIT, max_iter=config.KMEANS_MAX_ITER, random_state=config.RANDOM_SEED)
        lbl_f = km_f.fit_predict(X_act_full)
        km_c = KMeans(n_clusters=k, n_init=config.KMEANS_N_INIT, max_iter=config.KMEANS_MAX_ITER, random_state=config.RANDOM_SEED)
        lbl_c = km_c.fit_predict(X_act_core)
        rows.append(
            {
                "k": int(k),
                "active_full_feat_silhouette": round(float(silhouette_score(X_act_full, lbl_f)), 4),
                "active_full_feat_db": round(float(davies_bouldin_score(X_act_full, lbl_f)), 4),
                "active_core_feat_silhouette": round(float(silhouette_score(X_act_core, lbl_c)), 4),
                "active_core_feat_db": round(float(davies_bouldin_score(X_act_core, lbl_c)), 4),
                "active_core_feat_ch": round(float(calinski_harabasz_score(X_act_core, lbl_c)), 2),
            }
        )

    active_metrics_df = pd.DataFrame(rows)
    logger.info(
        "Active-only diagnostic (existing 5 active clusters inside full k=6): "
        "silhouette=%.4f | CH=%.2f | DB=%.4f (vs full 2000 silhouette)",
        act_sil_existing, act_ch_existing, act_db_existing,
    )
    return act_sil_existing, act_ch_existing, act_db_existing, active_metrics_df


def run_segmentation(customer_features: pd.DataFrame) -> SegmentationResult:
    preprocessor, feature_cols = _build_preprocessor(customer_features)
    X_processed = preprocessor.fit_transform(customer_features[feature_cols])

    best_model, best_k, best_sil, metrics_df = _select_optimal_kmeans(X_processed)

    df_seg = customer_features.copy()
    full_labels = best_model.predict(X_processed).astype("int32")
    df_seg["cluster_id"] = full_labels

    # Compute active-only metrics without changing full KMeans
    act_sil, act_ch, act_db, active_metrics_df = _evaluate_active_only_diagnostics(
        customer_features, X_processed, full_labels
    )
    metrics_df["active_only_silhouette_selected_k"] = np.where(
        metrics_df["k"] == best_k, round(act_sil, 4), np.nan
    )
    best_core_row = active_metrics_df.loc[active_metrics_df["active_core_feat_silhouette"].idxmax()]
    active_core_best_k = int(best_core_row["k"])
    active_core_best_sil = float(best_core_row["active_core_feat_silhouette"])

    profiles_df, label_map = _build_profiles(df_seg)
    df_seg["segment_label"] = df_seg["cluster_id"].map(label_map)

    # Save artifacts
    joblib.dump(preprocessor, config.MODEL_PATHS["segmentation_preprocessor"])
    joblib.dump(best_model, config.MODEL_PATHS["segmentation_kmeans"])

    metrics_df.to_csv(config.CSV_DIR / "segmentation_metrics.csv", index=False)
    active_metrics_df.to_csv(config.CSV_DIR / "segmentation_active_metrics.csv", index=False)
    profiles_df.to_csv(config.CSV_DIR / "segment_profiles.csv", index=False)
    df_seg[["customer_id", "cluster_id", "segment_label", "is_non_purchaser",
            "avg_order_value", "avg_basket_size", "n_distinct_products",
            "n_distinct_categories", "dominant_category", "membership_tier"]].to_csv(
        config.CSV_DIR / "customer_segments.csv", index=False
    )

    _plot_segmentation(metrics_df, best_k, X_processed, df_seg, profiles_df)

    logger.info("Segmentation complete: k=%d segments saved to %s", best_k, config.CSV_DIR)
    return SegmentationResult(
        best_k=best_k,
        best_silhouette=best_sil,
        active_only_silhouette=round(act_sil, 4),
        active_only_ch=round(act_ch, 2),
        active_only_db=round(act_db, 4),
        active_core_best_k=active_core_best_k,
        active_core_best_silhouette=round(active_core_best_sil, 4),
        metrics_df=metrics_df,
        active_metrics_df=active_metrics_df,
        profiles_df=profiles_df,
        customer_segments=df_seg[["customer_id", "cluster_id", "segment_label"]],
        preprocessor=preprocessor,
        model=best_model,
    )
