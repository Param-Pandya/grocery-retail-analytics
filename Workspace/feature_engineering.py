from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


def _build_value_and_basket_features(enriched_tx: pd.DataFrame) -> pd.DataFrame:
    if enriched_tx.empty:
        return pd.DataFrame(
            columns=[
                "customer_id",
                "avg_order_value",
                "avg_basket_size",
                "n_distinct_products",
                "n_distinct_categories",
            ]
        )

    # Aggregate per invoice (private)
    _invoice_agg = (
        enriched_tx.groupby(["customer_id", "invoice_id"], observed=True)
        .agg(
            _invoice_spend=("line_revenue", "sum"),
            _invoice_units=("quantity", "sum"),
        )
        .reset_index()
    )

    # Private totals for average ratios
    _cust_ratios = (
        _invoice_agg.groupby("customer_id", observed=True)
        .agg(
            _order_count=("invoice_id", "nunique"),
            _total_spend=("_invoice_spend", "sum"),
            _total_units=("_invoice_units", "sum"),
        )
        .reset_index()
    )
    _cust_ratios["avg_order_value"] = (
        _cust_ratios["_total_spend"] / _cust_ratios["_order_count"]
    ).round(2)
    _cust_ratios["avg_basket_size"] = (
        _cust_ratios["_total_units"] / _cust_ratios["_order_count"]
    ).round(2)

    # Keep only ratio features
    value_features = _cust_ratios[["customer_id", "avg_order_value", "avg_basket_size"]].copy()

    # Breadth features
    breadth_features = (
        enriched_tx.groupby("customer_id", observed=True)
        .agg(
            n_distinct_products=("product_id", "nunique"),
            n_distinct_categories=("category", "nunique"),
        )
        .reset_index()
    )

    return value_features.merge(breadth_features, on="customer_id", how="inner")


def _build_category_preference_features(
    enriched_tx: pd.DataFrame,
    all_categories: List[str],
) -> pd.DataFrame:
    share_cols = [f"cat_share_{cat}" for cat in all_categories]

    if enriched_tx.empty:
        empty_df = pd.DataFrame(
            columns=["customer_id"] + share_cols + ["dominant_category", "category_hhi", "category_entropy"]
        )
        return empty_df

    cat_spend = (
        enriched_tx.groupby(["customer_id", "category"], observed=True)["line_revenue"]
        .sum()
        .unstack(fill_value=0.0)
    )
    cat_spend = cat_spend.reindex(columns=all_categories, fill_value=0.0)

    # Private row total strictly used to normalize shares
    _row_totals = cat_spend.sum(axis=1).replace(0.0, np.nan)
    shares = cat_spend.div(_row_totals, axis=0).fillna(0.0)

    # Dominant category (argmax over spend shares)
    dominant = shares.idxmax(axis=1)
    dominant = dominant.where(shares.max(axis=1) > 0, config.NON_PURCHASER_CATEGORY_LABEL)

    # Category concentration (HHI)
    hhi = (shares ** 2).sum(axis=1)

    # Category diversity (normalized entropy)
    n_cats = len(all_categories)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_shares = np.where(shares.values > 0, np.log(shares.values), 0.0)
    raw_entropy = -(shares.values * log_shares).sum(axis=1)
    norm_entropy = raw_entropy / np.log(n_cats) if n_cats > 1 else np.zeros_like(raw_entropy)

    pref_df = shares.copy()
    pref_df.columns = share_cols
    pref_df = pref_df.round(4)
    pref_df["dominant_category"] = dominant.values
    pref_df["category_hhi"] = np.round(hhi.values, 4)
    pref_df["category_entropy"] = np.round(norm_entropy, 4)
    pref_df = pref_df.reset_index()

    return pref_df


def build_customer_feature_table(
    customers: pd.DataFrame,
    enriched_tx: pd.DataFrame,
    all_categories: List[str],
    reference_date: Optional[pd.Timestamp] = None,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    if reference_date is None:
        reference_date = enriched_tx["timestamp"].max() if not enriched_tx.empty else customers["signup_date"].max()

    ref_day = pd.Timestamp(reference_date).normalize()

    value_df = _build_value_and_basket_features(enriched_tx)
    pref_df = _build_category_preference_features(enriched_tx, all_categories)

    base = customers[["customer_id", "age", "gender", "city", "signup_date", "membership_tier"]].copy()
    base["tenure_days"] = (ref_day - base["signup_date"].dt.normalize()).dt.days.clip(lower=0).astype("int64")

    features = base.merge(value_df, on="customer_id", how="left").merge(
        pref_df, on="customer_id", how="left"
    )

    # Flag customers with no transactions
    purchasing_ids = set(enriched_tx["customer_id"].unique()) if not enriched_tx.empty else set()
    features["is_non_purchaser"] = (~features["customer_id"].isin(purchasing_ids)).astype("int8")

    # Fill missing behavioral values with 0
    share_cols = [f"cat_share_{cat}" for cat in all_categories]
    behavioral_num_cols = [
        "avg_order_value",
        "avg_basket_size",
        "n_distinct_products",
        "n_distinct_categories",
        "category_hhi",
        "category_entropy",
    ] + share_cols

    for col in behavioral_num_cols:
        features[col] = features[col].fillna(0.0)

    # Integer counts for distinct product/category breadth
    features["n_distinct_products"] = features["n_distinct_products"].astype("int64")
    features["n_distinct_categories"] = features["n_distinct_categories"].astype("int64")

    features["dominant_category"] = features["dominant_category"].fillna(
        config.NON_PURCHASER_CATEGORY_LABEL
    ).astype("string")

    # Enforce explicit categorical dtypes
    features["gender"] = features["gender"].astype("category")
    features["city"] = features["city"].astype("category")
    features["membership_tier"] = pd.Categorical(
        features["membership_tier"],
        categories=config.MEMBERSHIP_TIER_ORDER,
        ordered=True,
    )
    dom_categories = sorted(all_categories) + [config.NON_PURCHASER_CATEGORY_LABEL]
    features["dominant_category"] = pd.Categorical(
        features["dominant_category"], categories=dom_categories, ordered=False
    )

    # Drop raw signup_date after tenure calculation
    features = features.drop(columns=["signup_date"])

    # Ensure no forbidden F/M columns are exposed
    leaked = [c for c in features.columns if c.lower() in config.FORBIDDEN_EXPOSED_FEATURES]
    if leaked:
        raise ValueError(f"Forbidden frequency/monetary columns exposed in feature table: {leaked}")

    features = features.sort_values("customer_id").reset_index(drop=True)

    if save_path:
        features.to_csv(save_path, index=False)

    logger.info(
        "Built customer feature table: %d rows x %d cols | Non-purchasers=%d (%.1f%%) | ref_date=%s",
        features.shape[0],
        features.shape[1],
        int(features["is_non_purchaser"].sum()),
        features["is_non_purchaser"].mean() * 100.0,
        ref_day.date(),
    )
    return features


def run_feature_engineering(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    enriched_tx: pd.DataFrame,
) -> pd.DataFrame:
    all_categories = sorted(products["category"].astype(str).unique().tolist())
    out_path = config.CSV_DIR / "customer_features.csv"
    features = build_customer_feature_table(
        customers=customers,
        enriched_tx=enriched_tx,
        all_categories=all_categories,
        reference_date=enriched_tx["timestamp"].max(),
        save_path=str(out_path),
    )
    return features
