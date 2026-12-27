from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


@dataclass
class DataBundle:

    customers: pd.DataFrame
    products: pd.DataFrame
    transactions: pd.DataFrame
    churn_labels: pd.DataFrame
    enriched_transactions: pd.DataFrame
    quality_summary: pd.DataFrame


def _record_step(
    records: List[Dict[str, object]],
    table: str,
    step: str,
    rows_before: int,
    rows_after: int,
    note: str,
) -> None:
    records.append(
        {
            "table": table,
            "check": step,
            "rows_before": int(rows_before),
            "rows_after": int(rows_after),
            "rows_removed_or_changed": int(rows_before - rows_after),
            "notes": note,
        }
    )


def _parse_dates(series: pd.Series, fmt: str) -> pd.Series:
    parsed = pd.to_datetime(series, format=fmt, errors="coerce")
    # Fallback for CSVs re-saved in another date format (e.g. Excel YYYY-MM-DD)
    if parsed.notna().sum() == 0 and series.notna().any():
        parsed = pd.to_datetime(series, dayfirst=True, errors="coerce")
    return parsed


def load_raw_datasets() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    logger.info("Loading raw datasets from %s", config.DATA_DIR)

    if not config.CHURN_LABEL_PATH.exists():
        raise FileNotFoundError(
            f"Churn label file not found at {config.CHURN_LABEL_PATH}"
        )

    customers = pd.read_csv(
        config.CUSTOMERS_PATH,
        dtype={
            "customer_id": "string",
            "age": "object",
            "gender": "category",
            "city": "category",
            "membership_tier": "category",
        },
    )
    customers["signup_date"] = _parse_dates(
        customers["signup_date"], config.SIGNUP_DATE_FORMAT
    )

    products = pd.read_csv(
        config.PRODUCTS_PATH,
        dtype={
            "product_id": "string",
            "category": "category",
            "product_name": "string",
            "unit_cost": "object",
        },
    )

    transactions = pd.read_csv(
        config.TRANSACTIONS_PATH,
        dtype={
            "invoice_id": "string",
            "customer_id": "string",
            "product_id": "string",
            "quantity": "object",
            "unit_price": "object",
        },
    )
    transactions["timestamp"] = _parse_dates(
        transactions["timestamp"], config.TRANSACTION_TIMESTAMP_FORMAT
    )

    churn_labels = pd.read_csv(
        config.CHURN_LABEL_PATH,
        dtype={
            "customer_id": "string",
            "churned": "object",
        },
    )

    # Order membership_tier as an explicit ordered categorical
    if "membership_tier" in customers.columns:
        customers["membership_tier"] = pd.Categorical(
            customers["membership_tier"],
            categories=config.MEMBERSHIP_TIER_ORDER,
            ordered=True,
        )

    # Strip whitespace on string identifiers/names defensively
    for df, str_cols in [
        (customers, ["customer_id"]),
        (products, ["product_id", "product_name"]),
        (transactions, ["invoice_id", "customer_id", "product_id"]),
        (churn_labels, ["customer_id"]),
    ]:
        for col in str_cols:
            df[col] = df[col].astype("string").str.strip()

    logger.info(
        "Loaded customers=%d, products=%d, transactions=%d, churn_labels=%d (from %s)",
        len(customers),
        len(products),
        len(transactions),
        len(churn_labels),
        config.CHURN_LABEL_PATH.name,
    )
    return customers, products, transactions, churn_labels


def validate_and_clean_datasets(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    transactions: pd.DataFrame,
    churn_labels: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    audit: List[Dict[str, object]] = []

    customers = customers.copy()
    products = products.copy()
    transactions = transactions.copy()
    churn_labels = churn_labels.copy()

    # Customers
    n0 = len(customers)
    customers = customers.drop_duplicates()
    _record_step(audit, "customers", "drop_exact_duplicates", n0, len(customers),
                 "Removed exact duplicate customer rows")

    n0 = len(customers)
    customers = customers.dropna(subset=["customer_id", "signup_date"])
    _record_step(audit, "customers", "drop_missing_keys_or_dates", n0, len(customers),
                 "Dropped rows with null customer_id or unparseable signup_date")

    n0 = len(customers)
    customers = customers.drop_duplicates(subset=["customer_id"], keep="first")
    _record_step(audit, "customers", "drop_duplicate_customer_id", n0, len(customers),
                 "Ensured unique customer_id primary key")

    # Fill missing categorical attributes with mode if any appear
    for col in ("gender", "city", "membership_tier"):
        n_null = int(customers[col].isna().sum())
        if n_null > 0:
            fill_val = customers[col].mode().iloc[0]
            customers[col] = customers[col].fillna(fill_val)
        _record_step(audit, "customers", f"impute_missing_{col}", n_null, 0,
                     "Filled missing categorical values with mode" if n_null else "No missing values")

    # Age type coercion and sanity cleaning
    n0 = len(customers)
    customers["age"] = pd.to_numeric(customers["age"], errors="coerce")
    valid_age = customers["age"].between(config.MIN_CUSTOMER_AGE, config.MAX_CUSTOMER_AGE)
    customers = customers[valid_age].copy()
    customers["age"] = customers["age"].astype("int64")
    _record_step(
        audit, "customers", "sanity_clean_age", n0, len(customers),
        f"Coerced age to int64; kept [{config.MIN_CUSTOMER_AGE}, {config.MAX_CUSTOMER_AGE}]",
    )

    # Products
    n0 = len(products)
    products = products.drop_duplicates()
    _record_step(audit, "products", "drop_exact_duplicates", n0, len(products),
                 "Removed exact duplicate product rows")

    n0 = len(products)
    products = products.dropna(subset=["product_id", "category", "product_name"])
    _record_step(audit, "products", "drop_missing_required_cols", n0, len(products),
                 "Dropped products missing id, category, or name")

    n0 = len(products)
    products = products.drop_duplicates(subset=["product_id"], keep="first")
    _record_step(audit, "products", "drop_duplicate_product_id", n0, len(products),
                 "Ensured unique product_id primary key")

    n0 = len(products)
    products["unit_cost"] = pd.to_numeric(products["unit_cost"], errors="coerce")
    products = products[products["unit_cost"] >= config.MIN_UNIT_COST].copy()
    products["unit_cost"] = products["unit_cost"].astype("float64")
    _record_step(audit, "products", "sanity_clean_unit_cost", n0, len(products),
                 f"Coerced unit_cost to float64; kept >= {config.MIN_UNIT_COST}")

    # Churn labels
    n0 = len(churn_labels)
    churn_labels = churn_labels.drop_duplicates()
    _record_step(audit, "churn_label", "drop_exact_duplicates", n0, len(churn_labels),
                 "Removed exact duplicate churn label rows")

    n0 = len(churn_labels)
    churn_labels["churned"] = pd.to_numeric(churn_labels["churned"], errors="coerce")
    churn_labels = churn_labels.dropna(subset=["customer_id", "churned"])
    churn_labels = churn_labels[churn_labels["churned"].isin(config.VALID_CHURN_VALUES)].copy()
    churn_labels["churned"] = churn_labels["churned"].astype("int64")
    churn_labels = churn_labels.drop_duplicates(subset=["customer_id"], keep="first")
    _record_step(audit, "churn_label", "validate_keys_and_binary_target", n0, len(churn_labels),
                 "Coerced churned to int64 in {0, 1} with unique customer_id")

    n0 = len(churn_labels)
    churn_labels = churn_labels[
        churn_labels["customer_id"].isin(customers["customer_id"])
    ].copy()
    _record_step(audit, "churn_label", "referential_integrity_customers", n0, len(churn_labels),
                 "Kept churn labels matching valid customer_id values")

    # Transactions
    n0 = len(transactions)
    transactions = transactions.drop_duplicates()
    _record_step(audit, "transactions", "drop_exact_duplicates", n0, len(transactions),
                 "Removed exact duplicate transaction line items")

    n0 = len(transactions)
    transactions = transactions.dropna(
        subset=["invoice_id", "customer_id", "product_id", "timestamp"]
    )
    _record_step(audit, "transactions", "drop_missing_keys_or_timestamps", n0, len(transactions),
                 "Dropped rows with null keys or unparseable timestamps")

    n0 = len(transactions)
    transactions = transactions.drop_duplicates(
        subset=["invoice_id", "product_id"], keep="first"
    )
    _record_step(audit, "transactions", "drop_duplicate_invoice_product", n0, len(transactions),
                 "Removed duplicate (invoice_id, product_id) line items")

    # Coerce & sanity-clean quantity and unit_price
    n0 = len(transactions)
    transactions["quantity"] = pd.to_numeric(transactions["quantity"], errors="coerce")
    transactions = transactions[transactions["quantity"] > config.MIN_QUANTITY].copy()
    transactions["quantity"] = transactions["quantity"].astype("int64")
    _record_step(audit, "transactions", "sanity_clean_quantity", n0, len(transactions),
                 f"Coerced quantity to int64; kept > {config.MIN_QUANTITY}")

    n0 = len(transactions)
    transactions["unit_price"] = pd.to_numeric(transactions["unit_price"], errors="coerce")
    transactions = transactions[transactions["unit_price"] > config.MIN_UNIT_PRICE].copy()
    transactions["unit_price"] = transactions["unit_price"].astype("float64")
    _record_step(audit, "transactions", "sanity_clean_unit_price", n0, len(transactions),
                 f"Coerced unit_price to float64; kept > {config.MIN_UNIT_PRICE}")

    # Referential integrity against customers & products
    n0 = len(transactions)
    transactions = transactions[
        transactions["customer_id"].isin(customers["customer_id"])
    ].copy()
    _record_step(audit, "transactions", "referential_integrity_customers", n0, len(transactions),
                 "Dropped transactions referencing unknown customer_id")

    n0 = len(transactions)
    transactions = transactions[
        transactions["product_id"].isin(products["product_id"])
    ].copy()
    _record_step(audit, "transactions", "referential_integrity_products", n0, len(transactions),
                 "Dropped transactions referencing unknown product_id")

    # Reset indices cleanly
    customers = customers.reset_index(drop=True)
    products = products.reset_index(drop=True)
    transactions = transactions.reset_index(drop=True)
    churn_labels = churn_labels.reset_index(drop=True)

    # Diagnostic observation: transactions occurring prior to customer signup_date
    tx_signup = transactions[["customer_id", "timestamp"]].merge(
        customers[["customer_id", "signup_date"]], on="customer_id", how="left"
    )
    n_pre_signup = int((tx_signup["timestamp"] < tx_signup["signup_date"]).sum())
    _record_step(
        audit,
        "transactions",
        "flag_pre_signup_timestamps",
        n_pre_signup,
        n_pre_signup,
        "Provisionally retained (hypothesis: guest checkout / delayed signup or synthetic timestamps — not confirmed); see pre_signup_sensitivity_summary.csv",
    )

    # Ensure no raw 'object' dtype columns remain in any table
    for name, df in [
        ("customers", customers),
        ("products", products),
        ("transactions", transactions),
        ("churn_labels", churn_labels),
    ]:
        obj_cols = [c for c, dt in df.dtypes.items() if dt == "object"]
        if obj_cols:
            raise TypeError(f"Table '{name}' still contains raw object columns: {obj_cols}")

    quality_summary = pd.DataFrame(audit)
    logger.info(
        "Validation complete. Clean shapes: customers=%s, products=%s, transactions=%s, churn=%s",
        customers.shape, products.shape, transactions.shape, churn_labels.shape,
    )
    return customers, products, transactions, churn_labels, quality_summary


def enrich_transactions(
    transactions: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    enriched = transactions.merge(
        products[["product_id", "category", "product_name", "unit_cost"]],
        on="product_id",
        how="left",
        validate="many_to_one",
    )

    enriched["line_revenue"] = (enriched["quantity"] * enriched["unit_price"]).round(2)
    enriched["line_cost"] = (enriched["quantity"] * enriched["unit_cost"]).round(2)
    enriched["line_profit"] = (enriched["line_revenue"] - enriched["line_cost"]).round(2)
    enriched["margin_pct"] = np.where(
        enriched["line_revenue"] > 0,
        (enriched["line_profit"] / enriched["line_revenue"]) * 100.0,
        0.0,
    ).round(2)

    # Calendar dimensions
    ts = enriched["timestamp"]
    enriched["order_date"] = ts.dt.normalize()
    enriched["order_year"] = ts.dt.year.astype("int32")
    enriched["order_month"] = ts.dt.to_period("M").astype("string")
    enriched["order_month_num"] = ts.dt.month.astype("int32")
    enriched["order_quarter"] = ts.dt.quarter.astype("int32")
    enriched["order_dayofweek"] = ts.dt.day_name().astype("category")
    enriched["order_hour"] = ts.dt.hour.astype("int32")
    enriched["is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype("int8")

    # Sort chronologically for readability and downstream temporal inspection
    enriched = enriched.sort_values(["timestamp", "invoice_id", "product_id"]).reset_index(drop=True)

    n_loss_lines = int((enriched["line_profit"] < 0).sum())
    logger.info(
        "Enriched %d transactions | Revenue=$%.2f | Profit=$%.2f | Margin=%.1f%% | "
        "Loss-leader lines=%d | Period=%s to %s",
        len(enriched),
        enriched["line_revenue"].sum(),
        enriched["line_profit"].sum(),
        (enriched["line_profit"].sum() / enriched["line_revenue"].sum()) * 100.0,
        n_loss_lines,
        enriched["order_date"].min().date(),
        enriched["order_date"].max().date(),
    )
    return enriched


def plot_data_overview(enriched: pd.DataFrame) -> List[str]:
    plt.style.use(config.PLOT_STYLE)
    saved_files: List[str] = []

    # Chart 1: Monthly Revenue, Profit, and Active Customers
    monthly = (
        enriched.groupby("order_month", observed=True)
        .agg(
            revenue=("line_revenue", "sum"),
            profit=("line_profit", "sum"),
            active_customers=("customer_id", "nunique"),
            invoices=("invoice_id", "nunique"),
        )
        .reset_index()
        .sort_values("order_month")
    )

    fig, ax1 = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(monthly))
    width = 0.38
    ax1.bar(x - width / 2, monthly["revenue"], width=width, label="Revenue ($)",
            color=config.PALETTE_PRIMARY, alpha=0.92)
    ax1.bar(x + width / 2, monthly["profit"], width=width, label="Gross Profit ($)",
            color=config.PALETTE_SUCCESS, alpha=0.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels(monthly["order_month"], rotation=35, ha="right", fontsize=9)
    ax1.set_ylabel("Amount (USD)", fontsize=10, fontweight="bold")
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax1.grid(axis="y", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(x, monthly["active_customers"], color=config.PALETTE_ACCENT,
             marker="o", linewidth=2.2, markersize=6, label="Active Customers")
    ax2.set_ylabel("Active Customers", fontsize=10, fontweight="bold", color=config.PALETTE_ACCENT)
    ax2.tick_params(axis="y", labelcolor=config.PALETTE_ACCENT)
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, fontsize=9)
    ax1.set_title("Monthly Revenue, Gross Profit & Active Customers (2025)",
                  fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    out1 = config.IMAGES_DIR / "01_data_overview_monthly_revenue.png"
    fig.savefig(out1, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(out1))

    # Chart 2: Category Revenue, Profit & Margin %
    cat_summary = (
        enriched.groupby("category", observed=True)
        .agg(revenue=("line_revenue", "sum"), profit=("line_profit", "sum"))
        .reset_index()
    )
    cat_summary["margin_pct"] = (cat_summary["profit"] / cat_summary["revenue"]) * 100.0
    cat_summary = cat_summary.sort_values("revenue", ascending=True)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})
    y = np.arange(len(cat_summary))
    ax_l.barh(y - 0.18, cat_summary["revenue"], height=0.36, color=config.PALETTE_PRIMARY, label="Revenue")
    ax_l.barh(y + 0.18, cat_summary["profit"], height=0.36, color=config.PALETTE_SUCCESS, label="Profit")
    ax_l.set_yticks(y)
    ax_l.set_yticklabels(cat_summary["category"], fontsize=9.5)
    ax_l.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax_l.set_xlabel("USD", fontsize=10, fontweight="bold")
    ax_l.set_title("Revenue & Profit by Category", fontsize=11.5, fontweight="bold")
    ax_l.legend(loc="lower right", frameon=True, fontsize=9)

    colors = [
        config.PALETTE_SUCCESS if m >= cat_summary["margin_pct"].mean() else config.PALETTE_SECONDARY
        for m in cat_summary["margin_pct"]
    ]
    bars = ax_r.barh(y, cat_summary["margin_pct"], color=colors, height=0.58)
    ax_r.axvline(cat_summary["margin_pct"].mean(), color=config.PALETTE_ACCENT,
                 linestyle="--", linewidth=1.6, label=f"Mean ({cat_summary['margin_pct'].mean():.1f}%)")
    ax_r.set_yticks(y)
    ax_r.set_yticklabels(cat_summary["category"], fontsize=9.5)
    ax_r.set_xlabel("Gross Margin (%)", fontsize=10, fontweight="bold")
    ax_r.set_title("Gross Margin % by Category", fontsize=11.5, fontweight="bold")
    for bar, val in zip(bars, cat_summary["margin_pct"]):
        ax_r.text(val + 0.35, bar.get_y() + bar.get_height() / 2,
                  f"{val:.1f}%", va="center", fontsize=8.5)
    ax_r.set_xlim(0, cat_summary["margin_pct"].max() * 1.18)
    ax_r.legend(loc="lower right", frameon=True, fontsize=9)

    fig.suptitle("Category Commercial Performance (Full Year 2025)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out2 = config.IMAGES_DIR / "02_category_revenue_profit.png"
    fig.savefig(out2, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(out2))

    return saved_files


def plot_eda_distributions(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    enriched: pd.DataFrame,
) -> str:
    plt.style.use(config.PLOT_STYLE)
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.2))
    ax = axes.ravel()

    # Customer Age distribution
    ax[0].hist(customers["age"], bins=18, color=config.PALETTE_PRIMARY, edgecolor="white", alpha=0.88)
    ax[0].axvline(customers["age"].median(), color=config.PALETTE_ACCENT, linestyle="--", linewidth=1.6,
                  label=f"Median: {customers['age'].median():.0f}")
    ax[0].set_title("Customer Age Distribution", fontsize=10.5, fontweight="bold")
    ax[0].set_xlabel("Age (years)", fontsize=9)
    ax[0].set_ylabel("Customers", fontsize=9)
    ax[0].legend(fontsize=8, frameon=True)

    # Customer Gender distribution
    g_vc = customers["gender"].value_counts()
    bars = ax[1].bar(g_vc.index.astype(str), g_vc.values,
                     color=[config.PALETTE_SECONDARY, config.PALETTE_PRIMARY, config.PALETTE_MUTED][:len(g_vc)],
                     width=0.58)
    for b, v in zip(bars, g_vc.values):
        ax[1].text(b.get_x() + b.get_width() / 2, v + len(customers) * 0.015,
                   f"{v}", ha="center", va="bottom", fontsize=8.5)
    ax[1].set_ylim(0, g_vc.max() * 1.18)
    ax[1].set_title("Customer Gender Split", fontsize=10.5, fontweight="bold")
    ax[1].set_ylabel("Customers", fontsize=9)

    # Membership Tier distribution (ordered)
    t_vc = customers["membership_tier"].value_counts().reindex(config.MEMBERSHIP_TIER_ORDER, fill_value=0)
    tier_colors = ["#CD7F32", "#7F8C8D", "#D4AC0D", config.PALETTE_PRIMARY]
    bars = ax[2].bar(t_vc.index.astype(str), t_vc.values, color=tier_colors, width=0.6)
    for b, v in zip(bars, t_vc.values):
        ax[2].text(b.get_x() + b.get_width() / 2, v + len(customers) * 0.015,
                   f"{v}", ha="center", va="bottom", fontsize=8.5)
    ax[2].set_ylim(0, t_vc.max() * 1.18)
    ax[2].set_title("Membership Tier Counts", fontsize=10.5, fontweight="bold")
    ax[2].set_ylabel("Customers", fontsize=9)

    # Customer City distribution (horizontal for readability)
    c_vc = customers["city"].value_counts().sort_values(ascending=True)
    ax[3].barh(c_vc.index.astype(str), c_vc.values, color=config.PALETTE_SUCCESS, height=0.65)
    for i, v in enumerate(c_vc.values):
        ax[3].text(v + c_vc.max() * 0.02, i, f"{v}", va="center", fontsize=8)
    ax[3].set_xlim(0, c_vc.max() * 1.18)
    ax[3].set_title("Customers by City", fontsize=10.5, fontweight="bold")
    ax[3].set_xlabel("Customers", fontsize=9)

    # Transaction Quantity distribution
    q_vc = enriched["quantity"].value_counts().sort_index()
    ax[4].bar(q_vc.index.astype(int), q_vc.values, color=config.PALETTE_SECONDARY, width=0.65)
    ax[4].set_xticks(q_vc.index.astype(int))
    ax[4].set_title("Transaction Line Quantity", fontsize=10.5, fontweight="bold")
    ax[4].set_xlabel("Units per Line", fontsize=9)
    ax[4].set_ylabel("Line Items", fontsize=9)

    # Transaction Unit Price distribution + boxplot strip
    ax[5].boxplot(
        enriched["unit_price"],
        orientation="horizontal",
        widths=0.45,
        patch_artist=True,
        boxprops=dict(facecolor=config.PALETTE_SECONDARY, alpha=0.65),
        medianprops=dict(color=config.PALETTE_ACCENT, linewidth=2),
        flierprops=dict(marker="o", markersize=2.5, alpha=0.35, markeredgecolor=config.PALETTE_PRIMARY),
    )
    q1, q3 = enriched["unit_price"].quantile([0.25, 0.75])
    hi_fence = q3 + 1.5 * (q3 - q1)
    n_hi_p = int((enriched["unit_price"] > hi_fence).sum())
    ax[5].set_title(f"Line Unit Price (IQR>{hi_fence:.1f}: n={n_hi_p})", fontsize=10.2, fontweight="bold")
    ax[5].set_xlabel("Unit Price (USD)", fontsize=9)
    ax[5].set_yticks([])

    # Product Unit Cost distribution
    ax[6].hist(products["unit_cost"], bins=22, color=config.PALETTE_ACCENT, edgecolor="white", alpha=0.88)
    ax[6].axvline(products["unit_cost"].median(), color=config.PALETTE_PRIMARY, linestyle="--", linewidth=1.6,
                  label=f"Median: ${products['unit_cost'].median():.2f}")
    ax[6].set_title("Product Unit Cost (600 SKUs)", fontsize=10.5, fontweight="bold")
    ax[6].set_xlabel("Unit Cost (USD)", fontsize=9)
    ax[6].set_ylabel("Products", fontsize=9)
    ax[6].legend(fontsize=8, frameon=True)

    # Invoice Order Value boxplot (shows high-value tail without dropping outliers)
    inv_val = enriched.groupby("invoice_id", observed=True)["line_revenue"].sum()
    ax[7].boxplot(
        inv_val.values,
        orientation="horizontal",
        widths=0.45,
        patch_artist=True,
        boxprops=dict(facecolor=config.PALETTE_SUCCESS, alpha=0.65),
        medianprops=dict(color=config.PALETTE_PRIMARY, linewidth=2),
        flierprops=dict(marker="o", markersize=2.8, alpha=0.4, markeredgecolor=config.PALETTE_ACCENT),
    )
    iq1, iq3 = inv_val.quantile([0.25, 0.75])
    i_fence = iq3 + 1.5 * (iq3 - iq1)
    n_hi_i = int((inv_val > i_fence).sum())
    ax[7].set_title(f"Invoice Value (IQR>${i_fence:.0f}: n={n_hi_i})", fontsize=10.2, fontweight="bold")
    ax[7].set_xlabel("Order Value (USD)", fontsize=9)
    ax[7].set_yticks([])

    fig.suptitle(
        "Q2 Exploratory Data Analysis: Customer Demographics, Prices, Costs & Outlier Diagnostics (All Cleaned Records Retained)",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = config.IMAGES_DIR / "02b_eda_distributions_and_outliers.png"
    fig.savefig(out_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Q2 EDA distributions figure to %s", out_path)
    return str(out_path)


def build_pre_signup_sensitivity_summary(
    customers: pd.DataFrame,
    churn_labels: pd.DataFrame,
    enriched_tx: pd.DataFrame,
) -> pd.DataFrame:
    merged = enriched_tx.merge(
        customers[["customer_id", "signup_date"]], on="customer_id", how="left"
    )
    is_pre = merged["timestamp"] < merged["signup_date"]
    filtered = merged[~is_pre].copy()
    cutoff_ts = pd.Timestamp(config.FORECAST_CUTOFF_DATE)

    def _stats(df: pd.DataFrame, label: str) -> Dict[str, object]:
        buyers = set(df["customer_id"].unique())
        buyer_churn_series = churn_labels[churn_labels["customer_id"].isin(buyers)]["churned"]
        buyer_churn = float(buyer_churn_series.mean() * 100.0) if not buyer_churn_series.empty else 0.0
        n_customers = len(customers)
        n_non_purchasers = n_customers - len(buyers)
        non_purchaser_pct = round(n_non_purchasers / n_customers * 100.0, 2) if n_customers > 0 else 0.0
        dec = df[df["timestamp"] >= cutoff_ts]
        rev = float(df["line_revenue"].sum())
        prof = float(df["line_profit"].sum())
        return {
            "scenario": label,
            "transactions": int(len(df)),
            "invoices": int(df["invoice_id"].nunique()),
            "active_buyers": int(len(buyers)),
            "non_purchasers": int(n_non_purchasers),
            "non_purchaser_pct": non_purchaser_pct,
            "total_revenue_usd": round(rev, 2),
            "total_profit_usd": round(prof, 2),
            "gross_margin_pct": round(prof / rev * 100.0, 2) if rev > 0 else 0.0,
            "negative_profit_lines": int((df["line_profit"] < 0).sum()),
            "active_buyer_churn_rate_pct": round(buyer_churn, 2),
            "dec_2025_rows": int(len(dec)),
            "dec_2025_buyers": int(dec["customer_id"].nunique()),
            "dec_2025_revenue_usd": round(float(dec["line_revenue"].sum()), 2),
        }

    with_row = _stats(merged, "Retained (All 5,000 tx — Provisional Primary)")
    without_row = _stats(filtered, "Excluded (4,860 tx — Post-Signup Sensitivity)")
    summary_df = pd.DataFrame([with_row, without_row])
    return summary_df


def run_data_engineering() -> DataBundle:
    raw_customers, raw_products, raw_transactions, raw_churn = load_raw_datasets()
    customers, products, transactions, churn_labels, quality_summary = validate_and_clean_datasets(
        raw_customers, raw_products, raw_transactions, raw_churn
    )
    if customers.empty:
        raise ValueError("No valid customers remain after validation (check signup_date format and CSV contents).")
    enriched = enrich_transactions(transactions, products)
    sensitivity_df = build_pre_signup_sensitivity_summary(customers, churn_labels, enriched)

    quality_summary.to_csv(config.CSV_DIR / "data_quality_summary.csv", index=False)
    enriched.to_csv(config.CSV_DIR / "enriched_transactions.csv", index=False)
    sensitivity_df.to_csv(config.CSV_DIR / "pre_signup_sensitivity_summary.csv", index=False)
    plot_data_overview(enriched)
    plot_eda_distributions(customers, products, enriched)

    return DataBundle(
        customers=customers,
        products=products,
        transactions=transactions,
        churn_labels=churn_labels,
        enriched_transactions=enriched,
        quality_summary=quality_summary,
    )
