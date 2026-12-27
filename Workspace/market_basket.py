from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, FrozenSet, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


@dataclass
class MarketBasketResult:

    n_invoices: int
    n_categories: int
    n_products: int
    category_rules: pd.DataFrame
    product_rules: pd.DataFrame


def _build_basket_matrix(enriched_tx: pd.DataFrame, item_col: str) -> pd.DataFrame:
    basket = (
        enriched_tx.groupby(["invoice_id", item_col], observed=True)["quantity"]
        .sum()
        .unstack(fill_value=0)
        .gt(0)
    )
    basket.columns = [str(c) for c in basket.columns]
    return basket


def _format_itemset(
    items: frozenset,
    label_lookup: Dict[str, str] | None = None,
) -> str:
    sorted_items = sorted(str(x) for x in items)
    if label_lookup:
        return " + ".join(label_lookup.get(x, x) for x in sorted_items)
    return " + ".join(sorted_items)


def _apriori(
    basket_bool: pd.DataFrame,
    min_support: float,
    max_len: int = 3,
) -> Dict[FrozenSet[str], float]:
    n_inv = len(basket_bool)
    if n_inv == 0:
        return {}

    cols = list(basket_bool.columns)
    mat = basket_bool.to_numpy(dtype=bool)
    min_count = min_support * n_inv

    # Level 1 frequent items
    col_counts = mat.sum(axis=0)
    col_idx = {c: i for i, c in enumerate(cols)}
    frequent: Dict[FrozenSet[str], float] = {}
    current_level: List[FrozenSet[str]] = []
    for i, c in enumerate(cols):
        if col_counts[i] >= min_count:
            iset = frozenset((c,))
            frequent[iset] = float(col_counts[i] / n_inv)
            current_level.append(iset)

    # Levels 2..max_len with Apriori downward-closure pruning
    k = 2
    while current_level and k <= max_len:
        prev_set = set(current_level)
        candidates: set[FrozenSet[str]] = set()
        for i in range(len(current_level)):
            for j in range(i + 1, len(current_level)):
                union = current_level[i] | current_level[j]
                if len(union) == k and union not in candidates:
                    # Prune if any (k-1)-subset is not frequent
                    if all((union - {item}) in prev_set for item in union):
                        candidates.add(union)

        next_level: List[FrozenSet[str]] = []
        for cand in candidates:
            idxs = [col_idx[item] for item in cand]
            count = int(mat[:, idxs].all(axis=1).sum())
            if count >= min_count:
                frequent[cand] = float(count / n_inv)
                next_level.append(cand)

        current_level = next_level
        k += 1

    return frequent


def _build_association_rules(
    frequent: Dict[FrozenSet[str], float],
    min_confidence: float,
    min_lift: float,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for itemset, sup in frequent.items():
        if len(itemset) < 2:
            continue
        items = list(itemset)
        for r in range(1, len(items)):
            for ant_tuple in combinations(items, r):
                ant = frozenset(ant_tuple)
                con = itemset - ant
                ant_sup = frequent.get(ant)
                con_sup = frequent.get(con)
                if not ant_sup or not con_sup:
                    continue
                conf = sup / ant_sup
                if conf < min_confidence:
                    continue
                lift = conf / con_sup
                if lift < min_lift:
                    continue
                leverage = sup - (ant_sup * con_sup)
                conviction = (1.0 - con_sup) / (1.0 - conf) if conf < 1.0 else np.inf
                rows.append(
                    {
                        "antecedents": ant,
                        "consequents": con,
                        "antecedent support": ant_sup,
                        "consequent support": con_sup,
                        "support": sup,
                        "confidence": conf,
                        "lift": lift,
                        "leverage": leverage,
                        "conviction": conviction,
                    }
                )
    return pd.DataFrame(rows)


def _mine_rules(
    basket_bool: pd.DataFrame,
    min_support: float,
    min_confidence: float,
    min_lift: float,
    label_lookup: Dict[str, str] | None = None,
    max_len: int = 3,
) -> pd.DataFrame:
    frequent = _apriori(basket_bool, min_support=min_support, max_len=max_len)
    if not frequent:
        return pd.DataFrame(
            columns=[
                "antecedents", "consequents", "antecedent_support",
                "consequent_support", "support", "confidence", "lift",
                "leverage", "conviction",
            ]
        )

    rules = _build_association_rules(
        frequent, min_confidence=min_confidence, min_lift=min_lift
    )
    if rules.empty:
        return pd.DataFrame(
            columns=[
                "antecedents", "consequents", "antecedent_support",
                "consequent_support", "support", "confidence", "lift",
                "leverage", "conviction",
            ]
        )

    rules["antecedents"] = rules["antecedents"].apply(lambda s: _format_itemset(s, label_lookup))
    rules["consequents"] = rules["consequents"].apply(lambda s: _format_itemset(s, label_lookup))
    rules["rule"] = rules["antecedents"] + "  →  " + rules["consequents"]

    # Add invoice counts and evidence tier
    n_inv = len(basket_bool)
    rules["co_occurrence_count"] = (rules["support"] * n_inv).round().astype("int64")
    rules["antecedent_count"] = (rules["antecedent support"] * n_inv).round().astype("int64")
    rules["consequent_count"] = (rules["consequent support"] * n_inv).round().astype("int64")
    rules["strength_tier"] = np.where(
        rules["co_occurrence_count"] >= config.BASKET_MIN_ACTIONABLE_INVOICES,
        f"Actionable (>={config.BASKET_MIN_ACTIONABLE_INVOICES} inv)",
        f"Exploratory (<{config.BASKET_MIN_ACTIONABLE_INVOICES} inv)",
    )

    keep_cols = [
        "rule", "antecedents", "consequents", "strength_tier",
        "co_occurrence_count", "antecedent_count", "consequent_count",
        "support", "confidence", "lift",
        "antecedent support", "consequent support", "leverage", "conviction",
    ]
    rules = rules[[c for c in keep_cols if c in rules.columns]].rename(
        columns={
            "antecedent support": "antecedent_support",
            "consequent support": "consequent_support",
        }
    )

    num_cols = ["support", "confidence", "lift", "antecedent_support",
                "consequent_support", "leverage", "conviction"]
    for c in num_cols:
        if c in rules.columns:
            rules[c] = rules[c].replace([np.inf, -np.inf], np.nan).round(4)

    rules = rules.sort_values(
        by=["lift", "confidence", "support"], ascending=[False, False, False]
    ).reset_index(drop=True)
    return rules


def _plot_rules(
    rules: pd.DataFrame,
    title_prefix: str,
    out_path_str: str,
    top_n: int = 15,
) -> None:
    plt.style.use(config.PLOT_STYLE)

    fig, (ax_bar, ax_sc) = plt.subplots(
        1, 2, figsize=(14.2, max(5.0, min(top_n, max(len(rules), 4)) * 0.36 + 2.2)),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    if rules.empty:
        ax_bar.text(0.5, 0.5, "No rules met thresholds", ha="center", va="center", fontsize=12)
        ax_sc.text(0.5, 0.5, "No rules met thresholds", ha="center", va="center", fontsize=12)
    else:
        top = rules.head(top_n).sort_values("lift", ascending=True)
        # Shorten long labels for plot
        short_labels = [
            (r[:46] + "…") if len(r) > 47 else r for r in top["rule"].tolist()
        ]
        y = np.arange(len(top))
        bars = ax_bar.barh(y, top["lift"], color=config.PALETTE_PRIMARY, height=0.66)
        ax_bar.axvline(1.0, color=config.PALETTE_ACCENT, linestyle="--", linewidth=1.4,
                       label="Lift = 1.0 (Random)")
        ax_bar.set_yticks(y)
        ax_bar.set_yticklabels(short_labels, fontsize=8.3)
        ax_bar.set_xlabel("Lift Ratio", fontsize=10, fontweight="bold")
        ax_bar.set_title(f"Top {len(top)} Rules Ranked by Lift", fontsize=11.3, fontweight="bold")
        for bar, val, cnt in zip(bars, top["lift"], top["co_occurrence_count"]):
            ax_bar.text(val + max(top["lift"]) * 0.012, bar.get_y() + bar.get_height() / 2,
                        f"{val:.2f}x (n={int(cnt)})", va="center", fontsize=7.6)
        ax_bar.set_xlim(0, max(top["lift"]) * 1.24)
        ax_bar.legend(loc="lower right", frameon=True, fontsize=8.5)

        sc = ax_sc.scatter(
            rules["support"],
            rules["confidence"],
            c=rules["lift"],
            cmap="viridis",
            s=42 + rules["lift"] * 8,
            alpha=0.82,
            edgecolors="white",
            linewidth=0.5,
        )
        cbar = plt.colorbar(sc, ax=ax_sc)
        cbar.set_label("Lift", fontsize=9.5, fontweight="bold")
        ax_sc.set_xlabel("Support (Fraction of Invoices)", fontsize=10, fontweight="bold")
        ax_sc.set_ylabel("Confidence", fontsize=10, fontweight="bold")
        ax_sc.set_title(f"Support vs. Confidence ({len(rules)} Rules)",
                        fontsize=11.3, fontweight="bold")

    fig.suptitle(f"{title_prefix} Association Rules — Market Basket Analysis",
                 fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path_str, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def run_market_basket_analysis(
    enriched_tx: pd.DataFrame,
    products: pd.DataFrame,
) -> MarketBasketResult:
    # Build category and product basket matrices
    cat_basket = _build_basket_matrix(enriched_tx, "category")
    prod_basket = _build_basket_matrix(enriched_tx, "product_id")

    cat_basket.astype("int8").to_csv(config.CSV_DIR / "basket_matrix_category.csv")
    prod_basket.astype("int8").to_csv(config.CSV_DIR / "basket_matrix_product.csv")

    logger.info(
        "Built basket matrices: category=%s, product=%s",
        cat_basket.shape, prod_basket.shape,
    )

    # Map product_id to label to avoid duplicate names
    prod_lookup = {
        str(r["product_id"]): f"{r['product_id']}:{r['product_name']}"
        for _, r in products[["product_id", "product_name"]].iterrows()
    }

    # Mine association rules
    cat_rules = _mine_rules(
        cat_basket,
        min_support=config.BASKET_CATEGORY_MIN_SUPPORT,
        min_confidence=config.BASKET_CATEGORY_MIN_CONFIDENCE,
        min_lift=config.BASKET_CATEGORY_MIN_LIFT,
        max_len=3,
    )

    # Lower support for sparse product pairs
    prod_rules = _mine_rules(
        prod_basket,
        min_support=config.BASKET_PRODUCT_MIN_SUPPORT,
        min_confidence=config.BASKET_PRODUCT_MIN_CONFIDENCE,
        min_lift=config.BASKET_PRODUCT_MIN_LIFT,
        label_lookup=prod_lookup,
        max_len=2,
    )

    cat_rules.to_csv(config.CSV_DIR / "association_rules_category.csv", index=False)
    prod_rules.to_csv(config.CSV_DIR / "association_rules_product.csv", index=False)

    _plot_rules(
        cat_rules,
        "Category-Level (Actionable: 85–226 Invoices)",
        str(config.IMAGES_DIR / "12_basket_category_rules_lift.png"),
        top_n=15,
    )
    _plot_rules(
        prod_rules,
        "Product-Level (Exploratory Low Support — Unique product_id)",
        str(config.IMAGES_DIR / "13_basket_product_rules_lift.png"),
        top_n=15,
    )

    logger.info(
        "Market basket mining complete: category_rules=%d, product_rules=%d",
        len(cat_rules), len(prod_rules),
    )
    return MarketBasketResult(
        n_invoices=int(cat_basket.shape[0]),
        n_categories=int(cat_basket.shape[1]),
        n_products=int(prod_basket.shape[1]),
        category_rules=cat_rules,
        product_rules=prod_rules,
    )
