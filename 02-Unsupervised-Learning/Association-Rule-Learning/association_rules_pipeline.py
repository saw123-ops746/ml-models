"""
association_rules_pipeline.py
=============================
End-to-end Association Rule Learning pipeline on the UCI Online Retail dataset.

Steps (the same numbering is used in Chapter 10 of the website):
  1. Load the dataset                      8. Mine frequent itemsets (FP-Growth)
  2. Inspect columns, size, missing values 9. Generate association rules
  3. Clean cancellations / bad quantities 10. Compute support, confidence, lift,
  4. Drop unusable identifiers                leverage, conviction
  5. Build the transaction-item baskets   11. Filter rules with thresholds
  6. Encode baskets into a binary matrix  12. Sort / inspect strongest rules
  7. Mine frequent itemsets (Apriori)     13. Compare Apriori and FP-Growth
                                          14. Save results to CSV

Run it directly:
    python association_rules_pipeline.py --data data/online_retail.xlsx

Nothing in this file contains hard-coded results: every number is computed from
the dataset you supply. Get the dataset with:  python download_dataset.py
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

DATASET_URL = "https://archive.ics.uci.edu/dataset/352/online+retail"
DATASET_ZIP_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"

REQUIRED_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
]


# --------------------------------------------------------------------------
# Configuration: every filtering / selection decision lives here
# --------------------------------------------------------------------------
@dataclass
class Config:
    data_path: str = "data/online_retail.xlsx"
    country: str | None = "United Kingdom"   # None -> use every country
    top_n_products: int = 100                # keep the N products found in most invoices
    min_basket_size: int = 2                 # drop invoices with fewer items (after item filtering)
    min_support: float = 0.02                # relative support threshold for Apriori/FP-Growth
    min_confidence: float = 0.30             # confidence threshold for rule generation
    min_lift: float = 1.0                    # extra filter applied when inspecting rules
    max_itemset_len: int | None = 4          # cap itemset size to keep runtime predictable
    threshold_grid: list = field(default_factory=lambda: [0.01, 0.015, 0.02, 0.03, 0.04, 0.05])
    results_dir: str = "results"


# --------------------------------------------------------------------------
# Steps 1-2: load and inspect
# --------------------------------------------------------------------------
def load_dataset(path: str) -> pd.DataFrame:
    """Step 1 - load the real UCI file (xlsx or csv). Fail loudly if it is missing."""
    p = Path(path)
    if not p.exists():
        sys.exit(
            f"\nDataset not found at '{p}'.\n"
            "The UCI Online Retail dataset is required; no substitute data is created.\n"
            f"  Option A: python download_dataset.py\n"
            f"  Option B: download it manually from {DATASET_URL}\n"
            "            (zip contains 'Online Retail.xlsx'), then save it as data/online_retail.xlsx\n"
        )
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p, dtype={"InvoiceNo": str, "StockCode": str}, encoding="latin-1")
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    else:
        # dtype=str on the identifiers stops pandas turning '536365' into a number
        # and keeps codes such as '85123A' intact.
        df = pd.read_excel(p, dtype={"InvoiceNo": str, "StockCode": str}, engine="openpyxl")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"Unexpected file layout: missing columns {missing}. Found {list(df.columns)}")
    return df


def inspect_dataset(df: pd.DataFrame) -> dict:
    """Step 2 - report actual columns, dimensions, dtypes and missing values."""
    info = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "distinct_invoices": int(df["InvoiceNo"].nunique()),
        "distinct_stock_codes": int(df["StockCode"].nunique()),
        "cancelled_invoice_rows": int(df["InvoiceNo"].astype(str).str.startswith("C").sum()),
        "date_min": str(df["InvoiceDate"].min()),
        "date_max": str(df["InvoiceDate"].max()),
    }
    print("=== Dataset inspection ===")
    print(f"Rows x columns : {df.shape[0]:,} x {df.shape[1]}")
    print(f"Date range     : {info['date_min']}  ->  {info['date_max']}")
    print(f"Invoices       : {info['distinct_invoices']:,}   Stock codes: {info['distinct_stock_codes']:,}")
    print("Missing values per column:")
    print(df.isna().sum().to_string())
    print(f"Rows on cancellation invoices ('C' prefix): {info['cancelled_invoice_rows']:,}\n")
    return info


# --------------------------------------------------------------------------
# Steps 3-4: cleaning
# --------------------------------------------------------------------------
def clean_transactions(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    """Steps 3-4 - apply and LOG every cleaning rule, in order."""
    log = {"rows_start": int(len(df))}
    d = df.copy()

    # 4a. unusable identifiers: grouping needs InvoiceNo, items need StockCode
    d = d.dropna(subset=["InvoiceNo", "StockCode"])
    d["InvoiceNo"] = d["InvoiceNo"].astype(str).str.strip()
    d["StockCode"] = d["StockCode"].astype(str).str.strip().str.upper()
    log["after_dropping_missing_ids"] = int(len(d))

    # 3a. cancelled invoices: the source marks them with a leading 'C'
    d = d[~d["InvoiceNo"].str.startswith("C")]
    log["after_removing_cancelled_invoices"] = int(len(d))

    # 3b. non-positive quantities (returns, write-offs, adjustments)
    d = d[d["Quantity"] > 0]
    log["after_removing_nonpositive_quantity"] = int(len(d))

    # 3c. zero / negative prices are stock adjustments, not purchases
    d = d[d["UnitPrice"] > 0]
    log["after_removing_nonpositive_price"] = int(len(d))

    # 4b. non-product codes (POST, DOT, M, BANK CHARGES, AMAZONFEE, ...).
    #     Real products start with a 5-digit number (optionally with a letter suffix).
    d = d[d["StockCode"].str.match(r"^\d{5}")]
    log["after_removing_non_product_codes"] = int(len(d))

    # Optional documented subset: one country
    if cfg.country:
        d = d[d["Country"] == cfg.country]
    log["after_country_filter"] = int(len(d))
    log["country_filter"] = cfg.country or "all countries"

    # CustomerID is NOT required: invoices are the transactions. Rows with a missing
    # CustomerID are kept, and we report how many remain so the choice is visible.
    log["rows_with_missing_customer_id_kept"] = int(d["CustomerID"].isna().sum())
    log["rows_final_clean"] = int(len(d))
    return d, log


# --------------------------------------------------------------------------
# Step 5-6: baskets and encoding
# --------------------------------------------------------------------------
def make_labels(d: pd.DataFrame, max_len: int = 30) -> dict:
    """Readable, unique label per StockCode (most common description, title-cased)."""
    desc = (
        d.dropna(subset=["Description"])
        .assign(Description=lambda x: x["Description"].astype(str).str.strip())
        .groupby("StockCode")["Description"]
        .agg(lambda s: s.value_counts().idxmax())
    )
    labels, seen = {}, set()
    for code in d["StockCode"].unique():
        text = str(desc.get(code, code)).title()
        text = text if len(text) <= max_len else text[: max_len - 1].rstrip() + "…"
        if text in seen:                      # keep labels unique
            text = f"{text} ({code})"
        seen.add(text)
        labels[code] = text
    return labels


def build_baskets(d: pd.DataFrame, cfg: Config):
    """Step 5 - group rows into invoices; keep the top-N products; drop tiny baskets."""
    # Count each product at most ONCE per invoice (drop duplicate invoice/product rows)
    inv_item = d[["InvoiceNo", "StockCode"]].drop_duplicates()
    invoices_before = int(inv_item["InvoiceNo"].nunique())

    freq = inv_item["StockCode"].value_counts()          # = number of invoices containing the item
    keep = set(freq.head(cfg.top_n_products).index)
    inv_item = inv_item[inv_item["StockCode"].isin(keep)]

    sizes = inv_item.groupby("InvoiceNo")["StockCode"].transform("size")
    inv_item = inv_item[sizes >= cfg.min_basket_size]

    baskets = inv_item.groupby("InvoiceNo")["StockCode"].apply(lambda s: sorted(s)).tolist()
    meta = {
        "invoices_before_item_filter": invoices_before,
        "distinct_products_before_item_filter": int(freq.size),
        "products_kept": int(len(keep)),
        "min_basket_size": cfg.min_basket_size,
        "transactions_in_subset": int(len(baskets)),
    }
    return baskets, meta


def encode_baskets(baskets: list) -> pd.DataFrame:
    """Step 6 - one-hot encode: rows = invoices, columns = StockCode, values = True/False."""
    te = TransactionEncoder()
    arr = te.fit(baskets).transform(baskets)
    return pd.DataFrame(arr, columns=te.columns_).astype(bool)


# --------------------------------------------------------------------------
# Steps 7-10: mining and rules
# --------------------------------------------------------------------------
def _timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def mine_apriori(basket_df, cfg, min_support=None):
    """Step 7."""
    ms = cfg.min_support if min_support is None else min_support
    return _timed(apriori, basket_df, min_support=ms, use_colnames=True, max_len=cfg.max_itemset_len)


def mine_fpgrowth(basket_df, cfg, min_support=None):
    """Step 8."""
    ms = cfg.min_support if min_support is None else min_support
    return _timed(fpgrowth, basket_df, min_support=ms, use_colnames=True, max_len=cfg.max_itemset_len)


def make_rules(freq: pd.DataFrame, n_transactions: int, min_confidence: float) -> pd.DataFrame:
    """
    Steps 9-10. mlxtend's association_rules signature changed across versions
    (newer releases require `num_itemsets`), so we inspect the installed signature
    instead of assuming one.
    """
    if freq.empty or (freq["itemsets"].map(len) < 2).all():
        return pd.DataFrame()
    params = inspect.signature(association_rules).parameters
    kwargs = dict(metric="confidence", min_threshold=min_confidence)
    if "num_itemsets" in params:
        kwargs["num_itemsets"] = n_transactions
    rules = association_rules(freq, **kwargs)
    keep = ["antecedents", "consequents", "antecedent support", "consequent support",
            "support", "confidence", "lift", "leverage", "conviction"]
    return rules[keep].reset_index(drop=True)


def verify_rules(rules: pd.DataFrame, basket_df: pd.DataFrame, n_check: int = 25) -> int:
    """
    Independent check: recompute the five metrics straight from the binary matrix
    for a sample of rules and assert they match mlxtend's output.
    """
    if rules.empty:
        return 0
    m = basket_df.values
    cols = {c: i for i, c in enumerate(basket_df.columns)}
    N = m.shape[0]

    def sup(items):
        return m[:, [cols[i] for i in items]].all(axis=1).sum() / N

    sample = rules.sample(min(n_check, len(rules)), random_state=0)
    for _, r in sample.iterrows():
        a, c = set(r["antecedents"]), set(r["consequents"])
        s_a, s_c, s_ac = sup(a), sup(c), sup(a | c)
        conf = s_ac / s_a
        lift = conf / s_c
        lev = s_ac - s_a * s_c
        conv = np.inf if np.isclose(conf, 1.0) else (1 - s_c) / (1 - conf)
        assert np.isclose(s_ac, r["support"]), "support mismatch"
        assert np.isclose(conf, r["confidence"]), "confidence mismatch"
        assert np.isclose(lift, r["lift"]), "lift mismatch"
        assert np.isclose(lev, r["leverage"]), "leverage mismatch"
        if np.isfinite(conv) and np.isfinite(r["conviction"]):
            assert np.isclose(conv, r["conviction"]), "conviction mismatch"
        else:
            assert (not np.isfinite(conv)) == (not np.isfinite(r["conviction"])), "conviction inf mismatch"
    return int(len(sample))


def compare_miners(ap: pd.DataFrame, fp: pd.DataFrame) -> dict:
    """Step 13 - are the two result sets identical (same itemsets, same supports)?"""
    a = {frozenset(i): round(float(s), 10) for i, s in zip(ap["itemsets"], ap["support"])}
    f = {frozenset(i): round(float(s), 10) for i, s in zip(fp["itemsets"], fp["support"])}
    return {
        "apriori_itemsets": len(a),
        "fpgrowth_itemsets": len(f),
        "same_itemsets": set(a) == set(f),
        "same_supports": set(a) == set(f) and all(a[k] == f[k] for k in a),
        "only_in_apriori": len(set(a) - set(f)),
        "only_in_fpgrowth": len(set(f) - set(a)),
    }


def threshold_analysis(basket_df, cfg) -> pd.DataFrame:
    """Frequent-itemset and rule counts across several minimum supports (same basket matrix)."""
    n = len(basket_df)
    rows = []
    for ms in sorted(cfg.threshold_grid, reverse=True):
        fi, secs = mine_fpgrowth(basket_df, cfg, min_support=ms)
        rules = make_rules(fi, n, cfg.min_confidence)
        rows.append({"min_support": ms, "frequent_itemsets": len(fi),
                     "rules": len(rules), "fpgrowth_seconds": round(secs, 3)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Helpers for display / saving
# --------------------------------------------------------------------------
def fmt_itemset(items, labels) -> str:
    return " + ".join(labels.get(i, i) for i in sorted(items))


def readable(df: pd.DataFrame, labels: dict) -> pd.DataFrame:
    """Replace frozensets by readable strings (for CSV output / printing)."""
    out = df.copy()
    for col in ("itemsets", "antecedents", "consequents"):
        if col in out.columns:
            out[col] = out[col].map(lambda s: fmt_itemset(s, labels))
    return out


def run_pipeline(cfg: Config, verbose: bool = True) -> dict:
    """Run steps 1-13 and return everything the graph script (and you) may need."""
    raw = load_dataset(cfg.data_path)
    info = inspect_dataset(raw)
    clean, clean_log = clean_transactions(raw, cfg)
    labels = make_labels(clean)
    baskets, basket_meta = build_baskets(clean, cfg)
    if not baskets:
        sys.exit("No transactions left after filtering - relax the configuration.")
    basket_df = encode_baskets(baskets)
    n = len(basket_df)

    ap, t_ap = mine_apriori(basket_df, cfg)
    fp, t_fp = mine_fpgrowth(basket_df, cfg)
    comparison = compare_miners(ap, fp)
    comparison.update(apriori_seconds=round(t_ap, 3), fpgrowth_seconds=round(t_fp, 3))

    rules = make_rules(fp, n, cfg.min_confidence)
    checked = verify_rules(rules, basket_df)
    thresholds = threshold_analysis(basket_df, cfg)

    if verbose:
        print("=== Cleaning log ===")
        print(json.dumps(clean_log, indent=2))
        print("\n=== Transaction subset ===")
        print(json.dumps(basket_meta, indent=2))
        print(f"\nBasket matrix: {basket_df.shape[0]:,} invoices x {basket_df.shape[1]} products")
        print("\n=== Apriori vs FP-Growth ===")
        print(json.dumps(comparison, indent=2))
        print(f"\nRules generated: {len(rules):,}  (metrics re-verified for {checked} sampled rules)")
        if not rules.empty:
            view = rules[(rules["lift"] >= cfg.min_lift)].sort_values(
                ["lift", "confidence"], ascending=False).head(10)
            print("\nTop rules by lift (min_lift filter applied):")
            print(readable(view, labels).to_string(index=False))
        print("\n=== Threshold analysis ===")
        print(thresholds.to_string(index=False))

    return dict(cfg=cfg, info=info, clean_log=clean_log, basket_meta=basket_meta,
                basket_df=basket_df, labels=labels, apriori=ap, fpgrowth=fp,
                comparison=comparison, rules=rules, thresholds=thresholds,
                rules_verified=checked)


def save_results(res: dict) -> None:
    """Step 14 - write every computed table to CSV/JSON."""
    out = Path(res["cfg"].results_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = res["labels"]
    readable(res["apriori"], labels).to_csv(out / "frequent_itemsets_apriori.csv", index=False)
    readable(res["fpgrowth"], labels).to_csv(out / "frequent_itemsets_fpgrowth.csv", index=False)
    if not res["rules"].empty:
        readable(res["rules"], labels).to_csv(out / "association_rules.csv", index=False)
    res["thresholds"].to_csv(out / "threshold_analysis.csv", index=False)
    summary = {"config": asdict(res["cfg"]), "dataset": res["info"], "cleaning": res["clean_log"],
               "subset": res["basket_meta"], "comparison": res["comparison"]}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved CSV/JSON results to '{out}/'")


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(description="Association rule mining on UCI Online Retail")
    d = Config()
    p.add_argument("--data", default=d.data_path)
    p.add_argument("--country", default=d.country, help="country to keep (default: United Kingdom)")
    p.add_argument("--all-countries", action="store_true", help="do not filter by country")
    p.add_argument("--top-n", type=int, default=d.top_n_products)
    p.add_argument("--min-basket-size", type=int, default=d.min_basket_size)
    p.add_argument("--min-support", type=float, default=d.min_support)
    p.add_argument("--min-confidence", type=float, default=d.min_confidence)
    p.add_argument("--min-lift", type=float, default=d.min_lift)
    p.add_argument("--max-len", type=int, default=d.max_itemset_len)
    p.add_argument("--results-dir", default=d.results_dir)
    a = p.parse_args(argv)
    return Config(data_path=a.data, country=None if a.all_countries else a.country,
                  top_n_products=a.top_n, min_basket_size=a.min_basket_size,
                  min_support=a.min_support, min_confidence=a.min_confidence,
                  min_lift=a.min_lift, max_itemset_len=a.max_len, results_dir=a.results_dir)


if __name__ == "__main__":
    result = run_pipeline(parse_args())
    save_results(result)
