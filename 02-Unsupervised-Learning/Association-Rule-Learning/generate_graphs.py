"""
generate_graphs.py
==================
Reproduces the eight data-based graphs used on the website, from the real
UCI Online Retail dataset. All plotted numbers are computed here; none are hard-coded.

    python generate_graphs.py                       # uses data/online_retail.xlsx
    python generate_graphs.py --data path/to/file   # custom location
    python generate_graphs.py --top-n 150 --min-support 0.015

Outputs
    assets/images/*.png                   the eight graphs
    assets/data/results_summary.js/.json  the actual numbers + takeaways shown on the website
    results/*.csv                         itemsets, rules, threshold analysis (via the pipeline)

The data preparation and mining live in association_rules_pipeline.py (Chapter 10 of the
website), so the website, the graphs and the CSV files all come from the same code path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import association_rules_pipeline as arl

# ---- visual style: validated categorical slots 1-3 (blue, orange, aqua), light surface ----
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SIZE_COLORS = {1: BLUE, 2: ORANGE, 3: AQUA, 4: "#6250d6"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.labelsize": 11, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.family": "DejaVu Sans",
})


def settings_note(cfg, n_tx, n_items):
    country = cfg.country or "all countries"
    return (f"Subset: {country} · {n_tx:,} invoices · top {n_items} products · "
            f"min support = {cfg.min_support:g}")


def footer(fig, text):
    fig.text(0.01, 0.01, text, fontsize=8.5, color=INK2, ha="left", va="bottom")


def short(label, n=34):
    return label if len(label) <= n else label[: n - 1] + "…"


def save(fig, out_dir, name):
    path = Path(out_dir) / name
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def itemset_table(freq, labels):
    t = freq.copy()
    t["size"] = t["itemsets"].map(len)
    t["label"] = t["itemsets"].map(lambda s: arl.fmt_itemset(s, labels))
    return t


def rule_text(r, labels):
    return f"{arl.fmt_itemset(r['antecedents'], labels)} → {arl.fmt_itemset(r['consequents'], labels)}"


# ------------------------------------------------------------------ graph 1
def graph1(res, out_dir):
    d, labels, cfg = res["basket_df"], res["labels"], res["cfg"]
    n = len(d)
    counts = d.sum().sort_values(ascending=False).head(15)         # invoices containing each item
    fig, ax = plt.subplots(figsize=(11, 7))
    y = np.arange(len(counts))[::-1]
    ax.barh(y, counts.values, color=BLUE, height=0.7)
    ax.set_yticks(y, [short(labels[c]) for c in counts.index])
    for yi, v in zip(y, counts.values):
        ax.text(v + counts.max() * 0.01, yi, f"{int(v):,}  (support {v / n:.3f})",
                va="center", fontsize=9, color=INK)
    ax.set_xlim(0, counts.max() * 1.22)
    ax.set_xlabel("Number of distinct invoices containing the product")
    ax.set_ylabel("Product")
    ax.set_title("Graph 1 - Most Frequently Purchased Products (invoice counts)")
    ax.grid(axis="y", visible=False)
    footer(fig, settings_note(cfg, n, d.shape[1]) + " · each product counted once per invoice")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out_dir, "association-item-frequency.png")
    top = counts.index[0]
    return [
        f"The most frequent product, {labels[top]}, appears in {int(counts.iloc[0]):,} of {n:,} invoices "
        f"(support {counts.iloc[0] / n:.3f}).",
        f"The 15th most frequent product still appears in {int(counts.iloc[-1]):,} invoices "
        f"(support {counts.iloc[-1] / n:.3f}).",
        "Counts are invoices containing the product, not units sold.",
    ], {"top_product": labels[top], "top_count": int(counts.iloc[0])}


# ------------------------------------------------------------------ graph 2
def graph2(res, out_dir):
    labels, cfg = res["labels"], res["cfg"]
    t = itemset_table(res["fpgrowth"], labels).sort_values("support", ascending=False)
    singles = t[t["size"] == 1].head(4)
    pairs = t[t["size"] == 2].head(4)
    triples = t[t["size"] == 3].head(2)
    sel = pd.concat([singles, pairs, triples])
    # check the anti-monotone property on the real numbers
    sup1 = {next(iter(s)): v for s, v in zip(t[t["size"] == 1]["itemsets"], t[t["size"] == 1]["support"])}
    for _, r in sel[sel["size"] > 1].iterrows():
        assert r["support"] <= min(sup1[i] for i in r["itemsets"]) + 1e-12, "anti-monotone check failed"
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(sel) + 2.8))
    y = np.arange(len(sel))[::-1]
    colors = [SIZE_COLORS[s] for s in sel["size"]]
    ax.barh(y, sel["support"], color=colors, height=0.7)
    ax.set_yticks(y, [short(l, 60) for l in sel["label"]])
    for yi, v in zip(y, sel["support"]):
        ax.text(v + sel["support"].max() * 0.01, yi, f"{v:.4f}", va="center", fontsize=9)
    ax.set_xlim(0, sel["support"].max() * 1.15)
    ax.set_xlabel("Support (share of invoices containing every item in the itemset)")
    ax.set_ylabel("Itemset")
    ax.set_title("Graph 2 - Support of Single Items vs Multi-Item Itemsets")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SIZE_COLORS[s]) for s in sorted(sel["size"].unique())]
    ax.legend(handles, [f"{s}-item itemsets" for s in sorted(sel["size"].unique())],
              loc="lower right", frameon=False)
    footer(fig, settings_note(cfg, len(res["basket_df"]), res["basket_df"].shape[1])
           + " · selection: highest-support itemsets of each size")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out_dir, "association-itemset-support.png")
    tk = []
    if len(singles) and len(pairs):
        tk.append(f"The top single item has support {singles['support'].iloc[0]:.4f}; the top pair has "
                  f"{pairs['support'].iloc[0]:.4f}.")
    tk.append("Every displayed multi-item itemset has support no larger than any of its own items "
              "(checked in code).")
    if len(triples):
        tk.append(f"Three-item itemsets are rarer still, at most {triples['support'].iloc[0]:.4f}.")
    return tk, {}


# ------------------------------------------------------------------ graphs 3 & 4
def itemset_chart(res, freq, out_dir, fname, title, algo):
    labels, cfg = res["labels"], res["cfg"]
    t = itemset_table(freq, labels)
    multi = t[t["size"] >= 2].sort_values(["support", "size"], ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(11, 7.2))
    if multi.empty:
        ax.text(0.5, 0.5, f"No itemsets with 2+ items reach min support {cfg.min_support:g}.\n"
                          "Lower --min-support or raise --top-n.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
    else:
        y = np.arange(len(multi))[::-1]
        ax.barh(y, multi["support"], color=[SIZE_COLORS[s] for s in multi["size"]], height=0.7)
        ax.set_yticks(y, [short(l, 62) for l in multi["label"]])
        for yi, v in zip(y, multi["support"]):
            ax.text(v + multi["support"].max() * 0.01, yi, f"{v:.4f}", va="center", fontsize=9)
        ax.axvline(cfg.min_support, color=INK2, linestyle="--", linewidth=1.2)
        ax.text(cfg.min_support, len(multi) - 0.35, f" min support = {cfg.min_support:g}",
                fontsize=9, color=INK2, va="bottom")
        ax.set_xlim(0, multi["support"].max() * 1.15)
        sizes = sorted(multi["size"].unique())
        ax.legend([plt.Rectangle((0, 0), 1, 1, color=SIZE_COLORS[s]) for s in sizes],
                  [f"{s}-item itemsets" for s in sizes], loc="lower right", frameon=False)
    ax.set_xlabel("Support (share of invoices)")
    ax.set_ylabel("Frequent itemset")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    n_total = len(freq)
    footer(fig, settings_note(cfg, len(res["basket_df"]), res["basket_df"].shape[1])
           + f" · {algo} found {n_total:,} frequent itemsets in total; chart shows the top 15 with 2+ items")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out_dir, fname)
    return multi, t


def graph3(res, out_dir):
    multi, t = itemset_chart(res, res["apriori"], out_dir, "association-apriori-itemsets.png",
                             "Graph 3 - Frequent Itemsets Found by Apriori", "Apriori")
    counts = t["size"].value_counts().sort_index()
    tk = [f"Apriori returned {len(t):,} frequent itemsets: " +
          ", ".join(f"{int(c):,} of size {int(s)}" for s, c in counts.items()) + ".",
          f"Runtime on this subset: {res['comparison']['apriori_seconds']} s."]
    if not multi.empty:
        tk.append(f"The strongest multi-item itemset has support {multi['support'].iloc[0]:.4f}.")
    return tk, {}


def graph4(res, out_dir):
    multi, t = itemset_chart(res, res["fpgrowth"], out_dir, "association-fpgrowth-itemsets.png",
                             "Graph 4 - Frequent Itemsets Found by FP-Growth", "FP-Growth")
    c = res["comparison"]
    if c["same_itemsets"] and c["same_supports"]:
        same = "FP-Growth and Apriori returned exactly the same itemsets with identical supports."
    else:
        same = (f"The two algorithms DIFFER ({c['only_in_apriori']} only in Apriori, "
                f"{c['only_in_fpgrowth']} only in FP-Growth) - investigate before trusting results.")
    tk = [same,
          f"FP-Growth took {c['fpgrowth_seconds']} s versus {c['apriori_seconds']} s for Apriori on this subset."]
    return tk, {"algorithms_agree": bool(c["same_itemsets"] and c["same_supports"])}


# ------------------------------------------------------------------ graphs 5 & 6
def _annotate_rules(ax, rules, xcol, ycol, labels):
    picks = []
    for name, idx in (("highest lift", rules["lift"].idxmax()),
                      ("highest confidence", rules["confidence"].idxmax()),
                      ("highest support", rules["support"].idxmax())):
        if idx not in [p[1] for p in picks]:
            picks.append((name, idx))
    offsets = [(-120, 28), (-30, -55), (40, 35)]
    for (name, idx), off in zip(picks, offsets):
        r = rules.loc[idx]
        ax.annotate(f"{name}:\n{short(rule_text(r, labels), 48)}", (r[xcol], r[ycol]),
                    xytext=off, textcoords="offset points", fontsize=8.2, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8),
                    bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=GRID))
    return picks


def _no_rules(out_dir, fname, title, cfg):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.text(0.5, 0.5, "No rules met the thresholds.\nLower --min-support or --min-confidence.",
            ha="center", va="center", fontsize=12)
    ax.set_axis_off(); ax.set_title(title)
    save(fig, out_dir, fname)


def graph5(res, out_dir):
    rules, labels, cfg = res["rules"], res["labels"], res["cfg"]
    title = "Graph 5 - Rule Confidence vs Lift (point size = support)"
    if rules.empty:
        _no_rules(out_dir, "association-confidence-lift.png", title, cfg)
        return ["No rules were generated with the current thresholds."], {}
    fig, ax = plt.subplots(figsize=(11, 7))
    sizes = 40 + 2600 * rules["support"]
    ax.scatter(rules["confidence"], rules["lift"], s=sizes, c=BLUE, alpha=0.6,
               edgecolors=SURFACE, linewidths=1.5)
    ax.axhline(1.0, color=ORANGE, linewidth=1.8)
    ax.text(1, 1.0, "lift = 1 (independence) ", color=ORANGE, va="top", ha="right", fontsize=9,
            transform=ax.get_yaxis_transform())
    _annotate_rules(ax, rules, "confidence", "lift", labels)
    ax.set_xlabel("Confidence P(consequent | antecedent)")
    ax.set_ylabel("Lift")
    ax.set_title(title)
    ax.margins(x=0.12, y=0.18)
    n_above = int((rules["lift"] > 1).sum())
    footer(fig, settings_note(cfg, len(res["basket_df"]), res["basket_df"].shape[1])
           + f" · min confidence = {cfg.min_confidence:g} · {len(rules):,} rules")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out_dir, "association-confidence-lift.png")
    return [f"{n_above:,} of {len(rules):,} rules ({100 * n_above / len(rules):.1f}%) have lift above 1.",
            f"Lift ranges from {rules['lift'].min():.2f} to {rules['lift'].max():.2f}; "
            f"confidence from {rules['confidence'].min():.2f} to {rules['confidence'].max():.2f}.",
            "A rule can have high confidence and lift close to 1 when its consequent is simply popular."], {
        "rules_total": int(len(rules)), "rules_lift_gt1": n_above}


def graph6(res, out_dir):
    rules, labels, cfg = res["rules"], res["labels"], res["cfg"]
    title = "Graph 6 - Rule Support vs Confidence (colour = lift above/below 1)"
    if rules.empty:
        _no_rules(out_dir, "association-support-confidence.png", title, cfg)
        return ["No rules were generated with the current thresholds."], {}
    fig, ax = plt.subplots(figsize=(11, 7))
    pos = rules["lift"] > 1
    for mask, color, name in ((pos, BLUE, "lift > 1"), (~pos, ORANGE, "lift ≤ 1")):
        if mask.any():
            ax.scatter(rules.loc[mask, "support"], rules.loc[mask, "confidence"],
                       s=60 + 12 * rules.loc[mask, "lift"] ** 2, c=color, alpha=0.6,
                       edgecolors=SURFACE, linewidths=1.5, label=name)
    ax.axvline(cfg.min_support, color=INK2, linestyle="--", linewidth=1.1)
    ax.axhline(cfg.min_confidence, color=INK2, linestyle=":", linewidth=1.1)
    ax.text(cfg.min_support, ax.get_ylim()[0], f" min support {cfg.min_support:g}", fontsize=8.5,
            color=INK2, va="bottom")
    ax.text(ax.get_xlim()[1], cfg.min_confidence, f"min confidence {cfg.min_confidence:g} ",
            fontsize=8.5, color=INK2, ha="right", va="bottom")
    _annotate_rules(ax, rules, "support", "confidence", labels)
    ax.set_xlabel("Support P(antecedent ∪ consequent)")
    ax.set_ylabel("Confidence P(consequent | antecedent)")
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=False, title="point size grows with lift")
    ax.margins(x=0.1, y=0.12)
    footer(fig, settings_note(cfg, len(res["basket_df"]), res["basket_df"].shape[1])
           + f" · min confidence = {cfg.min_confidence:g} · {len(rules):,} rules")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out_dir, "association-support-confidence.png")
    top_conf = rules.loc[rules["confidence"].idxmax()]
    return [f"Rule support spans {rules['support'].min():.4f} to {rules['support'].max():.4f}; "
            f"all rules sit at or above the support and confidence thresholds.",
            f"The highest-confidence rule ({top_conf['confidence']:.2f}) has support {top_conf['support']:.4f}.",
            "Rules with the highest confidence tend to cover fewer invoices than the most common ones "
            "(compare the points on the right with those at the top)."], {}


# ------------------------------------------------------------------ graph 7
def graph7(res, out_dir, top_k=20):
    rules, labels, cfg = res["rules"], res["labels"], res["cfg"]
    title = "Graph 7 - Heatmap of the Highest-Lift Rules"
    if rules.empty:
        _no_rules(out_dir, "association-rule-heatmap.png", title, cfg)
        return ["No rules were generated with the current thresholds."], {}
    pool = rules[(rules["lift"] > 1) & (rules["antecedents"].map(len) == 1) & (rules["consequents"].map(len) == 1)]
    if pool.empty:
        pool = rules
    sel = pool.sort_values(["lift", "confidence"], ascending=False).head(top_k).copy()
    sel["A"] = sel["antecedents"].map(lambda s: short(arl.fmt_itemset(s, labels), 30))
    sel["C"] = sel["consequents"].map(lambda s: short(arl.fmt_itemset(s, labels), 30))
    pivot = sel.pivot_table(index="A", columns="C", values="lift", aggfunc="max")
    fig, ax = plt.subplots(figsize=(max(9, 0.95 * pivot.shape[1] + 5), max(6, 0.6 * pivot.shape[0] + 3.5)))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="Blues", linewidths=2, linecolor=SURFACE,
                cbar_kws={"label": "Lift"}, mask=pivot.isna(), ax=ax, annot_kws={"fontsize": 9})
    ax.set_facecolor("#ecebe7")
    ax.set_xlabel("Consequent (item that appears with it)")
    ax.set_ylabel("Antecedent (item already in basket)")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    ax.grid(False)
    footer(fig, f"Selection: the {len(sel)} highest-lift single-item rules with lift > 1, support ≥ "
                f"{cfg.min_support:g}, confidence ≥ {cfg.min_confidence:g} · grey cells = rule not selected")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out_dir, "association-rule-heatmap.png")
    best = sel.iloc[0]
    return [f"The highest lift shown is {best['lift']:.2f} for {rule_text(best, labels)}.",
            f"The heatmap shows {len(sel)} rules over {pivot.shape[0]} antecedents and {pivot.shape[1]} consequents.",
            "Grey cells are rules that were not selected, not rules that were tested and found absent."], {}


# ------------------------------------------------------------------ graph 8
def graph8(res, out_dir):
    th, cfg = res["thresholds"].sort_values("min_support"), res["cfg"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, col, color, ylab, ttl in (
        (axes[0], "frequent_itemsets", BLUE, "Number of frequent itemsets", "Frequent itemsets"),
        (axes[1], "rules", ORANGE, f"Number of rules (confidence ≥ {cfg.min_confidence:g})", "Association rules"),
    ):
        ax.plot(th["min_support"], th[col], color=color, marker="o", markersize=8, linewidth=2,
                markeredgecolor=SURFACE, markeredgewidth=2)
        for x, v in zip(th["min_support"], th[col]):
            ax.annotate(f"{int(v):,}", (x, v), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=9)
        if (th[col] > 0).all() and th[col].max() / max(th[col].min(), 1) > 50:
            ax.set_yscale("log")
            ylab += " (log scale)"
        ax.set_xticks(th["min_support"], [f"{v:g}" for v in th["min_support"]], rotation=0)
        ax.set_xlabel("Minimum support threshold")
        ax.set_ylabel(ylab)
        ax.set_title(ttl, fontsize=12)
        ax.margins(y=0.15)
    fig.suptitle("Graph 8 - How the Minimum Support Threshold Changes the Results",
                 fontsize=14, fontweight="bold", x=0.01, ha="left")
    footer(fig, settings_note(cfg, len(res["basket_df"]), res["basket_df"].shape[1])
           + " · same baskets at every threshold · FP-Growth")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, out_dir, "association-support-threshold-analysis.png")
    lo, hi = th.iloc[0], th.iloc[-1]
    return [f"At min support {lo['min_support']:g}: {int(lo['frequent_itemsets']):,} itemsets and "
            f"{int(lo['rules']):,} rules; at {hi['min_support']:g}: {int(hi['frequent_itemsets']):,} "
            f"itemsets and {int(hi['rules']):,} rules.",
            "Counts never increase as the threshold rises (a higher threshold keeps a subset of the itemsets)."
            if (th["frequent_itemsets"].diff().dropna() <= 0).all() else
            "Unexpected: itemset counts are not monotonic - check the inputs.",
            "FP-Growth runtimes per threshold are saved in results/threshold_analysis.csv."], {}


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate the eight association-rule graphs")
    ap.add_argument("--images-dir", default="assets/images")
    ap.add_argument("--summary-dir", default="assets/data")
    args, rest = ap.parse_known_args(argv)
    cfg = arl.parse_args(rest)

    res = arl.run_pipeline(cfg)
    arl.save_results(res)

    out_dir = Path(args.images_dir); out_dir.mkdir(parents=True, exist_ok=True)
    print("\nGenerating graphs ...")
    graphs = {}
    for key, fn in (("g1", graph1), ("g2", graph2), ("g3", graph3), ("g4", graph4),
                    ("g5", graph5), ("g6", graph6), ("g7", graph7), ("g8", graph8)):
        takeaways, extra = fn(res, out_dir)
        graphs[key] = {"takeaways": takeaways, **extra}

    n_tx, n_items = res["basket_df"].shape
    summary = {
        "settings": {"country": cfg.country or "all countries", "top_n_products": cfg.top_n_products,
                     "min_basket_size": cfg.min_basket_size, "min_support": cfg.min_support,
                     "min_confidence": cfg.min_confidence, "max_itemset_len": cfg.max_itemset_len,
                     "threshold_grid": cfg.threshold_grid},
        "dataset": res["info"], "cleaning": res["clean_log"], "subset": res["basket_meta"],
        "basket": {"transactions": int(n_tx), "products": int(n_items)},
        "comparison": res["comparison"], "rules_generated": int(len(res["rules"])),
        "rules_verified_against_matrix": res["rules_verified"],
        "thresholds": res["thresholds"].to_dict(orient="records"),
        "graphs": graphs,
    }
    sd = Path(args.summary_dir); sd.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2, default=str)
    (sd / "results_summary.json").write_text(text)
    # a .js copy lets the page read the numbers even when opened straight from disk (file://)
    (sd / "results_summary.js").write_text("window.ARL_RESULTS = " + text + ";\n")
    print(f"\nDone. Website data written to {sd}/results_summary.js")


if __name__ == "__main__":
    main()
