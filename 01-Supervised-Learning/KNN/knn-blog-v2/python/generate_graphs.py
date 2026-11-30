"""Creates all 11 graphs in graphs/ and writes metrics.json (every number on the blog comes from here)."""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from common import *

GRAPHS.mkdir(exist_ok=True)
BG, FG = "#12141f", "#e8e9f0"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": "#1b1e2e", "savefig.facecolor": BG, "text.color": FG,
    "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG, "axes.edgecolor": "#444a66", "font.size": 14,
    "axes.grid": True, "grid.alpha": .2, "legend.facecolor": "#1b1e2e", "legend.edgecolor": "#444a66"})
M = {"shape": list(df[FEATURES + ["target"]].shape), "missing": int(df.isnull().sum().sum())}
def save(fig, n): fig.savefig(GRAPHS / f"{n}.png", dpi=140, bbox_inches="tight"); plt.close(fig)
def legend_handles(): return [plt.Line2D([], [], marker=MARK[s], ls="", color=COLORS[s], label=s) for s in NAMES]

# 2 class distribution
M["counts"] = df["species"].value_counts().to_dict()
fig, ax = plt.subplots(figsize=(6.5, 4.5)); b = ax.bar(NAMES, [M["counts"][s] for s in NAMES], color=[COLORS[s] for s in NAMES])
ax.bar_label(b); ax.set(xlabel="Species", ylabel="Number of flowers", title="Class distribution"); ax.set_ylim(0, 60); save(fig, "class_distribution")

# 3 histograms
fig, axs = plt.subplots(2, 2, figsize=(11, 8))
for ax, c in zip(axs.ravel(), FEATURES):
    for s in NAMES: ax.hist(df.loc[df.species == s, c], bins=12, alpha=.7, color=COLORS[s], label=s)
    ax.set(xlabel=c, ylabel="Count", title=c)
axs[0, 0].legend(); fig.suptitle("Feature distributions by species"); fig.tight_layout(); save(fig, "feature_distribution")

# 4 box plots
fig, axs = plt.subplots(1, 4, figsize=(14, 4.8))
for ax, c in zip(axs, FEATURES):
    bp = ax.boxplot([df.loc[df.species == s, c] for s in NAMES], patch_artist=True, medianprops=dict(color="white"))
    for p, s in zip(bp["boxes"], NAMES): p.set_facecolor(COLORS[s])
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(NAMES, rotation=20); ax.set(ylabel=c, title=c.replace(" (cm)", ""))
fig.suptitle("Feature comparison across species"); fig.tight_layout(); save(fig, "feature_comparison")
M["med_pl"] = df.groupby("species")["petal length (cm)"].median().to_dict()
M["setosa_pl_max"] = float(df.loc[df.species == "setosa", "petal length (cm)"].max())
M["versi_pl_min"] = float(df.loc[df.species == "versicolor", "petal length (cm)"].min())

# 5 scatter: sepal and petal views
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, (a, b_) in zip(axs, [(FEATURES[0], FEATURES[1]), tuple(F2)]):
    for s in NAMES: d = df[df.species == s]; ax.scatter(d[a], d[b_], color=COLORS[s], marker=MARK[s], label=s, edgecolor="k", s=45)
    ax.set(xlabel=a, ylabel=b_, title=f"{b_.split(' (')[0]} vs {a.split(' (')[0]}")
axs[0].legend(); fig.suptitle("Feature relationships"); fig.tight_layout(); save(fig, "feature_relationships")

# 6 correlation
cm_ = df[FEATURES].corr(); fig, ax = plt.subplots(figsize=(7.5, 6))
im = ax.imshow(cm_, cmap="coolwarm", vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels([f.replace(" (cm)", "") for f in FEATURES], rotation=30, ha="right"); ax.set_yticklabels([f.replace(" (cm)", "") for f in FEATURES])
for i in range(4):
    for j in range(4): ax.text(j, i, f"{cm_.iloc[i, j]:.2f}", ha="center", va="center", color="black")
fig.colorbar(im, label="Pearson correlation"); ax.set_title("Correlation heatmap (all 150 rows)"); save(fig, "correlation_heatmap")
pairs = [(cm_.iloc[i, j], FEATURES[i], FEATURES[j]) for i in range(4) for j in range(i + 1, 4)]
M["corr_max"], M["corr_min"] = max(pairs), min(pairs, key=lambda p: abs(p[0]))

# 7 neighbours of one test flower (2 features, K=5, scaled space)
p2 = make_pipeline(5).fit(X_tr[F2], y_tr)
def _nvotes(i):
    _, ix = p2.named_steps["knn"].kneighbors(p2.named_steps["scale"].transform(X_te[F2].iloc[[i]])); return len(set(y_tr.iloc[ix[0]]))
qi = next((i for i in range(len(X_te)) if _nvotes(i) > 1), 0)  # first test flower whose neighbours disagree (more instructive)
q = X_te[F2].iloc[[qi]]
dist, idx = p2.named_steps["knn"].kneighbors(p2.named_steps["scale"].transform(q)); nb = X_tr[F2].iloc[idx[0]]
votes = y_tr.iloc[idx[0]].map(dict(enumerate(NAMES))).value_counts().to_dict()
M["query"] = dict(x=float(q.iloc[0, 0]), y=float(q.iloc[0, 1]), pred=NAMES[int(p2.predict(q)[0])], true=NAMES[int(y_te.iloc[qi])], votes=votes, test_index=int(X_te.index[qi]), nbrs=[dict(species=NAMES[int(y_tr.iloc[j])], pl=float(nb.iloc[n_, 0]), pw=float(nb.iloc[n_, 1]), dist=float(dist[0][n_])) for n_, j in enumerate(idx[0])])
fig, ax = plt.subplots(figsize=(8, 5.5))
for i, s in enumerate(NAMES): m = y_tr == i; ax.scatter(X_tr.loc[m, F2[0]], X_tr.loc[m, F2[1]], color=COLORS[s], marker=MARK[s], alpha=.6, s=35)
for _, r in nb.iterrows(): ax.plot([q.iloc[0, 0], r.iloc[0]], [q.iloc[0, 1], r.iloc[1]], color="white", lw=1)
ax.scatter(nb.iloc[:, 0], nb.iloc[:, 1], facecolor="none", edgecolor="white", s=160)
ax.scatter(q.iloc[0, 0], q.iloc[0, 1], marker="*", s=420, color="yellow", edgecolor="k", zorder=5)
ax.annotate(f"New flower\npredicted: {M['query']['pred']}", (q.iloc[0, 0], q.iloc[0, 1]), (q.iloc[0, 0] - 2.2, q.iloc[0, 1] + .6), arrowprops=dict(arrowstyle="->", color="yellow"), color="yellow")
ax.set(xlabel=F2[0], ylabel=F2[1], title="K=5 neighbours of one test flower (petal features only)"); ax.legend(handles=legend_handles(), loc="lower right"); save(fig, "knn_classification")

# 8 decision boundary and 9 several K
gx, gy = np.meshgrid(np.linspace(0.5, 7.2, 300), np.linspace(0, 2.8, 300)); grid = pd.DataFrame(np.c_[gx.ravel(), gy.ravel()], columns=F2)
cmap = ListedColormap([COLORS[s] for s in NAMES])
def panel(ax, k):
    m = make_pipeline(k).fit(X_tr[F2], y_tr)
    ax.contourf(gx, gy, m.predict(grid).reshape(gx.shape), alpha=.3, cmap=cmap, levels=[-.5, .5, 1.5, 2.5])
    for i, s in enumerate(NAMES): d = X_tr[y_tr == i]; ax.scatter(d[F2[0]], d[F2[1]], color=COLORS[s], marker=MARK[s], edgecolor="k", s=30)
    ax.set(xlabel=F2[0], ylabel=F2[1]); return m.score(X_tr[F2], y_tr), m.score(X_te[F2], y_te)
fig, ax = plt.subplots(figsize=(7.5, 5.5)); panel(ax, 5); ax.set_title("KNN decision regions, K=5 (petal features, training points shown)"); ax.legend(handles=legend_handles()); save(fig, "decision_boundary")
M["k_demo"] = {}
fig, axs = plt.subplots(2, 2, figsize=(12, 9))
for ax, k in zip(axs.ravel(), [1, 5, 15, 40]):
    tr, te = panel(ax, k); M["k_demo"][k] = [round(tr, 3), round(te, 3)]; ax.set_title(f"K={k}  (train {tr:.2f}, test {te:.2f})")
axs[0, 0].legend(handles=legend_handles()); fig.suptitle("Effect of K on decision regions (same two features, same split)"); fig.tight_layout(); save(fig, "k_value_comparison")

# 10 / 11 evaluation: K chosen by CV on training data only
cv = StratifiedKFold(5, shuffle=True, random_state=SEED); ks = list(range(1, 26))
res = {k: cross_val_score(make_pipeline(k), X_tr, y_tr, cv=cv) for k in ks}
mean = {k: float(res[k].mean()) for k in ks}; std = {k: float(res[k].std()) for k in ks}
best = max(ks, key=lambda k: (round(mean[k], 6), -k))
final = make_pipeline(best).fit(X_tr, y_tr); pred = final.predict(X_te)
M.update(best_k=best, cv_best=round(mean[best], 3), cv_min=round(min(mean.values()), 3), cv_max=round(max(mean.values()), 3),
         test_acc=round(float(accuracy_score(y_te, pred)), 3), cm=confusion_matrix(y_te, pred).tolist(), n_test=len(y_te))
fig, ax = plt.subplots(figsize=(6.5, 5.5)); ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=NAMES, cmap="magma", ax=ax, colorbar=False)
ax.grid(False); ax.set_title(f"Confusion matrix on test set (K={best}, all 4 features)"); save(fig, "confusion_matrix")
fig, ax = plt.subplots(figsize=(9, 5)); a = np.array([mean[k] for k in ks]); s_ = np.array([std[k] for k in ks])
ax.plot(ks, a, marker="o", color="#7c83fd"); ax.fill_between(ks, a - s_, a + s_, alpha=.2, color="#7c83fd")
ax.axvline(best, color="yellow", ls="--", label=f"chosen K = {best}"); ax.set(xlabel="K (number of neighbours)", ylabel="5-fold CV accuracy (training data)", title="Accuracy for different K values"); ax.legend(); save(fig, "accuracy_comparison")
M["query"]["full_pred"] = NAMES[int(final.predict(X_te.iloc[[qi]])[0])]; M["query"]["features"] = X_te.iloc[qi].round(2).to_dict()
rep = classification_report(y_te, pred, target_names=NAMES, output_dict=True)
M["report"] = {k: {**{m: round(v[m], 3) for m in ("precision", "recall", "f1-score")}, "support": int(v["support"])} for k, v in rep.items() if k in NAMES + ["macro avg"]}
M["train_acc"] = round(float(final.score(X_tr, y_tr)), 3)
json.dump(M, open(ROOT / "python" / "metrics.json", "w"), indent=1, default=float)
print(json.dumps(M, default=float))
