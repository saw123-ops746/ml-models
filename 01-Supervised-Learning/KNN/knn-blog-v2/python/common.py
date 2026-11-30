"""Shared setup: one dataset, one split, one pipeline, one colour scheme."""
from pathlib import Path
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parent.parent
GRAPHS = ROOT / "graphs"
SEED = 42
COLORS = {"setosa": "#E69F00", "versicolor": "#56B4E9", "virginica": "#CC79A7"}  # Okabe-Ito, colour-blind safe
MARK = {"setosa": "o", "versicolor": "s", "virginica": "^"}  # shapes back up colours
data = load_iris(as_frame=True)
X, y, NAMES = data.data, data.target, list(data.target_names)
df = data.frame.copy()
df["species"] = df["target"].map(dict(enumerate(NAMES)))
FEATURES = list(X.columns)
F2 = ["petal length (cm)", "petal width (cm)"]  # 2D plots: the two features that separate species best
# 80/20 stratified split, used by every graph and metric
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

def make_pipeline(k):
    """Scaler is fit inside the pipeline, on training data only (no leakage)."""
    return Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=k))])
