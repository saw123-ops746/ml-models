# --- Stage 1: Import libraries
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --- Stage 2: Load the Iris dataset and separate features from target
iris = load_iris(as_frame=True)
df, X, y = iris.frame, iris.data, iris.target   # X = four measurements, y = species code (0, 1, 2)

# --- Stage 3: Explore the data
print("Shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))
print("Flowers per species code:", y.value_counts().sort_index().tolist())

# --- Stage 4: Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)   # stratify keeps equal species ratios
print("Train rows:", len(X_train), "| Test rows:", len(X_test))

# --- Stage 5: Build the pipeline and choose K using training data only
def make_pipeline(k):
    return Pipeline([("scale", StandardScaler()),                 # fitted on training data only
                     ("knn", KNeighborsClassifier(n_neighbors=k))])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = {k: cross_val_score(make_pipeline(k), X_train, y_train, cv=cv).mean() for k in range(1, 26)}
best_k = max(scores, key=lambda k: (round(scores[k], 6), -k))    # ties go to the smaller K
print("Best K:", best_k, "| CV accuracy:", round(scores[best_k], 3))

# --- Stage 6: Train the final model and make predictions
model = make_pipeline(best_k).fit(X_train, y_train)
pred = model.predict(X_test)                                      # test set is used once, here

# --- Stage 7: Evaluate
print("Test accuracy:", round(accuracy_score(y_test, pred), 3))
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, target_names=iris.target_names))

# --- Stage 8: Visualize
print("Run python/generate_graphs.py to create every graph in graphs/")
