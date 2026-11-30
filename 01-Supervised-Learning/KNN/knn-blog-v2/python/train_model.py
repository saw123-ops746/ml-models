import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix
from common import X_tr, X_te, y_tr, y_te, make_pipeline, SEED

# 1) Choose K with 5-fold cross-validation on the TRAINING data only
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scores = {k: cross_val_score(make_pipeline(k), X_tr, y_tr, cv=cv).mean() for k in range(1, 26)}
best_k = max(scores, key=lambda k: (round(scores[k], 6), -k))  # best score, smallest K on ties

# 2) Fit on all training data, evaluate once on the untouched test set
model = make_pipeline(best_k).fit(X_tr, y_tr)
pred = model.predict(X_te)
print("best K:", best_k, "| CV accuracy:", round(scores[best_k], 3))
print("test accuracy:", round(accuracy_score(y_te, pred), 3))
print(confusion_matrix(y_te, pred))
