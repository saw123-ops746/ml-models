# KNN: A Visual and Practical Guide
Static dark-theme blog. One dataset (scikit-learn Iris), 80/20 stratified split (seed 42), `StandardScaler`+KNN pipeline, K chosen by 5-fold CV on training data (K=1..25, ties to smaller K), test set used once.

## Run (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd python
python explore_dataset.py
python train_model.py
python knn_tutorial.py
python generate_graphs.py   # graphs/*.png + metrics.json
python build_site.py        # rebuilds ../index.html from measured results
```
macOS/Linux: `source .venv/bin/activate`. Open `index.html` in a browser (fonts, MathJax and highlight.js load from CDNs, so internet is needed).

## Publish on GitHub Pages
```powershell
git init; git add .; git commit -m "KNN blog"; git branch -M main
git remote add origin https://github.com/<you>/knn-blog.git; git push -u origin main
```
Settings > Pages > Deploy from branch `main`, folder `/ (root)`. Commit `graphs/`; the host needs no Python.

## Troubleshooting
Missing graphs: rerun `generate_graphs.py` before `build_site.py`. No formulas: check internet access.
