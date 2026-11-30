# Association Rule Learning - A Beginner-Friendly Guide with Real Retail Data

A static educational website (HTML5, CSS3, vanilla JavaScript, MathJax) that teaches **Association Rule Learning** from intuition to Python, using the **UCI Online Retail dataset** and eight data-based graphs generated with Python.

- GitHub repository: `https://github.com/YOUR-USERNAME/association-rule-learning-blog` *(placeholder - replace with your URL)*
- Live website: `https://YOUR-SITE-NAME.netlify.app` *(placeholder - replace after deploying)*

## Learning objectives

After working through the site you should be able to: explain items, itemsets, transactions and rules; compute support, confidence, lift, leverage and conviction by hand; trace Apriori, FP-Growth and ECLAT on a small example; build a binary basket matrix from raw invoices; mine and filter rules in Python; and explain why associations are not causation.

## Website features

13 chapters with a working table of contents and scroll tracking, a top navigation bar, MathJax formulas, collapsible advanced-math sections, a graph gallery with click-to-enlarge images, copy buttons on code, responsive layout, light/dark colour schemes, and a footer with dataset instructions. Illustrative toy examples and actual dataset results are labelled differently throughout.

## Technologies

HTML5, CSS3, vanilla JavaScript, MathJax (CDN) - Python, pandas, NumPy, Matplotlib, Seaborn, mlxtend, openpyxl - Git/GitHub - Netlify.

## Project structure

```
association-rule-learning-blog/
├── index.html                       the whole article
├── css/style.css
├── js/main.js
├── assets/
│   ├── images/                      the 8 generated PNG graphs (association-*.png)
│   └── data/results_summary.js/json actual numbers + takeaways written by generate_graphs.py
├── association_rules_pipeline.py    steps 1-14 (load -> clean -> baskets -> Apriori/FP-Growth -> rules -> CSV)
├── generate_graphs.py               runs the pipeline and draws the 8 graphs
├── download_dataset.py              fetches the dataset from UCI
├── data/online_retail.xlsx          (not committed by default - see below)
├── notebooks/                       optional; add your own notebook here
├── requirements.txt
├── netlify.toml
├── README.md
└── .gitignore
```

## Dataset

**UCI Online Retail** - https://archive.ics.uci.edu/dataset/352/online+retail - transactions of a UK-based online retailer. Columns: `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`. Each invoice has several rows (one per product line).

**Licence / attribution:** the dataset is published by the UCI Machine Learning Repository under **CC BY 4.0**. Cite: Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. Please confirm the current licence and DOI on the dataset page.

### Downloading it

```bash
python download_dataset.py
```
If that fails (firewall, offline), download the zip from the dataset page, extract `Online Retail.xlsx` and save it as `data/online_retail.xlsx`. The code never creates substitute data; without the file it stops with instructions. `.gitignore` excludes the file by default; delete the `data/*` lines if you prefer to commit it.

## Data cleaning and transaction preprocessing

Applied in this order (every step's row count is logged in `results/run_summary.json` and on the website after a run):

1. Drop rows missing `InvoiceNo` or `StockCode`. Missing `CustomerID` is kept (invoices are the transactions).
2. Exclude cancelled invoices (`InvoiceNo` starting with `C`).
3. Exclude non-positive `Quantity` and non-positive `UnitPrice`.
4. Exclude non-product stock codes (anything not starting with a 5-digit product number, e.g. POST, M, BANK CHARGES).
5. Documented subset (editable): **United Kingdom** invoices only, the **100** products found in the most invoices, baskets with **at least 2** of them.
6. Each (invoice, product) pair counts once; the basket matrix is binary (invoices x products).

Defaults: minimum support 0.02, minimum confidence 0.30, maximum itemset length 4. The subset changes the support denominator and excludes rare products, so results describe this subset only.

## The eight graphs

| # | File | What it shows |
|---|------|---------------|
| 1 | `association-item-frequency.png` | Products appearing in the most invoices |
| 2 | `association-itemset-support.png` | Support of top single, pair and triple itemsets |
| 3 | `association-apriori-itemsets.png` | Top frequent itemsets from Apriori |
| 4 | `association-fpgrowth-itemsets.png` | Same from FP-Growth (identical input and threshold) |
| 5 | `association-confidence-lift.png` | Rules: confidence vs lift, size = support |
| 6 | `association-support-confidence.png` | Rules: support vs confidence |
| 7 | `association-rule-heatmap.png` | Lift heatmap of the top-20 single-item rules |
| 8 | `association-support-threshold-analysis.png` | Itemset and rule counts across support thresholds |

## Python setup and generating the graphs

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python download_dataset.py
python generate_graphs.py          # writes assets/images/*.png, assets/data/results_summary.*, results/*.csv
```
Options (also work with `association_rules_pipeline.py`): `--top-n 150`, `--min-support 0.015`, `--min-confidence 0.4`, `--all-countries`, `--max-len 3`, `--data path/to/file`.

**The PNG graphs are not shipped until you run `generate_graphs.py`.** Until then the website shows a notice in place of each image. After a successful run, pin exact library versions (`pip freeze`) in `requirements.txt`.

## Running the website locally

No build step. Either open `index.html` directly, or serve the folder:
```bash
python -m http.server 8000     # then visit http://localhost:8000
```
(MathJax is loaded from a CDN, so formulas need an internet connection.)

## Deploying to Netlify

1. Create a GitHub repository and push this folder (`git init`, `git add .`, `git commit`, `git remote add origin <url>`, `git push`). Commit the generated `assets/images/*.png` and `assets/data/results_summary.js`.
2. Decide on the dataset: commit it (remove the `data/*` lines from `.gitignore`) or leave it out; the site links to UCI for downloads either way.
3. In Netlify choose **Add new site -> Import an existing project**, connect GitHub and select the repository.
4. Build command: leave empty. Publish directory: `.` (the folder containing `index.html`; `netlify.toml` sets this).
5. Click **Deploy**.
6. Test navigation, the table of contents, formulas, all eight graphs and the dataset links.
7. Check the site on a phone and on a desktop browser.

All paths are relative. Python is needed only to regenerate the graphs, not to serve the finished static site.

## Attribution

Dataset: Chen, D. (2015), UCI Machine Learning Repository, CC BY 4.0. Libraries: pandas, NumPy, Matplotlib, Seaborn, mlxtend, openpyxl, MathJax.
