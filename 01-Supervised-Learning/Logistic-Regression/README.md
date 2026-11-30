# Logistic Regression in Machine Learning: From Fundamentals to Practical Understanding

A static educational website covering Logistic Regression theory, with eight Matplotlib graphs. Built with HTML, CSS, vanilla JavaScript and MathJax.

## Learning objectives
Understand the linear score, sigmoid, thresholds, decision boundaries, gradient descent, regularization, evaluation metrics and multiclass extensions.

## Topics
Introduction · Mathematical foundations · Predictions · Learning (conceptual) · Evaluation metrics · Eight graphs · Advanced concepts · Common mistakes · Interview Q&A · Key takeaways · Further reading

## Folder structure
```
index.html  css/style.css  js/script.js
assets/images/  python/generate_graphs.py  python/requirements.txt
```

## Generate the graphs
```bash
cd python
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python generate_graphs.py
```

## Open locally
Open `index.html` in a browser (internet needed for MathJax), or run `python -m http.server` in the project root.

## Publish to GitHub
```bash
git init && git add . && git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/logistic-regression-blog.git
git push -u origin main
```

## Deploy on Netlify
**A. GitHub integration:** create the repo and push; sign in to Netlify; Add new site → Import from Git; pick the repo; leave build command empty and set publish directory to `/` (project root); Deploy.
**B. Drag and drop:** in Netlify, Add new site → Deploy manually; drag the project folder in.

## Author
YOUR NAME · YOUR-EMAIL · https://github.com/YOUR-USERNAME

Graphs 3 and 6–8 use synthetic illustrative data, not real model results. This project has not been published or deployed yet.
