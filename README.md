# Machine Learning Master Repository

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4%2B-orange.svg)](https://scikit-learn.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243.svg)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458.svg)](https://pandas.pydata.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-green.svg)](https://matplotlib.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A centralized, professional repository containing core Machine Learning algorithms, interactive visual architectures, mathematical implementations, and data-driven demonstrations developed by **[saw123-ops746](https://github.com/saw123-ops746)**.

---

## Table of Contents

- [Overview](#overview)
- [Repository Architecture](#repository-architecture)
- [01. Supervised Learning](#01-supervised-learning)
  - [Linear Regression](#linear-regression)
  - [Logistic Regression](#logistic-regression)
  - [Decision Tree](#decision-tree)
  - [K-Nearest Neighbors (KNN)](#k-nearest-neighbors-knn)
- [02. Unsupervised Learning](#02-unsupervised-learning)
  - [Principal Component Analysis (PCA)](#principal-component-analysis-pca)
  - [Hierarchical Clustering](#hierarchical-clustering)
  - [Association Rule Learning](#association-rule-learning)
- [Technologies & Libraries](#technologies--libraries)
- [Getting Started & Installation](#getting-started--installation)
- [How to Run Projects](#how-to-run-projects)
- [Learning Resources](#learning-resources)
- [Author & License](#author--license)

---

## Overview

This repository consolidates foundational and advanced machine learning algorithms into a clean, modular structure divided strictly into **Supervised Learning** and **Unsupervised Learning**. Each project contains reproducible Python implementations, verified dependency configurations, and accompanying interactive visual interfaces.

---

## Repository Architecture

```text
Machine-Learning/
│
├── README.md                                  # Master documentation
├── .gitignore                                 # Git ignore patterns
│
├── 01-Supervised-Learning/
│   ├── Linear-Regression/                     # Ordinary Least Squares & Gradient Descent
│   │   ├── python/                            # Model training scripts & requirements
│   │   ├── assets/                            # Visual assets and styling
│   │   ├── css/ & js/                         # Interactive web UI logic
│   │   └── index.html                         # Interactive visualizer application
│   │
│   ├── Logistic-Regression/                   # Sigmoid classification & decision boundaries
│   │   ├── index.html                         # Interactive demo application
│   │   ├── README.md                          # Project documentation & math formulation
│   │   └── Associations Rule Learning         # Reference dataset / case study notes
│   │
│   ├── Decision-Tree/                         # CART, Information Gain & Gini Impurity
│   │   ├── index.html                         # Interactive tree visualization tool
│   │   ├── requirements.txt                   # Dependency definitions
│   │   └── README.md                          # Theory & algorithm breakdown
│   │
│   └── KNN/                                   # K-Nearest Neighbors non-parametric learning
│       ├── knn-blog-v2/                       # Interactive blog & simulation engine
│       │   ├── src/ & public/                 # Simulation components & assets
│       │   └── requirements.txt               # Computational dependencies
│       └── README.md                          # KNN architectural overview
│
└── 02-Unsupervised-Learning/
    ├── PCA/                                   # Principal Component Analysis
    │   ├── pca-machine-learning-blog/         # Dimensionality reduction demo & guides
    │   │   ├── src/ & data/                   # Interactive app & dataset files
    │   │   └── requirements.txt               # Scikit-learn, Seaborn, Matplotlib
    │   ├── LICENSE                            # MIT License
    │   └── README.md                          # Eigen-decomposition & variance retention notes
    │
    ├── Hierarchical-Clustering/               # Agglomerative clustering & Dendrograms
    │   ├── hierarchical-clustering-blog/      # Interactive clustering visualizer
    │   │   ├── src/ & data/                   # Dendrogram generator & visualizer
    │   │   └── requirements.txt               # SciPy, Scikit-learn, Matplotlib
    │   ├── LICENSE                            # MIT License
    │   └── README.md                          # Linkage criteria & distance metric docs
    │
    └── Association-Rule-Learning/             # Market Basket Analysis & Apriori
        ├── association_rules_pipeline.py      # End-to-end Apriori & metrics pipeline
        ├── download_dataset.py                # Dataset acquisition script
        ├── generate_graphs.py                 # Network graph generation for rule mining
        ├── requirements.txt                   # mlxtend, pandas, seaborn, openpyxl
        ├── index.html                         # Interactive report and dashboard
        └── README.md                          # Support, Confidence & Lift guidelines
```

---

## 01. Supervised Learning

### [Linear Regression](./01-Supervised-Learning/Linear-Regression/)
- **Core Principle**: Models linear relationships between scalar independent variables \(X\) and a continuous dependent variable \(y\) using the hypothesis \(h_\theta(x) = \theta^T x\).
- **Optimization**: Evaluates Cost Function via Mean Squared Error (MSE) minimized through Ordinary Least Squares (OLS) closed-form solution and Batch Gradient Descent.
- **Components**: Python training pipeline and browser-based dynamic regression slope visualizer.

### [Logistic Regression](./01-Supervised-Learning/Logistic-Regression/)
- **Core Principle**: Formulates binary classification problems by passing linear combinations through the non-linear Sigmoid activation function \(\sigma(z) = \frac{1}{1 + e^{-z}}\).
- **Optimization**: Minimized using Binary Cross-Entropy Loss (Log-Loss).
- **Components**: Decision boundary exploration and interactive probability classification interface.

### [Decision Tree](./01-Supervised-Learning/Decision-Tree/)
- **Core Principle**: Non-parametric supervised learning algorithm for classification and regression using recursive binary splitting.
- **Splitting Criteria**: Measures impurity reductions using Shannon Entropy / Information Gain:
  $$\text{Entropy}(S) = -\sum_{i=1}^c p_i \log_2 p_i$$
  and Gini Impurity:
  $$\text{Gini}(S) = 1 - \sum_{i=1}^c p_i^2$$
- **Components**: Python implementation and interactive tree visualizer demonstrating node splits and pruning.

### [K-Nearest Neighbors (KNN)](./01-Supervised-Learning/KNN/)
- **Core Principle**: Instance-based, lazy learning algorithm that classifies samples based on majority voting of their \(k\) closest training instances in feature space.
- **Distance Metrics**: Implements Euclidean (\(L_2\)), Manhattan (\(L_1\)), and Minkowski metrics.
- **Components**: Comprehensive interactive simulation suite allowing dynamic adjustment of \(k\), distance metrics, and real-time decision boundary rendering.

---

## 02. Unsupervised Learning

### [Principal Component Analysis (PCA)](./02-Unsupervised-Learning/PCA/)
- **Core Principle**: Linear feature extraction technique transforming correlated high-dimensional features into orthogonal, uncorrelated principal components maximizing variance.
- **Mathematics**: Computes the covariance matrix \(\Sigma = \frac{1}{n} X^T X\) followed by Eigenvalue decomposition \(\Sigma v = \lambda v\) or Singular Value Decomposition (SVD).
- **Components**: Dimensionality reduction interactive blog, variance retention plots, and 2D/3D projection visualizer.

### [Hierarchical Clustering](./02-Unsupervised-Learning/Hierarchical-Clustering/)
- **Core Principle**: Bottom-up agglomerative clustering that builds a tree hierarchy of clusters without requiring an upfront cluster count \(k\).
- **Linkage Techniques**: Supports Single, Complete, Average, and Ward linkage distance criteria.
- **Components**: Interactive Dendrogram visualizer, cophenetic correlation analysis, and cluster slicing interface.

### [Association Rule Learning](./02-Unsupervised-Learning/Association-Rule-Learning/)
- **Core Principle**: Discovers strong associations and purchasing patterns in transactional datasets (Market Basket Analysis).
- **Evaluation Metrics**:
  - **Support**: $$\text{Support}(A \rightarrow B) = P(A \cup B)$$
  - **Confidence**: $$\text{Confidence}(A \rightarrow B) = \frac{P(A \cup B)}{P(A)}$$
  - **Lift**: $$\text{Lift}(A \rightarrow B) = \frac{P(A \cup B)}{P(A) \cdot P(B)}$$
- **Components**: Complete Python pipeline (`association_rules_pipeline.py`, `generate_graphs.py`) powered by `mlxtend` with automated visual graph outputs.

---

## Technologies & Libraries

The implementations in this repository leverage the following core data science and machine learning ecosystem:

| Category | Technology / Library | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.8+ | Primary programming language |
| **Computation** | NumPy | High-performance N-dimensional array manipulation |
| **Data Processing** | Pandas | Tabular data analysis, feature cleaning, and transformation |
| **Machine Learning** | Scikit-Learn | Supervised and unsupervised estimators, preprocessing, and metrics |
| **Scientific Computing**| SciPy | Dendrogram generation, distance matrices, and statistical functions |
| **Rule Mining** | mlxtend | Apriori algorithm and association rule extraction |
| **Visualization** | Matplotlib & Seaborn | Static analytical visualizations and distribution curves |
| **Interactive UIs** | HTML5 / CSS3 / JavaScript | Responsive frontend demos and algorithm playgrounds |

---

## Getting Started & Installation

### 1. Clone the Master Repository
```bash
git clone https://github.com/saw123-ops746/ml-models.git
cd ml-models
```

### 2. Create and Activate a Virtual Environment
```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Global Dependencies
```bash
pip install numpy pandas scikit-learn matplotlib seaborn scipy mlxtend openpyxl
```

---

## How to Run Projects

### Running Python Pipelines
Navigate to any project directory and run the corresponding pipeline or notebook:
```bash
# Example: Running Association Rule Mining Pipeline
cd 02-Unsupervised-Learning/Association-Rule-Learning
python association_rules_pipeline.py
```

### Running Interactive Web Visualizers
Many modules provide interactive web applications. You can open them directly in any browser:
```bash
# Open directly or serve with Python's HTTP server
cd 01-Supervised-Learning/Linear-Regression
python -m http.server 8000
# Open http://localhost:8000 in your browser
```

---

## Learning Resources

- **Books & References**:
  - *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* - Aurélien Géron
  - *Pattern Recognition and Machine Learning* - Christopher Bishop
  - *The Elements of Statistical Learning* - Hastie, Tibshirani, Friedman
- **Official Documentation**:
  - [Scikit-Learn User Guide](https://scikit-learn.org/stable/user_guide.html)
  - [NumPy Documentation](https://numpy.org/doc/)
  - [Pandas Documentation](https://pandas.pydata.org/docs/)
  - [mlxtend Documentation](https://rasbt.github.io/mlxtend/)

---

## Author & License

Developed and curated by **[saw123-ops746](https://github.com/saw123-ops746)**.  
Released under the [MIT License](LICENSE).
