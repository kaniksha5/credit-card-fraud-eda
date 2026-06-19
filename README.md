# 🔍 Credit Card Fraud Detection — EDA

> **Internship Project | Delta Syntax | KPRIET**  
> Exploratory Data Analysis on credit card transaction data to uncover fraud patterns

---

## 📌 Overview

This project performs a comprehensive Exploratory Data Analysis (EDA) on a credit card transaction dataset containing **10,300 records** with a realistic **2.91% fraud rate**.

The goal is to identify statistical patterns, visualize class differences, and extract actionable insights that would drive a fraud detection ML model.

---

## 📂 Project Structure

```
credit-card-fraud-eda/
│
├── data/
│   └── creditcard.csv          # Transaction dataset
│
├── plots/
│   ├── 01_overview.png         # Class distribution & hourly trends
│   ├── 02_feature_stats.png    # Mean & std comparison heatmaps
│   ├── 03_correlation.png      # Feature correlation matrix
│   ├── 04_violin_features.png  # Top discriminative features
│   ├── 05_pca_scatter.png      # PCA 2D projection
│   ├── 06_amount_analysis.png  # Transaction amount deep dive
│   └── 07_insights.png         # Key insights summary card
│
├── notebooks/
│   └── fraud_eda.ipynb         # Interactive Jupyter notebook
│
├── eda_analysis.py             # Main EDA script (run this)
├── generate_data.py            # Synthetic dataset generator
└── README.md
```

---

## 📊 Key Findings

| Metric | Value |
|--------|-------|
| Total Transactions | 10,300 |
| Fraud Rate | 2.91% (300 cases) |
| Class Imbalance | 1:33 (fraud:legit) |
| Top Fraud Indicator | V1 (\|r\|=0.45+) |
| Avg Fraud Amount | ~$45 (lower than legit) |
| PCA Separability | Visible 2D cluster separation |

### Insights
- **Class Imbalance**: 97% legitimate vs 3% fraud — SMOTE needed for modeling
- **Feature Signals**: V1, V3, V7 (negative shift) and V2, V4 (positive shift) are strongest fraud indicators
- **Amount Pattern**: Fraudsters prefer smaller transactions to avoid detection thresholds
- **Time**: Fraud distributed across all hours — no significant temporal concentration

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/credit-card-fraud-eda
cd credit-card-fraud-eda

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn scipy

# 3. Generate dataset
python generate_data.py

# 4. Run EDA
python eda_analysis.py

# 5. Open notebook
jupyter notebook notebooks/fraud_eda.ipynb
```

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat&logo=python)
![Pandas](https://img.shields.io/badge/Pandas-2.0-green?style=flat)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange?style=flat)
![Matplotlib](https://img.shields.io/badge/Matplotlib-dark%20theme-purple?style=flat)

- **Pandas / NumPy** — Data wrangling & statistics
- **Matplotlib / Seaborn** — Dark-themed visualizations
- **Scikit-learn** — PCA, preprocessing
- **SciPy** — KDE estimation

---

## 🔜 Next Steps

- [ ] Handle imbalance with SMOTE / undersampling
- [ ] Train: Random Forest, XGBoost, Isolation Forest
- [ ] Evaluate via Precision-Recall AUC (not accuracy)
- [ ] Build real-time scoring API

---

*Made with 🖤 by Delta Syntax — KPRIET B.E. CSE (AI & ML) 2025-29*
