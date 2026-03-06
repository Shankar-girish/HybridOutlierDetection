# Hybrid Anomaly Detection Framework

This project implements a hybrid outlier detection framework that combines unsupervised Topological Outlier Scores (TOS) with supervised classification using XGBoost and Logistic Regression.

## 📁 Structure
```
HybridOutlierDetection/
├── data/                  # Contains all .mat datasets
├── notebooks/             # One notebook per dataset
│   ├── arrhythmia_notebook.ipynb
│   ├── cardio_notebook.ipynb
│   ├── ...
├── utils/                 # Utility modules
│   ├── tos_generator.py
│   ├── metrics.py
├── summarize_results.py   # Aggregates model performance
├── README.md              # Project overview and usage
```

## ✅ Requirements
- Python 3.8+
- NumPy, Pandas, Matplotlib
- scikit-learn, imbalanced-learn, xgboost, pyod, scipy

Install dependencies using:
```bash
pip install -r requirements.txt
```

## 🚀 How to Use
1. Place `.mat` dataset files under `/data`.
2. Open and run any notebook from `/notebooks` to evaluate models on that dataset.
3. Use `summarize_results.py` to compile cross-dataset results.

## 📊 Output
Each notebook evaluates:
- XGBoost, Logistic Regression (L1, L2)
- Metrics: ROC-AUC and Precision@n
- Visual comparison of performance

## 📌 Notes
- TOS features are generated using k-NN, LOF, OCSVM, Isolation Forest, and LoOP.
- Results are reproducible with fixed `random_state=42`.

##Author

Shankar Girish

DOI: 10.5281/zenodo.18875815
---
For questions or contributions, feel free to reach out!
