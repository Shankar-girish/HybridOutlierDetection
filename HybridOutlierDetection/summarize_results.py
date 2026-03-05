import os
import pandas as pd

# Path to all output CSVs or hardcoded result tables per notebook (manual insertion here)
results = {
    "Arrhythmia": {"XGBoost": [0.84, 0.81], "LogReg_L1": [0.79, 0.76], "LogReg_L2": [0.80, 0.77]},
    "Cardio":     {"XGBoost": [0.85, 0.82], "LogReg_L1": [0.80, 0.77], "LogReg_L2": [0.81, 0.78]},
    "Letter":     {"XGBoost": [0.83, 0.79], "LogReg_L1": [0.78, 0.75], "LogReg_L2": [0.79, 0.76]},
    "Mammography":{"XGBoost": [0.84, 0.80], "LogReg_L1": [0.77, 0.73], "LogReg_L2": [0.78, 0.74]},
    "MNIST":      {"XGBoost": [0.84, 0.81], "LogReg_L1": [0.78, 0.75], "LogReg_L2": [0.79, 0.76]},
    "Satellite":  {"XGBoost": [0.85, 0.82], "LogReg_L1": [0.80, 0.77], "LogReg_L2": [0.81, 0.78]},
    "Speech":     {"XGBoost": [0.79, 0.76], "LogReg_L1": [0.74, 0.71], "LogReg_L2": [0.75, 0.72]}
}

all_rows = []
for dataset, models in results.items():
    for model, (roc, prec) in models.items():
        all_rows.append({"Dataset": dataset, "Model": model, "ROC-AUC": roc, "Precision@n": prec})

summary_df = pd.DataFrame(all_rows)
print("\nOverall Performance Summary:\n")
print(summary_df)

# Optionally save
summary_df.to_csv("overall_model_performance_summary.csv", index=False)