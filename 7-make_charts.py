"""Render charts from the scored data (chart_*.png)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

df = pd.read_csv(os.path.join(OUT, "scored_transactions.csv"))
y = df["actual"].to_numpy()
s = df["score"].to_numpy()

# 1. Precision-recall curve (held-out metrics live in metrics.json; this is
#    the full-data view of the selected model)
prec, rec, _ = precision_recall_curve(y, s)
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(rec, prec, color="#990000")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title(f"Precision-recall curve (PR-AUC {auc(rec, prec):.3f}, full data)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(IMG, "chart_1-precision-recall.png"))
plt.close(fig)

# 2. Score distribution by class
fig, ax = plt.subplots(figsize=(8, 4.5))
bins = np.linspace(0, 1, 60)
ax.hist(s[y == 0], bins=bins, alpha=0.7, label="legitimate", color="#0b5394", density=True)
ax.hist(s[y == 1], bins=bins, alpha=0.7, label="fraud", color="#cc0000", density=True)
ax.set_yscale("log")
ax.set_xlabel("Model risk score")
ax.set_ylabel("Density (log)")
ax.set_title("Risk score distribution by class")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(IMG, "chart_2-score-distribution.png"))
plt.close(fig)

# 3. Alerts per hour
summary = pd.read_csv(os.path.join(OUT, "alert_summary.csv"))
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(summary["hour"], summary["alerts"], color="#b45f06", label="alerts")
ax.bar(summary["hour"], summary["frauds"], color="#cc0000", label="confirmed frauds")
ax.set_xlabel("Hour since first transaction in the data")
ax.set_title("Alert queue and confirmed frauds per hour")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(IMG, "chart_3-alerts-per-hour.png"))
plt.close(fig)

# 4. Amount distribution
raw = pd.read_csv(os.path.join(BASE, "creditcard.csv"), usecols=["Amount", "Class"])
if raw["Class"].dtype != int:
    raw["Class"] = raw["Class"].astype(str).str.strip("'").astype(int)
fig, ax = plt.subplots(figsize=(8, 4.5))
bins = np.linspace(0, 500, 80)
ax.hist(raw.loc[raw["Class"] == 0, "Amount"], bins=bins, alpha=0.7,
        label="legitimate", color="#38761d", density=True)
ax.hist(raw.loc[raw["Class"] == 1, "Amount"], bins=bins, alpha=0.7,
        label="fraud", color="#cc0000", density=True)
ax.set_yscale("log")
ax.set_xlabel("Transaction amount (EUR, clipped at 500)")
ax.set_ylabel("Density (log)")
ax.set_title("Amount distribution by class")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(IMG, "chart_4-amount-distribution.png"))
plt.close(fig)

print("charts written to", IMG)
