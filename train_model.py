"""Train and evaluate fraud models on the ULB credit-card dataset.

Models: logistic regression (balanced) and a random forest (balanced
subsample). Evaluation is on a held-out stratified 30% split and reports
ROC-AUC, PR-AUC, and the precision/recall of an alert queue sized to the
top 1% highest-risk scores - the way a review team actually consumes a model.

Writes data/processed/metrics.json and scores the full dataset to
data/processed/scored_transactions.csv (transaction index, score, label)
for the alert-flagging step.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "creditcard.csv")
OUT = os.path.dirname(os.path.abspath(__file__))
ALERT_FRACTION = 0.01  # top 1% of scores become the alert queue


def evaluate(name, y_true, scores):
    roc = roc_auc_score(y_true, scores)
    pr = average_precision_score(y_true, scores)
    k = int(len(scores) * ALERT_FRACTION)
    order = np.argsort(-scores)
    alerts = np.zeros(len(scores), dtype=bool)
    alerts[order[:k]] = True
    tp = int((alerts & (y_true == 1)).sum())
    return {
        "model": name,
        "roc_auc": round(float(roc), 4),
        "pr_auc": round(float(pr), 4),
        f"alert_queue_top_{int(ALERT_FRACTION*100)}pct": {
            "alerts": int(alerts.sum()),
            "frauds_caught": tp,
            "precision": round(tp / alerts.sum(), 4),
            "recall": round(tp / int((y_true == 1).sum()), 4),
        },
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(CSV)
    if df["Class"].dtype != int:
        df["Class"] = df["Class"].astype(str).str.strip("'").astype(int)
    features = [c for c in df.columns if c != "Class"]
    X, y = df[features].to_numpy(), df["Class"].to_numpy()
    print(f"rows: {len(df):,}  frauds: {y.sum():,} ({100*y.mean():.3f}%)")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )

    results = {}

    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, n_jobs=-1),
    )
    lr.fit(X_tr, y_tr)
    results["logistic_regression"] = evaluate(
        "logistic_regression", y_te, lr.predict_proba(X_te)[:, 1]
    )
    print(json.dumps(results["logistic_regression"], indent=2))

    rf = RandomForestClassifier(
        n_estimators=80,
        max_depth=10,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_tr, y_tr)
    results["random_forest"] = evaluate(
        "random_forest", y_te, rf.predict_proba(X_te)[:, 1]
    )
    print(json.dumps(results["random_forest"], indent=2))

    best = max(results, key=lambda m: results[m]["pr_auc"])
    model = lr if best == "logistic_regression" else rf
    metrics = {
        "dataset": "ULB/Worldline credit-card transactions, Sept 2013 (OpenML 1597)",
        "rows": int(len(df)),
        "frauds": int(y.sum()),
        "fraud_rate_pct": round(float(100 * y.mean()), 3),
        "split": "70/30 stratified, random_state=42",
        "results": results,
        "selected_model": best,
        "alert_rule": f"top {int(ALERT_FRACTION*100)}% of model scores",
    }
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    joblib.dump(model, os.path.join(OUT, "model.joblib"))

    # score the full dataset for the alerting step
    scores = model.predict_proba(X)[:, 1]
    pd.DataFrame({"tx_id": np.arange(len(df)), "score": scores, "actual": y}).to_csv(
        os.path.join(OUT, "scored_transactions.csv"), index=False
    )
    print("selected model:", best)


if __name__ == "__main__":
    main()
