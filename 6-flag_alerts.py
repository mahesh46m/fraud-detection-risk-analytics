"""Flag the alert queue and build monitoring aggregates.

Reads data/processed/scored_transactions.csv, joins the raw transaction
attributes (Time, Amount), applies the alert rule (top 1% of scores), and
writes:
  - data/processed/alerts.csv              the alert queue with reason codes
  - data/processed/alert_summary.csv       alerts and confirmed frauds per hour
"""
import json
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "creditcard.csv")
OUT = os.path.dirname(os.path.abspath(__file__))
ALERT_FRACTION = 0.01


def main():
    scores = pd.read_csv(os.path.join(OUT, "scored_transactions.csv"))
    raw = pd.read_csv(RAW, usecols=["Time", "Amount"])
    df = scores.join(raw)

    threshold = df["score"].quantile(1 - ALERT_FRACTION)
    df["hour"] = (df["Time"] // 3600).astype(int)
    df["hour_of_day"] = (df["hour"] % 24).astype(int)

    alerts = df[df["score"] >= threshold].copy()
    reasons = []
    amt_hi = df["Amount"].quantile(0.95)
    for _, r in alerts.iterrows():
        why = []
        if r["Amount"] >= amt_hi:
            why.append("very high amount (top 5%)")
        if r["hour_of_day"] < 6:
            why.append("overnight hours (00-06)")
        if not why:
            why.append("model score only")
        reasons.append("; ".join(why))
    alerts["reason"] = reasons
    alerts = alerts.sort_values("score", ascending=False)
    alerts[["tx_id", "score", "Amount", "hour", "actual", "reason"]].to_csv(
        os.path.join(OUT, "alerts.csv"), index=False
    )

    summary = (
        df.assign(alert=df["score"] >= threshold)
        .groupby("hour")
        .agg(alerts=("alert", "sum"), frauds=("actual", "sum"),
             avg_amount=("Amount", "mean"))
        .reset_index()
    )
    summary["avg_amount"] = summary["avg_amount"].round(2)
    summary.to_csv(os.path.join(OUT, "alert_summary.csv"), index=False)

    caught = int((alerts["actual"] == 1).sum())
    info = {
        "alert_threshold_score": round(float(threshold), 4),
        "alerts": int(len(alerts)),
        "frauds_in_alerts": caught,
        "frauds_total": int(df["actual"].sum()),
        "avg_alert_amount": round(float(alerts["Amount"].mean()), 2),
        "avg_nonalert_amount": round(float(df.loc[df["score"] < threshold, "Amount"].mean()), 2),
        "alert_hours_with_fraud": int(summary[summary["frauds"] > 0].shape[0]),
    }
    with open(os.path.join(OUT, "alert_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
