# Findings - Fraud Detection & Risk Analytics

All numbers come from `train_model.py` and `flag_alerts.py` on the
ULB/Worldline dataset (284,807 rows, 492 frauds). Reproduce with the README
commands.

## What the data looks like

- Fraud rate is 0.173% - roughly 1 in 578 transactions. Accuracy is a useless
  metric here (a model that says "legitimate" every time scores 99.83%), so
  everything is evaluated on precision, recall and PR-AUC.
- Fraud amounts skew small: the flagged queue averages EUR 58.19 per
  transaction vs EUR 88.65 for non-flagged rows.

## Model behavior (held-out 30% split)

- Both models separate well (ROC-AUC 0.97), but the ranking quality differs:
  PR-AUC 0.705 (logistic regression) vs 0.781 (random forest).
- With the alert queue sized at the top 1% of scores (854 alerts), the
  random forest sends 125 of 148 held-out frauds to review (84.5% recall)
  at 14.6% precision: about 1 in 7 alerts is a real fraud. That is the
  operating trade-off a review team lives with at this fraud rate.
- Missing 23 of 148 frauds at this queue size is the cost of the budget;
  widening the queue catches more frauds at lower precision.

## Alert operations view (full data, in-sample)

- The 2,849-alert queue contains 469 of 492 frauds. Treat this as an upper
  bound - it includes training rows.
- Alerts cluster in specific hours (`alert_summary.csv`), the
  kind of pattern a monitoring dashboard would watch for sudden shifts.

## What is not here

- No time-based evaluation, no drift monitoring, no cost-sensitive threshold
  tuning (the cost of a missed fraud vs a false alarm is not in the data).
- No PySpark/Snowflake layer: at 284k rows pandas + scikit-learn is the right
  size. The scoring and alert steps are written so they can move to a
  warehouse if the data grows.
