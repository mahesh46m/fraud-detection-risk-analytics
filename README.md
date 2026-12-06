# Fraud Detection & Risk Analytics

Fraud detection on real credit-card transactions: model training with
honest held-out metrics, a risk-scored alert queue with reason codes, and
monitoring aggregates and charts.

- **Author:** Mahesh M
- **Stack:** scikit-learn, pandas, matplotlib
- **Data:** ULB/Worldline credit-card fraud dataset (OpenML 1597) - 284,807
  real transactions by European cardholders over two days in September 2013,
  492 confirmed frauds (0.173%). No synthetic rows.

## Data source

[OpenML dataset 1597](https://www.openml.org/search?type=data&id=1597).
Features V1-V28 are PCA components (the original features are confidential);
`Time` and `Amount` are real. Citation: Dal Pozzolo, Caelen, Johnson,
Bontempi, "Calibrating Probability with Undersampling for Unbalanced
Classification", CIDM 2015. Re-fetch with `python download_data.py`;
raw data is not committed.

## Pipeline

```
python download_data.py   # OpenML ARFF -> data/raw/creditcard.csv
python train_model.py     # train LR + random forest, held-out metrics,
                              # score all rows -> scored_transactions.csv
python flag_alerts.py     # top-1% alert queue + reason codes + hourly summary
python make_charts.py     # chart_*.png
```

## Results (held-out 30% stratified split, seed 42)

| Model | ROC-AUC | PR-AUC | Alerts (top 1%) | Frauds caught | Precision | Recall |
|---|---|---|---|---|---|---|
| Logistic regression (balanced) | 0.968 | 0.705 | 854 | 127 / 148 | 14.9% | 85.8% |
| Random forest (balanced) | 0.975 | 0.781 | 854 | 125 / 148 | 14.6% | 84.5% |

The random forest is selected on PR-AUC. With a review budget of 854 alerts
(the top 1% of scores), it routes 125 of the 148 held-out frauds to reviewers.
PR-AUC is the metric that matters here: at 0.17% fraud, ROC-AUC looks good
even for weak models.

## Alert queue (full data, selected model)

- Threshold score 0.093 flags 2,849 alerts; the queue contains 469 of the 492
  frauds. This full-data view is optimistic (it includes training rows) - the
  held-out numbers above are the honest estimate.
- Each alert carries a reason code: "very high amount (top 5%)", "overnight
  hours (00-06)", or "model score only" (`alerts.csv`).
- Flagged transactions average EUR 58.19 vs EUR 88.65 for non-alerts - in
  this dataset frauds skew to smaller amounts.

## Dashboard

![Precision-recall](chart_1-precision-recall.png)
![Score distribution](chart_2-score-distribution.png)
![Alerts per hour](chart_3-alerts-per-hour.png)
![Amount distribution](chart_4-amount-distribution.png)

## Limits

- Two days of data from 2013; no concept drift, no seasonality, no merchant
  or cardholder features (they were anonymized away by PCA).
- A static train/test split, not a time-based one; production fraud models
  should be evaluated forward in time.
- Reason codes are simple rules on Amount and Time, not learned explanations.
- The model file and full scored output are regenerable artifacts and are
  not committed.
