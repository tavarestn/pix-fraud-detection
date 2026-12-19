# Results

193,576 synthetic Pix transfers, 954 fraudulent (0.49%). Trained on the first 70% of the period, tested on the last 30% (58,071 transfers).

![PR curve](pr_curve.png)

| Model | PR-AUC | Recall at 0.5% alert rate | Threshold | Precision | Recall | Fraud value caught | Net saving |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.98 | 56% | 0.30 | 60% | 100% | 100% | 647,561 |
| Gradient boosting | 0.99 | 56% | 0.07 | 87% | 99% | 98% | 638,218 |

Recall by fraud pattern (gradient boosting, chosen threshold):

| Pattern | Recall |
|---|---|
| account_takeover | 100% |
| mule_receiver | 100% |
| social_engineering | 88% |

Highest-scoring transfers and their reason codes:

- `P00157646` score 0.99, amount 915.11: first transfer to this payee; amount is 16x the customer's usual ticket; receiving account is 1 days old
- `P00190027` score 0.99, amount 1,104.20: first transfer to this payee; amount is 16x the customer's usual ticket; moves 46% of the balance; receiving account is 15 days old
- `P00150732` score 0.99, amount 778.80: first transfer to this payee; amount is 25x the customer's usual ticket; receiving account is 23 days old
