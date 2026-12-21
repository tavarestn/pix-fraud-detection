# Pix Fraud Detection

![tests](https://github.com/tavarestn/pix-fraud-detection/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.12-blue)
![sklearn](https://img.shields.io/badge/ML-scikit--learn-orange)
![license](https://img.shields.io/badge/license-MIT-green)

**Scoring Pix transfers for scams the way a fraud team would: point-in-time features, a time-based
split, a threshold chosen by money saved rather than by accuracy, and a reason for every alert.**

Pix made instant payments universal in Brazil, and with them instant scams. Three patterns dominate:
someone takes over the account, someone talks the real customer into sending money ("fake relative"
scams), and freshly opened mule accounts collect the proceeds. This project models all three.

> All data is **synthetic**, generated with a fixed seed. Personal project, not affiliated with any employer.

## Results

~194k transfers over 60 days, 0.49% fraudulent. Trained on the first 70% of the period, tested on the
last 30%. Full output in [docs/RESULTS.md](docs/RESULTS.md).

![PR curve](docs/pr_curve.png)

| Model | PR-AUC | Precision at chosen threshold | Recall | Fraud value caught |
|---|---|---|---|---|
| Logistic regression | 0.98 | 60% | 100% | 100% |
| Gradient boosting | 0.99 | 87% | 99% | 98% |

Recall by pattern (gradient boosting): account takeover 100%, mule receivers 100%,
**social engineering 88%**. Social engineering is the hard case, because the real customer is using
their own phone, which is exactly why it is the fastest-growing scam in practice.

Example alert reason codes:

> first transfer to this payee; amount is 16x the customer's usual ticket; moves 46% of the balance;
> receiving account is 15 days old

**Honest caveat:** synthetic fraud is cleaner than real fraud, so these scores are higher than a
production model would reach. The value of the project is the method, not the headline number.

## Method

| Step | Choice | Why |
|---|---|---|
| Features | Computed strictly from history **before** each transfer | Prevents leakage, the most common fraud-model mistake (tested) |
| Split | By time, not random | Mirrors deployment: train on the past, score the future |
| Metric | PR-AUC and recall at a fixed alert rate | Accuracy is meaningless at 0.5% prevalence |
| Threshold | Maximises fraud value caught minus review cost | Operations care about money and analyst time, not F1 |
| Explanations | Rule-based reason codes per alert | Analysts and customers need a reason, not a score |

Features: amount against the customer's median ticket, share of balance moved, new device, new payee,
night-time, transfers in the last hour, receiving account age, transfers into the receiver in 24 hours.

The generator also seeds **legitimate look-alikes**: customers who change phones, and genuine one-off
large payments to new payees, so the models have to tell scams from ordinary life events.

## Run it

```bash
git clone https://github.com/tavarestn/pix-fraud-detection.git
cd pix-fraud-detection
pip install -r requirements.txt
cd src && python -m pixfraud.model --out ../docs
cd .. && pytest -q
```

## Related

In Brazil, the Central Bank's special return mechanism (MED) lets victims ask for Pix funds to be
returned when fraud is suspected, which is why catching the receiving mule account quickly matters.

---
Built by **Antonio Tavares**: KYC, financial crime, data and AI automation.
