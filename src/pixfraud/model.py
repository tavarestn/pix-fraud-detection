"""Train, compare and choose an operating threshold on a time-based split.

    python -m pixfraud.model --out ../docs
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, build, reason_codes
from .generate import Config, generate

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DARK, GREEN, GREY = "#163300", "#9FE870", "#9AA39A"


def time_split(d: pd.DataFrame, frac: float = 0.7):
    cut = d.ts.quantile(frac)
    return d[d.ts <= cut], d[d.ts > cut]


def train(train_df: pd.DataFrame, seed: int = 0) -> dict:
    X, y = train_df[FEATURES], train_df.is_fraud
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000,
                                                                                  class_weight="balanced")).fit(X, y),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                                            class_weight="balanced", random_state=seed).fit(X, y),
    }


def recall_at_alert_rate(y, p, rate: float) -> float:
    k = max(1, int(len(p) * rate))
    top = np.argsort(-p)[:k]
    return float(y.iloc[top].sum() / max(1, y.sum()))


def best_threshold(y, p, amounts, review_cost: float = 8.0, recovery: float = 1.0):
    """Threshold that maximises money saved: fraud amount caught minus the cost of reviewing alerts."""
    best = (0.5, -np.inf)
    for t in np.linspace(0.05, 0.99, 95):
        alert = p >= t
        saved = (amounts[alert & (y == 1)].sum() * recovery) - alert.sum() * review_cost
        if saved > best[1]:
            best = (float(t), float(saved))
    return best


def run(out: Path, cfg: Config | None = None) -> dict:
    d = build(generate(cfg))
    tr, te = time_split(d)
    models = train(tr)
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=150)
    summary = []
    for (name, m), col in zip(models.items(), (GREY, DARK)):
        p = m.predict_proba(te[FEATURES])[:, 1]
        pr, rc, _ = precision_recall_curve(te.is_fraud, p)
        ax.plot(rc, pr, color=col, lw=2, label=f"{name} (PR-AUC {average_precision_score(te.is_fraud, p):.2f})")
        t, saved = best_threshold(te.is_fraud.values, p, te.amount.values)
        alert = p >= t
        summary.append({
            "model": name,
            "pr_auc": average_precision_score(te.is_fraud, p),
            "recall_at_0.5pct_alerts": recall_at_alert_rate(te.is_fraud, p, 0.005),
            "threshold": t,
            "precision_at_threshold": te.is_fraud[alert].mean() if alert.any() else 0.0,
            "recall_at_threshold": te.is_fraud[alert].sum() / te.is_fraud.sum(),
            "fraud_value_caught": te.amount[alert & (te.is_fraud == 1)].sum() / te.amount[te.is_fraud == 1].sum(),
            "net_saving": saved,
        })
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False); ax.set_title("Precision-recall on the held-out period", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "pr_curve.png"); plt.close(fig)
    s = pd.DataFrame(summary)

    gb = models["Gradient boosting"]
    te = te.assign(score=gb.predict_proba(te[FEATURES])[:, 1])
    by_type = (te[te.is_fraud == 1].assign(caught=lambda x: x.score >= s.iloc[1].threshold)
               .groupby("label").caught.mean())
    examples = te.sort_values("score", ascending=False).head(3)

    lines = ["# Results", "",
             f"{len(d):,} synthetic Pix transfers, {d.is_fraud.sum()} fraudulent ({d.is_fraud.mean():.2%}). "
             f"Trained on the first 70% of the period, tested on the last 30% ({len(te):,} transfers).", "",
             "![PR curve](pr_curve.png)", "",
             "| Model | PR-AUC | Recall at 0.5% alert rate | Threshold | Precision | Recall | Fraud value caught | Net saving |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r.model} | {r.pr_auc:.2f} | {r._3:.0%} | {r.threshold:.2f} | {r.precision_at_threshold:.0%} | "
              f"{r.recall_at_threshold:.0%} | {r.fraud_value_caught:.0%} | {r.net_saving:,.0f} |"
              for r in s.itertuples()]
    lines += ["", "Recall by fraud pattern (gradient boosting, chosen threshold):", "",
              "| Pattern | Recall |", "|---|---|"]
    lines += [f"| {k} | {v:.0%} |" for k, v in by_type.items()]
    lines += ["", "Highest-scoring transfers and their reason codes:", ""]
    for r in examples.itertuples():
        lines.append(f"- `{r.txn_id}` score {r.score:.2f}, amount {r.amount:,.2f}: " + "; ".join(reason_codes(r)))
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    return {"summary": s, "by_type": by_type}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="docs")
    res = run(Path(ap.parse_args().out))
    print(res["summary"].round(3).to_string(index=False)); print(res["by_type"])
