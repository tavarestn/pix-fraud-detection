"""Point-in-time features: every feature uses only information available before the transfer.

Leakage is the classic mistake in fraud models. Here each feature is computed from the sender's or
receiver's history strictly before the current transaction timestamp.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "amount_to_median", "amount_to_balance", "new_device", "new_payee", "night",
    "sender_tx_last_1h", "receiver_age_lt_30d", "receiver_senders_24h", "log_amount",
]


def build(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values(["ts", "txn_id"], kind="stable").reset_index(drop=True).copy()
    d["ts"] = pd.to_datetime(d.ts)

    # Sender's median ticket so far (expanding, shifted so the current transfer is excluded).
    d["prior_median"] = d.groupby("sender").amount.transform(lambda s: s.expanding().median().shift(1))
    d["amount_to_median"] = (d.amount / d.prior_median).fillna(1.0).clip(upper=50)
    d["amount_to_balance"] = (d.amount / d.sender_balance).clip(upper=2)
    d["log_amount"] = np.log1p(d.amount)

    d["new_device"] = (~d.duplicated(["sender", "device"])) & d.duplicated("sender")
    d["new_payee"] = (~d.duplicated(["sender", "receiver"])) & d.duplicated("sender")
    d["night"] = d.ts.dt.hour.isin([0, 1, 2, 3, 4, 5, 23])

    # Velocity: sender transfers in the previous hour.
    def rolling_count(g: pd.DataFrame, window: str) -> pd.Series:
        s = pd.Series(1, index=g.ts)
        return pd.Series(s.rolling(window).sum().values - 1, index=g.index)

    d["sender_tx_last_1h"] = d.groupby("sender", group_keys=False).apply(lambda g: rolling_count(g, "1h"))

    # Receiver fan-in: distinct senders in the previous 24 hours (approximated by transfer count).
    d["receiver_senders_24h"] = d.groupby("receiver", group_keys=False).apply(lambda g: rolling_count(g, "24h"))
    d["receiver_age_lt_30d"] = d.receiver_account_age_days < 30

    for c in ("new_device", "new_payee", "night", "receiver_age_lt_30d"):
        d[c] = d[c].astype(int)
    return d


def reason_codes(row: pd.Series) -> list[str]:
    """Plain-language reasons for an alert, for the analyst and for the customer conversation."""
    r = []
    if row.new_device:
        r.append("first transfer from this device")
    if row.new_payee:
        r.append("first transfer to this payee")
    if row.amount_to_median >= 5:
        r.append(f"amount is {row.amount_to_median:.0f}x the customer's usual ticket")
    if row.amount_to_balance >= 0.2:
        r.append(f"moves {row.amount_to_balance:.0%} of the balance")
    if row.sender_tx_last_1h >= 2:
        r.append(f"{int(row.sender_tx_last_1h)} other transfers in the last hour")
    if row.receiver_age_lt_30d:
        r.append(f"receiving account is {int(row.receiver_account_age_days)} days old")
    if row.receiver_senders_24h >= 5:
        r.append(f"receiver got {int(row.receiver_senders_24h)} transfers in 24h")
    if row.night:
        r.append("night-time transfer")
    return r
