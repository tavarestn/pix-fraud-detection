"""Synthetic Pix transfers with three labelled fraud patterns common in Brazil.

- account_takeover: a new device, a new payee, often at night, sending far more than usual
- social_engineering: the real customer is tricked ("fake relative" scams) into several quick
  transfers to a new payee, draining the balance; the device is the customer's own
- mule_receiver: the receiving account is days old and collects money from many unrelated senders

Fraud is rare (well under 1% of transfers), as in real payment data.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


@dataclass
class Config:
    n_customers: int = 4_000
    n_mules: int = 60
    days: int = 60
    start: datetime = datetime(2026, 9, 1)
    seed: int = 13
    ato_victims: int = 50
    scam_victims: int = 70


def generate(cfg: Config | None = None) -> pd.DataFrame:
    cfg = cfg or Config()
    rng = np.random.default_rng(cfg.seed)
    rows = []

    receivers_age = {f"R{i:06d}": int(rng.integers(200, 4000)) for i in range(20_000)}
    mules = [f"M{i:04d}" for i in range(cfg.n_mules)]
    for m in mules:
        receivers_age[m] = int(rng.integers(1, 25))

    for c in range(cfg.n_customers):
        cid = f"C{c:05d}"
        typical = rng.lognormal(4.6, 0.9)             # typical ticket size
        balance = typical * rng.uniform(15, 60)
        device = f"D{c:05d}"
        switch_day = int(rng.integers(5, cfg.days)) if rng.random() < 0.08 else None  # legit phone change
        payees = list(rng.choice(list(receivers_age)[:20_000], size=int(rng.integers(4, 15)), replace=False))
        for day in range(cfg.days):
            for _ in range(rng.poisson(0.8)):
                hour = int(np.clip(rng.normal(14, 4), 0, 23))
                ts = cfg.start + timedelta(days=day, hours=hour, minutes=int(rng.integers(0, 60)))
                new = rng.random() < 0.08
                payee = rng.choice(list(receivers_age)) if new else rng.choice(payees)
                dev = f"N{c:05d}" if switch_day is not None and day >= switch_day else device
                amt = rng.gamma(2, typical / 2)
                if rng.random() < 0.004:   # legit big one-off payment to someone new (rent deposit, used car...)
                    amt, payee = balance * rng.uniform(0.2, 0.7), rng.choice(list(receivers_age))
                rows.append((cid, ts, float(round(amt, 2)), str(payee), dev, float(round(balance, 2)), "legit"))

    victims = rng.choice(cfg.n_customers, size=cfg.ato_victims + cfg.scam_victims, replace=False)
    for k, c in enumerate(victims):
        cid = f"C{c:05d}"
        day = int(rng.integers(20, cfg.days))
        balance = float(rng.uniform(2_000, 25_000))
        if k < cfg.ato_victims:          # account takeover
            ts = cfg.start + timedelta(days=day, hours=int(rng.choice([1, 2, 3, 4, 23, 10, 15, 19])))
            dev = f"X{k:04d}"
            for j in range(int(rng.integers(1, 4))):
                rows.append((cid, ts + timedelta(minutes=7 * j), round(balance * rng.uniform(0.2, 0.5), 2),
                             str(rng.choice(mules)), dev, balance, "account_takeover"))
        else:                            # social engineering
            ts = cfg.start + timedelta(days=day, hours=int(rng.integers(9, 21)))
            payee = str(rng.choice(mules)) if rng.random() < 0.45 else str(rng.choice(list(receivers_age)))
            for j in range(int(rng.integers(1, 4))):
                rows.append((cid, ts + timedelta(minutes=int(rng.integers(3, 25)) * (j + 1)),
                             round(balance * rng.uniform(0.05, 0.35), 2), payee, f"D{c:05d}", balance,
                             "social_engineering"))

    # Mule accounts also receive from other unrelated senders (part of the mule pattern).
    for m in mules:
        for _ in range(int(rng.integers(5, 20))):
            c = int(rng.integers(0, cfg.n_customers))
            ts = cfg.start + timedelta(days=int(rng.integers(30, cfg.days)), hours=int(rng.integers(8, 23)))
            rows.append((f"C{c:05d}", ts, float(round(rng.uniform(150, 1500), 2)), m, f"D{c:05d}",
                         float(round(rng.uniform(1000, 8000), 2)), "mule_receiver"))

    df = pd.DataFrame(rows, columns=["sender", "ts", "amount", "receiver", "device", "sender_balance", "label"])
    df["receiver_account_age_days"] = df.receiver.map(receivers_age)
    df = df.sort_values("ts").reset_index(drop=True)
    df.insert(0, "txn_id", [f"P{i:08d}" for i in range(len(df))])
    df["is_fraud"] = (df.label != "legit").astype(int)
    return df
