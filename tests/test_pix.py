import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from pixfraud.features import FEATURES, build, reason_codes
from pixfraud.generate import Config, generate
from pixfraud.model import best_threshold, time_split, train

CFG = Config(n_customers=700, n_mules=15, ato_victims=15, scam_victims=25, seed=5)


@pytest.fixture(scope="module")
def data():
    return build(generate(CFG))


def test_reproducible():
    assert generate(CFG).equals(generate(CFG))


def test_fraud_is_rare(data):
    assert 0 < data.is_fraud.mean() < 0.03


def test_features_use_only_the_past(data):
    # The first transfer of every sender cannot be "new device"/"new payee" (no history yet),
    # and velocity never counts the current transfer.
    first = data.drop_duplicates("sender")
    assert first.new_device.sum() == 0 and first.new_payee.sum() == 0
    assert (data.sender_tx_last_1h >= 0).all()
    # Changing future rows must not change past features.
    cut = data.ts.quantile(0.5)
    raw_cols = ["txn_id", "sender", "ts", "amount", "receiver", "device", "sender_balance", "label",
                "receiver_account_age_days", "is_fraud"]
    past_only = build(data.loc[data.ts <= cut, raw_cols])
    merged = past_only.merge(data, on="txn_id", suffixes=("_p", "_f"))
    for f in ("amount_to_median", "new_payee", "sender_tx_last_1h"):
        assert (merged[f + "_p"] - merged[f + "_f"]).abs().max() < 1e-9, f


def test_time_split_has_no_overlap(data):
    tr, te = time_split(data)
    assert tr.ts.max() <= te.ts.min()


def test_models_beat_random(data):
    tr, te = time_split(data)
    for m in train(tr).values():
        p = m.predict_proba(te[FEATURES])[:, 1]
        assert average_precision_score(te.is_fraud, p) > 10 * te.is_fraud.mean()


def test_threshold_maximises_saving(data):
    tr, te = time_split(data)
    m = train(tr)["Gradient boosting"]
    p = m.predict_proba(te[FEATURES])[:, 1]
    t, saved = best_threshold(te.is_fraud.values, p, te.amount.values)
    assert 0 < t < 1 and saved > 0


def test_reason_codes_are_readable(data):
    row = data[data.is_fraud == 1].iloc[0]
    codes = reason_codes(row)
    assert codes and all(isinstance(c, str) for c in codes)
