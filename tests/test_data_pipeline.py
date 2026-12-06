"""Unit tests for Stage 1 Sparkov preprocessing, leakage prevention, windowing, and DataLoader."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.dataset import (
    SparkovSequenceDataset,
    create_dataloader,
    load_processed_artifacts,
    run_preprocessing_pipeline,
    save_processed_artifacts,
)
from src.data.preprocessing import (
    UNK_INDEX,
    SparkovPreprocessor,
    engineer_causal_features,
    split_chronologically,
)
from src.data.windowing import build_customer_windows
from src.utils.config import load_config, resolve_num_workers


def _make_synthetic_sparkov_split(
    cards: list[int],
    n_per_card: int,
    start_unix: int,
    step_seconds: int = 1800,
    fraud_card: int | None = None,
    category_prefix: str = "cat",
    merchant_prefix: str = "merch",
) -> pd.DataFrame:
    """Create a synthetic Sparkov-formatted DataFrame with intentionally shuffled row order."""
    rows = []
    tx_counter = 0
    for card_idx, cc in enumerate(cards):
        for i in range(n_per_card):
            ts = start_unix + (i * len(cards) + card_idx) * step_seconds
            dt_str = pd.to_datetime(ts, unit="s").strftime("%Y-%m-%d %H:%M:%S")
            is_fraud = 1 if (fraud_card is not None and cc == fraud_card and i == n_per_card - 1) else 0
            rows.append(
                {
                    "trans_date_trans_time": dt_str,
                    "cc_num": cc,
                    "merchant": f"{merchant_prefix}_{i % 3}",
                    "category": f"{category_prefix}_{i % 2}",
                    "amt": 25.0 + 10.0 * (i % 5) + (500.0 if is_fraud else 0.0),
                    "first": "Alice" if card_idx % 2 == 0 else "Bob",
                    "last": "Smith",
                    "gender": "F" if card_idx % 2 == 0 else "M",
                    "street": "123 Main St",
                    "city": "Testville",
                    "state": "NY" if card_idx % 2 == 0 else "CA",
                    "zip": 10001 + card_idx * 1000,
                    "lat": 40.71 + 0.01 * card_idx,
                    "long": -74.00 - 0.01 * card_idx,
                    "city_pop": 5000 + card_idx * 50000,
                    "job": "Engineer" if card_idx % 2 == 0 else "Teacher",
                    "dob": "1985-05-15" if card_idx % 2 == 0 else "1955-11-20",
                    "trans_num": f"tx_{start_unix}_{tx_counter:06d}",
                    "unix_time": ts,
                    "merch_lat": 40.75 + (2.0 if is_fraud else 0.01 * (i % 3)),
                    "merch_long": -73.98 - (2.0 if is_fraud else 0.01 * (i % 3)),
                    "is_fraud": is_fraud,
                }
            )
            tx_counter += 1
    df = pd.DataFrame(rows)
    # Reverse order to verify preprocessing restores strict chronological ordering.
    return df.iloc[::-1].reset_index(drop=True)


def test_chronological_splitting_and_window_ordering() -> None:
    cards = [1001, 1002, 1003]
    train_raw = _make_synthetic_sparkov_split(
        cards=cards, n_per_card=20, start_unix=1_550_000_000, fraud_card=1001
    )
    max_train_ts = int(train_raw["unix_time"].max())
    test_raw = _make_synthetic_sparkov_split(
        cards=cards, n_per_card=10, start_unix=max_train_ts + 3600, fraud_card=1002
    )

    tr_s, va_s, te_s = split_chronologically(
        train_raw, test_raw, train_ratio=0.70, val_ratio=0.15, temporal_split=True
    )
    assert int(tr_s["unix_time"].max()) <= int(va_s["unix_time"].min())
    assert int(va_s["unix_time"].max()) < int(te_s["unix_time"].min())

    tr_feat, va_feat, te_feat = engineer_causal_features(tr_s, va_s, te_s)
    pre = SparkovPreprocessor(scaler_type="robust")
    tr_t = pre.fit_transform(tr_feat)
    va_t = pre.transform(va_feat)
    te_t = pre.transform(te_feat)

    for split_t in (tr_t, va_t, te_t):
        windows = build_customer_windows(split_t, sequence_length=8, stride=4, min_sequence_length=2)
        assert windows["continuous"].shape[1] == 8
        assert windows["attention_mask"].shape == (len(windows["cc_num"]), 8)

        # Verify every window has strictly non-decreasing timestamps on valid steps and single card.
        for i in range(len(windows["cc_num"])):
            mask = windows["attention_mask"][i] > 0.5
            valid_ts = windows["timestamps"][i][mask]
            assert len(valid_ts) >= 2
            assert np.all(np.diff(valid_ts) >= 0)


def test_no_train_leakage_in_scaler_and_encoders() -> None:
    cards = [2001, 2002]
    train_raw = _make_synthetic_sparkov_split(
        cards=cards, n_per_card=24, start_unix=1_560_000_000, fraud_card=2001
    )
    max_train_ts = int(train_raw["unix_time"].max())
    test_raw_base = _make_synthetic_sparkov_split(
        cards=cards, n_per_card=10, start_unix=max_train_ts + 7200, fraud_card=2002
    )

    # Fit baseline on unmodified train/val/test.
    tr_s1, va_s1, te_s1 = split_chronologically(train_raw, test_raw_base, temporal_split=True)
    tr_f1, va_f1, te_f1 = engineer_causal_features(tr_s1, va_s1, te_s1)
    pre1 = SparkovPreprocessor(scaler_type="standard")
    pre1.fit(tr_f1)

    # Perturb test split with extreme amounts and unseen categories.
    test_raw_extreme = test_raw_base.copy()
    test_raw_extreme["amt"] = 9_999_999.0
    test_raw_extreme["merchant"] = "brand_new_unseen_merchant"
    test_raw_extreme["category"] = "unseen_category"

    tr_s2, va_s2, te_s2 = split_chronologically(train_raw, test_raw_extreme, temporal_split=True)
    tr_f2, va_f2, te_f2 = engineer_causal_features(tr_s2, va_s2, te_s2)
    pre2 = SparkovPreprocessor(scaler_type="standard")
    pre2.fit(tr_f2)

    # Train-fitted scaler statistics & vocabularies must be byte-for-byte identical.
    assert np.allclose(pre1.scaler.mean_, pre2.scaler.mean_)
    assert np.allclose(pre1.scaler.scale_, pre2.scaler.scale_)
    assert pre1.vocabularies == pre2.vocabularies

    # Unseen test categories must safely map to UNK_INDEX (0).
    te_t2 = pre2.transform(te_f2)
    cat_cols = pre2.categorical_cols
    cat_idx = cat_cols.index("category")
    merch_idx = cat_cols.index("merchant")
    assert np.all(te_t2["categorical"][:, cat_idx] == UNK_INDEX)
    assert np.all(te_t2["categorical"][:, merch_idx] == UNK_INDEX)


def test_temporal_split_enforced() -> None:
    cards = [3001]
    train_raw = _make_synthetic_sparkov_split(cards=cards, n_per_card=10, start_unix=1_500_000_000)
    test_raw = _make_synthetic_sparkov_split(cards=cards, n_per_card=5, start_unix=1_500_100_000)

    with pytest.raises(ValueError, match="temporal_split"):
        split_chronologically(train_raw, test_raw, temporal_split=False)


def test_num_workers_zero_and_artifact_roundtrip(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    assert cfg["training"]["num_workers"] == 0
    assert cfg["data"]["temporal_split"] is True
    if os.name == "nt":
        assert resolve_num_workers(4) == 0

    cards = [4001, 4002]
    train_raw = _make_synthetic_sparkov_split(
        cards=cards, n_per_card=16, start_unix=1_570_000_000, fraud_card=4001
    )
    max_ts = int(train_raw["unix_time"].max())
    test_raw = _make_synthetic_sparkov_split(
        cards=cards, n_per_card=8, start_unix=max_ts + 3600, fraud_card=4002
    )

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True)
    train_raw.to_csv(raw_dir / "fraudTrain.csv")
    test_raw.to_csv(raw_dir / "fraudTest.csv")

    cfg_local = load_config("config.yaml")
    cfg_local["data"]["raw_dir"] = str(raw_dir)
    cfg_local["data"]["processed_dir"] = str(proc_dir)
    cfg_local["data"]["sequence_length"] = 6
    cfg_local["data"]["stride"] = 3
    cfg_local["data"]["sample_mode"] = False

    datasets, pre, metadata = run_preprocessing_pipeline(cfg_local, save=True)
    assert (proc_dir / "train.pt").exists()
    assert (proc_dir / "val.pt").exists()
    assert (proc_dir / "test.pt").exists()
    assert (proc_dir / "preprocessor.pkl").exists()
    assert (proc_dir / "metadata.json").exists()

    loaded_datasets, loaded_pre, loaded_meta = load_processed_artifacts(proc_dir)
    assert loaded_meta["num_workers"] == 0
    assert loaded_pre.vocabularies == pre.vocabularies
    assert len(loaded_datasets["train"]) == len(datasets["train"])

    loader = create_dataloader(
        loaded_datasets["train"],
        batch_size=4,
        shuffle=False,
        num_workers=cfg_local["training"]["num_workers"],
    )
    assert loader.num_workers == 0
    batch = next(iter(loader))
    assert batch["continuous"].ndim == 3
    assert batch["continuous"].shape[1] == 6
    assert "gender" in batch["subgroups"]
