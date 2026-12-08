"""PyTorch Dataset, Windows-safe DataLoader factory, artifact persistence, and pipeline runner."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.preprocessing import (
    ID_TO_TYPOLOGY,
    SparkovPreprocessor,
    engineer_causal_features,
    load_sparkov_raw,
    split_chronologically,
)
from src.data.windowing import build_customer_windows
from src.utils.config import resolve_num_workers, set_seed


class SparkovSequenceDataset(Dataset):
    """PyTorch Dataset of fixed-length chronological Sparkov customer sequences."""

    def __init__(self, windows: dict[str, Any]) -> None:
        self.continuous = torch.as_tensor(windows["continuous"], dtype=torch.float32)
        self.categorical = torch.as_tensor(windows["categorical"], dtype=torch.long)
        self.attention_mask = torch.as_tensor(windows["attention_mask"], dtype=torch.float32)
        self.step_labels = torch.as_tensor(windows["step_labels"], dtype=torch.long)
        self.step_typologies = torch.as_tensor(windows["step_typologies"], dtype=torch.long)
        self.timestamps = torch.as_tensor(windows["timestamps"], dtype=torch.long)
        self.window_label = torch.as_tensor(windows["window_label"], dtype=torch.long)
        self.last_step_label = torch.as_tensor(windows["last_step_label"], dtype=torch.long)
        self.window_typology = torch.as_tensor(windows["window_typology"], dtype=torch.long)
        self.cc_num = torch.as_tensor(windows["cc_num"], dtype=torch.long)
        self.subgroups: dict[str, list[str]] = {
            key: [str(v) for v in vals] for key, vals in windows["subgroups"].items()
        }

    def __len__(self) -> int:
        return int(self.continuous.shape[0])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "continuous": self.continuous[idx],
            "categorical": self.categorical[idx],
            "attention_mask": self.attention_mask[idx],
            "step_labels": self.step_labels[idx],
            "step_typologies": self.step_typologies[idx],
            "timestamps": self.timestamps[idx],
            "window_label": self.window_label[idx],
            "last_step_label": self.last_step_label[idx],
            "window_typology": self.window_typology[idx],
            "cc_num": self.cc_num[idx],
            "subgroups": {key: vals[idx] for key, vals in self.subgroups.items()},
        }

    def to_serializable_dict(self) -> dict[str, Any]:
        """Convert dataset tensors and subgroup lists into a torch-serializable dict."""
        return {
            "continuous": self.continuous,
            "categorical": self.categorical,
            "attention_mask": self.attention_mask,
            "step_labels": self.step_labels,
            "step_typologies": self.step_typologies,
            "timestamps": self.timestamps,
            "window_label": self.window_label,
            "last_step_label": self.last_step_label,
            "window_typology": self.window_typology,
            "cc_num": self.cc_num,
            "subgroups": self.subgroups,
        }


def create_dataloader(
    dataset: SparkovSequenceDataset,
    batch_size: int = 256,
    shuffle: bool = True,
    num_workers: int | None = 0,
    drop_last: bool = False,
) -> DataLoader:
    """Create a Windows-safe PyTorch DataLoader (`num_workers=0` on Windows)."""
    safe_workers = resolve_num_workers(num_workers)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=safe_workers,
        drop_last=drop_last,
    )


def save_processed_artifacts(
    processed_dir: str | Path,
    datasets: dict[str, SparkovSequenceDataset],
    preprocessor: SparkovPreprocessor,
    metadata: dict[str, Any],
) -> Path:
    """Persist processed sequence datasets, train-fitted preprocessor, and metadata."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, ds in datasets.items():
        torch.save(ds.to_serializable_dict(), out_dir / f"{split_name}.pt")

    with (out_dir / "preprocessor.pkl").open("wb") as handle:
        pickle.dump(preprocessor, handle)

    with (out_dir / "vocabularies.json").open("w", encoding="utf-8") as handle:
        json.dump(preprocessor.vocabularies, handle, indent=2)

    with (out_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return out_dir


def load_processed_artifacts(
    processed_dir: str | Path,
    splits: tuple[str, ...] = ("train", "val", "test"),
    mmap: bool = True,
) -> tuple[dict[str, SparkovSequenceDataset], SparkovPreprocessor, dict[str, Any]]:
    """Load persisted sequence datasets, preprocessor, and metadata from `data/processed/`.

    `splits` limits which `.pt` artifacts are read (training only needs train/val),
    and `mmap` memory-maps the tensor storages instead of copying them into the heap,
    which keeps peak RAM low when the full Sparkov window set is loaded.
    """
    in_dir = Path(processed_dir)
    if not in_dir.exists():
        raise FileNotFoundError(f"Processed directory not found: {in_dir}")

    datasets: dict[str, SparkovSequenceDataset] = {}
    for split_name in splits:
        split_path = in_dir / f"{split_name}.pt"
        if split_path.exists():
            payload = torch.load(
                split_path, map_location="cpu", weights_only=False, mmap=mmap
            )
            datasets[split_name] = SparkovSequenceDataset(payload)

    with (in_dir / "preprocessor.pkl").open("rb") as handle:
        preprocessor: SparkovPreprocessor = pickle.load(handle)

    with (in_dir / "metadata.json").open("r", encoding="utf-8") as handle:
        metadata: dict[str, Any] = json.load(handle)

    return datasets, preprocessor, metadata


def run_preprocessing_pipeline(
    config: dict[str, Any],
    sample_mode: bool | None = None,
    save: bool = True,
) -> tuple[dict[str, SparkovSequenceDataset], SparkovPreprocessor, dict[str, Any]]:
    """Execute end-to-end Stage 1 Sparkov preprocessing and sequence windowing."""
    seed = int(config.get("project", {}).get("seed", 42))
    set_seed(seed)

    data_cfg = config.get("data", {})
    if not bool(data_cfg.get("temporal_split", True)):
        raise ValueError("temporal_split must be true to enforce leakage-free chronological splitting.")

    train_raw, test_raw = load_sparkov_raw(config, sample_mode=sample_mode)

    tr_split, va_split, te_split = split_chronologically(
        train_raw=train_raw,
        test_raw=test_raw,
        train_ratio=float(data_cfg.get("train_ratio", 0.70)),
        val_ratio=float(data_cfg.get("val_ratio", 0.15)),
        temporal_split=bool(data_cfg.get("temporal_split", True)),
        timestamp_col=str(data_cfg.get("timestamp_col", "unix_time")),
        trans_id_col=str(data_cfg.get("trans_id_col", "trans_num")),
    )

    vel_windows = tuple(int(w) for w in data_cfg.get("velocity_windows_seconds", [3600, 86400]))
    tr_feat, va_feat, te_feat = engineer_causal_features(
        tr_split,
        va_split,
        te_split,
        velocity_windows_seconds=(vel_windows[0], vel_windows[1]),
    )

    preprocessor = SparkovPreprocessor(
        scaler_type=str(data_cfg.get("scaler", "robust")),
        categorical_cols=list(data_cfg.get("categorical_cols", ["category", "merchant", "state", "job"])),
        velocity_windows_seconds=(vel_windows[0], vel_windows[1]),
    )

    # Fit strictly on train split, then transform val and test.
    tr_trans = preprocessor.fit_transform(tr_feat)
    va_trans = preprocessor.transform(va_feat)
    te_trans = preprocessor.transform(te_feat)

    seq_len = int(data_cfg.get("sequence_length", 32))
    stride = int(data_cfg.get("stride", 8))
    min_seq_len = int(data_cfg.get("min_sequence_length", 2))
    pad_short = bool(data_cfg.get("pad_short_sequences", True))

    splits_trans = {"train": tr_trans, "val": va_trans, "test": te_trans}
    raw_frames = {"train": tr_feat, "val": va_feat, "test": te_feat}
    datasets: dict[str, SparkovSequenceDataset] = {}
    split_stats: dict[str, Any] = {}

    for name, trans in splits_trans.items():
        windows = build_customer_windows(
            trans,
            sequence_length=seq_len,
            stride=stride,
            min_sequence_length=min_seq_len,
            pad_short_sequences=pad_short,
        )
        ds = SparkovSequenceDataset(windows)
        datasets[name] = ds
        split_stats[name] = _summarize_split(raw_frames[name], windows)

    metadata: dict[str, Any] = {
        "dataset_name": str(data_cfg.get("dataset_name", "sparkov")),
        "temporal_split": True,
        "scaler": preprocessor.scaler_type,
        "sequence_length": seq_len,
        "stride": stride,
        "min_sequence_length": min_seq_len,
        "pad_short_sequences": pad_short,
        "num_workers": resolve_num_workers(config.get("training", {}).get("num_workers", 0)),
        "continuous_cols": list(preprocessor.continuous_cols),
        "categorical_cols": list(preprocessor.categorical_cols),
        "vocab_sizes": {col: len(vocab) for col, vocab in preprocessor.vocabularies.items()},
        "typology_mapping": ID_TO_TYPOLOGY,
        "sample_mode": bool(data_cfg.get("sample_mode", False))
        if sample_mode is None
        else bool(sample_mode),
        "splits": split_stats,
    }

    if save:
        processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
        save_processed_artifacts(processed_dir, datasets, preprocessor, metadata)

    return datasets, preprocessor, metadata


def _summarize_split(raw_df: Any, windows: dict[str, Any]) -> dict[str, Any]:
    """Compute concise summary statistics for a processed split."""
    n_windows = int(windows["window_label"].shape[0])
    win_fraud_rate = float(np.mean(windows["window_label"])) if n_windows > 0 else 0.0
    typology_counts = {
        ID_TO_TYPOLOGY[int(k)]: int(v)
        for k, v in zip(*np.unique(windows["window_typology"], return_counts=True))
    } if n_windows > 0 else {}

    return {
        "num_transactions": int(len(raw_df)),
        "num_cards": int(raw_df["cc_num"].nunique()),
        "transaction_fraud_rate": float(raw_df["is_fraud"].mean()) if len(raw_df) > 0 else 0.0,
        "min_unix_time": int(raw_df["unix_time"].min()) if len(raw_df) > 0 else None,
        "max_unix_time": int(raw_df["unix_time"].max()) if len(raw_df) > 0 else None,
        "num_windows": n_windows,
        "window_any_fraud_rate": win_fraud_rate,
        "window_typology_counts": typology_counts,
        "gender_counts": _value_counts_dict(windows["subgroups"].get("gender", [])),
    }


def _value_counts_dict(values: Any) -> dict[str, int]:
    arr = np.asarray(values, dtype=object)
    if arr.size == 0:
        return {}
    keys, counts = np.unique(arr, return_counts=True)
    return {str(k): int(c) for k, c in zip(keys, counts)}
