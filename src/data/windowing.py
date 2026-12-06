"""Per-customer chronological sequence windowing for Sparkov transaction streams."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.data.preprocessing import TYPOLOGY_TO_ID


def build_customer_windows(
    transformed: dict[str, Any],
    sequence_length: int = 32,
    stride: int = 8,
    min_sequence_length: int = 2,
    pad_short_sequences: bool = True,
) -> dict[str, Any]:
    """Construct fixed-length chronological windows strictly within each customer (`cc_num`).

    Args:
        transformed: Output dictionary from `SparkovPreprocessor.transform`, sorted by
            `(cc_num, unix_time, trans_num)`.
        sequence_length: Fixed number of transactions per window (`L`).
        stride: Sliding step size across a customer's history.
        min_sequence_length: Minimum valid transactions required to emit a window.
        pad_short_sequences: Whether to right-pad histories shorter than `sequence_length`.

    Returns:
        Dictionary of windowed numpy arrays and subgroup audit metadata.
    """
    if sequence_length < 1:
        raise ValueError(f"sequence_length must be >= 1, got {sequence_length}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if min_sequence_length < 1:
        raise ValueError(f"min_sequence_length must be >= 1, got {min_sequence_length}")

    continuous = transformed["continuous"]
    categorical = transformed["categorical"]
    labels = transformed["labels"]
    typology_ids = transformed["typology_ids"]
    timestamps = transformed["timestamps"]
    cc_nums = transformed["cc_num"]
    subgroups = transformed["subgroups"]

    n_rows = len(cc_nums)
    d_cont = continuous.shape[1]
    d_cat = categorical.shape[1]

    if n_rows == 0:
        return _empty_windows(sequence_length, d_cont, d_cat, list(subgroups.keys()))

    # Verify rows are grouped by cc_num and non-decreasing in timestamp within each customer.
    boundaries = np.flatnonzero(np.diff(cc_nums) != 0) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n_rows]))

    seen_cards: set[int] = set()
    win_cont: list[np.ndarray] = []
    win_cat: list[np.ndarray] = []
    win_mask: list[np.ndarray] = []
    win_step_labels: list[np.ndarray] = []
    win_step_typologies: list[np.ndarray] = []
    win_timestamps: list[np.ndarray] = []
    win_label: list[int] = []
    win_last_label: list[int] = []
    win_typology: list[int] = []
    win_cc_num: list[int] = []
    win_subgroups: dict[str, list[str]] = {key: [] for key in subgroups}

    for start, end in zip(starts, ends):
        card_id = int(cc_nums[start])
        if card_id in seen_cards:
            raise ValueError(
                f"Customer {card_id} appears in non-contiguous blocks; input must be sorted by (cc_num, unix_time)."
            )
        seen_cards.add(card_id)

        card_ts = timestamps[start:end]
        if len(card_ts) > 1 and np.any(np.diff(card_ts) < 0):
            raise ValueError(f"Timestamps for customer {card_id} are not chronologically sorted.")

        n_tx = end - start
        if n_tx < min_sequence_length:
            continue

        slice_ranges: list[tuple[int, int]] = []
        if n_tx < sequence_length:
            if pad_short_sequences:
                slice_ranges.append((start, end))
        else:
            last_pos = -1
            for offset in range(0, n_tx - sequence_length + 1, stride):
                slice_ranges.append((start + offset, start + offset + sequence_length))
                last_pos = offset
            tail_offset = n_tx - sequence_length
            if last_pos != tail_offset:
                slice_ranges.append((start + tail_offset, end))

        for s_idx, e_idx in slice_ranges:
            valid_len = e_idx - s_idx

            c_buf = np.zeros((sequence_length, d_cont), dtype=np.float32)
            k_buf = np.zeros((sequence_length, d_cat), dtype=np.int64)
            m_buf = np.zeros((sequence_length,), dtype=np.float32)
            y_buf = np.zeros((sequence_length,), dtype=np.int64)
            t_buf = np.zeros((sequence_length,), dtype=np.int64)
            ts_buf = np.zeros((sequence_length,), dtype=np.int64)

            c_buf[:valid_len] = continuous[s_idx:e_idx]
            if d_cat > 0:
                k_buf[:valid_len] = categorical[s_idx:e_idx]
            m_buf[:valid_len] = 1.0
            y_buf[:valid_len] = labels[s_idx:e_idx]
            t_buf[:valid_len] = typology_ids[s_idx:e_idx]
            ts_buf[:valid_len] = timestamps[s_idx:e_idx]

            valid_y = y_buf[:valid_len]
            valid_t = t_buf[:valid_len]
            any_fraud = int(np.any(valid_y == 1))
            last_fraud = int(valid_y[-1])
            if any_fraud == 0:
                w_typology = TYPOLOGY_TO_ID["legit"]
            else:
                fraud_typos = valid_t[valid_y == 1]
                non_legit = fraud_typos[fraud_typos != TYPOLOGY_TO_ID["legit"]]
                w_typology = int(non_legit[0]) if len(non_legit) > 0 else TYPOLOGY_TO_ID["other_fraud"]

            win_cont.append(c_buf)
            win_cat.append(k_buf)
            win_mask.append(m_buf)
            win_step_labels.append(y_buf)
            win_step_typologies.append(t_buf)
            win_timestamps.append(ts_buf)
            win_label.append(any_fraud)
            win_last_label.append(last_fraud)
            win_typology.append(w_typology)
            win_cc_num.append(card_id)

            anchor_idx = e_idx - 1
            for key, arr in subgroups.items():
                win_subgroups[key].append(str(arr[anchor_idx]))

    if not win_cont:
        return _empty_windows(sequence_length, d_cont, d_cat, list(subgroups.keys()))

    return {
        "continuous": np.stack(win_cont, axis=0),
        "categorical": np.stack(win_cat, axis=0),
        "attention_mask": np.stack(win_mask, axis=0),
        "step_labels": np.stack(win_step_labels, axis=0),
        "step_typologies": np.stack(win_step_typologies, axis=0),
        "timestamps": np.stack(win_timestamps, axis=0),
        "window_label": np.asarray(win_label, dtype=np.int64),
        "last_step_label": np.asarray(win_last_label, dtype=np.int64),
        "window_typology": np.asarray(win_typology, dtype=np.int64),
        "cc_num": np.asarray(win_cc_num, dtype=np.int64),
        "subgroups": {key: np.asarray(vals, dtype=object) for key, vals in win_subgroups.items()},
    }


def _empty_windows(
    sequence_length: int,
    d_cont: int,
    d_cat: int,
    subgroup_keys: list[str],
) -> dict[str, Any]:
    """Return structurally valid empty window dictionary."""
    return {
        "continuous": np.zeros((0, sequence_length, d_cont), dtype=np.float32),
        "categorical": np.zeros((0, sequence_length, d_cat), dtype=np.int64),
        "attention_mask": np.zeros((0, sequence_length), dtype=np.float32),
        "step_labels": np.zeros((0, sequence_length), dtype=np.int64),
        "step_typologies": np.zeros((0, sequence_length), dtype=np.int64),
        "timestamps": np.zeros((0, sequence_length), dtype=np.int64),
        "window_label": np.zeros((0,), dtype=np.int64),
        "last_step_label": np.zeros((0,), dtype=np.int64),
        "window_typology": np.zeros((0,), dtype=np.int64),
        "cc_num": np.zeros((0,), dtype=np.int64),
        "subgroups": {key: np.zeros((0,), dtype=object) for key in subgroup_keys},
    }
