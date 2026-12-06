"""Sparkov data loading, chronological splitting, causal feature engineering, and train-only fitting."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

UNK_TOKEN = "<UNK>"
UNK_INDEX = 0

TYPOLOGY_TO_ID: dict[str, int] = {
    "legit": 0,
    "velocity_burst": 1,
    "amount_spike": 2,
    "geo_anomaly": 3,
    "other_fraud": 4,
}
ID_TO_TYPOLOGY: dict[int, str] = {v: k for k, v in TYPOLOGY_TO_ID.items()}

CONTINUOUS_FEATURE_COLS: list[str] = [
    "log_amt",
    "log_dt",
    "tx_count_1h_log",
    "tx_count_24h_log",
    "amt_sum_1h_log",
    "amt_sum_24h_log",
    "amt_ratio_log",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "log_city_pop",
    "log_dist_km",
    "lat",
    "long",
    "merch_lat",
    "merch_long",
    "age",
]

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "trans_date_trans_time",
    "cc_num",
    "merchant",
    "category",
    "amt",
    "gender",
    "state",
    "zip",
    "lat",
    "long",
    "city_pop",
    "job",
    "dob",
    "trans_num",
    "unix_time",
    "merch_lat",
    "merch_long",
    "is_fraud",
)


@dataclass
class SparkovPreprocessor:
    """Train-only fitted preprocessor for Sparkov transaction streams."""

    scaler_type: str = "robust"
    categorical_cols: list[str] = field(
        default_factory=lambda: ["category", "merchant", "state", "job"]
    )
    continuous_cols: list[str] = field(default_factory=lambda: list(CONTINUOUS_FEATURE_COLS))
    velocity_windows_seconds: tuple[int, int] = (3600, 86400)
    scaler: RobustScaler | StandardScaler | None = None
    vocabularies: dict[str, dict[str, int]] = field(default_factory=dict)
    city_pop_edges: tuple[float, float] = (0.0, 0.0)
    velocity_edges: tuple[float, float] = (0.0, 0.0)
    typology_thresholds: dict[str, float] = field(default_factory=dict)
    continuous_fill_values: np.ndarray | None = None
    fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> "SparkovPreprocessor":
        """Fit scalers, categorical vocabularies, and audit/typology thresholds on train split only."""
        if train_df.empty:
            raise ValueError("Cannot fit SparkovPreprocessor on an empty training DataFrame.")

        # 1. Fit categorical vocabularies strictly on training data (0 reserved for <UNK>).
        self.vocabularies = {}
        for col in self.categorical_cols:
            values = train_df[col].fillna(UNK_TOKEN).astype(str)
            unique_vals = sorted(v for v in values.unique() if v != UNK_TOKEN)
            vocab = {UNK_TOKEN: UNK_INDEX}
            for idx, val in enumerate(unique_vals, start=1):
                vocab[val] = idx
            self.vocabularies[col] = vocab

        # 2. Fit train-only quantile edges for fairness subgroup tiers.
        pop_vals = train_df["city_pop"].astype(float).to_numpy()
        self.city_pop_edges = (
            float(np.quantile(pop_vals, 1.0 / 3.0)),
            float(np.quantile(pop_vals, 2.0 / 3.0)),
        )

        vel_vals = train_df["tx_count_24h"].astype(float).to_numpy()
        v_q1 = float(np.quantile(vel_vals, 1.0 / 3.0))
        v_q2 = float(np.quantile(vel_vals, 2.0 / 3.0))
        if v_q2 <= v_q1:
            v_q1 = max(1.0, float(np.mean(vel_vals)))
            v_q2 = max(v_q1 + 1.0, float(np.quantile(vel_vals, 0.90)))
        self.velocity_edges = (v_q1, v_q2)

        # 3. Fit train-only thresholds for fraud typology proxies.
        self.typology_thresholds = {
            "velocity_24h": max(3.0, float(np.quantile(train_df["tx_count_24h"], 0.95))),
            "velocity_1h": max(2.0, float(np.quantile(train_df["tx_count_1h"], 0.95))),
            "amt_ratio": max(2.0, float(np.quantile(train_df["amt_ratio_to_hist"], 0.95))),
            "dist_km": max(50.0, float(np.quantile(train_df["cust_merch_dist_km"], 0.95))),
        }

        # 4. Fit continuous scaler strictly on training split.
        cont_matrix = train_df[self.continuous_cols].to_numpy(dtype=np.float64)
        self.continuous_fill_values = np.nanmedian(cont_matrix, axis=0)
        self.continuous_fill_values = np.where(
            np.isfinite(self.continuous_fill_values), self.continuous_fill_values, 0.0
        )
        cont_matrix = _impute_matrix(cont_matrix, self.continuous_fill_values)

        if self.scaler_type == "robust":
            self.scaler = RobustScaler()
        elif self.scaler_type == "standard":
            self.scaler = StandardScaler()
        else:
            raise ValueError(f"Unsupported scaler '{self.scaler_type}'; use 'robust' or 'standard'.")

        self.scaler.fit(cont_matrix)
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> dict[str, Any]:
        """Transform a feature-engineered split using train-fitted statistics."""
        if not self.fitted or self.scaler is None or self.continuous_fill_values is None:
            raise RuntimeError("SparkovPreprocessor must be fitted on training data before transform().")

        cont_raw = df[self.continuous_cols].to_numpy(dtype=np.float64)
        cont_clean = _impute_matrix(cont_raw, self.continuous_fill_values)
        continuous = self.scaler.transform(cont_clean).astype(np.float32)

        cat_arrays = []
        for col in self.categorical_cols:
            vocab = self.vocabularies[col]
            col_vals = df[col].fillna(UNK_TOKEN).astype(str)
            encoded = col_vals.map(lambda val: vocab.get(val, UNK_INDEX)).to_numpy(dtype=np.int64)
            cat_arrays.append(encoded)
        categorical = np.stack(cat_arrays, axis=1) if cat_arrays else np.zeros((len(df), 0), dtype=np.int64)

        subgroups = derive_subgroups(df, self.city_pop_edges, self.velocity_edges)
        typology_ids = derive_fraud_typologies(df, self.typology_thresholds)

        return {
            "continuous": continuous,
            "categorical": categorical,
            "labels": df["is_fraud"].to_numpy(dtype=np.int64),
            "typology_ids": typology_ids,
            "timestamps": df["unix_time"].to_numpy(dtype=np.int64),
            "cc_num": df["cc_num"].to_numpy(dtype=np.int64),
            "subgroups": subgroups,
        }

    def fit_transform(self, train_df: pd.DataFrame) -> dict[str, Any]:
        """Fit on train_df and return transformed arrays."""
        return self.fit(train_df).transform(train_df)


def _impute_matrix(matrix: np.ndarray, fill_values: np.ndarray) -> np.ndarray:
    """Replace non-finite entries column-wise with train-derived medians."""
    out = matrix.copy()
    bad_mask = ~np.isfinite(out)
    if np.any(bad_mask):
        row_idx, col_idx = np.where(bad_mask)
        out[row_idx, col_idx] = fill_values[col_idx]
    return out


def haversine_km(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Vectorized Haversine distance in kilometers."""
    earth_radius_km = 6371.0
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return earth_radius_km * c


def load_sparkov_raw(
    config: dict[str, Any],
    sample_mode: bool | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw Sparkov train and test CSV files with optional smoke-test subsetting."""
    data_cfg = config.get("data", {})
    raw_dir = Path(data_cfg.get("raw_dir", "data/raw"))
    train_path = raw_dir / data_cfg.get("train_file", "fraudTrain.csv")
    test_path = raw_dir / data_cfg.get("test_file", "fraudTest.csv")

    if not train_path.exists():
        raise FileNotFoundError(f"Sparkov train CSV not found: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Sparkov test CSV not found: {test_path}")

    use_sample = bool(data_cfg.get("sample_mode", False)) if sample_mode is None else bool(sample_mode)
    max_cards = data_cfg.get("sample_cards", 50) if use_sample else data_cfg.get("max_cards")
    max_train_rows = (
        data_cfg.get("sample_train_rows", 50000) if use_sample else data_cfg.get("max_train_rows")
    )
    max_test_rows = (
        data_cfg.get("sample_test_rows", 20000) if use_sample else data_cfg.get("max_test_rows")
    )

    # Read raw CSVs; drop unnamed index column if present.
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    for frame in (train_df, test_df):
        unnamed = [c for c in frame.columns if c.startswith("Unnamed:")]
        if unnamed:
            frame.drop(columns=unnamed, inplace=True)

    validate_raw_columns(train_df, "train")
    validate_raw_columns(test_df, "test")

    if max_cards is not None:
        max_cards = int(max_cards)
        selected_cards = _select_representative_cards(train_df, max_cards=max_cards)
        train_df = train_df[train_df["cc_num"].isin(selected_cards)].copy()
        test_subset = test_df[test_df["cc_num"].isin(selected_cards)].copy()
        if not test_subset.empty:
            test_df = test_subset

    if max_train_rows is not None and len(train_df) > int(max_train_rows):
        train_df = train_df.sort_values(["unix_time", "trans_num"], kind="mergesort").iloc[
            : int(max_train_rows)
        ].copy()

    if max_test_rows is not None and len(test_df) > int(max_test_rows):
        test_df = test_df.sort_values(["unix_time", "trans_num"], kind="mergesort").iloc[
            : int(max_test_rows)
        ].copy()

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def validate_raw_columns(df: pd.DataFrame, split_name: str) -> None:
    """Verify all required Sparkov columns are present."""
    missing = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {split_name} DataFrame: {missing}")


def _select_representative_cards(train_df: pd.DataFrame, max_cards: int) -> set[int]:
    """Deterministically pick cards containing both fraud and non-fraud histories for subsetting."""
    fraud_cards = sorted(train_df.loc[train_df["is_fraud"] == 1, "cc_num"].unique().tolist())
    all_cards = sorted(train_df["cc_num"].unique().tolist())
    n_fraud = min(len(fraud_cards), max(1, max_cards // 2))
    selected: list[int] = fraud_cards[:n_fraud]
    selected_set = set(selected)
    for card in all_cards:
        if len(selected) >= max_cards:
            break
        if card not in selected_set:
            selected.append(card)
            selected_set.add(card)
    return selected_set


def split_chronologically(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    temporal_split: bool = True,
    timestamp_col: str = "unix_time",
    trans_id_col: str = "trans_num",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Enforce strict chronological train / val / test separation.

    `train_raw` (`fraudTrain.csv`) is partitioned chronologically into `train` and `val`
    using the normalized `train_ratio / (train_ratio + val_ratio)` cutoff, while
    `test_raw` (`fraudTest.csv`) is validated to occur strictly after `val`.
    """
    if not temporal_split:
        raise ValueError("temporal_split must be true to prevent future data leakage.")
    if train_ratio <= 0 or val_ratio <= 0:
        raise ValueError("train_ratio and val_ratio must both be positive.")

    train_sorted = train_raw.sort_values([timestamp_col, trans_id_col], kind="mergesort").reset_index(
        drop=True
    )
    test_sorted = test_raw.sort_values([timestamp_col, trans_id_col], kind="mergesort").reset_index(
        drop=True
    )

    if len(train_sorted) < 2:
        raise ValueError("Training source must contain at least 2 rows to form train and val splits.")
    if test_sorted.empty:
        raise ValueError("Test source cannot be empty.")

    rel_train = train_ratio / (train_ratio + val_ratio)
    split_idx = int(np.floor(len(train_sorted) * rel_train))
    split_idx = max(1, min(split_idx, len(train_sorted) - 1))

    # Avoid splitting identical timestamps across train and val boundaries.
    boundary_ts = int(train_sorted.loc[split_idx, timestamp_col])
    if int(train_sorted.loc[split_idx - 1, timestamp_col]) == boundary_ts:
        earlier = np.flatnonzero(train_sorted[timestamp_col].to_numpy() < boundary_ts)
        if len(earlier) > 0:
            split_idx = int(earlier[-1]) + 1
        else:
            later = np.flatnonzero(train_sorted[timestamp_col].to_numpy() > boundary_ts)
            if len(later) > 0:
                split_idx = int(later[0])

    tr_df = train_sorted.iloc[:split_idx].copy()
    va_df = train_sorted.iloc[split_idx:].copy()
    te_df = test_sorted.copy()

    max_tr = int(tr_df[timestamp_col].max())
    min_va = int(va_df[timestamp_col].min())
    max_va = int(va_df[timestamp_col].max())
    min_te = int(te_df[timestamp_col].min())

    if max_tr > min_va:
        raise ValueError(
            f"Temporal leakage detected between train (max={max_tr}) and val (min={min_va})."
        )
    if max_va >= min_te:
        raise ValueError(
            f"Temporal overlap detected between val (max={max_va}) and test (min={min_te})."
        )

    tr_df["_split"] = "train"
    va_df["_split"] = "val"
    te_df["_split"] = "test"
    return tr_df, va_df, te_df


def engineer_causal_features(
    train_split: pd.DataFrame,
    val_split: pd.DataFrame,
    test_split: pd.DataFrame,
    velocity_windows_seconds: tuple[int, int] = (3600, 86400),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute strictly causal per-customer features across chronologically ordered splits.

    Combined rows are sorted by `(cc_num, unix_time, trans_num)`. Every sequence feature
    at transaction `i` depends solely on transactions `j <= i` (`t_j <= t_i`) for the
    same customer, so future validation/test rows never influence earlier training rows.
    """
    combined = pd.concat([train_split, val_split, test_split], ignore_index=True)
    combined["cc_num"] = combined["cc_num"].astype(np.int64)
    combined["unix_time"] = combined["unix_time"].astype(np.int64)
    combined["is_fraud"] = combined["is_fraud"].astype(np.int64)

    combined = combined.sort_values(
        ["cc_num", "unix_time", "trans_num"], kind="mergesort"
    ).reset_index(drop=True)

    # Inter-arrival time (dt_seconds) strictly within each customer.
    dt_seconds = combined.groupby("cc_num", sort=False)["unix_time"].diff().fillna(0.0).to_numpy(
        dtype=np.float64
    )
    dt_seconds = np.clip(dt_seconds, 0.0, None)
    combined["dt_seconds"] = dt_seconds
    combined["log_dt"] = np.log1p(dt_seconds)

    amt = np.clip(combined["amt"].astype(np.float64).to_numpy(), 0.0, None)
    combined["log_amt"] = np.log1p(amt)

    # Cyclical calendar features from trans_date_trans_time (or unix_time fallback).
    dt_parsed = pd.to_datetime(combined["trans_date_trans_time"], errors="coerce")
    if dt_parsed.isna().any():
        fallback = pd.to_datetime(combined["unix_time"], unit="s", utc=True).dt.tz_localize(None)
        dt_parsed = dt_parsed.fillna(fallback)
    hour_frac = dt_parsed.dt.hour.to_numpy(dtype=np.float64) + dt_parsed.dt.minute.to_numpy(
        dtype=np.float64
    ) / 60.0
    dow = dt_parsed.dt.dayofweek.to_numpy(dtype=np.float64)
    combined["hour_sin"] = np.sin(2.0 * np.pi * hour_frac / 24.0)
    combined["hour_cos"] = np.cos(2.0 * np.pi * hour_frac / 24.0)
    combined["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    combined["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    # Age derived from dob at transaction date.
    dob_parsed = pd.to_datetime(combined["dob"], errors="coerce")
    age_years = (dt_parsed - dob_parsed).dt.days.to_numpy(dtype=np.float64) / 365.25
    age_years = np.where(np.isfinite(age_years), np.clip(age_years, 0.0, 120.0), np.nan)
    combined["age"] = age_years

    # Geographic and population features.
    dist_km = haversine_km(
        combined["lat"].to_numpy(dtype=np.float64),
        combined["long"].to_numpy(dtype=np.float64),
        combined["merch_lat"].to_numpy(dtype=np.float64),
        combined["merch_long"].to_numpy(dtype=np.float64),
    )
    combined["cust_merch_dist_km"] = dist_km
    combined["log_dist_km"] = np.log1p(np.clip(dist_km, 0.0, None))
    combined["log_city_pop"] = np.log1p(
        np.clip(combined["city_pop"].to_numpy(dtype=np.float64), 0.0, None)
    )

    # Causal rolling velocity & burst statistics per customer.
    w_short, w_long = int(velocity_windows_seconds[0]), int(velocity_windows_seconds[1])
    tx_count_short, amt_sum_short, tx_count_long, amt_sum_long, amt_ratio = (
        _compute_causal_customer_velocity(
            cc_nums=combined["cc_num"].to_numpy(dtype=np.int64),
            timestamps=combined["unix_time"].to_numpy(dtype=np.int64),
            amounts=amt,
            w_short=w_short,
            w_long=w_long,
        )
    )
    combined["tx_count_1h"] = tx_count_short
    combined["tx_count_24h"] = tx_count_long
    combined["tx_count_1h_log"] = np.log1p(tx_count_short)
    combined["tx_count_24h_log"] = np.log1p(tx_count_long)
    combined["amt_sum_1h_log"] = np.log1p(amt_sum_short)
    combined["amt_sum_24h_log"] = np.log1p(amt_sum_long)
    combined["amt_ratio_to_hist"] = amt_ratio
    combined["amt_ratio_log"] = np.log1p(np.clip(amt_ratio, 0.0, 100.0))

    out_train = (
        combined[combined["_split"] == "train"]
        .drop(columns=["_split"])
        .sort_values(["cc_num", "unix_time", "trans_num"], kind="mergesort")
        .reset_index(drop=True)
    )
    out_val = (
        combined[combined["_split"] == "val"]
        .drop(columns=["_split"])
        .sort_values(["cc_num", "unix_time", "trans_num"], kind="mergesort")
        .reset_index(drop=True)
    )
    out_test = (
        combined[combined["_split"] == "test"]
        .drop(columns=["_split"])
        .sort_values(["cc_num", "unix_time", "trans_num"], kind="mergesort")
        .reset_index(drop=True)
    )
    return out_train, out_val, out_test


def _compute_causal_customer_velocity(
    cc_nums: np.ndarray,
    timestamps: np.ndarray,
    amounts: np.ndarray,
    w_short: int,
    w_long: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal prior transaction counts, sums, and spend ratio per card."""
    n = len(cc_nums)
    count_s = np.zeros(n, dtype=np.float64)
    sum_s = np.zeros(n, dtype=np.float64)
    count_l = np.zeros(n, dtype=np.float64)
    sum_l = np.zeros(n, dtype=np.float64)
    amt_ratio = np.ones(n, dtype=np.float64)

    if n == 0:
        return count_s, sum_s, count_l, sum_l, amt_ratio

    boundaries = np.flatnonzero(np.diff(cc_nums) != 0) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))

    for start, end in zip(starts, ends):
        ts = timestamps[start:end]
        amts = amounts[start:end]
        m = end - start
        prefix = np.zeros(m + 1, dtype=np.float64)
        np.cumsum(amts, out=prefix[1:])

        left_s = 0
        left_l = 0
        for i in range(m):
            t_now = ts[i]
            cutoff_s = t_now - w_short
            cutoff_l = t_now - w_long
            while left_s < i and ts[left_s] < cutoff_s:
                left_s += 1
            while left_l < i and ts[left_l] < cutoff_l:
                left_l += 1

            idx = start + i
            count_s[idx] = float(i - left_s)
            sum_s[idx] = prefix[i] - prefix[left_s]
            count_l[idx] = float(i - left_l)
            sum_l[idx] = prefix[i] - prefix[left_l]
            if i > 0:
                prior_mean = prefix[i] / float(i)
                amt_ratio[idx] = amts[i] / (prior_mean + 1.0)
            else:
                amt_ratio[idx] = 1.0

    return count_s, sum_s, count_l, sum_l, amt_ratio


def derive_subgroups(
    df: pd.DataFrame,
    city_pop_edges: tuple[float, float],
    velocity_edges: tuple[float, float],
) -> dict[str, np.ndarray]:
    """Extract subgroup attributes for fairness and false-discovery-rate auditing."""
    gender = df["gender"].fillna("UNK").astype(str).to_numpy()

    ages = df["age"].to_numpy(dtype=np.float64)
    age_group = np.full(len(df), "unknown", dtype=object)
    valid_age = np.isfinite(ages)
    age_group[valid_age & (ages < 25.0)] = "<25"
    age_group[valid_age & (ages >= 25.0) & (ages < 45.0)] = "25-44"
    age_group[valid_age & (ages >= 45.0) & (ages < 65.0)] = "45-64"
    age_group[valid_age & (ages >= 65.0)] = "65+"

    zip_prefix = (
        df["zip"]
        .fillna("0")
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
        .str[:3]
        .to_numpy(dtype=object)
    )
    state = df["state"].fillna("UNK").astype(str).to_numpy(dtype=object)

    pop = df["city_pop"].to_numpy(dtype=np.float64)
    p1, p2 = city_pop_edges
    city_pop_tier = np.where(pop <= p1, "rural", np.where(pop <= p2, "suburban", "urban"))

    vel = df["tx_count_24h"].to_numpy(dtype=np.float64)
    v1, v2 = velocity_edges
    velocity_tier = np.where(vel <= v1, "low", np.where(vel <= v2, "medium", "high"))

    return {
        "gender": gender.astype(object),
        "age_group": age_group,
        "zip_prefix": zip_prefix,
        "state": state,
        "city_pop_tier": city_pop_tier.astype(object),
        "velocity_tier": velocity_tier.astype(object),
    }


def derive_fraud_typologies(
    df: pd.DataFrame,
    thresholds: dict[str, float],
) -> np.ndarray:
    """Assign fraud typology proxy IDs using train-derived thresholds."""
    labels = df["is_fraud"].to_numpy(dtype=np.int64)
    typology = np.full(len(df), TYPOLOGY_TO_ID["legit"], dtype=np.int64)
    fraud_mask = labels == 1
    if not np.any(fraud_mask):
        return typology

    vel_burst = (df["tx_count_24h"].to_numpy(dtype=np.float64) >= thresholds["velocity_24h"]) | (
        df["tx_count_1h"].to_numpy(dtype=np.float64) >= thresholds["velocity_1h"]
    )
    amt_spike = df["amt_ratio_to_hist"].to_numpy(dtype=np.float64) >= thresholds["amt_ratio"]
    geo_anom = df["cust_merch_dist_km"].to_numpy(dtype=np.float64) >= thresholds["dist_km"]

    typology[fraud_mask] = TYPOLOGY_TO_ID["other_fraud"]
    typology[fraud_mask & geo_anom] = TYPOLOGY_TO_ID["geo_anomaly"]
    typology[fraud_mask & amt_spike] = TYPOLOGY_TO_ID["amount_spike"]
    typology[fraud_mask & vel_burst] = TYPOLOGY_TO_ID["velocity_burst"]
    return typology
