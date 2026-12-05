"""VNAT loading, labeling, flow-prefix extraction and capture-level splitting.

Raw representation used everywhere (so attacks act in *physical* units):
    dirs  : (M, L) float  +1 = packet sent by the flow initiator (attacker side), -1 = other side, 0 = pad
    sizes : (M, L) float  packet size in bytes (0 for pad)
    iats  : (M, L) float  inter-arrival time in ms (iat[0] = 0)
    mask  : (M, L) float  1 for real packets
with L = max prefix length needed by any model (N' of the heavy model).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

MTU = 1500.0

# VNAT file-name keyword -> category (from the dataset page / paper).
CATEGORY_KEYWORDS = [
    ("streaming", ["netflix", "youtube", "vimeo"]),
    ("voip", ["voip", "zoiper"]),
    ("chat", ["skype", "chat"]),
    ("c2", ["ssh", "rdp"]),
    ("file_transfer", ["sftp", "rsync", "scp"]),
]
CLASSES = [c for c, _ in CATEGORY_KEYWORDS]


def label_from_filename(name: str) -> str | None:
    n = str(name).lower()
    for cat, kws in CATEGORY_KEYWORDS:
        if any(k in n for k in kws):
            return cat
    return None


def _find_col(df: pd.DataFrame, *keys: str) -> str:
    for c in df.columns:
        lc = str(c).lower()
        if all(k in lc for k in keys):
            return c
    raise KeyError(f"No column containing {keys}; columns are: {list(df.columns)}")


def load_vnat_dataframe(path: str) -> pd.DataFrame:
    """Return DataFrame with columns: file, label, ts (array, seconds), sizes (array), dirs (array)."""
    df = pd.read_hdf(path)
    print(f"[data] loaded {len(df)} rows, columns = {list(df.columns)}")
    c_ts = _find_col(df, "time")
    c_sz = _find_col(df, "size")
    c_dir = _find_col(df, "dir")
    c_file = _find_col(df, "file")
    out = pd.DataFrame({
        "file": df[c_file].astype(str).values,
        "ts": df[c_ts].values,
        "sizes": df[c_sz].values,
        "dirs": df[c_dir].values,
    })
    out["label"] = out["file"].map(label_from_filename)
    unl = out["label"].isna().sum()
    if unl:
        print(f"[data] dropping {unl} rows with unrecognized file names, e.g. "
              f"{out.loc[out.label.isna(), 'file'].unique()[:5]}")
    out = out.dropna(subset=["label"]).reset_index(drop=True)
    out["vpn"] = out["file"].str.lower().str.contains(r"(^|[_/\\])vpn_", regex=True) & \
        ~out["file"].str.lower().str.contains("nonvpn")
    return out


def _normalize_ts_to_ms(ts: np.ndarray) -> np.ndarray:
    ts = np.asarray(ts, dtype=np.float64)
    if len(ts) < 2:
        return np.zeros_like(ts)
    iat = np.diff(ts)
    med = np.median(iat[iat > 0]) if np.any(iat > 0) else 0.0
    # Heuristic unit detection: epoch seconds have sub-second iats; ns/us timestamps are huge.
    if ts[0] > 1e17:      # nanoseconds
        scale = 1e-6
    elif ts[0] > 1e14:    # microseconds
        scale = 1e-3
    elif ts[0] > 1e11:    # milliseconds
        scale = 1.0
    else:                 # seconds
        scale = 1e3
    del med
    return np.concatenate([[0.0], np.clip(iat, 0, None) * scale])


def build_prefixes(df: pd.DataFrame, L: int, min_packets: int = 3):
    """Convert per-connection arrays into fixed-length prefix tensors (numpy)."""
    keep, D, S, T, Mk = [], [], [], [], []
    for i, r in enumerate(df.itertuples(index=False)):
        sizes = np.asarray(r.sizes, dtype=np.float64)
        if len(sizes) < min_packets:
            continue
        dirs_raw = np.asarray(r.dirs)
        # Direction relative to the first packet: +1 = initiator (client) side.
        d = np.where(dirs_raw == dirs_raw[0], 1.0, -1.0)
        iat = _normalize_ts_to_ms(r.ts)
        n = min(L, len(sizes))
        dd = np.zeros(L); ss = np.zeros(L); tt = np.zeros(L); mm = np.zeros(L)
        dd[:n] = d[:n]; ss[:n] = np.clip(sizes[:n], 0, MTU); tt[:n] = iat[:n]; mm[:n] = 1
        D.append(dd); S.append(ss); T.append(tt); Mk.append(mm); keep.append(i)
    sub = df.iloc[keep].reset_index(drop=True)
    y = sub["label"].map({c: k for k, c in enumerate(CLASSES)}).values.astype(np.int64)
    vpn = sub["vpn"].values if "vpn" in sub.columns else np.zeros(len(sub), bool)
    return dict(dirs=np.stack(D).astype(np.float32), sizes=np.stack(S).astype(np.float32),
                iats=np.stack(T).astype(np.float32), mask=np.stack(Mk).astype(np.float32),
                y=y, file=sub["file"].values, vpn=vpn)


def capture_level_split(files: np.ndarray, y: np.ndarray, fracs=(0.7, 0.15, 0.15), seed: int = 0):
    """Assign whole capture files to train/val/test, stratified by class.

    Every class with >= 3 files gets at least one file in each split.
    Returns an array of split ids (0 train, 1 val, 2 test) per flow.
    """
    rng = np.random.default_rng(seed)
    split_of_file = {}
    for k in np.unique(y):
        fk = np.unique(files[y == k])
        rng.shuffle(fk)
        n = len(fk)
        if n >= 3:
            n_val = max(1, int(round(fracs[1] * n)))
            n_test = max(1, int(round(fracs[2] * n)))
            n_tr = n - n_val - n_test
            if n_tr < 1:
                n_tr, n_val, n_test = 1, 1, n - 2
        else:
            n_tr, n_val, n_test = n, 0, 0
        for j, f in enumerate(fk):
            split_of_file[f] = 0 if j < n_tr else (1 if j < n_tr + n_val else 2)
    return np.array([split_of_file[f] for f in files])


@dataclass
class Normalizer:
    """Feature map applied *inside* the models so gradients flow to raw bytes / ms."""
    log_iat_mean: float
    log_iat_std: float

    @staticmethod
    def fit(iats: np.ndarray, mask: np.ndarray) -> "Normalizer":
        v = np.log1p(iats[mask > 0])
        return Normalizer(float(v.mean()), float(v.std() + 1e-6))


def synthetic_vnat(n_files_per_class: int = 8, flows_per_file: int = 120, seed: int = 0) -> pd.DataFrame:
    """VNAT-shaped synthetic data, ONLY for smoke-testing the pipeline."""
    rng = np.random.default_rng(seed)
    proto = {  # (client size mean, server size mean, iat scale ms, length range)
        "streaming": (120, 1350, 2.0, (40, 200)),
        "voip": (180, 180, 20.0, (40, 200)),
        "chat": (250, 300, 400.0, (5, 40)),
        "c2": (110, 400, 60.0, (10, 120)),
        "file_transfer": (90, 1400, 0.5, (40, 200)),
    }
    fname = {"streaming": "youtube", "voip": "voip", "chat": "skype-chat", "c2": "ssh", "file_transfer": "sftp"}
    rows = []
    for cat, (cs, ss, sc, (lo, hi)) in proto.items():
        for f in range(n_files_per_class):
            vpn = f % 2 == 0
            file = f"{'vpn' if vpn else 'nonvpn'}_{fname[cat]}_capture{f}.pcap"
            for _ in range(flows_per_file):
                n = int(rng.integers(lo, hi))
                d = np.full(n, 2); d[rng.random(n) < 0.5] = 1; d[0] = 1
                base = np.where(d == 1, cs, ss) * rng.lognormal(0, 0.45, n)
                if vpn:
                    base = base + 60
                s = np.clip(base, 40, MTU)
                gaps = rng.exponential(sc, n); gaps[0] = 0
                ts = np.cumsum(gaps) * 1e-3  # seconds
                rows.append(dict(file=file, label=cat, ts=ts, sizes=s, dirs=d))
    return pd.DataFrame(rows)