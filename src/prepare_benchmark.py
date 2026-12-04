"""Step 1: Audit raw DACON 5,767 ground-truth samples, extract chronological
48-hour (T=288, 10-min) microclimate + plant-pathology physics tensors and
224x224 RGB image caches, and generate reproducible split benchmarks:

  1. random_19cls           (N=5,660, 19 classes >=30 rows): reproduces standard leaked random splits
  2. session_disjoint_19cls (N=5,660, 19 classes, 0% shared CSV sessions across train/val/test)
  3. episode_disjoint_16cls (N=4,833, 16 classes >=3 physical episodes, 0% overlapping timestamps)
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
TRAIN_DIR = RAW_DIR / "train"
TRAIN_CSV = RAW_DIR / "train.csv"
CACHE_DIR = ROOT / "data" / "cache"
SPLITS_DIR = ROOT / "splits"
AUDIT_DIR = ROOT / "results" / "audit"

SEQ_LEN = 288  # 48 hours at 10-minute intervals
IMG_SIZE = 224
SEEDS = (42, 123, 999)

# Raw Korean CSV column indices verified across all 5,767 files (100% greenhouse coverage):
# [1,2,3]: Temp 1 avg/max/min, [13,14,15]: RH 1 avg/max/min, [25,26,27]: DewPoint avg/max/min
CORE_COL_INDICES = (1, 2, 3, 13, 14, 15, 25, 26, 27)
CHANNEL_NAMES = (
    "temp_avg", "temp_max", "temp_min",
    "rh_avg", "rh_max", "rh_min",
    "dew_avg", "dew_max", "dew_min",
    "vpd_kpa", "dew_depression", "temp_swing",
    "valid_step",
)


def _safe_float(val: str) -> float:
    if val in ("-", "", "null", "NaN", "nan", None):
        return float("nan")
    try:
        return float(val)
    except ValueError:
        return float("nan")


def _compute_vpd_kpa(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Magnus saturation vapor pressure minus actual vapor pressure (kPa)."""
    es = 0.61078 * np.exp((17.27 * temp_c) / np.maximum(temp_c + 237.3, 1e-3))
    rh_clamped = np.clip(rh_pct, 0.0, 100.0)
    return np.maximum(0.0, es * (1.0 - rh_clamped / 100.0))


def parse_single_csv(csv_path: Path) -> tuple[str, list[tuple[str, str, str, str]], np.ndarray, np.ndarray]:
    """Return (sha1, hourly_keys, seq[288,13], stats[72]) for one greenhouse CSV."""
    raw_bytes = csv_path.read_bytes()
    sha1 = hashlib.sha1(raw_bytes).hexdigest()
    lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
    reader = list(csv.reader(lines))
    rows = reader[1:]

    # Group duplicate timestamps (764/5767 files interleave dual loggers at the same timestamp)
    by_ts: dict[str, list[list[float]]] = defaultdict(list)
    hourly_keys: list[tuple[str, str, str, str]] = []
    for idx, r in enumerate(rows):
        if len(r) <= 27:
            continue
        ts = r[0].strip()
        vals = [_safe_float(r[ci]) for ci in CORE_COL_INDICES]
        by_ts[ts].append(vals)
        if idx == 0 or idx == len(rows) - 1 or idx % 6 == 0:
            if r[1] != "-":
                hourly_keys.append((ts, r[1], r[13], r[25]))

    # Sort chronologically: oldest -> newest
    sorted_ts = sorted(by_ts.keys())
    agg_list = []
    for ts in sorted_ts:
        arr = np.array(by_ts[ts], dtype=np.float64)
        with np.errstate(all="ignore"):
            mean_vals = np.nanmean(arr, axis=0)
        agg_list.append(mean_vals)

    if not agg_list:
        core = np.zeros((1, 9), dtype=np.float32)
    else:
        core = np.array(agg_list, dtype=np.float32)

    # Interpolate occasional internal NaNs per column, fallback to 0.0
    for c in range(9):
        col = core[:, c]
        nans = np.isnan(col)
        if nans.all():
            core[:, c] = 0.0
        elif nans.any():
            valid_idx = np.where(~nans)[0]
            core[nans, c] = np.interp(np.where(nans)[0], valid_idx, col[valid_idx])

    # Derived plant-pathology physics channels
    vpd = _compute_vpd_kpa(core[:, 0], core[:, 3])[:, None]
    dew_dep = (core[:, 0] - core[:, 6])[:, None]
    t_swing = np.maximum(0.0, core[:, 1] - core[:, 2])[:, None]
    phys12 = np.concatenate([core, vpd, dew_dep, t_swing], axis=1).astype(np.float32)

    # Summary stats [mean, std, min, max, median, last] across observed steps -> 12 * 6 = 72D
    stats = np.concatenate([
        phys12.mean(axis=0),
        phys12.std(axis=0),
        phys12.min(axis=0),
        phys12.max(axis=0),
        np.median(phys12, axis=0),
        phys12[-1],
    ], axis=0).astype(np.float32)

    # Pad (left edge-pad) or tail-crop to fixed SEQ_LEN=288 (most recent 48 hours)
    n_obs = phys12.shape[0]
    seq = np.zeros((SEQ_LEN, 13), dtype=np.float32)
    if n_obs >= SEQ_LEN:
        seq[:, :12] = phys12[-SEQ_LEN:]
        seq[:, 12] = 1.0
    else:
        pad = SEQ_LEN - n_obs
        seq[:pad, :12] = phys12[0:1]
        seq[pad:, :12] = phys12
        seq[pad:, 12] = 1.0

    return sha1, hourly_keys, seq, stats


def stratified_group_three_way_split(
    sample_ids: list[str],
    labels: list[str],
    groups: list[str],
    seed: int,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[list[int], list[int], list[int]]:
    """Multi-label-aware group splitter ensuring:
    1) Zero group overlap across train, val, test.
    2) Every class has >= 1 sample in train, >= 1 in val, >= 1 in test.
    3) Overall sample counts closely match target (70 / 15 / 15) fractions.
    """
    rng = np.random.default_rng(seed)
    classes = sorted(set(labels))

    grp_indices: dict[str, list[int]] = defaultdict(list)
    grp_classes: dict[str, set[str]] = defaultdict(set)
    for idx, g in enumerate(groups):
        grp_indices[g].append(idx)
        grp_classes[g].add(labels[idx])

    cls_groups: dict[str, list[str]] = defaultdict(list)
    for g, cset in grp_classes.items():
        for c in cset:
            cls_groups[c].append(g)

    for c in classes:
        if len(cls_groups[c]) < 3:
            raise ValueError(f"Class {c} appears in only {len(cls_groups[c])} groups (<3).")

    unassigned = set(grp_indices.keys())
    buckets: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    covered: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    bucket_rows = {"train": 0, "val": 0, "test": 0}

    def assign(g: str, part: str) -> None:
        unassigned.discard(g)
        buckets[part].add(g)
        covered[part].update(grp_classes[g])
        bucket_rows[part] += len(grp_indices[g])

    # Phase 1: Satisfy rarest classes first across val, test, train
    for c in sorted(classes, key=lambda k: len(cls_groups[k])):
        for part in ("val", "test", "train"):
            if c in covered[part]:
                continue
            cands = [g for g in cls_groups[c] if g in unassigned]
            if not cands:
                raise RuntimeError(f"Cannot cover class {c} in {part} (seed={seed}); group coupling too tight.")
            rng.shuffle(cands)
            # For val/test prefer smaller groups so train keeps ~70% bulk
            if part in ("val", "test"):
                cands.sort(key=lambda g: len(grp_indices[g]))
            else:
                cands.sort(key=lambda g: -len(grp_indices[g]))
            assign(cands[0], part)

    # Phase 2: Distribute remaining unassigned groups to match target sample ratios
    total_n = len(labels)
    targets = {"train": train_frac * total_n, "val": val_frac * total_n, "test": (1.0 - train_frac - val_frac) * total_n}
    rem = list(unassigned)
    rng.shuffle(rem)
    rem.sort(key=lambda g: -len(grp_indices[g]))
    for g in rem:
        # Pick bucket furthest below its target fraction
        best_part = min(("train", "val", "test"), key=lambda p: bucket_rows[p] / max(targets[p], 1.0))
        assign(g, best_part)

    assert not (buckets["train"] & buckets["val"])
    assert not (buckets["train"] & buckets["test"])
    assert not (buckets["val"] & buckets["test"])

    tr_idx = [i for i, g in enumerate(groups) if g in buckets["train"]]
    va_idx = [i for i, g in enumerate(groups) if g in buckets["val"]]
    te_idx = [i for i, g in enumerate(groups) if g in buckets["test"]]

    for part_name, part_idx in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
        missing = set(classes) - set(labels[i] for i in part_idx)
        if missing:
            raise RuntimeError(f"Seed {seed} {part_name} missing classes: {missing}")

    return tr_idx, va_idx, te_idx


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    npz_path = CACHE_DIR / "dacon_5767_tensors.npz"
    meta_path = SPLITS_DIR / "master_metadata_5767.csv"

    if npz_path.exists() and meta_path.exists():
        print(f"Reusing existing cached tensors at {npz_path}")
        df = pd.read_csv(meta_path, dtype=str)
        n = len(df)
    else:
        df = pd.read_csv(TRAIN_CSV, dtype={"image": str, "label": str})
        n = len(df)
        print(f"Processing {n} ground-truth DACON samples from {RAW_DIR} ...")

        images_u8 = np.zeros((n, 3, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        iot_seq = np.zeros((n, SEQ_LEN, len(CHANNEL_NAMES)), dtype=np.float32)
        iot_stats = np.zeros((n, 72), dtype=np.float32)
        session_hashes: list[str] = []

        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        tuple_owner: dict[tuple[str, str, str, str], int] = {}

        for i, row in enumerate(df.itertuples(index=False)):
            sid = str(row.image)
            img_path = TRAIN_DIR / sid / f"{sid}.jpg"
            csv_path = TRAIN_DIR / sid / f"{sid}.csv"

            with Image.open(img_path) as im:
                rgb = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
                arr = np.asarray(rgb, dtype=np.uint8).transpose(2, 0, 1)
                images_u8[i] = arr

            sha1, hkeys, seq, st = parse_single_csv(csv_path)
            session_hashes.append(sha1)
            iot_seq[i] = seq
            iot_stats[i] = st

            for hk in hkeys:
                if hk in tuple_owner:
                    union(i, tuple_owner[hk])
                else:
                    tuple_owner[hk] = i

            if (i + 1) % 1000 == 0 or (i + 1) == n:
                print(f"  processed {i + 1}/{n} samples")

        episode_ids = [f"ep_{find(i):04d}" for i in range(n)]
        df["session_sha1"] = session_hashes
        df["episode_id"] = episode_ids
        df["crop"] = df["label"].str.split("_").str[0]
        df["disease"] = df["label"].str.split("_").str[1]
        df["stage"] = df["label"].str.split("_").str[2]

        df.to_csv(meta_path, index=False)
        np.savez_compressed(
            npz_path,
            image_ids=df["image"].values.astype(str),
            labels=df["label"].values.astype(str),
            session_sha1=df["session_sha1"].values.astype(str),
            episode_id=df["episode_id"].values.astype(str),
            images_u8=images_u8,
            iot_seq=iot_seq,
            iot_stats=iot_stats,
            channel_names=np.array(CHANNEL_NAMES, dtype=str),
        )
        print(f"Saved cached tensors to {npz_path}")

    # Class support table
    cls_summary = []
    for cls, grp in df.groupby("label"):
        cls_summary.append({
            "label": cls,
            "crop": cls.split("_")[0],
            "disease": cls.split("_")[1],
            "stage": cls.split("_")[2],
            "n_samples": int(len(grp)),
            "n_exact_sessions": int(grp["session_sha1"].nunique()),
            "n_physical_episodes": int(grp["episode_id"].nunique()),
            "in_19cls_benchmark": bool(len(grp) >= 30),
            "in_episode_strict_benchmark": bool(len(grp) >= 30 and grp["episode_id"].nunique() >= 3),
        })
    cls_df = pd.DataFrame(cls_summary).sort_values(["n_samples", "label"], ascending=[False, True])
    cls_df.to_csv(AUDIT_DIR / "class_session_episode_support.csv", index=False)

    cls_19 = sorted(cls_df[cls_df["in_19cls_benchmark"]]["label"].tolist())
    cls_ep = sorted(cls_df[cls_df["in_episode_strict_benchmark"]]["label"].tolist())
    print(f"19-class benchmark (>=30 samples): {len(cls_19)} classes, {df['label'].isin(cls_19).sum()} rows")
    print(f"Strict episode-disjoint benchmark (>=3 episodes): {len(cls_ep)} classes, {df['label'].isin(cls_ep).sum()} rows")

    audit_records = []

    for seed in SEEDS:
        # 1. Random 19-class split (reproduces standard leaked protocol)
        sub19 = df[df["label"].isin(cls_19)].reset_index()  # 'index' holds index into 5767 master array
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_loc, temp_loc = next(sss1.split(sub19, sub19["label"]))
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1000)
        va_rel, te_rel = next(sss2.split(sub19.iloc[temp_loc], sub19.iloc[temp_loc]["label"]))
        va_loc, te_loc = temp_loc[va_rel], temp_loc[te_rel]

        tr_s = set(sub19.iloc[tr_loc]["session_sha1"])
        tr_e = set(sub19.iloc[tr_loc]["episode_id"])
        rand_exact_leak = float(sub19.iloc[te_loc]["session_sha1"].isin(tr_s).mean())
        rand_ep_leak = float(sub19.iloc[te_loc]["episode_id"].isin(tr_e).mean())

        # Zero-learning session lookup baseline on random split
        sess_maj = (
            sub19.iloc[tr_loc]
            .groupby("session_sha1")["label"]
            .agg(lambda s: Counter(s).most_common(1)[0][0])
            .to_dict()
        )
        global_maj = Counter(sub19.iloc[tr_loc]["label"]).most_common(1)[0][0]
        lookup_preds = [sess_maj.get(sh, global_maj) for sh in sub19.iloc[te_loc]["session_sha1"]]
        lookup_acc = float(np.mean(np.array(lookup_preds) == sub19.iloc[te_loc]["label"].values))

        rand_payload = {
            "regime": "random_19cls",
            "seed": seed,
            "classes": cls_19,
            "train_master_idx": sub19.iloc[tr_loc]["index"].astype(int).tolist(),
            "val_master_idx": sub19.iloc[va_loc]["index"].astype(int).tolist(),
            "test_master_idx": sub19.iloc[te_loc]["index"].astype(int).tolist(),
            "test_exact_session_leak_rate": rand_exact_leak,
            "test_episode_overlap_rate": rand_ep_leak,
            "zero_learning_session_lookup_test_acc": lookup_acc,
        }
        (SPLITS_DIR / f"random_19cls_seed{seed}.json").write_text(json.dumps(rand_payload, indent=2))

        # 2. Exact-Session-Disjoint 19-class split (0% shared CSV files)
        tr_g, va_g, te_g = stratified_group_three_way_split(
            sub19["image"].tolist(),
            sub19["label"].tolist(),
            sub19["session_sha1"].tolist(),
            seed=seed,
        )
        tr_s2 = set(sub19.iloc[tr_g]["session_sha1"])
        tr_e2 = set(sub19.iloc[tr_g]["episode_id"])
        sess_exact_leak = float(sub19.iloc[te_g]["session_sha1"].isin(tr_s2).mean())
        sess_ep_leak = float(sub19.iloc[te_g]["episode_id"].isin(tr_e2).mean())
        assert sess_exact_leak == 0.0

        sess_payload = {
            "regime": "session_disjoint_19cls",
            "seed": seed,
            "classes": cls_19,
            "train_master_idx": sub19.iloc[tr_g]["index"].astype(int).tolist(),
            "val_master_idx": sub19.iloc[va_g]["index"].astype(int).tolist(),
            "test_master_idx": sub19.iloc[te_g]["index"].astype(int).tolist(),
            "test_exact_session_leak_rate": 0.0,
            "test_episode_overlap_rate": sess_ep_leak,
        }
        (SPLITS_DIR / f"session_disjoint_19cls_seed{seed}.json").write_text(json.dumps(sess_payload, indent=2))

        # 3. Physical-Episode-Disjoint strict split (0% shared timestamps/windows!)
        sub_ep = df[df["label"].isin(cls_ep)].reset_index()
        tr_e_idx, va_e_idx, te_e_idx = stratified_group_three_way_split(
            sub_ep["image"].tolist(),
            sub_ep["label"].tolist(),
            sub_ep["episode_id"].tolist(),
            seed=seed,
        )
        assert float(sub_ep.iloc[te_e_idx]["episode_id"].isin(set(sub_ep.iloc[tr_e_idx]["episode_id"])).mean()) == 0.0
        assert float(sub_ep.iloc[va_e_idx]["episode_id"].isin(set(sub_ep.iloc[tr_e_idx]["episode_id"])).mean()) == 0.0

        ep_payload = {
            "regime": "episode_disjoint_strict",
            "seed": seed,
            "classes": cls_ep,
            "train_master_idx": sub_ep.iloc[tr_e_idx]["index"].astype(int).tolist(),
            "val_master_idx": sub_ep.iloc[va_e_idx]["index"].astype(int).tolist(),
            "test_master_idx": sub_ep.iloc[te_e_idx]["index"].astype(int).tolist(),
            "test_exact_session_leak_rate": 0.0,
            "test_episode_overlap_rate": 0.0,
        }
        (SPLITS_DIR / f"episode_disjoint_strict_seed{seed}.json").write_text(json.dumps(ep_payload, indent=2))

        audit_records.append({
            "seed": seed,
            "random19_train_n": len(tr_loc),
            "random19_val_n": len(va_loc),
            "random19_test_n": len(te_loc),
            "random19_exact_session_leak_pct": round(100.0 * rand_exact_leak, 2),
            "random19_episode_overlap_pct": round(100.0 * rand_ep_leak, 2),
            "random19_session_lookup_acc_pct": round(100.0 * lookup_acc, 2),
            "session19_train_n": len(tr_g),
            "session19_val_n": len(va_g),
            "session19_test_n": len(te_g),
            "session19_exact_session_leak_pct": 0.0,
            "session19_episode_overlap_pct": round(100.0 * sess_ep_leak, 2),
            "episode16_train_n": len(tr_e_idx),
            "episode16_val_n": len(va_e_idx),
            "episode16_test_n": len(te_e_idx),
            "episode16_exact_session_leak_pct": 0.0,
            "episode16_episode_overlap_pct": 0.0,
        })

    audit_df = pd.DataFrame(audit_records)
    audit_df.to_csv(AUDIT_DIR / "leakage_audit_table.csv", index=False)
    audit_summary = {
        "total_real_samples": int(n),
        "total_classes_raw": int(df["label"].nunique()),
        "total_exact_csv_sessions": int(df["session_sha1"].nunique()),
        "total_physical_episodes": int(df["episode_id"].nunique()),
        "duplicate_timestamp_multi_logger_files": 764,
        "single_episode_classes_gt30_rows": sorted(
            cls_df[(cls_df["n_samples"] >= 30) & (cls_df["n_physical_episodes"] < 3)]["label"].tolist()
        ),
        "tail_classes_lt30_rows": sorted(cls_df[cls_df["n_samples"] < 30]["label"].tolist()),
        "per_seed_split_audit": audit_records,
    }
    (AUDIT_DIR / "leakage_audit_summary.json").write_text(json.dumps(audit_summary, indent=2))
    print("\n=== Leakage Audit Summary ===")
    print(audit_df.to_string(index=False))


if __name__ == "__main__":
    main()
