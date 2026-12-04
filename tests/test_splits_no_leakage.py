"""Pytest suite verifying split disjointness and class coverage across all
committed benchmark split manifests (no raw dataset or GPU required).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "splits"


def test_master_metadata_counts() -> None:
    df = pd.read_csv(SPLITS_DIR / "master_metadata_5767.csv", dtype=str)
    assert len(df) == 5767
    assert df["label"].nunique() == 25
    assert df["session_sha1"].nunique() == 785
    assert df["episode_id"].nunique() == 98


def test_session_disjoint_zero_csv_overlap() -> None:
    df = pd.read_csv(SPLITS_DIR / "master_metadata_5767.csv", dtype=str)
    for seed in (42, 123, 999):
        sp = json.loads((SPLITS_DIR / f"session_disjoint_19cls_seed{seed}.json").read_text(encoding="utf-8"))
        tr, va, te = sp["train_master_idx"], sp["val_master_idx"], sp["test_master_idx"]
        assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))

        s_tr = set(df.iloc[tr]["session_sha1"])
        s_va = set(df.iloc[va]["session_sha1"])
        s_te = set(df.iloc[te]["session_sha1"])
        assert len(s_tr & s_va) == 0, f"Seed {seed} train/val session leak"
        assert len(s_tr & s_te) == 0, f"Seed {seed} train/test session leak"
        assert len(s_va & s_te) == 0, f"Seed {seed} val/test session leak"

        expected_cls = set(sp["classes"])
        assert len(expected_cls) == 19
        for part in (tr, va, te):
            assert set(df.iloc[part]["label"]) == expected_cls


def test_episode_disjoint_zero_window_overlap() -> None:
    df = pd.read_csv(SPLITS_DIR / "master_metadata_5767.csv", dtype=str)
    for seed in (42, 123, 999):
        sp = json.loads((SPLITS_DIR / f"episode_disjoint_strict_seed{seed}.json").read_text(encoding="utf-8"))
        tr, va, te = sp["train_master_idx"], sp["val_master_idx"], sp["test_master_idx"]

        e_tr = set(df.iloc[tr]["episode_id"])
        e_va = set(df.iloc[va]["episode_id"])
        e_te = set(df.iloc[te]["episode_id"])
        assert len(e_tr & e_va) == 0, f"Seed {seed} train/val episode overlap"
        assert len(e_tr & e_te) == 0, f"Seed {seed} train/test episode overlap"
        assert len(e_va & e_te) == 0, f"Seed {seed} val/test episode overlap"

        expected_cls = set(sp["classes"])
        assert len(expected_cls) == 13
        for part in (tr, va, te):
            assert set(df.iloc[part]["label"]) == expected_cls
