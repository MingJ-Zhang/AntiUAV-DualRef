"""Unit tests for Kinematic Conflict Anchoring (Algorithm 1 & Proposition 1)."""

import numpy as np

from dualref_vqa.config import KCAConfig
from dualref_vqa.kca.registration import ModalityRegistration, select_eo_ir_modality
from dualref_vqa.kca.selector import (
    PairRecord,
    deadzone_sign,
    detect_reference_conflict,
    kca_select_pairs,
    score_candidate_pair,
    select_pairs,
)


def test_deadzone_sign_suppresses_subthreshold_jitter():
    assert deadzone_sign(0.0029, tau=0.003) == 0
    assert deadzone_sign(-0.0030, tau=0.003) == 0
    assert deadzone_sign(0.0031, tau=0.003) == 1
    assert deadzone_sign(-0.0050, tau=0.003) == -1


def test_conflict_always_outranks_non_conflict_proposition_1():
    cfg = KCAConfig()
    # Worst-case conflict pair (tiny residual, wide span deviation)
    s_conflict, c_flag, _, _ = score_candidate_pair(
        dp_img=[0.004, 0.0],
        dp_rel=[-0.004, 0.0],
        inlier_ratio=0.45,
        span_ratio=1.0,
        cfg=cfg,
    )
    # Best-case non-conflict pair (maximum possible normalized displacement & perfect inliers)
    s_non_conflict, nc_flag, _, _ = score_candidate_pair(
        dp_img=[1.0, 1.0],
        dp_rel=[1.0, 1.0],
        inlier_ratio=1.0,
        span_ratio=cfg.preferred_span,
        cfg=cfg,
    )
    assert c_flag == 1
    assert nc_flag == 0
    assert s_conflict > s_non_conflict


def test_kca_4_block_selection_and_monotonic_fallback():
    pool = list(range(24))
    records = []
    # Inject valid conflict only in block 1 (frames 6..11), fallback invalid bg in block 3 (18..23)
    for b_idx, start in enumerate([0, 6, 12, 18]):
        a, b = start + 1, start + 4
        if b_idx == 1:
            records.append(PairRecord(a, b, np.array([0.08, 0.0]), np.array([-0.06, 0.0]), 0.90, bg_valid=True))
            records.append(PairRecord(start, start + 5, np.array([0.12, 0.0]), np.array([0.10, 0.0]), 0.95, bg_valid=True))
        elif b_idx == 3:
            records.append(PairRecord(a, b, np.array([0.09, 0.0]), np.array([0.0, 0.0]), 0.10, bg_valid=False))
            records.append(PairRecord(start, start + 5, np.array([0.02, 0.0]), np.array([0.0, 0.0]), 0.10, bg_valid=False))
        else:
            records.append(PairRecord(a, b, np.array([0.05, 0.0]), np.array([0.02, 0.0]), 0.85, bg_valid=True))

    res = kca_select_pairs(pool, records, total_frames=100)
    assert len(res.pair_indices) == 4
    assert len(res.frame_stream_indices) == 8
    assert res.conflict_flags == [0, 1, 0, 0]
    assert res.pair_indices[1] == (7, 10)  # conflict pair prioritized over higher-displacement agreeing pair
    assert bool(res.bg_valid_mask[3]) is False
    assert res.pair_indices[3] == (19, 22)  # monotonic image-displacement fallback


def test_eo_ir_fallback_picks_highest_valid_modality():
    vis_bad = ModalityRegistration("vis", False, 0.20, None, np.array([0.05, 0.0]), np.zeros(2))
    ir_good = ModalityRegistration("ir", True, 0.88, np.eye(2, 3), np.array([0.05, 0.0]), np.array([-0.03, 0.0]))
    chosen = select_eo_ir_modality({"vis": vis_bad, "ir": ir_good})
    assert chosen is not None
    assert chosen.modality == "ir"


def test_vectorized_select_pairs_prioritizes_conflict():
    motion = np.zeros((16, 2, 6), dtype=np.float32)
    motion[:, 0, 0] = 0.04
    motion[:, 0, 4] = 0.03
    # Put one counter-direction pair at index 10 (inside block 2)
    motion[10, 1, 0] = 0.02
    motion[10, 1, 4] = -0.02
    track_valid = np.ones((16, 2), dtype=bool)
    bg_valid = np.ones(16, dtype=bool)
    chosen = select_pairs(motion, track_valid, bg_valid, pair_budget=4, prefer_conflict=True)
    assert len(chosen) == 4
    assert chosen[2] == 10
    assert detect_reference_conflict([0.05, 0.0], [-0.04, 0.0])[0] == 1
