"""Kinematic Conflict Anchoring (KCA): dead-zone signs, conflict scoring, and 4-block selection."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from dualref_vqa.config import KCAConfig


@dataclass(frozen=True)
class PairRecord:
    """Candidate temporal frame pair (a, b) with dual-reference motion measurements."""

    a: int
    b: int
    dp_img: np.ndarray
    dp_rel: np.ndarray
    inlier_ratio: float
    bg_valid: bool = True
    modality: str = "vis"


@dataclass(frozen=True)
class KCASelectionResult:
    """Output of Algorithm 1 (Kinematic Conflict Anchoring)."""

    selected_pairs: List[PairRecord]
    pair_indices: List[Tuple[int, int]]
    frame_stream_indices: List[int]
    bg_valid_mask: np.ndarray
    sign_labels: Dict[Tuple[int, str, str], int]
    conflict_flags: List[int]


def deadzone_sign(delta_u: float, tau: float = 0.003) -> int:
    """Eq. (deadzone): suppress sub-threshold jitter around zero into {-1, 0, +1}."""
    if delta_u > tau:
        return 1
    if delta_u < -tau:
        return -1
    return 0


def detect_reference_conflict(
    dp_img: Sequence[float],
    dp_rel: Sequence[float],
    *,
    tau: float = 0.003,
) -> Tuple[int, Dict[Tuple[str, str], int]]:
    """Eq. (conflict): check whether image-plane and background-relative directions oppose on >=1 axis."""
    signs: Dict[Tuple[str, str], int] = {}
    conflict = 0
    for idx, axis in enumerate(("x", "y")):
        s_img = deadzone_sign(float(dp_img[idx]), tau=tau)
        s_rel = deadzone_sign(float(dp_rel[idx]), tau=tau)
        signs[(axis, "img")] = s_img
        signs[(axis, "rel")] = s_rel
        if s_img * s_rel == -1:
            conflict = 1
    return conflict, signs


def score_candidate_pair(
    dp_img: Sequence[float],
    dp_rel: Sequence[float],
    inlier_ratio: float,
    span_ratio: float,
    *,
    cfg: KCAConfig = KCAConfig(),
    bg_valid: bool = True,
) -> Tuple[float, int, float, Dict[Tuple[str, str], int]]:
    """Compute composite KCA priority score S(a, b) = alpha_c * c(a, b) + R(a, b)."""
    dp_img_arr = np.asarray(dp_img, dtype=np.float64)
    dp_rel_arr = np.asarray(dp_rel, dtype=np.float64)
    if not bg_valid:
        raw_mag = float(np.linalg.norm(dp_img_arr))
        signs = {
            (axis, "img"): deadzone_sign(float(dp_img_arr[i]), tau=cfg.deadzone_tau)
            for i, axis in enumerate(("x", "y"))
        }
        return raw_mag, 0, raw_mag, signs

    conflict, signs = detect_reference_conflict(dp_img_arr, dp_rel_arr, tau=cfg.deadzone_tau)
    margin = float(min(np.linalg.norm(dp_img_arr), np.linalg.norm(dp_rel_arr)))
    residual = (
        cfg.alpha_m * margin
        + cfg.alpha_eta * float(inlier_ratio)
        - cfg.alpha_t * abs(float(span_ratio) - cfg.preferred_span)
    )
    score = cfg.alpha_c * conflict + residual
    return float(score), conflict, margin, signs


def kca_select_pairs(
    pool_indices: Sequence[int],
    pair_records: Sequence[PairRecord],
    total_frames: int,
    *,
    cfg: KCAConfig = KCAConfig(),
) -> KCASelectionResult:
    """Execute Algorithm 1: partition candidate pool into 4 chronological blocks and select 1 pair per block."""
    pool = sorted(set(int(x) for x in pool_indices))
    if len(pool) < cfg.pair_budget * 2:
        raise ValueError(f"Expected at least {cfg.pair_budget * 2} pool frames, got {len(pool)}")

    blocks = [list(map(int, blk)) for blk in np.array_split(pool, cfg.pair_budget)]
    block_sets = [set(blk) for blk in blocks]
    denom = max(int(total_frames) - 1, 1)

    selected_pairs: List[PairRecord] = []
    pair_indices: List[Tuple[int, int]] = []
    frame_stream_indices: List[int] = []
    bg_valid_list: List[bool] = []
    conflict_flags: List[int] = []
    sign_labels: Dict[Tuple[int, str, str], int] = {}

    for j, bset in enumerate(block_sets):
        in_block = [rec for rec in pair_records if rec.a < rec.b and rec.a in bset and rec.b in bset]
        if not in_block:
            raise ValueError(f"Block {j} contains no valid candidate pairs")

        eligible = [rec for rec in in_block if rec.bg_valid]
        pool_to_rank = eligible if eligible else in_block

        best_rec: Optional[PairRecord] = None
        best_tuple: Optional[Tuple[float, float, int]] = None
        best_conflict = 0
        best_signs: Dict[Tuple[str, str], int] = {}

        for rec in pool_to_rank:
            span_ratio = (rec.b - rec.a) / denom
            score, conflict, _, signs = score_candidate_pair(
                rec.dp_img,
                rec.dp_rel,
                rec.inlier_ratio,
                span_ratio,
                cfg=cfg,
                bg_valid=rec.bg_valid,
            )
            key = (score, float(np.linalg.norm(rec.dp_img)), -rec.a)
            if best_tuple is None or key > best_tuple:
                best_tuple = key
                best_rec = rec
                best_conflict = conflict
                best_signs = signs

        assert best_rec is not None
        selected_pairs.append(best_rec)
        pair_indices.append((best_rec.a, best_rec.b))
        frame_stream_indices.extend([best_rec.a, best_rec.b])
        bg_valid_list.append(bool(best_rec.bg_valid))
        conflict_flags.append(int(best_conflict))
        for (axis, ref), val in best_signs.items():
            sign_labels[(j, axis, ref)] = int(val)

    return KCASelectionResult(
        selected_pairs=selected_pairs,
        pair_indices=pair_indices,
        frame_stream_indices=frame_stream_indices,
        bg_valid_mask=np.asarray(bg_valid_list, dtype=bool),
        sign_labels=sign_labels,
        conflict_flags=conflict_flags,
    )


def reference_conflict(
    motion: np.ndarray,
    track_valid: np.ndarray,
    background_valid: np.ndarray,
    *,
    min_displacement: float = 0.003,
) -> np.ndarray:
    """Vectorized horizontal conflict check over cached candidate motion tensors."""
    image_dx = motion[..., 0]
    background_dx = motion[..., 4]
    margin = np.minimum(np.abs(image_dx), np.abs(background_dx))
    return (
        track_valid
        & background_valid[:, None]
        & (image_dx * background_dx < 0)
        & (margin >= min_displacement)
    )


def select_pairs(
    motion: np.ndarray,
    track_valid: np.ndarray,
    background_valid: np.ndarray,
    *,
    pair_budget: int = 4,
    prefer_conflict: bool = True,
) -> np.ndarray:
    """Select one ordered candidate pair index per equally sized chronological block."""
    count = len(motion)
    if not 1 <= pair_budget <= count:
        raise ValueError("pair_budget must lie within [1, num_candidates]")
    if motion.ndim != 3 or motion.shape[-1] < 6 or motion.shape[1] == 0:
        raise ValueError("Expected motion tensor of shape (N_pairs, N_tracks, >=6)")
    if track_valid.shape != motion.shape[:2] or background_valid.shape != (count,):
        raise ValueError("track_valid and background_valid shapes must match motion")

    jointly_valid = track_valid & background_valid[:, None]
    strength = np.maximum(np.abs(motion[..., 0]), np.abs(motion[..., 4]))
    trustworthy = np.where(jointly_valid, strength, -1.0).max(axis=1)
    apparent = np.where(track_valid, np.abs(motion[..., 0]), -1.0).max(axis=1)
    conflict = reference_conflict(motion, track_valid, background_valid)
    margin = np.minimum(np.abs(motion[..., 0]), np.abs(motion[..., 4]))
    separation = np.where(conflict, margin, -1.0).max(axis=1)

    selected = []
    for block in np.array_split(np.arange(count), pair_budget):
        center = float(block.mean())
        selected.append(
            max(
                block.tolist(),
                key=lambda i: (
                    separation[i] if prefer_conflict else 0.0,
                    trustworthy[i],
                    apparent[i],
                    -abs(i - center),
                    -i,
                ),
            )
        )
    return np.asarray(selected, dtype=np.int64)
