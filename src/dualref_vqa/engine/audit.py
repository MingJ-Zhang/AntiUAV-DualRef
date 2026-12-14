"""Self-verification checks for Theorem 1 (ARR antisymmetry) and Proposition 1 (KCA coverage)."""

from typing import Dict

import numpy as np
import torch

from dualref_vqa.arr.direction_head import ReferenceDirectionHead
from dualref_vqa.arr.routing import AntisymmetricReferenceRouter
from dualref_vqa.kca.selector import reference_conflict, select_pairs


def verify_arr_antisymmetry(
    endpoint_dim: int = 128,
    hidden_dim: int = 64,
    batch_size: int = 4,
    pair_count: int = 4,
    seed: int = 42,
) -> Dict[str, float]:
    """Verify Theorem 1: exact endpoint-reversal antisymmetry l(b, a; r) == -l(a, b; r)."""
    torch.manual_seed(seed)
    router = AntisymmetricReferenceRouter(endpoint_dim=endpoint_dim, hidden_dim=hidden_dim)
    head = ReferenceDirectionHead(endpoint_dim=endpoint_dim, hidden_dim=hidden_dim)

    h_a = torch.randn(batch_size, pair_count, endpoint_dim)
    h_b = torch.randn(batch_size, pair_count, endpoint_dim)
    ref_is_rel = torch.tensor([False, True, False, True][:batch_size])
    if len(ref_is_rel) < batch_size:
        ref_is_rel = torch.randint(0, 2, (batch_size,), dtype=torch.bool)

    with torch.no_grad():
        fwd_router = router.route_logits(h_a, h_b, ref_is_rel)
        rev_router = router.route_logits(h_b, h_a, ref_is_rel)
        router_swap_err = float((fwd_router + rev_router).abs().max().item())

        fwd_head = head(h_a, h_b)
        rev_head = head(h_b, h_a)
        head_swap_err = float((fwd_head + rev_head).abs().max().item())

    return {
        "router_swap_logit_error": router_swap_err,
        "head_swap_logit_error": head_swap_err,
    }


def verify_kca_coverage(seed: int = 42) -> Dict[str, float]:
    """Verify Proposition 1 on cached-shape motion pools: conflict selection preserves 100% KPC."""
    rng = np.random.default_rng(seed)
    num_clips = 32
    covered_kca = 0
    covered_uniform = 0
    total_with_conflict = 0

    for _ in range(num_clips):
        motion = rng.normal(0.0, 0.002, size=(24, 1, 6))
        track_valid = np.ones((24, 1), dtype=bool)
        bg_valid = np.ones(24, dtype=bool)
        # Inject one brief reference-conflict event in block 2 (indices 6..11)
        if rng.random() < 0.5:
            idx = int(rng.integers(6, 12))
            motion[idx, 0, 0] = 0.05
            motion[idx, 0, 4] = -0.04

        conflicts = reference_conflict(motion, track_valid, bg_valid)
        if conflicts.any():
            total_with_conflict += 1
            chosen_kca = select_pairs(motion, track_valid, bg_valid, pair_budget=4, prefer_conflict=True)
            chosen_uniform = np.array([0, 7, 14, 21])
            covered_kca += int(conflicts[chosen_kca].any())
            covered_uniform += int(conflicts[chosen_uniform].any())

    return {
        "clips_with_pool_conflict": float(total_with_conflict),
        "kca_conflict_pool_coverage": float(covered_kca / max(total_with_conflict, 1)),
        "uniform_conflict_pool_coverage": float(covered_uniform / max(total_with_conflict, 1)),
    }
