"""Kinematic Conflict Anchoring (KCA) subpackage."""

from dualref_vqa.kca.registration import (
    ModalityRegistration,
    decompose_dual_reference_motion,
    estimate_background_homography,
    select_eo_ir_modality,
)
from dualref_vqa.kca.selector import (
    PairRecord,
    deadzone_sign,
    detect_reference_conflict,
    kca_select_pairs,
    reference_conflict,
    score_candidate_pair,
    select_pairs,
)

__all__ = [
    "ModalityRegistration",
    "PairRecord",
    "deadzone_sign",
    "decompose_dual_reference_motion",
    "detect_reference_conflict",
    "estimate_background_homography",
    "kca_select_pairs",
    "reference_conflict",
    "score_candidate_pair",
    "select_eo_ir_modality",
    "select_pairs",
]
