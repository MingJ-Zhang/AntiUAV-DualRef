"""DualRef-VQA: Dual-Reference Disentanglement for Anti-UAV Video Understanding."""

from dualref_vqa.arr.direction_head import ReferenceDirectionHead
from dualref_vqa.arr.losses import DualRefJointLoss, MaskedDirectionalBCELoss
from dualref_vqa.arr.routing import AntisymmetricReferenceRouter
from dualref_vqa.config import ARRConfig, KCAConfig, TrainingConfig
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

__version__ = "0.1.0"

__all__ = [
    "ARRConfig",
    "AntisymmetricReferenceRouter",
    "DualRefJointLoss",
    "KCAConfig",
    "MaskedDirectionalBCELoss",
    "ModalityRegistration",
    "PairRecord",
    "ReferenceDirectionHead",
    "TrainingConfig",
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
