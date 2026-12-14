"""Configuration dataclasses for Kinematic Conflict Anchoring and Antisymmetric Reference Routing."""

from dataclasses import dataclass


@dataclass(frozen=True)
class KCAConfig:
    """Hyperparameters for Kinematic Conflict Anchoring (Algorithm 1)."""

    pool_size: int = 24
    pair_budget: int = 4
    deadzone_tau: float = 0.003
    reproj_thresh: float = 0.004
    min_inlier_ratio: float = 0.45
    mask_scale: float = 1.5
    alpha_c: float = 10.0
    alpha_m: float = 2.0
    alpha_eta: float = 0.5
    alpha_t: float = 0.2
    preferred_span: float = 0.25


@dataclass(frozen=True)
class ARRConfig:
    """Architecture hyperparameters for Antisymmetric Reference Routing (Algorithm 2)."""

    endpoint_dim: int = 2048
    odd_hidden_dim: int = 128
    llm_embed_dim: int = 2048
    context_dim: int = 0
    dropout: float = 0.0


@dataclass(frozen=True)
class TrainingConfig:
    """Joint training objective and LoRA adapter settings."""

    lambda_dir: float = 0.25
    lambda_cons: float = 0.10
    lora_rank: int = 16
    lora_alpha: int = 32
    learning_rate: float = 2e-4
    seed: int = 42
