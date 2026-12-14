"""Validity-masked directional BCE and joint training loss for DualRef-VQA."""

from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class MaskedDirectionalBCELoss(nn.Module):
    """Binary cross-entropy masked by non-dead-zone labels and background fit validity."""

    def forward(
        self,
        logits: Tensor,
        sign_labels: Tensor,
        ref_is_rel: Tensor,
        bg_valid: Tensor,
    ) -> Tensor:
        """Compute L_dir over valid axis-pair indices (j, u) in Eq. (dir_term).

        Args:
            logits: Predicted directional logits of shape (B, P, 2).
            sign_labels: Dead-zone sign labels in {-1, 0, +1} of shape (B, P, 2).
            ref_is_rel: Bool tensor of shape (B,) indicating background-relative queries.
            bg_valid: Bool tensor of shape (B, P) indicating valid RANSAC background fits.
        """
        non_zero = sign_labels != 0
        ref_ok = torch.where(
            ref_is_rel.to(dtype=torch.bool).unsqueeze(-1),
            bg_valid.to(dtype=torch.bool),
            torch.ones_like(bg_valid, dtype=torch.bool),
        ).unsqueeze(-1)
        valid_mask = non_zero & ref_ok

        if not valid_mask.any():
            return logits.sum() * 0.0

        targets = (sign_labels > 0).to(dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits[valid_mask], targets[valid_mask], reduction="mean")
        return bce


class DualRefJointLoss(nn.Module):
    """Combined Eq. (loss): L = L_LM + lambda_dir * L_dir + lambda_cons * L_cons."""

    def __init__(self, lambda_dir: float = 0.25, lambda_cons: float = 0.10) -> None:
        super().__init__()
        self.lambda_dir = float(lambda_dir)
        self.lambda_cons = float(lambda_cons)
        self.dir_loss_fn = MaskedDirectionalBCELoss()

    def forward(
        self,
        lm_loss: Tensor,
        dir_logits: Tensor,
        sign_labels: Tensor,
        ref_is_rel: Tensor,
        bg_valid: Tensor,
        phrase_probs: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Compute total loss and individual components."""
        l_dir = self.dir_loss_fn(dir_logits, sign_labels, ref_is_rel, bg_valid)
        if phrase_probs is not None:
            dir_probs = torch.sigmoid(dir_logits.mean(dim=1))
            l_cons = F.mse_loss(phrase_probs, dir_probs)
        else:
            l_cons = lm_loss.new_zeros(())

        total = lm_loss + self.lambda_dir * l_dir + self.lambda_cons * l_cons
        return {
            "loss": total,
            "lm_loss": lm_loss,
            "dir_loss": l_dir,
            "cons_loss": l_cons,
        }
