"""Antisymmetric pairwise endpoint direction scorer via explicit odd decomposition."""

from typing import Optional

import torch
from torch import Tensor, nn


class ReferenceDirectionHead(nn.Module):
    """Dual-reference directional head with exact endpoint-reversal antisymmetry.

    Outputs two signed margins corresponding to image-plane and background-relative
    motion. Exchanging ``first`` and ``second`` negates the output identically:
    ``head(b, a, context) == -head(a, b, context)``.
    """

    def __init__(self, endpoint_dim: int, context_dim: int = 0, hidden_dim: int = 64) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(2 * endpoint_dim + context_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(
        self,
        first: Tensor,
        second: Tensor,
        context: Optional[Tensor] = None,
    ) -> Tensor:
        """Evaluate 0.5 * (f(first, second, context) - f(second, first, context))."""
        forward_parts = [first, second]
        backward_parts = [second, first]
        if context is not None:
            forward_parts.append(context)
            backward_parts.append(context)
        left_to_right = self.scorer(torch.cat(forward_parts, dim=-1))
        right_to_left = self.scorer(torch.cat(backward_parts, dim=-1))
        return 0.5 * (left_to_right - right_to_left)
