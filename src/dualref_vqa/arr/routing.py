"""Antisymmetric Reference Routing (ARR): odd-symmetric projection and reference-conditioned readouts."""

from typing import Dict, Optional

import torch
from torch import Tensor, nn

_REL_KEYWORDS = (
    "building",
    "background",
    "relative to",
    "landmark",
    "scene",
    "tree",
    "facade",
    "rooftop",
    "fence",
    "ground",
)


def parse_query_reference(question: str) -> str:
    """Heuristic reference parser returning 'rel' (background-relative) or 'img' (image-plane)."""
    q = question.lower()
    if any(kw in q for kw in _REL_KEYWORDS):
        return "rel"
    return "img"


class AntisymmetricReferenceRouter(nn.Module):
    """Algorithm 2: Odd-symmetric pairwise endpoint difference routing with prompt projection.

    For fixed endpoint embeddings (h_a, h_b) and fixed query reference r in {'img', 'rel'}:
      d = h_b - h_a
      g(d) = W_2 * tanh(W_1 * d)         (bias-free linear maps -> strictly odd: g(-d) = -g(d))
      l_u(a, b; r) = w_{u,r}^T g(d)       (strictly antisymmetric: l(b, a; r) = -l(a, b; r))
    """

    def __init__(
        self,
        endpoint_dim: int,
        hidden_dim: int = 128,
        llm_embed_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.endpoint_dim = endpoint_dim
        self.hidden_dim = hidden_dim
        self.llm_embed_dim = llm_embed_dim if llm_embed_dim is not None else endpoint_dim

        # Bias-free odd-symmetric MLP ensures exact zero swap-logit error
        self.proj_in = nn.Linear(endpoint_dim, hidden_dim, bias=False)
        self.proj_out = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Reference-conditioned axis readouts: (img_x, img_y) and (rel_x, rel_y)
        self.readout_img = nn.Linear(hidden_dim, 2, bias=False)
        self.readout_rel = nn.Linear(hidden_dim, 2, bias=False)

        # Ordered directional prompt embedding E_dir: [p_{j,x}, p_{j,y}, I{r_q == rel}] -> R^{D_llm}
        self.prompt_proj = nn.Linear(3, self.llm_embed_dim)

    def encode_odd_difference(self, h_a: Tensor, h_b: Tensor) -> Tensor:
        """Compute bias-free odd feature g(h_b - h_a) = W_2 tanh(W_1 (h_b - h_a))."""
        diff = h_b - h_a
        return self.proj_out(torch.tanh(self.proj_in(diff)))

    def route_logits(self, h_a: Tensor, h_b: Tensor, ref_is_rel: Tensor) -> Tensor:
        """Return directional logits l(a, b; r_q) of shape (..., 2) for [x, y] axes.

        Args:
            h_a: Tensor of shape (B, P, D) for start frame representations.
            h_b: Tensor of shape (B, P, D) for end frame representations.
            ref_is_rel: Bool or 0/1 tensor of shape (B,) or (B, 1) selecting 'rel' over 'img'.
        """
        odd_feat = self.encode_odd_difference(h_a, h_b)
        logits_img = self.readout_img(odd_feat)
        logits_rel = self.readout_rel(odd_feat)

        selector = ref_is_rel.to(dtype=torch.bool, device=h_a.device)
        while selector.ndim < logits_img.ndim:
            selector = selector.unsqueeze(-1)
        return torch.where(selector, logits_rel, logits_img)

    def forward(
        self,
        h_a: Tensor,
        h_b: Tensor,
        ref_is_rel: Tensor,
    ) -> Dict[str, Tensor]:
        """Compute directional logits, probabilities, and ordered prompt tokens e_{1:P}."""
        logits = self.route_logits(h_a, h_b, ref_is_rel)
        probs = torch.sigmoid(logits)

        ref_flag = ref_is_rel.to(dtype=probs.dtype, device=probs.device)
        while ref_flag.ndim < probs.ndim - 1:
            ref_flag = ref_flag.unsqueeze(-1)
        ref_flag = ref_flag.unsqueeze(-1).expand(*probs.shape[:-1], 1)

        prompt_state = torch.cat([probs, ref_flag], dim=-1)
        prompts = self.prompt_proj(prompt_state)
        return {
            "logits": logits,
            "probs": probs,
            "prompts": prompts,
        }
