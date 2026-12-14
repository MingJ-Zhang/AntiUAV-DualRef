"""Unit tests for Antisymmetric Reference Routing (Algorithm 2 & Theorem 1)."""

import torch

from dualref_vqa.arr.direction_head import ReferenceDirectionHead
from dualref_vqa.arr.losses import DualRefJointLoss, MaskedDirectionalBCELoss
from dualref_vqa.arr.routing import AntisymmetricReferenceRouter, parse_query_reference


def test_theorem_1_exact_endpoint_reversal_antisymmetry():
    torch.manual_seed(0)
    router = AntisymmetricReferenceRouter(endpoint_dim=64, hidden_dim=32, llm_embed_dim=64)
    head = ReferenceDirectionHead(endpoint_dim=64, hidden_dim=32)

    h_a = torch.randn(4, 4, 64)
    h_b = torch.randn(4, 4, 64)
    ref = torch.tensor([False, True, False, True])

    with torch.no_grad():
        fwd = router.route_logits(h_a, h_b, ref)
        rev = router.route_logits(h_b, h_a, ref)
        assert torch.allclose(fwd, -rev, atol=1e-6)
        assert float((fwd + rev).abs().max().item()) < 1e-6

        h_fwd = head(h_a, h_b)
        h_rev = head(h_b, h_a)
        assert float((h_fwd + h_rev).abs().max().item()) < 1e-6


def test_reference_switching_can_invert_sign_on_identical_endpoints():
    router = AntisymmetricReferenceRouter(endpoint_dim=8, hidden_dim=8, llm_embed_dim=16)
    with torch.no_grad():
        router.proj_in.weight.copy_(torch.eye(8))
        router.proj_out.weight.copy_(torch.eye(8))
        router.readout_img.weight.zero_()
        router.readout_rel.weight.zero_()
        router.readout_img.weight[0, 0] = 2.0
        router.readout_rel.weight[0, 0] = -2.0

    h_a = torch.zeros(2, 4, 8)
    h_b = torch.ones(2, 4, 8) * 0.5
    out_img = router(h_a, h_b, torch.tensor([False, False]))
    out_rel = router(h_a, h_b, torch.tensor([True, True]))
    assert (out_img["logits"][..., 0] > 0).all()
    assert (out_rel["logits"][..., 0] < 0).all()
    assert out_img["prompts"].shape == (2, 4, 16)


def test_masked_directional_bce_and_joint_loss_backward():
    router = AntisymmetricReferenceRouter(endpoint_dim=32, hidden_dim=16, llm_embed_dim=32)
    criterion = DualRefJointLoss(lambda_dir=0.25, lambda_cons=0.10)

    h_a = torch.randn(2, 4, 32, requires_grad=True)
    h_b = torch.randn(2, 4, 32, requires_grad=True)
    ref_is_rel = torch.tensor([False, True])
    bg_valid = torch.tensor([[True, False, True, True], [True, False, True, False]])
    sign_labels = torch.tensor(
        [
            [[1, 0], [-1, 1], [1, -1], [0, 0]],
            [[-1, 1], [1, 1], [1, 0], [-1, -1]],
        ]
    )

    out = router(h_a, h_b, ref_is_rel)
    lm_loss = torch.tensor(1.2, requires_grad=True)
    losses = criterion(lm_loss, out["logits"], sign_labels, ref_is_rel, bg_valid)
    losses["loss"].backward()

    for param in router.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()

    # Check that invalid bg rows are strictly ignored for rel queries
    bce_fn = MaskedDirectionalBCELoss()
    zero_logits = torch.zeros(1, 2, 2)
    only_invalid_bg = torch.tensor([[False, False]])
    labels = torch.tensor([[[1, 1], [-1, -1]]])
    assert float(bce_fn(zero_logits, labels, torch.tensor([True]), only_invalid_bg).item()) == 0.0
    assert parse_query_reference("How does the UAV move relative to the building?") == "rel"
    assert parse_query_reference("Which direction does the drone move across the frame?") == "img"
