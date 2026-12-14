"""Integration test for synthetic active-camera RANSAC motion decomposition."""

import numpy as np

from dualref_vqa.kca.registration import decompose_dual_reference_motion
from dualref_vqa.kca.selector import detect_reference_conflict


def test_synthetic_camera_pan_produces_counter_direction_conflict():
    rng = np.random.default_rng(7)
    height, width = 240, 320
    # Textured background pattern shifted horizontally between frames
    canvas = np.zeros((height, width + 60), dtype=np.uint8)
    for _ in range(250):
        cx = int(rng.integers(10, width + 50))
        cy = int(rng.integers(10, height - 10))
        val = int(rng.integers(140, 255))
        canvas[cy - 3 : cy + 4, cx - 3 : cx + 4] = val

    # Camera pans left -> textured background shifts rightward (+16 px) across the sensor
    frame_a = canvas[:, 40 : width + 40].copy()
    frame_b = canvas[:, 24 : width + 24].copy()

    # UAV box moves +8 px right in image frame -> therefore -8 px left relative to background
    bbox_a = (120.0, 100.0, 24.0, 18.0)
    bbox_b = (128.0, 100.0, 24.0, 18.0)

    reg = decompose_dual_reference_motion(
        frame_a, frame_b, bbox_a, bbox_b, modality="vis", reproj_thresh_norm=0.01, min_inlier_ratio=0.45
    )
    assert reg.valid is True
    assert reg.inlier_ratio >= 0.85
    assert reg.dp_img[0] > 0.02   # +8 / 320 = +0.025
    assert reg.dp_rel[0] < -0.02  # -8 / 320 = -0.025

    conflict, signs = detect_reference_conflict(reg.dp_img, reg.dp_rel)
    assert conflict == 1
    assert signs[("x", "img")] == 1
    assert signs[("x", "rel")] == -1
