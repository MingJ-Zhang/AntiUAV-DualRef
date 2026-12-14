"""Background ego-motion estimation via target-masked RANSAC affine registration and EO/IR fallback."""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class ModalityRegistration:
    """Result of background registration and dual-reference motion decomposition for one modality."""

    modality: str
    valid: bool
    inlier_ratio: float
    affine_norm: Optional[np.ndarray]
    dp_img: np.ndarray
    dp_rel: np.ndarray


def _to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def normalized_center(bbox_xywh: Sequence[float], width: int, height: int) -> np.ndarray:
    """Return normalized target bounding-box center coordinate p_t in [0, 1]^2."""
    x, y, w, h = map(float, bbox_xywh)
    return np.array([(x + 0.5 * w) / width, (y + 0.5 * h) / height], dtype=np.float64)


def estimate_background_homography(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    bbox_a_xywh: Sequence[float],
    *,
    mask_scale: float = 1.5,
    reproj_thresh_norm: float = 0.004,
    max_corners: int = 300,
    min_matches: int = 10,
) -> Tuple[Optional[np.ndarray], float]:
    """Fit constrained 2D affine background map A_{a->b} in normalized [0, 1]^2 coordinates.

    Masks out an expanded safety region (`mask_scale` * box around target in `frame_a`),
    tracks Shi-Tomasi corners via Lucas-Kanade optical flow, and applies RANSAC with
    reprojection threshold `reproj_thresh_norm`.
    """
    gray_a = _to_gray(frame_a)
    gray_b = _to_gray(frame_b)
    height, width = gray_a.shape[:2]

    mask = np.full((height, width), 255, dtype=np.uint8)
    bx, by, bw, bh = map(float, bbox_a_xywh)
    cx = bx + 0.5 * bw
    cy = by + 0.5 * bh
    half_w = 0.5 * mask_scale * bw
    half_h = 0.5 * mask_scale * bh
    x0 = max(0, int(np.floor(cx - half_w)))
    y0 = max(0, int(np.floor(cy - half_h)))
    x1 = min(width, int(np.ceil(cx + half_w)))
    y1 = min(height, int(np.ceil(cy + half_h)))
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = 0

    pts_a = cv2.goodFeaturesToTrack(
        gray_a, maxCorners=max_corners, qualityLevel=0.01, minDistance=8, mask=mask
    )
    if pts_a is None or len(pts_a) < min_matches:
        return None, 0.0

    pts_b, status, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, pts_a, None)
    if status is None:
        return None, 0.0
    ok = status.ravel() == 1
    if int(ok.sum()) < min_matches:
        return None, 0.0

    src_norm = pts_a[ok, 0, :].astype(np.float64) / np.array([width, height], dtype=np.float64)
    dst_norm = pts_b[ok, 0, :].astype(np.float64) / np.array([width, height], dtype=np.float64)

    affine_norm, inliers = cv2.estimateAffinePartial2D(
        src_norm,
        dst_norm,
        method=cv2.RANSAC,
        ransacReprojThreshold=reproj_thresh_norm,
    )
    if affine_norm is None or inliers is None:
        return None, 0.0

    inlier_ratio = float(inliers.mean())
    return affine_norm.astype(np.float64), inlier_ratio


def decompose_dual_reference_motion(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    bbox_a_xywh: Sequence[float],
    bbox_b_xywh: Sequence[float],
    *,
    modality: str = "vis",
    mask_scale: float = 1.5,
    reproj_thresh_norm: float = 0.004,
    min_inlier_ratio: float = 0.45,
) -> ModalityRegistration:
    """Compute image-plane displacement dp_img and background-relative displacement dp_rel."""
    height, width = _to_gray(frame_a).shape[:2]
    p_a = normalized_center(bbox_a_xywh, width, height)
    p_b = normalized_center(bbox_b_xywh, width, height)
    dp_img = p_b - p_a

    affine_norm, eta = estimate_background_homography(
        frame_a,
        frame_b,
        bbox_a_xywh,
        mask_scale=mask_scale,
        reproj_thresh_norm=reproj_thresh_norm,
    )
    if affine_norm is None or eta < min_inlier_ratio:
        return ModalityRegistration(
            modality=modality,
            valid=False,
            inlier_ratio=eta,
            affine_norm=affine_norm,
            dp_img=dp_img,
            dp_rel=np.zeros(2, dtype=np.float64),
        )

    p_a_hom = np.array([p_a[0], p_a[1], 1.0], dtype=np.float64)
    projected_a = affine_norm @ p_a_hom
    dp_rel = p_b - projected_a
    return ModalityRegistration(
        modality=modality,
        valid=True,
        inlier_ratio=eta,
        affine_norm=affine_norm,
        dp_img=dp_img,
        dp_rel=dp_rel,
    )


def select_eo_ir_modality(
    registrations: Dict[str, ModalityRegistration],
) -> Optional[ModalityRegistration]:
    """Select the valid modality with the highest background inlier fraction eta_bg.

    Provides automatic infrared fallback whenever visible detection or RANSAC registration
    drops below the validity threshold in synchronized EO/IR sensors.
    """
    valid_regs = [reg for reg in registrations.values() if reg.valid]
    if not valid_regs:
        return None
    return max(valid_regs, key=lambda reg: reg.inlier_ratio)
