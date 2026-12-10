"""Phase 2E — Geometry-Aware Court-Specific ROI Refinement Module.

Projects calibrated 3D ITF court coordinates (with explicit run-off margins)
into camera pixel polygons using StereoCalib projection matrices, and provides
versioned candidate ROI filters + cross-camera geometric association.

Coordinate convention verified on 01_23_2026_17_00_court2 calib.json:
  - X = 0.0 m: Far baseline
  - X = +5.485 m: Far service line
  - X = +11.885 m: Net line
  - X < 0.0 m (down to ~ -6.0 m): Far baseline run-off
  - Y = 0.0 m to 10.97 m: Doubles court width (center at Y = 5.485 m)
  - Z = 0.0 m: Ground plane
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


@dataclass(frozen=True)
class CourtROIConfig:
    name: str
    version: str
    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float
    use_polygon: bool = True
    use_cross_cam: bool = False
    allow_inside_court_x_gt_0: bool = True


ROI_CANDIDATES: Dict[str, CourtROIConfig] = {
    "historical_full_width": CourtROIConfig(
        name="historical_full_width",
        version="2d3_5_v1",
        x_min_m=-6.0,
        x_max_m=0.0,
        y_min_m=-10.0,
        y_max_m=20.0,
        use_polygon=False,
        use_cross_cam=False,
        allow_inside_court_x_gt_0=False,
    ),
    "horizontal_bounded": CourtROIConfig(
        name="horizontal_bounded",
        version="2e_hbound_v1",
        x_min_m=-6.0,
        x_max_m=11.885,
        y_min_m=-2.0,
        y_max_m=12.97,
        use_polygon=False,
        use_cross_cam=False,
        allow_inside_court_x_gt_0=True,
    ),
    "calibrated_court_polygon": CourtROIConfig(
        name="calibrated_court_polygon",
        version="2e_poly_strict_v1",
        x_min_m=0.0,
        x_max_m=11.885,
        y_min_m=0.0,
        y_max_m=10.97,
        use_polygon=True,
        use_cross_cam=False,
        allow_inside_court_x_gt_0=True,
    ),
    "calibrated_polygon_with_runoff": CourtROIConfig(
        name="calibrated_polygon_with_runoff",
        version="2e_poly_runoff_v1",
        x_min_m=-6.0,
        x_max_m=11.885,
        y_min_m=-2.0,
        y_max_m=12.97,
        use_polygon=True,
        use_cross_cam=False,
        allow_inside_court_x_gt_0=True,
    ),
    "court_aware_cross_cam": CourtROIConfig(
        name="court_aware_cross_cam",
        version="2e_cross_cam_v1",
        x_min_m=-6.0,
        x_max_m=11.885,
        y_min_m=-2.0,
        y_max_m=12.97,
        use_polygon=True,
        use_cross_cam=True,
        allow_inside_court_x_gt_0=True,
    ),
}


def project_ground_points(P: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    """Project (N, 2) ground-plane (X, Y, Z=0) points to (N, 2) pixel coordinates."""
    n = len(pts_xy)
    hom = np.column_stack([pts_xy, np.zeros(n, dtype=np.float64), np.ones(n, dtype=np.float64)])
    q = (P @ hom.T).T
    return q[:, :2] / q[:, 2:3]


def build_ground_homography_inv(P: np.ndarray) -> np.ndarray:
    """Compute 3x3 pixel->ground (X, Y, Z=0) homography from 3x4 projection matrix P."""
    # P * [X, Y, 0, 1]^T = P[:, [0, 1, 3]] * [X, Y, 1]^T
    H_g2p = P[:, [0, 1, 3]]
    return np.linalg.inv(H_g2p)


def pixel_to_ground_xy(H_p2g: np.ndarray, u: float, v: float) -> Tuple[float, float]:
    """Map pixel (u, v) to ground-plane (X, Y) meters on Z=0."""
    q = H_p2g @ np.array([u, v, 1.0], dtype=np.float64)
    if abs(q[2]) < 1e-9:
        return np.nan, np.nan
    return float(q[0] / q[2]), float(q[1] / q[2])


def build_projected_court_polygon(
    P: np.ndarray,
    x_min_m: float,
    x_max_m: float,
    y_min_m: float,
    y_max_m: float,
    img_w: int = 1920,
    img_h: int = 1080,
) -> np.ndarray:
    """Build a 2D image polygon (4, 2) float32 for the ground-plane court box (for visualization)."""
    corners_xy = np.array(
        [
            [x_min_m, y_min_m],
            [x_min_m, y_max_m],
            [x_max_m, y_max_m],
            [x_max_m, y_min_m],
        ],
        dtype=np.float64,
    )
    uv = project_ground_points(P, corners_xy)
    return uv.astype(np.float32)


def bbox_footpoint(bbox: np.ndarray) -> Tuple[float, float]:
    """Return bottom-center footpoint (u, v) of [x1, y1, x2, y2] bbox."""
    return (0.5 * float(bbox[0] + bbox[2]), float(bbox[3]))


def bbox_center(bbox: np.ndarray) -> Tuple[float, float]:
    """Return center (u, v) of [x1, y1, x2, y2] bbox."""
    return (0.5 * float(bbox[0] + bbox[2]), 0.5 * float(bbox[1] + bbox[3]))


def filter_detections_by_roi(
    boxes: np.ndarray,
    cfg: CourtROIConfig,
    H_p2g: Optional[np.ndarray] = None,
    cam_tag: str = "w",
) -> List[np.ndarray]:
    """Filter YOLOX detections using the specified ROI configuration."""
    if boxes is None or len(boxes) == 0:
        return []
    kept = []
    for b in boxes:
        if cfg.name == "historical_full_width":
            _, cy = bbox_center(b)
            if 450.0 <= cy <= 750.0:
                kept.append(b)
        elif cfg.name == "horizontal_bounded":
            cx, cy = bbox_center(b)
            u_lo, u_hi = (500.0, 1780.0) if cam_tag == "w" else (120.0, 1380.0)
            if 450.0 <= cy <= 750.0 and u_lo <= cx <= u_hi:
                kept.append(b)
        else:
            assert H_p2g is not None, "Ground homography inverse required for calibrated ROI"
            fu, fv = bbox_footpoint(b)
            gx, gy = pixel_to_ground_xy(H_p2g, fu, fv)
            if np.isfinite(gx) and np.isfinite(gy):
                if (cfg.x_min_m <= gx <= cfg.x_max_m) and (cfg.y_min_m <= gy <= cfg.y_max_m):
                    kept.append(b)
    return kept


def select_cross_camera_pair(
    far_w: List[np.ndarray],
    far_e: List[np.ndarray],
    triangulator,
    cfg: CourtROIConfig,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    """Select target-court stereo pair with strict ambiguity abstention.

    Returns (bbox_w, bbox_e, status_reason).
    If >1 plausible target-court pair exists, strictly abstains (None, None, 'MULTI_PERSON_FAR_COURT').
    """
    nw, ne = len(far_w), len(far_e)
    if nw == 0 or ne == 0:
        return None, None, "DETECTION_MISSING"
    if nw == 1 and ne == 1:
        return np.array([far_w[0]], dtype=np.float32), np.array([far_e[0]], dtype=np.float32), "SINGLE_PAIR"

    if not cfg.use_cross_cam:
        return None, None, "MULTI_PERSON_FAR_COURT"

    # Cross-camera geometric association: check how many (w, e) pairs triangulate
    # inside the calibrated court bounds with low epipolar distance.
    plausible = []
    for bw in far_w:
        uw, vw = bbox_footpoint(bw)
        for be in far_e:
            ue, ve = bbox_footpoint(be)
            epi = triangulator.compute_symmetric_epipolar_distance(ue, ve, uw, vw)
            if epi <= 35.0:
                res = triangulator.triangulate_joint(ue, ve, 1.0, uw, vw, 1.0, min_confidence=0.1, max_reproj_err=25.0)
                pt = res["X_refined"]
                if (
                    np.all(np.isfinite(pt))
                    and cfg.x_min_m <= pt[0] <= cfg.x_max_m
                    and cfg.y_min_m <= pt[1] <= cfg.y_max_m
                ):
                    plausible.append((epi, bw, be))

    if len(plausible) == 1:
        _, bw, be = plausible[0]
        return np.array([bw], dtype=np.float32), np.array([be], dtype=np.float32), "CROSS_CAM_RESOLVED"
    if len(plausible) == 0:
        return None, None, "CROSS_CAM_NO_MATCH"
    return None, None, "MULTI_PERSON_FAR_COURT"
