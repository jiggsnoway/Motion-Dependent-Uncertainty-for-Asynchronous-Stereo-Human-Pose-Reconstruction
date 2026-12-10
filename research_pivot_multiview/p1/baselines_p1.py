"""Section 13 Matched-Baseline Matrix (B0-B12, A0-A3, Oracle) & Section 14 Uncertainty Controls."""

from __future__ import annotations

from typing import Dict, Optional
import numpy as np

from research_pivot_multiview.baselines import _savgol_quad
from research_pivot_multiview.p1.camera_model import CameraModel
from research_pivot_multiview.p1.config import ASTCovConfig, JointStatus
from research_pivot_multiview.p1.temporal_alignment import dlt_batch, nearest_stream
from research_pivot_multiview.p1.triangulation_and_cov import triangulate_and_propagate


BASELINE_MAPPING = [
    ("B0_DLT_Nearest", "P0 B0_DLT_Linear", "Standard SVD DLT on nearest-timestamp frame pair"),
    ("B1_ConfWeightedDLT_Nearest", "P0 B1_ConfWeighted_DLT", "sqrt(conf)-weighted SVD DLT on nearest pair"),
    ("B2_NonlinearL2_Nearest", "P0 B2_Nonlinear_L2", "Nonlinear L2 reprojection minimization on nearest pair"),
    ("B3_RobustHuber_Nearest", "P0 B3_Robust_Huber_NL", "Huber robust nonlinear triangulation on nearest pair"),
    ("B4_PracticalAlign_DLT", "New P1 B4", "Practical epipolar offset alignment + interp + SVD DLT"),
    ("B5_PracticalAlign_HuberNL", "P0 B5_TempInterp_Practical", "Practical temporal alignment + Huber NL triangulation"),
    ("B6_PracticalAlign_IsoCovWeightedNL", "Refactored P0 B6 (note P0 B6 was Repo StrictMatch)", "Practical alignment + spatial isotropic cov-weighted NL"),
    ("B6_Repo_StrictMatch", "P0 B6_Repo_Pipeline", "Existing strict_stereo_matching (8.5ms) + L2 reproj<=6px"),
    ("B7_PracticalAlign_GeomIsoUnc", "P0 B7_Isotropic_Spatial_Cov", "Practical alignment + Huber NL + spatial-only Fisher covariance"),
    ("B8_PracticalAlign_TempSmooth", "P0 B8_Spline_Temporal_Smooth", "Practical alignment + Huber NL + Savitzky-Golay smoothing"),
    ("B9_Literature_UPoseStyle_Iso", "New P1 B9", "Analytical multi-view confidence-weighted spatial IRLS comparator"),
    ("B10_GeomOnly_Abstention", "New P1 B10", "B5 coordinates scored purely by ray intersection angle"),
    ("B11_ConfOnly_Abstention", "New P1 B11", "B5 coordinates scored purely by min 2D detector confidence"),
    ("B12_ReprojOnly_Abstention", "New P1 B12", "B5 coordinates scored purely by 2D reprojection residual"),
    ("A0_ASTCov_OnB7Coords", "New P1 A0 (Isolated Ranking)", "AST-Cov anisotropic covariance on EXACT B7 X_3d coordinates"),
    ("A1_ASTCov_InOpt", "P0 AST_Cov_Practical", "AST-Cov anisotropic covariance inside whitened Huber opt"),
    ("A2_ASTCov_Abstention", "New P1 A2", "A1 + explicit geometric degeneracy & residual status gating"),
    ("A3_ASTCov_AssocGated", "New P1 A3 (Full Method)", "A2 + association-aware interpolation & identity barriers"),
    ("Oracle_TempInterp_HuberNL", "P0 B5_TempInterp_Oracle", "Synthetic-only oracle offset + drift + Huber NL"),
    ("Oracle_ASTCov", "P0 AST_Cov_Oracle", "Synthetic-only oracle offset + drift + full AST-Cov"),
]


def _conf_weighted_dlt_nearest(
    cam_w: CameraModel, cam_e: CameraModel,
    uv_w: np.ndarray, conf_w: np.ndarray, val_w: np.ndarray, tw_s: np.ndarray,
    uv_e: np.ndarray, conf_e: np.ndarray, val_e: np.ndarray, te_s: np.ndarray,
    cfg: ASTCovConfig,
) -> Dict[str, object]:
    uv_ea, c_ea, v_ea, _ = nearest_stream(uv_e, conf_e, val_e, te_s, tw_s, offset_s=0.0, max_gap_s=cfg.max_interp_gap_s)
    n, j_cnt, _ = uv_w.shape
    X = np.full((n, j_cnt, 3), np.nan, dtype=np.float64)
    val = val_w & v_ea & (conf_w >= cfg.min_confidence) & (c_ea >= cfg.min_confidence)
    uw_und = cam_w.undistort_points(uv_w)
    ue_und = cam_e.undistort_points(uv_ea)
    r_idx, c_idx = np.where(val)
    for k, j in zip(r_idx, c_idx):
        ww = float(np.sqrt(max(0.1, conf_w[k, j])))
        we = float(np.sqrt(max(0.1, c_ea[k, j])))
        A = np.zeros((4, 4), dtype=np.float64)
        A[0] = ww * (uw_und[k, j, 0] * cam_w.P[2] - cam_w.P[0])
        A[1] = ww * (uw_und[k, j, 1] * cam_w.P[2] - cam_w.P[1])
        A[2] = we * (ue_und[k, j, 0] * cam_e.P[2] - cam_e.P[0])
        A[3] = we * (ue_und[k, j, 1] * cam_e.P[2] - cam_e.P[1])
        _, _, vt = np.linalg.svd(A)
        Xh = vt[-1]
        if abs(Xh[3]) > 1e-10:
            X[k, j] = Xh[:3] / Xh[3]
    tri_ok = val & np.all(np.isfinite(X), axis=-1)
    st = np.where(tri_ok, JointStatus.VALID.value, JointStatus.INSUFFICIENT_VIEWS.value)
    return {
        "X_3d": X,
        "valid": tri_ok,
        "status": st,
        "uncertainty_rms": np.where(tri_ok, 1.0 - np.minimum(conf_w, c_ea), np.nan),
    }


def run_p1_method(
    method: str,
    cam_w: CameraModel,
    cam_e: CameraModel,
    uv_w: np.ndarray,
    conf_w: np.ndarray,
    val_w: np.ndarray,
    tw_s: np.ndarray,
    uv_e: np.ndarray,
    conf_e: np.ndarray,
    val_e: np.ndarray,
    te_s: np.ndarray,
    cfg: ASTCovConfig,
    safe_interval_mask: Optional[np.ndarray] = None,
    ambig_mask_w: Optional[np.ndarray] = None,
    ambig_mask_e: Optional[np.ndarray] = None,
    b7_cache: Optional[Dict[str, object]] = None,
    oracle_offset_ms: Optional[float] = None,
    oracle_drift_ppm: float = 0.0,
    X_gt: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, object]:
    """Unified dispatch for all Section 13 baselines & Section 14 uncertainty controls."""
    cached_off = b7_cache["offset_estimate"] if (b7_cache is not None and safe_interval_mask is None and ambig_mask_w is None and oracle_offset_ms is None) else None
    if method == "B0_DLT_Nearest":
        return triangulate_and_propagate(cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg, alignment_mode="nearest", triangulation_mode="dlt", cov_mode="spatial_only")
    if method == "B1_ConfWeightedDLT_Nearest":
        return _conf_weighted_dlt_nearest(cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg)
    if method == "B2_NonlinearL2_Nearest":
        return triangulate_and_propagate(cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg, alignment_mode="nearest", triangulation_mode="iso_l2", cov_mode="spatial_only")
    if method == "B3_RobustHuber_Nearest":
        return triangulate_and_propagate(cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg, alignment_mode="nearest", triangulation_mode="iso_huber", cov_mode="spatial_only")
    if method == "B4_PracticalAlign_DLT":
        return triangulate_and_propagate(cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg, alignment_mode="practical_interp", triangulation_mode="dlt", cov_mode="spatial_only", precomputed_offset=cached_off)
    if method == "B5_PracticalAlign_HuberNL":
        return triangulate_and_propagate(cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg, alignment_mode="practical_interp", triangulation_mode="iso_huber", cov_mode="spatial_only", precomputed_offset=cached_off)
    if method == "B6_Repo_StrictMatch":
        out = triangulate_and_propagate(cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg, alignment_mode="strict_monotonic", triangulation_mode="iso_l2", cov_mode="spatial_only")
        drop = out["valid"] & (out["reproj_err_px"] > 6.0)
        out["valid"] = out["valid"] & (~drop)
        out["X_3d"][drop] = np.nan
        out["status"][drop] = JointStatus.LOW_CONFIDENCE.value
        return out
    if method in ("B6_PracticalAlign_IsoCovWeightedNL", "B9_Literature_UPoseStyle_Iso"):
        return triangulate_and_propagate(cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg, alignment_mode="practical_interp", triangulation_mode="cov_whitened_huber", cov_mode="spatial_only", precomputed_offset=cached_off)
    if method == "B7_PracticalAlign_GeomIsoUnc":
        return triangulate_and_propagate(cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg, alignment_mode="practical_interp", triangulation_mode="iso_huber", cov_mode="spatial_only")
    if method == "B8_PracticalAlign_TempSmooth":
        out = triangulate_and_propagate(cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg, alignment_mode="practical_interp", triangulation_mode="iso_huber", cov_mode="spatial_only", precomputed_offset=cached_off)
        X, val = out["X_3d"].copy(), out["valid"]
        n, j_cnt, _ = X.shape
        for j in range(j_cnt):
            v = val[:, j]
            in_r, s = False, 0
            for idx in range(n + 1):
                if idx < n and v[idx] and not in_r:
                    s, in_r = idx, True
                elif (idx == n or not v[idx]) and in_r:
                    e = idx
                    if e - s >= 7:
                        win = min(9, (e - s) if (e - s) % 2 == 1 else (e - s) - 1)
                        if win >= 5:
                            for ax in range(3):
                                X[s:e, j, ax] = _savgol_quad(X[s:e, j, ax], window_length=win)
                    in_r = False
        out["X_3d"] = X
        return out

    # Score-only controls operating on EXACT B5/B7 coordinates
    if method in (
        "B10_GeomOnly_Abstention", "B11_ConfOnly_Abstention", "B12_ReprojOnly_Abstention",
        "A0_ASTCov_OnB7Coords", "CTRL_SpatialOnly", "CTRL_TraceMatchedIso",
        "CTRL_DirShuffled", "CTRL_DirRotated90", "CTRL_SpeedOnly",
        "CTRL_GeomOnly", "CTRL_TimeUncOnly", "CTRL_Random", "CTRL_OracleTrueErr",
    ):
        base = b7_cache if b7_cache is not None else run_p1_method("B7_PracticalAlign_GeomIsoUnc", cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg)
        if method == "A0_ASTCov_OnB7Coords":
            return triangulate_and_propagate(
                cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg,
                alignment_mode="practical_interp", cov_mode="ast_cov",
                use_external_X_3d=base["X_3d"], use_external_valid=base["valid"], precomputed_offset=base["offset_estimate"],
            )
        if method in ("CTRL_TraceMatchedIso", "CTRL_DirShuffled", "CTRL_DirRotated90", "CTRL_SpatialOnly"):
            cm = {
                "CTRL_SpatialOnly": "spatial_only",
                "CTRL_TraceMatchedIso": "trace_matched_iso",
                "CTRL_DirShuffled": "dir_shuffled",
                "CTRL_DirRotated90": "dir_rotated90",
            }[method]
            return triangulate_and_propagate(
                cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg,
                alignment_mode="practical_interp", cov_mode=cm,
                use_external_X_3d=base["X_3d"], use_external_valid=base["valid"], precomputed_offset=base["offset_estimate"], rng=rng,
            )

        out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base.items()}
        val = out["valid"]
        if method in ("B10_GeomOnly_Abstention", "CTRL_GeomOnly"):
            s = np.where(val, 1.0 / np.maximum(0.02, np.sin(np.radians(np.clip(out["ray_angle_deg"], 0.5, 90.0)))), np.nan)
        elif method == "B11_ConfOnly_Abstention":
            s = np.where(val, 1.0 - conf_w, np.nan)
        elif method == "B12_ReprojOnly_Abstention":
            s = np.where(val, out["reproj_err_px"], np.nan)
        elif method == "CTRL_SpeedOnly":
            sp = np.linalg.norm(out["vel_w_px_s"], axis=-1) + np.linalg.norm(out["vel_e_px_s"], axis=-1)
            s = np.where(val, sp, np.nan)
        elif method == "CTRL_TimeUncOnly":
            # Pure residual time-offset uncertainty scalar baseline
            off_s = out["offset_estimate"].offset_ms / 1000.0
            _, _, _, dtr = nearest_stream(uv_e, conf_e, val_e, te_s, tw_s, offset_s=off_s)
            s = np.where(val, np.broadcast_to(dtr[:, None], val.shape), np.nan)
        elif method == "CTRL_Random":
            rr = rng if rng is not None else np.random.default_rng(777)
            s = np.where(val, rr.random(val.shape), np.nan)
        elif method == "CTRL_OracleTrueErr":
            assert X_gt is not None, "CTRL_OracleTrueErr requires synthetic X_gt reference"
            s = np.where(val, np.linalg.norm(out["X_3d"] - X_gt, axis=-1), np.nan)
        out["uncertainty_rms"] = s
        return out

    if method == "A1_ASTCov_InOpt":
        return triangulate_and_propagate(cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg, alignment_mode="practical_interp", triangulation_mode="cov_whitened_huber", cov_mode="ast_cov", precomputed_offset=cached_off)
    if method == "A2_ASTCov_Abstention":
        out = triangulate_and_propagate(cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg, alignment_mode="practical_interp", triangulation_mode="cov_whitened_huber", cov_mode="ast_cov", precomputed_offset=cached_off)
        drop = out["valid"] & (out["status"] != JointStatus.VALID.value)
        out["valid_abstained"] = out["valid"] & (~drop)
        return out
    if method == "A3_ASTCov_AssocGated":
        out = triangulate_and_propagate(
            cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg,
            alignment_mode="practical_interp", triangulation_mode="cov_whitened_huber", cov_mode="ast_cov",
            safe_interval_mask=safe_interval_mask, ambig_mask_w=ambig_mask_w, ambig_mask_e=ambig_mask_e,
        )
        drop = out["valid"] & (out["status"] != JointStatus.VALID.value)
        out["valid_abstained"] = out["valid"] & (~drop)
        return out
    if method == "Oracle_TempInterp_HuberNL":
        return triangulate_and_propagate(cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg, alignment_mode="practical_interp", triangulation_mode="iso_huber", cov_mode="spatial_only", oracle_offset_ms=oracle_offset_ms, oracle_drift_ppm=oracle_drift_ppm)
    if method == "Oracle_ASTCov":
        return triangulate_and_propagate(cam_w, cam_e, uv_w, conf_w, val_w, tw_s, uv_e, conf_e, val_e, te_s, cfg, alignment_mode="practical_interp", triangulation_mode="cov_whitened_huber", cov_mode="ast_cov", oracle_offset_ms=oracle_offset_ms, oracle_drift_ppm=oracle_drift_ppm)
    raise ValueError(f"Unknown P1 method: {method}")
