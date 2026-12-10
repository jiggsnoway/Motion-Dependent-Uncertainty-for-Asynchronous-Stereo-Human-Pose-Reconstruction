"""Modules 4, 5 & 6 — Vectorized Robust Covariance-Aware Triangulation, 3D Covariance & Abstention."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np

from research_pivot_multiview.p1.camera_model import (
    CameraModel,
    compute_ray_intersection_angles,
)
from research_pivot_multiview.p1.config import ASTCovConfig, JointStatus
from research_pivot_multiview.p1.covariance_model import (
    build_effective_cov_2x2,
    compute_sigma_dt_components_s,
    estimate_2d_velocity_px_s,
)
from research_pivot_multiview.p1.temporal_alignment import (
    OffsetEstimate,
    dlt_batch,
    estimate_temporal_offset,
    interpolate_stream,
    nearest_stream,
    strict_monotonic_stream,
)


def _solve_batched_3x3(H: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Stable Cholesky/solve on (M, 3, 3) PSD matrices with explicit conditioning check."""
    m = H.shape[0]
    x = np.zeros((m, 3), dtype=np.float64)
    ok = np.zeros(m, dtype=bool)
    if m == 0:
        return x, ok
    Hs = 0.5 * (H + np.swapaxes(H, -1, -2))
    det = np.linalg.det(Hs)
    good = np.isfinite(det) & (np.abs(det) > 1e-18)
    if np.any(good):
        try:
            x[good] = np.linalg.solve(Hs[good], b[good, :, None])[..., 0]
            ok[good] = np.all(np.isfinite(x[good]), axis=-1)
        except np.linalg.LinAlgError:
            for i in np.where(good)[0]:
                try:
                    x[i] = np.linalg.solve(Hs[i], b[i])
                    ok[i] = bool(np.all(np.isfinite(x[i])))
                except np.linalg.LinAlgError:
                    ok[i] = False
    return x, ok


def triangulate_and_propagate(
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
    alignment_mode: str = "practical_interp",
    triangulation_mode: str = "cov_whitened_huber",
    cov_mode: str = "ast_cov",
    cov_estimator: Optional[str] = None,
    oracle_offset_ms: Optional[float] = None,
    oracle_drift_ppm: float = 0.0,
    safe_interval_mask: Optional[np.ndarray] = None,
    ambig_mask_w: Optional[np.ndarray] = None,
    ambig_mask_e: Optional[np.ndarray] = None,
    offset_objective: str = "epipolar_plus_bone_cal",
    use_external_X_3d: Optional[np.ndarray] = None,
    use_external_valid: Optional[np.ndarray] = None,
    precomputed_offset: Optional[OffsetEstimate] = None,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, object]:
    """Unified batched solver separating alignment, triangulation weights, 3D covariance, and abstention.

    - Supports `use_external_X_3d` so baseline `A0` evaluates AST-Cov covariance strictly on
      identical coordinates reconstructed by `B7`, isolating uncertainty ranking from accuracy.
    """
    n, j_cnt, _ = uv_w.shape
    cov_est = cov_estimator or cfg.cov_estimator

    # 1. Temporal Alignment (or Oracle on synthetic only)
    if oracle_offset_ms is not None:
        off_est = OffsetEstimate(
            float(oracle_offset_ms), float(oracle_drift_ppm), 1.0, True, False, False, "ORACLE", 0.0, 0.0, 1e3
        )
    elif precomputed_offset is not None:
        off_est = precomputed_offset
    elif alignment_mode in ("nearest", "strict_monotonic", "zero_offset_interp"):
        off_est = OffsetEstimate(0.0, 0.0, cfg.offset_fallback_sigma_ms, False, False, True, "NONE", 0.0, 0.0, 0.0)
    else:
        off_est = estimate_temporal_offset(
            cam_w, cam_e, uv_w, val_w, tw_s, uv_e, val_e, te_s,
            objective_mode=offset_objective,
            search_range_ms=(cfg.offset_search_min_ms, cfg.offset_search_max_ms),
            coarse_step_ms=cfg.offset_coarse_step_ms,
            fine_step_ms=cfg.offset_fine_step_ms,
            sig_gain=cfg.offset_sig_gain,
            min_speed_px_s=cfg.offset_min_speed_px_s,
            fallback_sigma_ms=cfg.offset_fallback_sigma_ms,
            safe_interval_mask=safe_interval_mask,
            ambig_mask_w=ambig_mask_w,
        )

    off_s = off_est.offset_ms / 1000.0
    if alignment_mode == "nearest":
        uv_ea, c_ea, v_ea, dt_res = nearest_stream(uv_e, conf_e, val_e, te_s, tw_s, offset_s=off_s, max_gap_s=cfg.max_interp_gap_s)
    elif alignment_mode == "strict_monotonic":
        uv_ea, c_ea, v_ea, dt_res = strict_monotonic_stream(uv_e, conf_e, val_e, te_s, tw_s, offset_ms=off_est.offset_ms)
    else:
        uv_ea, c_ea, v_ea, dt_res = interpolate_stream(
            uv_e, conf_e, val_e, te_s, tw_s, offset_s=off_s, drift_ppm=off_est.drift_ppm,
            safe_interval_mask=safe_interval_mask, max_gap_s=cfg.max_interp_gap_s,
        )

    # 2. Apparent 2D joint velocities (px/s) strictly from observable streams
    vel_w, _ = estimate_2d_velocity_px_s(uv_w, val_w, tw_s, max_gap_s=cfg.vel_max_gap_s)
    vel_e_raw, _ = estimate_2d_velocity_px_s(uv_e, val_e, te_s, max_gap_s=cfg.vel_max_gap_s)
    idx_e = np.clip(np.searchsorted(te_s, tw_s * (1.0 + off_est.drift_ppm * 1e-6) + off_s), 0, max(0, len(te_s) - 1))
    vel_ea = vel_e_raw[idx_e]

    dt_e_step = float(np.median(np.diff(te_s))) if len(te_s) > 1 else (1.0 / 60.0)
    sig_dt_w, sig_dt_e = compute_sigma_dt_components_s(dt_res, dt_e_step, off_est.sigma_offset_ms, cfg)
    sig_dt_w_grid = np.broadcast_to(sig_dt_w[:, None], (n, j_cnt))
    sig_dt_e_grid = np.broadcast_to(sig_dt_e[:, None], (n, j_cnt))

    Sig_w, Sinv_w, Sisq_w = build_effective_cov_2x2(conf_w, vel_w, sig_dt_w_grid, cfg, mode=cov_mode, rng=rng)
    Sig_e, Sinv_e, Sisq_e = build_effective_cov_2x2(c_ea, vel_ea, sig_dt_e_grid, cfg, mode=cov_mode, rng=rng)

    # 3. Pairwise eligibility
    both_obs = val_w & v_ea & (conf_w >= cfg.min_confidence) & (c_ea >= cfg.min_confidence)
    if ambig_mask_w is not None:
        ambig_grid = np.broadcast_to(ambig_mask_w[:, None], (n, j_cnt))
    else:
        ambig_grid = np.zeros((n, j_cnt), dtype=bool)
    if ambig_mask_e is not None:
        ambig_grid = ambig_grid | np.broadcast_to(ambig_mask_e[idx_e, None], (n, j_cnt))

    pair_mask = both_obs & (~ambig_grid)

    # 4. Batched 3D Triangulation (unless external X_3d supplied for A0 isolated scoring)
    if use_external_X_3d is not None:
        X = use_external_X_3d.copy()
        tri_valid = (use_external_valid.copy() if use_external_valid is not None else np.all(np.isfinite(X), axis=-1)) & pair_mask
    else:
        uw_und = cam_w.undistort_points(uv_w)
        ue_und = cam_e.undistort_points(uv_ea)
        X = np.full((n, j_cnt, 3), np.nan, dtype=np.float64)
        idx_r, idx_c = np.where(pair_mask)
        if len(idx_r) > 0:
            X0 = dlt_batch(cam_w.P, uw_und[idx_r, idx_c], cam_e.P, ue_und[idx_r, idx_c])
            ok_init = np.all(np.isfinite(X0), axis=-1)
            idx_r = idx_r[ok_init]
            idx_c = idx_c[ok_init]
            Xk = X0[ok_init]

            if triangulation_mode != "dlt" and len(Xk) > 0:
                if triangulation_mode in ("iso_l2", "iso_huber"):
                    # Spatial-only isotropic unit inverse weight (scalar px residual)
                    Lw = np.broadcast_to(np.eye(2)[None, :, :], (len(Xk), 2, 2))
                    Le = Lw
                else:
                    Lw = Sisq_w[idx_r, idx_c]
                    Le = Sisq_e[idx_r, idx_c]

                z_delta = cfg.huber_z_delta if "huber" in triangulation_mode or "whitened" in triangulation_mode else 1e9
                uw_t = uv_w[idx_r, idx_c]
                ue_t = uv_ea[idx_r, idx_c]
                lam = 1e-3
                for _ in range(cfg.max_lm_iters):
                    pw, Jw, posw = cam_w.project_and_jacobian(Xk)
                    pe, Je, pose = cam_e.project_and_jacobian(Xk)
                    ok_p = posw & pose & np.all(np.isfinite(pw), axis=-1) & np.all(np.isfinite(pe), axis=-1)
                    if not np.any(ok_p):
                        break
                    rw = pw - uw_t
                    re = pe - ue_t
                    rww = np.einsum("nij,nj->ni", Lw, rw)
                    rew = np.einsum("nij,nj->ni", Le, re)
                    nw = np.linalg.norm(rww, axis=-1)
                    ne = np.linalg.norm(rew, axis=-1)
                    ww = np.where(nw <= z_delta, 1.0, z_delta / np.maximum(1e-8, nw))
                    we = np.where(ne <= z_delta, 1.0, z_delta / np.maximum(1e-8, ne))

                    Jw_w = np.einsum("nij,njk->nik", Lw, Jw)
                    Je_w = np.einsum("nij,njk->nik", Le, Je)
                    H = (
                        ww[:, None, None] * np.einsum("nji,njk->nik", Jw_w, Jw_w)
                        + we[:, None, None] * np.einsum("nji,njk->nik", Je_w, Je_w)
                        + lam * np.eye(3)[None, :, :]
                    )
                    g = (
                        ww[:, None] * np.einsum("nji,nj->ni", Jw_w, rww)
                        + we[:, None] * np.einsum("nji,nj->ni", Je_w, rew)
                    )
                    step, s_ok = _solve_batched_3x3(H, -g)
                    upd = ok_p & s_ok
                    Xk[upd] = Xk[upd] + step[upd]
                    if np.all(np.linalg.norm(step[upd], axis=-1) < 1e-5):
                        break

            # Positive depth check in both cameras
            _, posw_f = cam_w.project(Xk)
            _, pose_f = cam_e.project(Xk)
            fin = np.all(np.isfinite(Xk), axis=-1) & posw_f & pose_f
            X[idx_r[fin], idx_c[fin]] = Xk[fin]

        tri_valid = pair_mask & np.all(np.isfinite(X), axis=-1)

    # 5. Reprojection residuals, Ray Angles, Local Fisher Information & 3D Covariance
    reproj_err = np.full((n, j_cnt), np.nan, dtype=np.float64)
    ray_angle = compute_ray_intersection_angles(cam_w, cam_e, X)
    cov_3d = np.full((n, j_cnt, 3, 3), np.nan, dtype=np.float64)
    cond_H = np.full((n, j_cnt), np.nan, dtype=np.float64)
    max_eig = np.full((n, j_cnt), np.nan, dtype=np.float64)
    unc_rms = np.full((n, j_cnt), np.nan, dtype=np.float64)
    ellip_vol = np.full((n, j_cnt), np.nan, dtype=np.float64)
    weak_dir = np.full((n, j_cnt, 3), np.nan, dtype=np.float64)
    status = np.full((n, j_cnt), JointStatus.INSUFFICIENT_VIEWS.value, dtype=object)

    status[ambig_grid] = JointStatus.AMBIGUOUS_ASSOCIATION.value
    opt_failed = pair_mask & (~tri_valid)
    status[opt_failed] = JointStatus.OPTIMIZATION_FAILED.value

    vr, vc = np.where(tri_valid)
    if len(vr) > 0:
        Xv = X[vr, vc]
        pw, Jw, posw = cam_w.project_and_jacobian(Xv)
        pe, Je, pose = cam_e.project_and_jacobian(Xv)
        rw = pw - uv_w[vr, vc]
        re = pe - uv_ea[vr, vc]
        rmw = np.linalg.norm(rw, axis=-1)
        rme = np.linalg.norm(re, axis=-1)
        reproj_err[vr, vc] = 0.5 * (rmw + rme)

        # Whitened residuals for Huber influence weighting & residual check
        Lwm = Sisq_w[vr, vc]
        Lem = Sisq_e[vr, vc]
        Sinv_wm = Sinv_w[vr, vc]
        Sinv_em = Sinv_e[vr, vc]
        zw = np.linalg.norm(np.einsum("nij,nj->ni", Lwm, rw), axis=-1)
        ze = np.linalg.norm(np.einsum("nij,nj->ni", Lem, re), axis=-1)
        ww_h = np.where(zw <= cfg.huber_z_delta, 1.0, cfg.huber_z_delta / np.maximum(1e-8, zw))
        we_h = np.where(ze <= cfg.huber_z_delta, 1.0, cfg.huber_z_delta / np.maximum(1e-8, ze))

        # Local Fisher information matrix H = sum_i w_i J_i^T Sigma_eff_i^-1 J_i
        Hw_j = np.einsum("nji,njk,nkl->nil", Jw, Sinv_wm, Jw)
        He_j = np.einsum("nji,njk,nkl->nil", Je, Sinv_em, Je)
        Hm = ww_h[:, None, None] * Hw_j + we_h[:, None, None] * He_j
        Hm = 0.5 * (Hm + np.swapaxes(Hm, -1, -2))

        eigs_H, vecs_H = np.linalg.eigh(Hm)  # ascending eigenvalues
        l_min_H = np.maximum(0.0, eigs_H[:, 0])
        l_max_H = np.maximum(1e-12, eigs_H[:, 2])
        cnd = l_max_H / np.maximum(1e-12, l_min_H)
        cond_H[vr, vc] = cnd

        # Eigenvector of weakest observability (smallest eigenvalue of H)
        weak_dir[vr, vc] = vecs_H[:, :, 0]

        # Regularized SPD covariance inversion with explicit floor (never pseudoinverse-zero unobservable dir)
        eigs_safe = np.maximum(1e-8, eigs_H)
        H_inv = np.einsum("nik,nk,njk->nij", vecs_H, 1.0 / eigs_safe, vecs_H)
        H_inv = 0.5 * (H_inv + np.swapaxes(H_inv, -1, -2))

        # Four posterior scaling options evaluated in Module 5
        chi2 = ww_h * (zw * zw) + we_h * (ze * ze)
        # Note DOF=4-3=1, high variance; floor at 1.0 so near-zero residual never implies 0 uncertainty
        s_res_arr = np.clip(chi2 / 2.0, 1.0, 25.0)

        if cov_est == "COV_FixedFisher":
            Cov_m = H_inv
        elif cov_est == "COV_DevCalibrated":
            Cov_m = cfg.cov_global_scale * H_inv
        elif cov_est == "COV_ResidualScaled":
            Cov_m = cfg.cov_global_scale * s_res_arr[:, None, None] * H_inv
        elif cov_est == "COV_SandwichIRLS":
            # Robust Huber sandwich estimator: H_rob^-1 (B) H_rob^-1 where B combines prior + squared score residual
            gw = np.einsum("nji,njk,nk->ni", Jw, Sinv_wm, rw) * ww_h[:, None]
            ge = np.einsum("nji,njk,nk->ni", Je, Sinv_em, re) * we_h[:, None]
            meat = Hm + 0.5 * (np.einsum("ni,nj->nij", gw, gw) + np.einsum("ni,nj->nij", ge, ge))
            Cov_m = cfg.cov_global_scale * np.einsum("nij,njk,nkl->nil", H_inv, meat, H_inv)
        else:
            raise ValueError(f"Unknown cov_estimator: {cov_est}")

        # Enforce exact symmetry & PSD floor
        Cov_m = 0.5 * (Cov_m + np.swapaxes(Cov_m, -1, -2))
        ec, vc_e = np.linalg.eigh(Cov_m)
        ec = np.maximum(cfg.eig_floor ** 2, ec)
        Cov_m = np.einsum("nik,nk,njk->nij", vc_e, ec, vc_e)
        Cov_m = 0.5 * (Cov_m + np.swapaxes(Cov_m, -1, -2))

        cov_3d[vr, vc] = Cov_m
        max_eig[vr, vc] = np.sqrt(ec[:, 2])
        unc_rms[vr, vc] = np.sqrt(np.sum(ec, axis=-1))
        ellip_vol[vr, vc] = (4.0 / 3.0) * np.pi * np.sqrt(np.prod(ec, axis=-1))

        # Status classification separating hard invalidity, geometric degeneracy & confidence
        ang_v = ray_angle[vr, vc]
        rep_v = reproj_err[vr, vc]
        degen = (~np.isfinite(ang_v)) | (ang_v < cfg.min_ray_angle_deg) | (cnd > cfg.max_cond_H) | (~posw) | (~pose)
        high_rep = rep_v > cfg.max_reproj_valid_px
        st_arr = np.full(len(vr), JointStatus.VALID.value, dtype=object)
        st_arr[high_rep] = JointStatus.LOW_CONFIDENCE.value
        st_arr[degen] = JointStatus.GEOMETRICALLY_DEGENERATE.value
        status[vr, vc] = st_arr

    return {
        "X_3d": X,
        "valid": tri_valid,
        "status": status,
        "uncertainty_rms": unc_rms,
        "uncertainty_max_eig": max_eig,
        "uncertainty_vol": ellip_vol,
        "cov_3d": cov_3d,
        "cond_H": cond_H,
        "weak_dir": weak_dir,
        "ray_angle_deg": ray_angle,
        "reproj_err_px": reproj_err,
        "offset_estimate": off_est,
        "vel_w_px_s": vel_w,
        "vel_e_px_s": vel_ea,
    }
