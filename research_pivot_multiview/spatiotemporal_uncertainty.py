"""Phase P0 Candidate Method — Anisotropic Spatiotemporal Uncertainty Propagation & Selective Abstention (AST-Cov)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np

from research_pivot_multiview.baselines import (
    _interpolate_view_to_tw,
    dlt_single,
    estimate_offset_via_epipolar,
    project_jac,
)
from research_pivot_multiview.synthetic_benchmark import BONE_PAIRS


def _estimate_2d_velocity(uv: np.ndarray, valid: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """Estimate local 2D image-plane joint velocity (px/s) strictly from observed stream."""
    n, j_cnt, _ = uv.shape
    vel = np.zeros((n, j_cnt, 2), dtype=np.float64)
    for j in range(j_cnt):
        for k in range(n):
            if not valid[k, j]:
                continue
            # Prefer symmetric window when valid neighbors exist, else causal backward diff
            k0 = k - 1 if (k > 0 and valid[k - 1, j] and t_s[k] - t_s[k - 1] <= 0.15) else k
            k1 = k + 1 if (k + 1 < n and valid[k + 1, j] and t_s[k + 1] - t_s[k] <= 0.15) else k
            if k1 > k0 and (t_s[k1] - t_s[k0]) > 1e-6:
                vel[k, j] = (uv[k1, j] - uv[k0, j]) / (t_s[k1] - t_s[k0])
    return vel


def _inv_sqrt_2x2(Sigma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form symmetric inverse & inverse-square-root for 2x2 PD matrix."""
    vals, vecs = np.linalg.eigh(0.5 * (Sigma + Sigma.T))
    vals = np.maximum(vals, 1e-4)
    inv_S = vecs @ np.diag(1.0 / vals) @ vecs.T
    inv_sqrt_S = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
    return inv_S, inv_sqrt_S


def run_ast_cov_triangulation(
    P_w: np.ndarray,
    P_e: np.ndarray,
    uv_w: np.ndarray,
    conf_w: np.ndarray,
    val_w: np.ndarray,
    tw_s: np.ndarray,
    uv_e: np.ndarray,
    conf_e: np.ndarray,
    val_e: np.ndarray,
    te_s: np.ndarray,
    use_interp: bool = True,
    sigma_cal_px: float = 1.5,
    huber_z: float = 2.5,
    oracle_offset_ms: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Anisotropic Spatiotemporal Uncertainty-Aware Two-View Triangulation (AST-Cov).

    Non-oracle practical mode estimates inter-camera offset via epipolar sweep and
    computes observable 2D velocity g_i(t) and timing variance sigma_dt^2 strictly
    from recorded timestamps and cross-view epipolar residuals (never synthetic GT).
    """
    n, j_cnt, _ = uv_w.shape
    X = np.full((n, j_cnt, 3), np.nan)
    valid = np.zeros((n, j_cnt), dtype=bool)
    unc = np.full((n, j_cnt), np.nan)
    cov_3d = np.full((n, j_cnt, 3, 3), np.nan)

    off_s = (oracle_offset_ms / 1000.0) if oracle_offset_ms is not None else (
        estimate_offset_via_epipolar(P_w, P_e, uv_w, val_w, tw_s, uv_e, val_e, te_s) / 1000.0
    )

    vel_w = _estimate_2d_velocity(uv_w, val_w, tw_s)
    vel_e_raw = _estimate_2d_velocity(uv_e, val_e, te_s)

    if use_interp:
        uv_ea, c_ea, v_ea, dt_res = _interpolate_view_to_tw(uv_e, conf_e, val_e, te_s, tw_s, offset_s=off_s)
        # Map velocity to tw grid by nearest frame within te_s
        idx_e = np.clip(np.searchsorted(te_s, tw_s + off_s), 0, len(te_s) - 1)
        vel_ea = vel_e_raw[idx_e]
        # Practical timing residual uncertainty: interpolation residual + estimated offset jitter floor (~6 ms)
        dt_e_med = float(np.median(np.diff(te_s))) if len(te_s) > 1 else (1.0 / 60.0)
        sig_dt_base = max(0.006, 0.35 * dt_e_med)
    else:
        from research_pivot_multiview.baselines import _nearest_view_to_tw
        uv_ea, c_ea, v_ea, dt_res = _nearest_view_to_tw(uv_e, conf_e, val_e, te_s, tw_s, offset_s=off_s)
        idx_e = np.clip(np.searchsorted(te_s, tw_s + off_s), 0, len(te_s) - 1)
        vel_ea = vel_e_raw[idx_e]
        sig_dt_base = 0.012

    for k in range(n):
        # Temporal uncertainty in East stream combines nearest/interp step residual + clock drift allowance
        sig_dt_e = np.hypot(sig_dt_base, 0.5 * dt_res[k]) if np.isfinite(dt_res[k]) else sig_dt_base
        sig_dt_w = 0.003  # reference clock floor

        for j in range(j_cnt):
            if not (val_w[k, j] and v_ea[k, j]):
                continue
            cw = max(0.25, float(conf_w[k, j]))
            ce = max(0.25, float(c_ea[k, j]))
            # Detector spatial sigma bounded conservatively so overconfident outliers remain weighted sensibly
            s_det_w = max(1.2, 3.0 * (1.05 - cw))
            s_det_e = max(1.2, 3.0 * (1.05 - ce))

            gw = vel_w[k, j]
            ge = vel_ea[k, j]

            Sig_w = ((s_det_w ** 2) + (sigma_cal_px ** 2)) * np.eye(2) + (sig_dt_w ** 2) * np.outer(gw, gw)
            Sig_e = ((s_det_e ** 2) + (sigma_cal_px ** 2)) * np.eye(2) + (sig_dt_e ** 2) * np.outer(ge, ge)

            W_w, L_w = _inv_sqrt_2x2(Sig_w)
            W_e, L_e = _inv_sqrt_2x2(Sig_e)

            xk = dlt_single(P_w, uv_w[k, j], P_e, uv_ea[k, j])
            if not np.all(np.isfinite(xk)):
                continue

            # Anisotropically whitened Huber Gauss-Newton iterations
            lam = 1e-3
            ww_h, we_h = 1.0, 1.0
            for _ in range(12):
                pw, Jw = project_jac(P_w, xk)
                pe, Je = project_jac(P_e, xk)
                if not (np.all(np.isfinite(pw)) and np.all(np.isfinite(pe))):
                    break
                rw_w = L_w @ (pw - uv_w[k, j])
                re_w = L_e @ (pe - uv_ea[k, j])
                zw, ze = float(np.linalg.norm(rw_w)), float(np.linalg.norm(re_w))
                ww_h = 1.0 if zw <= huber_z else (huber_z / max(1e-8, zw))
                we_h = 1.0 if ze <= huber_z else (huber_z / max(1e-8, ze))

                J_stk = np.vstack([np.sqrt(ww_h) * (L_w @ Jw), np.sqrt(we_h) * (L_e @ Je)])
                r_stk = np.concatenate([np.sqrt(ww_h) * rw_w, np.sqrt(we_h) * re_w])
                H = J_stk.T @ J_stk + lam * np.eye(3)
                try:
                    step = -np.linalg.solve(H, J_stk.T @ r_stk)
                except np.linalg.LinAlgError:
                    break
                xk = xk + step
                if float(np.linalg.norm(step)) < 1e-5:
                    break

            _, Jw = project_jac(P_w, xk)
            _, Je = project_jac(P_e, xk)
            # Include empirical Mahalanobis residual inflation factor if rays strongly disagree (outlier flag!)
            pw, _ = project_jac(P_w, xk)
            pe, _ = project_jac(P_e, xk)
            if not (np.all(np.isfinite(pw)) and np.all(np.isfinite(pe))):
                continue
            r_tot_sq = 0.5 * (
                float((pw - uv_w[k, j]).T @ W_w @ (pw - uv_w[k, j])) +
                float((pe - uv_ea[k, j]).T @ W_e @ (pe - uv_ea[k, j]))
            )
            scale_inf = max(1.0, r_tot_sq / 2.0)  # DOF=2 Chi-square residual scale

            F_3d = ww_h * (Jw.T @ W_w @ Jw) + we_h * (Je.T @ W_e @ Je) + 1e-6 * np.eye(3)
            Lam_3d = scale_inf * np.linalg.inv(F_3d)
            X[k, j] = xk
            valid[k, j] = True
            cov_3d[k, j] = Lam_3d
            unc[k, j] = float(np.sqrt(np.trace(Lam_3d)))

    return {"X_3d": X, "valid": valid, "uncertainty": unc, "cov_3d": cov_3d}


def _rank_with_ties(x: np.ndarray) -> np.ndarray:
    """Compute average ranks (1-based) handling ties identically to scipy.stats.rankdata."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    s_arr = arr[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_arr[j] == s_arr[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def compute_aurc(uncertainty: np.ndarray, errors: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute Risk-Coverage curve (covs ascending 1/N -> 1.0) and Area Under Risk-Coverage."""
    u = np.asarray(uncertainty, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    m = np.isfinite(u) & np.isfinite(e)
    u, e = u[m], e[m]
    n = len(u)
    if n == 0:
        return float("nan"), np.array([]), np.array([])
    order = np.argsort(u)
    e_sorted = e[order]
    covs = np.arange(1, n + 1, dtype=np.float64) / float(n)
    cum_risk = np.cumsum(e_sorted) / np.arange(1, n + 1, dtype=np.float64)
    return float(np.mean(cum_risk)), covs, cum_risk


def _spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    """Pure-NumPy Spearman rank correlation."""
    ra = _rank_with_ties(a)
    rb = _rank_with_ties(b)
    ra_c = ra - np.mean(ra)
    rb_c = rb - np.mean(rb)
    denom = float(np.sqrt(np.sum(ra_c * ra_c) * np.sum(rb_c * rb_c)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.sum(ra_c * rb_c) / denom)


def compute_uncertainty_and_accuracy_metrics(
    res: Dict[str, np.ndarray],
    X_gt: np.ndarray,
    dt_s: float,
    matched_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute synthetic 3D MPJPE, bone-length MAE, velocity MAE, NLL, 95% coverage, Spearman rho & AURC."""

    X_pred = res["X_3d"]
    val = res["valid"] if matched_mask is None else (res["valid"] & matched_mask)
    n_obs = int(val.sum())
    total_slots = int(val.size)
    if n_obs == 0:
        return {"coverage": 0.0, "mpjpe_mm": np.nan}

    err_vec = X_pred[val] - X_gt[val]
    err_m = np.linalg.norm(err_vec, axis=-1)
    mpjpe_mm = float(np.mean(err_m) * 1000.0)
    med_mm = float(np.median(err_m) * 1000.0)
    p95_mm = float(np.percentile(err_m, 95) * 1000.0)

    # Bone-length error (mm) across valid pairs
    bone_errs = []
    for a, b, true_len in BONE_PAIRS:
        m_ab = val[:, a] & val[:, b]
        if np.any(m_ab):
            d_ab = np.linalg.norm(X_pred[m_ab, a] - X_pred[m_ab, b], axis=-1)
            bone_errs.append(np.abs(d_ab - true_len) * 1000.0)
    bone_mae_mm = float(np.mean(np.concatenate(bone_errs))) if bone_errs else np.nan

    # Temporal velocity error (m/s)
    m_v = val[1:] & val[:-1]
    if np.any(m_v):
        vp = (X_pred[1:][m_v] - X_pred[:-1][m_v]) / dt_s
        vg = (X_gt[1:][m_v] - X_gt[:-1][m_v]) / dt_s
        vel_mae = float(np.mean(np.linalg.norm(vp - vg, axis=-1)))
    else:
        vel_mae = np.nan

    unc_vals = res["uncertainty"][val]
    has_unc = np.all(np.isfinite(unc_vals))
    if has_unc and np.std(unc_vals) > 1e-12:
        rho = _spearman_rho(unc_vals, err_m)
        rho = float(rho) if np.isfinite(rho) else np.nan
        # Risk-Coverage AURC (sort ascending by uncertainty)
        aurc_mm, _, cum_risk = compute_aurc(unc_vals, err_m * 1000.0)
        risk_50_mm = float(cum_risk[max(0, len(cum_risk) // 2 - 1)])
    else:
        rho, aurc_mm, risk_50_mm = np.nan, np.nan, np.nan

    # 3D Gaussian NLL & 95% Chi2(3) ellipsoid coverage (threshold 7.815) where cov_3d is finite
    covs = res["cov_3d"][val]
    has_cov = np.all(np.isfinite(covs))
    if has_cov:
        nlls, in95 = [], []
        for ev, C in zip(err_vec, covs):
            C_reg = 0.5 * (C + C.T) + 1e-9 * np.eye(3)
            sign, logdet = np.linalg.slogdet(C_reg)
            if sign > 0:
                maha2 = float(ev.T @ np.linalg.solve(C_reg, ev))
                nlls.append(0.5 * (3.0 * np.log(2.0 * np.pi) + logdet + maha2))
                in95.append(maha2 <= 7.815)
        nll = float(np.mean(nlls)) if nlls else np.nan
        cov95 = float(np.mean(in95)) if in95 else np.nan
    else:
        nll, cov95 = np.nan, np.nan

    return {
        "n_obs": n_obs,
        "coverage": round(n_obs / max(1, total_slots), 4),
        "mpjpe_mm": round(mpjpe_mm, 2),
        "med_err_mm": round(med_mm, 2),
        "p95_err_mm": round(p95_mm, 2),
        "bone_mae_mm": round(bone_mae_mm, 2) if np.isfinite(bone_mae_mm) else np.nan,
        "vel_err_mps": round(vel_mae, 3) if np.isfinite(vel_mae) else np.nan,
        "spearman_u_err": round(rho, 4) if np.isfinite(rho) else np.nan,
        "aurc_mm": round(aurc_mm, 2) if np.isfinite(aurc_mm) else np.nan,
        "risk_at_50pct_cov_mm": round(risk_50_mm, 2) if np.isfinite(risk_50_mm) else np.nan,
        "nll_3d": round(nll, 3) if np.isfinite(nll) else np.nan,
        "cov_95_ellipsoid": round(cov95, 4) if np.isfinite(cov95) else np.nan,
    }
