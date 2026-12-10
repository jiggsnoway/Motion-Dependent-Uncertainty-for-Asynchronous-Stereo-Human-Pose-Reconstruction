"""Module 3 — Effective Observation Covariance & Mandatory Uncertainty Controls."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np

from research_pivot_multiview.p1.config import ASTCovConfig


def estimate_2d_velocity_px_s(
    uv: np.ndarray, valid: np.ndarray, t_s: np.ndarray, max_gap_s: float = 0.12
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate local 2D image-plane velocity (px/s) strictly from observed stream.

    Returns (vel (N, J, 2), dt_vel_s (N, J) where dt_vel_s gives temporal span used).
    """
    n, j_cnt, _ = uv.shape
    vel = np.zeros((n, j_cnt, 2), dtype=np.float64)
    dt_span = np.full((n, j_cnt), np.nan, dtype=np.float64)
    for j in range(j_cnt):
        for k in range(n):
            if not valid[k, j]:
                continue
            k0 = k - 1 if (k > 0 and valid[k - 1, j] and (t_s[k] - t_s[k - 1]) <= max_gap_s) else k
            k1 = k + 1 if (k + 1 < n and valid[k + 1, j] and (t_s[k + 1] - t_s[k]) <= max_gap_s) else k
            if k1 > k0:
                dt = float(t_s[k1] - t_s[k0])
                if dt > 1e-6:
                    vel[k, j] = (uv[k1, j] - uv[k0, j]) / dt
                    dt_span[k, j] = dt
    return vel, dt_span


def detector_sigma_px(conf: np.ndarray, cfg: ASTCovConfig) -> np.ndarray:
    """Monotonic bounded confidence-to-std mapping (never assumes conf is probability/variance)."""
    c = np.clip(np.asarray(conf, dtype=np.float64), 0.10, 1.0)
    return cfg.sigma_det_base_px + cfg.sigma_det_conf_slope_px * (1.0 - c)


def compute_sigma_dt_components_s(
    dt_res_e_s: np.ndarray,
    dt_e_step_s: float,
    sigma_offset_est_ms: float,
    cfg: ASTCovConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decompose timing uncertainty (s) for W and E views into offset + quantization + interp terms."""
    sig_off_s = float(sigma_offset_est_ms) / 1000.0
    # Quantization/interp variance in E (triangular bridge variance ~ (dt_step^2)/12 at midpoint)
    dt_r = np.where(np.isfinite(dt_res_e_s), dt_res_e_s, 0.5 * dt_e_step_s)
    sig_interp_e = 0.35 * np.hypot(dt_e_step_s, dt_r)
    sig_dt_e = np.sqrt(cfg.sigma_dt_floor_s ** 2 + sig_interp_e ** 2 + 0.5 * (sig_off_s ** 2))
    sig_dt_w = np.full_like(sig_dt_e, np.hypot(cfg.sigma_dt_floor_s, 0.5 * sig_off_s))
    return sig_dt_w, sig_dt_e


def build_effective_cov_2x2(
    conf: np.ndarray,
    vel_px_s: np.ndarray,
    sigma_dt_s: np.ndarray,
    cfg: ASTCovConfig,
    mode: str = "ast_cov",
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct (..., 2, 2) observation covariance matrices for one view.

    Modes (all unit-consistent px^2):
    - `ast_cov`: Sigma_det(conf) + Sigma_cal + sigma_dt^2 * (g g^T)
    - `spatial_only`: Sigma_det(conf) + Sigma_cal  (no temporal term)
    - `trace_matched_iso`: Sigma_det(conf) + Sigma_cal + 0.5 * sigma_dt^2 * ||g||^2 * I_2
    - `dir_shuffled`: preserves exact eigenvalues of ast_cov, randomizes g direction across valid joints
    - `dir_rotated90`: preserves exact eigenvalues of ast_cov, rotates g by 90 degrees (orthogonal test)
    Returns (Sigma (..., 2, 2), Sigma_inv (..., 2, 2), Sigma_inv_sqrt (..., 2, 2)).
    """
    c_arr = np.asarray(conf, dtype=np.float64)
    g_arr = np.asarray(vel_px_s, dtype=np.float64)
    sdt = np.asarray(sigma_dt_s, dtype=np.float64)
    orig = c_arr.shape
    m = c_arr.size

    cf = c_arr.reshape(m)
    gf = g_arr.reshape(m, 2)
    sdt_f = np.broadcast_to(sdt, orig).reshape(m)

    sig_s2 = detector_sigma_px(cf, cfg) ** 2 + (cfg.sigma_cal_px ** 2)
    S = np.zeros((m, 2, 2), dtype=np.float64)
    S[:, 0, 0] = sig_s2
    S[:, 1, 1] = sig_s2

    g_dir = gf.copy()
    g_norm = np.linalg.norm(g_dir, axis=-1, keepdims=True)
    if mode == "dir_shuffled":
        if rng is None:
            rng = np.random.default_rng(12345)
        angles = rng.uniform(0.0, 2.0 * np.pi, size=m)
        g_dir = g_norm * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    elif mode == "dir_rotated90":
        g_dir = np.stack([-gf[:, 1], gf[:, 0]], axis=-1)

    if mode in ("ast_cov", "dir_shuffled", "dir_rotated90"):
        outer = g_dir[:, :, None] * g_dir[:, None, :]
        S += (sdt_f ** 2)[:, None, None] * outer
    elif mode == "trace_matched_iso":
        half_trace = 0.5 * (sdt_f ** 2) * (g_norm[:, 0] ** 2)
        S[:, 0, 0] += half_trace
        S[:, 1, 1] += half_trace
    elif mode == "spatial_only":
        pass
    else:
        raise ValueError(f"Unknown covariance mode: {mode}")

    # Analytical symmetric 2x2 inverse and inverse-square-root via eigendecomposition
    tr = 0.5 * (S[:, 0, 0] + S[:, 1, 1])
    df = 0.5 * (S[:, 0, 0] - S[:, 1, 1])
    b = S[:, 0, 1]
    rad = np.sqrt(df * df + b * b)
    l1 = np.maximum(1e-4, tr + rad)
    l2 = np.maximum(1e-4, tr - rad)
    # Orthonormal eigenvectors of symmetric 2x2 [[a,b],[b,c]]
    ang = 0.5 * np.arctan2(2.0 * b, S[:, 0, 0] - S[:, 1, 1])
    ca, sa = np.cos(ang), np.sin(ang)
    # Q = [[ca, -sa], [sa, ca]]; verify l1 corresponds to theta column
    q00 = ca
    q10 = sa
    q01 = -sa
    q11 = ca

    inv_l1, inv_l2 = 1.0 / l1, 1.0 / l2
    isq_l1, isq_l2 = 1.0 / np.sqrt(l1), 1.0 / np.sqrt(l2)

    S_inv = np.empty_like(S)
    S_inv[:, 0, 0] = q00 * q00 * inv_l1 + q01 * q01 * inv_l2
    S_inv[:, 0, 1] = q00 * q10 * inv_l1 + q01 * q11 * inv_l2
    S_inv[:, 1, 0] = S_inv[:, 0, 1]
    S_inv[:, 1, 1] = q10 * q10 * inv_l1 + q11 * q11 * inv_l2

    S_isq = np.empty_like(S)
    S_isq[:, 0, 0] = q00 * q00 * isq_l1 + q01 * q01 * isq_l2
    S_isq[:, 0, 1] = q00 * q10 * isq_l1 + q01 * q11 * isq_l2
    S_isq[:, 1, 0] = S_isq[:, 0, 1]
    S_isq[:, 1, 1] = q10 * q10 * isq_l1 + q11 * q11 * isq_l2

    return S.reshape(*orig, 2, 2), S_inv.reshape(*orig, 2, 2), S_isq.reshape(*orig, 2, 2)


def build_correlated_4x4_cov(
    Sig_w_spatial: np.ndarray,
    Sig_e_spatial: np.ndarray,
    g_w: np.ndarray,
    g_e: np.ndarray,
    sigma_off_s: float,
    sigma_jitter_w_s: float,
    sigma_jitter_e_s: float,
) -> np.ndarray:
    """Full 4x4 joint [W_u, W_v, E_u, E_v] covariance capturing shared clock-offset correlation.

    Used to bound/compare the block-diagonal 2x2 assumption when shared offset uncertainty correlates
    W and E along [-g_w, +g_e] or relative timing shift.
    """
    S4 = np.zeros((4, 4), dtype=np.float64)
    S4[:2, :2] = Sig_w_spatial + (sigma_jitter_w_s ** 2) * np.outer(g_w, g_w)
    S4[2:, 2:] = Sig_e_spatial + (sigma_jitter_e_s ** 2) * np.outer(g_e, g_e)
    # Shared relative clock offset uncertainty perturbs E at fixed W (or equivalently -0.5 g_w, +0.5 g_e symmetric gauge)
    g_joint = np.concatenate([-0.5 * g_w, 0.5 * g_e])
    S4 += (sigma_off_s ** 2) * np.outer(g_joint, g_joint)
    return S4
