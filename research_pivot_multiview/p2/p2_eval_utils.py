"""Phase P2 — Confirmatory Evaluation Utilities, Unseen Regimes, Cluster Stats & Process RSS."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from typing import Dict, List, Optional, Tuple
import numpy as np

from research_pivot_multiview.p1.config import ASTCovConfig, JointStatus
from research_pivot_multiview.p1.metrics_p1 import compute_risk_at_coverages, paired_trajectory_bootstrap_ci
from research_pivot_multiview.p1.synthetic_p1 import (
    BONE_PAIRS,
    JOINT_NAMES,
    P1ScenarioConfig,
    build_p1_scenarios,
    evaluate_p1_trajectory,
    generate_p1_episode,
    load_p1_camera_pair,
)
from research_pivot_multiview.spatiotemporal_uncertainty import _spearman_rho


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_rss_mb() -> float:
    """Query Windows process WorkingSetSize in MB without adding external packages."""
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
        if ok:
            return float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        pass
    return float("nan")


def build_p2_scenarios(seed: int) -> List[P1ScenarioConfig]:
    """Frozen 19-regime Phase P2 suite: 15 P1 stratified regimes + 4 unseen_p2_chirp regimes."""
    base = build_p1_scenarios(seed)
    unseen = [
        P1ScenarioConfig("S16_UnseenChirp_Async_30_60_Off45ms", 30.0, 60.0, 45.0, pixel_noise_px=1.6, motion_family="unseen_p2_chirp", rig_name="court1_02_18", seed=seed),
        P1ScenarioConfig("S17_UnseenChirp_Drift350ppm_VFR", 30.0, 60.0, 40.0, drift_ppm=350.0, vfr_jitter_ms=5.0, pixel_noise_px=1.6, motion_family="unseen_p2_chirp", rig_name="court1_02_18", seed=seed),
        P1ScenarioConfig("S18_UnseenChirp_HeavyTailStudentT_Async", 30.0, 60.0, 35.0, pixel_noise_px=1.8, outlier_rate=0.05, miscalibrated_conf=True, motion_family="unseen_p2_chirp", rig_name="court5_09_18", seed=seed),
        P1ScenarioConfig("S19_UnseenChirp_Compound_Calib_Missing", 30.0, 60.0, 40.0, pixel_noise_px=1.6, missing_joint_rate=0.20, calib_perturb_px=2.5, motion_family="unseen_p2_chirp", rig_name="court2_01_23", seed=seed),
    ]
    return base + unseen


def generate_p2_episode(cfg: P1ScenarioConfig, duration_s: float = 2.5) -> Dict[str, object]:
    """Generate deterministic P2 episode, adding Student-t (df=3) heavy tails for S18."""
    ep = generate_p1_episode(cfg, duration_s=duration_s)
    if cfg.scenario_id == "S18_UnseenChirp_HeavyTailStudentT_Async":
        # Replace Gaussian noise with unseen heavy-tailed Student-t (df=3) detector noise
        rng = np.random.default_rng(cfg.seed + 7777)
        cam_w_t, cam_e_t = load_p1_camera_pair(cfg.rig_name)
        tw_s, te_rec_s = ep["tw_s"], ep["te_rec_s"]
        te_true_s = te_rec_s - (cfg.offset_true_ms / 1000.0) - (cfg.drift_ppm * 1e-6) * te_rec_s
        X_w = evaluate_p1_trajectory(tw_s, cfg.motion_family, traj_seed=cfg.seed)
        X_e = evaluate_p1_trajectory(te_true_s, cfg.motion_family, traj_seed=cfg.seed)
        uw_c, _ = cam_w_t.project(X_w)
        ue_c, _ = cam_e_t.project(X_e)
        df = 3.0
        scale = cfg.pixel_noise_px * np.sqrt((df - 2.0) / df)
        nw = rng.normal(0.0, scale, size=uw_c.shape) / np.sqrt(rng.chisquare(df, size=uw_c.shape) / df)
        ne = rng.normal(0.0, scale, size=ue_c.shape) / np.sqrt(rng.chisquare(df, size=ue_c.shape) / df)
        ep["uv_w"] = uw_c + nw
        ep["uv_e"] = ue_c + ne
        ep["conf_w"] = np.clip(0.92 - 0.03 * np.linalg.norm(nw, axis=-1), 0.30, 0.99)
        ep["conf_e"] = np.clip(0.92 - 0.03 * np.linalg.norm(ne, axis=-1), 0.30, 0.99)
        ep["valid_w"] = np.ones(ep["conf_w"].shape, dtype=bool)
        ep["valid_e"] = np.ones(ep["conf_e"].shape, dtype=bool)
    return ep


def exact_paired_sign_flip_p(deltas: np.ndarray) -> Tuple[float, float]:
    """Exact randomization p-values over all 2^N sign flips for small cluster counts (N<=12)."""
    d = np.asarray(deltas, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return float("nan"), float("nan")
    obs = float(np.mean(d))
    # All 2^n sign configurations (+1 / -1)
    signs = np.array([[1.0 if ((mask >> i) & 1) else -1.0 for i in range(n)] for mask in range(1 << n)], dtype=np.float64)
    perm_means = signs @ d / float(n)
    p_two = float(np.mean(np.abs(perm_means) >= abs(obs) - 1e-12))
    p_less = float(np.mean(perm_means <= obs + 1e-12))
    return p_two, p_less


def holm_bonferroni_adjust(p_vals: List[float]) -> List[float]:
    """Exact step-down Holm-Bonferroni multiple-comparison adjustment."""
    m = len(p_vals)
    arr = np.asarray(p_vals, dtype=np.float64)
    out = np.full(m, np.nan, dtype=np.float64)
    fin = np.where(np.isfinite(arr))[0]
    if len(fin) == 0:
        return out.tolist()
    order = fin[np.argsort(arr[fin])]
    k_tot = len(order)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, float(arr[idx]) * float(k_tot - rank))
        running_max = max(running_max, adj)
        out[idx] = running_max
    return out.tolist()


def compute_p2_detailed_metrics(
    res: Dict[str, object],
    X_gt: np.ndarray,
    dt_nom_s: float,
    eval_mask: Optional[np.ndarray] = None,
    use_abstained_valid: bool = False,
) -> Dict[str, object]:
    """Complete Section 13, 14, 16, 18 synthetic metrics & strict denominator reconciliation."""
    X = res["X_3d"]
    n, j_cnt, _ = X.shape
    total_attempted = int(n * j_cnt)
    st = res.get("status")
    val_base = res["valid"]
    val_ret = res["valid_abstained"] if (use_abstained_valid and "valid_abstained" in res) else val_base

    if st is not None:
        insuff = int(np.sum(st == JointStatus.INSUFFICIENT_VIEWS.value))
        ambig = int(np.sum(st == JointStatus.AMBIGUOUS_ASSOCIATION.value))
        opt_fail = int(np.sum(st == JointStatus.OPTIMIZATION_FAILED.value))
        geom_deg = int(np.sum(val_base & (st == JointStatus.GEOMETRICALLY_DEGENERATE.value)))
        low_conf = int(np.sum(val_base & ((st == JointStatus.LOW_CONFIDENCE.value) | (st == JointStatus.ABSTAINED.value))))
    else:
        insuff = int(total_attempted - np.sum(val_base))
        ambig, opt_fail, geom_deg, low_conf = 0, 0, 0, 0

    eligible = int(np.sum(val_base))
    unc_abstained = int(np.sum(val_base & (~val_ret)))

    val = val_ret if eval_mask is None else (val_ret & eval_mask)
    retained = int(np.sum(val))
    denom_sub = int(np.sum(eval_mask)) if eval_mask is not None else total_attempted

    if retained == 0:
        return {
            "total_attempted": total_attempted,
            "insufficient_views": insuff,
            "ambiguous_association": ambig,
            "optimization_failed": opt_fail,
            "eligible": eligible,
            "geometrically_degenerate": geom_deg,
            "low_confidence": low_conf,
            "uncertainty_abstained": unc_abstained,
            "retained": 0,
            "overall_coverage": 0.0,
            "conditional_coverage": 0.0,
            "max_achievable_coverage": float(np.sum(val_ret)) / max(1, total_attempted),
            "mpjpe_mm": np.nan, "med_err_mm": np.nan, "rmse_mm": np.nan,
            "p90_err_mm": np.nan, "p95_err_mm": np.nan,
            "axis_x_mae_mm": np.nan, "axis_y_mae_mm": np.nan, "axis_z_mae_mm": np.nan,
            "catastrophic_gt200mm_pct": np.nan, "bone_mae_mm": np.nan, "vel_err_mps": np.nan,
            "spearman_u_err": np.nan, "aurc_mm": np.nan, "excess_aurc_mm": np.nan,
            "risk_25pct_mm": np.nan, "risk_50pct_mm": np.nan, "risk_75pct_mm": np.nan,
            "risk_90pct_mm": np.nan, "risk_100pct_mm": np.nan,
            "cov_at_25mm": np.nan, "cov_at_40mm": np.nan,
            "maha2_mean": np.nan, "nll_3d": np.nan,
            "cov50": np.nan, "cov80": np.nan, "cov90": np.nan, "cov95": np.nan,
            "sharpness_logdet": np.nan, "cov_eig_max_mm": np.nan, "cov_eig_min_mm": np.nan,
            "per_joint_mae_mm": np.full(j_cnt, np.nan),
        }

    ev = X[val] - X_gt[val]
    errs_m = np.linalg.norm(ev, axis=-1)
    errs_mm = errs_m * 1000.0
    per_joint_mae = np.array([
        float(np.mean(np.linalg.norm(X[val[:, j], j] - X_gt[val[:, j], j], axis=-1) * 1000.0)) if np.any(val[:, j]) else np.nan
        for j in range(j_cnt)
    ])

    b_errs = []
    for a, b, true_l in BONE_PAIRS:
        mb = val[:, a] & val[:, b]
        if np.any(mb):
            d = np.linalg.norm(X[mb, a] - X[mb, b], axis=-1)
            b_errs.append(np.abs(d - true_l) * 1000.0)
    bone_mae = float(np.mean(np.concatenate(b_errs))) if b_errs else np.nan

    mv = val[1:] & val[:-1]
    if np.any(mv):
        vel_err = float(np.mean(np.linalg.norm((X[1:][mv] - X[:-1][mv]) - (X_gt[1:][mv] - X_gt[:-1][mv]), axis=-1) / dt_nom_s))
    else:
        vel_err = np.nan

    u_raw = res.get("uncertainty_rms")
    rho, c25, c40 = np.nan, np.nan, np.nan
    rc = {"aurc_mm": np.nan, "excess_aurc_mm": np.nan, "risk_25pct_mm": np.nan, "risk_50pct_mm": np.nan, "risk_75pct_mm": np.nan, "risk_90pct_mm": np.nan, "risk_100pct_mm": np.nan}
    if u_raw is not None:
        uv = u_raw[val]
        if np.all(np.isfinite(uv)) and np.std(uv) > 1e-12:
            rho = float(_spearman_rho(uv, errs_m))
            rc = compute_risk_at_coverages(uv, errs_mm)
            # Deterministic coverage at matched cumulative risk thresholds (25mm / 40mm)
            order = np.argsort(uv)
            cum_r = np.cumsum(errs_mm[order]) / np.arange(1, len(order) + 1)
            cov_grid = np.arange(1, len(order) + 1) / float(len(order))
            ok25 = np.where(cum_r <= 25.0)[0]
            ok40 = np.where(cum_r <= 40.0)[0]
            c25 = float(cov_grid[ok25[-1]]) if len(ok25) else 0.0
            c40 = float(cov_grid[ok40[-1]]) if len(ok40) else 0.0

    cov_arr = res.get("cov_3d")
    maha_mean, nll, cov50, cov80, cov90, cov95, sharp, eig_max_mm, eig_min_mm = (
        np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    )
    if cov_arr is not None:
        Cv = cov_arr[val]
        if np.all(np.isfinite(Cv)):
            C_reg = 0.5 * (Cv + np.swapaxes(Cv, -1, -2)) + 1e-9 * np.eye(3)[None, :, :]
            sign, logdets = np.linalg.slogdet(C_reg)
            ok = sign > 0
            if np.any(ok):
                sol = np.linalg.solve(C_reg[ok], ev[ok, :, None])[..., 0]
                maha2 = np.sum(ev[ok] * sol, axis=-1)
                nlls = 0.5 * (3.0 * np.log(2.0 * np.pi) + logdets[ok] + maha2)
                eigs = np.linalg.eigvalsh(C_reg[ok])
                maha_mean = float(np.mean(maha2))
                nll = float(np.mean(nlls))
                cov50 = float(np.mean(maha2 <= 2.366))
                cov80 = float(np.mean(maha2 <= 4.642))
                cov90 = float(np.mean(maha2 <= 6.251))
                cov95 = float(np.mean(maha2 <= 7.815))
                sharp = float(np.mean(logdets[ok]))
                eig_max_mm = float(np.mean(np.sqrt(np.maximum(0.0, eigs[:, 2]))) * 1000.0)
                eig_min_mm = float(np.mean(np.sqrt(np.maximum(0.0, eigs[:, 0]))) * 1000.0)

    return {
        "total_attempted": total_attempted,
        "insufficient_views": insuff,
        "ambiguous_association": ambig,
        "optimization_failed": opt_fail,
        "eligible": eligible,
        "geometrically_degenerate": geom_deg,
        "low_confidence": low_conf,
        "uncertainty_abstained": unc_abstained,
        "retained": retained,
        "overall_coverage": retained / max(1, total_attempted),
        "conditional_coverage": retained / max(1, eligible),
        "max_achievable_coverage": float(np.sum(val_ret)) / max(1, denom_sub),
        "mpjpe_mm": float(np.mean(errs_mm)),
        "med_err_mm": float(np.median(errs_mm)),
        "rmse_mm": float(np.sqrt(np.mean(errs_mm ** 2))),
        "p90_err_mm": float(np.percentile(errs_mm, 90)),
        "p95_err_mm": float(np.percentile(errs_mm, 95)),
        "axis_x_mae_mm": float(np.mean(np.abs(ev[:, 0])) * 1000.0),
        "axis_y_mae_mm": float(np.mean(np.abs(ev[:, 1])) * 1000.0),
        "axis_z_mae_mm": float(np.mean(np.abs(ev[:, 2])) * 1000.0),
        "catastrophic_gt200mm_pct": float(100.0 * np.mean(errs_mm > 200.0)),
        "bone_mae_mm": bone_mae,
        "vel_err_mps": vel_err,
        "spearman_u_err": rho,
        **rc,
        "cov_at_25mm": c25,
        "cov_at_40mm": c40,
        "maha2_mean": maha_mean,
        "nll_3d": nll,
        "cov50": cov50,
        "cov80": cov80,
        "cov90": cov90,
        "cov95": cov95,
        "sharpness_logdet": sharp,
        "cov_eig_max_mm": eig_max_mm,
        "cov_eig_min_mm": eig_min_mm,
        "per_joint_mae_mm": per_joint_mae,
    }
