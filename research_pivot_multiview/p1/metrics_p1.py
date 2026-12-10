"""Section 16 & 18 Metrics — Selective Risk-Coverage (Common & Full Support), Calibration & Trajectory CIs."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from research_pivot_multiview.p1.synthetic_p1 import BONE_PAIRS
from research_pivot_multiview.spatiotemporal_uncertainty import _spearman_rho, compute_aurc


def compute_risk_at_coverages(
    unc: np.ndarray, errs_mm: np.ndarray, levels: Tuple[float, ...] = (0.25, 0.50, 0.75, 0.90, 1.00)
) -> Dict[str, float]:
    """Compute selective risk (mean error in mm) at explicit fractional coverage targets."""
    aurc, covs, risks = compute_aurc(unc, errs_mm)
    if len(covs) == 0:
        return {"aurc_mm": np.nan, "excess_aurc_mm": np.nan, **{f"risk_{int(c*100)}pct_mm": np.nan for c in levels}}
    _, _, opt_risks = compute_aurc(errs_mm, errs_mm)  # oracle error ordering gives optimal lower envelope
    opt_aurc = float(np.mean(opt_risks))
    res = {"aurc_mm": float(aurc), "excess_aurc_mm": float(aurc - opt_aurc)}
    for c in levels:
        idx = int(np.argmin(np.abs(covs - c)))
        res[f"risk_{int(c*100)}pct_mm"] = float(risks[idx])
    return res


def compute_trajectory_metrics(
    res: Dict[str, object],
    X_gt: np.ndarray,
    dt_nom_s: float,
    eval_mask: Optional[np.ndarray] = None,
    catastrophic_thresh_mm: float = 200.0,
) -> Dict[str, float]:
    """Evaluate reconstruction, calibration, and Risk-Coverage on an explicit population mask."""
    X = res["X_3d"]
    val_raw = res["valid"]
    val = val_raw if eval_mask is None else (val_raw & eval_mask)
    total_attempted = int(X.shape[0] * X.shape[1])
    retained = int(np.sum(val))
    if retained == 0:
        return {
            "total_attempted": total_attempted,
            "retained": 0,
            "coverage": 0.0,
            "mpjpe_mm": np.nan,
            "med_err_mm": np.nan,
            "p95_err_mm": np.nan,
            "catastrophic_gt200mm_pct": np.nan,
            "bone_mae_mm": np.nan,
            "vel_err_mps": np.nan,
            "spearman_u_err": np.nan,
            "aurc_mm": np.nan,
            "excess_aurc_mm": np.nan,
            "risk_25pct_mm": np.nan,
            "risk_50pct_mm": np.nan,
            "risk_75pct_mm": np.nan,
            "risk_90pct_mm": np.nan,
            "risk_100pct_mm": np.nan,
            "maha2_mean": np.nan,
            "nll_3d": np.nan,
            "cov50": np.nan,
            "cov80": np.nan,
            "cov90": np.nan,
            "cov95": np.nan,
            "sharpness_logdet": np.nan,
        }

    ev = X[val] - X_gt[val]
    errs_m = np.linalg.norm(ev, axis=-1)
    errs_mm = errs_m * 1000.0
    mpjpe = float(np.mean(errs_mm))
    med_e = float(np.median(errs_mm))
    p95_e = float(np.percentile(errs_mm, 95))
    cat_pct = float(100.0 * np.mean(errs_mm > catastrophic_thresh_mm))

    b_errs = []
    for a, b, true_l in BONE_PAIRS:
        mb = val[:, a] & val[:, b]
        if np.any(mb):
            d = np.linalg.norm(X[mb, a] - X[mb, b], axis=-1)
            b_errs.append(np.abs(d - true_l) * 1000.0)
    bone_mae = float(np.mean(np.concatenate(b_errs))) if b_errs else np.nan

    mv = val[1:] & val[:-1]
    if np.any(mv):
        vp = (X[1:][mv] - X[:-1][mv]) / dt_nom_s
        vg = (X_gt[1:][mv] - X_gt[:-1][mv]) / dt_nom_s
        vel_err = float(np.mean(np.linalg.norm(vp - vg, axis=-1)))
    else:
        vel_err = np.nan

    u_raw = res.get("uncertainty_rms")
    rho = np.nan
    rc = {"aurc_mm": np.nan, "excess_aurc_mm": np.nan, "risk_25pct_mm": np.nan, "risk_50pct_mm": np.nan, "risk_75pct_mm": np.nan, "risk_90pct_mm": np.nan, "risk_100pct_mm": np.nan}
    if u_raw is not None:
        uv = u_raw[val]
        if np.all(np.isfinite(uv)) and np.std(uv) > 1e-12:
            rho = _spearman_rho(uv, errs_m)
            rc = compute_risk_at_coverages(uv, errs_mm)

    # Full 3D Gaussian probabilistic calibration against Chi2(3) critical values:
    # df=3 thresholds: 50%=2.366, 80%=4.642, 90%=6.251, 95%=7.815
    cov_arr = res.get("cov_3d")
    maha_mean, nll, c50, c80, c90, c95, sharp = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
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
                maha_mean = float(np.mean(maha2))
                nll = float(np.mean(nlls))
                c50 = float(np.mean(maha2 <= 2.366))
                c80 = float(np.mean(maha2 <= 4.642))
                c90 = float(np.mean(maha2 <= 6.251))
                c95 = float(np.mean(maha2 <= 7.815))
                sharp = float(np.mean(logdets[ok]))

    return {
        "total_attempted": total_attempted,
        "retained": retained,
        "coverage": retained / max(1, total_attempted),
        "mpjpe_mm": mpjpe,
        "med_err_mm": med_e,
        "p95_err_mm": p95_e,
        "catastrophic_gt200mm_pct": cat_pct,
        "bone_mae_mm": bone_mae,
        "vel_err_mps": vel_err,
        "spearman_u_err": float(rho) if np.isfinite(rho) else np.nan,
        **rc,
        "maha2_mean": maha_mean,
        "nll_3d": nll,
        "cov50": c50,
        "cov80": c80,
        "cov90": c90,
        "cov95": c95,
        "sharpness_logdet": sharp,
    }


def paired_trajectory_bootstrap_ci(
    vals_a: List[float], vals_b: List[float], n_boot: int = 2000, seed: int = 42
) -> Dict[str, float]:
    """Trajectory-level paired delta (A - B) mean and 95% bootstrap CI (never frame-level IID!)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    n = len(a)
    if n < 2:
        return {"n_traj": int(n), "mean_delta": float(np.mean(a - b)) if n == 1 else np.nan, "ci95_lo": np.nan, "ci95_hi": np.nan, "frac_a_better_lt0": np.nan}
    deltas = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(deltas[idx], axis=1)
    return {
        "n_traj": int(n),
        "mean_delta": float(np.mean(deltas)),
        "ci95_lo": float(np.percentile(boot_means, 2.5)),
        "ci95_hi": float(np.percentile(boot_means, 97.5)),
        "frac_a_better_lt0": float(np.mean(deltas < 0.0)),
    }
