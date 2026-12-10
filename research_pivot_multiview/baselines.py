"""Phase P0 — Fair, Non-Weakened Multi-View Triangulation Baselines B0-B8."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np

from src.triangulation.strict_stereo_matching import match_strict_monotonic_greedy


def _savgol_quad(y: np.ndarray, window_length: int) -> np.ndarray:
    """Pure-NumPy Savitzky-Golay degree-2 filter with boundary polynomial fits."""
    n = int(len(y))
    w = int(window_length)
    if w % 2 == 0:
        w -= 1
    if w < 5 or n < w:
        return y.copy()
    half = w // 2
    x_win = np.arange(-half, half + 1, dtype=np.float64)
    V = np.vstack([np.ones_like(x_win), x_win, x_win ** 2]).T  # (w, 3)
    pinv = np.linalg.pinv(V)
    weights_center = pinv[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(half, n - half):
        out[i] = float(np.dot(weights_center, y[i - half : i + half + 1]))
    # Fit degree-2 polynomial directly at start and end edges
    c_start = pinv @ y[:w]
    for i in range(half):
        dx = float(i - half)
        out[i] = float(c_start[0] + c_start[1] * dx + c_start[2] * dx * dx)
    c_end = pinv @ y[n - w :]
    for k in range(half):
        i = n - half + k
        dx = float(k + 1)
        out[i] = float(c_end[0] + c_end[1] * dx + c_end[2] * dx * dx)
    return out


def dlt_single(P_w: np.ndarray, uv_w: np.ndarray, P_e: np.ndarray, uv_e: np.ndarray, w_w: float = 1.0, w_e: float = 1.0) -> np.ndarray:
    """Weighted homogeneous DLT triangulation for one 3D point."""
    A = np.zeros((4, 4), dtype=np.float64)
    A[0] = w_w * (uv_w[0] * P_w[2] - P_w[0])
    A[1] = w_w * (uv_w[1] * P_w[2] - P_w[1])
    A[2] = w_e * (uv_e[0] * P_e[2] - P_e[0])
    A[3] = w_e * (uv_e[1] * P_e[2] - P_e[1])
    _, _, vt = np.linalg.svd(A)
    Xh = vt[-1]
    if abs(Xh[3]) < 1e-12:
        return np.full(3, np.nan)
    return Xh[:3] / Xh[3]


def project_jac(P: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return projected (u, v) and 2x3 Jacobian d[u,v]/dX."""
    Xh = np.append(X, 1.0)
    p = P @ Xh
    if p[2] <= 1e-4:
        return np.array([np.nan, np.nan]), np.zeros((2, 3))
    u, v = p[0] / p[2], p[1] / p[2]
    J = np.zeros((2, 3), dtype=np.float64)
    J[0] = (p[2] * P[0, :3] - p[0] * P[2, :3]) / (p[2] ** 2)
    J[1] = (p[2] * P[1, :3] - p[1] * P[2, :3]) / (p[2] ** 2)
    return np.array([u, v]), J


def refine_nonlinear_huber(
    X_init: np.ndarray,
    P_w: np.ndarray,
    uv_w: np.ndarray,
    P_e: np.ndarray,
    uv_e: np.ndarray,
    huber_delta_px: Optional[float] = None,
    max_iter: int = 12,
) -> np.ndarray:
    """Gauss-Newton / LM nonlinear reprojection minimization (L2 if huber_delta_px is None, else Huber)."""
    if not np.all(np.isfinite(X_init)):
        return np.full(3, np.nan)
    X = X_init.copy()
    lam = 1e-3
    for _ in range(max_iter):
        pw, Jw = project_jac(P_w, X)
        pe, Je = project_jac(P_e, X)
        if not (np.all(np.isfinite(pw)) and np.all(np.isfinite(pe))):
            break
        rw = pw - uv_w
        re = pe - uv_e
        if huber_delta_px is not None:
            nw, ne = float(np.linalg.norm(rw)), float(np.linalg.norm(re))
            ww = 1.0 if nw <= huber_delta_px else (huber_delta_px / max(1e-8, nw))
            we = 1.0 if ne <= huber_delta_px else (huber_delta_px / max(1e-8, ne))
        else:
            ww, we = 1.0, 1.0
        J = np.vstack([np.sqrt(ww) * Jw, np.sqrt(we) * Je])
        r = np.concatenate([np.sqrt(ww) * rw, np.sqrt(we) * re])
        H = J.T @ J + lam * np.eye(3)
        try:
            step = -np.linalg.solve(H, J.T @ r)
        except np.linalg.LinAlgError:
            break
        X_new = X + step
        if float(np.linalg.norm(step)) < 1e-5:
            X = X_new
            break
        X = X_new
    return X


def estimate_offset_via_epipolar(
    P_w: np.ndarray, P_e: np.ndarray,
    uv_w: np.ndarray, val_w: np.ndarray, tw_s: np.ndarray,
    uv_e: np.ndarray, val_e: np.ndarray, te_s: np.ndarray,
    search_range_ms: Tuple[float, float] = (-100.0, 100.0),
    step_ms: float = 2.0,
) -> float:
    """Coarse-to-fine practical offset estimator with bone-std regularization and null-hypothesis gate."""
    from research_pivot_multiview.synthetic_benchmark import BONE_PAIRS

    n = len(tw_s)
    if n < 6:
        return 0.0
    sample_idx = np.linspace(2, n - 3, min(36, n - 4), dtype=int)
    bone_idx = [(p[0], p[1]) for p in BONE_PAIRS]  # Indices ONLY; never uses GT lengths
    j_cnt = uv_w.shape[1]

    def _score_offset(off_ms: float) -> float:
        errs = []
        X_list = []
        off_s = off_ms / 1000.0
        for i in sample_idx:
            t_target = tw_s[i] + off_s
            je = int(np.searchsorted(te_s, t_target))
            if je <= 0 or je >= len(te_s):
                continue
            alpha = (t_target - te_s[je - 1]) / max(1e-9, te_s[je] - te_s[je - 1])
            Xi = np.full((j_cnt, 3), np.nan, dtype=np.float64)
            for j in range(j_cnt):
                if not (val_w[i, j] and val_e[je - 1, j] and val_e[je, j]):
                    continue
                uve = (1.0 - alpha) * uv_e[je - 1, j] + alpha * uv_e[je, j]
                X0 = dlt_single(P_w, uv_w[i, j], P_e, uve)
                pw, _ = project_jac(P_w, X0)
                pe, _ = project_jac(P_e, X0)
                if np.all(np.isfinite(pw)) and np.all(np.isfinite(pe)):
                    Xi[j] = X0
                    errs.append(min(10.0, 0.5 * (float(np.linalg.norm(pw - uv_w[i, j])) + float(np.linalg.norm(pe - uve)))))
            X_list.append(Xi)
        if len(errs) < 20 or len(X_list) < 5:
            return 1e9
        X_arr = np.asarray(X_list, dtype=np.float64)
        b_stds = []
        for a, b in bone_idx:
            ok = np.all(np.isfinite(X_arr[:, a]), axis=1) & np.all(np.isfinite(X_arr[:, b]), axis=1)
            if np.sum(ok) >= 5:
                lens = np.linalg.norm(X_arr[ok, a] - X_arr[ok, b], axis=-1)
                if len(lens) >= 5:
                    med = float(np.median(lens))
                    # Filter extreme triangulation glitches before std
                    lens_c = lens[np.abs(lens - med) < 0.25]
                    if len(lens_c) >= 5:
                        b_stds.append(float(np.std(lens_c)) * 1000.0)
        bone_term = (0.015 * float(np.mean(b_stds))) if b_stds else 0.0
        return float(np.mean(errs)) + bone_term

    coarse_step = max(step_ms, 10.0)
    best_off, best_score = 0.0, _score_offset(0.0)
    score_zero = best_score
    for off_ms in np.arange(search_range_ms[0], search_range_ms[1] + 0.1, coarse_step):
        sc = _score_offset(float(off_ms))
        if sc < best_score:
            best_score, best_off = sc, float(off_ms)

    lo = max(search_range_ms[0], best_off - coarse_step)
    hi = min(search_range_ms[1], best_off + coarse_step)
    for off_ms in np.arange(lo, hi + 0.05, step_ms):
        sc = _score_offset(float(off_ms))
        if sc < best_score:
            best_score, best_off = sc, float(off_ms)

    # Null-hypothesis gate: reject pure-noise/narrow-baseline local minima unless gain >= 0.05
    if best_score >= score_zero - 0.05:
        return 0.0
    return best_off


def _interpolate_view_to_tw(uv_e: np.ndarray, conf_e: np.ndarray, val_e: np.ndarray, te_s: np.ndarray, tw_s: np.ndarray, offset_s: float = 0.0, max_gap_s: float = 0.10):
    n, j_cnt, _ = uv_e.shape
    uv_out = np.full((len(tw_s), j_cnt, 2), np.nan)
    c_out = np.zeros((len(tw_s), j_cnt), dtype=np.float64)
    v_out = np.zeros((len(tw_s), j_cnt), dtype=bool)
    dt_res = np.full(len(tw_s), np.nan)

    t_query = tw_s + offset_s
    idx_r = np.searchsorted(te_s, t_query)
    for k, (tq, jr) in enumerate(zip(t_query, idx_r)):
        if jr <= 0 or jr >= n:
            continue
        jl = jr - 1
        span = float(te_s[jr] - te_s[jl])
        if span <= 1e-9 or span > max_gap_s:
            continue
        alpha = float((tq - te_s[jl]) / span)
        dt_res[k] = float(min(tq - te_s[jl], te_s[jr] - tq))
        for j in range(j_cnt):
            if val_e[jl, j] and val_e[jr, j]:
                uv_out[k, j] = (1.0 - alpha) * uv_e[jl, j] + alpha * uv_e[jr, j]
                c_out[k, j] = min(conf_e[jl, j], conf_e[jr, j])
                v_out[k, j] = True
    return uv_out, c_out, v_out, dt_res


def _nearest_view_to_tw(uv_e: np.ndarray, conf_e: np.ndarray, val_e: np.ndarray, te_s: np.ndarray, tw_s: np.ndarray, offset_s: float = 0.0, max_res_s: float = 0.05):
    n, j_cnt, _ = uv_e.shape
    uv_out = np.full((len(tw_s), j_cnt, 2), np.nan)
    c_out = np.zeros((len(tw_s), j_cnt), dtype=np.float64)
    v_out = np.zeros((len(tw_s), j_cnt), dtype=bool)
    dt_res = np.full(len(tw_s), np.nan)
    t_query = tw_s + offset_s
    idx = np.searchsorted(te_s, t_query)
    for k, (tq, ir) in enumerate(zip(t_query, idx)):
        cand = []
        if ir > 0:
            cand.append(ir - 1)
        if ir < n:
            cand.append(ir)
        if not cand:
            continue
        best = min(cand, key=lambda c: abs(te_s[c] - tq))
        d = abs(float(te_s[best] - tq))
        if d > max_res_s:
            continue
        dt_res[k] = d
        uv_out[k] = uv_e[best]
        c_out[k] = conf_e[best]
        v_out[k] = val_e[best]
    return uv_out, c_out, v_out, dt_res


def run_baseline_b0_to_b8(
    method: str,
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
    oracle_offset_ms: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Execute one baseline method cleanly returning X_3d (N, J, 3), valid (N, J), uncertainty (N, J)."""
    n, j_cnt, _ = uv_w.shape
    X = np.full((n, j_cnt, 3), np.nan)
    valid = np.zeros((n, j_cnt), dtype=bool)
    unc = np.full((n, j_cnt), np.nan)
    cov_3d = np.full((n, j_cnt, 3, 3), np.nan)

    if method == "B6_Repo_Pipeline":
        fw = np.arange(n)
        df_dp = match_strict_monotonic_greedy(fw, tw_s * 1000.0, te_s * 1000.0, max_res_ms=17.5, offset_ms=0.0)
        uv_ea = np.full_like(uv_w, np.nan)
        c_ea = np.zeros_like(conf_w)
        v_ea = np.zeros_like(val_w)
        for r in df_dp.itertuples(index=False):
            if r.matched:
                uv_ea[r.fw] = uv_e[r.fe]
                c_ea[r.fw] = conf_e[r.fe]
                v_ea[r.fw] = val_e[r.fe]
    elif method in ("B5_TempInterp_Practical", "B5_TempInterp_Oracle"):
        if method == "B5_TempInterp_Oracle" and oracle_offset_ms is not None:
            off_s = oracle_offset_ms / 1000.0
        else:
            off_s = estimate_offset_via_epipolar(P_w, P_e, uv_w, val_w, tw_s, uv_e, val_e, te_s) / 1000.0
        uv_ea, c_ea, v_ea, _ = _interpolate_view_to_tw(uv_e, conf_e, val_e, te_s, tw_s, offset_s=off_s)
    else:
        uv_ea, c_ea, v_ea, _ = _nearest_view_to_tw(uv_e, conf_e, val_e, te_s, tw_s, offset_s=0.0)

    for k in range(n):
        for j in range(j_cnt):
            if not (val_w[k, j] and v_ea[k, j]):
                continue
            cmin = min(conf_w[k, j], c_ea[k, j])
            if method == "B6_Repo_Pipeline" and cmin < 0.30:
                continue
            if method == "B0_DLT_Linear":
                xk = dlt_single(P_w, uv_w[k, j], P_e, uv_ea[k, j])
                unc_val = np.nan
            elif method == "B1_ConfWeighted_DLT":
                xk = dlt_single(P_w, uv_w[k, j], P_e, uv_ea[k, j], w_w=np.sqrt(max(0.05, conf_w[k, j])), w_e=np.sqrt(max(0.05, c_ea[k, j])))
                unc_val = 1.0 / max(0.05, cmin)
            elif method in ("B2_Nonlinear_L2", "B4_NearestTS_Stereo", "B5_TempInterp_Practical", "B5_TempInterp_Oracle", "B6_Repo_Pipeline"):
                x0 = dlt_single(P_w, uv_w[k, j], P_e, uv_ea[k, j])
                xk = refine_nonlinear_huber(x0, P_w, uv_w[k, j], P_e, uv_ea[k, j], huber_delta_px=None)
                pw, _ = project_jac(P_w, xk)
                pe, _ = project_jac(P_e, xk)
                rp = 0.5 * (np.linalg.norm(pw - uv_w[k, j]) + np.linalg.norm(pe - uv_ea[k, j]))
                if method == "B6_Repo_Pipeline" and rp > 6.0:
                    continue
                unc_val = float(rp)
            elif method in ("B3_Robust_Huber_NL", "B8_Spline_Temporal_Smooth"):
                x0 = dlt_single(P_w, uv_w[k, j], P_e, uv_ea[k, j])
                xk = refine_nonlinear_huber(x0, P_w, uv_w[k, j], P_e, uv_ea[k, j], huber_delta_px=3.0)
                pw, _ = project_jac(P_w, xk)
                pe, _ = project_jac(P_e, xk)
                unc_val = 0.5 * float(np.linalg.norm(pw - uv_w[k, j]) + np.linalg.norm(pe - uv_ea[k, j]))
            elif method == "B7_Isotropic_Spatial_Cov":
                x0 = dlt_single(P_w, uv_w[k, j], P_e, uv_ea[k, j])
                xk = refine_nonlinear_huber(x0, P_w, uv_w[k, j], P_e, uv_ea[k, j], huber_delta_px=3.0)
                _, Jw = project_jac(P_w, xk)
                _, Je = project_jac(P_e, xk)
                # Isotropic spatial variance scaled by confidence only (no motion/temporal term)
                sig_w = max(1.0, 2.5 * (1.1 - conf_w[k, j]))
                sig_e = max(1.0, 2.5 * (1.1 - c_ea[k, j]))
                F_sp = (Jw.T @ Jw) / (sig_w ** 2) + (Je.T @ Je) / (sig_e ** 2) + 1e-6 * np.eye(3)
                Lam = np.linalg.inv(F_sp)
                cov_3d[k, j] = Lam
                unc_val = float(np.sqrt(np.trace(Lam)))
            else:
                raise ValueError(f"Unknown baseline: {method}")

            if np.all(np.isfinite(xk)):
                X[k, j] = xk
                valid[k, j] = True
                unc[k, j] = unc_val

    if method == "B8_Spline_Temporal_Smooth":
        # Smooth valid contiguous runs per joint along axis 0
        for j in range(j_cnt):
            v = valid[:, j]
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

    return {"X_3d": X, "valid": valid, "uncertainty": unc, "cov_3d": cov_3d}
