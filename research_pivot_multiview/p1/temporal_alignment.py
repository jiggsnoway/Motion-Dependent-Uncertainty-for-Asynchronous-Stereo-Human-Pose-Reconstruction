"""Module 2 — Temporal Alignment, Offset Observability & Drift Estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

from research_pivot_multiview.p1.camera_model import CameraModel
from research_pivot_multiview.p1.association import build_interpolation_gate_mask
from src.triangulation.strict_stereo_matching import match_strict_monotonic_greedy


@dataclass(frozen=True)
class OffsetEstimate:
    offset_ms: float
    drift_ppm: float
    sigma_offset_ms: float
    is_identifiable: bool
    is_ambiguous: bool
    fallback_to_null: bool
    failure_flag: str
    score_at_zero: float
    best_score: float
    best_second_margin: float


def dlt_batch(P_w: np.ndarray, uv_w: np.ndarray, P_e: np.ndarray, uv_e: np.ndarray) -> np.ndarray:
    """Vectorized 4-equation SVD DLT triangulation over arbitrary leading dimensions (..., 2)."""
    uw = np.asarray(uv_w, dtype=np.float64)
    ue = np.asarray(uv_e, dtype=np.float64)
    orig = uw.shape[:-1]
    uwf = uw.reshape(-1, 2)
    uef = ue.reshape(-1, 2)
    m = uwf.shape[0]
    X_out = np.full((m, 3), np.nan, dtype=np.float64)
    ok = np.all(np.isfinite(uwf), axis=1) & np.all(np.isfinite(uef), axis=1)
    if not np.any(ok):
        return X_out.reshape(*orig, 3)

    uwo = uwf[ok]
    ueo = uef[ok]
    k = uwo.shape[0]
    A = np.empty((k, 4, 4), dtype=np.float64)
    A[:, 0, :] = uwo[:, 0:1] * P_w[2:3, :] - P_w[0:1, :]
    A[:, 1, :] = uwo[:, 1:2] * P_w[2:3, :] - P_w[1:2, :]
    A[:, 2, :] = ueo[:, 0:1] * P_e[2:3, :] - P_e[0:1, :]
    A[:, 3, :] = ueo[:, 1:2] * P_e[2:3, :] - P_e[1:2, :]
    _, _, vt = np.linalg.svd(A)
    Xh = vt[:, -1, :]
    w_ok = np.abs(Xh[:, 3]) > 1e-10
    pts = np.full((k, 3), np.nan, dtype=np.float64)
    pts[w_ok] = Xh[w_ok, :3] / Xh[w_ok, 3:4]
    X_out[ok] = pts
    return X_out.reshape(*orig, 3)


def interpolate_stream(
    uv_e: np.ndarray,
    conf_e: np.ndarray,
    val_e: np.ndarray,
    te_s: np.ndarray,
    tw_s: np.ndarray,
    offset_s: float = 0.0,
    drift_ppm: float = 0.0,
    safe_interval_mask: Optional[np.ndarray] = None,
    max_gap_s: float = 0.085,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Linearly interpolate E stream onto t_query = (tw_s + offset_s) * (1 + drift_ppm*1e-6).

    Strictly blocks interpolation across unsafe track/identity/gap intervals.
    Returns (uv_ea, conf_ea, val_ea, dt_res_s).
    """
    n_e, j_cnt, _ = uv_e.shape
    n_w = len(tw_s)
    uv_out = np.full((n_w, j_cnt, 2), np.nan, dtype=np.float64)
    c_out = np.zeros((n_w, j_cnt), dtype=np.float64)
    v_out = np.zeros((n_w, j_cnt), dtype=bool)
    dt_res = np.full(n_w, np.nan, dtype=np.float64)

    if safe_interval_mask is None:
        safe_interval_mask = build_interpolation_gate_mask(te_s, max_gap_s=max_gap_s)

    scale = 1.0 + drift_ppm * 1e-6
    t_query = tw_s * scale + offset_s
    jr_arr = np.searchsorted(te_s, t_query)
    valid_k = (jr_arr > 0) & (jr_arr < n_e)
    for k in np.where(valid_k)[0]:
        jr = int(jr_arr[k])
        jl = jr - 1
        if not safe_interval_mask[jl]:
            continue
        span = float(te_s[jr] - te_s[jl])
        if span <= 1e-9:
            continue
        tq = float(t_query[k])
        alpha = (tq - float(te_s[jl])) / span
        dt_res[k] = float(min(tq - float(te_s[jl]), float(te_s[jr]) - tq))
        m_j = val_e[jl] & val_e[jr]
        if np.any(m_j):
            uv_out[k, m_j] = (1.0 - alpha) * uv_e[jl, m_j] + alpha * uv_e[jr, m_j]
            # Conservative minimum confidence across interpolated endpoints
            c_out[k, m_j] = np.minimum(conf_e[jl, m_j], conf_e[jr, m_j])
            v_out[k, m_j] = True
    return uv_out, c_out, v_out, dt_res


def nearest_stream(
    uv_e: np.ndarray,
    conf_e: np.ndarray,
    val_e: np.ndarray,
    te_s: np.ndarray,
    tw_s: np.ndarray,
    offset_s: float = 0.0,
    max_gap_s: float = 0.085,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nearest-timestamp pairing (no interpolation)."""
    n_e, j_cnt, _ = uv_e.shape
    n_w = len(tw_s)
    uv_out = np.full((n_w, j_cnt, 2), np.nan, dtype=np.float64)
    c_out = np.zeros((n_w, j_cnt), dtype=np.float64)
    v_out = np.zeros((n_w, j_cnt), dtype=bool)
    dt_res = np.full(n_w, np.nan, dtype=np.float64)
    if n_e == 0:
        return uv_out, c_out, v_out, dt_res

    t_query = tw_s + offset_s
    idx_r = np.searchsorted(te_s, t_query)
    for k, tq in enumerate(t_query):
        jr = int(idx_r[k])
        cand = []
        if jr > 0:
            cand.append(jr - 1)
        if jr < n_e:
            cand.append(jr)
        best_j = min(cand, key=lambda ii: abs(float(te_s[ii]) - float(tq)))
        dt = abs(float(te_s[best_j]) - float(tq))
        if dt <= max_gap_s:
            uv_out[k] = uv_e[best_j]
            c_out[k] = conf_e[best_j]
            v_out[k] = val_e[best_j]
            dt_res[k] = dt
    return uv_out, c_out, v_out, dt_res


def strict_monotonic_stream(
    uv_e: np.ndarray,
    conf_e: np.ndarray,
    val_e: np.ndarray,
    te_s: np.ndarray,
    tw_s: np.ndarray,
    offset_ms: float = 0.0,
    max_res_ms: float = 8.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Repository strict monotonic 1-to-1 matching (`match_strict_monotonic_greedy`) adapted to (N, J)."""
    n_w = len(tw_s)
    j_cnt = uv_e.shape[1]
    uv_out = np.full((n_w, j_cnt, 2), np.nan, dtype=np.float64)
    c_out = np.zeros((n_w, j_cnt), dtype=np.float64)
    v_out = np.zeros((n_w, j_cnt), dtype=bool)
    dt_res = np.full(n_w, np.nan, dtype=np.float64)
    df = match_strict_monotonic_greedy(
        np.arange(n_w, dtype=int), tw_s * 1000.0, te_s * 1000.0,
        max_res_ms=max_res_ms, offset_ms=offset_ms,
    )
    m = df["matched"].to_numpy(dtype=bool)
    fe = df.loc[m, "fe"].to_numpy(dtype=int)
    fw = df.loc[m, "fw"].to_numpy(dtype=int)
    uv_out[fw] = uv_e[fe]
    c_out[fw] = conf_e[fe]
    v_out[fw] = val_e[fe]
    dt_res[fw] = df.loc[m, "abs_res_ms"].to_numpy(dtype=np.float64) / 1000.0
    return uv_out, c_out, v_out, dt_res


def estimate_temporal_offset(
    cam_w: CameraModel,
    cam_e: CameraModel,
    uv_w: np.ndarray,
    val_w: np.ndarray,
    tw_s: np.ndarray,
    uv_e: np.ndarray,
    val_e: np.ndarray,
    te_s: np.ndarray,
    objective_mode: str = "epipolar_plus_bone_cal",
    bone_pairs: Optional[Tuple[Tuple[int, int], ...]] = ((0, 1), (6, 7), (0, 2), (2, 4)),
    search_range_ms: Tuple[float, float] = (-120.0, 120.0),
    coarse_step_ms: float = 10.0,
    fine_step_ms: float = 2.0,
    sig_gain: float = 0.08,
    min_speed_px_s: float = 12.0,
    fallback_sigma_ms: float = 12.0,
    safe_interval_mask: Optional[np.ndarray] = None,
    ambig_mask_w: Optional[np.ndarray] = None,
    use_joints: Optional[Tuple[int, ...]] = None,
) -> OffsetEstimate:
    """Practical non-oracle offset estimator with observability & multimodal checks.

    Explicitly separates:
    - `epipolar_only`: capped Huber reprojection residual across sampled high-motion frames.
    - `epipolar_plus_bone_cal`: adds intrinsic rigid bone-length temporal std (uses NO GT lengths,
      and supports restricting to `use_joints` disjoint from downstream validation joints).
    Never forces estimation when the profile is flat (static/slow/epipolar-parallel) or multimodal.
    """
    n = len(tw_s)
    if n < 8 or len(te_s) < 8:
        return OffsetEstimate(0.0, 0.0, fallback_sigma_ms, False, False, True, "INSUFFICIENT_FRAMES", 0.0, 0.0, 0.0)

    # Check apparent motion on W stream (static / slow detection)
    dt_w = np.maximum(1e-3, np.diff(tw_s))
    du = np.linalg.norm(np.diff(uv_w, axis=0), axis=-1) / dt_w[:, None]
    v_ok = val_w[:-1] & val_w[1:]
    speeds = du[v_ok]
    med_speed = float(np.median(speeds)) if len(speeds) > 0 else 0.0
    if med_speed < min_speed_px_s:
        return OffsetEstimate(0.0, 0.0, fallback_sigma_ms, False, False, True, "INSUFFICIENT_MOTION", 0.0, 0.0, 0.0)

    if ambig_mask_w is not None and np.mean(ambig_mask_w) > 0.35:
        return OffsetEstimate(0.0, 0.0, fallback_sigma_ms, False, True, True, "AMBIGUOUS_ASSOCIATION", 0.0, 0.0, 0.0)

    # Undistort observed 2D points once for DLT speed
    uw_und = cam_w.undistort_points(uv_w)
    ue_und = cam_e.undistort_points(uv_e)
    sample_idx = np.linspace(2, n - 3, min(36, n - 4), dtype=int)
    if ambig_mask_w is not None:
        sample_idx = sample_idx[~ambig_mask_w[sample_idx]]
    if len(sample_idx) < 8:
        return OffsetEstimate(0.0, 0.0, fallback_sigma_ms, False, True, True, "AMBIGUOUS_ASSOCIATION", 0.0, 0.0, 0.0)

    j_sel = np.arange(uv_w.shape[1]) if use_joints is None else np.array(use_joints, dtype=int)
    if safe_interval_mask is None:
        safe_interval_mask = build_interpolation_gate_mask(te_s, max_gap_s=0.10)

    def _eval(off_ms: float) -> float:
        uv_ea_raw, _, v_ea, _ = interpolate_stream(
            uv_e, np.ones_like(val_e, dtype=float), val_e, te_s, tw_s[sample_idx],
            offset_s=off_ms / 1000.0, safe_interval_mask=safe_interval_mask,
        )
        uv_ea_und = cam_e.undistort_points(uv_ea_raw)
        m_pair = val_w[sample_idx][:, j_sel] & v_ea[:, j_sel]
        if int(np.sum(m_pair)) < 20:
            return 1e9
        X = dlt_batch(cam_w.P, uw_und[sample_idx][:, j_sel], cam_e.P, uv_ea_und[:, j_sel])
        pw, posw = cam_w.project(X)
        pe, pose = cam_e.project(X)
        rw = np.linalg.norm(pw - uv_w[sample_idx][:, j_sel], axis=-1)
        re = np.linalg.norm(pe - uv_ea_raw[:, j_sel], axis=-1)
        ok = m_pair & posw & pose & np.isfinite(rw) & np.isfinite(re)
        if int(np.sum(ok)) < 20:
            return 1e9
        rep_vals = np.minimum(10.0, 0.5 * (rw[ok] + re[ok]))
        rep_term = float(np.mean(rep_vals))
        if objective_mode != "epipolar_plus_bone_cal" or bone_pairs is None:
            return rep_term

        # Intrinsic bone std across frames (NEVER uses GT bone lengths)
        b_stds = []
        for a, b in bone_pairs:
            if a not in j_sel or b not in j_sel:
                continue
            ia = int(np.where(j_sel == a)[0][0])
            ib = int(np.where(j_sel == b)[0][0])
            ok_ab = ok[:, ia] & ok[:, ib]
            if int(np.sum(ok_ab)) >= 5:
                lens = np.linalg.norm(X[ok_ab, ia] - X[ok_ab, ib], axis=-1)
                med = float(np.median(lens))
                lc = lens[np.abs(lens - med) < 0.25]
                if len(lc) >= 5:
                    b_stds.append(float(np.std(lc)) * 1000.0)
        bone_term = (0.015 * float(np.mean(b_stds))) if b_stds else 0.0
        return rep_term + bone_term

    coarse_grid = np.arange(search_range_ms[0], search_range_ms[1] + 0.1, coarse_step_ms)
    coarse_scores = np.array([_eval(float(o)) for o in coarse_grid], dtype=np.float64)
    score_zero = _eval(0.0)
    idx_best_c = int(np.argmin(coarse_scores))
    best_c_off = float(coarse_grid[idx_best_c])

    # Fine refinement around coarse optimum
    lo = max(search_range_ms[0], best_c_off - coarse_step_ms)
    hi = min(search_range_ms[1], best_c_off + coarse_step_ms)
    fine_grid = np.arange(lo, hi + 0.05, fine_step_ms)
    fine_scores = np.array([_eval(float(o)) for o in fine_grid], dtype=np.float64)
    idx_f = int(np.argmin(fine_scores))
    best_off = float(fine_grid[idx_f])
    best_score = float(fine_scores[idx_f])

    # Check multimodality across distant coarse peaks (> 25 ms apart)
    distant = np.abs(coarse_grid - best_off) > 25.0
    second_distant = float(np.min(coarse_scores[distant])) if np.any(distant) else 1e9
    margin_distant = second_distant - best_score
    is_multimodal = (margin_distant < 0.03) and (best_score < 1e8)

    # Estimate local offset uncertainty from profile curvature around best_off
    s_m = _eval(best_off - 4.0)
    s_p = _eval(best_off + 4.0)
    curv = max(1e-6, (s_m + s_p - 2.0 * best_score) / (4.0 ** 2))
    sig_curv = float(np.clip(np.sqrt(0.02 / curv), 3.0, 25.0))

    if best_score >= 1e8 or (score_zero - best_score) < sig_gain:
        return OffsetEstimate(
            0.0, 0.0, max(6.0, 0.5 * fallback_sigma_ms), False, is_multimodal, True,
            "FLAT_OBJECTIVE" if not is_multimodal else "MULTIMODAL",
            score_zero, best_score, margin_distant,
        )
    if is_multimodal:
        return OffsetEstimate(
            best_off, 0.0, fallback_sigma_ms, False, True, False,
            "MULTIMODAL", score_zero, best_score, margin_distant,
        )
    return OffsetEstimate(
        best_off, 0.0, sig_curv, True, False, False,
        "OK", score_zero, best_score, margin_distant,
    )


def estimate_piecewise_drift(
    cam_w: CameraModel,
    cam_e: CameraModel,
    uv_w: np.ndarray,
    val_w: np.ndarray,
    tw_s: np.ndarray,
    uv_e: np.ndarray,
    val_e: np.ndarray,
    te_s: np.ndarray,
    coarse_off_ms: float,
    **kwargs,
) -> OffsetEstimate:
    """Estimate linear clock drift across first vs second half when both halves are identifiable."""
    n = len(tw_s)
    if n < 24:
        return estimate_temporal_offset(cam_w, cam_e, uv_w, val_w, tw_s, uv_e, val_e, te_s, **kwargs)
    mid = n // 2
    r1 = estimate_temporal_offset(
        cam_w, cam_e, uv_w[:mid], val_w[:mid], tw_s[:mid], uv_e, val_e, te_s,
        search_range_ms=(coarse_off_ms - 50.0, coarse_off_ms + 50.0), **kwargs,
    )
    r2 = estimate_temporal_offset(
        cam_w, cam_e, uv_w[mid:], val_w[mid:], tw_s[mid:], uv_e, val_e, te_s,
        search_range_ms=(coarse_off_ms - 50.0, coarse_off_ms + 50.0), **kwargs,
    )
    if not (r1.is_identifiable and r2.is_identifiable):
        return OffsetEstimate(coarse_off_ms, 0.0, max(r1.sigma_offset_ms, r2.sigma_offset_ms), True, r1.is_ambiguous or r2.is_ambiguous, False, "DRIFT_UNIDENTIFIABLE", r1.score_at_zero, r1.best_score, min(r1.best_second_margin, r2.best_second_margin))

    t1 = float(np.mean(tw_s[:mid]))
    t2 = float(np.mean(tw_s[mid:]))
    dt_span = max(1e-3, t2 - t1)
    # Note offset_s(t) = off0 + (drift_ppm*1e-6)*t -> slope_ms_per_s -> ppm = (doff_ms / dt_span) * 1e3
    slope_ms_per_s = (r2.offset_ms - r1.offset_ms) / dt_span
    drift_ppm = slope_ms_per_s * 1000.0
    off0_ms = r1.offset_ms - slope_ms_per_s * t1
    return OffsetEstimate(
        off0_ms, float(drift_ppm), 0.5 * (r1.sigma_offset_ms + r2.sigma_offset_ms),
        True, False, False, "OK_DRIFT", r1.score_at_zero, 0.5 * (r1.best_score + r2.best_score),
        min(r1.best_second_margin, r2.best_second_margin),
    )
