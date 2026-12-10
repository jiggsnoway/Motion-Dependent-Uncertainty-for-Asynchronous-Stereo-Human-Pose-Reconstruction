"""Module 1 — Association-Aware Temporal Correspondence with Ambiguity Rejection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from research_pivot_multiview.p1.camera_model import CameraModel, fundamental_matrix_pinhole
from src.tracking.court_roi import build_ground_homography_inv, pixel_to_ground_xy


def linear_sum_assignment_np(cost_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic pure-NumPy Hungarian (Munkres / Jonker-Volgenant style) assignment."""
    C = np.asarray(cost_matrix, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] == 0 or C.shape[1] == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    n_rows, n_cols = C.shape
    transposed = False
    if n_rows > n_cols:
        C = C.T
        n_rows, n_cols = C.shape
        transposed = True

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int32)
    way = np.zeros(n_cols + 1, dtype=np.int32)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = C[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind = np.empty(n_rows, dtype=int)
    col_ind = np.empty(n_rows, dtype=int)
    idx = 0
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            row_ind[idx] = p[j] - 1
            col_ind[idx] = j - 1
            idx += 1
    order = np.argsort(row_ind)
    row_ind, col_ind = row_ind[order], col_ind[order]
    if transposed:
        return col_ind, row_ind
    return row_ind, col_ind


def _bbox_iou(b1: np.ndarray, b2: np.ndarray) -> float:
    x1 = max(float(b1[0]), float(b2[0]))
    y1 = max(float(b1[1]), float(b2[1]))
    x2 = min(float(b1[2]), float(b2[2]))
    y2 = min(float(b1[3]), float(b2[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(1e-6, (float(b1[2]) - float(b1[0])) * (float(b1[3]) - float(b1[1])))
    a2 = max(1e-6, (float(b2[2]) - float(b2[0])) * (float(b2[3]) - float(b2[1])))
    return inter / (a1 + a2 - inter)


def _symmetric_epipolar_dist(F: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    """Sampson / symmetric epipolar pixel distance between 2D points p1 (W) and p2 (E)."""
    if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
        return 1e4
    x1 = np.array([p1[0], p1[1], 1.0])
    x2 = np.array([p2[0], p2[1], 1.0])
    l2 = F @ x1
    l1 = F.T @ x2
    num = abs(float(x2 @ l2))
    d2 = num / max(1e-8, float(np.hypot(l2[0], l2[1])))
    d1 = num / max(1e-8, float(np.hypot(l1[0], l1[1])))
    return 0.5 * (d1 + d2)


def track_single_view_detections(
    boxes_per_frame: List[np.ndarray],
    uv_per_frame: List[np.ndarray],
    conf_per_frame: List[np.ndarray],
    t_s: np.ndarray,
    H_p2g: np.ndarray,
    max_ground_step_m: float = 0.85,
    ambig_dist_m: float = 0.90,
) -> Dict[str, object]:
    """Within-view tracking across multi-person detections using Hungarian + ambiguity flagging."""
    n = len(t_s)
    tracks: Dict[int, dict] = {}
    next_tid = 1
    selected_idx = np.full(n, -1, dtype=int)
    selected_tid = np.full(n, -1, dtype=int)
    ambiguous = np.zeros(n, dtype=bool)
    n_det = np.array([len(b) for b in boxes_per_frame], dtype=int)

    for k in range(n):
        bk = boxes_per_frame[k]
        mk = len(bk)
        if mk == 0:
            continue
        # Ground footpoints & simple torso height signature
        feet = np.zeros((mk, 2), dtype=np.float64)
        for m in range(mk):
            fu = 0.5 * (bk[m, 0] + bk[m, 2])
            fv = bk[m, 3]
            gx, gy = pixel_to_ground_xy(H_p2g, fu, fv)
            feet[m] = [gx, gy]

        # Crossing ambiguity when 2+ detections lie close on ground plane
        if mk >= 2:
            dists_pair = np.linalg.norm(feet[:, None, :] - feet[None, :, :], axis=-1) + np.eye(mk) * 1e6
            if float(np.min(dists_pair)) < ambig_dist_m:
                ambiguous[k] = True

        # Active tracks within last 0.35s
        act_tids = [tid for tid, tr in tracks.items() if (t_s[k] - tr["last_t"]) <= 0.35]
        if not act_tids:
            # Deterministic initialization: largest bbox first
            order = np.argsort([-(b[2] - b[0]) * (b[3] - b[1]) for b in bk])
            for m in order:
                tid = next_tid
                next_tid += 1
                tracks[tid] = {"last_t": t_s[k], "last_foot": feet[m], "last_box": bk[m], "len": 1}
                if selected_idx[k] == -1:
                    selected_idx[k] = int(m)
                    selected_tid[k] = tid
            continue

        C = np.full((len(act_tids), mk), 1e3, dtype=np.float64)
        for ti, tid in enumerate(act_tids):
            tr = tracks[tid]
            dt = max(1e-3, t_s[k] - tr["last_t"])
            for m in range(mk):
                dg = float(np.linalg.norm(feet[m] - tr["last_foot"]))
                iou = _bbox_iou(tr["last_box"], bk[m])
                if dg <= max_ground_step_m * (1.0 + 3.0 * dt) or iou > 0.20:
                    C[ti, m] = dg - 0.5 * iou

        r_ind, c_ind = linear_sum_assignment_np(C)
        assigned_m = set()
        for r, c in zip(r_ind, c_ind):
            if C[r, c] < 2.0:
                tid = act_tids[r]
                tracks[tid] = {"last_t": t_s[k], "last_foot": feet[c], "last_box": bk[c], "len": tracks[tid]["len"] + 1}
                assigned_m.add(int(c))
                # Track margin check when mk >= 2
                row_vals = np.sort(C[r])
                if mk >= 2 and len(row_vals) >= 2 and (row_vals[1] - row_vals[0]) < 0.25:
                    ambiguous[k] = True

        # Primary track = longest track observed at frame k
        best_len = -1
        for r, c in zip(r_ind, c_ind):
            if C[r, c] < 2.0:
                tid = act_tids[r]
                if tracks[tid]["len"] > best_len:
                    best_len = tracks[tid]["len"]
                    selected_idx[k] = int(c)
                    selected_tid[k] = tid
        if selected_idx[k] == -1:
            # Start new track on primary unmatched detection
            m0 = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in bk]))
            tid = next_tid
            next_tid += 1
            tracks[tid] = {"last_t": t_s[k], "last_foot": feet[m0], "last_box": bk[m0], "len": 1}
            selected_idx[k] = m0
            selected_tid[k] = tid

    return {
        "selected_det_idx": selected_idx,
        "selected_track_id": selected_tid,
        "ambiguous": ambiguous,
        "n_det": n_det,
    }


def associate_cross_view_detections(
    cam_w: CameraModel,
    cam_e: CameraModel,
    uv_w_cands: np.ndarray,   # (M_w, J, 2)
    conf_w_cands: np.ndarray, # (M_w, J)
    box_w_cands: np.ndarray,  # (M_w, 4)
    uv_e_cands: np.ndarray,   # (M_e, J, 2)
    conf_e_cands: np.ndarray, # (M_e, J)
    box_e_cands: np.ndarray,  # (M_e, 4)
    max_epipolar_px: float = 18.0,
    ambig_margin_px: float = 4.0,
) -> Dict[str, object]:
    """Cross-view Hungarian person association with explicit ambiguity rejection."""
    mw = len(uv_w_cands)
    me = len(uv_e_cands)
    if mw == 0 or me == 0:
        return {"matched": False, "idx_w": -1, "idx_e": -1, "ambiguous": False, "cost_px": np.nan}

    F = fundamental_matrix_pinhole(cam_w, cam_e)
    Hw = build_ground_homography_inv(cam_w.P)
    He = build_ground_homography_inv(cam_e.P)

    C = np.full((mw, me), 1e4, dtype=np.float64)
    for i in range(mw):
        uv_wi = cam_w.undistort_points(uv_w_cands[i])
        gw = pixel_to_ground_xy(Hw, 0.5 * (box_w_cands[i, 0] + box_w_cands[i, 2]), box_w_cands[i, 3])
        for j in range(me):
            uv_ej = cam_e.undistort_points(uv_e_cands[j])
            ge = pixel_to_ground_xy(He, 0.5 * (box_e_cands[j, 0] + box_e_cands[j, 2]), box_e_cands[j, 3])
            epi_errs = []
            for k in range(uv_wi.shape[0]):
                if conf_w_cands[i, k] >= 0.25 and conf_e_cands[j, k] >= 0.25:
                    epi_errs.append(_symmetric_epipolar_dist(F, uv_wi[k], uv_ej[k]))
            epi_med = float(np.median(epi_errs)) if epi_errs else 100.0
            g_dist = float(np.hypot(gw[0] - ge[0], gw[1] - ge[1]))
            # Joint cost combines epipolar px error + ground plane consistency (m -> scaled px)
            C[i, j] = epi_med + 4.0 * min(g_dist, 10.0)

    r_ind, c_ind = linear_sum_assignment_np(C)
    pairs = [(int(r), int(c), float(C[r, c])) for r, c in zip(r_ind, c_ind) if C[r, c] <= max_epipolar_px]
    if not pairs:
        return {"matched": False, "idx_w": -1, "idx_e": -1, "ambiguous": True, "cost_px": float(np.min(C))}

    # Primary pair = lowest cost valid assignment; flag ambiguity if competing pair sits within margin
    pairs.sort(key=lambda x: x[2])
    bw, be, best_c = pairs[0]
    ambig = False
    if mw > 1 or me > 1:
        # Check second best margin for row bw and col be
        row_other = [float(C[bw, jj]) for jj in range(me) if jj != be]
        col_other = [float(C[ii, be]) for ii in range(mw) if ii != bw]
        alt_min = min(row_other + col_other) if (row_other or col_other) else 1e4
        if (alt_min - best_c) < ambig_margin_px:
            ambig = True
    return {"matched": True, "idx_w": bw, "idx_e": be, "ambiguous": ambig, "cost_px": best_c}


def build_interpolation_gate_mask(
    te_s: np.ndarray,
    track_id_e: Optional[np.ndarray] = None,
    ambig_e: Optional[np.ndarray] = None,
    max_gap_s: float = 0.085,
) -> np.ndarray:
    """Boolean mask of length len(te_s)-1 marking intervals [l, l+1] safe to interpolate across.

    Strictly returns False across identity changes, ambiguous intervals, or excessive gaps.
    """
    n = len(te_s)
    if n < 2:
        return np.zeros(0, dtype=bool)
    dt = np.diff(te_s)
    safe = (dt > 1e-6) & (dt <= max_gap_s)
    if track_id_e is not None:
        safe &= (track_id_e[:-1] > 0) & (track_id_e[:-1] == track_id_e[1:])
    if ambig_e is not None:
        safe &= (~ambig_e[:-1]) & (~ambig_e[1:])
    return safe
