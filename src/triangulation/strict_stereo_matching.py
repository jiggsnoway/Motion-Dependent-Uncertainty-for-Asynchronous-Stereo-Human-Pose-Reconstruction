"""Phase 2D.3.2 — Strict Bijective Stereo Temporal Correspondence Algorithms.

Evaluates and implements deterministic one-to-one monotonic frame-pair matching
between independent camera timestamp streams without hidden frame reuse.
"""

from typing import Dict, Tuple
import numpy as np
import pandas as pd


def match_fixed_offset(
    fw_arr: np.ndarray,
    w_ts: np.ndarray,
    e_ts: np.ndarray,
    offset_frames: int = 1799,
    offset_ms: float = 30000.0,
) -> pd.DataFrame:
    """Algorithm A: Original Phase 2D.3 fixed frame-index offset."""
    fe_arr = fw_arr + offset_frames
    tw = w_ts[fw_arr]
    te = e_ts[fe_arr]
    res = te - (tw + offset_ms)
    return pd.DataFrame({
        "fw": fw_arr,
        "fe": fe_arr,
        "tw_ms": tw,
        "te_ms": te,
        "signed_res_ms": res,
        "abs_res_ms": np.abs(res),
        "matched": True,
    })


def match_dynamic_nearest_neighbor(
    fw_arr: np.ndarray,
    w_ts: np.ndarray,
    e_ts: np.ndarray,
    offset_ms: float = 30000.0,
) -> pd.DataFrame:
    """Algorithm B: Unconstrained dynamic nearest-neighbor (allows duplicate East frames)."""
    tw = w_ts[fw_arr]
    target_e = tw + offset_ms
    idx = np.searchsorted(e_ts, target_e)
    idx_r = np.clip(idx, 0, len(e_ts) - 1)
    idx_l = np.clip(idx - 1, 0, len(e_ts) - 1)
    fe_arr = np.where(np.abs(e_ts[idx_l] - target_e) < np.abs(e_ts[idx_r] - target_e), idx_l, idx_r)
    te = e_ts[fe_arr]
    res = te - target_e
    return pd.DataFrame({
        "fw": fw_arr,
        "fe": fe_arr,
        "tw_ms": tw,
        "te_ms": te,
        "signed_res_ms": res,
        "abs_res_ms": np.abs(res),
        "matched": True,
    })


def match_strict_monotonic_greedy(
    fw_arr: np.ndarray,
    w_ts: np.ndarray,
    e_ts: np.ndarray,
    max_res_ms: float = 8.34,
    offset_ms: float = 30000.0,
) -> pd.DataFrame:
    """Algorithm C: Strict one-to-one monotonic greedy matching within max_res_ms.

    Deterministic tie-breaking: earlier East frame index preferred on exact ties.
    """
    n_w = len(fw_arr)
    fe_out = np.full(n_w, -1, dtype=np.int64)
    te_out = np.full(n_w, np.nan, dtype=np.float64)
    res_out = np.full(n_w, np.nan, dtype=np.float64)
    matched = np.zeros(n_w, dtype=bool)

    tw_arr = w_ts[fw_arr]
    target_arr = tw_arr + offset_ms

    next_min_fe = 0
    for i in range(n_w):
        target = target_arr[i]
        # Find first East frame >= next_min_fe with timestamp >= target - max_res_ms
        j = int(np.searchsorted(e_ts, target - max_res_ms, side="left"))
        if j < next_min_fe:
            j = next_min_fe

        best_fe = -1
        best_abs = max_res_ms + 1.0
        while j < len(e_ts):
            diff = abs(e_ts[j] - target)
            if e_ts[j] > target + max_res_ms:
                break
            if diff <= max_res_ms and diff < best_abs:
                best_abs = diff
                best_fe = j
            j += 1

        if best_fe >= 0:
            fe_out[i] = best_fe
            te_out[i] = e_ts[best_fe]
            res_out[i] = e_ts[best_fe] - target
            matched[i] = True
            next_min_fe = best_fe + 1

    return pd.DataFrame({
        "fw": fw_arr,
        "fe": fe_out,
        "tw_ms": tw_arr,
        "te_ms": te_out,
        "signed_res_ms": res_out,
        "abs_res_ms": np.abs(res_out),
        "matched": matched,
    })


def match_global_monotonic_dp(
    fw_arr: np.ndarray,
    w_ts: np.ndarray,
    e_ts: np.ndarray,
    max_res_ms: float = 8.34,
    offset_ms: float = 30000.0,
    skip_penalty_ms: float = 10.0,
) -> pd.DataFrame:
    """Algorithm D: Globally optimal banded monotonic 1-to-1 assignment via DP.

    Maximizes accepted pairs (since skip_penalty_ms > max_res_ms) while minimizing
    total absolute synchronization residual subject to strict monotonicity:
    fw_i < fw_j => fe_i < fe_j and |te - (tw + offset_ms)| <= max_res_ms.
    """
    tw_arr = w_ts[fw_arr]
    target_arr = tw_arr + offset_ms

    # Restrict East candidates to the active window
    fe_start = int(np.searchsorted(e_ts, target_arr[0] - max_res_ms, side="left"))
    fe_end = int(np.searchsorted(e_ts, target_arr[-1] + max_res_ms, side="right"))
    e_sub = e_ts[fe_start:fe_end]
    n_w = len(fw_arr)
    n_e = len(e_sub)

    # Because clock drift is small, valid East matches for West index i lie near i
    # Banded DP over valid (i, j) pairs where |e_sub[j] - target_arr[i]| <= max_res_ms
    # Wait: even simpler! In monotonic 1-to-1 matching of two sequences of length ~10,800:
    # Let dp[j] = min cost matching prefix of W up to i using East frames <= j.
    # For each i, only j in [j_lo, j_hi] have |e_sub[j] - target_arr[i]| <= max_res_ms (typically 1 or 2 indices!).
    INF = 1e18
    # Store sparse transitions for backtracking
    # Since j_hi - j_lo <= 2 for every i, we can run exact full-table DP in O(n_w + n_e) using prefix minima!
    dp_prev = np.zeros(n_e + 1, dtype=np.float64)  # dp_prev[k] = min cost for W[:i] using E[:k]
    back_match = np.full((n_w, 4), -1, dtype=np.int64)  # store candidate j indices
    back_is_match = np.zeros(n_w, dtype=bool)

    # Actually, exact DP with j_lo..j_hi per row i:
    # For each i:
    #   dp_curr[k] = dp_prev[k] + skip_penalty_ms (skip W[i])
    #   For valid j in [j_lo, j_hi]:
    #       cand = dp_prev[j] + |e_sub[j] - target_arr[i]|
    #       if cand < dp_curr[j+1]: dp_curr[j+1] = cand
    #   Then prefix-min pass over k = 1..n_e: dp_curr[k] = min(dp_curr[k], dp_curr[k-1])
    #Wait: n_w * n_e is 10800 * 10802 = 116M ops if dense, too slow in pure Python,
    # UNLESS we notice dp_prev[k] only changes at active j! Or use shift offset k = j - i in [-10, +10]!
    # Let's check shift k = j - i! Because West is slower than East by ~2.5 us/frame, j - i only shifts by 0..+5!
    # Wait: if a few frames are skipped, j - i can shift slightly more, so let band B = 20 around the NN index!
    B = 20
    nn_j = np.searchsorted(e_sub, target_arr)
    dp = np.full((n_w + 1, 2 * B + 1), INF, dtype=np.float64)
    choice = np.full((n_w, 2 * B + 1), -1, dtype=np.int8)  # -1 = skip W[i], >=0 = match offset
    dp[0, B] = 0.0  # start at nn_j[0] - 0? Let's index by exact j_offset = j - i in [-B, B]!
    #Wait: j - i at i=0 is 0, at i=10799 is +2. So k = j - i is ALWAYS in [-B, B] for B=30!
    # Let's verify: if W skips 1 frame, j - i increases by 0 or -1; if E skips 1 frame, j - i increases by +1!
    # With B = 60, j - i can accommodate up to 60 net skips in either direction!
    B = 60
    dp_row = np.full(2 * B + 1, INF, dtype=np.float64)
    # Base: before W[0], last used E index j_last can be -1 (k_last = -1 - (-1) = 0 -> offset B)
    dp_row[B] = 0.0
    # Backtrack: store (prev_col, matched_j) for each (i, col)
    prev_col = np.full((n_w, 2 * B + 1), -1, dtype=np.int16)
    matched_j = np.full((n_w, 2 * B + 1), -1, dtype=np.int64)

    for i in range(n_w):
        target = target_arr[i]
        # Valid j for W[i] within max_res_ms
        j_lo = int(np.searchsorted(e_sub, target - max_res_ms, side="left"))
        j_hi = int(np.searchsorted(e_sub, target + max_res_ms, side="right")) - 1

        new_dp = np.full(2 * B + 1, INF, dtype=np.float64)
        # Option 1: skip W[i]. Last used E index j_last remains unchanged, so k = j_last - i = (j_last - (i-1)) - 1 = col_prev - 1
        # Wait: let col represent state_idx = j_last - i + B (for row i, after processing W[i], j_last is compared to i).
        # At row i-1, col_prev = j_last - (i-1) + B => j_last - i + B = col_prev - 1!
        for col_prev in range(2 * B + 1):
            c_prev = dp_row[col_prev]
            if c_prev >= INF:
                continue
            # Skip W[i]: new col = col_prev - 1
            col_skip = col_prev - 1
            if 0 <= col_skip <= 2 * B:
                cand = c_prev + skip_penalty_ms
                if cand < new_dp[col_skip]:
                    new_dp[col_skip] = cand
                    prev_col[i, col_skip] = col_prev
                    matched_j[i, col_skip] = -1

            # Match W[i] with j > j_last, where j_last = col_prev - B + (i - 1)
            j_last = col_prev - B + i - 1
            start_j = max(j_lo, j_last + 1)
            for j in range(start_j, j_hi + 1):
                col_match = j - i + B
                if 0 <= col_match <= 2 * B:
                    cand = c_prev + abs(e_sub[j] - target)
                    if cand < new_dp[col_match]:
                        new_dp[col_match] = cand
                        prev_col[i, col_match] = col_prev
                        matched_j[i, col_match] = j
        dp_row = new_dp

    # Backtrack from min cost in final dp_row
    best_col = int(np.argmin(dp_row))
    fe_out = np.full(n_w, -1, dtype=np.int64)
    te_out = np.full(n_w, np.nan, dtype=np.float64)
    res_out = np.full(n_w, np.nan, dtype=np.float64)
    matched = np.zeros(n_w, dtype=bool)

    col = best_col
    for i in range(n_w - 1, -1, -1):
        j = int(matched_j[i, col])
        if j >= 0:
            fe_global = fe_start + j
            fe_out[i] = fe_global
            te_out[i] = e_ts[fe_global]
            res_out[i] = e_ts[fe_global] - target_arr[i]
            matched[i] = True
        col = int(prev_col[i, col])

    return pd.DataFrame({
        "fw": fw_arr,
        "fe": fe_out,
        "tw_ms": tw_arr,
        "te_ms": te_out,
        "signed_res_ms": res_out,
        "abs_res_ms": np.abs(res_out),
        "matched": matched,
    })
