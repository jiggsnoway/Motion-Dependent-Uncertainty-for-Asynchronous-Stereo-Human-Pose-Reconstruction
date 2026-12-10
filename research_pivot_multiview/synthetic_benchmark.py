"""Phase P0 — Deterministic Multi-View Synthetic Human Pose Benchmark (Real Local Camera Rigs)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAL_ROOT = ROOT / "data" / "raw_pilot" / "caltennis" / "camera_calibration"

JOINT_NAMES = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
]
# Fixed anatomical bone pairs (indices into JOINT_NAMES) and true lengths (meters)
BONE_PAIRS: List[Tuple[int, int, float]] = [
    (0, 1, 0.38),  # shoulder width
    (6, 7, 0.26),  # pelvis width
    (0, 2, 0.30),  # left upper arm
    (2, 4, 0.26),  # left forearm
    (1, 3, 0.30),  # right upper arm
    (3, 5, 0.26),  # right forearm
]

RIG_SPECS = {
    "court2_01_23": (
        "01_23_2026_17_00_court2/01_23_2026_17_00_17_000_2_W_02_18_10_24_610/calib.json",
        "01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998/calib.json",
    ),
    "court1_02_18": (
        "02_18_2026_16_30_court1/02_18_2026_17_33_37_000_1_W_03_18_36_40_971/calib.json",
        "02_18_2026_16_30_court1/02_18_2026_17_32_29_000_1_E_04_18_23_09_146/calib.json",
    ),
    "court5_09_18": (
        "09_18_2025_16_15_court5/09_18_2025_17_22_41_000_court5_W_01_17_24_57_243/calib.json",
        "09_18_2025_16_15_court5/09_18_2025_17_22_37_000_court5_E_01_17_25_04_395/calib.json",
    ),
}


@dataclass(frozen=True)
class PerturbationConfig:
    regime_name: str
    fps_w: float = 60.0
    fps_e: float = 60.0
    offset_true_ms: float = 0.0
    drift_ppm: float = 0.0
    pixel_noise_px: float = 1.5
    outlier_rate: float = 0.0
    outlier_mag_px: float = 35.0
    miscalibrated_conf: bool = False
    missing_rate: float = 0.0
    motion_regime: str = "sprint_3.5mps"  # static | walk_0.8mps | sprint_3.5mps | swing_8.0mps
    rig_name: str = "court2_01_23"
    seed: int = 200


def load_camera_rig(rig_name: str) -> Dict[str, np.ndarray]:
    if rig_name == "degenerate_narrow_1.5m":
        base = load_camera_rig("court2_01_23")
        # Construct synthetic narrow baseline: shift E camera to sit 1.5m from W camera looking at same court
        Kw = base["K_w"]
        Rtw = base["Rt_w"]
        Rw = Rtw[:, :3]
        Cw = -Rw.T @ Rtw[:, 3]
        Ce = Cw + np.array([0.0, 1.5, 0.0])
        te = -Rw @ Ce
        Rte = np.hstack([Rw, te.reshape(3, 1)])
        return {
            "K_w": Kw, "Rt_w": Rtw, "P_w": Kw @ Rtw,
            "K_e": Kw, "Rt_e": Rte, "P_e": Kw @ Rte,
            "baseline_m": 1.5,
        }
    w_rel, e_rel = RIG_SPECS[rig_name]
    dw = json.load(open(CAL_ROOT / w_rel, "r", encoding="utf-8"))
    de = json.load(open(CAL_ROOT / e_rel, "r", encoding="utf-8"))
    Kw, Rtw = np.asarray(dw["K"], float), np.asarray(dw["Rt_w2c"], float)
    Ke, Rte = np.asarray(de["K"], float), np.asarray(de["Rt_w2c"], float)
    Cw = -Rtw[:, :3].T @ Rtw[:, 3]
    Ce = -Rte[:, :3].T @ Rte[:, 3]
    return {
        "K_w": Kw, "Rt_w": Rtw, "P_w": Kw @ Rtw,
        "K_e": Ke, "Rt_e": Rte, "P_e": Ke @ Rte,
        "baseline_m": float(np.linalg.norm(Cw - Ce)),
    }


def evaluate_articulated_trajectory(t_s: np.ndarray, motion_regime: str, traj_seed: int) -> np.ndarray:
    """Evaluate continuous articulated 8-joint 3D pose X(t) in meters, shape (len(t_s), 8, 3).

    Exact fixed bone lengths across all timestamps and velocities.
    """
    rng = np.random.default_rng(traj_seed)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=3)
    x0 = float(rng.uniform(-1.5, 1.5))
    y0 = float(rng.uniform(2.0, 6.0))
    n = len(t_s)
    pts = np.zeros((n, 8, 3), dtype=np.float64)

    for k, t in enumerate(t_s):
        if motion_regime == "static":
            cx, cy, cz = x0, y0, 0.92
            yaw = 0.2
            lean = 0.10
            arm_ang = 0.35
        elif motion_regime == "walk_0.8mps":
            cx = x0 + 0.8 * np.sin(0.9 * t + ph[0])
            cy = y0 + 0.4 * np.cos(0.7 * t + ph[1])
            cz = 0.92 + 0.03 * np.sin(2.0 * t)
            yaw = 0.25 * np.sin(0.8 * t + ph[2])
            lean = 0.14 + 0.06 * np.sin(1.2 * t)
            arm_ang = 0.5 + 0.4 * np.sin(1.8 * t)
        elif motion_regime == "sprint_3.5mps":
            cx = x0 + 2.2 * np.sin(1.6 * t + ph[0])  # peak speed ~ 3.52 m/s
            cy = y0 + 1.0 * np.cos(1.3 * t + ph[1])
            cz = 0.90 + 0.05 * np.sin(4.0 * t)
            yaw = 0.5 * np.sin(1.5 * t + ph[2])
            lean = 0.25 + 0.12 * np.sin(2.5 * t)
            arm_ang = 0.6 + 0.8 * np.sin(3.2 * t)
        elif motion_regime == "swing_8.0mps":
            cx = x0 + 1.5 * np.sin(1.8 * t + ph[0])
            cy = y0 + 0.7 * np.cos(1.4 * t + ph[1])
            cz = 0.90 + 0.04 * np.sin(3.0 * t)
            yaw = 0.8 * np.sin(3.5 * t + ph[2])
            lean = 0.22 + 0.18 * np.sin(3.0 * t)
            arm_ang = 0.4 + 2.4 * np.sin(5.2 * t)  # rapid wrist sweep ~ 6-8 m/s
        else:
            raise ValueError(f"Unknown motion_regime: {motion_regime}")

        # Orthonormal torso basis respecting exact bone lengths (torso=0.48, hip=0.26, sh=0.38)
        u_lat = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        u_fwd = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
        u_up = np.array([0.0, 0.0, 1.0])
        u_spine = np.sin(lean) * u_fwd + np.cos(lean) * u_up

        pelvis = np.array([cx, cy, cz])
        l_hip = pelvis + 0.13 * u_lat
        r_hip = pelvis - 0.13 * u_lat
        mid_sh = pelvis + 0.48 * u_spine
        l_sh = mid_sh + 0.19 * u_lat
        r_sh = mid_sh - 0.19 * u_lat

        # Exact rigid 2-segment arms (upper 0.30 m, forearm 0.26 m)
        r_dir1 = np.cos(arm_ang) * u_fwd - np.sin(arm_ang) * u_lat * 0.5 - 0.4 * u_up
        r_dir1 /= np.linalg.norm(r_dir1)
        r_elb = r_sh + 0.30 * r_dir1
        r_dir2 = np.cos(arm_ang * 1.3) * u_fwd + 0.6 * u_up - 0.3 * u_lat
        r_dir2 /= np.linalg.norm(r_dir2)
        r_wri = r_elb + 0.26 * r_dir2

        l_dir1 = 0.6 * u_fwd + 0.5 * u_lat - 0.6 * u_up
        l_dir1 /= np.linalg.norm(l_dir1)
        l_elb = l_sh + 0.30 * l_dir1
        l_dir2 = 0.7 * u_fwd + 0.3 * u_up + 0.2 * u_lat
        l_dir2 /= np.linalg.norm(l_dir2)
        l_wri = l_elb + 0.26 * l_dir2

        pts[k] = np.stack([l_sh, r_sh, l_elb, r_elb, l_wri, r_wri, l_hip, r_hip], axis=0)
    return pts


def project_3d(P: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Project (N, J, 3) -> (N, J, 2)."""
    n, j, _ = pts.shape
    flat = pts.reshape(-1, 3)
    h = np.hstack([flat, np.ones((len(flat), 1))])
    proj = (P @ h.T).T
    uv = proj[:, :2] / np.maximum(1e-6, proj[:, 2:3])
    return uv.reshape(n, j, 2)


def generate_synthetic_episode(cfg: PerturbationConfig, duration_s: float = 6.0) -> Dict[str, object]:
    """Generate one deterministic asynchronous & perturbed 2-view stereo episode."""
    rng = np.random.default_rng(cfg.seed)
    rig = load_camera_rig(cfg.rig_name)

    tw_s = np.arange(0.0, duration_s, 1.0 / cfg.fps_w)
    # Synchronous streams have zero phase offset; unequal-rate/async streams include realistic half-step phase + drift
    is_exact_sync = (cfg.offset_true_ms == 0.0 and cfg.drift_ppm == 0.0 and abs(cfg.fps_w - cfg.fps_e) < 1e-6)
    e_phase_s = 0.0 if is_exact_sync else (0.5 / cfg.fps_e)
    te_rec_s = np.arange(e_phase_s, duration_s + (cfg.offset_true_ms / 1000.0) + 0.1, 1.0 / cfg.fps_e)
    te_rec_s = te_rec_s[te_rec_s <= duration_s + max(0.0, cfg.offset_true_ms / 1000.0) + 0.05]
    # True physical timestamps match real CalTennis convention (te_rec ≈ tw + offset -> te_true = te_rec - offset - drift)
    te_true_s = te_rec_s - (cfg.offset_true_ms / 1000.0) - (cfg.drift_ppm * 1e-6) * te_rec_s

    X_gt_w = evaluate_articulated_trajectory(tw_s, cfg.motion_regime, traj_seed=cfg.seed)
    X_gt_e = evaluate_articulated_trajectory(te_true_s, cfg.motion_regime, traj_seed=cfg.seed)

    uv_w_clean = project_3d(rig["P_w"], X_gt_w)
    uv_e_clean = project_3d(rig["P_e"], X_gt_e)

    def perturb_stream(uv_c: np.ndarray):
        n, j, _ = uv_c.shape
        uv = uv_c + rng.normal(0.0, cfg.pixel_noise_px, size=uv_c.shape)
        valid = rng.random((n, j)) >= cfg.missing_rate
        # Base confidence inversely related to pixel noise (with optional miscalibration!)
        base_conf = np.clip(0.92 - 0.04 * cfg.pixel_noise_px + rng.normal(0.0, 0.05, size=(n, j)), 0.35, 0.99)
        is_outlier = rng.random((n, j)) < cfg.outlier_rate
        if np.any(is_outlier):
            ang = rng.uniform(0.0, 2.0 * np.pi, size=(n, j))
            uv[is_outlier, 0] += cfg.outlier_mag_px * np.cos(ang[is_outlier])
            uv[is_outlier, 1] += cfg.outlier_mag_px * np.sin(ang[is_outlier])
            if cfg.miscalibrated_conf:
                base_conf[is_outlier] = rng.uniform(0.78, 0.96, size=int(is_outlier.sum()))
            else:
                base_conf[is_outlier] = rng.uniform(0.32, 0.52, size=int(is_outlier.sum()))
        uv[~valid] = np.nan
        base_conf[~valid] = 0.0
        return uv, base_conf, valid

    uv_w, conf_w, val_w = perturb_stream(uv_w_clean)
    uv_e, conf_e, val_e = perturb_stream(uv_e_clean)

    return {
        "config": cfg,
        "rig": rig,
        "tw_s": tw_s,
        "te_rec_s": te_rec_s,
        "te_true_s": te_true_s,
        "X_gt_at_w": X_gt_w,  # Ground truth ONLY for evaluator, never passed to non-oracle reconstructors!
        "uv_w": uv_w,
        "conf_w": conf_w,
        "valid_w": val_w,
        "uv_e": uv_e,
        "conf_e": conf_e,
        "valid_e": val_e,
    }
