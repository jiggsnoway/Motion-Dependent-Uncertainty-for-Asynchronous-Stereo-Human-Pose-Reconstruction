"""Module 7 — Versioned Phase P1 Stratified Synthetic Benchmark with Disjoint Splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from research_pivot_multiview.p1.camera_model import CameraModel
from research_pivot_multiview.synthetic_benchmark import BONE_PAIRS, JOINT_NAMES, RIG_SPECS, CAL_ROOT


SPLIT_SEEDS = {
    "LEGACY_P0_DEV_EXAMINED": [100, 101, 102, 200, 201, 202],
    "P1_DEV_CAL": [1100, 1101, 1102, 1103],
    "P1_DEV_VAL": [1200, 1201, 1202, 1203, 1204, 1205, 1206, 1207],
    "P2_FINAL_RESERVED": [2100, 2101, 2102, 2103, 2104, 2105, 2106, 2107],
}


@dataclass(frozen=True)
class P1ScenarioConfig:
    scenario_id: str
    fps_w: float = 60.0
    fps_e: float = 60.0
    offset_true_ms: float = 0.0
    drift_ppm: float = 0.0
    vfr_jitter_ms: float = 0.0
    pixel_noise_px: float = 1.5
    correlated_noise_rho: float = 0.0
    outlier_rate: float = 0.0
    outlier_mag_px: float = 55.0
    miscalibrated_conf: bool = False
    missing_joint_rate: float = 0.0
    view_dropout_burst: bool = False
    calib_perturb_px: float = 0.0
    motion_family: str = "sprint_3.5mps"
    rig_name: str = "court2_01_23"
    two_person_crossing: bool = False
    seed: int = 1200


def load_p1_camera_pair(rig_name: str) -> Tuple[CameraModel, CameraModel]:
    """Load exact local CalTennis CameraModels (plus optional narrow 1.5m degenerate rig)."""
    if rig_name == "degenerate_narrow_1.5m":
        cam_w = CameraModel.from_calib_json(CAL_ROOT / RIG_SPECS["court2_01_23"][0], name="narrow_W")
        # Shift W center only 1.5 m laterally from W to create narrow-angle degeneracy
        C_e = cam_w.C_world + np.array([1.5, 0.2, 0.0])
        R_e = cam_w.R_w2c.copy()
        t_e = -R_e @ C_e
        P_e = cam_w.K @ np.hstack([R_e, t_e.reshape(3, 1)])
        cam_e = CameraModel("narrow_E_1.5m", cam_w.K.copy(), R_e, t_e, P_e, C_e, "pinhole", None, 2.0, cam_w.image_shape)
        return cam_w, cam_e
    w_rel, e_rel = RIG_SPECS[rig_name]
    return (
        CameraModel.from_calib_json(CAL_ROOT / w_rel, name=f"{rig_name}_W"),
        CameraModel.from_calib_json(CAL_ROOT / e_rel, name=f"{rig_name}_E"),
    )


def evaluate_p1_trajectory(
    t_s: np.ndarray, motion_family: str, traj_seed: int, lateral_shift_m: float = 0.0
) -> np.ndarray:
    """Continuous-time 8-joint articulated upper-body trajectory (m)."""
    rng = np.random.default_rng(traj_seed)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=4)
    x0 = float(rng.uniform(-1.5, 2.0))
    y0 = float(rng.uniform(3.5, 7.5)) + lateral_shift_m

    pts = np.zeros((len(t_s), len(JOINT_NAMES), 3), dtype=np.float64)
    for k, t in enumerate(t_s):
        if motion_family == "static":
            cx, cy, cz = x0, y0, 0.92
            yaw, lean, arm_ang = 0.1, 0.08, 0.4
        elif motion_family == "slow_walk":
            cx = x0 + 0.6 * np.sin(0.9 * t + ph[0])
            cy = y0 + 0.3 * np.cos(0.7 * t + ph[1])
            cz = 0.92 + 0.02 * np.sin(2.0 * t)
            yaw = 0.2 * np.sin(0.8 * t + ph[2])
            lean = 0.12 + 0.04 * np.sin(1.1 * t)
            arm_ang = 0.5 + 0.3 * np.sin(1.3 * t)
        elif motion_family == "epipolar_parallel":
            # Moves predominantly along camera-baseline axis (tests offset observability limits)
            cx = x0 + 0.25 * np.sin(1.4 * t + ph[0])
            cy = y0 + 2.1 * np.sin(1.7 * t + ph[1])
            cz = 0.91 + 0.03 * np.cos(3.0 * t)
            yaw = 0.15 * np.sin(1.2 * t)
            lean = 0.18 + 0.08 * np.sin(2.0 * t)
            arm_ang = 0.5 + 0.6 * np.sin(2.5 * t)
        elif motion_family == "sprint_3.5mps":
            cx = x0 + 2.2 * np.sin(1.6 * t + ph[0])
            cy = y0 + 1.0 * np.cos(1.3 * t + ph[1])
            cz = 0.90 + 0.05 * np.sin(4.0 * t)
            yaw = 0.5 * np.sin(1.5 * t + ph[2])
            lean = 0.25 + 0.12 * np.sin(2.5 * t)
            arm_ang = 0.6 + 0.9 * np.sin(3.2 * t)
        elif motion_family == "curved_accel_6.0mps":
            # High-curvature nonperiodic figure-8 spiral + rapid chirp acceleration
            w = 2.0 + 0.35 * t
            cx = x0 + 1.8 * np.sin(w * t + ph[0]) + 0.4 * np.cos(0.7 * t)
            cy = y0 + 1.2 * np.sin(2.0 * w * t + ph[1])
            cz = 0.88 + 0.06 * np.sin(3.5 * t)
            yaw = 0.9 * np.sin(2.8 * t + ph[2])
            lean = 0.28 + 0.18 * np.cos(3.2 * t)
            arm_ang = 0.4 + 2.2 * np.sin(4.8 * t + ph[3])
        elif motion_family == "unseen_p2_chirp":
            # Strictly reserved unseen motion family for Phase P2 final evaluation
            cx = x0 + 2.0 * np.cos(1.9 * t + 0.15 * t * t + ph[0])
            cy = y0 + 1.1 * np.sin(2.4 * t + ph[1])
            cz = 0.89 + 0.05 * np.cos(5.0 * t)
            yaw = 0.7 * np.cos(2.6 * t + ph[2])
            lean = 0.24 + 0.16 * np.sin(3.8 * t)
            arm_ang = 0.5 + 2.5 * np.cos(5.6 * t + 0.2 * t * t)
        else:
            raise ValueError(f"Unknown motion_family: {motion_family}")

        u_lat = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        u_fwd = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
        u_spine = np.sin(lean) * u_fwd + np.cos(lean) * np.array([0.0, 0.0, 1.0])
        pelvis = np.array([cx, cy, cz])
        l_hip, r_hip = pelvis + 0.13 * u_lat, pelvis - 0.13 * u_lat
        mid_sh = pelvis + 0.48 * u_spine
        l_sh, r_sh = mid_sh + 0.19 * u_lat, mid_sh - 0.19 * u_lat

        r_dir1 = np.cos(arm_ang) * u_fwd - 0.5 * np.sin(arm_ang) * u_lat - 0.4 * np.array([0.0, 0.0, 1.0])
        r_dir1 /= np.linalg.norm(r_dir1)
        r_elb = r_sh + 0.30 * r_dir1
        r_dir2 = np.cos(1.3 * arm_ang) * u_fwd + 0.6 * np.array([0.0, 0.0, 1.0]) - 0.3 * u_lat
        r_dir2 /= np.linalg.norm(r_dir2)
        r_wri = r_elb + 0.26 * r_dir2

        l_dir1 = 0.6 * u_fwd + 0.5 * u_lat - 0.6 * np.array([0.0, 0.0, 1.0])
        l_dir1 /= np.linalg.norm(l_dir1)
        l_elb = l_sh + 0.30 * l_dir1
        l_dir2 = 0.7 * u_fwd + 0.3 * np.array([0.0, 0.0, 1.0]) + 0.2 * u_lat
        l_dir2 /= np.linalg.norm(l_dir2)
        l_wri = l_elb + 0.26 * l_dir2
        pts[k] = np.stack([l_sh, r_sh, l_elb, r_elb, l_wri, r_wri, l_hip, r_hip], axis=0)
    return pts


def _apply_corruptions(
    uv_clean: np.ndarray, rng: np.random.Generator, cfg: P1ScenarioConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, j_cnt, _ = uv_clean.shape
    noise = rng.normal(0.0, cfg.pixel_noise_px, size=(n, j_cnt, 2))
    # Optional temporally correlated detector error (violates AST-Cov IID residual assumption)
    if cfg.correlated_noise_rho > 0.0:
        rho = cfg.correlated_noise_rho
        sc = np.sqrt(max(1e-6, 1.0 - rho * rho))
        for k in range(1, n):
            noise[k] = rho * noise[k - 1] + sc * noise[k]

    uv = uv_clean + noise
    conf = np.clip(0.92 - 0.03 * np.linalg.norm(noise, axis=-1), 0.35, 0.99)
    valid = np.ones((n, j_cnt), dtype=bool)

    if cfg.outlier_rate > 0.0:
        out_m = rng.random((n, j_cnt)) < cfg.outlier_rate
        angles = rng.uniform(0.0, 2.0 * np.pi, size=(n, j_cnt))
        mags = rng.uniform(0.5 * cfg.outlier_mag_px, cfg.outlier_mag_px, size=(n, j_cnt))
        uv[out_m, 0] += mags[out_m] * np.cos(angles[out_m])
        uv[out_m, 1] += mags[out_m] * np.sin(angles[out_m])
        if cfg.miscalibrated_conf:
            conf[out_m] = rng.uniform(0.84, 0.97, size=int(np.sum(out_m)))
        else:
            conf[out_m] = rng.uniform(0.15, 0.42, size=int(np.sum(out_m)))

    if cfg.missing_joint_rate > 0.0:
        drop = rng.random((n, j_cnt)) < cfg.missing_joint_rate
        uv[drop] = np.nan
        conf[drop] = 0.0
        valid[drop] = False

    if cfg.view_dropout_burst and n >= 30:
        valid[n // 3 : n // 3 + max(8, n // 12), :] = False
        uv[n // 3 : n // 3 + max(8, n // 12)] = np.nan
        conf[n // 3 : n // 3 + max(8, n // 12)] = 0.0
    return uv, conf, valid


def generate_p1_episode(cfg: P1ScenarioConfig, duration_s: float = 3.5) -> Dict[str, object]:
    """Generate deterministic P1 synthetic episode with exact GT & explicit non-Gaussian options."""
    rng = np.random.default_rng(cfg.seed)
    cam_w_true, cam_e_true = load_p1_camera_pair(cfg.rig_name)

    tw_s = np.arange(0.0, duration_s, 1.0 / cfg.fps_w)
    is_sync = (cfg.offset_true_ms == 0.0 and cfg.drift_ppm == 0.0 and abs(cfg.fps_w - cfg.fps_e) < 1e-6 and cfg.vfr_jitter_ms == 0.0)
    e_phase = 0.0 if is_sync else (0.5 / cfg.fps_e)
    te_rec_s = np.arange(e_phase, duration_s + max(0.0, cfg.offset_true_ms / 1000.0) + 0.15, 1.0 / cfg.fps_e)
    if cfg.vfr_jitter_ms > 0.0:
        jitter = rng.uniform(-cfg.vfr_jitter_ms / 1000.0, cfg.vfr_jitter_ms / 1000.0, size=len(te_rec_s))
        te_rec_s = np.maximum.accumulate(te_rec_s + jitter)
    te_true_s = te_rec_s - (cfg.offset_true_ms / 1000.0) - (cfg.drift_ppm * 1e-6) * te_rec_s

    X_gt_w = evaluate_p1_trajectory(tw_s, cfg.motion_family, traj_seed=cfg.seed)
    X_gt_e = evaluate_p1_trajectory(te_true_s, cfg.motion_family, traj_seed=cfg.seed)
    uv_w_c, _ = cam_w_true.project(X_gt_w)
    uv_e_c, _ = cam_e_true.project(X_gt_e)
    uv_w, conf_w, val_w = _apply_corruptions(uv_w_c, rng, cfg)
    uv_e, conf_e, val_e = _apply_corruptions(uv_e_c, rng, cfg)

    # Calibration perturbation (corrupt detector-facing vs estimator camera matrix mismatch)
    cam_w_est, cam_e_est = cam_w_true, cam_e_true
    if cfg.calib_perturb_px > 0.0:
        K_pert = cam_e_true.K.copy()
        K_pert[0, 2] += cfg.calib_perturb_px
        K_pert[1, 2] -= 0.7 * cfg.calib_perturb_px
        P_pert = K_pert @ np.hstack([cam_e_true.R_w2c, cam_e_true.t_w2c.reshape(3, 1)])
        cam_e_est = CameraModel(cam_e_true.name + "_pert", K_pert, cam_e_true.R_w2c, cam_e_true.t_w2c, P_pert, cam_e_true.C_world, cam_e_true.camera_model, cam_e_true.dist_coeffs)

    out = {
        "config": cfg,
        "cam_w": cam_w_est,
        "cam_e": cam_e_est,
        "tw_s": tw_s,
        "te_rec_s": te_rec_s,
        "X_gt_at_w": X_gt_w,
        "uv_w": uv_w,
        "conf_w": conf_w,
        "valid_w": val_w,
        "uv_e": uv_e,
        "conf_e": conf_e,
        "valid_e": val_e,
    }

    if cfg.two_person_crossing:
        # Add crossing intruder trajectory & synthetic identity-swap labels
        X2_w = evaluate_p1_trajectory(tw_s, cfg.motion_family, traj_seed=cfg.seed + 50, lateral_shift_m=0.8)
        X2_e = evaluate_p1_trajectory(te_true_s, cfg.motion_family, traj_seed=cfg.seed + 50, lateral_shift_m=0.8)
        uv2_w, _ = cam_w_true.project(X2_w)
        uv2_e, _ = cam_e_true.project(X2_e)
        out["intruder_uv_w"] = uv2_w + rng.normal(0.0, cfg.pixel_noise_px, size=uv2_w.shape)
        out["intruder_uv_e"] = uv2_e + rng.normal(0.0, cfg.pixel_noise_px, size=uv2_e.shape)
    return out


def build_p1_scenarios(seed: int) -> List[P1ScenarioConfig]:
    """Return 15 stratified development scenarios balancing sync, async, noise & geometry."""
    return [
        P1ScenarioConfig("S01_Clean_Sync_60_60", 60.0, 60.0, 0.0, pixel_noise_px=0.0, motion_family="sprint_3.5mps", rig_name="court2_01_23", seed=seed),
        P1ScenarioConfig("S02_Sync_Noise1.5px", 60.0, 60.0, 0.0, pixel_noise_px=1.5, motion_family="sprint_3.5mps", rig_name="court2_01_23", seed=seed),
        P1ScenarioConfig("S03_Async_60_60_Off25ms", 60.0, 60.0, 25.0, pixel_noise_px=1.5, motion_family="sprint_3.5mps", rig_name="court2_01_23", seed=seed),
        P1ScenarioConfig("S04_Async_30_60_Off45ms", 30.0, 60.0, 45.0, pixel_noise_px=1.5, motion_family="sprint_3.5mps", rig_name="court1_02_18", seed=seed),
        P1ScenarioConfig("S05_Async_30_60_Drift40ms_Curved", 30.0, 60.0, 40.0, drift_ppm=350.0, pixel_noise_px=1.5, motion_family="curved_accel_6.0mps", rig_name="court1_02_18", seed=seed),
        P1ScenarioConfig("S06_Async_30_60_Off80ms", 30.0, 60.0, 80.0, pixel_noise_px=1.5, motion_family="sprint_3.5mps", rig_name="court1_02_18", seed=seed),
        P1ScenarioConfig("S07_VFR_Jitter5ms_Async", 30.0, 60.0, 35.0, vfr_jitter_ms=5.0, pixel_noise_px=1.5, motion_family="sprint_3.5mps", rig_name="court1_02_18", seed=seed),
        P1ScenarioConfig("S08_SlowMotion_Async40ms", 30.0, 60.0, 40.0, pixel_noise_px=1.5, motion_family="slow_walk", rig_name="court5_09_18", seed=seed),
        P1ScenarioConfig("S09_MissingJoint25pct_Async", 60.0, 60.0, 25.0, pixel_noise_px=1.5, missing_joint_rate=0.25, motion_family="sprint_3.5mps", rig_name="court5_09_18", seed=seed),
        P1ScenarioConfig("S10_ViewDropoutBurst_Async", 60.0, 60.0, 25.0, pixel_noise_px=1.5, view_dropout_burst=True, motion_family="sprint_3.5mps", rig_name="court2_01_23", seed=seed),
        P1ScenarioConfig("S11_OverconfOutlier10pct", 60.0, 60.0, 0.0, pixel_noise_px=1.8, outlier_rate=0.10, miscalibrated_conf=True, motion_family="sprint_3.5mps", rig_name="court2_01_23", seed=seed),
        P1ScenarioConfig("S12_CorrelatedNoise_NonIID_Async", 30.0, 60.0, 35.0, pixel_noise_px=2.2, correlated_noise_rho=0.75, motion_family="curved_accel_6.0mps", rig_name="court1_02_18", seed=seed),
        P1ScenarioConfig("S13_CalibPerturb_3px_Async", 30.0, 60.0, 35.0, pixel_noise_px=1.5, calib_perturb_px=3.0, motion_family="sprint_3.5mps", rig_name="court1_02_18", seed=seed),
        P1ScenarioConfig("S14_TwoPersonCrossing_Async", 60.0, 60.0, 25.0, pixel_noise_px=1.5, motion_family="sprint_3.5mps", rig_name="court2_01_23", two_person_crossing=True, seed=seed),
        P1ScenarioConfig("S15_Compound_Async_Outlier_Narrow", 30.0, 60.0, 35.0, pixel_noise_px=2.0, outlier_rate=0.06, miscalibrated_conf=True, missing_joint_rate=0.15, rig_name="degenerate_narrow_1.5m", motion_family="sprint_3.5mps", seed=seed),
    ]
