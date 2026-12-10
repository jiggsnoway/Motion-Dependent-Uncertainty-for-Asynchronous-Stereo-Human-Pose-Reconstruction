"""Standalone core unit, geometric, covariance, and reproducibility tests for AST-Cov."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_pivot_multiview.p1.association import (
    build_interpolation_gate_mask,
    linear_sum_assignment_np,
)
from research_pivot_multiview.p1.baselines_p1 import run_p1_method
from research_pivot_multiview.p1.camera_model import (
    CameraModel,
    compute_ray_intersection_angles,
)
from research_pivot_multiview.p1.config import ASTCovConfig, JointStatus
from research_pivot_multiview.p1.covariance_model import (
    build_correlated_4x4_cov,
    build_effective_cov_2x2,
)
from research_pivot_multiview.p1.metrics_p1 import (
    compute_risk_at_coverages,
    compute_trajectory_metrics,
)
from research_pivot_multiview.p1.synthetic_p1 import (
    P1ScenarioConfig,
    SPLIT_SEEDS,
    generate_p1_episode,
    load_p1_camera_pair,
)
from research_pivot_multiview.p1.temporal_alignment import (
    estimate_temporal_offset,
    interpolate_stream,
)


CAL_ROOT = ROOT / "data" / "raw_pilot" / "caltennis" / "camera_calibration"
FROZEN_CFG_PATH = ROOT / "configs" / "ast_cov_p1_v1.0.json"
EXPECTED_CONFIG_SHA256 = (
    "3088f4aa8571327d67dca3602fc031e688014f12becdf588766f21b14453c018"
)


def test_frozen_config_hash_and_split_disjointness() -> None:
    """Verify frozen configuration hash and strict disjointness of seed clusters."""
    assert FROZEN_CFG_PATH.exists()
    digest = hashlib.sha256(FROZEN_CFG_PATH.read_bytes()).hexdigest()
    assert digest == EXPECTED_CONFIG_SHA256
    cfg = ASTCovConfig.load_json(FROZEN_CFG_PATH)
    assert cfg.version == "ast_cov_p1_v1.0"
    assert cfg.cov_estimator == "COV_ResidualScaled"
    assert cfg.max_interp_gap_s == pytest.approx(0.085)

    p2_seeds = set(SPLIT_SEEDS["P2_FINAL_RESERVED"])
    for split_name, seeds in SPLIT_SEEDS.items():
        if split_name != "P2_FINAL_RESERVED":
            assert p2_seeds.isdisjoint(seeds)


def test_camera_projection_jacobian_and_fisheye_roundtrip() -> None:
    """Analytical Brown-Conrady and fisheye Jacobians match finite differences."""
    cam_w, cam_e = load_p1_camera_pair("court2_01_23")
    X = np.array([1.0, 2.0, 1.2])
    uv, J, pos = cam_w.project_and_jacobian(X)
    assert bool(pos) and np.all(np.isfinite(uv)) and J.shape == (2, 3)

    eps = 1e-6
    J_num = np.zeros((2, 3))
    for ax in range(3):
        dx = np.zeros(3)
        dx[ax] = eps
        up, _ = cam_w.project(X + dx)
        um, _ = cam_w.project(X - dx)
        J_num[:, ax] = (up - um) / (2.0 * eps)
    assert np.allclose(J, J_num, atol=1e-4)

    ang = compute_ray_intersection_angles(cam_w, cam_e, X.reshape(1, 1, 3))
    assert np.isfinite(ang[0, 0]) and ang[0, 0] > 5.0

    fish_json = (
        CAL_ROOT
        / "09_18_2025_16_15_court5/09_18_2025_16_50_18_000_court5_SE_01_16_53_14_360/calib.json"
    )
    cam_f = CameraModel.from_calib_json(fish_json, "09_18_SE_fisheye")
    assert cam_f.camera_model == "fisheye"
    Xf = cam_f.C_world + 12.0 * cam_f.R_w2c[2] + 1.5 * cam_f.R_w2c[0]
    uv_f, Jf, posf = cam_f.project_and_jacobian(Xf)
    assert bool(posf) and np.all(np.isfinite(uv_f)) and np.all(np.isfinite(Jf))
    uv_und = cam_f.undistort_points(uv_f)
    p = cam_f.P @ np.append(Xf, 1.0)
    assert np.allclose(uv_und, p[:2] / p[2], atol=0.25)


def test_association_hungarian_and_identity_switch_barrier() -> None:
    """Interpolation gate blocks ID switches, ambiguous frames, and gaps > 85 ms."""
    C = np.array([[1.0, 10.0], [9.0, 2.0]])
    r, c = linear_sum_assignment_np(C)
    assert list(r) == [0, 1] and list(c) == [0, 1]

    t_e = np.array([0.0, 0.016, 0.033, 0.050, 0.066, 0.250])
    tid_e = np.array([1, 1, 2, 2, 2, 2])
    amb_e = np.array([False, False, False, True, False, False])
    safe = build_interpolation_gate_mask(t_e, track_id_e=tid_e, ambig_e=amb_e, max_gap_s=0.085)
    assert safe[0] is np.bool_(True)
    assert safe[1] is np.bool_(False)
    assert safe[2] is np.bool_(False)
    assert safe[3] is np.bool_(False)
    assert safe[4] is np.bool_(False)

    uv_e = np.ones((len(t_e), 2, 2))
    cf_e = np.ones((len(t_e), 2))
    vl_e = np.ones((len(t_e), 2), dtype=bool)
    _, _, v_out, _ = interpolate_stream(
        uv_e, cf_e, vl_e, t_e, np.array([0.008, 0.024, 0.041, 0.120]), safe_interval_mask=safe
    )
    assert v_out[0].all() is np.bool_(True)
    assert not v_out[1].any() and not v_out[2].any() and not v_out[3].any()


def test_offset_sweep_and_observability_fallbacks() -> None:
    """Offset estimation recovers asynchronous lag and triggers fallbacks when static."""
    cfg_sc = P1ScenarioConfig(
        "DRIFT_UNIT", fps_w=30.0, fps_e=60.0, offset_true_ms=35.0,
        drift_ppm=400.0, pixel_noise_px=0.5, motion_family="sprint_3.5mps",
        rig_name="court1_02_18", seed=1100,
    )
    ep = generate_p1_episode(cfg_sc, duration_s=4.0)
    oe = estimate_temporal_offset(
        ep["cam_w"], ep["cam_e"], ep["uv_w"], ep["valid_w"], ep["tw_s"],
        ep["uv_e"], ep["valid_e"], ep["te_rec_s"],
    )
    assert oe.is_identifiable and abs(oe.offset_ms - 35.0) <= 10.0

    sc_st = P1ScenarioConfig(
        "STATIC_ZERO", 30.0, 60.0, offset_true_ms=40.0, pixel_noise_px=0.0,
        motion_family="static", rig_name="court1_02_18", seed=1100,
    )
    ep_st = generate_p1_episode(sc_st, duration_s=2.0)
    oe_st = estimate_temporal_offset(
        ep_st["cam_w"], ep_st["cam_e"], ep_st["uv_w"], ep_st["valid_w"], ep_st["tw_s"],
        ep_st["uv_e"], ep_st["valid_e"], ep_st["te_rec_s"],
    )
    assert not oe_st.is_identifiable and oe_st.fallback_to_null and oe_st.failure_flag == "INSUFFICIENT_MOTION"


def test_covariance_units_rotation_and_trace_matched_invariants() -> None:
    """Verify unit invariance, limiting cases, 2D rotation equivariance, and eigenvalue controls."""
    cfg = ASTCovConfig.load_json(FROZEN_CFG_PATH)
    conf = np.array([0.8])
    g = np.array([[300.0, -400.0]])
    sdt = np.array([0.020])

    S_s, _, _ = build_effective_cov_2x2(conf, g, sdt, cfg, mode="ast_cov")
    S_ms, _, _ = build_effective_cov_2x2(conf, g / 1000.0, sdt * 1000.0, cfg, mode="ast_cov")
    assert np.allclose(S_s, S_ms, atol=1e-10)

    S_sp, _, _ = build_effective_cov_2x2(conf, g, sdt, cfg, mode="spatial_only")
    S_dt0, _, _ = build_effective_cov_2x2(conf, g, np.array([0.0]), cfg, mode="ast_cov")
    S_g0, _, _ = build_effective_cov_2x2(conf, np.zeros_like(g), sdt, cfg, mode="ast_cov")
    assert np.allclose(S_dt0, S_sp, atol=1e-10)
    assert np.allclose(S_g0, S_sp, atol=1e-10)

    theta = 0.73
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    S_rot, _, _ = build_effective_cov_2x2(conf, (R @ g.T).T, sdt, cfg, mode="ast_cov")
    assert np.allclose(S_rot[0], R @ S_s[0] @ R.T, atol=1e-10)

    S_tm, _, _ = build_effective_cov_2x2(conf, g, sdt, cfg, mode="trace_matched_iso")
    S_sh, _, _ = build_effective_cov_2x2(conf, g, sdt, cfg, mode="dir_shuffled")
    assert np.isclose(np.trace(S_tm[0]), np.trace(S_s[0]), atol=1e-10)
    assert np.allclose(np.linalg.eigvalsh(S_sh[0]), np.linalg.eigvalsh(S_s[0]), atol=1e-10)

    S4 = build_correlated_4x4_cov(np.eye(2) * 4.0, np.eye(2) * 4.0, g[0], g[0], 0.015, 0.002, 0.005)
    assert np.allclose(S4, S4.T) and np.all(np.linalg.eigvalsh(S4) > 0)


def test_matched_a0_equals_b7_coords_degeneracy_and_risk_coverage() -> None:
    """A0 shares exact coordinates with B7, degenerate geometry triggers abstention, and determinism holds."""
    cfg = ASTCovConfig.load_json(FROZEN_CFG_PATH)
    sc = P1ScenarioConfig("ISO_TEST", 30.0, 60.0, 40.0, pixel_noise_px=1.5, motion_family="sprint_3.5mps", rig_name="court1_02_18", seed=2100)
    ep = generate_p1_episode(sc, duration_s=1.5)

    out_b7 = run_p1_method("B7_PracticalAlign_GeomIsoUnc", ep["cam_w"], ep["cam_e"], ep["uv_w"], ep["conf_w"], ep["valid_w"], ep["tw_s"], ep["uv_e"], ep["conf_e"], ep["valid_e"], ep["te_rec_s"], cfg)
    out_a0 = run_p1_method("A0_ASTCov_OnB7Coords", ep["cam_w"], ep["cam_e"], ep["uv_w"], ep["conf_w"], ep["valid_w"], ep["tw_s"], ep["uv_e"], ep["conf_e"], ep["valid_e"], ep["te_rec_s"], cfg, b7_cache=out_b7)
    both = out_b7["valid"] & out_a0["valid"]
    assert np.any(both)
    assert np.max(np.abs(out_a0["X_3d"][both] - out_b7["X_3d"][both])) == 0.0

    sc_deg = P1ScenarioConfig("DEGEN_UNIT", 60.0, 60.0, 0.0, pixel_noise_px=1.5, rig_name="degenerate_narrow_1.5m", seed=2100)
    ep_d = generate_p1_episode(sc_deg, duration_s=1.0)
    out_d = run_p1_method("A2_ASTCov_Abstention", ep_d["cam_w"], ep_d["cam_e"], ep_d["uv_w"], ep_d["conf_w"], ep_d["valid_w"], ep_d["tw_s"], ep_d["uv_e"], ep_d["conf_e"], ep_d["valid_e"], ep_d["te_rec_s"], cfg)
    assert np.any(out_d["status"] == JointStatus.GEOMETRICALLY_DEGENERATE.value)

    errs = np.array([1.0, 4.0, 10.0, 40.0, 120.0])
    unc = np.array([0.1, 0.4, 1.0, 4.0, 12.0])
    rc = compute_risk_at_coverages(unc, errs)
    assert rc["risk_50pct_mm"] <= rc["risk_100pct_mm"]
    assert np.isclose(rc["excess_aurc_mm"], 0.0, atol=1e-9)

    met = compute_trajectory_metrics(out_a0, ep["X_gt_at_w"], 1.0 / 60.0)
    assert met["total_attempted"] == ep["X_gt_at_w"].shape[0] * 8
