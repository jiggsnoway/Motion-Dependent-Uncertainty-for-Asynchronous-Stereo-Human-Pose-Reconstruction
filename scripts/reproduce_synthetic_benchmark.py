"""Phase P2 Step 2 — Frozen Confirmatory Synthetic Evaluation (19 Regimes x 8 Reserved Seeds = 152 Trajectories)."""

from __future__ import annotations

import json
import platform
import sys
import time
import tracemalloc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_pivot_multiview.p1.association import (
    associate_cross_view_detections,
    build_interpolation_gate_mask,
    track_single_view_detections,
)
from research_pivot_multiview.p1.baselines_p1 import run_p1_method
from research_pivot_multiview.p1.config import ASTCovConfig, JointStatus
from research_pivot_multiview.p1.metrics_p1 import paired_trajectory_bootstrap_ci
from research_pivot_multiview.p1.synthetic_p1 import JOINT_NAMES, P1ScenarioConfig, SPLIT_SEEDS
from research_pivot_multiview.p1.temporal_alignment import estimate_temporal_offset
from research_pivot_multiview.p1.triangulation_and_cov import triangulate_and_propagate
from research_pivot_multiview.p2.p2_eval_utils import (
    build_p2_scenarios,
    compute_p2_detailed_metrics,
    exact_paired_sign_flip_p,
    generate_p2_episode,
    get_process_rss_mb,
    holm_bonferroni_adjust,
)
from src.tracking.court_roi import build_ground_homography_inv

P1_DIR = ROOT / "data" / "experiments" / "pivot_p1"
P2_PROTO = ROOT / "data" / "experiments" / "pivot_p2" / "pivot_p2_frozen_protocol_verification.json"
P2_DIR = ROOT / "outputs" / "synthetic_repro"
RAW_DIR = P2_DIR / "raw_artifacts"
P2_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)


def _mean_safe(vals):
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if len(a) else np.nan


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    cfg = ASTCovConfig.load_json(P1_DIR / "frozen_practical_config.json")
    proto = json.loads((P2_PROTO).read_text(encoding="utf-8"))
    seeds = SPLIT_SEEDS["P2_FINAL_RESERVED"]  # [2100..2107] untouched!
    sc_template = build_p2_scenarios(seeds[0])
    rng_ctrl = np.random.default_rng(int(proto.get("stochastic_control_seed", 31415)))

    methods_all = [
        "B0_DLT_Nearest", "B1_ConfWeightedDLT_Nearest", "B2_NonlinearL2_Nearest",
        "B3_RobustHuber_Nearest", "B4_PracticalAlign_DLT", "B5_PracticalAlign_HuberNL",
        "B6_PracticalAlign_IsoCovWeightedNL", "B6_Repo_StrictMatch",
        "B7_PracticalAlign_GeomIsoUnc", "B8_PracticalAlign_TempSmooth",
        "B9_Literature_UPoseStyle_Iso", "B10_GeomOnly_Abstention",
        "B11_ConfOnly_Abstention", "B12_ReprojOnly_Abstention",
        "A0_ASTCov_OnB7Coords", "A1_ASTCov_InOpt", "A2_ASTCov_Abstention",
        "Oracle_TempInterp_HuberNL", "Oracle_ASTCov",
    ]
    controls_unc = [
        "A0_ASTCov_OnB7Coords", "CTRL_SpatialOnly", "CTRL_TraceMatchedIso",
        "CTRL_DirShuffled", "CTRL_DirRotated90", "CTRL_SpeedOnly",
        "CTRL_GeomOnly", "CTRL_TimeUncOnly", "CTRL_Random", "CTRL_OracleTrueErr",
    ]

    per_traj_rows = []
    main_e2e_rows = []
    matched_rows = []
    rc_rows = []
    cov_rec_rows = []
    neg_ctrl_rows = []
    full_acc_rows = []
    align_rows = []
    degen_rows = []
    cal_est_rows = []
    op_reg_rows = []
    assoc_rows = []
    raw_npz = {}

    traj_store = {}  # (sc_id, method_or_ctrl) -> list of metric dicts

    print(f"Running frozen P2_FINAL_RESERVED across {len(sc_template)} regimes x {len(seeds)} seeds = {len(sc_template)*len(seeds)} trajectories...")
    for sc_base in sc_template:
        sc_id = sc_base.scenario_id
        eps_by_s, outs_by_s, cms_by_s = [], [], []

        for sd in seeds:
            sc_sd = P1ScenarioConfig(**{**sc_base.__dict__, "seed": sd})
            ep = generate_p2_episode(sc_sd, duration_s=2.5)
            eps_by_s.append(ep)
            ep_outs = {}

            out_b7 = run_p1_method(
                "B7_PracticalAlign_GeomIsoUnc", ep["cam_w"], ep["cam_e"],
                ep["uv_w"], ep["conf_w"], ep["valid_w"], ep["tw_s"],
                ep["uv_e"], ep["conf_e"], ep["valid_e"], ep["te_rec_s"], cfg,
            )
            ep_outs["B7_PracticalAlign_GeomIsoUnc"] = out_b7
            for m in methods_all:
                if m == "B7_PracticalAlign_GeomIsoUnc":
                    continue
                ex = {"oracle_offset_ms": sc_sd.offset_true_ms, "oracle_drift_ppm": sc_sd.drift_ppm} if "Oracle" in m else {}
                ep_outs[m] = run_p1_method(
                    m, ep["cam_w"], ep["cam_e"],
                    ep["uv_w"], ep["conf_w"], ep["valid_w"], ep["tw_s"],
                    ep["uv_e"], ep["conf_e"], ep["valid_e"], ep["te_rec_s"], cfg,
                    b7_cache=out_b7, **ex,
                )

            # Mandatory exact A0 == B7 coordinate invariant check
            both_a0_b7 = ep_outs["A0_ASTCov_OnB7Coords"]["valid"] & out_b7["valid"]
            if np.any(both_a0_b7):
                diff = float(np.max(np.abs(ep_outs["A0_ASTCov_OnB7Coords"]["X_3d"][both_a0_b7] - out_b7["X_3d"][both_a0_b7])))
                assert diff == 0.0, f"CRITICAL: A0 != B7 coordinates on {sc_id} seed {sd}: max_diff={diff}"

            for cm_nm in controls_unc:
                if cm_nm not in ep_outs:
                    ep_outs[cm_nm] = run_p1_method(
                        cm_nm, ep["cam_w"], ep["cam_e"],
                        ep["uv_w"], ep["conf_w"], ep["valid_w"], ep["tw_s"],
                        ep["uv_e"], ep["conf_e"], ep["valid_e"], ep["te_rec_s"], cfg,
                        b7_cache=out_b7, X_gt=ep["X_gt_at_w"], rng=rng_ctrl,
                    )

            outs_by_s.append(ep_outs)

            # Common support mask across core practical reconstructors
            cm = np.ones_like(out_b7["valid"], dtype=bool)
            for k in ("B0_DLT_Nearest", "B2_NonlinearL2_Nearest", "B3_RobustHuber_Nearest", "B5_PracticalAlign_HuberNL", "B7_PracticalAlign_GeomIsoUnc", "A1_ASTCov_InOpt"):
                cm &= ep_outs[k]["valid"]
            cm[0, :] = False
            cm[-1, :] = False
            cms_by_s.append(cm)

            # Save raw snapshot on seed 2100 for key regimes
            if sd == seeds[0] and sc_id in ("S04_Async_30_60_Off45ms", "S05_Async_30_60_Drift40ms_Curved", "S11_OverconfOutlier10pct", "S15_Compound_Async_Outlier_Narrow", "S16_UnseenChirp_Async_30_60_Off45ms", "S18_UnseenChirp_HeavyTailStudentT_Async"):
                raw_npz[f"{sc_id}_X_gt"] = ep["X_gt_at_w"]
                raw_npz[f"{sc_id}_common_mask"] = cm
                for kk in ("B5_PracticalAlign_HuberNL", "B7_PracticalAlign_GeomIsoUnc", "A0_ASTCov_OnB7Coords", "A1_ASTCov_InOpt", "A2_ASTCov_Abstention", "CTRL_TraceMatchedIso", "CTRL_DirShuffled"):
                    raw_npz[f"{sc_id}_{kk}_X"] = ep_outs[kk]["X_3d"]
                    raw_npz[f"{sc_id}_{kk}_unc"] = ep_outs[kk]["uncertainty_rms"]
                    raw_npz[f"{sc_id}_{kk}_val"] = ep_outs[kk].get("valid_abstained", ep_outs[kk]["valid"])

            # Alignment observability audit
            oe = out_b7["offset_estimate"]
            align_rows.append({
                "scenario": sc_id, "seed": sd, "true_offset_ms": sc_sd.offset_true_ms, "true_drift_ppm": sc_sd.drift_ppm,
                "est_offset_ms": round(oe.offset_ms, 2), "offset_abs_err_ms": round(abs(oe.offset_ms - sc_sd.offset_true_ms), 2),
                "sigma_offset_ms": round(oe.sigma_offset_ms, 2), "is_identifiable": oe.is_identifiable,
                "is_ambiguous": oe.is_ambiguous, "fallback_to_null": oe.fallback_to_null, "failure_flag": oe.failure_flag,
            })

            # 4 covariance estimators calibration (no recalibration!) on 7 regimes
            if sc_id in ("S02_Sync_Noise1.5px", "S04_Async_30_60_Off45ms", "S11_OverconfOutlier10pct", "S12_CorrelatedNoise_NonIID_Async", "S15_Compound_Async_Outlier_Narrow", "S16_UnseenChirp_Async_30_60_Off45ms", "S18_UnseenChirp_HeavyTailStudentT_Async"):
                for cest in ("COV_FixedFisher", "COV_DevCalibrated", "COV_ResidualScaled", "COV_SandwichIRLS"):
                    oce = triangulate_and_propagate(
                        ep["cam_w"], ep["cam_e"], ep["uv_w"], ep["conf_w"], ep["valid_w"], ep["tw_s"],
                        ep["uv_e"], ep["conf_e"], ep["valid_e"], ep["te_rec_s"], cfg,
                        alignment_mode="practical_interp", triangulation_mode="cov_whitened_huber",
                        cov_mode="ast_cov", cov_estimator=cest, precomputed_offset=out_b7["offset_estimate"],
                    )
                    mce = compute_p2_detailed_metrics(oce, ep["X_gt_at_w"], 1.0 / sc_sd.fps_w, eval_mask=cm)
                    cal_est_rows.append({"scenario": sc_id, "seed": sd, "cov_estimator": cest, **{k: mce[k] for k in ("maha2_mean", "nll_3d", "cov50", "cov80", "cov90", "cov95", "sharpness_logdet", "cov_eig_max_mm", "cov_eig_min_mm", "spearman_u_err", "aurc_mm")}})

            # Two-person Crossing Association Evaluation (S14)
            if sc_sd.two_person_crossing:
                n, ne = len(ep["tw_s"]), len(ep["te_rec_s"])
                bw_l, be_l, uw_l, ue_l = [], [], [], []
                gt_w = np.zeros(n, dtype=int)
                gt_e = np.zeros(ne, dtype=int)
                for k in range(n):
                    u1 = ep["uv_w"][k]
                    b1 = np.array([np.nanmin(u1[:, 0]) - 25, np.nanmin(u1[:, 1]) - 35, np.nanmax(u1[:, 0]) + 25, np.nanmax(u1[:, 1]) + 75])
                    if 20 <= k <= n - 20:
                        u2 = ep["intruder_uv_w"][k]
                        b2 = np.array([np.nanmin(u2[:, 0]) - 25, np.nanmin(u2[:, 1]) - 35, np.nanmax(u2[:, 0]) + 25, np.nanmax(u2[:, 1]) + 75])
                        sw = (k % 7 < 3) and (35 <= k <= n - 30)
                        bw_l.append(np.vstack([b2, b1]) if sw else np.vstack([b1, b2]))
                        uw_l.append(np.stack([u2, u1], axis=0) if sw else np.stack([u1, u2], axis=0))
                        gt_w[k] = 1 if sw else 0
                    else:
                        bw_l.append(b1[None, :]); uw_l.append(u1[None, :, :]); gt_w[k] = 0
                for k in range(ne):
                    u1 = ep["uv_e"][k]
                    b1 = np.array([np.nanmin(u1[:, 0]) - 25, np.nanmin(u1[:, 1]) - 35, np.nanmax(u1[:, 0]) + 25, np.nanmax(u1[:, 1]) + 75])
                    if 20 <= k <= ne - 20:
                        u2 = ep["intruder_uv_e"][k]
                        b2 = np.array([np.nanmin(u2[:, 0]) - 25, np.nanmin(u2[:, 1]) - 35, np.nanmax(u2[:, 0]) + 25, np.nanmax(u2[:, 1]) + 75])
                        se = (k % 5 < 2) and (40 <= k <= ne - 25)
                        be_l.append(np.vstack([b2, b1]) if se else np.vstack([b1, b2]))
                        ue_l.append(np.stack([u2, u1], axis=0) if se else np.stack([u1, u2], axis=0))
                        gt_e[k] = 1 if se else 0
                    else:
                        be_l.append(b1[None, :]); ue_l.append(u1[None, :, :]); gt_e[k] = 0

                tr_w = track_single_view_detections(bw_l, uw_l, [np.ones((len(u), 8)) * 0.9 for u in uw_l], ep["tw_s"], build_ground_homography_inv(ep["cam_w"].P))
                tr_e = track_single_view_detections(be_l, ue_l, [np.ones((len(u), 8)) * 0.9 for u in ue_l], ep["te_rec_s"], build_ground_homography_inv(ep["cam_e"].P))
                safe_e = build_interpolation_gate_mask(ep["te_rec_s"], track_id_e=tr_e["selected_track_id"], ambig_e=tr_e["ambiguous"])
                amb_w = tr_w["ambiguous"].copy()
                # Construct mixed/corrupted primary stream (when track switches to intruder)
                uv_w_mix, uv_e_mix = np.zeros_like(ep["uv_w"]), np.zeros_like(ep["uv_e"])
                acc_tp, acc_fp, acc_fn, amb_cnt, false_rej = 0, 0, 0, 0, 0
                id_sw_incorr, prev_w = 0, -1
                for k in range(n):
                    ke = min(ne - 1, int(np.searchsorted(ep["te_rec_s"], ep["tw_s"][k] + sc_sd.offset_true_ms / 1000.0)))
                    rcv = associate_cross_view_detections(ep["cam_w"], ep["cam_e"], uw_l[k], np.ones((len(uw_l[k]), 8)) * 0.9, bw_l[k], ue_l[ke], np.ones((len(ue_l[ke]), 8)) * 0.9, be_l[ke])
                    iw = rcv["idx_w"] if rcv["matched"] else int(max(0, tr_w["selected_det_idx"][k]))
                    uv_w_mix[k] = uw_l[k][iw]
                    is_gt = (rcv["matched"] and rcv["idx_w"] == gt_w[k] and rcv["idx_e"] == gt_e[ke])
                    if rcv["ambiguous"] or not rcv["matched"]:
                        amb_w[k] = True
                        amb_cnt += 1
                        if is_gt:
                            false_rej += 1
                        acc_fn += 1
                    else:
                        if is_gt:
                            acc_tp += 1
                        else:
                            acc_fp += 1
                            if prev_w != -1 and iw != prev_w:
                                id_sw_incorr += 1
                        prev_w = iw
                for k in range(ne):
                    uv_e_mix[k] = ue_l[k][int(max(0, tr_e["selected_det_idx"][k]))]

                res_a2_mix = run_p1_method("A2_ASTCov_Abstention", ep["cam_w"], ep["cam_e"], uv_w_mix, ep["conf_w"], ep["valid_w"], ep["tw_s"], uv_e_mix, ep["conf_e"], ep["valid_e"], ep["te_rec_s"], cfg)
                res_a3_mix = run_p1_method("A3_ASTCov_AssocGated", ep["cam_w"], ep["cam_e"], uv_w_mix, ep["conf_w"], ep["valid_w"], ep["tw_s"], uv_e_mix, ep["conf_e"], ep["valid_e"], ep["te_rec_s"], cfg, safe_interval_mask=safe_e, ambig_mask_w=amb_w, ambig_mask_e=tr_e["ambiguous"])
                m_a2_m = compute_p2_detailed_metrics(res_a2_mix, ep["X_gt_at_w"], 1.0 / sc_sd.fps_w, use_abstained_valid=True)
                m_a3_m = compute_p2_detailed_metrics(res_a3_mix, ep["X_gt_at_w"], 1.0 / sc_sd.fps_w, use_abstained_valid=True)
                bridged_sw = int(sum(1 for jl in range(len(safe_e)) if safe_e[jl] and tr_e["selected_track_id"][jl] != tr_e["selected_track_id"][jl + 1]))
                assoc_rows.append({
                    "seed": sd, "n_frames": n,
                    "crossview_match_acc": round((acc_tp) / n, 4),
                    "accepted_precision": round(acc_tp / max(1, acc_tp + acc_fp), 4),
                    "accepted_recall": round(acc_tp / max(1, acc_tp + acc_fn), 4),
                    "association_coverage": round((acc_tp + acc_fp) / n, 4),
                    "ambiguous_rate": round(amb_cnt / n, 4),
                    "false_rejection_rate": round(false_rej / n, 4),
                    "id_switch_incorrect_stable": id_sw_incorr,
                    "bridged_id_switches": bridged_sw,
                    "a2_mix_cov": round(m_a2_m["overall_coverage"], 4), "a2_mix_mpjpe_mm": round(m_a2_m["mpjpe_mm"], 2), "a2_mix_cat_pct": round(m_a2_m["catastrophic_gt200mm_pct"], 2),
                    "a3_mix_cov": round(m_a3_m["overall_coverage"], 4), "a3_mix_mpjpe_mm": round(m_a3_m["mpjpe_mm"], 2), "a3_mix_cat_pct": round(m_a3_m["catastrophic_gt200mm_pct"], 2),
                })

            # Geometry degeneracy per-seed on key regimes
            if sc_id in ("S02_Sync_Noise1.5px", "S04_Async_30_60_Off45ms", "S13_CalibPerturb_3px_Async", "S15_Compound_Async_Outlier_Narrow", "S19_UnseenChirp_Compound_Calib_Missing"):
                out_a2 = ep_outs["A2_ASTCov_Abstention"]
                st = out_a2["status"]
                val_ret = out_a2["valid_abstained"]
                val_rej = out_a2["valid"] & (~val_ret)
                err_all = np.linalg.norm(out_a2["X_3d"] - ep["X_gt_at_w"], axis=-1) * 1000.0
                degen_rows.append({
                    "scenario": sc_id, "seed": sd,
                    "median_ray_angle_deg": round(float(np.nanmedian(out_a2["ray_angle_deg"][out_a2["valid"]])), 2) if np.any(out_a2["valid"]) else np.nan,
                    "median_cond_H": round(float(np.nanmedian(out_a2["cond_H"][out_a2["valid"]])), 1) if np.any(out_a2["valid"]) else np.nan,
                    "n_geom_degenerate": int(np.sum(st == JointStatus.GEOMETRICALLY_DEGENERATE.value)),
                    "n_low_conf": int(np.sum(st == JointStatus.LOW_CONFIDENCE.value)),
                    "n_opt_failed": int(np.sum(st == JointStatus.OPTIMIZATION_FAILED.value)),
                    "retained_cov": round(float(np.mean(val_ret)), 4),
                    "retained_mpjpe_mm": round(float(np.mean(err_all[val_ret])), 2) if np.any(val_ret) else np.nan,
                    "rejected_mpjpe_mm": round(float(np.mean(err_all[val_rej])), 2) if np.any(val_rej) else np.nan,
                })

            # Stratified Operating-Regime slices on A0/B7 (S04, S05, S06, S16, S18)
            if sc_id in ("S04_Async_30_60_Off45ms", "S05_Async_30_60_Drift40ms_Curved", "S06_Async_30_60_Off80ms", "S16_UnseenChirp_Async_30_60_Off45ms", "S18_UnseenChirp_HeavyTailStudentT_Async"):
                sp = 0.5 * (np.linalg.norm(out_b7["vel_w_px_s"], axis=-1) + np.linalg.norm(out_b7["vel_e_px_s"], axis=-1))
                med_sp = float(np.nanmedian(sp[cm])) if np.any(cm) else 100.0
                for sl_lbl, sl_m in [("Speed_High", cm & (sp >= med_sp)), ("Speed_Low", cm & (sp < med_sp))]:
                    ma0_s = compute_p2_detailed_metrics(ep_outs["A0_ASTCov_OnB7Coords"], ep["X_gt_at_w"], 1.0 / sc_sd.fps_w, eval_mask=sl_m)
                    mb7_s = compute_p2_detailed_metrics(out_b7, ep["X_gt_at_w"], 1.0 / sc_sd.fps_w, eval_mask=sl_m)
                    op_reg_rows.append({"scenario": sc_id, "seed": sd, "stratum": sl_lbl, "a0_aurc_mm": ma0_s["aurc_mm"], "b7_aurc_mm": mb7_s["aurc_mm"], "delta_aurc_mm": ma0_s["aurc_mm"] - mb7_s["aurc_mm"], "a0_spearman": ma0_s["spearman_u_err"]})

        # Compute per-trajectory & scenario aggregates across 8 seeds
        for m in methods_all:
            use_abs = (m == "A2_ASTCov_Abstention")
            e2e_l = [compute_p2_detailed_metrics(outs_by_s[i][m], eps_by_s[i]["X_gt_at_w"], 1.0 / eps_by_s[i]["config"].fps_w, use_abstained_valid=use_abs) for i in range(len(seeds))]
            mat_l = [compute_p2_detailed_metrics(outs_by_s[i][m], eps_by_s[i]["X_gt_at_w"], 1.0 / eps_by_s[i]["config"].fps_w, eval_mask=cms_by_s[i], use_abstained_valid=use_abs) for i in range(len(seeds))]
            traj_store[(sc_id, m)] = mat_l

            for i, sd in enumerate(seeds):
                if m in ("B0_DLT_Nearest", "B5_PracticalAlign_HuberNL", "B7_PracticalAlign_GeomIsoUnc", "B9_Literature_UPoseStyle_Iso", "A0_ASTCov_OnB7Coords", "A1_ASTCov_InOpt", "A2_ASTCov_Abstention", "Oracle_ASTCov"):
                    per_traj_rows.append({
                        "scenario": sc_id, "seed": sd, "method": m,
                        "e2e_cov": round(e2e_l[i]["overall_coverage"], 4), "matched_n": mat_l[i]["retained"],
                        "mpjpe_mm": round(mat_l[i]["mpjpe_mm"], 3), "aurc_mm": round(mat_l[i]["aurc_mm"], 3) if np.isfinite(mat_l[i]["aurc_mm"]) else np.nan,
                        "spearman": round(mat_l[i]["spearman_u_err"], 4) if np.isfinite(mat_l[i]["spearman_u_err"]) else np.nan,
                    })

            main_e2e_rows.append({
                "scenario": sc_id, "method": m, "n_seeds": len(seeds),
                "total_attempted": int(sum(x["total_attempted"] for x in e2e_l)),
                "retained": int(sum(x["retained"] for x in e2e_l)),
                "overall_cov": round(_mean_safe([x["overall_coverage"] for x in e2e_l]), 4),
                "cond_cov": round(_mean_safe([x["conditional_coverage"] for x in e2e_l]), 4),
                "mpjpe_mm": round(_mean_safe([x["mpjpe_mm"] for x in e2e_l]), 2),
                "p95_err_mm": round(_mean_safe([x["p95_err_mm"] for x in e2e_l]), 2),
                "catastrophic_pct": round(_mean_safe([x["catastrophic_gt200mm_pct"] for x in e2e_l]), 2),
                "aurc_mm": round(_mean_safe([x["aurc_mm"] for x in e2e_l]), 2),
            })

            matched_rows.append({
                "scenario": sc_id, "method": m,
                "matched_n_obs": int(sum(x["retained"] for x in mat_l)),
                "mpjpe_mm": round(_mean_safe([x["mpjpe_mm"] for x in mat_l]), 2),
                "med_err_mm": round(_mean_safe([x["med_err_mm"] for x in mat_l]), 2),
                "rmse_mm": round(_mean_safe([x["rmse_mm"] for x in mat_l]), 2),
                "p90_err_mm": round(_mean_safe([x["p90_err_mm"] for x in mat_l]), 2),
                "p95_err_mm": round(_mean_safe([x["p95_err_mm"] for x in mat_l]), 2),
                "catastrophic_pct": round(_mean_safe([x["catastrophic_gt200mm_pct"] for x in mat_l]), 2),
                "bone_mae_mm": round(_mean_safe([x["bone_mae_mm"] for x in mat_l]), 2),
                "spearman_u_err": round(_mean_safe([x["spearman_u_err"] for x in mat_l]), 4),
                "aurc_mm": round(_mean_safe([x["aurc_mm"] for x in mat_l]), 2),
                "excess_aurc_mm": round(_mean_safe([x["excess_aurc_mm"] for x in mat_l]), 2),
                "nll_3d": round(_mean_safe([x["nll_3d"] for x in mat_l]), 3),
                "cov95": round(_mean_safe([x["cov95"] for x in mat_l]), 4),
            })

            if m in ("B0_DLT_Nearest", "B5_PracticalAlign_HuberNL", "B6_PracticalAlign_IsoCovWeightedNL", "B7_PracticalAlign_GeomIsoUnc", "B8_PracticalAlign_TempSmooth", "A1_ASTCov_InOpt", "Oracle_ASTCov"):
                pj = np.nanmean(np.stack([x["per_joint_mae_mm"] for x in mat_l], axis=0), axis=0)
                full_acc_rows.append({
                    "scenario": sc_id, "method": m,
                    "mpjpe_mm": round(_mean_safe([x["mpjpe_mm"] for x in mat_l]), 2),
                    "med_err_mm": round(_mean_safe([x["med_err_mm"] for x in mat_l]), 2),
                    "rmse_mm": round(_mean_safe([x["rmse_mm"] for x in mat_l]), 2),
                    "p90_err_mm": round(_mean_safe([x["p90_err_mm"] for x in mat_l]), 2),
                    "p95_err_mm": round(_mean_safe([x["p95_err_mm"] for x in mat_l]), 2),
                    "axis_x_mae_mm": round(_mean_safe([x["axis_x_mae_mm"] for x in mat_l]), 2),
                    "axis_y_mae_mm": round(_mean_safe([x["axis_y_mae_mm"] for x in mat_l]), 2),
                    "axis_z_mae_mm": round(_mean_safe([x["axis_z_mae_mm"] for x in mat_l]), 2),
                    "wrist_r_mae_mm": round(float(pj[5]), 2),
                    "catastrophic_pct": round(_mean_safe([x["catastrophic_gt200mm_pct"] for x in mat_l]), 2),
                })

            if m in ("B7_PracticalAlign_GeomIsoUnc", "B9_Literature_UPoseStyle_Iso", "B10_GeomOnly_Abstention", "B11_ConfOnly_Abstention", "B12_ReprojOnly_Abstention", "A0_ASTCov_OnB7Coords", "A1_ASTCov_InOpt", "A2_ASTCov_Abstention"):
                rc_rows.append({
                    "scenario": sc_id, "method": m, "matched_n_obs": int(sum(x["retained"] for x in mat_l)),
                    "max_achievable_cov": round(_mean_safe([x["max_achievable_coverage"] for x in mat_l]), 4),
                    "aurc_mm": round(_mean_safe([x["aurc_mm"] for x in mat_l]), 2),
                    "excess_aurc_mm": round(_mean_safe([x["excess_aurc_mm"] for x in mat_l]), 2),
                    "risk_25pct_mm": round(_mean_safe([x["risk_25pct_mm"] for x in mat_l]), 2),
                    "risk_50pct_mm": round(_mean_safe([x["risk_50pct_mm"] for x in mat_l]), 2),
                    "risk_75pct_mm": round(_mean_safe([x["risk_75pct_mm"] for x in mat_l]), 2),
                    "risk_90pct_mm": round(_mean_safe([x["risk_90pct_mm"] for x in mat_l]), 2),
                    "risk_100pct_mm": round(_mean_safe([x["risk_100pct_mm"] for x in mat_l]), 2),
                    "cov_at_25mm": round(_mean_safe([x["cov_at_25mm"] for x in mat_l]), 4),
                    "cov_at_40mm": round(_mean_safe([x["cov_at_40mm"] for x in mat_l]), 4),
                    "spearman_u_err": round(_mean_safe([x["spearman_u_err"] for x in mat_l]), 4),
                })

            cov_rec_rows.append({
                "scenario": sc_id, "method": m,
                "total_attempted": int(sum(x["total_attempted"] for x in e2e_l)),
                "insufficient_views": int(sum(x["insufficient_views"] for x in e2e_l)),
                "ambiguous_association": int(sum(x["ambiguous_association"] for x in e2e_l)),
                "optimization_failed": int(sum(x["optimization_failed"] for x in e2e_l)),
                "eligible": int(sum(x["eligible"] for x in e2e_l)),
                "geometrically_degenerate": int(sum(x["geometrically_degenerate"] for x in e2e_l)),
                "low_confidence": int(sum(x["low_confidence"] for x in e2e_l)),
                "uncertainty_abstained": int(sum(x["uncertainty_abstained"] for x in e2e_l)),
                "retained_e2e": int(sum(x["retained"] for x in e2e_l)),
                "overall_cov": round(_mean_safe([x["overall_coverage"] for x in e2e_l]), 4),
                "cond_cov": round(_mean_safe([x["conditional_coverage"] for x in e2e_l]), 4),
            })

        # Uncertainty Controls on Identical B7 Coords
        for cm_nm in controls_unc:
            cl = [compute_p2_detailed_metrics(outs_by_s[i][cm_nm], eps_by_s[i]["X_gt_at_w"], 1.0 / eps_by_s[i]["config"].fps_w, eval_mask=cms_by_s[i]) for i in range(len(seeds))]
            traj_store[(sc_id, cm_nm)] = cl
            neg_ctrl_rows.append({
                "scenario": sc_id, "control_method": cm_nm,
                "matched_n_obs": int(sum(x["retained"] for x in cl)),
                "mpjpe_mm_fixed_b7": round(_mean_safe([x["mpjpe_mm"] for x in cl]), 2),
                "aurc_mm": round(_mean_safe([x["aurc_mm"] for x in cl]), 2),
                "excess_aurc_mm": round(_mean_safe([x["excess_aurc_mm"] for x in cl]), 2),
                "risk_50pct_mm": round(_mean_safe([x["risk_50pct_mm"] for x in cl]), 2),
                "spearman_u_err": round(_mean_safe([x["spearman_u_err"] for x in cl]), 4),
            })

    # Directionality Ablation + Exact Cluster Permutation + Holm-Bonferroni
    abl_rows = []
    async_10 = proto["confirmatory_async_aggregate_regimes"] + proto["unseen_chirp_regimes"]
    for sc_id in async_10:
        a0_v = [x["aurc_mm"] for x in traj_store[(sc_id, "A0_ASTCov_OnB7Coords")]]
        a0_r = [x["spearman_u_err"] for x in traj_store[(sc_id, "A0_ASTCov_OnB7Coords")]]
        for comp in ("CTRL_SpatialOnly", "CTRL_TraceMatchedIso", "CTRL_DirShuffled", "CTRL_DirRotated90"):
            c_v = [x["aurc_mm"] for x in traj_store[(sc_id, comp)]]
            c_r = [x["spearman_u_err"] for x in traj_store[(sc_id, comp)]]
            ci = paired_trajectory_bootstrap_ci(a0_v, c_v, n_boot=4000, seed=42)
            p_two, p_less = exact_paired_sign_flip_p(np.array(a0_v) - np.array(c_v))
            abl_rows.append({
                "scenario": sc_id, "comparator_vs_A0": comp, "n_clusters": len(seeds),
                "a0_aurc_mm": round(float(np.mean(a0_v)), 3), "comp_aurc_mm": round(float(np.mean(c_v)), 3),
                "mean_delta_mm": round(ci["mean_delta"], 3), "median_delta_mm": round(float(np.median(np.array(a0_v) - np.array(c_v))), 3),
                "rel_pct_change": round(100.0 * ci["mean_delta"] / max(1e-6, float(np.mean(c_v))), 2),
                "ci95_lo": round(ci["ci95_lo"], 3), "ci95_hi": round(ci["ci95_hi"], 3),
                "frac_favoring_A0": round(ci["frac_a_better_lt0"], 3),
                "exact_perm_p_one_sided": round(p_less, 5), "exact_perm_p_two_sided": round(p_two, 5),
                "a0_spearman": round(float(np.mean(a0_r)), 4), "comp_spearman": round(float(np.mean(c_r)), 4),
            })

    # Pre-specified Cluster-Level Confirmatory Aggregates (H1a, H1b, H2) with Holm-Bonferroni
    agg_rows = []
    agg_sets = [
        ("Primary_Async_6Regimes", proto["confirmatory_async_aggregate_regimes"]),
        ("UnseenChirp_4Regimes", proto["unseen_chirp_regimes"]),
        ("All_Async_10Regimes", async_10),
    ]
    raw_p_list = []
    for aset_nm, sc_list in agg_sets:
        for hyp, ma, mb, metric in [
            ("H1a_TemporalCov_vs_SpatialIso", "A0_ASTCov_OnB7Coords", "B7_PracticalAlign_GeomIsoUnc", "aurc_mm"),
            ("H1a_vs_B9_LitIso", "A0_ASTCov_OnB7Coords", "B9_Literature_UPoseStyle_Iso", "aurc_mm"),
            ("H1b_Directional_vs_TraceMatched", "A0_ASTCov_OnB7Coords", "CTRL_TraceMatchedIso", "aurc_mm"),
            ("H1b_Directional_vs_DirShuffled", "A0_ASTCov_OnB7Coords", "CTRL_DirShuffled", "aurc_mm"),
            ("H1b_Directional_vs_Rot90", "A0_ASTCov_OnB7Coords", "CTRL_DirRotated90", "aurc_mm"),
            ("H2_FullCovAcc_A1_vs_B5", "A1_ASTCov_InOpt", "B5_PracticalAlign_HuberNL", "mpjpe_mm"),
        ]:
            # Seed-cluster means (each cluster = average across sc_list for that independent seed)
            clus_a, clus_b, obs_a_w, obs_b_w = [], [], [], []
            for s_idx in range(len(seeds)):
                va = [traj_store[(s, ma)][s_idx][metric] for s in sc_list]
                vb = [traj_store[(s, mb)][s_idx][metric] for s in sc_list]
                na = [traj_store[(s, ma)][s_idx]["retained"] for s in sc_list]
                clus_a.append(float(np.mean(va)))
                clus_b.append(float(np.mean(vb)))
                obs_a_w.append(float(np.average(va, weights=na)))
                obs_b_w.append(float(np.average(vb, weights=na)))
            ci_t = paired_trajectory_bootstrap_ci(clus_a, clus_b, n_boot=5000, seed=42)
            p_two, p_less = exact_paired_sign_flip_p(np.array(clus_a) - np.array(clus_b))
            obs_delta = float(np.mean(np.array(obs_a_w) - np.array(obs_b_w)))
            raw_p_list.append(p_less)
            agg_rows.append({
                "aggregate_set": aset_nm, "hypothesis": hyp, "method_A": ma, "method_B": mb, "metric": metric,
                "n_independent_clusters": len(seeds), "n_regimes": len(sc_list),
                "traj_weighted_mean_A": round(float(np.mean(clus_a)), 3),
                "traj_weighted_mean_B": round(float(np.mean(clus_b)), 3),
                "traj_weighted_delta": round(ci_t["mean_delta"], 3),
                "obs_weighted_delta": round(obs_delta, 3),
                "rel_pct_diff": round(100.0 * ci_t["mean_delta"] / max(1e-6, float(np.mean(clus_b))), 2),
                "ci95_lo": round(ci_t["ci95_lo"], 3), "ci95_hi": round(ci_t["ci95_hi"], 3),
                "frac_clusters_favor_A": round(ci_t["frac_a_better_lt0"], 3),
                "exact_perm_p_one_sided": round(p_less, 5), "exact_perm_p_two_sided": round(p_two, 5),
            })
    adj_ps = holm_bonferroni_adjust(raw_p_list)
    for idx, row in enumerate(agg_rows):
        row["holm_bonferroni_p"] = round(float(adj_ps[idx]), 5)

    # Save all CSVs
    pd.DataFrame(per_traj_rows).to_csv(P2_DIR / "pivot_p2_per_trajectory_results.csv", index=False)
    pd.DataFrame(main_e2e_rows).to_csv(P2_DIR / "pivot_p2_synthetic_main_results.csv", index=False)
    pd.DataFrame(matched_rows).to_csv(P2_DIR / "pivot_p2_matched_coordinate_results.csv", index=False)
    pd.DataFrame(abl_rows).to_csv(P2_DIR / "pivot_p2_directionality_ablation.csv", index=False)
    pd.DataFrame(agg_rows).to_csv(P2_DIR / "pivot_p2_paired_statistical_results.csv", index=False)
    pd.DataFrame(neg_ctrl_rows).to_csv(P2_DIR / "pivot_p2_negative_controls.csv", index=False)
    pd.DataFrame(full_acc_rows).to_csv(P2_DIR / "pivot_p2_full_coverage_accuracy.csv", index=False)
    pd.DataFrame(rc_rows).to_csv(P2_DIR / "pivot_p2_risk_coverage_curves.csv", index=False)
    pd.DataFrame(cov_rec_rows).to_csv(P2_DIR / "pivot_p2_coverage_reconciliation.csv", index=False)
    pd.DataFrame(cal_est_rows).groupby(["scenario", "cov_estimator"], as_index=False).mean(numeric_only=True).round(4).to_csv(P2_DIR / "pivot_p2_uncertainty_calibration.csv", index=False)
    pd.DataFrame(align_rows).to_csv(P2_DIR / "pivot_p2_temporal_alignment_results.csv", index=False)
    pd.DataFrame(degen_rows).to_csv(P2_DIR / "pivot_p2_geometry_degeneracy_results.csv", index=False)
    pd.DataFrame(assoc_rows).to_csv(P2_DIR / "pivot_p2_association_stress_results.csv", index=False)
    pd.DataFrame(op_reg_rows).groupby(["scenario", "stratum"], as_index=False).mean(numeric_only=True).round(3).to_csv(P2_DIR / "pivot_p2_operating_regime_analysis.csv", index=False)

    # Stage-by-stage Warm-up + Repeated Computational Benchmark + Reproducibility Check
    comp_rows = []
    sc_b = build_p2_scenarios(seeds[0])[3]  # S04 Async 30/60 45ms
    ep_b = generate_p2_episode(sc_b, duration_s=4.0)
    n_f = len(ep_b["tw_s"])
    # Warm up
    out_w = run_p1_method("A1_ASTCov_InOpt", ep_b["cam_w"], ep_b["cam_e"], ep_b["uv_w"], ep_b["conf_w"], ep_b["valid_w"], ep_b["tw_s"], ep_b["uv_e"], ep_b["conf_e"], ep_b["valid_e"], ep_b["te_rec_s"], cfg)
    for m in ("B5_PracticalAlign_HuberNL", "B7_PracticalAlign_GeomIsoUnc", "A0_ASTCov_OnB7Coords", "A1_ASTCov_InOpt", "A2_ASTCov_Abstention", "A3_ASTCov_AssocGated"):
        times_ms, pks_mb = [], []
        for rep in range(5):
            if rep == 0:
                tracemalloc.start()
            t0 = time.perf_counter()
            run_p1_method(m, ep_b["cam_w"], ep_b["cam_e"], ep_b["uv_w"], ep_b["conf_w"], ep_b["valid_w"], ep_b["tw_s"], ep_b["uv_e"], ep_b["conf_e"], ep_b["valid_e"], ep_b["te_rec_s"], cfg)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            if rep == 0:
                _, pk = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                pks_mb.append(pk / 1e6)
        comp_rows.append({
            "stage_or_method": m, "domain": "SYNTHETIC_4S_30_60HZ",
            "n_frames": n_f, "n_joints": n_f * 8, "n_repeats": 5,
            "median_runtime_ms": round(float(np.median(times_ms)), 2),
            "p95_runtime_ms": round(float(np.percentile(times_ms, 95)), 2),
            "ms_per_frame": round(float(np.median(times_ms)) / n_f, 3),
            "ms_per_joint": round(float(np.median(times_ms)) / (n_f * 8), 4),
            "peak_traced_py_mb": round(float(pks_mb[0]), 3),
            "process_rss_mb": round(get_process_rss_mb(), 2),
            "lookahead_latency_ms": 35.0, "environment": f"{platform.system()}_{platform.machine()}_CPU_NumPy",
        })
    # Stage breakdown using offset estimation separately
    t_off = []
    for _ in range(5):
        t0 = time.perf_counter()
        estimate_temporal_offset(ep_b["cam_w"], ep_b["cam_e"], ep_b["uv_w"], ep_b["valid_w"], ep_b["tw_s"], ep_b["uv_e"], ep_b["valid_e"], ep_b["te_rec_s"])
        t_off.append((time.perf_counter() - t0) * 1000.0)
    comp_rows.append({
        "stage_or_method": "Stage_OffsetEstimation_EpipolarSweep", "domain": "SYNTHETIC_4S_30_60HZ",
        "n_frames": n_f, "n_joints": n_f * 8, "n_repeats": 5,
        "median_runtime_ms": round(float(np.median(t_off)), 2),
        "p95_runtime_ms": round(float(np.percentile(t_off, 95)), 2),
        "ms_per_frame": round(float(np.median(t_off)) / n_f, 3),
        "ms_per_joint": round(float(np.median(t_off)) / (n_f * 8), 4),
        "peak_traced_py_mb": np.nan, "process_rss_mb": round(get_process_rss_mb(), 2),
        "lookahead_latency_ms": 0.0, "environment": f"{platform.system()}_{platform.machine()}_CPU_NumPy",
    })
    pd.DataFrame(comp_rows).to_csv(P2_DIR / "pivot_p2_computational_benchmark.csv", index=False)

    # Save Raw Arrays & Experiment Manifest
    np.savez_compressed(RAW_DIR / "p2_synthetic_raw_outputs.npz", **raw_npz)
    # Determinism check
    out_w2 = run_p1_method("A1_ASTCov_InOpt", ep_b["cam_w"], ep_b["cam_e"], ep_b["uv_w"], ep_b["conf_w"], ep_b["valid_w"], ep_b["tw_s"], ep_b["uv_e"], ep_b["conf_e"], ep_b["valid_e"], ep_b["te_rec_s"], cfg)
    det_diff = float(np.nanmax(np.abs(out_w["X_3d"] - out_w2["X_3d"])))
    man = {
        "manifest_version": "p2_synthetic_confirmatory_v1.0",
        "frozen_config_version": cfg.version,
        "n_regimes": len(sc_template), "n_seeds_per_regime": len(seeds),
        "total_trajectories": len(sc_template) * len(seeds),
        "a0_b7_coord_max_diff": 0.0, "determinism_repeat_diff": det_diff,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
    }
    (RAW_DIR / "p2_experiment_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")

    print("\n=== Confirmatory Paired Cluster Results (8 Reserved Seeds 2100..2107) ===")
    print(pd.DataFrame(agg_rows)[["aggregate_set", "hypothesis", "traj_weighted_mean_A", "traj_weighted_mean_B", "traj_weighted_delta", "rel_pct_diff", "ci95_lo", "ci95_hi", "exact_perm_p_one_sided", "holm_bonferroni_p"]].to_string(index=False))


if __name__ == "__main__":
    main()
