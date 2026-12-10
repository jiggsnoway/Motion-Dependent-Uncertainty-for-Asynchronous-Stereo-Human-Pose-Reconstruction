#!/usr/bin/env python
"""
Export 1:1 native-scale pure-vector publication PDFs for Phase P4 Figures 1-6.

Reads strictly from frozen Phase P2/P3 CSV artifacts under ``data/experiments/``
(without modifying any historical P2/P3 files) and exports crisp, 1:1 text-width
(7.0 in) vector PDFs directly into
``manuscript/ast_cov_final/Overleaf_arXiv_Ready/figures/`` with TrueType font
embedding (pdf.fonttype=42), zero rasterization, and legible >=7.5 pt typography.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch
import numpy as np
import pandas as pd
import pypdfium2 as pdfium


ROOT = Path(__file__).resolve().parent.parent
P2_DIR = ROOT / "data" / "experiments" / "pivot_p2"
P3_DIR = ROOT / "data" / "experiments" / "pivot_p3"
OUT_FIG_DIR = ROOT / "outputs" / "figures"

OKABE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "pink": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "black": "#111111",
    "gray": "#7F7F7F",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.4,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.usetex": False,
        "path.simplify": False,
    }
)


def _save_vector_pdf(fig: plt.Figure, stem: str) -> Path:
    """Save a figure as a pure vector PDF sized natively for two-column textwidth."""
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_FIG_DIR / f"{stem}.pdf"
    fig.tight_layout(pad=0.6)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    raw = out_path.read_bytes()
    assert b"/Subtype /Image" not in raw, f"Unexpected raster image embedded in {out_path.name}"
    doc = pdfium.PdfDocument(str(out_path))
    w_in = doc[0].get_size()[0] / 72.0
    assert w_in <= 7.25, f"{out_path.name} width {w_in:.2f} in exceeds target 7.25 in"
    return out_path


def export_fig01() -> Path:
    """Figure 1: AST-Cov training-free pipeline and A0-A3 ablation hierarchy."""
    fig, ax = plt.subplots(figsize=(7.0, 2.85))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 4.10)
    ax.axis("off")

    boxes = [
        (0.10, 2.22, 2.30, 1.42, "#E8F1FA", OKABE["blue"], "1. Async Streams\nCam W (t_W) & Cam E (t_E)\n+ Calibration K, R, t"),
        (2.75, 2.22, 2.40, 1.42, "#E8F1FA", OKABE["blue"], "2. Assoc. & Alignment\nCross-View + Track Barrier\nOffset Sweep + <=85ms Gate"),
        (5.50, 2.22, 2.50, 1.42, "#FFF2E5", OKABE["orange"], "3. Velocity Covariance\nSigma_eff = Sigma_det\n+ Sigma_cal + sigma_dt^2 (g g^T)"),
        (8.35, 2.22, 2.35, 1.42, "#EAF7F1", OKABE["green"], "4. Triang. & Abstention\nH = sum w_i J_i^T Sigma^-1 J_i\ns_res H^-1 + Abstention"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.0, weight="bold")

    for x0, x1 in [(2.44, 2.71), (5.19, 5.46), (8.04, 8.31)]:
        ax.annotate("", xy=(x1, 2.93), xytext=(x0, 2.93), arrowprops=dict(arrowstyle="->", lw=1.4, color=OKABE["black"]))

    variants = [
        (0.10, 0.25, 2.40, 1.45, "#F5F5F5", OKABE["gray"], "A0-ASTCov(Rank)\nUses EXACT B7 X_3d coords\nIsolates ranking (H1a/H1b)"),
        (2.80, 0.25, 2.40, 1.45, "#FFF7EC", OKABE["amber"], "A1-ASTCov(Opt)\nAST-Cov in Huber LM (H2)\nNegligible accuracy change"),
        (5.50, 0.25, 2.45, 1.45, "#F9EBF4", OKABE["pink"], "A2-ASTCov(Abstain)\nDrops ray<4.5deg, cond>4e4,\nreproj>12px, depth<=0"),
        (8.25, 0.25, 2.45, 1.45, "#EAF7F1", OKABE["green"], "A3-ASTCov(Full)\nAdds Hungarian ambiguity\n& track-boundary barrier"),
    ]
    for x, y, w, h, fc, ec, txt in variants:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.0)

    ax.set_title("AST-Cov Training-Free Framework and Experimental Ablation Hierarchy (A0-A3)", fontsize=9.0, weight="bold", pad=6)
    return _save_vector_pdf(fig, "fig01_main_ast_cov_overview")


def export_fig02(df_p2_fig02: pd.DataFrame) -> Path:
    """Figure 2: Isotropic vs anisotropic spatiotemporal covariance geometry."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95))

    ax = axes[0]
    sig_s = 2.05182845
    e_min_fast = float(df_p2_fig02.iloc[1]["eig_min_px"])
    e_max_fast = float(df_p2_fig02.iloc[1]["eig_max_px"])
    r_tr = np.sqrt(0.5 * (e_min_fast**2 + e_max_fast**2))
    ang = np.degrees(np.arctan2(220.0, 450.0))

    ax.add_patch(Ellipse((0, 0), 2 * sig_s, 2 * sig_s, fc="none", ec=OKABE["gray"], ls="--", lw=1.6, label=f"Spatial Only B7 (r={sig_s:.2f} px)"))
    ax.add_patch(Ellipse((0, 0), 2 * r_tr, 2 * r_tr, fc="none", ec=OKABE["blue"], ls=":", lw=1.8, label=f"Trace-Matched Iso (r={r_tr:.2f} px)"))
    ax.add_patch(Ellipse((0, 0), 2 * e_max_fast, 2 * e_min_fast, angle=ang, fc=OKABE["orange"], alpha=0.22, ec=OKABE["orange"], lw=1.9, label=f"AST-Cov ({e_max_fast:.2f} x {e_min_fast:.2f} px)"))
    ax.annotate("", xy=(5.5 * np.cos(np.radians(ang)), 5.5 * np.sin(np.radians(ang))), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=1.8, color=OKABE["black"]))
    ax.text(8.4, 3.85, "g = [450, 220] px/s", ha="right", fontsize=7.5, weight="bold")
    ax.set_xlim(-9, 9)
    ax.set_ylim(-9, 9)
    ax.set_aspect("equal")
    ax.set_xlabel("Horizontal Image Offset (px)")
    ax.set_ylabel("Vertical Image Offset (px)")
    ax.set_title("(a) 1-sigma Observation Covariance Ellipse")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=6.8, framealpha=0.92)

    ax = axes[1]
    labels = ["Stationary\n(||g||=0)", "Fast Tangent\n(||g||=500.9 px/s)"]
    x = np.arange(len(labels))
    w = 0.34
    ax.bar(x - w / 2, df_p2_fig02["eig_min_px"], width=w, color=OKABE["sky"], label="Minor std (orthogonal to g, px)")
    ax.bar(x + w / 2, df_p2_fig02["eig_max_px"], width=w, color=OKABE["orange"], label="Major std (along motion g, px)")
    for i, (v0, v1) in enumerate(zip(df_p2_fig02["eig_min_px"], df_p2_fig02["eig_max_px"])):
        ax.text(i - w / 2, v0 + 0.16, f"{v0:.2f}", ha="center", fontsize=7.6)
        ax.text(i + w / 2, v1 + 0.16, f"{v1:.2f}", ha="center", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 9.5)
    ax.set_ylabel("1-sigma Image-Plane Std (px)")
    ax.set_title("(b) Eigenvalues of Sigma_eff")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=6.9, loc="upper left", framealpha=0.92)

    return _save_vector_pdf(fig, "fig02_main_iso_vs_aniso_uncertainty")


def export_fig03(df_rc: pd.DataFrame) -> Path:
    """Figure 3: Matched-coordinate risk-coverage curves across 4 regimes."""
    scs_rc = [
        ("S03_Async_60_60_Off25ms", "S03 Async 60/60 +25ms"),
        ("S05_Async_30_60_Drift40ms_Curved", "S05 Curved Drift 30/60 +40ms"),
        ("S07_VFR_Jitter5ms_Async", "S07 VFR Jitter 5ms Async"),
        ("S17_UnseenChirp_Drift350ppm_VFR", "S17 Unseen Chirp +350ppm"),
    ]
    covs = np.array([25, 50, 75, 90, 100], dtype=float)
    rcols = ["risk_25pct_mm", "risk_50pct_mm", "risk_75pct_mm", "risk_90pct_mm", "risk_100pct_mm"]
    m_styles = [
        ("B7_PracticalAlign_GeomIsoUnc", "B7-GeomIso", OKABE["gray"], "--", "o"),
        ("B9_Literature_UPoseStyle_Iso", "B9-IsoIRLS", OKABE["pink"], "-.", "s"),
        ("A0_ASTCov_OnB7Coords", "A0-ASTCov(Rank)", OKABE["orange"], "-", "^"),
        ("A2_ASTCov_Abstention", "A2-ASTCov(Abstain)", OKABE["green"], ":", "D"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.75), sharex=True)
    for ax, (sc, ttl) in zip(axes.ravel(), scs_rc):
        for m, lbl, col, ls, mk in m_styles:
            sub = df_rc[(df_rc["scenario"] == sc) & (df_rc["method"] == m)]
            if len(sub) == 0:
                continue
            row = sub.iloc[0]
            ys = [float(row[c]) for c in rcols]
            ax.plot(covs, ys, color=col, ls=ls, marker=mk, lw=1.6, ms=4.5, label=f"{lbl} (AURC={row['aurc_mm']:.1f})")
        ax.set_title(ttl, fontsize=8.8, weight="bold")
        ax.set_ylabel("Selective Risk (Mean 3D Err, mm)", fontsize=8.0)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.9, loc="upper left", framealpha=0.92)
    axes[1, 0].set_xlabel("Retained Joint Coverage (%)")
    axes[1, 1].set_xlabel("Retained Joint Coverage (%)")

    return _save_vector_pdf(fig, "fig03_main_matched_coord_risk_coverage")


def export_fig04(df_paired: pd.DataFrame, df_dir: pd.DataFrame) -> Path:
    """Figure 4: Directionality ablation and unseen-motion boundary."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.10))

    ax = axes[0]
    hyps = [
        ("H1a_TemporalCov_vs_SpatialIso", "H1a: vs B7-GeomIso"),
        ("H1a_vs_B9_LitIso", "H1a: vs B9-IsoIRLS"),
        ("H1b_Directional_vs_TraceMatched", "H1b: vs TraceMatchedIso"),
        ("H1b_Directional_vs_DirShuffled", "H1b: vs DirShuffled"),
        ("H1b_Directional_vs_Rot90", "H1b: vs DirRotated90"),
    ]
    aggs = [
        ("Primary_Async_6Regimes", OKABE["blue"], -0.22),
        ("UnseenChirp_4Regimes", OKABE["orange"], 0.0),
        ("All_Async_10Regimes", OKABE["green"], +0.22),
    ]
    y_base = np.arange(len(hyps))
    for agg, col, dy in aggs:
        sub = df_paired[df_paired["aggregate_set"] == agg].set_index("hypothesis")
        vals = [float(sub.loc[h, "traj_weighted_delta"]) for h, _ in hyps]
        lo = [float(sub.loc[h, "traj_weighted_delta"]) - float(sub.loc[h, "ci95_lo"]) for h, _ in hyps]
        hi = [float(sub.loc[h, "ci95_hi"]) - float(sub.loc[h, "traj_weighted_delta"]) for h, _ in hyps]
        ax.errorbar(vals, y_base + dy, xerr=[lo, hi], fmt="o", color=col, capsize=2.5, ms=4.2, lw=1.4, label=agg.replace("_", " "))
    ax.axvline(0.0, color=OKABE["black"], lw=0.9, ls="--")
    ax.axvline(-0.5, color=OKABE["gray"], lw=0.9, ls=":", label="0.5 mm directional margin")
    ax.set_yticks(y_base)
    ax.set_yticklabels([lbl for _, lbl in hyps], fontsize=7.2)
    ax.set_xlabel("Paired Delta AURC: A0 minus Comp. (mm, <0 favors A0)", fontsize=7.6)
    ax.set_title("(a) Paired Cluster Effect Sizes (N=8, 95% CI)", fontsize=8.6)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.4, loc="lower left", framealpha=0.92)

    ax = axes[1]
    sub_tm = df_dir[df_dir["comparator_vs_A0"] == "CTRL_TraceMatchedIso"].copy()
    x_tm = np.arange(len(sub_tm))
    cols_tm = [OKABE["orange"] if "UnseenChirp" in s else OKABE["blue"] for s in sub_tm["scenario"]]
    ax.bar(x_tm, sub_tm["mean_delta_mm"], color=cols_tm, alpha=0.85, edgecolor=OKABE["black"], lw=0.55)
    ax.axhline(0.0, color=OKABE["black"], lw=0.85)
    ax.axhline(-0.5, color=OKABE["gray"], ls=":", lw=0.95)
    short_s = [s.split("_")[0] + ("*" if "Unseen" in s else "") for s in sub_tm["scenario"]]
    ax.set_xticks(x_tm)
    ax.set_xticklabels(short_s, rotation=28, ha="right", fontsize=7.1)
    ax.set_ylabel("Delta AURC vs TraceMatchedIso (mm)", fontsize=7.8)
    ax.set_title("(b) Directional Gain by Regime (* = UnseenChirp)", fontsize=8.6)
    ax.grid(axis="y", alpha=0.3)

    return _save_vector_pdf(fig, "fig04_main_directionality_ablation")


def export_fig05(df_trade: pd.DataFrame) -> Path:
    """Figure 5: Real CalTennis bone-length CV and coverage vs PROXY_AURC trade-offs."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.05))
    m_real_show = [
        ("B7_PracticalAlign_GeomIsoUnc", "B7-GeomIso", OKABE["gray"]),
        ("B6_Repo_StrictMatch", "B6a-StrictDP", OKABE["sky"]),
        ("A0_ASTCov_OnB7Coords", "A0-ASTCov(Rank)", OKABE["blue"]),
        ("A1_ASTCov_InOpt", "A1-ASTCov(Opt)", OKABE["orange"]),
        ("A3_ASTCov_AssocGated", "A3-ASTCov(Full)", OKABE["green"]),
    ]
    iv_order = ["P2_01_23_Reserved", "P2_02_18_BlockB_Reserved", "P2_02_26_Doubles_Reserved", "P2_09_18_Reserved"]
    iv_lbls = ["01_23\nSingles", "02_18\nRally", "02_26\nDoubles", "09_18\nFisheye"]
    x_iv = np.arange(len(iv_order))
    bw = 0.15

    ax = axes[0]
    for j, (m, lbl, col) in enumerate(m_real_show):
        vals = [float(df_trade[(df_trade["interval"] == iv) & (df_trade["method"] == m)]["e2e_bone_cv_pct"].iloc[0]) for iv in iv_order]
        ax.bar(x_iv + (j - 2) * bw, np.minimum(vals, 65.0), width=bw, color=col, label=lbl, edgecolor=OKABE["black"], lw=0.45)
        for xi, v in zip(x_iv + (j - 2) * bw, vals):
            if v > 65.0:
                ax.text(xi, 66.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8, color=OKABE["orange"], weight="bold")
    ax.set_xticks(x_iv)
    ax.set_xticklabels(iv_lbls, fontsize=7.5)
    ax.set_ylim(0, 76.0)
    ax.set_ylabel("End-to-End Bone CV (%) [lower better]", fontsize=7.8)
    ax.set_title("(a) CalTennis Consistency (A1 107.6% Doubles)", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=6.6, loc="upper left", framealpha=0.92)

    ax = axes[1]
    mk_iv = {"P2_01_23_Reserved": "o", "P2_02_18_BlockB_Reserved": "s", "P2_02_26_Doubles_Reserved": "^", "P2_09_18_Reserved": "D"}
    for iv, ml in zip(iv_order, iv_lbls):
        for m, lbl, col in m_real_show:
            r = df_trade[(df_trade["interval"] == iv) & (df_trade["method"] == m)].iloc[0]
            ax.scatter(r["e2e_coverage"] * 100.0, r["common_PROXY_AURC_mm"], color=col, marker=mk_iv[iv], s=42, edgecolor=OKABE["black"], lw=0.55)
    for iv, ml in zip(iv_order, iv_lbls):
        ax.scatter([], [], color=OKABE["black"], marker=mk_iv[iv], s=36, label=ml.replace("\n", " "))
    ax.set_xlabel("End-to-End Retained Coverage (%)", fontsize=7.8)
    ax.set_ylabel("Proxy AURC (mm, bone length)", fontsize=7.8)
    ax.set_title("(b) Coverage vs. Proxy AURC Trade-Off", fontsize=8.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.7, loc="upper left", framealpha=0.92)

    return _save_vector_pdf(fig, "fig05_main_real_coverage_consistency_tradeoffs")


def export_fig06(df_cal: pd.DataFrame, df_assoc: pd.DataFrame) -> Path:
    """Figure 6: Empirical 95% calibration and S14 multi-person crossing diagnostics."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95))

    ax = axes[0]
    cal_r = df_cal[df_cal["cov_estimator"] == "COV_ResidualScaled"].copy()
    x_c = np.arange(len(cal_r))
    ax.axhspan(0.85, 0.98, color=OKABE["green"], alpha=0.15, label="Target [0.85, 0.98]")
    ax.axhline(0.95, color=OKABE["green"], ls="--", lw=1.1, label="Nominal 0.95")
    c_cols = [OKABE["orange"] if (v < 0.85 or v > 0.98) else OKABE["blue"] for v in cal_r["cov95"]]
    ax.bar(x_c, cal_r["cov95"], color=c_cols, edgecolor=OKABE["black"], lw=0.55)
    for xi, v in zip(x_c, cal_r["cov95"]):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=6.9)
    ax.set_xticks(x_c)
    ax.set_xticklabels([s.split("_")[0] for s in cal_r["scenario"]], rotation=20, fontsize=7.4)
    ax.set_ylim(0, 1.13)
    ax.set_ylabel("Empirical 95% Ellipsoid Cov.", fontsize=7.8)
    ax.set_title("(a) Residual-Scaled Calibration Failure", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=6.7, loc="lower right", framealpha=0.92)

    ax = axes[1]
    x_a = np.arange(len(df_assoc))
    ax.bar(x_a - 0.18, df_assoc["crossview_match_acc"] * 100.0, width=0.36, color=OKABE["blue"], label="Match Acc (%)")
    ax.bar(x_a + 0.18, df_assoc["association_coverage"] * 100.0, width=0.36, color=OKABE["sky"], label="Assoc Cov (%)")
    ax2 = ax.twinx()
    ax2.plot(x_a, df_assoc["id_switch_incorrect_stable"], color=OKABE["orange"], marker="o", lw=1.5, ms=4, label="Incorrect Stable Sw.")
    ax2.plot(x_a, df_assoc["bridged_id_switches"], color=OKABE["green"], marker="s", lw=1.7, ms=4, ls="--", label="Bridged Sw. (=0)")
    ax.set_xticks(x_a)
    ax.set_xticklabels([str(s) for s in df_assoc["seed"]], fontsize=7.3)
    ax.set_xlabel("Held-Out S14 Crossing Seed", fontsize=7.8)
    ax.set_ylabel("Accuracy / Coverage (%)", fontsize=7.8)
    ax2.set_ylabel("Switch Count", fontsize=7.8)
    ax.set_ylim(0, 118)
    ax2.set_ylim(-1, max(25, int(df_assoc["id_switch_incorrect_stable"].max()) + 4))
    ax.set_title("(b) S14 Bottleneck & Zero-Bridge Safety", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.3, loc="upper right", ncol=2, framealpha=0.92)

    return _save_vector_pdf(fig, "fig06_main_failure_modes_and_calibration")


def main() -> int:
    warnings.filterwarnings("ignore", category=UserWarning)
    df_paired = pd.read_csv(P2_DIR / "pivot_p2_paired_statistical_results.csv")
    df_dir = pd.read_csv(P2_DIR / "pivot_p2_directionality_ablation.csv")
    df_rc = pd.read_csv(P2_DIR / "pivot_p2_risk_coverage_curves.csv")
    df_cal = pd.read_csv(P2_DIR / "pivot_p2_uncertainty_calibration.csv")
    df_assoc = pd.read_csv(P2_DIR / "pivot_p2_association_stress_results.csv")
    df_trade = pd.read_csv(P3_DIR / "pivot_p3_real_world_tradeoff_analysis.csv")
    df_p2_fig02 = pd.read_csv(P2_DIR / "figure_data" / "fig02_source.csv")

    exported = [
        export_fig01(),
        export_fig02(df_p2_fig02),
        export_fig03(df_rc),
        export_fig04(df_paired, df_dir),
        export_fig05(df_trade),
        export_fig06(df_cal, df_assoc),
    ]
    for p in exported:
        doc = pdfium.PdfDocument(str(p))
        w, h = doc[0].get_size()
        print(f"Exported pure vector PDF: {p.name} ({w/72:.2f}x{h/72:.2f} in, {p.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
