# AST-Cov: Motion-Dependent Uncertainty for Asynchronous Stereo Human Pose Reconstruction

Official release codebase and deterministic synthetic benchmark reproduction package for:

> **Motion-Dependent Uncertainty for Asynchronous Stereo Human Pose Reconstruction: A Controlled Reliability Study**
> Jigyashman Hazarika, Prince Kumar, and Dr. Karthik Vasu\* (\*Corresponding Author)
> Dept. of AIML, BMS Institute of Technology & Management (BMSIT\&M), Bengaluru, India

## Overview

**AST-Cov** is an analytical, training-free reliability framework for two-view asynchronous 3D human pose reconstruction. It propagates first-order image-plane velocity uncertainty ($\sigma_{\Delta t,i}^2 \mathbf{g}_i \mathbf{g}_i^\top$) alongside spatial detection and calibration covariances through Huber-whitened Levenberg--Marquardt triangulation, structured geometric abstention, and track-continuity gated interpolation ($\le 85\,\mathrm{ms}$ gap).

- **Frozen Configuration:** `ast_cov_p1_v1.0` (`configs/ast_cov_p1_v1.0.json`, SHA-256 `3088f4aa8571327d67dca3602fc031e688014f12becdf588766f21b14453c018`)
- **Primary Synthetic Findings ($N=8$ held-out seed clusters `2100..2107`, 19 regimes, 152 trajectories):**
  - Coordinate-matched `A0` reduces Area Under the Risk-Coverage Curve (AURC) by **16.84%** on primary asynchronous regimes ($37.972 \to 31.578\,\mathrm{mm}$, unadjusted one-sided exact permutation $p=0.00391$, 18-test Holm--Bonferroni $p_{\mathrm{Holm}}=0.07031$) and **13.82%** overall ($7.22\%$ on unseen chirps).
  - Rank-one anisotropy adds $3.90\%$ ($-1.281\,\mathrm{mm}$) on primary curved/drifting regimes but narrows to $0.73\%$ ($p=0.17188$) on unseen chirp motion.
  - Full-coverage covariance-weighted triangulation (`A1`) yields $0.45\%$ ($-0.182\,\mathrm{mm}$) change over aligned Huber (`B5`).
  - Raw nominal 95% confidence ellipsoids remain uncalibrated (`53.06%--100.00%` coverage).
  - Track-continuity barriers (`A3`) eliminate bridged identity switches across crossings and reduce doubles bone-length CV from `37.03%` (`107.64%` un-gated `A1`) to `7.81%` at `46.85%` coverage.

## Repository Structure

```text
.
|-- configs/
|   `-- ast_cov_p1_v1.0.json                     # Frozen hyperparameter configuration
|-- research_pivot_multiview/
|   |-- synthetic_benchmark.py                    # Core skeleton & camera rig definitions
|   |-- p1/
|   |   |-- association.py                        # Hungarian tracking & <=85 ms track barrier
|   |   |-- camera_model.py                       # Pinhole, Brown-Conrady & equidistant fisheye model
|   |   |-- config.py                             # ASTCovConfig & JointStatus enum
|   |   |-- covariance_model.py                   # Spatiotemporal covariance Sigma_eff & negative controls
|   |   |-- metrics_p1.py                         # AURC, risk-coverage, cluster bootstrap
|   |   |-- synthetic_p1.py                       # 19-regime trajectory generator & disjoint seed splits
|   |   |-- temporal_alignment.py                 # Offset sweep & association-gated interpolation
|   |   |-- triangulation_and_cov.py              # Huber-LM triangulation, Fisher H & status gating
|   |   `-- baselines_p1.py                       # B0-B9, A0-A3 & Oracle comparators
|   `-- p2/
|       `-- p2_eval_utils.py                      # Exact sign-flip test & Holm-Bonferroni helpers
|-- src/
|   |-- tracking/court_roi.py                     # Ground-plane homography helper
|   `-- triangulation/strict_stereo_matching.py   # Strict monotonic temporal correspondence helper
|-- data/
|   |-- experiments/                              # Frozen protocol JSON & figure source CSVs
|   `-- raw_pilot/caltennis/camera_calibration/   # Openly licensed CalTennis camera calibration JSONs
|-- scripts/
|   |-- reproduce_synthetic_benchmark.py          # Full 152-trajectory held-out synthetic reproduction
|   `-- export_publication_figures.py             # Vector PDF figure generator (Figures 1-6)
|-- tests/
|   `-- test_ast_cov_core.py                      # Standalone verification & unit test suite
|-- LICENSE
|-- THIRD_PARTY_LICENSES.md
`-- requirements.txt
```

## Installation

Python 3.12+ (tested with Python 3.12.10, NumPy 2.5.4, Pandas 3.1.1, SciPy, OpenCV, Matplotlib):

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproducing Results

1. **Run standalone core unit & mathematical invariant tests:**
   ```bash
   pytest tests -v
   ```
2. **Reproduce the complete 19-regime x 8-seed (152-trajectory) synthetic benchmark:**
   ```bash
   python -u scripts/reproduce_synthetic_benchmark.py
   ```
   Confirmatory CSVs and summary metrics are written to `outputs/synthetic_repro/`.
3. **Export vector PDF publication Figures 1--6:**
   ```bash
   python -u scripts/export_publication_figures.py
   ```
   Figures are written to `outputs/figures/` as pure vector PDFs (`0` raster streams).

## External Data & Weights Notice

In accordance with third-party redistribution terms, third-party videos and binary detector/pose weights are **not** included in this repository:
- **Real-world footage:** `demalenk/caltennis` (repository commit `4af17dd4d398aad4116a35b5a74de4388658d356`, Creative Commons Attribution-NonCommercial 4.0 `CC-BY-NC-4.0`). Only the compact camera calibration metadata JSONs are included for geometry/projection verification.
- **Upstream 2D pose checkpoints:** YOLOX-M and RTMPose-M checkpoints must be obtained separately from their official upstream releases if running raw video inference.

## Citation & License

- Original source code is released under the [MIT License](LICENSE).
- Camera calibration metadata and third-party dependencies are documented in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
- Please refer to the accompanying manuscript (*Motion-Dependent Uncertainty for Asynchronous Stereo Human Pose Reconstruction: A Controlled Reliability Study*) when citing this work.
