"""Versioned configuration, structured joint statuses, and serialization for Phase P1 AST-Cov."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any, Dict


class JointStatus(str, Enum):
    """Explicit triaged reconstruction & abstention status per joint-frame."""

    VALID = "VALID"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    AMBIGUOUS_ASSOCIATION = "AMBIGUOUS_ASSOCIATION"
    TEMPORAL_ALIGNMENT_UNCERTAIN = "TEMPORAL_ALIGNMENT_UNCERTAIN"
    GEOMETRICALLY_DEGENERATE = "GEOMETRICALLY_DEGENERATE"
    INSUFFICIENT_VIEWS = "INSUFFICIENT_VIEWS"
    OPTIMIZATION_FAILED = "OPTIMIZATION_FAILED"
    ABSTAINED = "ABSTAINED"
    INFERRED_TEMPORAL = "INFERRED_TEMPORAL"


@dataclass(frozen=True)
class ASTCovConfig:
    """Single frozen practical configuration calibrated strictly on P1_DEV_CAL."""

    version: str = "ast_cov_p1_v1.0"
    # Module 1: Association & interpolation gating
    assoc_max_epipolar_px: float = 18.0
    assoc_max_ground_m: float = 1.6
    assoc_ambig_margin_px: float = 4.0
    max_interp_gap_s: float = 0.085
    # Module 2: Temporal alignment & observability
    offset_search_min_ms: float = -120.0
    offset_search_max_ms: float = 120.0
    offset_coarse_step_ms: float = 10.0
    offset_fine_step_ms: float = 2.0
    offset_sig_gain: float = 0.08
    offset_min_speed_px_s: float = 12.0
    offset_fallback_sigma_ms: float = 12.0
    enable_piecewise_drift: bool = False
    # Module 3: Effective observation covariance (strict px / s units)
    sigma_det_base_px: float = 1.4
    sigma_det_conf_slope_px: float = 2.6
    sigma_cal_px: float = 1.5
    sigma_dt_floor_s: float = 0.004
    vel_smooth_window: int = 1
    vel_max_gap_s: float = 0.12
    # Module 4 & 5: Triangulation & 3D uncertainty propagation
    min_confidence: float = 0.25
    huber_z_delta: float = 2.5
    max_lm_iters: int = 12
    min_ray_angle_deg: float = 4.5
    max_cond_H: float = 4.0e4
    eig_floor: float = 1.0e-5
    cov_global_scale: float = 1.0
    cov_estimator: str = "COV_SandwichIRLS"
    # Module 6: Selective abstention policy
    max_reproj_valid_px: float = 12.0
    max_uncertainty_m: float = 0.35

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "ASTCovConfig":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)
