"""Consistent Pinhole, Radial-Tangential, and Equidistant Fisheye Camera Models with Jacobians."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraModel:
    """Calibrated projective camera supporting undistorted pinhole, Brown-Conrady, and fisheye."""

    name: str
    K: np.ndarray            # (3, 3)
    R_w2c: np.ndarray        # (3, 3)
    t_w2c: np.ndarray        # (3,)
    P: np.ndarray            # (3, 4) = K @ [R|t]
    C_world: np.ndarray      # (3,) camera optical center in world coords
    camera_model: str = "pinhole"
    dist_coeffs: Optional[np.ndarray] = None
    reprojection_error_px: float = 1.5
    image_shape: Tuple[int, int] = (1080, 1920)  # (H, W)

    @classmethod
    def from_calib_json(cls, path: Path, name: Optional[str] = None) -> "CameraModel":
        d = json.loads(path.read_text(encoding="utf-8"))
        K = np.asarray(d["K"], dtype=np.float64)
        if "R_w2c" in d and "t_w2c" in d:
            R = np.asarray(d["R_w2c"], dtype=np.float64)
            t = np.asarray(d["t_w2c"], dtype=np.float64).reshape(3)
            C = np.asarray(d["C"], dtype=np.float64).reshape(3) if "C" in d else (-R.T @ t)
        else:
            # Handle c2w-only schemas (e.g., 09_18 fisheye SE_01 calib.json stores R, T, Rt_c2w)
            R_c2w = np.asarray(d["R_c2w"] if "R_c2w" in d else d["R"], dtype=np.float64)
            t_c2w = np.asarray(d["t_c2w"] if "t_c2w" in d else d["T"], dtype=np.float64).reshape(3)
            R = R_c2w.T
            t = -R @ t_c2w
            C = t_c2w
        Rt = np.hstack([R, t.reshape(3, 1)])
        P = K @ Rt
        dist = d.get("dist_coeffs", None)
        dist_arr = None if dist is None else np.asarray(dist, dtype=np.float64).reshape(-1)
        raw_shape = d.get("image_shape", [1080, 1920])
        if isinstance(raw_shape, dict):
            shape = (int(raw_shape.get("height", 1080)), int(raw_shape.get("width", 1920)))
        else:
            shape = (int(raw_shape[0]), int(raw_shape[1]))
        return cls(
            name=name or path.parent.name,
            K=K,
            R_w2c=R,
            t_w2c=t,
            P=P,
            C_world=C,
            camera_model=str(d.get("camera_model", "pinhole")),
            dist_coeffs=dist_arr,
            reprojection_error_px=float(d.get("reprojection_error", 1.5)),
            image_shape=(shape[0], shape[1]),
        )

    def _distort_normalized(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply radial/tangential or equidistant fisheye distortion to normalized coords."""
        if self.dist_coeffs is None:
            return x, y
        dc = self.dist_coeffs
        r2 = x * x + y * y
        if self.camera_model == "fisheye" and len(dc) >= 4:
            r = np.sqrt(np.maximum(1e-16, r2))
            theta = np.arctan(r)
            t2 = theta * theta
            t4 = t2 * t2
            theta_d = theta * (1.0 + dc[0] * t2 + dc[1] * t4 + dc[2] * t2 * t4 + dc[3] * t4 * t4)
            scale = np.where(r > 1e-8, theta_d / r, 1.0)
            return x * scale, y * scale
        # Standard pinhole Brown-Conrady (k1, k2, p1, p2[, k3])
        k1 = dc[0] if len(dc) > 0 else 0.0
        k2 = dc[1] if len(dc) > 1 else 0.0
        p1 = dc[2] if len(dc) > 2 else 0.0
        p2 = dc[3] if len(dc) > 3 else 0.0
        k3 = dc[4] if len(dc) > 4 else 0.0
        rad = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        return xd, yd

    def project(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project (..., 3) world coordinates to (..., 2) pixels and positive-depth mask."""
        X_arr = np.asarray(X, dtype=np.float64)
        orig_shape = X_arr.shape[:-1]
        X_flat = X_arr.reshape(-1, 3)
        Xc = (self.R_w2c @ X_flat.T).T + self.t_w2c.reshape(1, 3)
        z = Xc[:, 2]
        pos = z > 1e-3
        z_safe = np.where(pos, z, 1.0)
        xn = Xc[:, 0] / z_safe
        yn = Xc[:, 1] / z_safe
        xd, yd = self._distort_normalized(xn, yn)
        u = self.K[0, 0] * xd + self.K[0, 1] * yd + self.K[0, 2]
        v = self.K[1, 1] * yd + self.K[1, 2]
        uv = np.stack([u, v], axis=-1)
        uv[~pos] = np.nan
        return uv.reshape(*orig_shape, 2), pos.reshape(orig_shape)

    def undistort_points(self, uv: np.ndarray) -> np.ndarray:
        """Convert distorted image pixels (..., 2) into equivalent pinhole-K pixels for DLT."""
        uv_arr = np.asarray(uv, dtype=np.float64)
        if self.dist_coeffs is None:
            return uv_arr.copy()
        orig_shape = uv_arr.shape[:-1]
        pts = uv_arr.reshape(-1, 2)
        out = pts.copy()
        fin = np.all(np.isfinite(pts), axis=1)
        if not np.any(fin):
            return uv_arr.copy()
        inp = pts[fin].reshape(-1, 1, 2).astype(np.float64)
        if self.camera_model == "fisheye":
            und = cv2.fisheye.undistortPoints(inp, self.K, self.dist_coeffs[:4], P=self.K)
        else:
            und = cv2.undistortPoints(inp, self.K, self.dist_coeffs, P=self.K)
        out[fin] = und.reshape(-1, 2)
        return out.reshape(*orig_shape, 2)

    def project_and_jacobian(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (..., 2) pixels, (..., 2, 3) Jacobian d[u,v]/dX, and positive-depth mask."""
        X_arr = np.asarray(X, dtype=np.float64)
        orig_shape = X_arr.shape[:-1]
        X_flat = X_arr.reshape(-1, 3)
        n = X_flat.shape[0]
        uv_flat, pos_flat = self.project(X_flat)

        if self.dist_coeffs is None:
            # Exact closed-form analytical Jacobian for pinhole projection P = K[R|t]
            Xh = np.hstack([X_flat, np.ones((n, 1))])
            p = Xh @ self.P.T  # (n, 3)
            z = np.where(pos_flat, p[:, 2], 1.0)
            inv_z2 = 1.0 / (z * z)
            J = np.zeros((n, 2, 3), dtype=np.float64)
            J[:, 0, :] = (z[:, None] * self.P[0, :3][None, :] - p[:, 0:1] * self.P[2, :3][None, :]) * inv_z2[:, None]
            J[:, 1, :] = (z[:, None] * self.P[1, :3][None, :] - p[:, 1:2] * self.P[2, :3][None, :]) * inv_z2[:, None]
            J[~pos_flat] = 0.0
            return uv_flat.reshape(*orig_shape, 2), J.reshape(*orig_shape, 2, 3), pos_flat.reshape(orig_shape)

        # Central finite-difference Jacobian consistent with active distortion model
        eps = 1e-5
        J = np.zeros((n, 2, 3), dtype=np.float64)
        for ax in range(3):
            dx = np.zeros((1, 3), dtype=np.float64)
            dx[0, ax] = eps
            up, _ = self.project(X_flat + dx)
            um, _ = self.project(X_flat - dx)
            J[:, :, ax] = (up - um) / (2.0 * eps)
        J[~pos_flat] = 0.0
        return uv_flat.reshape(*orig_shape, 2), J.reshape(*orig_shape, 2, 3), pos_flat.reshape(orig_shape)


def compute_ray_intersection_angles(
    cam_w: CameraModel, cam_e: CameraModel, X: np.ndarray
) -> np.ndarray:
    """Compute viewing-ray intersection angle (degrees) at 3D points X (..., 3)."""
    X_arr = np.asarray(X, dtype=np.float64)
    vw = X_arr - cam_w.C_world
    ve = X_arr - cam_e.C_world
    nw = np.linalg.norm(vw, axis=-1, keepdims=True)
    ne = np.linalg.norm(ve, axis=-1, keepdims=True)
    ok = (nw[..., 0] > 1e-4) & (ne[..., 0] > 1e-4) & np.all(np.isfinite(X_arr), axis=-1)
    uw = vw / np.maximum(1e-8, nw)
    ue = ve / np.maximum(1e-8, ne)
    dots = np.clip(np.sum(uw * ue, axis=-1), -1.0, 1.0)
    ang = np.degrees(np.arccos(dots))
    ang = np.where(ok, ang, np.nan)
    return ang


def fundamental_matrix_pinhole(cam_w: CameraModel, cam_e: CameraModel) -> np.ndarray:
    """Exact fundamental matrix F_ew such that x_e^T F x_w = 0 for undistorted pixels."""
    R_ew = cam_e.R_w2c @ cam_w.R_w2c.T
    t_ew = cam_e.t_w2c - R_ew @ cam_w.t_w2c
    tx = np.array([
        [0.0, -t_ew[2], t_ew[1]],
        [t_ew[2], 0.0, -t_ew[0]],
        [-t_ew[1], t_ew[0], 0.0],
    ], dtype=np.float64)
    E = tx @ R_ew
    F = np.linalg.inv(cam_e.K).T @ E @ np.linalg.inv(cam_w.K)
    return F
