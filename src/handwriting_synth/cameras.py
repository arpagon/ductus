"""Exact Bloodshot-matched multi-camera calibration, projection, and triangulation.

Matches Bloodshot's exact camera model in:
  - src/scene/camera/viewfinder.blood (`level_right`, `Camera3D.finder`)
  - src/linux/trace/sampling.c (`pt_lens`)
  - src/linux/trace/sampling.h (`axis_ray`)
  - src/linux/trace/guide.c (`pt_guide_row`, `z = h.t * dot(l.fwd, r.d)`)
  - src/linux/trace/project.c (`screen`, pixel centers at `col = 0..W-1, row = 0..H-1`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .config import CameraConfig, SceneConfig


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)


@dataclass
class CalibratedCamera:
    cam_index: int
    name: str
    width_px: int
    height_px: int
    eye: np.ndarray           # (3,) world meters
    target: np.ndarray        # (3,) world meters
    forward: np.ndarray       # (3,) unit
    right: np.ndarray         # (3,) unit
    up: np.ndarray            # (3,) unit
    fov_y_deg: float
    roll_deg: float
    sensor_height_m: float
    focal_length_m: float
    f_stop: float
    focus_distance_m: float
    exposure: float
    # Standard computer vision calibration matrices (OpenCV pixel-center convention)
    K: np.ndarray             # (3, 3) intrinsics with cx = (W-1)/2, cy = (H-1)/2
    R_w2c_cv: np.ndarray      # (3, 3) world-to-camera (+x right, +y down, +z forward), det = +1
    t_w2c_cv: np.ndarray      # (3,) world-to-camera translation
    P_cv: np.ndarray          # (3, 4) projection matrix K [R|t]
    T_c2w_gl: np.ndarray      # (4, 4) camera-to-world OpenGL/Bloodshot (+x right, +y up, -z forward)

    def project_points(self, pts_world: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project (N, 3) world points to pixel-center (u, v), planar depth Z_c, and in_frame mask."""
        pts = np.atleast_2d(np.asarray(pts_world, dtype=np.float64))
        pts_c = (self.R_w2c_cv @ pts.T).T + self.t_w2c_cv[None, :]
        z = pts_c[:, 2]
        valid_z = z > 1e-6
        fx = self.K[0, 0]
        fy = self.K[1, 1]
        cx = self.K[0, 2]
        cy = self.K[1, 2]
        safe_z = np.where(valid_z, z, 1.0)
        u = fx * (pts_c[:, 0] / safe_z) + cx
        v = fy * (pts_c[:, 1] / safe_z) + cy
        in_frame = valid_z & (u >= -0.5) & (u <= self.width_px - 0.5) & (v >= -0.5) & (v <= self.height_px - 0.5)
        return np.column_stack((u, v)), z, in_frame

    def unproject_pixel(self, u: float, v: float, depth_z: float) -> np.ndarray:
        """Unproject pixel-center (u, v) with planar camera depth Z_c back to 3D world meters."""
        fx = self.K[0, 0]
        fy = self.K[1, 1]
        cx = self.K[0, 2]
        cy = self.K[1, 2]
        x_c = (u - cx) * depth_z / fx
        y_c = (v - cy) * depth_z / fy
        p_c = np.array([x_c, y_c, depth_z], dtype=np.float64)
        return self.R_w2c_cv.T @ (p_c - self.t_w2c_cv)

    def to_metadata_dict(self) -> Dict:
        return {
            "cam_index": self.cam_index,
            "name": self.name,
            "width_px": self.width_px,
            "height_px": self.height_px,
            "pixel_center_convention": "opencv_zero_indexed_center_cx=(W-1)/2_cy=(H-1)/2",
            "eye_m": self.eye.tolist(),
            "target_m": self.target.tolist(),
            "fov_y_deg": self.fov_y_deg,
            "roll_deg": self.roll_deg,
            "sensor_height_m": self.sensor_height_m,
            "focal_length_m": self.focal_length_m,
            "f_stop": self.f_stop,
            "focus_distance_m": self.focus_distance_m,
            "exposure": self.exposure,
            "K": self.K.tolist(),
            "R_w2c_opencv": self.R_w2c_cv.tolist(),
            "t_w2c_opencv": self.t_w2c_cv.tolist(),
            "P_opencv": self.P_cv.tolist(),
            "T_c2w_opengl": self.T_c2w_gl.tolist(),
        }


def build_camera(cam_index: int, cam_cfg: CameraConfig, width_px: int, height_px: int) -> CalibratedCamera:
    """Build exact Bloodshot-equivalent camera calibration."""
    eye = np.asarray(cam_cfg.eye, dtype=np.float64)
    target = np.asarray(cam_cfg.target, dtype=np.float64)
    fwd = _unit(target - eye)

    # Exact match to Bloodshot `pt_lens` / `level_right`:
    # r = (-f.z, 0, f.x); normalized (fallback (1,0,0) if vertical)
    r_raw = np.array([-fwd[2], 0.0, fwd[0]], dtype=np.float64)
    if float(np.dot(r_raw, r_raw)) > 1e-12:
        r0 = _unit(r_raw)
    else:
        r0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u0 = np.cross(r0, fwd)

    roll_rad = np.deg2rad(cam_cfg.roll_deg)
    right = _unit(np.cos(roll_rad) * r0 - np.sin(roll_rad) * u0)
    up = _unit(np.cross(right, fwd))

    slope = float(np.tan(np.deg2rad(cam_cfg.fov_y_deg) * 0.5))
    fy = float(height_px) / (2.0 * slope)
    fx = fy
    cx = 0.5 * float(width_px - 1)
    cy = 0.5 * float(height_px - 1)

    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # OpenCV world-to-camera: +x right, +y down (-up), +z forward
    R_w2c = np.vstack((right, -up, fwd))
    t_w2c = -(R_w2c @ eye)
    P_cv = K @ np.hstack((R_w2c, t_w2c[:, None]))

    # OpenGL / Bloodshot camera-to-world: +x right, +y up, +z back (-fwd)
    T_c2w = np.eye(4, dtype=np.float64)
    T_c2w[:3, 0] = right
    T_c2w[:3, 1] = up
    T_c2w[:3, 2] = -fwd
    T_c2w[:3, 3] = eye

    focus_dist = (
        float(cam_cfg.focus_distance_m)
        if cam_cfg.focus_distance_m is not None
        else float(np.linalg.norm(target - eye))
    )
    focal_m = 0.5 * cam_cfg.sensor_height_m / slope

    return CalibratedCamera(
        cam_index=cam_index,
        name=cam_cfg.name,
        width_px=width_px,
        height_px=height_px,
        eye=eye,
        target=target,
        forward=fwd,
        right=right,
        up=up,
        fov_y_deg=float(cam_cfg.fov_y_deg),
        roll_deg=float(cam_cfg.roll_deg),
        sensor_height_m=float(cam_cfg.sensor_height_m),
        focal_length_m=float(focal_m),
        f_stop=float(cam_cfg.f_stop),
        focus_distance_m=focus_dist,
        exposure=float(cam_cfg.exposure),
        K=K,
        R_w2c_cv=R_w2c,
        t_w2c_cv=t_w2c,
        P_cv=P_cv,
        T_c2w_gl=T_c2w,
    )


def build_camera_rig(cfg: SceneConfig) -> List[CalibratedCamera]:
    cfg.ensure_default_cameras()
    return [
        build_camera(i, cam_cfg, cfg.render.width_px, cfg.render.height_px)
        for i, cam_cfg in enumerate(cfg.cameras)
    ]


def triangulate_dlt(cameras: List[CalibratedCamera], uv_per_cam: List[Tuple[float, float]]) -> np.ndarray:
    """Linear Direct Linear Transform (DLT) multi-view 3D triangulation from >= 2 views."""
    if len(cameras) < 2:
        raise ValueError("DLT triangulation requires at least 2 cameras")
    rows = []
    for cam, (u, v) in zip(cameras, uv_per_cam):
        P = cam.P_cv
        rows.append(u * P[2] - P[0])
        rows.append(v * P[2] - P[1])
    A = np.asarray(rows, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    X_h = Vt[-1]
    return X_h[:3] / X_h[3]
