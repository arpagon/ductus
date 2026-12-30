"""Deterministic binary timeline exporter for Bloodshot and JSON ground-truth writer.

Binary format `timeline.bin` (little-endian IEEE-754 f32 / u32):
  - Header: 16 words (64 bytes):
      0: magic = 0x48575331 ("HWS1")
      1: version = 1
      2: num_frames
      3: fps
      4: num_cameras
      5: num_ink_segments
      6: num_occluders
      7: flags (bit0=ink_visible, bit1=left_handed, bits2..3=pen_type, bits4..5=paper_style,
                 bit6=skinned_v2, bit7=use_hdri)
      8..15: f32 paper_width, paper_depth, skin_r, skin_g, skin_b, ink_r, ink_g, ink_b
  - Extended Material Header: 16 f32 (64 bytes):
      0..2: barrel_rgb (sRGB)
      3..5: sleeve_rgb (sRGB)
      6..8: paper_rgb (sRGB)
      9..11: desk_rgb (sRGB)
      12: pen_length_m
      13: pen_radius_m
      14: hand_length_m
      15: line_spacing_m
  - Camera Table: num_cameras * 16 f32
  - Occluders Table: num_occluders * 16 f32
  - Frame Poses: num_frames * 88 f32
      0..3:   t_sec, pen_down (0/1), pressure, pad
      4..15:  pen_tip(3), pen_axis(3), pen_right(3), pad(3)
      16..81: 22 landmarks * 3 (x, y, z)
      82..87: palm_normal(3), palm_right(3)
  - Ink Segments Table: num_ink_segments * 8 f32
      x0, z0, x1, z1, width_m, t_start, t_end, pressure
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Dict, List

import numpy as np

from .cameras import CalibratedCamera
from .config import SceneConfig
from .hand_rig import LANDMARK_NAMES, RigTimeline
from .trajectory import HandwritingTrajectory


TIMELINE_MAGIC = 0x48575331  # "HWS1"
TIMELINE_VERSION = 1

PEN_TYPE_CODE = {"ballpoint": 0, "fountain": 1, "pencil": 2}
PAPER_STYLE_CODE = {"blank": 0, "ruled": 1, "grid": 2}
OCCLUDER_KIND_CODE = {"box": 0, "cylinder": 1}

# Fixed deterministic draw-index contract matching handwriting_studio.blood
SEMANTIC_CLASSES: Dict[int, str] = {
    0: "background",
    1: "desk",
    2: "paper",
    3: "ink",
    4: "pen_barrel",
    5: "pen_tip",
    6: "hand",
    7: "forearm",
    8: "occluder",
}


def build_draw_order_manifest(num_occluders: int, hand_mode: str = "articulated_v1") -> Dict:
    """Return exact draw-index -> semantic class mapping matching handwriting_studio.blood.

    Draw order emitted in handwriting_studio.blood:
      Common prefix (0..6):
        0       : desk
        1       : paper
        2       : pen_tip
        3..6    : pen_barrel (nose cone, grip sleeve, main barrel, tail cap/clip)

      articulated_v1 (legacy):
        7..8    : forearm (forearm skin, sleeve cuff)
        9..13   : hand palm (5 articulated primitives)
        14..53  : 5 digits x 8 parts = 40 instances
        54 .. 54+N_o-1 : static occluders
        54+N_o ..      : progressive ink micro-segments

      skinned_v2 (continuous CC0 DQS hand + forearm):
        7..8    : forearm (continuous forearm_skin, tailored sleeve cuff)
        9..10   : hand (continuous hand_skin seamlessly welded at wrist, sculpted fingernails)
        11 .. 11+N_o-1 : static occluders
        11+N_o ..      : progressive ink micro-segments
    """
    if hand_mode == "skinned_v2":
        occ_start = 11
        static_end = occ_start + num_occluders
        ranges = [
            {"start": 0, "end": 0, "class_id": 1, "class_name": "desk"},
            {"start": 1, "end": 1, "class_id": 2, "class_name": "paper"},
            {"start": 2, "end": 2, "class_id": 5, "class_name": "pen_tip"},
            {"start": 3, "end": 6, "class_id": 4, "class_name": "pen_barrel"},
            {"start": 7, "end": 8, "class_id": 7, "class_name": "forearm"},
            {"start": 9, "end": 10, "class_id": 6, "class_name": "hand"},
            {"start": occ_start, "end": occ_start + num_occluders - 1, "class_id": 8, "class_name": "occluder"},
            {"start": static_end, "end": -1, "class_id": 3, "class_name": "ink"},
        ]
    else:
        static_end = 54 + num_occluders
        ranges = [
            {"start": 0, "end": 0, "class_id": 1, "class_name": "desk"},
            {"start": 1, "end": 1, "class_id": 2, "class_name": "paper"},
            {"start": 2, "end": 2, "class_id": 5, "class_name": "pen_tip"},
            {"start": 3, "end": 6, "class_id": 4, "class_name": "pen_barrel"},
            {"start": 7, "end": 8, "class_id": 7, "class_name": "forearm"},
            {"start": 9, "end": 53, "class_id": 6, "class_name": "hand"},
            {"start": 54, "end": 54 + num_occluders - 1, "class_id": 8, "class_name": "occluder"},
            {"start": static_end, "end": -1, "class_id": 3, "class_name": "ink"},
        ]
    return {
        "hand_mode": hand_mode,
        "semantic_classes": {str(k): v for k, v in SEMANTIC_CLASSES.items()},
        "ranges": ranges,
        "ink_start_index": static_end,
        "pen_tip_draw_index": 2,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_timeline_bin(
    cfg: SceneConfig,
    traj: HandwritingTrajectory,
    rig: RigTimeline,
    cameras: List[CalibratedCamera],
    out_path: Path,
) -> str:
    """Serialize exact IEEE-754 f32 binary timeline for Bloodshot and return SHA-256."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_frames = len(rig.frames)
    n_cams = len(cameras)
    ink_segs = traj.ink_segments if cfg.pen.ink_visible else []
    n_ink = len(ink_segs)
    n_occ = len(cfg.occluders)

    is_v2 = cfg.writer.hand_mode == "skinned_v2"
    use_hdri = cfg.render.use_hdri if cfg.render.use_hdri is not None else is_v2

    flags = 0
    if cfg.pen.ink_visible:
        flags |= 1 << 0
    if cfg.writer.handedness == "left":
        flags |= 1 << 1
    flags |= (PEN_TYPE_CODE.get(cfg.pen.pen_type, 0) & 0x3) << 2
    flags |= (PAPER_STYLE_CODE.get(cfg.paper.style, 0) & 0x3) << 4
    if is_v2:
        flags |= 1 << 6
    if use_hdri:
        flags |= 1 << 7

    buf = bytearray()

    # 1. Main Header (16 words = 64 bytes)
    buf += struct.pack(
        "<8I8f",
        TIMELINE_MAGIC,
        TIMELINE_VERSION,
        n_frames,
        int(cfg.render.fps),
        n_cams,
        n_ink,
        n_occ,
        flags,
        float(cfg.paper.width_m),
        float(cfg.paper.depth_m),
        float(cfg.writer.skin_rgb_srgb[0]),
        float(cfg.writer.skin_rgb_srgb[1]),
        float(cfg.writer.skin_rgb_srgb[2]),
        float(cfg.pen.ink_rgb_srgb[0]),
        float(cfg.pen.ink_rgb_srgb[1]),
        float(cfg.pen.ink_rgb_srgb[2]),
    )

    # 2. Extended Material & Geometry Header (16 f32 = 64 bytes)
    buf += struct.pack(
        "<16f",
        float(cfg.pen.barrel_rgb_srgb[0]),
        float(cfg.pen.barrel_rgb_srgb[1]),
        float(cfg.pen.barrel_rgb_srgb[2]),
        float(cfg.writer.sleeve_rgb_srgb[0]),
        float(cfg.writer.sleeve_rgb_srgb[1]),
        float(cfg.writer.sleeve_rgb_srgb[2]),
        float(cfg.paper.paper_rgb_srgb[0]),
        float(cfg.paper.paper_rgb_srgb[1]),
        float(cfg.paper.paper_rgb_srgb[2]),
        float(cfg.paper.desk_rgb_srgb[0]),
        float(cfg.paper.desk_rgb_srgb[1]),
        float(cfg.paper.desk_rgb_srgb[2]),
        float(cfg.pen.pen_length_mm * 1e-3),
        float(cfg.pen.pen_radius_mm * 1e-3),
        float(cfg.writer.hand_length_mm * 1e-3),
        float(cfg.style.line_spacing_mm * 1e-3),
    )

    # 3. Camera Table (n_cams * 16 f32)
    for cam in cameras:
        buf += struct.pack(
            "<16f",
            float(cam.eye[0]),
            float(cam.eye[1]),
            float(cam.eye[2]),
            float(cam.target[0]),
            float(cam.target[1]),
            float(cam.target[2]),
            float(cam.fov_y_deg),
            float(cam.roll_deg),
            float(cam.sensor_height_m),
            float(cam.focal_length_m),
            float(cam.f_stop),
            float(cam.focus_distance_m),
            float(cam.width_px),
            float(cam.height_px),
            float(cam.exposure),
            0.0,
        )

    # 4. Occluders Table (n_occ * 16 f32)
    for occ in cfg.occluders:
        buf += struct.pack(
            "<16f",
            float(OCCLUDER_KIND_CODE.get(occ.kind, 0)),
            float(occ.center[0]),
            float(occ.center[1]),
            float(occ.center[2]),
            float(occ.size[0]),
            float(occ.size[1]),
            float(occ.size[2]),
            float(np.deg2rad(occ.yaw_deg)),
            float(occ.rgb_srgb[0]),
            float(occ.rgb_srgb[1]),
            float(occ.rgb_srgb[2]),
            float(occ.roughness),
            float(occ.metallic),
            0.0,
            0.0,
            0.0,
        )

    # 5. Frame Poses (n_frames * 88 f32)
    hand_breadth_word = float(cfg.writer.hand_breadth_mm * 1e-3) if is_v2 else 0.0
    for fr in rig.frames:
        vals: List[float] = [
            float(fr.t_sec),
            1.0 if fr.pen_down else 0.0,
            float(fr.pressure),
            0.0,
            float(fr.pen_tip[0]),
            float(fr.pen_tip[1]),
            float(fr.pen_tip[2]),
            float(fr.pen_axis[0]),
            float(fr.pen_axis[1]),
            float(fr.pen_axis[2]),
            float(fr.pen_right[0]),
            float(fr.pen_right[1]),
            float(fr.pen_right[2]),
            hand_breadth_word,
            0.0,
            0.0,
        ]
        for j in range(22):
            vals.extend(
                [
                    float(fr.landmarks[j, 0]),
                    float(fr.landmarks[j, 1]),
                    float(fr.landmarks[j, 2]),
                ]
            )
        vals.extend(
            [
                float(fr.palm_normal[0]),
                float(fr.palm_normal[1]),
                float(fr.palm_normal[2]),
                float(fr.palm_right[0]),
                float(fr.palm_right[1]),
                float(fr.palm_right[2]),
            ]
        )
        assert len(vals) == 88
        buf += struct.pack("<88f", *vals)

    # 6. Ink Segments Table (n_ink * 8 f32)
    for seg in ink_segs:
        buf += struct.pack(
            "<8f",
            float(seg.x0),
            float(seg.z0),
            float(seg.x1),
            float(seg.z1),
            float(seg.width_m),
            float(seg.t_start),
            float(seg.t_end),
            float(seg.pressure),
        )

    out_path.write_bytes(bytes(buf))
    return sha256_file(out_path)


def _analytic_ray_occluded(
    eye: np.ndarray,
    target_pt: np.ndarray,
    fr_landmarks: np.ndarray,
    cfg: SceneConfig,
) -> Tuple[bool, str]:
    """Analytical geometric ray-intersection check against hand capsules and static occluders."""
    d_vec = target_pt - eye
    dist = float(np.linalg.norm(d_vec))
    if dist < 1e-6:
        return False, "none"
    d_dir = d_vec / dist

    # 1. Check static occluders (OBB or vertical cylinder)
    for occ in cfg.occluders:
        c = np.asarray(occ.center, dtype=np.float64)
        s = np.asarray(occ.size, dtype=np.float64) * 0.5
        yaw = np.deg2rad(occ.yaw_deg)
        cy, sy = float(np.cos(-yaw)), float(np.sin(-yaw))
        R = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
        o_l = R @ (eye - c)
        d_l = R @ d_dir
        if occ.kind == "cylinder":
            rad = s[0]
            a = d_l[0] * d_l[0] + d_l[2] * d_l[2]
            b = 2.0 * (o_l[0] * d_l[0] + o_l[2] * d_l[2])
            cc = o_l[0] * o_l[0] + o_l[2] * o_l[2] - rad * rad
            disc = b * b - 4.0 * a * cc
            if a > 1e-12 and disc >= 0.0:
                t_hit = (-b - np.sqrt(disc)) / (2.0 * a)
                if 1e-4 < t_hit < dist - 0.004:
                    y_hit = o_l[1] + t_hit * d_l[1]
                    if abs(y_hit) <= s[1]:
                        return True, f"occluder:{occ.name}"
        else:
            tmin, tmax = 0.0, dist - 0.004
            hit = True
            for ax in range(3):
                if abs(d_l[ax]) < 1e-9:
                    if abs(o_l[ax]) > s[ax]:
                        hit = False
                        break
                else:
                    t1 = (-s[ax] - o_l[ax]) / d_l[ax]
                    t2 = (s[ax] - o_l[ax]) / d_l[ax]
                    if t1 > t2:
                        t1, t2 = t2, t1
                    tmin = max(tmin, t1)
                    tmax = min(tmax, t2)
                    if tmin > tmax:
                        hit = False
                        break
            if hit and tmin > 1e-4 and tmin < dist - 0.004:
                return True, f"occluder:{occ.name}"

    # 2. Check hand palm / finger sphere proxies (ignoring final 8 mm around pen tip itself)
    # Use palm center + finger joints as conservative self-occlusion spheres
    palm_center = 0.45 * fr_landmarks[0] + 0.55 * fr_landmarks[9]
    hand_spheres = [(palm_center, 0.026)]
    for j in range(1, 21):
        hand_spheres.append((fr_landmarks[j], 0.0068 if j <= 4 else 0.0056))
    for sc, sr in hand_spheres:
        oc = eye - sc
        b = float(np.dot(oc, d_dir))
        c = float(np.dot(oc, oc) - sr * sr)
        disc = b * b - c
        if disc >= 0.0:
            t_hit = -b - float(np.sqrt(disc))
            if 1e-4 < t_hit < dist - 0.008:
                return True, "self_hand"

    return False, "none"


def build_base_annotations(
    cfg: SceneConfig,
    traj: HandwritingTrajectory,
    rig: RigTimeline,
    cameras: List[CalibratedCamera],
) -> Dict:
    """Build complete analytic ground-truth annotations dictionary (prior to AOV refinement)."""
    # Stroke table with exact temporal ordering
    stroke_list = []
    for rec in traj.strokes:
        stroke_list.append(
            {
                "stroke_id": rec.stroke_id,
                "char_index": rec.char_index,
                "char": rec.char,
                "line_index": rec.line_index,
                "is_pen_down": rec.is_pen_down,
                "t_start_s": round(rec.t_start, 6),
                "t_end_s": round(rec.t_end, 6),
                "arc_length_m": round(rec.arc_length_m, 6),
                "num_samples": len(rec.times),
                "points_world_m": np.round(rec.positions_m[:: max(1, len(rec.times) // 40)], 6).tolist(),
            }
        )

    frames_gt = []
    for fr in rig.frames:
        # Quantize to exact f32 matching timeline.bin so GT and Bloodshot are bit-identical
        tip_f32 = fr.pen_tip.astype(np.float32).astype(np.float64)
        axis_f32 = fr.pen_axis.astype(np.float32).astype(np.float64)
        axis_f32 = axis_f32 / max(float(np.linalg.norm(axis_f32)), 1e-12)
        lm_f32 = fr.landmarks.astype(np.float32).astype(np.float64)

        per_cam = {}
        for cam in cameras:
            tip_uv, tip_z, tip_in = cam.project_points(tip_f32)
            lm_uv, lm_z, lm_in = cam.project_points(lm_f32[:21])
            an_occ, an_reason = _analytic_ray_occluded(cam.eye, tip_f32, lm_f32, cfg)
            in_frame = bool(tip_in[0])
            per_cam[cam.name] = {
                "cam_index": cam.cam_index,
                "pen_tip_2d_px": [round(float(tip_uv[0, 0]), 4), round(float(tip_uv[0, 1]), 4)],
                "pen_tip_depth_m": round(float(tip_z[0]), 6),
                "pen_tip_in_frame": in_frame,
                "pen_tip_occluded_analytic": bool(an_occ or not in_frame),
                "pen_tip_occlusion_reason_analytic": ("out_of_frame" if not in_frame else an_reason),
                "pen_tip_visible_render": None,   # Populated after AOV verification
                "pen_tip_occluded_render": None,  # Populated after AOV verification
                "pen_tip_rendered_depth_m": None,
                "pen_tip_rendered_class": None,
                "hand_landmarks_2d_px": np.round(lm_uv, 3).tolist(),
                "hand_landmarks_depth_m": np.round(lm_z, 5).tolist(),
                "hand_landmarks_in_frame": [bool(x) for x in lm_in],
            }

        frames_gt.append(
            {
                "frame_index": fr.frame_index,
                "t_sec": round(fr.t_sec, 6),
                "t_ns": fr.t_ns,
                "stroke_id": fr.stroke_id,
                "pen_contact": {
                    "pen_down": fr.pen_down,
                    "pressure": round(fr.pressure, 5),
                    "tip_height_mm": round(float(tip_f32[1]) * 1e3, 4),
                },
                "pen_pose_world": {
                    "tip_position_m": np.round(tip_f32, 6).tolist(),
                    "barrel_axis_unit": np.round(axis_f32, 6).tolist(),
                    "elevation_deg": round(fr.pen_elevation_deg, 3),
                    "azimuth_deg": round(fr.pen_azimuth_deg, 3),
                },
                "hand_pose_world": {
                    "landmarks_21_m": np.round(lm_f32[:21], 6).tolist(),
                    "forearm_proximal_m": np.round(lm_f32[21], 6).tolist(),
                    "joint_angles_deg": {
                        d: [round(v, 3) for v in vals] for d, vals in fr.joint_angles_deg.items()
                    },
                    "grasp_contact_errors_mm": {
                        d: round(v, 4) for d, v in fr.grasp_contact_errors_mm.items()
                    },
                },
                "cameras": per_cam,
            }
        )

    return {
        "schema_version": "1.0.0",
        "coordinate_system": {
            "units": "meters",
            "handedness": "right_handed_y_up",
            "paper_plane": "y = 0.0",
            "writing_direction": "+X left-to-right, +Z top-to-bottom",
            "landmark_names_21": LANDMARK_NAMES[:21],
        },
        "scenario_name": cfg.scenario_name,
        "text": cfg.text,
        "seed": cfg.seed,
        "hand_mode": cfg.writer.hand_mode,
        "ink_visible": cfg.pen.ink_visible,
        "fps": cfg.render.fps,
        "num_frames": len(rig.frames),
        "total_duration_s": round(traj.total_duration_s, 6),
        "draw_order_manifest": build_draw_order_manifest(len(cfg.occluders), hand_mode=cfg.writer.hand_mode),
        "cameras": [c.to_metadata_dict() for c in cameras],
        "strokes": stroke_list,
        "frames": frames_gt,
    }


def save_json_deterministic(data: Dict, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)
