"""Bloodshot AOV EXR decoder for depth, semantic and instance segmentation.

The local tip visibility heuristic can accept depth agreement without a nib
pixel. It is not a test for direct line of sight to the mathematical apex.

Matches Bloodshot's `aov_id_rgb()` in `third_party/bloodshot/src/linux/trace/aov.c`
to decode IEEE-754 HALF-precision RGB instance hashes back to exact integer draw IDs.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

from .exporter import SEMANTIC_CLASSES


def _aov_hash32(x: int) -> int:
    x = x & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    return (x ^ (x >> 16)) & 0xFFFFFFFF


def aov_id_rgb_half(label: int) -> Tuple[int, int, int]:
    """Exact uint16 IEEE-754 float16 bit triplet emitted by Bloodshot's `aov_id_rgb(label)`."""
    h1 = ((label + 1) * 0x9E3779B9) & 0xFFFFFFFF
    h2 = _aov_hash32(label + 1)
    hue = float(h1 >> 8) * (6.0 / 16777216.0)
    sat = 0.70 + 0.25 * float(h2 >> 24) * (1.0 / 255.0)
    val = 0.60 + 0.35 * float((h2 >> 16) & 0xFF) * (1.0 / 255.0)
    c = val * sat
    x = c * (1.0 - abs((hue - 2.0 * math.floor(hue * 0.5)) - 1.0))
    m = val - c
    if hue < 1.0:
        r, g, b = c, x, 0.0
    elif hue < 2.0:
        r, g, b = x, c, 0.0
    elif hue < 3.0:
        r, g, b = 0.0, c, x
    elif hue < 4.0:
        r, g, b = 0.0, x, c
    elif hue < 5.0:
        r, g, b = x, 0.0, c
    else:
        r, g, b = c, 0.0, x
    arr = np.array([r + m, g + m, b + m], dtype=np.float16).view(np.uint16)
    return (int(arr[0]), int(arr[1]), int(arr[2]))


class AovIdDecoder:
    """Fast O(1) exact decoder mapping Bloodshot `id` EXR pixels to integer draw indices."""

    def __init__(self, max_label: int, draw_manifest: Dict) -> None:
        self.max_label = max_label
        self.draw_manifest = draw_manifest
        self.key_to_label: Dict[int, int] = {}
        self.rgb_table = np.zeros((max_label + 1, 3), dtype=np.float32)
        for lbl in range(max_label + 1):
            r16, g16, b16 = aov_id_rgb_half(lbl)
            key = (r16 << 32) | (g16 << 16) | b16
            self.key_to_label[key] = lbl
            self.rgb_table[lbl] = np.array([r16, g16, b16], dtype=np.uint16).view(np.float16).astype(np.float32)

        # Build fast label -> semantic_class_id lookup array
        self.label_to_class = np.zeros(max_label + 1, dtype=np.uint8)
        for rng in draw_manifest["ranges"]:
            s = int(rng["start"])
            e = int(rng["end"])
            cid = int(rng["class_id"])
            if e < 0:
                if s <= max_label:
                    self.label_to_class[s:] = cid
            elif e >= s:
                s_c = max(0, s)
                e_c = min(max_label, e)
                if e_c >= s_c:
                    self.label_to_class[s_c : e_c + 1] = cid

    def decode_id_exr(self, exr_path: Path) -> Tuple[np.ndarray, np.ndarray, int]:
        """Decode Bloodshot `*_id.exr` -> (instance_id uint16 [65535=bg], semantic_class uint8, n_unknown)."""
        img = cv2.imread(str(exr_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"Failed to read ID EXR: {exr_path}")
        # OpenCV reads EXR as BGRA float32
        h, w = img.shape[:2]
        alpha = img[..., 3] if img.shape[2] == 4 else np.ones((h, w), dtype=np.float32)
        rgb_f16 = img[..., [2, 1, 0]].astype(np.float16)
        u16 = rgb_f16.view(np.uint16)

        keys = (
            (u16[..., 0].astype(np.uint64) << 32)
            | (u16[..., 1].astype(np.uint64) << 16)
            | u16[..., 2].astype(np.uint64)
        )
        bg_mask = alpha < 0.5
        inst_map = np.full((h, w), 65535, dtype=np.uint16)
        sem_map = np.zeros((h, w), dtype=np.uint8)

        uniq_keys, inv = np.unique(keys[~bg_mask], return_inverse=True)
        mapped_inst = np.full(len(uniq_keys), 65535, dtype=np.uint16)
        mapped_sem = np.zeros(len(uniq_keys), dtype=np.uint8)
        n_unknown = 0
        for idx, k in enumerate(uniq_keys):
            lbl = self.key_to_label.get(int(k))
            if lbl is None:
                # Nearest float fallback if tiny rounding mismatch occurred
                k_int = int(k)
                r16 = (k_int >> 32) & 0xFFFF
                g16 = (k_int >> 16) & 0xFFFF
                b16 = k_int & 0xFFFF
                rgb_q = np.array([r16, g16, b16], dtype=np.uint16).view(np.float16).astype(np.float32)
                dists = np.linalg.norm(self.rgb_table - rgb_q[None, :], axis=1)
                best = int(np.argmin(dists))
                if float(dists[best]) < 0.015:
                    lbl = best
                else:
                    n_unknown += 1
                    continue
            mapped_inst[idx] = np.uint16(lbl)
            mapped_sem[idx] = self.label_to_class[lbl]

        fg_mask = ~bg_mask
        inst_map[fg_mask] = mapped_inst[inv]
        sem_map[fg_mask] = mapped_sem[inv]
        return inst_map, sem_map, n_unknown


def read_depth_exr(exr_path: Path) -> np.ndarray:
    """Read Bloodshot `*_depth.exr` -> planar metric camera depth Z_c in meters (float32, 0/inf bg=NaN)."""
    img = cv2.imread(str(exr_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Failed to read depth EXR: {exr_path}")
    # Depth is written identically to R, G, B channels (OpenCV BGR order -> channel 2 is R)
    z = img[..., 2].astype(np.float32)
    z = np.where(z >= 50000.0, np.nan, z)
    return z


def verify_pen_tip_in_aov(
    u_px: float,
    v_px: float,
    expected_depth_m: float,
    depth_map: np.ndarray,
    sem_map: np.ndarray,
    search_radius_px: int = 2,
) -> Dict:
    """Check rendered depth & semantic segmentation around projected 2D pen tip (u, v)."""
    h, w = depth_map.shape
    ui = int(round(u_px))
    vi = int(round(v_px))
    if ui < 0 or ui >= w or vi < 0 or vi >= h:
        return {
            "in_frame": False,
            "visible_render": False,
            "occluded_render": True,
            "rendered_depth_m": None,
            "depth_error_mm": None,
            "rendered_class": "out_of_frame",
            "tip_hit_within_radius": False,
        }

    z_center = float(depth_map[vi, ui]) if np.isfinite(depth_map[vi, ui]) else None
    cls_center = int(sem_map[vi, ui])
    cls_name = SEMANTIC_CLASSES.get(cls_center, "unknown")

    # Inspect small neighborhood (<= 2 px) for exact pen_tip class (class_id = 5)
    y0, y1 = max(0, vi - search_radius_px), min(h, vi + search_radius_px + 1)
    x0, x1 = max(0, ui - search_radius_px), min(w, ui + search_radius_px + 1)
    patch_sem = sem_map[y0:y1, x0:x1]
    patch_z = depth_map[y0:y1, x0:x1]

    tip_mask = patch_sem == 5
    tip_hit = bool(np.any(tip_mask))

    if tip_hit:
        # Closest depth among pen_tip pixels in neighborhood
        z_tip_vals = patch_z[tip_mask]
        finite_vals = z_tip_vals[np.isfinite(z_tip_vals)]
        z_meas = float(finite_vals[np.argmin(np.abs(finite_vals - expected_depth_m))]) if len(finite_vals) else z_center
    else:
        z_meas = z_center

    depth_err_mm = None if z_meas is None else float(abs(z_meas - expected_depth_m) * 1e3)
    # Visible if pen_tip is directly hit in the neighborhood OR center pixel depth matches tip within 3 mm
    # (which happens when the 0.3 mm tip touches paper/ink at the exact same Z!)
    if tip_hit and (depth_err_mm is None or depth_err_mm <= 4.0):
        visible = True
    elif z_meas is not None and (expected_depth_m - z_meas) > 0.003:
        # Foreground occluder strictly closer to camera than pen tip by > 3 mm
        visible = False
    elif cls_center in (6, 7, 8, 4) and z_meas is not None and (expected_depth_m - z_meas) > 0.0015:
        visible = False
    else:
        visible = bool(tip_hit or (depth_err_mm is not None and depth_err_mm <= 3.0))

    return {
        "in_frame": True,
        "visible_render": visible,
        "occluded_render": not visible,
        "rendered_depth_m": None if z_meas is None else round(z_meas, 6),
        "depth_error_mm": None if depth_err_mm is None else round(depth_err_mm, 4),
        "rendered_class": ("pen_tip" if tip_hit else cls_name),
        "tip_hit_within_radius": tip_hit,
    }
