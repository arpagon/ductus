"""Continuous CC0 anatomical hand + forearm Dual-Quaternion Skinning (DQS) engine.

Loads the compact preprocessed MakeHuman hm08 CC0 asset (`assets/hand/mh_hand_v2.bin`)
calibrated to the canonical ANSUR II 21-landmark + forearm skeleton and evaluates
per-frame posed geometry using:
  1. Exact orthonormal 17-bone rigid frames computed from `hand_rig.py` 22 landmarks
     (matching `handwriting_studio.blood` bit-for-bit).
  2. Dual-Quaternion Skinning (Kavan et al. 2008) for volume-preserving, twist-free
     articulation across knuckles, thumb opposition, webbing, and wrist-forearm taper.
  3. Analytic C1 soft-tissue contact conformity against the pen barrel cylinder
     (non-penetrating fingertip pad flattening) and paper plane (`y >= 0.18 mm`).
  4. Exact mirror-X + triangle winding reversal for left-handed writers.
  5. Seamless welded vertex normal recomputation across forearm/hand wrist seam
     and UV boundaries (`0.0 mm` gap, `0.0 deg` normal discontinuity).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .hand_rig import FrameRigState, RigTimeline, _unit

HAND_ASSET_MAGIC = 0x484D5632  # "HMV2"
NUM_BONES = 17


@dataclass
class HandRestAsset:
    """Loaded canonical right-hand rest mesh asset from `mh_hand_v2.bin`."""

    num_verts: int
    num_welds: int
    num_bones: int
    ref_hand_length_m: float
    ref_hand_breadth_m: float
    rest_origins: np.ndarray   # (17, 3) float64
    rest_rots: np.ndarray      # (17, 3, 3) float64, columns = [X, Y, Z]
    rest_pos: np.ndarray       # (N, 3) float64
    uvs: np.ndarray            # (N, 2) float64
    part_ids: np.ndarray       # (N,) uint32: 0=forearm, 1=hand, 2=nail
    weld_ids: np.ndarray       # (N,) uint32
    bone_indices: np.ndarray   # (N, 4) uint32
    bone_weights: np.ndarray   # (N, 4) float64
    tris_forearm: np.ndarray   # (Tf, 3) uint32
    tris_hand: np.ndarray      # (Th, 3) uint32
    tris_nails: np.ndarray     # (Tn, 3) uint32


@dataclass
class PosedHandMesh:
    """Deformed world-space continuous hand + forearm + fingernail geometry for one frame."""

    positions: np.ndarray      # (N, 3) float32/float64 world meters
    normals: np.ndarray        # (N, 3) float32/float64 unit outward normals
    uvs: np.ndarray            # (N, 2) float32
    part_ids: np.ndarray       # (N,) uint32
    tris_forearm: np.ndarray   # (Tf, 3) uint32
    tris_hand: np.ndarray      # (Th, 3) uint32
    tris_nails: np.ndarray     # (Tn, 3) uint32
    bone_dq_real: np.ndarray   # (17, 4) float32 [w, x, y, z]
    bone_dq_dual: np.ndarray   # (17, 4) float32 [w, x, y, z]


def load_hand_rest_asset(path: Path) -> HandRestAsset:
    """Load `assets/hand/mh_hand_v2.bin`."""
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError(f"Hand asset too small: {path}")
    hdr = struct.unpack_from("<8I2f6I", raw, 0)
    magic, ver, n_v, n_w, n_b, tf, th, tn = hdr[:8]
    ref_L, ref_B = hdr[8], hdr[9]
    if magic != HAND_ASSET_MAGIC or ver != 1 or n_b != NUM_BONES:
        raise ValueError(f"Invalid hand asset header in {path}: magic=0x{magic:08x}, ver={ver}, bones={n_b}")

    off = 64
    # Section 1: 17 rest bone frames (17 * 12 f32)
    b_raw = np.frombuffer(raw, dtype="<f4", count=n_b * 12, offset=off).reshape(n_b, 12).astype(np.float64)
    off += n_b * 12 * 4
    rest_origins = b_raw[:, 0:3].copy()
    rest_rots = np.zeros((n_b, 3, 3), dtype=np.float64)
    rest_rots[:, :, 0] = b_raw[:, 3:6]
    rest_rots[:, :, 1] = b_raw[:, 6:9]
    rest_rots[:, :, 2] = b_raw[:, 9:12]

    # Section 2: per-vertex rest pos, uv, part, weld (5 f32 + 2 u32 = 28 bytes/vert)
    v_dt = np.dtype([("p", "<3f4"), ("uv", "<2f4"), ("part", "<u4"), ("weld", "<u4")])
    v_arr = np.frombuffer(raw, dtype=v_dt, count=n_v, offset=off)
    off += n_v * 28
    rest_pos = v_arr["p"].astype(np.float64).copy()
    uvs = v_arr["uv"].astype(np.float64).copy()
    part_ids = v_arr["part"].copy()
    weld_ids = v_arr["weld"].copy()

    # Section 3: skinning bone indices (4 u32) + weights (4 f32) = 32 bytes/vert
    w_dt = np.dtype([("bi", "<4u4"), ("bw", "<4f4")])
    w_arr = np.frombuffer(raw, dtype=w_dt, count=n_v, offset=off)
    off += n_v * 32
    bone_indices = w_arr["bi"].copy()
    bone_weights = w_arr["bw"].astype(np.float64).copy()

    # Section 4: triangle indices
    tris_fa = np.frombuffer(raw, dtype="<u4", count=tf * 3, offset=off).reshape(tf, 3).copy()
    off += tf * 3 * 4
    tris_hd = np.frombuffer(raw, dtype="<u4", count=th * 3, offset=off).reshape(th, 3).copy()
    off += th * 3 * 4
    tris_nl = np.frombuffer(raw, dtype="<u4", count=tn * 3, offset=off).reshape(tn, 3).copy()

    return HandRestAsset(
        num_verts=n_v,
        num_welds=n_w,
        num_bones=n_b,
        ref_hand_length_m=float(ref_L),
        ref_hand_breadth_m=float(ref_B),
        rest_origins=rest_origins,
        rest_rots=rest_rots,
        rest_pos=rest_pos,
        uvs=uvs,
        part_ids=part_ids,
        weld_ids=weld_ids,
        bone_indices=bone_indices,
        bone_weights=bone_weights,
        tris_forearm=tris_fa,
        tris_hand=tris_hd,
        tris_nails=tris_nl,
    )


def _mat3_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert right-handed 3x3 rotation matrix to unit quaternion [w, x, y, z] with w >= 0."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    q /= max(float(np.linalg.norm(q)), 1e-12)
    if q[0] < 0.0:
        q = -q
    return q


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of quaternions [w, x, y, z]."""
    return np.array(
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ],
        dtype=np.float64,
    )


def _rt_to_dq(R: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert rigid transform x' = R x + t to unit dual quaternion (qr, qd)."""
    qr = _mat3_to_quat(R)
    qt = np.array([0.0, float(t[0]), float(t[1]), float(t[2])], dtype=np.float64)
    qd = 0.5 * _quat_mul(qt, qr)
    return qr, qd


def compute_pose_bone_frames_canonical(
    lms: np.ndarray,
    palm_right: np.ndarray,
    palm_normal: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 17 canonical right-hand orthonormal bone frames from 22 landmarks.

    MUST stay mathematically identical to `compute_bone_frames_canonical` in
    `scripts/prepare_hand_assets.py` AND `handwriting_studio.blood`.
    """
    origins = np.zeros((NUM_BONES, 3), dtype=np.float64)
    rots = np.zeros((NUM_BONES, 3, 3), dtype=np.float64)

    x_p = _unit(palm_right)
    y_p = _unit(palm_normal - np.dot(palm_normal, x_p) * x_p)
    z_p = _unit(np.cross(x_p, y_p))

    # Bone 0: FOREARM (origin at wrist, +Z pointing distally forearm -> wrist)
    origins[0] = lms[0]
    z_fa = _unit(lms[0] - lms[21])
    x_fa = _unit(x_p - np.dot(x_p, z_fa) * z_fa)
    y_fa = _unit(np.cross(z_fa, x_fa))
    rots[0] = np.column_stack((x_fa, y_fa, z_fa))

    # Bone 1: PALM
    origins[1] = lms[0]
    rots[1] = np.column_stack((x_p, y_p, z_p))

    # Thumb bones 2..4: progressive physiological opposition pronation!
    # Smoothly pronates from palm radial-dorsal across CMC (bone 2) -> MCP (bone 3) -> IP/TIP (bone 4)
    # so the fleshy palmar thumb pad presses flush against the pen barrel while the dorsal thumbnail
    # faces cleanly outward with zero base-of-thumb skin twist!
    p0, p1, p2, p3 = lms[1], lms[2], lms[3], lms[4]
    dors_th_seq = (
        _unit(0.95 * x_p + 0.18 * y_p - 0.16 * z_p),  # bone 2: CMC->MCP (smooth blend from palm)
        _unit(0.92 * x_p - 0.28 * y_p - 0.16 * z_p),  # bone 3: MCP->IP
        _unit(0.86 * x_p - 0.48 * y_p - 0.15 * z_p),  # bone 4: IP->TIP (palmar pad faces pen!)
    )
    for k, (pa, pb) in enumerate(((p0, p1), (p1, p2), (p2, p3))):
        bi = 2 + k
        z_b = _unit(pb - pa)
        dors_k = dors_th_seq[k]
        y_b = _unit(dors_k - np.dot(dors_k, z_b) * z_b)
        x_b = _unit(np.cross(y_b, z_b))
        origins[bi] = pa
        rots[bi] = np.column_stack((x_b, y_b, z_b))

    # Fingers II-V: bones 5..16
    for fi in range(4):
        base_j = 5 + fi * 4
        base_b = 5 + fi * 3
        q0, q1, q2, q3 = lms[base_j], lms[base_j + 1], lms[base_j + 2], lms[base_j + 3]
        u0 = _unit(q1 - q0)
        u1 = _unit(q2 - q1)
        u2 = _unit(q3 - q2)
        c_hinge = np.cross(u0, u1) + 0.6 * np.cross(u1, u2)
        cn = float(np.linalg.norm(c_hinge))
        x_fallback = _unit(x_p - np.dot(x_p, u0) * u0)
        if cn > 0.08:
            x_h = c_hinge / cn
            if float(np.dot(x_h, x_fallback)) < 0.0:
                x_h = -x_h
            w_h = float(np.clip((cn - 0.08) / 0.22, 0.0, 0.85))
            x_f = _unit((1.0 - w_h) * x_fallback + w_h * x_h)
        else:
            x_f = x_fallback

        for k, (pa, pb) in enumerate(((q0, q1), (q1, q2), (q2, q3))):
            bi = base_b + k
            z_b = _unit(pb - pa)
            x_b = _unit(x_f - np.dot(x_f, z_b) * z_b)
            y_b = _unit(np.cross(z_b, x_b))
            origins[bi] = pa
            rots[bi] = np.column_stack((x_b, y_b, z_b))

    return origins, rots


def compute_bone_dqs_for_pose(
    asset: HandRestAsset,
    landmarks_22: np.ndarray,
    palm_right: np.ndarray,
    palm_normal: np.ndarray,
    hand_length_m: float,
    hand_breadth_m: float,
    left_handed: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 17 rigid skinning dual quaternions (qr, qd) + bone centers in canonical right-hand space."""
    lms = landmarks_22.astype(np.float64).copy()
    pr = palm_right.astype(np.float64).copy()
    pn = palm_normal.astype(np.float64).copy()
    if left_handed:
        lms[:, 0] = -lms[:, 0]
        pr[0] = -pr[0]
        pn[0] = -pn[0]

    sx = hand_breadth_m / asset.ref_hand_breadth_m
    sy = hand_length_m / asset.ref_hand_length_m
    sz = hand_length_m / asset.ref_hand_length_m
    scale_vec = np.array([sx, sy, sz], dtype=np.float64)

    pose_orig, pose_rots = compute_pose_bone_frames_canonical(lms, pr, pn)

    qrs = np.zeros((NUM_BONES, 4), dtype=np.float64)
    qds = np.zeros((NUM_BONES, 4), dtype=np.float64)
    for b in range(NUM_BONES):
        o_rest_s = asset.rest_origins[b] * scale_vec
        R_rel = pose_rots[b] @ asset.rest_rots[b].T
        t_rel = pose_orig[b] - R_rel @ o_rest_s
        qr, qd = _rt_to_dq(R_rel, t_rel)
        qrs[b] = qr
        qds[b] = qd

    return qrs, qds, pose_orig


def pen_envelope_radius(s_along: np.ndarray, pen_radius_m: float, pen_length_m: float) -> np.ndarray:
    """Exact conservative upper envelope of Bloodshot's 5 rendered lathe pen parts (matches `handwriting_studio.blood`)."""
    s = np.asarray(s_along, dtype=np.float64)
    r = np.zeros_like(s, dtype=np.float64)
    r = np.where(s < 0.0080, pen_radius_m * 0.46 * np.clip(s / 0.0080, 0.0, 1.0), r)
    r = np.where((s >= 0.0080) & (s < 0.0129), pen_radius_m * (0.46 + 0.10 * (s - 0.0080) / 0.0049), r)
    r = np.where((s >= 0.0129) & (s < 0.01808), pen_radius_m * (0.56 + 0.28 * (s - 0.0129) / 0.00518), r)
    r = np.where((s >= 0.01808) & (s < 0.0215), pen_radius_m * (0.84 + 0.16 * (s - 0.01808) / 0.00342), r)
    r = np.where((s >= 0.0215) & (s < 0.02582), pen_radius_m * (1.00 + 0.071 * (s - 0.0215) / 0.00432), r)
    r = np.where((s >= 0.02582) & (s < 0.0395), pen_radius_m * (1.071 + 0.0204 * (s - 0.02582) / 0.01368), r)
    r = np.where((s >= 0.0395) & (s < 0.05318), pen_radius_m * (1.0914 - 0.0306 * (s - 0.0395) / 0.01368), r)
    r = np.where((s >= 0.05318) & (s < 0.0575), pen_radius_m * (1.0608 - 0.0608 * (s - 0.05318) / 0.00432), r)
    r = np.where((s >= 0.0575) & (s <= pen_length_m - 0.002), pen_radius_m * 1.00, r)
    return r


def exact_rendered_pen_radius_profile(
    s_along: np.ndarray,
    pen_radius_m: float,
    pen_length_m: float,
    pen_type: str = "ballpoint",
) -> np.ndarray:
    """Exact max outer radius of the 5 Bloodshot rendered lathe pen parts at axial coordinate `s` (meters)."""
    s = np.asarray(s_along, dtype=np.float64)
    out = np.zeros_like(s, dtype=np.float64)
    tip_len = 0.0085
    cone_len = 0.014
    grip_len = 0.036
    cap_len = 0.014
    body_len = (pen_length_m - (tip_len + cone_len + grip_len + cap_len)) if pen_length_m > 0.09 else 0.070

    if pen_type == "fountain":
        tip_prof = [(0.0, 0.0), (0.06, 0.04), (0.18, 0.22), (0.45, 0.55), (0.78, 0.85), (0.98, 1.0)]
    elif pen_type == "pencil":
        tip_prof = [(0.0, 0.0), (0.05, 0.03), (0.28, 0.30), (0.60, 0.65), (0.96, 1.0)]
    else:
        tip_prof = [(0.0, 0.0), (0.09, 0.04), (0.10, 0.09), (0.16, 0.18), (0.32, 0.45), (0.65, 0.78), (0.98, 1.0)]

    parts = [
        (0.0, tip_len, pen_radius_m * 0.46, tip_prof),
        (tip_len - 0.0005, cone_len, pen_radius_m, [(0.32, 0.0), (0.56, 0.35), (0.84, 0.72), (0.99, 0.96), (1.0, 1.0)]),
        (tip_len + cone_len - 0.001, grip_len, pen_radius_m * 1.02, [(0.98, 0.0), (1.05, 0.12), (1.07, 0.50), (1.04, 0.88), (0.98, 1.0)]),
        (tip_len + cone_len + grip_len - 0.0015, body_len, pen_radius_m, [(0.98, 0.0), (1.0, 0.06), (0.98, 0.88), (0.91, 1.0)]),
        (tip_len + cone_len + grip_len + body_len - 0.002, cap_len, pen_radius_m * 0.96, [(0.90, 0.0), (0.92, 0.45), (0.82, 0.78), (0.60, 0.96), (0.0, 1.0)]),
    ]
    for s0, length, r_scale, prof in parts:
        hs = np.array([h for _, h in prof], dtype=np.float64)
        rs = np.array([r for r, _ in prof], dtype=np.float64) * r_scale
        u = (s - s0) / length
        m = (u >= 0.0) & (u <= 1.0)
        if np.any(m):
            out[m] = np.maximum(out[m], np.interp(u[m], hs, rs))
    return out


def build_exact_pen_triangle_mesh(
    pen_tip: np.ndarray,
    pen_axis: np.ndarray,
    pen_right: np.ndarray,
    pen_radius_m: float,
    pen_length_m: float,
    pen_type: str = "ballpoint",
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the exact 5-part Bloodshot rendered lathe triangle mesh (tip, cone, grip, barrel, cap)."""
    y_ax = _unit(pen_axis.astype(np.float64))
    hx = pen_right.astype(np.float64) - np.dot(pen_right, y_ax) * y_ax
    x_ax = _unit(hx) if float(np.dot(hx, hx)) > 1e-12 else _unit(np.cross(y_ax, np.array([0.0, 0.0, 1.0])))
    z_ax = _unit(np.cross(x_ax, y_ax))

    tip_len = 0.0085
    cone_len = 0.014
    grip_len = 0.036
    cap_len = 0.014
    body_len = (pen_length_m - (tip_len + cone_len + grip_len + cap_len)) if pen_length_m > 0.09 else 0.070

    if pen_type == "fountain":
        tip_prof, tip_segs = [(0.0, 0.0), (0.06, 0.04), (0.18, 0.22), (0.45, 0.55), (0.78, 0.85), (0.98, 1.0), (0.0, 1.0)], 28
    elif pen_type == "pencil":
        tip_prof, tip_segs = [(0.0, 0.0), (0.05, 0.03), (0.28, 0.30), (0.60, 0.65), (0.96, 1.0), (0.0, 1.0)], 24
    else:
        tip_prof, tip_segs = [(0.0, 0.0), (0.09, 0.04), (0.10, 0.09), (0.16, 0.18), (0.32, 0.45), (0.65, 0.78), (0.98, 1.0), (0.0, 1.0)], 28

    parts = [
        (0.0, tip_len, pen_radius_m * 0.46, tip_prof, tip_segs),
        (tip_len - 0.0005, cone_len, pen_radius_m, [(0.0, 0.0), (0.32, 0.0), (0.56, 0.35), (0.84, 0.72), (0.99, 0.96), (1.0, 1.0), (0.0, 1.0)], 32),
        (tip_len + cone_len - 0.001, grip_len, pen_radius_m * 1.02, [(0.0, 0.0), (0.98, 0.0), (1.05, 0.12), (1.07, 0.50), (1.04, 0.88), (0.98, 1.0), (0.0, 1.0)], 32),
        (tip_len + cone_len + grip_len - 0.0015, body_len, pen_radius_m, [(0.0, 0.0), (0.98, 0.0), (1.0, 0.06), (0.98, 0.88), (0.91, 1.0), (0.0, 1.0)], 6 if pen_type == "pencil" else 32),
        (tip_len + cone_len + grip_len + body_len - 0.002, cap_len, pen_radius_m * 0.96, [(0.0, 0.0), (0.90, 0.0), (0.92, 0.45), (0.82, 0.78), (0.60, 0.96), (0.0, 1.0)], 24),
    ]

    verts_list: List[np.ndarray] = []
    tris_list: List[np.ndarray] = []
    v_offset = 0

    for s0, length, r_scale, prof, segs in parts:
        ang = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        n_rings = len(prof)
        ring_v = np.zeros((n_rings, segs, 3), dtype=np.float64)
        for ri, (rn, hn) in enumerate(prof):
            rr = rn * r_scale
            ss = s0 + hn * length
            ring_v[ri] = (
                pen_tip[None, :]
                + ss * y_ax[None, :]
                + (rr * ca)[:, None] * x_ax[None, :]
                + (rr * sa)[:, None] * z_ax[None, :]
            )
        verts_list.append(ring_v.reshape(-1, 3))
        part_tris = []
        for ri in range(n_rings - 1):
            r0 = v_offset + ri * segs
            r1 = v_offset + (ri + 1) * segs
            for si in range(segs):
                sn = (si + 1) % segs
                a, b, c, d = r0 + si, r0 + sn, r1 + sn, r1 + si
                part_tris.append((a, b, c))
                part_tris.append((a, c, d))
        tris_arr = np.asarray(part_tris, dtype=np.uint32)
        # Filter degenerate zero-area pole triangles
        p_all = ring_v.reshape(-1, 3)
        fn = np.cross(p_all[tris_arr[:, 1] - v_offset] - p_all[tris_arr[:, 0] - v_offset],
                      p_all[tris_arr[:, 2] - v_offset] - p_all[tris_arr[:, 0] - v_offset])
        valid = np.linalg.norm(fn, axis=1) > 1e-13
        tris_list.append(tris_arr[valid])
        v_offset += n_rings * segs

    return np.vstack(verts_list), np.vstack(tris_list)


def _ray_mesh_all_hits(orig: np.ndarray, d: np.ndarray, P: np.ndarray, tris: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Moller-Trumbore ray vs triangle mesh returning all hit triangle indices and distances `t`."""
    v0 = P[tris[:, 0]]
    e1 = P[tris[:, 1]] - v0
    e2 = P[tris[:, 2]] - v0
    pvec = np.cross(d[None, :], e2)
    det = np.sum(e1 * pvec, axis=1)
    idx = np.where(np.abs(det) > 1e-12)[0]
    if len(idx) == 0:
        return idx, np.empty(0, dtype=np.float64)
    inv_det = 1.0 / det[idx]
    tvec = orig[None, :] - v0[idx]
    u = np.sum(tvec * pvec[idx], axis=1) * inv_det
    m1 = (u >= -1e-7) & (u <= 1.0 + 1e-7)
    idx, tvec, inv_det, u = idx[m1], tvec[m1], inv_det[m1], u[m1]
    if len(idx) == 0:
        return idx, np.empty(0, dtype=np.float64)
    qvec = np.cross(tvec, e1[idx])
    v = np.sum(d[None, :] * qvec, axis=1) * inv_det
    m2 = (v >= -1e-7) & (u + v <= 1.0 + 1e-7)
    idx, qvec, inv_det = idx[m2], qvec[m2], inv_det[m2]
    if len(idx) == 0:
        return idx, np.empty(0, dtype=np.float64)
    t = np.sum(e2[idx] * qvec, axis=1) * inv_det
    return idx, t


def _closest_pt_on_tri_to_origin_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For (T, 2) 2D triangles, return barycentric coords (w0, w1, w2) minimizing distance to (0, 0)."""
    def _c2(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    ab = b - a
    bc = c - b
    ca = a - c
    c0 = _c2(ab, -a)
    c1 = _c2(bc, -b)
    c2 = _c2(ca, -c)
    area = _c2(ab, c - a)
    inside = (((c0 >= 0.0) & (c1 >= 0.0) & (c2 >= 0.0)) | ((c0 <= 0.0) & (c1 <= 0.0) & (c2 <= 0.0))) & (np.abs(area) > 1e-14)

    def _edge_t(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        pq = q - p
        return np.clip(-np.sum(p * pq, axis=1) / np.maximum(np.sum(pq * pq, axis=1), 1e-18), 0.0, 1.0)

    t01 = _edge_t(a, b)
    p01 = a + t01[:, None] * ab
    d01 = np.sum(p01 * p01, axis=1)
    t12 = _edge_t(b, c)
    p12 = b + t12[:, None] * bc
    d12 = np.sum(p12 * p12, axis=1)
    t20 = _edge_t(c, a)
    p20 = c + t20[:, None] * ca
    d20 = np.sum(p20 * p20, axis=1)

    best = np.argmin(np.stack([d01, d12, d20], axis=1), axis=1)
    w0 = np.where(best == 0, 1.0 - t01, np.where(best == 1, 0.0, t20))
    w1 = np.where(best == 0, t01, np.where(best == 1, 1.0 - t12, 0.0))
    w2 = 1.0 - w0 - w1
    if np.any(inside):
        inv_a = 1.0 / area[inside]
        w0[inside] = c1[inside] * inv_a
        w1[inside] = c2[inside] * inv_a
        w2[inside] = c0[inside] * inv_a
    return w0, w1, w2


def _seg_tri_intersect_batch(
    seg_p0: np.ndarray,
    seg_p1: np.ndarray,
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
) -> np.ndarray:
    """Vectorized exact segment-vs-triangle Moller-Trumbore intersection test for (M, 3) pairs."""
    d = seg_p1 - seg_p0
    e1 = tri_v1 - tri_v0
    e2 = tri_v2 - tri_v0
    pvec = np.cross(d, e2)
    det = np.sum(e1 * pvec, axis=1)
    valid = np.abs(det) > 1e-12
    hit = np.zeros(len(det), dtype=bool)
    if not np.any(valid):
        return hit
    inv_det = 1.0 / det[valid]
    tvec = seg_p0[valid] - tri_v0[valid]
    u = np.sum(tvec * pvec[valid], axis=1) * inv_det
    qvec = np.cross(tvec, e1[valid])
    v = np.sum(d[valid] * qvec, axis=1) * inv_det
    t = np.sum(e2[valid] * qvec, axis=1) * inv_det
    hit[valid] = (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1.0 + 1e-7) & (t >= -1e-7) & (t <= 1.0 + 1e-7)
    return hit


def _pt_tri_dist_sq_batch(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """Vectorized Ericson ClosestPtPointTriangle squared Euclidean distance for (M, 3) pairs."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.sum(ab * ap, axis=1)
    d2 = np.sum(ac * ap, axis=1)
    bp = p - b
    d3 = np.sum(ab * bp, axis=1)
    d4 = np.sum(ac * bp, axis=1)
    cp = p - c
    d5 = np.sum(ab * cp, axis=1)
    d6 = np.sum(ac * cp, axis=1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = 1.0 / np.maximum(va + vb + vc, 1e-18)
    v_b = vb * denom
    w_b = vc * denom
    q = a + v_b[:, None] * ab + w_b[:, None] * ac
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    q = np.where(m_a[:, None], a, q)
    m_b = (d3 >= 0.0) & (d4 <= d3)
    q = np.where(m_b[:, None], b, q)
    m_c = (d6 >= 0.0) & (d5 <= d6)
    q = np.where(m_c[:, None], c, q)
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    t_ab = d1 / np.maximum(d1 - d3, 1e-18)
    q = np.where(m_ab[:, None], a + t_ab[:, None] * ab, q)
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    t_ac = d2 / np.maximum(d2 - d6, 1e-18)
    q = np.where(m_ac[:, None], a + t_ac[:, None] * ac, q)
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    t_bc = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-18)
    q = np.where(m_bc[:, None], b + t_bc[:, None] * (c - b), q)
    diff = p - q
    return np.sum(diff * diff, axis=1)


def _seg_seg_dist_sq_batch(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> np.ndarray:
    """Vectorized Ericson ClosestPtSegmentSegment squared Euclidean distance for (M, 3) pairs."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = np.sum(d1 * d1, axis=1)
    e = np.sum(d2 * d2, axis=1)
    f = np.sum(d2 * r, axis=1)
    c = np.sum(d1 * r, axis=1)
    b = np.sum(d1 * d2, axis=1)
    denom = a * e - b * b
    s = np.where(denom > 1e-16, np.clip((b * f - c * e) / np.maximum(denom, 1e-16), 0.0, 1.0), 0.0)
    t = (b * s + f) / np.maximum(e, 1e-16)
    t_lo = t < 0.0
    t_hi = t > 1.0
    t = np.clip(t, 0.0, 1.0)
    s = np.where(t_lo, np.clip(-c / np.maximum(a, 1e-16), 0.0, 1.0), s)
    s = np.where(t_hi, np.clip((b - c) / np.maximum(a, 1e-16), 0.0, 1.0), s)
    c1 = p1 + s[:, None] * d1
    c2 = p2 + t[:, None] * d2
    diff = c1 - c2
    return np.sum(diff * diff, axis=1)


def exact_tri_mesh_min_distance(
    P_a: np.ndarray,
    tris_a: np.ndarray,
    P_b: np.ndarray,
    tris_b: np.ndarray,
) -> float:
    """Exact 3D minimum Euclidean surface-to-surface distance (meters) between two non-intersecting triangle meshes."""
    if len(tris_a) == 0 or len(tris_b) == 0:
        return 999.0
    va = P_a[tris_a]  # (Na, 3, 3)
    vb = P_b[tris_b]  # (Nb, 3, 3)
    a_min, a_max = va.min(axis=1), va.max(axis=1)
    b_min, b_max = vb.min(axis=1), vb.max(axis=1)

    # Fast exact vertex-vertex upper bound for aggressive AABB pruning
    ua = np.unique(tris_a)
    ub_v = np.unique(tris_b)
    d_vv = np.linalg.norm(P_a[ua][:, None, :] - P_b[ub_v][None, :, :], axis=2)
    ub = float(np.min(d_vv))

    dx = np.maximum(0.0, np.maximum(a_min[:, None, 0] - b_max[None, :, 0], b_min[None, :, 0] - a_max[:, None, 0]))
    dy = np.maximum(0.0, np.maximum(a_min[:, None, 1] - b_max[None, :, 1], b_min[None, :, 1] - a_max[:, None, 1]))
    dz = np.maximum(0.0, np.maximum(a_min[:, None, 2] - b_max[None, :, 2], b_min[None, :, 2] - a_max[:, None, 2]))
    lb = np.sqrt(dx * dx + dy * dy + dz * dz)
    ia, ib = np.where(lb <= ub + 1e-6)
    if len(ia) == 0:
        return ub

    A0, A1, A2 = va[ia, 0], va[ia, 1], va[ia, 2]
    B0, B1, B2 = vb[ib, 0], vb[ib, 1], vb[ib, 2]
    d2 = np.minimum.reduce(
        [
            _pt_tri_dist_sq_batch(A0, B0, B1, B2),
            _pt_tri_dist_sq_batch(A1, B0, B1, B2),
            _pt_tri_dist_sq_batch(A2, B0, B1, B2),
            _pt_tri_dist_sq_batch(B0, A0, A1, A2),
            _pt_tri_dist_sq_batch(B1, A0, A1, A2),
            _pt_tri_dist_sq_batch(B2, A0, A1, A2),
            _seg_seg_dist_sq_batch(A0, A1, B0, B1),
            _seg_seg_dist_sq_batch(A0, A1, B1, B2),
            _seg_seg_dist_sq_batch(A0, A1, B2, B0),
            _seg_seg_dist_sq_batch(A1, A2, B0, B1),
            _seg_seg_dist_sq_batch(A1, A2, B1, B2),
            _seg_seg_dist_sq_batch(A1, A2, B2, B0),
            _seg_seg_dist_sq_batch(A2, A0, B0, B1),
            _seg_seg_dist_sq_batch(A2, A0, B1, B2),
            _seg_seg_dist_sq_batch(A2, A0, B2, B0),
        ]
    )
    return float(np.sqrt(min(ub * ub, float(np.min(d2)))))


def count_tri_tri_intersections(
    P_a: np.ndarray,
    tris_a: np.ndarray,
    P_b: np.ndarray,
    tris_b: np.ndarray,
) -> int:
    """Exact triangle-triangle intersection counter using AABB broadphase + 6-edge Moller-Trumbore."""
    if len(tris_a) == 0 or len(tris_b) == 0:
        return 0
    va = P_a[tris_a]  # (Na, 3, 3)
    vb = P_b[tris_b]  # (Nb, 3, 3)
    a_min, a_max = va.min(axis=1), va.max(axis=1)
    b_min, b_max = vb.min(axis=1), vb.max(axis=1)

    # Mesh-level AABB cull of A against B's overall box
    b_lo, b_hi = b_min.min(axis=0), b_max.max(axis=0)
    keep_a = np.all((a_max >= b_lo[None, :]) & (a_min <= b_hi[None, :]), axis=1)
    idx_a = np.where(keep_a)[0]
    if len(idx_a) == 0:
        return 0

    # Pairwise AABB broadphase
    am_lo, am_hi = a_min[idx_a], a_max[idx_a]
    ov = (
        (am_hi[:, None, 0] >= b_min[None, :, 0]) & (am_lo[:, None, 0] <= b_max[None, :, 0])
        & (am_hi[:, None, 1] >= b_min[None, :, 1]) & (am_lo[:, None, 1] <= b_max[None, :, 1])
        & (am_hi[:, None, 2] >= b_min[None, :, 2]) & (am_lo[:, None, 2] <= b_max[None, :, 2])
    )
    pa_loc, pb = np.where(ov)
    if len(pa_loc) == 0:
        return 0
    pa = idx_a[pa_loc]

    A0, A1, A2 = va[pa, 0], va[pa, 1], va[pa, 2]
    B0, B1, B2 = vb[pb, 0], vb[pb, 1], vb[pb, 2]

    hit = (
        _seg_tri_intersect_batch(A0, A1, B0, B1, B2)
        | _seg_tri_intersect_batch(A1, A2, B0, B1, B2)
        | _seg_tri_intersect_batch(A2, A0, B0, B1, B2)
        | _seg_tri_intersect_batch(B0, B1, A0, A1, A2)
        | _seg_tri_intersect_batch(B1, B2, A0, A1, A2)
        | _seg_tri_intersect_batch(B2, B0, A0, A1, A2)
    )
    return int(np.sum(hit))


def evaluate_pen_mesh_intersection(
    positions: np.ndarray,
    tris: np.ndarray,
    pen_tip: np.ndarray,
    pen_axis: np.ndarray,
    pen_right: np.ndarray,
    pen_radius_m: float,
    pen_length_m: float,
    pen_type: str = "ballpoint",
    run_exact_tri_tri: bool = True,
) -> Dict:
    """Independent triangle-level quantification of hand-vs-rendered-pen intersection & clearance.

    Checks:
      1. Exact pen-centerline ray-cast through hand triangles (`axis_hit_tris`, `axis_inside_mm`).
      2. Continuous minimum signed distance of EVERY hand triangle (interior + edges + vertices)
         to the exact 5-part rendered Bloodshot pen profile (`penetrating_tris`, `min_tri_signed_dist_mm`).
      3. Web-saddle region (`s in [60, 125] mm`) continuous triangle clearance (`web_min_signed_dist_mm`).
      4. Optional exact Moller triangle-triangle intersection against the exact 5-part Bloodshot
         rendered pen lathe mesh (`tri_tri_intersecting_pairs`).
      5. Vertex-only signed clearance for direct comparison against triangle-level truth.
    """
    ax = _unit(pen_axis.astype(np.float64))
    e2_raw = pen_right.astype(np.float64) - np.dot(pen_right, ax) * ax
    e2 = _unit(e2_raw) if float(np.dot(e2_raw, e2_raw)) > 1e-12 else _unit(np.cross(ax, np.array([0.0, 0.0, 1.0])))
    e3 = _unit(np.cross(ax, e2))

    # 1. Pen centerline ray through hand mesh
    _, hit_t = _ray_mesh_all_hits(pen_tip, ax, positions, tris)
    hit_t = np.sort(hit_t[(hit_t >= 0.001) & (hit_t <= pen_length_m - 0.002)])
    axis_inside_mm = 0.0
    if len(hit_t) >= 2:
        axis_inside_mm = float(sum(hit_t[2 * i + 1] - hit_t[2 * i] for i in range(len(hit_t) // 2))) * 1e3

    # 2. Continuous triangle closest-point to pen axis vs exact rendered pen profile
    rel = positions - pen_tip[None, :]
    s_v = rel @ ax
    xy_v = np.column_stack([rel @ e2, rel @ e3])
    w0, w1, w2 = _closest_pt_on_tri_to_origin_2d(xy_v[tris[:, 0]], xy_v[tris[:, 1]], xy_v[tris[:, 2]])
    p_xy = w0[:, None] * xy_v[tris[:, 0]] + w1[:, None] * xy_v[tris[:, 1]] + w2[:, None] * xy_v[tris[:, 2]]
    p_s = w0 * s_v[tris[:, 0]] + w1 * s_v[tris[:, 1]] + w2 * s_v[tris[:, 2]]
    p_r = np.linalg.norm(p_xy, axis=1)
    r_act = exact_rendered_pen_radius_profile(p_s, pen_radius_m, pen_length_m, pen_type)
    in_span = (p_s >= 0.002) & (p_s <= pen_length_m - 0.002)
    tri_signed_mm = (p_r - r_act) * 1e3

    pen_tris = int(np.sum(in_span & (tri_signed_mm < 0.0)))
    min_tri_signed_mm = float(np.min(tri_signed_mm[in_span])) if np.any(in_span) else 999.0

    # Web-saddle zone (s in [60, 125] mm)
    web_span = (p_s >= 0.060) & (p_s <= min(0.125, pen_length_m - 0.002))
    web_min_signed_mm = float(np.min(tri_signed_mm[web_span])) if np.any(web_span) else 999.0

    # 3. Vertex-only comparison against exact rendered pen profile
    r_v = np.linalg.norm(xy_v, axis=1)
    r_v_act = exact_rendered_pen_radius_profile(s_v, pen_radius_m, pen_length_m, pen_type)
    v_in = (s_v >= 0.002) & (s_v <= pen_length_m - 0.002)
    v_signed_mm = (r_v - r_v_act) * 1e3
    pen_verts = int(np.sum(v_in & (v_signed_mm < 0.0)))
    min_vert_signed_mm = float(np.min(v_signed_mm[v_in])) if np.any(v_in) else 999.0

    # 4. Exact triangle-triangle intersection vs exact 5-part rendered pen lathe mesh
    tri_tri_pairs = 0
    if run_exact_tri_tri:
        # Broadphase: keep only hand triangles whose closest radial distance to pen axis is within max pen radius + 2 mm
        cand_mask = in_span & (p_r <= pen_radius_m * 1.15 + 0.002)
        cand_tris = tris[cand_mask]
        if len(cand_tris) > 0:
            pen_P, pen_tris_mesh = build_exact_pen_triangle_mesh(
                pen_tip, ax, e2, pen_radius_m, pen_length_m, pen_type
            )
            tri_tri_pairs = count_tri_tri_intersections(positions, cand_tris, pen_P, pen_tris_mesh)

    return {
        "axis_hit_tris": int(len(hit_t)),
        "axis_inside_mm": round(axis_inside_mm, 4),
        "penetrating_tris": pen_tris,
        "min_tri_signed_dist_mm": round(min_tri_signed_mm, 4),
        "web_min_signed_dist_mm": round(web_min_signed_mm, 4),
        "tri_tri_intersecting_pairs": tri_tri_pairs,
        "vertex_penetrating_count": pen_verts,
        "min_vert_signed_dist_mm": round(min_vert_signed_mm, 4),
    }


def evaluate_mesh_seam_integrity(asset: HandRestAsset, mesh: PosedHandMesh) -> Dict:
    """Actually measure posed wrist-seam, UV-seam, and nail-boundary geometric continuity (M1)."""
    from collections import Counter

    w = asset.weld_ids
    P = mesh.positions
    N = mesh.normals

    def _open_directed_edges(tris: np.ndarray) -> set:
        c: Counter = Counter()
        for a, b, d in tris:
            wa, wb, wd = int(w[a]), int(w[b]), int(w[d])
            c[(wa, wb)] += 1
            c[(wb, wd)] += 1
            c[(wd, wa)] += 1
        return {(u, v) for (u, v), cnt in c.items() if c[(v, u)] == 0}

    be_fa = _open_directed_edges(mesh.tris_forearm)
    be_hd = _open_directed_edges(mesh.tris_hand)
    be_nl = _open_directed_edges(mesh.tris_nails)

    fa_matched = {(u, v) for (u, v) in be_fa if (v, u) in be_hd}
    unmatched_wrist_edges = len(be_fa - fa_matched)
    hd_nail_border_edges = be_hd - {(v, u) for (u, v) in fa_matched}

    fa_vi = set(np.unique(mesh.tris_forearm).tolist())
    hd_vi = set(np.unique(mesh.tris_hand).tolist())
    fa_by_w: Dict[int, List[int]] = {}
    hd_by_w: Dict[int, List[int]] = {}
    for vi in fa_vi:
        fa_by_w.setdefault(int(w[vi]), []).append(vi)
    for vi in hd_vi:
        hd_by_w.setdefault(int(w[vi]), []).append(vi)

    shared_wids = sorted(set(fa_by_w.keys()) & set(hd_by_w.keys()))
    wrist_max_pos_mm = 0.0
    wrist_max_nrm_deg = 0.0
    wrist_distinct_pairs = 0
    for wid in shared_wids:
        for fi in fa_by_w[wid]:
            for hi in hd_by_w[wid]:
                if fi != hi:
                    wrist_distinct_pairs += 1
                dp = float(np.linalg.norm(P[fi] - P[hi])) * 1e3
                dn = float(np.rad2deg(np.arccos(np.clip(float(np.dot(N[fi], N[hi])), -1.0, 1.0))))
                wrist_max_pos_mm = max(wrist_max_pos_mm, dp)
                wrist_max_nrm_deg = max(wrist_max_nrm_deg, dn)

    # Measure ALL UV-split vertex pairs across entire skin mesh sharing a weld_id
    all_by_w: Dict[int, List[int]] = {}
    for vi in range(asset.num_verts):
        if asset.part_ids[vi] <= 1:
            all_by_w.setdefault(int(w[vi]), []).append(vi)
    uv_max_pos_mm = 0.0
    uv_max_nrm_deg = 0.0
    uv_split_pairs = 0
    for vlist in all_by_w.values():
        if len(vlist) > 1:
            v0 = vlist[0]
            for vk in vlist[1:]:
                uv_split_pairs += 1
                uv_max_pos_mm = max(uv_max_pos_mm, float(np.linalg.norm(P[v0] - P[vk])) * 1e3)
                uv_max_nrm_deg = max(
                    uv_max_nrm_deg,
                    float(np.rad2deg(np.arccos(np.clip(float(np.dot(N[v0], N[vk])), -1.0, 1.0)))),
                )

    # Measure posed topological nail boundary vertices vs hand nail-bed border vertices
    nl_bnd_w = {u for (u, v) in be_nl} | {v for (u, v) in be_nl}
    hd_nl_w = {u for (u, v) in hd_nail_border_edges} | {v for (u, v) in hd_nail_border_edges}
    nl_bnd_vi = [i for i in np.unique(mesh.tris_nails).tolist() if int(w[i]) in nl_bnd_w]
    hd_nl_vi = [i for i in hd_vi if int(w[i]) in hd_nl_w]
    hd_nl_P = P[hd_nl_vi]
    nail_bnd_dists = [float(np.min(np.linalg.norm(hd_nl_P - P[ni][None, :], axis=1))) * 1e3 for ni in nl_bnd_vi]

    # Check degenerate / non-finite triangles across all 3 submeshes
    all_tris = np.vstack([mesh.tris_forearm, mesh.tris_hand, mesh.tris_nails])
    areas = 0.5 * np.linalg.norm(
        np.cross(P[all_tris[:, 1]] - P[all_tris[:, 0]], P[all_tris[:, 2]] - P[all_tris[:, 0]]), axis=1
    )
    finite_ok = bool(np.all(np.isfinite(P)) and np.all(np.isfinite(N)))
    degen_tris = int(np.sum(areas <= 1e-12))

    return {
        "shared_wrist_weld_ids": len(shared_wids),
        "shared_wrist_vert_indices": len(fa_vi & hd_vi),
        "wrist_uv_split_pairs": wrist_distinct_pairs,
        "unmatched_wrist_edges": unmatched_wrist_edges,
        "wrist_seam_max_pos_diff_mm": round(wrist_max_pos_mm, 6),
        "wrist_seam_max_nrm_deg": round(wrist_max_nrm_deg, 6),
        "uv_split_pairs": uv_split_pairs,
        "uv_seam_max_pos_diff_mm": round(uv_max_pos_mm, 6),
        "uv_seam_max_nrm_deg": round(uv_max_nrm_deg, 6),
        "nail_boundary_verts": len(nl_bnd_vi),
        "posed_nail_bnd_median_mm": round(float(np.median(nail_bnd_dists)), 4) if nail_bnd_dists else 999.0,
        "posed_nail_bnd_p95_mm": round(float(np.percentile(nail_bnd_dists, 95)), 4) if nail_bnd_dists else 999.0,
        "posed_nail_bnd_max_mm": round(float(np.max(nail_bnd_dists)), 4) if nail_bnd_dists else 999.0,
        "finite_ok": finite_ok,
        "degenerate_tris": degen_tris,
    }


def deform_hand_mesh(
    asset: HandRestAsset,
    landmarks_22: np.ndarray,
    palm_right: np.ndarray,
    palm_normal: np.ndarray,
    pen_tip: np.ndarray,
    pen_axis: np.ndarray,
    pen_radius_m: float,
    pen_length_m: float,
    hand_length_m: float,
    hand_breadth_m: float,
    left_handed: bool = False,
    vertex_clearance_m: float = 0.00014,
    tri_min_clearance_m: float = 0.00010,
    tri_chord_iters: int = 4,
) -> PosedHandMesh:
    """Deform canonical rest hand+forearm+nails using DQS + triangle-chord-safe pen/paper conformity."""
    qrs, qds, pose_orig = compute_bone_dqs_for_pose(
        asset=asset,
        landmarks_22=landmarks_22,
        palm_right=palm_right,
        palm_normal=palm_normal,
        hand_length_m=hand_length_m,
        hand_breadth_m=hand_breadth_m,
        left_handed=left_handed,
    )

    sx = hand_breadth_m / asset.ref_hand_breadth_m
    sy = hand_length_m / asset.ref_hand_length_m
    sz = hand_length_m / asset.ref_hand_length_m
    P0 = asset.rest_pos * np.array([[sx, sy, sz]], dtype=np.float64)

    # Vectorized Dual-Quaternion Skinning (4 influences per vertex with antipodal sign alignment!)
    bi = asset.bone_indices  # (N, 4)
    bw = asset.bone_weights  # (N, 4)

    qr0 = qrs[bi[:, 0]]  # (N, 4) reference quaternion per vertex
    qd0 = qds[bi[:, 0]]
    br = bw[:, 0:1] * qr0
    bd = bw[:, 0:1] * qd0

    for slot in range(1, 4):
        w_s = bw[:, slot : slot + 1]
        qr_s = qrs[bi[:, slot]]
        qd_s = qds[bi[:, slot]]
        # Antipodal hemisphere alignment against primary influence qr0
        dots = np.sum(qr0 * qr_s, axis=1, keepdims=True)
        sign = np.where(dots < 0.0, -1.0, 1.0)
        br += (w_s * sign) * qr_s
        bd += (w_s * sign) * qd_s

    inv_len = 1.0 / np.maximum(np.linalg.norm(br, axis=1, keepdims=True), 1e-12)
    br *= inv_len
    bd *= inv_len
    # Orthogonalize dual part against real part: qd <- qd - dot(qr, qd) * qr
    bd -= np.sum(br * bd, axis=1, keepdims=True) * br

    # Apply unit dual quaternion (br, bd) to point P0:
    #   R(p) = p + 2 * cross(r_v, cross(r_v, p) + r_w * p)
    #   t    = 2 * (r_w * d_v - d_w * r_v + cross(r_v, d_v))
    rw = br[:, 0:1]
    rv = br[:, 1:4]
    dw = bd[:, 0:1]
    dv = bd[:, 1:4]

    t_vec = 2.0 * (rw * dv - dw * rv + np.cross(rv, dv))
    p_rot = P0 + 2.0 * np.cross(rv, np.cross(rv, P0) + rw * P0)
    P = p_rot + t_vec

    # ── Analytic Soft-Tissue Contact Conformity (in canonical right-hand space) ──
    tip_c = pen_tip.astype(np.float64).copy()
    ax_c = _unit(pen_axis.astype(np.float64).copy())
    if left_handed:
        tip_c[0] = -tip_c[0]
        ax_c[0] = -ax_c[0]

    # 1a. Pass 1: Vertex-level soft-tissue pad conformity against exact upper envelope of Bloodshot's 5-part pen
    rel_pen = P - tip_c[None, :]
    s_along = np.sum(rel_pen * ax_c[None, :], axis=1)
    proj = tip_c[None, :] + s_along[:, None] * ax_c[None, :]
    radial = P - proj
    r_dist = np.linalg.norm(radial, axis=1)
    r_local_pen = pen_envelope_radius(s_along, pen_radius_m, pen_length_m)
    r_clear = r_local_pen + float(vertex_clearance_m)

    lms_c = landmarks_22.astype(np.float64).copy()
    pn_c = palm_normal.astype(np.float64).copy()
    if left_handed:
        lms_c[:, 0] = -lms_c[:, 0]
        pn_c[0] = -pn_c[0]
    bone_mids = np.zeros((NUM_BONES, 3), dtype=np.float64)
    bone_mids[0] = 0.5 * (lms_c[0] + lms_c[21])
    bone_mids[1] = 0.5 * (lms_c[0] + lms_c[9]) - 0.012 * _unit(pn_c)
    bone_end_pairs = [
        (1, 2), (2, 3), (3, 4),
        (5, 6), (6, 7), (7, 8),
        (9, 10), (10, 11), (11, 12),
        (13, 14), (14, 15), (15, 16),
        (17, 18), (18, 19), (19, 20),
    ]
    for idx_b, (ja, jb) in enumerate(bone_end_pairs):
        bone_mids[2 + idx_b] = 0.5 * (lms_c[ja] + lms_c[jb])

    in_span = (s_along >= 0.002) & (s_along <= pen_length_m - 0.002)
    pen_hit = in_span & (r_dist < r_clear)
    if np.any(pen_hit):
        b_mid = bone_mids[bi[:, 0]]
        b_rel = b_mid - proj
        b_rel -= np.sum(b_rel * ax_c[None, :], axis=1, keepdims=True) * ax_c[None, :]
        b_dir = b_rel / np.maximum(np.linalg.norm(b_rel, axis=1, keepdims=True), 1e-9)
        r_dir = radial / np.maximum(r_dist[:, None], 1e-9)
        # Smooth purely radial outward pad conformity (zero discontinuous lateral snap / chord shear!)
        w_r = np.clip((r_dist[:, None] - 0.0005) / 0.0015, 0.0, 1.0)
        blended = w_r * r_dir + (1.0 - w_r) * b_dir
        out_dir = blended / np.maximum(np.linalg.norm(blended, axis=1, keepdims=True), 1e-9)
        P[pen_hit] = proj[pen_hit] + r_clear[pen_hit, None] * out_dir[pen_hit]

    # 1b. Pass 2: Exact triangle-chord safety guarantee (matches `handwriting_studio.blood` line-for-line!)
    # Locally lifts ONLY vertices belonging to triangles whose chord/interior dips inside
    # `pen_envelope_radius(p_s) + tri_min_clearance_m` (indexed by `weld_ids` so UV/wrist seams stay 0.0 mm!).
    if tri_chord_iters > 0 and tri_min_clearance_m > 0.0:
        hint = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(ax_c[0]) < 0.85 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        e2 = _unit(hint - np.dot(hint, ax_c) * ax_c)
        e3 = _unit(np.cross(ax_c, e2))
        tris_chk = np.vstack([asset.tris_hand, asset.tris_nails])
        r_broad = pen_radius_m * 1.15 + 0.003
        for _ in range(int(tri_chord_iters)):
            rel_t = P - tip_c[None, :]
            s_t = rel_t @ ax_c
            xy_t = np.column_stack([rel_t @ e2, rel_t @ e3])
            r_t = np.linalg.norm(xy_t, axis=1)
            t0, t1, t2 = tris_chk[:, 0], tris_chk[:, 1], tris_chk[:, 2]
            s_lo = np.minimum(np.minimum(s_t[t0], s_t[t1]), s_t[t2])
            s_hi = np.maximum(np.maximum(s_t[t0], s_t[t1]), s_t[t2])
            r_lo = np.minimum(np.minimum(r_t[t0], r_t[t1]), r_t[t2])
            cand = (s_hi >= 0.002) & (s_lo <= pen_length_m - 0.002) & (r_lo < r_broad)
            if not np.any(cand):
                break
            ct = tris_chk[cand]
            w0, w1, w2 = _closest_pt_on_tri_to_origin_2d(xy_t[ct[:, 0]], xy_t[ct[:, 1]], xy_t[ct[:, 2]])
            p_xy = w0[:, None] * xy_t[ct[:, 0]] + w1[:, None] * xy_t[ct[:, 1]] + w2[:, None] * xy_t[ct[:, 2]]
            p_s = w0 * s_t[ct[:, 0]] + w1 * s_t[ct[:, 1]] + w2 * s_t[ct[:, 2]]
            p_r = np.linalg.norm(p_xy, axis=1)
            r_req = pen_envelope_radius(p_s, pen_radius_m, pen_length_m) + float(tri_min_clearance_m)
            bad = (p_s >= 0.002) & (p_s <= pen_length_m - 0.002) & (p_r < r_req)
            if not np.any(bad):
                break
            deficit = (r_req[bad] - p_r[bad]) + 2.0e-5
            weld_push = np.zeros(asset.num_welds, dtype=np.float64)
            bt = ct[bad]
            for c_i in range(3):
                np.maximum.at(weld_push, asset.weld_ids[bt[:, c_i]], deficit)
            v_push = weld_push[asset.weld_ids]
            pm = v_push > 0.0
            if np.any(pm):
                proj_pm = tip_c[None, :] + s_t[pm, None] * ax_c[None, :]
                rad_pm = P[pm] - proj_pm
                rd_pm = np.linalg.norm(rad_pm, axis=1)
                rdir_pm = rad_pm / np.maximum(rd_pm[:, None], 1e-9)
                P[pm] = proj_pm + (rd_pm + v_push[pm])[:, None] * rdir_pm

    # 2. Paper plane soft-tissue cushion floor (y >= 0.08 mm strictly -> 0 paper interpenetration, flush ulnar support)
    y_floor = 0.00008
    y_soft = 0.00100
    low = P[:, 1] < y_soft
    if np.any(low):
        yl = P[low, 1]
        t_c = np.clip((y_soft - yl) / (y_soft - y_floor), 0.0, 2.0)
        P[low, 1] = np.maximum(yl, y_floor + 0.00010 * np.maximum(0.0, 1.0 - 0.5 * t_c) ** 2)
        P[low, 1] = np.maximum(P[low, 1], y_floor)

    # Mirror back X for left-handed writers & flip triangle winding!
    if left_handed:
        P[:, 0] = -P[:, 0]
        tris_fa = asset.tris_forearm[:, [0, 2, 1]].copy()
        tris_hd = asset.tris_hand[:, [0, 2, 1]].copy()
        tris_nl = asset.tris_nails[:, [0, 2, 1]].copy()
    else:
        tris_fa = asset.tris_forearm
        tris_hd = asset.tris_hand
        tris_nl = asset.tris_nails

    # Recompute exact smooth welded vertex normals (0° discontinuity across wrist & UV seams!)
    weld_nrm = np.zeros((asset.num_welds, 3), dtype=np.float64)
    for arr in (tris_fa, tris_hd, tris_nl):
        p0 = P[arr[:, 0]]
        p1 = P[arr[:, 1]]
        p2 = P[arr[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        for c in range(3):
            np.add.at(weld_nrm, asset.weld_ids[arr[:, c]], fn)
    weld_nrm /= np.maximum(np.linalg.norm(weld_nrm, axis=1, keepdims=True), 1e-12)
    N = weld_nrm[asset.weld_ids]

    return PosedHandMesh(
        positions=P,
        normals=N,
        uvs=asset.uvs,
        part_ids=asset.part_ids,
        tris_forearm=tris_fa,
        tris_hand=tris_hd,
        tris_nails=tris_nl,
        bone_dq_real=qrs.astype(np.float32),
        bone_dq_dual=qds.astype(np.float32),
    )


def evaluate_surface_metrics(
    asset: HandRestAsset,
    rig: RigTimeline,
    pen_radius_m: float,
    pen_length_m: float,
    hand_length_m: float,
    hand_breadth_m: float,
    pen_type: str = "ballpoint",
    frame_stride: int = 1,
    exact_tri_tri_stride: int = 5,
) -> Dict:
    """Measure independent rendered-surface & triangle-level checks (M1, M2, M3, M4) across a rig timeline."""
    left_handed = rig.handedness == "left"
    grip = rig.grip
    active_digits = ("thumb", "index", "middle", "ring") if grip == "dynamic_quadrupod" else ("thumb", "index", "middle")
    digit_bone_map = {
        "thumb": (3, 4),
        "index": (6, 7),
        "middle": (9, 10),
        "ring": (12, 13),
        "pinky": (15, 16),
    }

    digit_vert_masks = {}
    digit_nail_masks = {}
    for d, bs in digit_bone_map.items():
        w_tot = np.zeros(asset.num_verts, dtype=np.float64)
        for b in bs:
            for s in range(4):
                w_tot += np.where(asset.bone_indices[:, s] == b, asset.bone_weights[:, s], 0.0)
        digit_vert_masks[d] = (asset.part_ids == 1) & (w_tot > 0.65)
        digit_nail_masks[d] = (asset.part_ids == 2) & (w_tot > 0.65)

    min_y_all_mm = 1e9
    down_min_ys_mm: List[float] = []
    up_min_ys_mm: List[float] = []
    up_high_min_ys_mm: List[float] = []
    down_low_bones: Dict[int, int] = {}
    paper_pen_verts_total = 0

    min_pen_vert_signed_mm = 1e9
    pen_pen_verts_total = 0
    min_pen_tri_signed_mm = 1e9
    pen_tri_frames = 0
    max_pen_tris_in_frame = 0
    axis_hit_frames = 0
    max_axis_inside_mm = 0.0
    tri_tri_frames_checked = 0
    tri_tri_hit_frames = 0
    max_tri_tri_pairs = 0
    web_min_signed_mm = 1e9
    web_gaps_mm: List[float] = []

    digit_gaps_mm: Dict[str, List[float]] = {d: [] for d in active_digits}
    digit_tri_gaps_mm: Dict[str, List[float]] = {d: [] for d in active_digits}
    digit_exact_mesh_gaps_mm: Dict[str, List[float]] = {d: [] for d in active_digits}
    digit_nail_gaps_mm: Dict[str, List[float]] = {d: [] for d in active_digits}
    lm_surface_dists_mm: List[float] = []

    # Actually measured M1 accumulators across posed frames
    m1_max_wrist_pos_mm = 0.0
    m1_max_wrist_nrm_deg = 0.0
    m1_max_uv_pos_mm = 0.0
    m1_max_uv_nrm_deg = 0.0
    m1_max_nail_bnd_med_mm = 0.0
    m1_max_nail_bnd_p95_mm = 0.0
    m1_max_nail_bnd_max_mm = 0.0
    m1_unmatched_wrist_edges = 0
    m1_degen_tris_total = 0
    m1_finite_all = True
    m1_sample_meta: Dict = {}

    frames_checked = rig.frames[:: max(1, frame_stride)]
    for fi_idx, fr in enumerate(frames_checked):
        mesh = deform_hand_mesh(
            asset=asset,
            landmarks_22=fr.landmarks,
            palm_right=fr.palm_right,
            palm_normal=fr.palm_normal,
            pen_tip=fr.pen_tip,
            pen_axis=fr.pen_axis,
            pen_radius_m=pen_radius_m,
            pen_length_m=pen_length_m,
            hand_length_m=hand_length_m,
            hand_breadth_m=hand_breadth_m,
            left_handed=left_handed,
        )
        P = mesh.positions
        tris_all = np.vstack([mesh.tris_forearm, mesh.tris_hand, mesh.tris_nails])

        # M1: Real posed seam & nail-boundary measurement (sampled every 10 frames + first/last)
        if fi_idx == 0 or fi_idx == len(frames_checked) - 1 or (fi_idx % 10 == 0):
            s_m1 = evaluate_mesh_seam_integrity(asset, mesh)
            m1_sample_meta = s_m1
            m1_unmatched_wrist_edges = max(m1_unmatched_wrist_edges, s_m1["unmatched_wrist_edges"])
            m1_max_wrist_pos_mm = max(m1_max_wrist_pos_mm, s_m1["wrist_seam_max_pos_diff_mm"])
            m1_max_wrist_nrm_deg = max(m1_max_wrist_nrm_deg, s_m1["wrist_seam_max_nrm_deg"])
            m1_max_uv_pos_mm = max(m1_max_uv_pos_mm, s_m1["uv_seam_max_pos_diff_mm"])
            m1_max_uv_nrm_deg = max(m1_max_uv_nrm_deg, s_m1["uv_seam_max_nrm_deg"])
            m1_max_nail_bnd_med_mm = max(m1_max_nail_bnd_med_mm, s_m1["posed_nail_bnd_median_mm"])
            m1_max_nail_bnd_p95_mm = max(m1_max_nail_bnd_p95_mm, s_m1["posed_nail_bnd_p95_mm"])
            m1_max_nail_bnd_max_mm = max(m1_max_nail_bnd_max_mm, s_m1["posed_nail_bnd_max_mm"])
            m1_degen_tris_total += s_m1["degenerate_tris"]
            m1_finite_all = m1_finite_all and s_m1["finite_ok"]

        # M2: Paper clearance (overall + down vs up strokes + peak lift tip_y >= 3mm)
        low_vi = int(np.argmin(P[:, 1]))
        min_y_f = float(P[low_vi, 1]) * 1e3
        min_y_all_mm = min(min_y_all_mm, min_y_f)
        if fr.pen_down:
            down_min_ys_mm.append(min_y_f)
            lb = int(asset.bone_indices[low_vi, 0])
            down_low_bones[lb] = down_low_bones.get(lb, 0) + 1
        else:
            up_min_ys_mm.append(min_y_f)
            if float(fr.pen_tip[1]) * 1e3 >= 3.0:
                up_high_min_ys_mm.append(min_y_f)
        paper_pen_verts_total += int(np.sum(P[:, 1] < 0.0))

        # M3: Independent triangle-level + pen-axis + exact tri-tri vs exact rendered Bloodshot pen profile
        do_tt = (exact_tri_tri_stride <= 1) or (fi_idx % exact_tri_tri_stride == 0) or (fi_idx == len(frames_checked) - 1)
        pen_m = evaluate_pen_mesh_intersection(
            positions=P,
            tris=tris_all,
            pen_tip=fr.pen_tip,
            pen_axis=fr.pen_axis,
            pen_right=fr.pen_right,
            pen_radius_m=pen_radius_m,
            pen_length_m=pen_length_m,
            pen_type=pen_type,
            run_exact_tri_tri=do_tt,
        )
        if pen_m["axis_hit_tris"] > 0:
            axis_hit_frames += 1
            max_axis_inside_mm = max(max_axis_inside_mm, pen_m["axis_inside_mm"])
        if pen_m["penetrating_tris"] > 0:
            pen_tri_frames += 1
            max_pen_tris_in_frame = max(max_pen_tris_in_frame, pen_m["penetrating_tris"])
        min_pen_tri_signed_mm = min(min_pen_tri_signed_mm, pen_m["min_tri_signed_dist_mm"])
        web_min_signed_mm = min(web_min_signed_mm, pen_m["web_min_signed_dist_mm"])
        if pen_m["web_min_signed_dist_mm"] < 500.0:
            web_gaps_mm.append(pen_m["web_min_signed_dist_mm"])
        min_pen_vert_signed_mm = min(min_pen_vert_signed_mm, pen_m["min_vert_signed_dist_mm"])
        pen_pen_verts_total += pen_m["vertex_penetrating_count"]
        if do_tt:
            tri_tri_frames_checked += 1
            if pen_m["tri_tri_intersecting_pairs"] > 0:
                tri_tri_hit_frames += 1
                max_tri_tri_pairs = max(max_tri_tri_pairs, pen_m["tri_tri_intersecting_pairs"])

        # Active digit contact gap: vertex-only (M3b compat), continuous triangle-to-profile (all frames),
        # exact 3D triangle-to-5-part-pen-mesh (strided frames), and active nail clearance!
        ax = _unit(fr.pen_axis.astype(np.float64))
        e2_raw = fr.pen_right.astype(np.float64) - np.dot(fr.pen_right, ax) * ax
        e2 = _unit(e2_raw) if float(np.dot(e2_raw, e2_raw)) > 1e-12 else _unit(np.cross(ax, np.array([0.0, 0.0, 1.0])))
        e3 = _unit(np.cross(ax, e2))
        rel = P - fr.pen_tip[None, :]
        s_al = rel @ ax
        xy_v = np.column_stack([rel @ e2, rel @ e3])
        r_d = np.linalg.norm(xy_v, axis=1)
        r_pen_act = exact_rendered_pen_radius_profile(s_al, pen_radius_m, pen_length_m, pen_type)
        signed_mm = (r_d - r_pen_act) * 1e3

        th = mesh.tris_hand
        w0, w1, w2 = _closest_pt_on_tri_to_origin_2d(xy_v[th[:, 0]], xy_v[th[:, 1]], xy_v[th[:, 2]])
        p_xy = w0[:, None] * xy_v[th[:, 0]] + w1[:, None] * xy_v[th[:, 1]] + w2[:, None] * xy_v[th[:, 2]]
        p_s = w0 * s_al[th[:, 0]] + w1 * s_al[th[:, 1]] + w2 * s_al[th[:, 2]]
        p_r = np.linalg.norm(p_xy, axis=1)
        p_ract = exact_rendered_pen_radius_profile(p_s, pen_radius_m, pen_length_m, pen_type)
        tri_signed_mm = (p_r - p_ract) * 1e3

        pen_P_m = None
        pen_T_grip = None
        if do_tt:
            pen_P_m, pen_T_all = build_exact_pen_triangle_mesh(
                fr.pen_tip, ax, e2, pen_radius_m, pen_length_m, pen_type
            )
            ps_pen = (
                ((pen_P_m[pen_T_all[:, 0]] - fr.pen_tip) @ ax)
                + ((pen_P_m[pen_T_all[:, 1]] - fr.pen_tip) @ ax)
                + ((pen_P_m[pen_T_all[:, 2]] - fr.pen_tip) @ ax)
            ) / 3.0
            pen_T_grip = pen_T_all[(ps_pen >= 0.008) & (ps_pen <= 0.075)]

        for d in active_digits:
            m_d = digit_vert_masks[d] & (s_al >= 0.012) & (s_al <= 0.065)
            if np.any(m_d):
                digit_gaps_mm[d].append(float(np.min(np.maximum(0.0, signed_mm[m_d]))))
            tm_d = (
                digit_vert_masks[d][th[:, 0]]
                | digit_vert_masks[d][th[:, 1]]
                | digit_vert_masks[d][th[:, 2]]
            ) & (p_s >= 0.012) & (p_s <= 0.065)
            if np.any(tm_d):
                digit_tri_gaps_mm[d].append(float(np.min(np.maximum(0.0, tri_signed_mm[tm_d]))))
                if do_tt and pen_P_m is not None and pen_T_grip is not None:
                    d_exact = exact_tri_mesh_min_distance(P, th[tm_d], pen_P_m, pen_T_grip) * 1e3
                    digit_exact_mesh_gaps_mm[d].append(d_exact)
            nm_d = digit_nail_masks[d] & (s_al >= 0.012) & (s_al <= 0.065)
            if np.any(nm_d):
                digit_nail_gaps_mm[d].append(float(np.min(signed_mm[nm_d])))

        # M4: Distance from each of 21 hand landmarks to nearest skin vertex
        skin_P = P[asset.part_ids <= 1]
        for j in range(21):
            d_min = float(np.min(np.linalg.norm(skin_P - fr.landmarks[j][None, :], axis=1))) * 1e3
            lm_surface_dists_mm.append(d_min)

    return {
        "handedness": rig.handedness,
        "grip": rig.grip,
        "pen_type": pen_type,
        "frames_evaluated": len(frames_checked),
        "total_timeline_frames": len(rig.frames),
        "M1_shared_wrist_seam_verts": m1_sample_meta.get("shared_wrist_vert_indices", 0),
        "M1_shared_wrist_weld_ids": m1_sample_meta.get("shared_wrist_weld_ids", 0),
        "M1_unmatched_wrist_edges": m1_unmatched_wrist_edges,
        "M1_wrist_seam_max_pos_diff_mm": round(m1_max_wrist_pos_mm, 6),
        "M1_wrist_seam_max_nrm_deg": round(m1_max_wrist_nrm_deg, 6),
        "M1_uv_seam_max_pos_diff_mm": round(m1_max_uv_pos_mm, 6),
        "M1_uv_seam_max_nrm_deg": round(m1_max_uv_nrm_deg, 6),
        "M1_posed_nail_bnd_median_mm": round(m1_max_nail_bnd_med_mm, 4),
        "M1_posed_nail_bnd_p95_mm": round(m1_max_nail_bnd_p95_mm, 4),
        "M1_posed_nail_bnd_max_mm": round(m1_max_nail_bnd_max_mm, 4),
        "M1_degenerate_tris": m1_degen_tris_total,
        "M1_finite_ok": m1_finite_all,
        "M2_min_surface_y_mm": round(min_y_all_mm, 4),
        "M2_down_min_y_mm": round(min(down_min_ys_mm), 4) if down_min_ys_mm else None,
        "M2_down_median_min_y_mm": round(float(np.median(down_min_ys_mm)), 4) if down_min_ys_mm else None,
        "M2_up_min_y_mm": round(min(up_min_ys_mm), 4) if up_min_ys_mm else None,
        "M2_up_high_median_min_y_mm": round(float(np.median(up_high_min_ys_mm)), 4) if up_high_min_ys_mm else None,
        "M2_down_lowest_bones": {str(k): v for k, v in sorted(down_low_bones.items())},
        "M2_paper_penetrating_verts": paper_pen_verts_total,
        "M3_axis_hit_frames": axis_hit_frames,
        "M3_max_axis_inside_mm": round(max_axis_inside_mm, 4),
        "M3_pen_tri_frames": pen_tri_frames,
        "M3_max_penetrating_tris_in_frame": max_pen_tris_in_frame,
        "M3_min_tri_signed_dist_mm": round(min_pen_tri_signed_mm, 4),
        "M3_tri_tri_frames_checked": tri_tri_frames_checked,
        "M3_tri_tri_hit_frames": tri_tri_hit_frames,
        "M3_max_tri_tri_pairs": max_tri_tri_pairs,
        "M3_web_min_signed_dist_mm": round(web_min_signed_mm, 4),
        "M3_web_median_signed_dist_mm": round(float(np.median(web_gaps_mm)), 4) if web_gaps_mm else None,
        "M3_min_signed_dist_to_pen_mm": round(min_pen_vert_signed_mm, 4),
        "M3_pen_penetrating_verts": pen_pen_verts_total,
        "M3_active_digit_gap_mm": {
            d: {
                "median": round(float(np.median(v)), 3) if v else None,
                "max": round(float(np.max(v)), 3) if v else None,
            }
            for d, v in digit_gaps_mm.items()
        },
        "M3_active_digit_tri_surface_gap_mm": {
            d: {
                "median": round(float(np.median(v)), 4) if v else None,
                "p95": round(float(np.percentile(v, 95)), 4) if v else None,
                "max": round(float(np.max(v)), 4) if v else None,
            }
            for d, v in digit_tri_gaps_mm.items()
        },
        "M3_active_digit_exact_pen_mesh_gap_mm": {
            d: {
                "frames": len(v),
                "median": round(float(np.median(v)), 4) if v else None,
                "p95": round(float(np.percentile(v, 95)), 4) if v else None,
                "max": round(float(np.max(v)), 4) if v else None,
            }
            for d, v in digit_exact_mesh_gaps_mm.items()
        },
        "M3_active_digit_nail_min_gap_mm": {
            d: round(float(np.min(v)), 3) if v else None
            for d, v in digit_nail_gaps_mm.items()
        },
        "M4_landmark_to_surface_mm": {
            "min": round(float(np.min(lm_surface_dists_mm)), 3),
            "median": round(float(np.median(lm_surface_dists_mm)), 3),
            "max": round(float(np.max(lm_surface_dists_mm)), 3),
        },
    }
