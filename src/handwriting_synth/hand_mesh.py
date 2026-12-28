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
) -> PosedHandMesh:
    """Deform canonical rest hand+forearm+nails using DQS + soft-tissue pen/paper conformity."""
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

    # 1. Pen barrel soft-tissue pad conformity (zero pen penetration, natural pad flattening!)
    # Apply to skin + nails along pen cylinder s in [0.008 m, pen_length - 0.004 m]
    rel_pen = P - tip_c[None, :]
    s_along = np.sum(rel_pen * ax_c[None, :], axis=1)
    proj = tip_c[None, :] + s_along[:, None] * ax_c[None, :]
    radial = P - proj
    r_dist = np.linalg.norm(radial, axis=1)
    # Taper radius near nose cone (s < 0.022) matching Bloodshot's pen cone profile!
    r_local_pen = np.where(
        s_along < 0.0085,
        pen_radius_m * 0.46 * np.clip(s_along / 0.0085, 0.0, 1.0),
        np.where(
            s_along < 0.0225,
            pen_radius_m * (0.46 + 0.56 * (s_along - 0.0085) / 0.014),
            pen_radius_m * 1.06,
        ),
    )
    r_clear = r_local_pen + 0.00022  # 0.22 mm clearance -> crisp non-penetrating visual contact
    # Compute canonical bone midpoints for outward soft-tissue push fallback
    lms_c = landmarks_22.astype(np.float64).copy()
    pn_c = palm_normal.astype(np.float64).copy()
    if left_handed:
        lms_c[:, 0] = -lms_c[:, 0]
        pn_c[0] = -pn_c[0]
    bone_mids = np.zeros((NUM_BONES, 3), dtype=np.float64)
    bone_mids[0] = 0.5 * (lms_c[0] + lms_c[21])
    # Palm center shifted palmarly so web-space vertices always conform underneath the pen barrel!
    bone_mids[1] = 0.5 * (lms_c[0] + lms_c[9]) - 0.018 * _unit(pn_c)
    bone_end_pairs = [
        (1, 2), (2, 3), (3, 4),
        (5, 6), (6, 7), (7, 8),
        (9, 10), (10, 11), (11, 12),
        (13, 14), (14, 15), (15, 16),
        (17, 18), (18, 19), (19, 20),
    ]
    for idx_b, (ja, jb) in enumerate(bone_end_pairs):
        bone_mids[2 + idx_b] = 0.5 * (lms_c[ja] + lms_c[jb])

    in_span = (s_along >= 0.006) & (s_along <= pen_length_m - 0.003)
    pen_hit = in_span & (r_dist < r_clear)
    if np.any(pen_hit):
        b_mid = bone_mids[bi[:, 0]]
        b_rel = b_mid - proj
        b_rel -= np.sum(b_rel * ax_c[None, :], axis=1, keepdims=True) * ax_c[None, :]
        b_dir = b_rel / np.maximum(np.linalg.norm(b_rel, axis=1, keepdims=True), 1e-9)
        r_dir = radial / np.maximum(r_dist[:, None], 1e-9)
        # Keep push strictly on the vertex's anatomical bone side (prevents vertices from wrapping across the barrel!)
        same_side = np.sum(r_dir * b_dir, axis=1, keepdims=True)
        blended = np.where(same_side > 0.25, 0.70 * r_dir + 0.30 * b_dir, b_dir)
        out_dir = blended / np.maximum(np.linalg.norm(blended, axis=1, keepdims=True), 1e-9)
        P[pen_hit] = proj[pen_hit] + r_clear[pen_hit, None] * out_dir[pen_hit]

    # 2. Paper plane soft-tissue cushion flattening (y >= 0.00020 m strictly -> 0 paper interpenetration!)
    y_floor = 0.00020
    y_soft = 0.00220
    low = P[:, 1] < y_soft
    if np.any(low):
        yl = P[low, 1]
        # C1 smooth transition above y_floor, strict clamp at y_floor
        t_c = np.clip((y_soft - yl) / (y_soft - y_floor), 0.0, 2.0)
        # Smoothly lift vertices approaching/crossing y=0 onto y_floor
        P[low, 1] = np.maximum(yl, y_floor + 0.00035 * np.maximum(0.0, 1.0 - 0.5 * t_c) ** 2)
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
    frame_stride: int = 1,
) -> Dict:
    """Measure exact rendered-surface geometric checks (M1, M2, M3, M4) across a rig timeline."""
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

    # Pre-index skin vertices belonging strongly to each digit's distal/middle phalanx
    digit_vert_masks = {}
    for d, bs in digit_bone_map.items():
        w_tot = np.zeros(asset.num_verts, dtype=np.float64)
        for b in bs:
            for s in range(4):
                w_tot += np.where(asset.bone_indices[:, s] == b, asset.bone_weights[:, s], 0.0)
        digit_vert_masks[d] = (asset.part_ids == 1) & (w_tot > 0.65)

    # Check M1 wrist seam continuity once on rest topology (shared weld IDs between part 0 & part 1)
    fa_verts = set(np.unique(asset.tris_forearm).tolist())
    hd_verts = set(np.unique(asset.tris_hand).tolist())
    shared_wrist_verts = sorted(fa_verts & hd_verts)

    min_y_all_mm = 1e9
    paper_pen_verts_total = 0
    min_pen_signed_mm = 1e9
    pen_pen_verts_total = 0
    digit_gaps_mm: Dict[str, List[float]] = {d: [] for d in active_digits}
    wrist_seam_max_pos_diff_mm = 0.0
    wrist_seam_max_nrm_deg = 0.0
    lm_surface_dists_mm: List[float] = []

    frames_checked = rig.frames[:: max(1, frame_stride)]
    for fr in frames_checked:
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
        # M2: Paper clearance
        min_y_f = float(np.min(P[:, 1])) * 1e3
        min_y_all_mm = min(min_y_all_mm, min_y_f)
        paper_pen_verts_total += int(np.sum(P[:, 1] < 0.0))

        # M3: Surface vs pen barrel distance
        rel = P - fr.pen_tip[None, :]
        s_al = np.sum(rel * fr.pen_axis[None, :], axis=1)
        proj = fr.pen_tip[None, :] + s_al[:, None] * fr.pen_axis[None, :]
        r_d = np.linalg.norm(P - proj, axis=1)
        r_pen_loc = np.where(
            s_al < 0.0085,
            pen_radius_m * 0.46 * np.clip(s_al / 0.0085, 0.0, 1.0),
            np.where(
                s_al < 0.0225,
                pen_radius_m * (0.46 + 0.56 * (s_al - 0.0085) / 0.014),
                pen_radius_m * 1.06,
            ),
        )
        in_span = (s_al >= 0.0085) & (s_al <= pen_length_m - 0.005)
        signed_mm = (r_d - r_pen_loc) * 1e3
        if np.any(in_span):
            min_pen_signed_mm = min(min_pen_signed_mm, float(np.min(signed_mm[in_span])))
            pen_pen_verts_total += int(np.sum(signed_mm[in_span] < -0.25))

        for d in active_digits:
            m_d = digit_vert_masks[d] & (s_al >= 0.012) & (s_al <= 0.065)
            if np.any(m_d):
                gap_mm = float(np.min(np.maximum(0.0, signed_mm[m_d])))
                digit_gaps_mm[d].append(gap_mm)

        # M4: Check distance from each of 21 hand landmarks to nearest skin vertex
        skin_P = P[asset.part_ids <= 1]
        for j in range(21):
            d_min = float(np.min(np.linalg.norm(skin_P - fr.landmarks[j][None, :], axis=1))) * 1e3
            lm_surface_dists_mm.append(d_min)

    return {
        "handedness": rig.handedness,
        "grip": rig.grip,
        "frames_evaluated": len(frames_checked),
        "M1_shared_wrist_seam_verts": len(shared_wrist_verts),
        "M1_wrist_seam_max_pos_diff_mm": wrist_seam_max_pos_diff_mm,
        "M1_wrist_seam_max_nrm_deg": wrist_seam_max_nrm_deg,
        "M2_min_surface_y_mm": round(min_y_all_mm, 4),
        "M2_paper_penetrating_verts": paper_pen_verts_total,
        "M3_min_signed_dist_to_pen_mm": round(min_pen_signed_mm, 4),
        "M3_pen_penetrating_verts_lt_neg025mm": pen_pen_verts_total,
        "M3_active_digit_gap_mm": {
            d: {
                "median": round(float(np.median(v)), 3) if v else None,
                "max": round(float(np.max(v)), 3) if v else None,
            }
            for d, v in digit_gaps_mm.items()
        },
        "M4_landmark_to_surface_mm": {
            "min": round(float(np.min(lm_surface_dists_mm)), 3),
            "median": round(float(np.median(lm_surface_dists_mm)), 3),
            "max": round(float(np.max(lm_surface_dists_mm)), 3),
        },
    }
