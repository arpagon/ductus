#!/usr/bin/env python3
"""Prepare compact CC0 anatomical hand + forearm asset and regional PBR skin maps.

Upstream CC0 sources (verified CC0 1.0 Universal):
  - MakeHuman hm08 base mesh (`base.obj`), default skeleton (`default.mhskel`),
    and default skinning weights (`default_weights.mhw`), released under CC0 1.0
    Universal by Data Collection AB, Joel Palmius, and Jonas Hauquier.

Pipeline:
  1. Extract right hand + forearm quad mesh from MakeHuman hm08 `body` group.
  2. Cleanly trim at proximal forearm edge loop (ring 2) and cap the proximal end
     inside the sleeve; split forearm (`part 0`) vs hand (`part 1`) along the
     clean wrist crease edge loop (ring 11); extract sculpted dorsal fingernail
     plates (`part 2`) across all 5 digits.
  3. Calibrate rest pose smoothly onto the exact canonical ANSUR II 21-landmark +
     forearm skeleton (`L = 186 mm, B = 83 mm`) while preserving hm08's natural
     knuckles, dorsal arch, inter-digital webbing, thumb saddle, and wrist taper.
  4. Apply 1 level of Catmull-Clark subdivision (pure quads -> silky smooth
     high-resolution surface) propagating UVs, 17-bone skin weights, and part IDs.
  5. Repack hand + forearm UV islands cleanly into [0, 1]^2 (and assign dedicated
     canonical [0, 1]^2 UVs to duplicated fingernail plate vertices with subtle
     anatomical keratin plate elevation).
  6. Serialize compact binary `assets/hand/mh_hand_v2.bin` shared identically by
     Python verification (`hand_mesh.py`) and Bloodshot (`handwriting_studio.blood`).
  7. Bake anatomically grounded 3D-seamless regional skin PBR textures:
     - `skin_albedo.png` (sRGB multiplicative skin-tone variation around white)
     - `skin_rough_sss.png` (linear RGBA: R=roughness, G=SSS dermis, B=SSS thin)
     - `skin_normal.png` (tangent-space micro-grain, knuckle & palmar creases)
     - `skin_ao.png` (linear cavity AO for webs, cuticles, and creases)
     - `nail_albedo.png` (sRGB nail bed + pale lunula + ivory free edge)
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))

from handwriting_synth.hand_rig import (
    _fk_finger_local,
    _fk_thumb_local,
    _unit,
    build_anthropometry,
)

HAND_ASSET_MAGIC = 0x484D5632  # "HMV2"
HAND_ASSET_VERSION = 1

# 17 rigid skinning bones mapping 1-to-1 to our 22-landmark rig:
#   0: FOREARM (21 -> 0, origin at 0)
#   1: PALM    (origin at 0, canonical palm frame [X_rad, Y_dors, Z_dist])
#   2..4:   THUMB  (1->2, 2->3, 3->4)
#   5..7:   INDEX  (5->6, 6->7, 7->8)
#   8..10:  MIDDLE (9->10, 10->11, 11->12)
#   11..13: RING   (13->14, 14->15, 15->16)
#   14..16: PINKY  (17->18, 18->19, 19->20)
NUM_BONES = 17

MH_BONE_TO_IDX: Dict[str, int] = {
    "lowerarm01.R": 0,
    "lowerarm02.R": 0,
    "wrist.R": 1,
    "metacarpal1.R": 1,
    "metacarpal2.R": 1,
    "metacarpal3.R": 1,
    "metacarpal4.R": 1,
    "finger1-1.R": 2,
    "finger1-2.R": 3,
    "finger1-3.R": 4,
    "finger2-1.R": 5,
    "finger2-2.R": 6,
    "finger2-3.R": 7,
    "finger3-1.R": 8,
    "finger3-2.R": 9,
    "finger3-3.R": 10,
    "finger4-1.R": 11,
    "finger4-2.R": 12,
    "finger4-3.R": 13,
    "finger5-1.R": 14,
    "finger5-2.R": 15,
    "finger5-3.R": 16,
}


def canonical_ansur_rest_landmarks(hand_length_mm: float = 186.0, hand_breadth_mm: float = 83.0) -> np.ndarray:
    """Compute canonical straight-finger right-hand rest landmarks (22, 3) in palm frame.

    Origin at WRIST (0,0,0), +X radial (thumb), +Y dorsal, +Z distal.
    """
    anth = build_anthropometry(hand_length_mm, hand_breadth_mm)
    lms = np.zeros((22, 3), dtype=np.float64)
    lms[0] = np.array([0.0, 0.0, 0.0])
    lms[21] = np.array([0.0, 0.0, -anth.forearm_length_m])

    # Thumb in gentle natural neutral abduction/opposition (zero MCP/IP flexion)
    q_th0 = np.deg2rad([14.0, -10.0, 0.0, 0.0])
    th_pts = _fk_thumb_local(anth.root_local_m["thumb"], anth.bone_lengths_m["thumb"], q_th0)
    for k, pt in enumerate(th_pts):
        lms[1 + k] = pt

    # Four fingers gently splayed, zero flexion (straight along palm plane)
    splay_rest = {
        "index": np.deg2rad(8.0),
        "middle": np.deg2rad(1.0),
        "ring": np.deg2rad(-5.5),
        "pinky": np.deg2rad(-13.0),
    }
    digit_offsets = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
    for d, base_idx in digit_offsets.items():
        q0 = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        pts = _fk_finger_local(anth.root_local_m[d], anth.bone_lengths_m[d], q0, splay_bias=splay_rest[d])
        for k, pt in enumerate(pts):
            lms[base_idx + k] = pt
    return lms


def compute_bone_frames_canonical(
    lms: np.ndarray,
    palm_right: np.ndarray,
    palm_normal: np.ndarray,
    is_rest: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact orthonormal frames (17, 3) origins and (17, 3, 3) rotation matrices [X, Y, Z].

    Guaranteed strictly right-handed (det = +1) with consistent dorsal (+Y) orientation
    for fingernails and smooth roll across all joints.
    """
    origins = np.zeros((NUM_BONES, 3), dtype=np.float64)
    rots = np.zeros((NUM_BONES, 3, 3), dtype=np.float64)

    x_p = _unit(palm_right)
    y_p = _unit(palm_normal - np.dot(palm_normal, x_p) * x_p)
    z_p = _unit(np.cross(x_p, y_p))

    # Bone 0: FOREARM (origin at wrist, +Z pointing distally from forearm -> wrist)
    origins[0] = lms[0]
    z_fa = _unit(lms[0] - lms[21])
    x_fa = _unit(x_p - np.dot(x_p, z_fa) * z_fa)
    y_fa = _unit(np.cross(z_fa, x_fa))
    rots[0] = np.column_stack((x_fa, y_fa, z_fa))

    # Bone 1: PALM (origin at wrist)
    origins[1] = lms[0]
    rots[1] = np.column_stack((x_p, y_p, z_p))

    # Thumb bones 2, 3, 4: (1->2, 2->3, 3->4)
    p0, p1, p2, p3 = lms[1], lms[2], lms[3], lms[4]
    d1 = _unit(p1 - p0)
    d2 = _unit(p2 - p1)
    d3 = _unit(p3 - p2)
    # In right-hand thumb, physiological dorsal thumbnail normal faces radial-dorsally (~52 deg pronated from palm dorsal)
    # When thumb flexes (d1 x d2 or d2 x d3), the flexion hinge axis points ~(-0.55*x_p + 0.82*y_p) rotated.
    # Use palm-anchored natural pronation direction projected orthogonal to bone axis, smoothly blended with actual bend plane!
    dors_hint_th = _unit(0.76 * x_p + 0.62 * y_p - 0.18 * z_p)
    # Check actual flexion normal if MCP or IP is bent > 8 deg
    bend_v = np.cross(d1, d2)
    if np.linalg.norm(bend_v) < 0.12:
        bend_v = np.cross(d2, d3)
    if (not is_rest) and np.linalg.norm(bend_v) > 0.12:
        # Hinge axis x_th: d1 x d2 points along hinge axis; dorsal = z x x_hinge
        x_hinge = _unit(bend_v)
        # Ensure x_hinge aligns consistently with dorsal hint: cross(d2, x_hinge) should have positive dot with dors_hint_th
        if np.dot(np.cross(d2, x_hinge), dors_hint_th) < 0.0:
            x_hinge = -x_hinge
        dors_th_dyn = _unit(np.cross(d2, x_hinge))
        # Blend gently with palm pronation hint so small bends never jitter
        w_bend = float(np.clip((np.linalg.norm(bend_v) - 0.12) / 0.25, 0.0, 0.70))
        dors_th = _unit((1.0 - w_bend) * dors_hint_th + w_bend * dors_th_dyn)
    else:
        dors_th = dors_hint_th

    for k, (pa, pb) in enumerate(((p0, p1), (p1, p2), (p2, p3))):
        bi = 2 + k
        z_b = _unit(pb - pa)
        y_b = _unit(dors_th - np.dot(dors_th, z_b) * z_b)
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

        # Exact flexion hinge axis (+X radial): u0 x u1 when flexed, palm radial x_p when straight
        c01 = np.cross(u0, u1)
        c12 = np.cross(u1, u2)
        c_hinge = c01 + 0.6 * c12
        cn = float(np.linalg.norm(c_hinge))
        x_fallback = _unit(x_p - np.dot(x_p, u0) * u0)
        if (not is_rest) and cn > 0.08:
            x_h = c_hinge / cn
            if np.dot(x_h, x_fallback) < 0.0:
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


def _detect_hm08_nails(
    V: np.ndarray,
    sel_faces: List[Tuple[List[int], List[int]]],
    v_weights: Dict[int, Dict[str, float]],
    skel: dict,
    verts_m: np.ndarray,
    w_head: np.ndarray,
    R_palm: np.ndarray,
) -> Dict[int, set]:
    """Detect the exact sculpted dorsal fingernail plate quads on all 5 digits of hm08."""
    jdict = skel["joints"]
    def jpos(name: str) -> np.ndarray:
        return verts_m[jdict[name]].mean(axis=0)

    edge2faces = defaultdict(list)
    for fi, (fv, _) in enumerate(sel_faces):
        for k in range(len(fv)):
            a, b = fv[k], fv[(k + 1) % len(fv)]
            edge2faces[(min(a, b), max(a, b))].append(fi)

    face_normals = np.zeros((len(sel_faces), 3), dtype=np.float64)
    face_areas = np.zeros(len(sel_faces), dtype=np.float64)
    face_centers = np.zeros((len(sel_faces), 3), dtype=np.float64)
    for fi, (fv, _) in enumerate(sel_faces):
        p = V[fv]
        n = np.cross(p[2] - p[0], p[3] - p[1])
        a = 0.5 * float(np.linalg.norm(n)) * 1e6
        face_normals[fi] = n / max(float(np.linalg.norm(n)), 1e-12)
        face_areas[fi] = a
        face_centers[fi] = p.mean(axis=0)

    nail_sets: Dict[int, set] = {}
    for d in range(1, 6):
        b_dist = f"finger{d}-3.R"
        h3 = R_palm @ (jpos(skel["bones"][b_dist]["head"]) - w_head)
        t3 = R_palm @ (jpos(skel["bones"][b_dist]["tail"]) - w_head)
        u3 = t3 - h3
        blen = float(np.linalg.norm(u3))
        u3 /= blen

        if d == 1:
            # Thumb dorsal nail normal faces radial-dorsal
            dors = _unit(np.array([0.74, 0.64, -0.20], dtype=np.float64))
        else:
            dors = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        dors = _unit(dors - np.dot(dors, u3) * u3)

        cands = []
        for fi, (fv, _) in enumerate(sel_faces):
            w3 = float(np.mean([v_weights.get(v, {}).get(b_dist, 0.0) for v in fv]))
            if w3 < 0.70:
                continue
            along = float(np.dot(face_centers[fi] - h3, u3)) / blen
            nd = float(np.dot(face_normals[fi], dors))
            if 0.40 <= along <= 0.88 and nd > 0.65:
                cands.append((face_areas[fi] * nd, fi, along, face_areas[fi], nd))
        cands.sort(reverse=True)
        seed = cands[0][1]
        seed_area = cands[0][3]

        # On thumb, use the actual seed normal as dorsal reference so both symmetric halves of the nail are captured!
        dors_ref = _unit(0.5 * dors + 0.5 * face_normals[seed]) if d == 1 else dors
        min_nd = 0.52 if d == 1 else 0.72
        min_cos = 0.76 if d == 1 else 0.86

        comp = {seed}
        q = deque([seed])
        while q:
            u = q.popleft()
            fv = sel_faces[u][0]
            for k in range(len(fv)):
                e = (min(fv[k], fv[(k + 1) % len(fv)]), max(fv[k], fv[(k + 1) % len(fv)]))
                for nb in edge2faces[e]:
                    if nb in comp:
                        continue
                    c_diff = face_centers[nb] - face_centers[u]
                    c_dir = c_diff / max(float(np.linalg.norm(c_diff)), 1e-9)
                    concave = float(np.dot(face_normals[u], c_dir))
                    cos_ang = float(np.dot(face_normals[u], face_normals[nb]))
                    along = float(np.dot(face_centers[nb] - h3, u3)) / blen
                    nd = float(np.dot(face_normals[nb], dors_ref))
                    if (
                        cos_ang > min_cos
                        and concave < 0.025
                        and nd > min_nd
                        and face_areas[nb] >= 0.28 * seed_area
                        and 0.42 <= along <= 1.02
                    ):
                        comp.add(nb)
                        q.append(nb)
        nail_sets[d] = comp
    return nail_sets


def _catmull_clark_subdivide(
    verts: np.ndarray,
    weights17: np.ndarray,
    quads: List[List[int]],
    uvs: np.ndarray,
    quad_uvs: List[List[int]],
    quad_parts: List[int],
    quad_digit: List[int],
) -> Tuple[np.ndarray, np.ndarray, List[List[int]], np.ndarray, List[List[int]], List[int], List[int]]:
    """Perform 1 exact level of Catmull-Clark subdivision on a pure-quad mesh.

    Smoothly subdivides 3D positions and 17-bone skinning weights while preserving
    UV island seam topology cleanly (subdividing UVs per topological UV face).
    """
    n_v = len(verts)
    n_f = len(quads)

    # 1. Face points
    face_pts = np.zeros((n_f, 3), dtype=np.float64)
    face_w = np.zeros((n_f, NUM_BONES), dtype=np.float64)
    for fi, qv in enumerate(quads):
        face_pts[fi] = verts[qv].mean(axis=0)
        face_w[fi] = weights17[qv].mean(axis=0)

    # 2. Edge adjacency & edge points
    edge_faces: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    v_faces: Dict[int, List[int]] = defaultdict(list)
    v_edges: Dict[int, set] = defaultdict(set)
    for fi, qv in enumerate(quads):
        for k in range(4):
            a, b = qv[k], qv[(k + 1) % 4]
            e = (min(a, b), max(a, b))
            edge_faces[e].append(fi)
            v_faces[a].append(fi)
            v_edges[a].add(e)

    edge_list = sorted(edge_faces.keys())
    edge_idx_map = {e: i for i, e in enumerate(edge_list)}
    n_e = len(edge_list)
    edge_pts = np.zeros((n_e, 3), dtype=np.float64)
    edge_w = np.zeros((n_e, NUM_BONES), dtype=np.float64)
    edge_mid = np.zeros((n_e, 3), dtype=np.float64)
    edge_mid_w = np.zeros((n_e, NUM_BONES), dtype=np.float64)

    for ei, (a, b) in enumerate(edge_list):
        fl = edge_faces[(a, b)]
        edge_mid[ei] = 0.5 * (verts[a] + verts[b])
        edge_mid_w[ei] = 0.5 * (weights17[a] + weights17[b])
        if len(fl) == 2:
            edge_pts[ei] = 0.25 * (verts[a] + verts[b] + face_pts[fl[0]] + face_pts[fl[1]])
            edge_w[ei] = 0.25 * (weights17[a] + weights17[b] + face_w[fl[0]] + face_w[fl[1]])
        else:
            edge_pts[ei] = edge_mid[ei]
            edge_w[ei] = edge_mid_w[ei]

    # 3. Updated original vertices (Catmull-Clark rule, boundary rule on open loops)
    new_orig = np.zeros((n_v, 3), dtype=np.float64)
    new_orig_w = np.zeros((n_v, NUM_BONES), dtype=np.float64)
    for vi in range(n_v):
        inc_e = list(v_edges[vi])
        bnd_e = [e for e in inc_e if len(edge_faces[e]) == 1]
        if bnd_e:
            nbs = [e[1] if e[0] == vi else e[0] for e in bnd_e]
            if len(nbs) == 2:
                new_orig[vi] = 0.75 * verts[vi] + 0.125 * (verts[nbs[0]] + verts[nbs[1]])
                new_orig_w[vi] = 0.75 * weights17[vi] + 0.125 * (weights17[nbs[0]] + weights17[nbs[1]])
            else:
                new_orig[vi] = verts[vi]
                new_orig_w[vi] = weights17[vi]
        else:
            fl = v_faces[vi]
            n = float(len(fl))
            if n < 3.0:
                new_orig[vi] = verts[vi]
                new_orig_w[vi] = weights17[vi]
            else:
                F_avg = face_pts[fl].mean(axis=0)
                R_avg = np.mean([edge_mid[edge_idx_map[e]] for e in inc_e], axis=0)
                new_orig[vi] = (F_avg + 2.0 * R_avg + (n - 3.0) * verts[vi]) / n
                Fw = face_w[fl].mean(axis=0)
                Rw = np.mean([edge_mid_w[edge_idx_map[e]] for e in inc_e], axis=0)
                new_orig_w[vi] = (Fw + 2.0 * Rw + (n - 3.0) * weights17[vi]) / n

    out_verts = np.vstack([new_orig, face_pts, edge_pts])
    out_w = np.vstack([new_orig_w, face_w, edge_w])
    # Re-normalize weights cleanly
    out_w = np.maximum(out_w, 0.0)
    out_w /= np.maximum(out_w.sum(axis=1, keepdims=True), 1e-12)

    # 4. Subdivide UV mesh identically (bilinear per UV quad, respecting UV seams!)
    uv_list = uvs.tolist()
    uv_edge_cache: Dict[Tuple[int, int], int] = {}

    def _uv_mid(ua: int, ub: int) -> int:
        key = (min(ua, ub), max(ua, ub))
        if key in uv_edge_cache:
            return uv_edge_cache[key]
        idx = len(uv_list)
        uv_list.append([0.5 * (uv_list[ua][0] + uv_list[ub][0]), 0.5 * (uv_list[ua][1] + uv_list[ub][1])])
        uv_edge_cache[key] = idx
        return idx

    out_quads: List[List[int]] = []
    out_quvs: List[List[int]] = []
    out_parts: List[int] = []
    out_digits: List[int] = []

    for fi, (qv, qt) in enumerate(zip(quads, quad_uvs)):
        f_vid = n_v + fi
        e_vids = [
            n_v + n_f + edge_idx_map[(min(qv[k], qv[(k + 1) % 4]), max(qv[k], qv[(k + 1) % 4]))]
            for k in range(4)
        ]
        # UV face center & edge midpoints
        f_uid = len(uv_list)
        uv_list.append(
            [
                0.25 * sum(uv_list[qt[k]][0] for k in range(4)),
                0.25 * sum(uv_list[qt[k]][1] for k in range(4)),
            ]
        )
        e_uids = [_uv_mid(qt[k], qt[(k + 1) % 4]) for k in range(4)]

        part = quad_parts[fi]
        dig = quad_digit[fi]
        for k in range(4):
            prev_k = (k + 3) % 4
            out_quads.append([qv[k], e_vids[k], f_vid, e_vids[prev_k]])
            out_quvs.append([qt[k], e_uids[k], f_uid, e_uids[prev_k]])
            out_parts.append(part)
            out_digits.append(dig)

    return (
        out_verts,
        out_w,
        out_quads,
        np.array(uv_list, dtype=np.float64),
        out_quvs,
        out_parts,
        out_digits,
    )


def _calibrate_hm08_to_ansur(
    V_mh: np.ndarray,
    W17: np.ndarray,
    skel: dict,
    verts_m: np.ndarray,
    w_head: np.ndarray,
    R_palm_mh: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smoothly calibrate MakeHuman hm08 rest mesh onto exact ANSUR II canonical rest skeleton.

    Returns (V_calibrated, rest_bone_origins_17, rest_bone_rots_17).
    """
    jdict = skel["joints"]
    def jpos_local(name: str) -> np.ndarray:
        return R_palm_mh @ (verts_m[jdict[name]].mean(axis=0) - w_head)

    # Extract hm08 rest landmarks (22, 3) in local palm frame
    # Note: place distal *_TIP landmarks at 0.78 along distal phalanx so the fingertip pad
    # extends naturally ~4.5-5.5 mm past the bone tip landmark (matching hand_rig.py pad_radii!).
    mh_lms = np.zeros((22, 3), dtype=np.float64)
    mh_lms[0] = np.zeros(3)  # wrist.R head
    mh_lms[21] = jpos_local(skel["bones"]["lowerarm01.R"]["head"])

    for d_idx in range(5):
        base_j = 1 + d_idx * 4
        b1 = f"finger{d_idx + 1}-1.R"
        b2 = f"finger{d_idx + 1}-2.R"
        b3 = f"finger{d_idx + 1}-3.R"
        p0 = jpos_local(skel["bones"][b1]["head"])
        p1 = jpos_local(skel["bones"][b2]["head"])
        p2 = jpos_local(skel["bones"][b3]["head"])
        p3_raw = jpos_local(skel["bones"][b3]["tail"])
        # Pad center slightly proximal to flesh apex (0.76 for thumb, 0.78 for fingers)
        frac = 0.76 if d_idx == 0 else 0.78
        p3 = p2 + frac * (p3_raw - p2)
        mh_lms[base_j : base_j + 4] = [p0, p1, p2, p3]

    # Canonical ANSUR II rest landmarks (L=186mm, B=83mm)
    ansur_lms = canonical_ansur_rest_landmarks(186.0, 83.0)

    # Compute orthonormal bone frames for both hm08 rest and ANSUR II rest
    x_id = np.array([1.0, 0.0, 0.0])
    y_id = np.array([0.0, 1.0, 0.0])
    mh_orig, mh_rots = compute_bone_frames_canonical(mh_lms, x_id, y_id, is_rest=True)
    an_orig, an_rots = compute_bone_frames_canonical(ansur_lms, x_id, y_id, is_rest=True)

    # Bone target lengths for gentle axial length calibration per bone
    bone_pairs = [
        (0, 21),  # 0: forearm (wrist -> elbow; axis is -Z from wrist)
        (0, 9),   # 1: palm (wrist -> middle MCP)
        (1, 2), (2, 3), (3, 4),       # 2..4: thumb
        (5, 6), (6, 7), (7, 8),       # 5..7: index
        (9, 10), (10, 11), (11, 12),  # 8..10: middle
        (13, 14), (14, 15), (15, 16), # 11..13: ring
        (17, 18), (18, 19), (19, 20), # 14..16: pinky
    ]

    # Compute per-bone calibration transform: x_new = an_orig[b] + an_rots[b] @ S_b @ mh_rots[b].T @ (x - mh_orig[b])
    V_cal = np.zeros_like(V_mh)
    palm_w_mh = float(np.linalg.norm(mh_lms[5] - mh_lms[17]))
    palm_w_an = float(np.linalg.norm(ansur_lms[5] - ansur_lms[17]))
    sx_palm = palm_w_an / max(palm_w_mh, 1e-6)

    for b in range(NUM_BONES):
        pa, pb = bone_pairs[b]
        len_mh = float(np.linalg.norm(mh_lms[pb] - mh_lms[pa]))
        len_an = float(np.linalg.norm(ansur_lms[pb] - ansur_lms[pa]))
        sz = len_an / max(len_mh, 1e-6)
        if b == 0:
            # Forearm: match ANSUR forearm length along Z, keep wrist cross-section continuous with palm!
            S = np.diag([sx_palm, 1.0, sz])
        elif b == 1:
            # Palm: match ANSUR breadth (X) and wrist->MCP length (Z), keep natural thickness (Y)
            S = np.diag([sx_palm, 1.02, sz])
        else:
            # Digits: match ANSUR phalanx length along Z while preserving full natural human finger girth & fleshy pads!
            if b in (2, 3, 4):
                sr = 0.96
            elif b in (5, 6, 7):
                sr = 0.97
            elif b in (8, 9, 10):
                sr = 0.97
            elif b in (11, 12, 13):
                sr = 0.97
            else:
                sr = 0.98
            S = np.diag([sr, sr, sz])

        M = an_rots[b] @ S @ mh_rots[b].T
        local = V_mh - mh_orig[b][None, :]
        transformed = an_orig[b][None, :] + (local @ M.T)
        V_cal += W17[:, b : b + 1] * transformed

    return V_cal, an_orig, an_rots


def _hash_noise3(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int = 0) -> np.ndarray:
    """Fast deterministic value noise in 3D coordinates (zero UV seam artifacts!)."""
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    iz = np.floor(z).astype(np.int64)
    fx = x - ix
    fy = y - iy
    fz = z - iz
    # Smoothstep
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)

    def _h(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        n = (a * 374761393 + b * 668265263 + c * 2147483647 + seed * 1274126177) & 0xFFFFFFFF
        n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
        n = (n ^ (n >> 16)) & 0xFFFFFFFF
        return n.astype(np.float64) / 4294967295.0

    c000 = _h(ix, iy, iz)
    c100 = _h(ix + 1, iy, iz)
    c010 = _h(ix, iy + 1, iz)
    c110 = _h(ix + 1, iy + 1, iz)
    c001 = _h(ix, iy, iz + 1)
    c101 = _h(ix + 1, iy, iz + 1)
    c011 = _h(ix, iy + 1, iz + 1)
    c111 = _h(ix + 1, iy + 1, iz + 1)

    c00 = c000 * (1.0 - ux) + c100 * ux
    c10 = c010 * (1.0 - ux) + c110 * ux
    c01 = c001 * (1.0 - ux) + c101 * ux
    c11 = c011 * (1.0 - ux) + c111 * ux
    c0 = c00 * (1.0 - uy) + c10 * uy
    c1 = c01 * (1.0 - uy) + c11 * uy
    return c0 * (1.0 - uz) + c1 * uz


def _fbm3(x: np.ndarray, y: np.ndarray, z: np.ndarray, octaves: int = 4, seed: int = 11) -> np.ndarray:
    val = np.zeros_like(x, dtype=np.float64)
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for oc in range(octaves):
        val += amp * _hash_noise3(x * freq, y * freq, z * freq, seed=seed + oc * 31)
        norm += amp
        amp *= 0.5
        freq *= 2.03
    return val / norm


def _dilate_uv_atlas(img: np.ndarray, mask: np.ndarray, iters: int = 14) -> np.ndarray:
    """Extend valid UV island texels outward to prevent mipmap/bilinear black seam bleed."""
    out = img.copy()
    valid = mask.copy()
    k3 = np.ones((3, 3), dtype=np.uint8)
    for _ in range(iters):
        dil = cv2.dilate(valid, k3, iterations=1)
        ring = (dil > 0) & (valid == 0)
        if not np.any(ring):
            break
        # Average of valid 3x3 neighbors
        num = cv2.boxFilter(out * valid[..., None], ddepth=-1, ksize=(3, 3), normalize=False)
        den = cv2.boxFilter(valid.astype(np.float32), ddepth=-1, ksize=(3, 3), normalize=False)
        fill = num / np.maximum(den[..., None], 1e-6)
        out[ring] = fill[ring]
        valid[ring] = 1
    return out


def _bake_regional_skin_maps(
    verts: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    skin_tris: np.ndarray,
    ansur_lms: np.ndarray,
    out_dir: Path,
    tex_size: int = 1024,
) -> None:
    """Bake anatomically grounded 3D-seamless regional skin PBR textures directly in UV space."""
    H = W = tex_size
    pos_map = np.zeros((H, W, 3), dtype=np.float32)
    nrm_map = np.zeros((H, W, 3), dtype=np.float32)
    tan_map = np.zeros((H, W, 3), dtype=np.float32)
    bit_map = np.zeros((H, W, 3), dtype=np.float32)
    mask = np.zeros((H, W), dtype=np.uint8)

    # Rasterize every skin triangle into UV space using exact barycentric interpolation!
    # OBJ bottom-left UV convention: pixel row = (1 - v) * (H - 1), col = u * (W - 1)
    uv_px = np.column_stack([uvs[:, 0] * (W - 1), (1.0 - uvs[:, 1]) * (H - 1)])

    for tri in skin_tris:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        p0, p1, p2 = uv_px[i0], uv_px[i1], uv_px[i2]
        x_min = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))) - 1)
        x_max = min(W - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))) + 1)
        y_min = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))) - 1)
        y_max = min(H - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))) + 1)
        if x_max < x_min or y_max < y_min:
            continue

        # Compute mesh tangent/bitangent for this triangle (OpenGL +Y up UV convention)
        e1 = verts[i1] - verts[i0]
        e2 = verts[i2] - verts[i0]
        du1, dv1 = uvs[i1, 0] - uvs[i0, 0], uvs[i1, 1] - uvs[i0, 1]
        du2, dv2 = uvs[i2, 0] - uvs[i0, 0], uvs[i2, 1] - uvs[i0, 1]
        det_uv = du1 * dv2 - du2 * dv1
        if abs(det_uv) > 1e-12:
            inv_det = 1.0 / det_uv
            t_vec = (e1 * dv2 - e2 * dv1) * inv_det
            b_vec = (e2 * du1 - e1 * du2) * inv_det
            t_n = float(np.linalg.norm(t_vec))
            b_n = float(np.linalg.norm(b_vec))
            t_vec = t_vec / t_n if t_n > 1e-12 else np.array([1.0, 0.0, 0.0])
            b_vec = b_vec / b_n if b_n > 1e-12 else np.array([0.0, 0.0, 1.0])
        else:
            t_vec = np.array([1.0, 0.0, 0.0])
            b_vec = np.array([0.0, 0.0, 1.0])

        xs = np.arange(x_min, x_max + 1, dtype=np.float64) + 0.5
        ys = np.arange(y_min, y_max + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        v0x, v0y = p1[0] - p0[0], p1[1] - p0[1]
        v1x, v1y = p2[0] - p0[0], p2[1] - p0[1]
        denom = v0x * v1y - v1x * v0y
        if abs(denom) < 1e-10:
            continue
        inv_d = 1.0 / denom
        dx = gx - p0[0]
        dy = gy - p0[1]
        b1 = (dx * v1y - dy * v1x) * inv_d
        b2 = (v0x * dy - v0y * dx) * inv_d
        b0 = 1.0 - b1 - b2
        inside = (b0 >= -0.02) & (b1 >= -0.02) & (b2 >= -0.02)
        if not np.any(inside):
            continue

        ys_in, xs_in = np.where(inside)
        ry = y_min + ys_in
        rx = x_min + xs_in
        w0 = np.clip(b0[inside], 0.0, 1.0)
        w1 = np.clip(b1[inside], 0.0, 1.0)
        w2 = np.clip(b2[inside], 0.0, 1.0)
        wsum = np.maximum(w0 + w1 + w2, 1e-9)
        w0 /= wsum; w1 /= wsum; w2 /= wsum

        P = w0[:, None] * verts[i0] + w1[:, None] * verts[i1] + w2[:, None] * verts[i2]
        N = w0[:, None] * normals[i0] + w1[:, None] * normals[i1] + w2[:, None] * normals[i2]
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)

        pos_map[ry, rx] = P.astype(np.float32)
        nrm_map[ry, rx] = N.astype(np.float32)
        tan_map[ry, rx] = t_vec.astype(np.float32)
        bit_map[ry, rx] = b_vec.astype(np.float32)
        mask[ry, rx] = 1

    valid_idx = mask > 0
    P = pos_map[valid_idx].astype(np.float64)
    N = nrm_map[valid_idx].astype(np.float64)
    T = tan_map[valid_idx].astype(np.float64)
    B = bit_map[valid_idx].astype(np.float64)

    # Orthonormalize tangent frame per texel
    T = T - np.sum(T * N, axis=1, keepdims=True) * N
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    B = np.cross(N, T)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-9)

    px, py, pz = P[:, 0], P[:, 1], P[:, 2]
    ny = N[:, 1]  # +1 dorsal, -1 palmar

    # Regional anatomical masks (smooth, physically grounded!)
    dorsal = np.clip(0.5 + 0.85 * ny, 0.0, 1.0)
    palmar = np.clip(0.5 - 0.85 * ny, 0.0, 1.0)
    forearm_mask = np.clip((-pz - 0.005) / 0.045, 0.0, 1.0)
    hand_mask = 1.0 - forearm_mask

    # Distance to anatomical joints for knuckle blush, dorsal wrinkles, and fingertip flush!
    knuckle_joints = [2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]
    tip_joints = [4, 8, 12, 16, 20]
    web_centers = [
        0.5 * (ansur_lms[5] + ansur_lms[9]) + np.array([0.0, 0.0, 0.008]),
        0.5 * (ansur_lms[9] + ansur_lms[13]) + np.array([0.0, 0.0, 0.007]),
        0.5 * (ansur_lms[13] + ansur_lms[17]) + np.array([0.0, 0.0, 0.005]),
        0.5 * (ansur_lms[2] + ansur_lms[5]) + np.array([0.0, -0.003, -0.004]),
    ]

    knuckle_prox = np.zeros(len(P), dtype=np.float64)
    knuckle_wrinkle = np.zeros(len(P), dtype=np.float64)
    for j in knuckle_joints:
        dp = P - ansur_lms[j][None, :]
        dist = np.linalg.norm(dp, axis=1)
        sigma = 0.011 if j in (5, 9, 13, 17) else 0.0085
        g = np.exp(-0.5 * (dist / sigma) ** 2)
        knuckle_prox = np.maximum(knuckle_prox, g)
        # Fine organic transverse skin folds right over dorsal PIP/DIP/MCP joints
        z_local = dp[:, 2]
        freq = 1350.0 if j in (6, 7, 10, 11, 14, 15, 18, 19, 3) else 850.0
        sig_w = 0.0048 if j in (6, 7, 10, 11, 14, 15, 18, 19, 3) else 0.0075
        wr_env = np.exp(-0.5 * (dist / sig_w) ** 2)
        knuckle_wrinkle += wr_env * dorsal * (0.60 if j in (6, 7, 10, 11, 14, 15, 18, 19, 3) else 0.30)

    tip_prox = np.zeros(len(P), dtype=np.float64)
    for j in tip_joints:
        dist = np.linalg.norm(P - ansur_lms[j][None, :], axis=1)
        tip_prox = np.maximum(tip_prox, np.exp(-0.5 * (dist / 0.013) ** 2))

    web_prox = np.zeros(len(P), dtype=np.float64)
    for wc in web_centers:
        dist = np.linalg.norm(P - wc[None, :], axis=1)
        web_prox = np.maximum(web_prox, np.exp(-0.5 * (dist / 0.012) ** 2))

    # Multi-scale 3D seamless biological skin variation (macro undertone + freckles/mottling + micro pores)
    n_macro = _fbm3(px * 45.0, py * 45.0, pz * 45.0, octaves=4, seed=101) - 0.5
    n_med = _fbm3(px * 160.0, py * 160.0, pz * 160.0, octaves=3, seed=202) - 0.5
    n_pore = _fbm3(px * 620.0, py * 620.0, pz * 620.0, octaves=2, seed=303) - 0.5

    # Subtle anatomical dorsal superficial veins (3 curved metacarpal venous paths, never periodic stripes!)
    v1 = np.exp(-(((px - (0.015 + 0.006 * np.sin(pz * 38.0) + 0.004 * n_macro)) / 0.0024) ** 2))
    v2 = np.exp(-(((px - (-0.004 + 0.005 * np.cos(pz * 42.0) + 0.004 * n_macro)) / 0.0026) ** 2))
    v3 = np.exp(-(((px - (-0.020 - 0.005 * np.sin(pz * 35.0) + 0.004 * n_macro)) / 0.0023) ** 2))
    vein_mask = (
        np.clip(v1 + v2 + v3, 0.0, 1.0)
        * dorsal
        * np.clip((pz + 0.015) / 0.030, 0.0, 1.0)
        * np.clip((0.082 - pz) / 0.022, 0.0, 1.0)
    )

    # Palmar flexion creases (distal & proximal palmar lines + wrist flexion creases)
    palm_zone = palmar * hand_mask * np.clip((pz - 0.012) / 0.015, 0.0, 1.0) * np.clip((0.095 - pz) / 0.015, 0.0, 1.0)
    c1 = np.exp(-(((pz - 0.068 - 0.18 * px) / 0.0022) ** 2))
    c2 = np.exp(-(((pz - 0.052 + 0.22 * px) / 0.0022) ** 2))
    c3 = np.exp(-(((px - 0.010 - 0.35 * (pz - 0.025)) / 0.0026) ** 2)) * np.clip((0.065 - pz) / 0.01, 0.0, 1.0)
    wrist_crease = np.exp(-(((pz + 0.002) / 0.0025) ** 2)) * palmar
    palmar_crease = np.clip(palm_zone * (c1 + c2 + 0.8 * c3) + 0.65 * wrist_crease, 0.0, 1.0)

    # ── 1. Regional Skin Albedo Modulation (sRGB centered around ~0.95 so Material3D.albedo tints cleanly!) ──
    # Start near neutral white (0.98, 0.97, 0.96) and add subtle anatomically accurate melanin/hemoglobin shifts:
    alb_r = np.full(len(P), 0.98, dtype=np.float64)
    alb_g = np.full(len(P), 0.97, dtype=np.float64)
    alb_b = np.full(len(P), 0.96, dtype=np.float64)

    # Dorsal hand slightly warmer/tanner than slightly paler, rosier palm
    alb_r += -0.032 * dorsal + 0.038 * palmar
    alb_g += -0.052 * dorsal + 0.020 * palmar
    alb_b += -0.072 * dorsal + 0.015 * palmar

    # Hemoglobin flush on fingertips & dorsal knuckles (healthy warm rosy tone)
    flush = np.clip(0.65 * knuckle_prox * dorsal + 0.80 * tip_prox, 0.0, 1.0)
    alb_r += 0.060 * flush
    alb_g -= 0.062 * flush
    alb_b -= 0.058 * flush

    # Subtle dorsal veins (very gentle cool olive-blue shift — never cartoon!)
    alb_r -= 0.042 * vein_mask
    alb_g -= 0.008 * vein_mask
    alb_b += 0.018 * vein_mask

    # Subtle biological mottling & micro-tonal variation
    alb_r += 0.075 * n_macro + 0.032 * n_med + 0.015 * n_pore
    alb_g += 0.065 * n_macro + 0.028 * n_med + 0.013 * n_pore
    alb_b += 0.055 * n_macro + 0.024 * n_med + 0.012 * n_pore

    # Subtle crease & valley darkening (crisper dorsal knuckle folds, palmar lines, inter-digital webs)
    crease_dark = np.clip(0.095 * palmar_crease + 0.085 * knuckle_wrinkle + 0.070 * web_prox, 0.0, 0.24)
    alb_r -= crease_dark
    alb_g -= crease_dark * 1.15
    alb_b -= crease_dark * 1.12

    alb_rgb = np.clip(np.column_stack([alb_r, alb_g, alb_b]), 0.58, 1.0)

    # ── 2. Roughness + SSS Tissue Map (linear RGBA8: R=roughness_mult, G=SSS_dermis, B=SSS_thin) ──
    # Material3D.roughness ~0.56, multiplied by R in [0.78, 1.0] -> effective matte natural skin [0.44, 0.56]
    # Keep dry wrinkled dorsal knuckles slightly MORE matte (not waxy!) while smooth phalanges keep subtle sheen
    rough_r = 0.90 - 0.10 * tip_prox + 0.09 * knuckle_wrinkle + 0.06 * forearm_mask + 0.07 * palmar_crease + 0.08 * n_med + 0.05 * n_pore
    rough_r = np.clip(rough_r, 0.78, 1.0)

    # G: dermis SSS coverage (higher on fleshy tips/webs, lower over taut knuckle folds & dry creases)
    sss_g = 0.78 + 0.12 * tip_prox + 0.08 * web_prox - 0.10 * knuckle_wrinkle - 0.10 * forearm_mask - 0.16 * palmar_crease
    sss_g = np.clip(sss_g, 0.50, 0.95)

    # B: keep <= 0.10 so Bloodshot uses clean low-variance Christensen-Burley surface diffusion
    sss_b = np.full(len(P), 0.06, dtype=np.float64)
    rough_sss = np.column_stack([rough_r, sss_g, sss_b])

    # ── 3. Ambient Occlusion Map (linear R) ──
    ao_val = 1.0 - 0.30 * web_prox - 0.24 * palmar_crease - 0.22 * knuckle_wrinkle
    ao_val = np.clip(ao_val, 0.48, 1.0)

    # ── 4. Tangent-Space Skin Normal Map (distinct knuckle wrinkles, dorsal tendons, palmar creases, skin micro-grain) ──
    # Compute finite-difference height field along T and B in 3D so normal detail has ZERO UV seam!
    eps = 0.00025  # 0.25 mm finite difference step
    def _height_at(Q: np.ndarray) -> np.ndarray:
        qx, qy, qz = Q[:, 0], Q[:, 1], Q[:, 2]
        # Micro skin grain + dermatoglyphics (reduced waxiness on closeups & medium shots)
        h = 0.000075 * (_fbm3(qx * 620.0, qy * 620.0, qz * 620.0, octaves=2, seed=409) - 0.5)
        h += 0.000048 * (_fbm3(qx * 240.0, qy * 240.0, qz * 240.0, octaves=2, seed=521) - 0.5)
        # Dorsal knuckle organic transverse wrinkles + subtle oval joint pad relief
        n_w = _fbm3(qx * 190.0, qy * 190.0, qz * 190.0, octaves=2, seed=613) - 0.5
        kw = np.zeros(len(Q), dtype=np.float64)
        k_bump = np.zeros(len(Q), dtype=np.float64)
        for j in knuckle_joints:
            dp = Q - ansur_lms[j][None, :]
            dist2 = np.sum(dp * dp, axis=1)
            is_mcp = j in (5, 9, 13, 17)
            sig = 0.0068 if is_mcp else 0.0048
            freq = 780.0 if is_mcp else 1280.0
            env = np.exp(-0.5 * dist2 / (sig * sig))
            kw += np.sin(dp[:, 2] * freq + 2.4 * n_w) * env
            k_bump += (0.00022 if is_mcp else 0.00012) * env
        h += (0.000135 * kw + k_bump) * dorsal
        # Dorsal extensor tendon ridges running from wrist toward MCP knuckles (5, 9, 13, 17)
        for j in (5, 9, 13, 17):
            tx = ansur_lms[j, 0] * np.clip(qz / max(ansur_lms[j, 2], 1e-4), 0.0, 1.0)
            t_env = (
                np.exp(-0.5 * ((qx - tx) / 0.0030) ** 2)
                * np.clip((qz - 0.014) / 0.018, 0.0, 1.0)
                * np.clip((ansur_lms[j, 2] - qz) / 0.014, 0.0, 1.0)
            )
            h += 0.000165 * t_env * dorsal
        # Palmar flexion creases (indented grooves)
        pc1 = np.exp(-(((qz - 0.068 - 0.18 * qx) / 0.0020) ** 2))
        pc2 = np.exp(-(((qz - 0.052 + 0.22 * qx) / 0.0020) ** 2))
        pc3 = np.exp(-(((qx - 0.010 - 0.35 * (qz - 0.025)) / 0.0024) ** 2)) * np.clip((0.065 - qz) / 0.01, 0.0, 1.0)
        wc = np.exp(-(((qz + 0.002) / 0.0022) ** 2)) * palmar
        h -= 0.00022 * (palm_zone * (pc1 + pc2 + 0.8 * pc3) + 0.65 * wc)
        return h

    h0 = _height_at(P)
    ht = _height_at(P + eps * T)
    hb = _height_at(P + eps * B)
    dh_dt = (ht - h0) / eps
    dh_db = (hb - h0) / eps
    # Tangent space normal: (-dh/dt, -dh/db, 1) normalized
    nx_t = -dh_dt
    ny_t = -dh_db
    nz_t = np.ones_like(nx_t)
    nl = np.sqrt(nx_t * nx_t + ny_t * ny_t + nz_t * nz_t)
    n_tan = np.column_stack([nx_t / nl, ny_t / nl, nz_t / nl]) * 0.5 + 0.5

    # Scatter back into H x W images + dilate UV seams cleanly!
    def _save_dilated(vals_rgb: np.ndarray, out_p: Path, neutral: Tuple[float, float, float]) -> None:
        img = np.zeros((H, W, 3), dtype=np.float32)
        img[:, :] = neutral
        img[valid_idx] = vals_rgb.astype(np.float32)
        img = _dilate_uv_atlas(img, mask, iters=16)
        u8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
        # OpenCV saves BGR
        cv2.imwrite(str(out_p), u8[..., ::-1])

    _save_dilated(alb_rgb, out_dir / "skin_albedo.png", (0.97, 0.96, 0.95))
    _save_dilated(rough_sss, out_dir / "skin_rough_sss.png", (0.90, 0.82, 0.0))
    _save_dilated(n_tan, out_dir / "skin_normal.png", (0.5, 0.5, 1.0))
    _save_dilated(np.column_stack([ao_val, ao_val, ao_val]), out_dir / "skin_ao.png", (1.0, 1.0, 1.0))

    # ── 5. Dedicated Natural Fingernail Albedo Texture (512 x 512, canonical [0,1]^2) ──
    # u in [0,1] across nail width (0.5 = midline), v in [0,1] proximal cuticle (0) -> distal free edge (1)
    nh = nw = 512
    uu = (np.arange(nw, dtype=np.float64) + 0.5) / nw
    vv = 1.0 - (np.arange(nh, dtype=np.float64) + 0.5) / nh  # OBJ v=0 bottom, v=1 top
    U, Vg = np.meshgrid(uu, vv)
    dx_n = (U - 0.5) * 2.0  # [-1, 1]

    # Healthy rosy-pink translucent nail bed base (sRGB)
    nr = np.full((nh, nw), 0.90, dtype=np.float64)
    ng = np.full((nh, nw), 0.69, dtype=np.float64)
    nb = np.full((nh, nw), 0.64, dtype=np.float64)

    # Subtle curved lunula (pale whitish half-moon at proximal nail base)
    lunula_edge = 0.23 - 0.15 * (dx_n ** 2)
    lunula = np.clip((lunula_edge - Vg) / 0.055, 0.0, 1.0) * np.clip((Vg - 0.03) / 0.035, 0.0, 1.0)
    nr = nr * (1.0 - 0.65 * lunula) + 0.97 * (0.65 * lunula)
    ng = ng * (1.0 - 0.65 * lunula) + 0.92 * (0.65 * lunula)
    nb = nb * (1.0 - 0.65 * lunula) + 0.88 * (0.65 * lunula)

    # Natural ivory-cream distal free edge (subtle un-manicured curved smile line)
    free_line = 0.81 - 0.07 * (dx_n ** 2)
    free_edge = np.clip((Vg - free_line) / 0.055, 0.0, 1.0)
    nr = nr * (1.0 - 0.70 * free_edge) + 0.95 * (0.70 * free_edge)
    ng = ng * (1.0 - 0.70 * free_edge) + 0.91 * (0.70 * free_edge)
    nb = nb * (1.0 - 0.70 * free_edge) + 0.84 * (0.70 * free_edge)

    # Gentle cuticle shadow right along v < 0.07 & lateral nail fold darkening
    cuticle = np.clip((0.08 - Vg) / 0.07, 0.0, 1.0)
    lat_fold = np.clip((np.abs(dx_n) - 0.78) / 0.22, 0.0, 1.0) ** 1.5
    edge_dark = 0.15 * cuticle + 0.11 * lat_fold
    nr -= edge_dark * 0.7
    ng -= edge_dark * 1.1
    nb -= edge_dark * 1.1

    # Ultra-subtle longitudinal keratin ridges
    ridges = 0.0035 * np.sin(U * 90.0 * math.pi) + 0.0020 * np.sin(U * 195.0 * math.pi + 1.1)
    nr = np.clip(nr + ridges, 0.0, 1.0)
    ng = np.clip(ng + ridges * 0.9, 0.0, 1.0)
    nb = np.clip(nb + ridges * 0.8, 0.0, 1.0)

    nail_u8 = np.clip(np.round(np.stack([nb, ng, nr], axis=-1) * 255.0), 0, 255).astype(np.uint8)
    cv2.imwrite(str(out_dir / "nail_albedo.png"), nail_u8)


def prepare_hand_assets(mh_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with (mh_dir / "default.mhskel").open("r", encoding="utf-8") as f:
        skel = json.load(f)
    with (mh_dir / "default_weights.mhw").open("r", encoding="utf-8") as f:
        wdata = json.load(f)["weights"]

    verts_raw: List[List[float]] = []
    uvs_raw: List[List[float]] = []
    body_faces: List[Tuple[List[int], List[int]]] = []
    cur_g = ""
    with (mh_dir / "base.obj").open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                verts_raw.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                uvs_raw.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("g "):
                cur_g = line.strip()[2:]
            elif line.startswith("f ") and cur_g == "body":
                toks = line.split()[1:]
                fv = [int(t.split("/")[0]) - 1 for t in toks]
                ft = [int(t.split("/")[1]) - 1 for t in toks]
                body_faces.append((fv, ft))

    verts_m = np.array(verts_raw, dtype=np.float64) * 0.1  # MakeHuman dm -> meters
    uvs_all = np.array(uvs_raw, dtype=np.float64)
    jdict = skel["joints"]
    def jpos(name: str) -> np.ndarray:
        return verts_m[jdict[name]].mean(axis=0)

    # Local right-hand palm basis (+X radial, +Y dorsal, +Z distal, WRIST at origin)
    w_head = jpos(skel["bones"]["wrist.R"]["head"])
    m2_tail = jpos(skel["bones"]["metacarpal2.R"]["tail"])
    m1_tail = jpos(skel["bones"]["metacarpal1.R"]["tail"])
    m4_tail = jpos(skel["bones"]["metacarpal4.R"]["tail"])
    z_dist = _unit(m2_tail - w_head)
    x_rad = _unit(m1_tail - m4_tail - np.dot(m1_tail - m4_tail, z_dist) * z_dist)
    y_dors = _unit(np.cross(z_dist, x_rad))
    R_palm = np.vstack([x_rad, y_dors, z_dist])
    V_all = (verts_m - w_head) @ R_palm.T

    # Gather right hand + forearm weights
    r_bones = list(MH_BONE_TO_IDX.keys())
    v_weights: Dict[int, Dict[str, float]] = {}
    for b in r_bones:
        for idx, wt in wdata[b]:
            if wt > 1e-5:
                v_weights.setdefault(idx, {})[b] = float(wt)
    arm_set = {idx for idx, wd in v_weights.items() if sum(wd.values()) > 0.5}
    sel_faces = [(fv, ft) for fv, ft in body_faces if all(v in arm_set for v in fv)]

    # Compute ring distance from open proximal elbow boundary to cleanly split:
    # - trim rings < 2 (jagged elbow cut) -> clean ring 2 proximal forearm cut!
    # - ring <= 11 = forearm_skin (part 0), ring > 11 = hand_skin (part 1)
    edge_f = defaultdict(list)
    adj = defaultdict(set)
    for fi, (fv, _) in enumerate(sel_faces):
        for k in range(len(fv)):
            a, b = fv[k], fv[(k + 1) % len(fv)]
            edge_f[(min(a, b), max(a, b))].append(fi)
            adj[a].add(b); adj[b].add(a)
    bnd_v = {v for (a, b), fl in edge_f.items() if len(fl) == 1 for v in (a, b)}
    ring_dist = {v: 0 for v in bnd_v}
    q = deque(bnd_v)
    while q:
        u = q.popleft()
        for nb in adj[u]:
            if nb not in ring_dist:
                ring_dist[nb] = ring_dist[u] + 1
                q.append(nb)

    # Detect exact fingernail plates BEFORE trimming
    nail_sets = _detect_hm08_nails(V_all, sel_faces, v_weights, skel, verts_m, w_head, R_palm)
    face_to_nail_digit: Dict[int, int] = {}
    for d, fset in nail_sets.items():
        for fi in fset:
            face_to_nail_digit[fi] = d

    # Filter faces: keep only faces with min ring_dist >= 2 (clean circular forearm ring cut!)
    # Split forearm_skin (part 0, class 7) vs hand_skin (part 1, class 6) cleanly along the
    # planar anatomical sleeve-cuff plane (z_mean <= -0.028 m, tucked right under the folded
    # sleeve cuff hem at wr.lerp(fa, 0.16)!) so 100% of exposed bare wrist+hand skin forms ONE
    # unbroken continuous draw with ZERO SSS/denoiser draw-ID discontinuity!
    kept_faces = []
    kept_parts = []
    kept_digits = []
    for fi, (fv, ft) in enumerate(sel_faces):
        if min(ring_dist[v] for v in fv) < 2:
            continue
        z_face = float(V_all[fv, 2].mean())
        if fi in face_to_nail_digit:
            part = 2
            dig = face_to_nail_digit[fi]
        elif z_face <= -0.028:
            part = 0  # forearm_skin (proximal to sleeve cuff hem)
            dig = 0
        else:
            part = 1  # hand_skin (exposed bare wrist + palm + fingers)
            dig = 0
        kept_faces.append((fv, ft))
        kept_parts.append(part)
        kept_digits.append(dig)

    # Compact vertex & UV indices
    old_v_list = sorted({v for fv, _ in kept_faces for v in fv})
    old2new_v = {ov: i for i, ov in enumerate(old_v_list)}
    V_mh = V_all[old_v_list].copy()

    # Build 17-bone normalized weight matrix on compact vertices
    W17 = np.zeros((len(old_v_list), NUM_BONES), dtype=np.float64)
    for new_i, old_i in enumerate(old_v_list):
        wd = v_weights.get(old_i, {})
        for bname, wt in wd.items():
            W17[new_i, MH_BONE_TO_IDX[bname]] += wt
        s = float(W17[new_i].sum())
        if s > 1e-9:
            W17[new_i] /= s
        else:
            W17[new_i, 1] = 1.0

    # Gentle weight smoothing (2 passes) on palm/wrist vertices ONLY (never fingers/nails) for buttery wrist bending
    c_adj = defaultdict(set)
    for fv, _ in kept_faces:
        m = [old2new_v[v] for v in fv]
        for k in range(4):
            c_adj[m[k]].add(m[(k + 1) % 4])
            c_adj[m[(k + 1) % 4]].add(m[k])
    for _ in range(2):
        W_next = W17.copy()
        for i in range(len(old_v_list)):
            # Smooth transition across wrist (bones 0 and 1) and MCP knuckle bases
            if W17[i, 0] + W17[i, 1] > 0.15 and c_adj[i]:
                nb_w = np.mean([W17[nb] for nb in c_adj[i]], axis=0)
                W_next[i] = 0.65 * W17[i] + 0.35 * nb_w
                W_next[i] /= max(float(W_next[i].sum()), 1e-12)
        W17 = W_next

    # Calibrate MakeHuman hm08 rest pose smoothly onto exact ANSUR II canonical rest skeleton!
    V_cal, an_orig, an_rots = _calibrate_hm08_to_ansur(V_mh, W17, skel, verts_m, w_head, R_palm)

    # Compact UVs and repack the 2 UV islands cleanly into [0, 1]^2!
    old_t_list = sorted({t for _, ft in kept_faces for t in ft})
    old2new_t = {ot: i for i, ot in enumerate(old_t_list)}
    UV_compact = uvs_all[old_t_list].copy()

    # Connected UV components -> island 0 (hand, u > 0.25) and island 1 (forearm, u < 0.25)
    hand_uv_mask = UV_compact[:, 0] > 0.25
    fa_uv_mask = ~hand_uv_mask
    if np.any(hand_uv_mask):
        h_min = UV_compact[hand_uv_mask].min(axis=0)
        h_max = UV_compact[hand_uv_mask].max(axis=0)
        h_span = float(max(h_max - h_min))
        # Map hand island into u in [0.02, 0.74], v in [0.04, 0.96] preserving exact aspect ratio!
        sc_h = min(0.72 / max(h_max[0] - h_min[0], 1e-6), 0.92 / max(h_max[1] - h_min[1], 1e-6))
        UV_compact[hand_uv_mask, 0] = 0.02 + (UV_compact[hand_uv_mask, 0] - h_min[0]) * sc_h
        UV_compact[hand_uv_mask, 1] = 0.04 + (UV_compact[hand_uv_mask, 1] - h_min[1]) * sc_h
    if np.any(fa_uv_mask):
        f_min = UV_compact[fa_uv_mask].min(axis=0)
        f_max = UV_compact[fa_uv_mask].max(axis=0)
        sc_f = min(0.20 / max(f_max[0] - f_min[0], 1e-6), 0.42 / max(f_max[1] - f_min[1], 1e-6))
        UV_compact[fa_uv_mask, 0] = 0.78 + (UV_compact[fa_uv_mask, 0] - f_min[0]) * sc_f
        UV_compact[fa_uv_mask, 1] = 0.04 + (UV_compact[fa_uv_mask, 1] - f_min[1]) * sc_f

    quads_c = [[old2new_v[v] for v in fv] for fv, _ in kept_faces]
    quvs_c = [[old2new_t[t] for t in ft] for _, ft in kept_faces]

    # 1 level of Catmull-Clark subdivision -> silky smooth continuous anatomy!
    sub_V, sub_W17, sub_quads, sub_UV, sub_quvs, sub_parts, sub_digits = _catmull_clark_subdivide(
        V_cal, W17, quads_c, UV_compact, quvs_c, kept_parts, kept_digits
    )

    # Cap the proximal forearm open loop so forearm_skin is completely closed/watertight
    sub_ef = defaultdict(list)
    for fi, qv in enumerate(sub_quads):
        for k in range(4):
            a, b = qv[k], qv[(k + 1) % 4]
            sub_ef[(min(a, b), max(a, b))].append((fi, a, b))
    open_edges = [(a, b) for _, lst in sub_ef.items() if len(lst) == 1 for (_, a, b) in lst]
    cap_tris: List[Tuple[int, int, int]] = []
    if open_edges:
        cap_ring_v = sorted({v for e in open_edges for v in e})
        cap_center = sub_V[cap_ring_v].mean(axis=0)
        cap_w = np.zeros(NUM_BONES, dtype=np.float64)
        cap_w[0] = 1.0  # forearm bone
        cap_vid = len(sub_V)
        sub_V = np.vstack([sub_V, cap_center[None, :]])
        sub_W17 = np.vstack([sub_W17, cap_w[None, :]])
        cap_uid = len(sub_UV)
        sub_UV = np.vstack([sub_UV, np.array([[0.88, 0.25]], dtype=np.float64)])
        # Orient cap outward (-Z along proximal forearm): flip open edge (b, a, cap_vid)
        for a, b in open_edges:
            cap_tris.append((b, a, cap_vid))

    # Build final render vertices split cleanly at UV seams AND dedicated nail vertices!
    # Keep weld_id pointing to the canonical 3D vertex so smooth normals stay 100% continuous
    # across UV seams AND across the forearm/hand semantic wrist seam!
    ansur_lms = canonical_ansur_rest_landmarks(186.0, 83.0)

    # Precompute smooth rest normals per 3D vertex (for subtle nail plate anatomical thickness lift!)
    rest_v_nrm = np.zeros_like(sub_V)
    for qv in sub_quads:
        p0, p1, p2, p3 = sub_V[qv[0]], sub_V[qv[1]], sub_V[qv[2]], sub_V[qv[3]]
        fn = np.cross(p2 - p0, p3 - p1)
        for vi in qv:
            rest_v_nrm[vi] += fn
    rest_v_nrm /= np.maximum(np.linalg.norm(rest_v_nrm, axis=1, keepdims=True), 1e-12)

    # Final vertex arrays
    out_pos: List[np.ndarray] = []
    out_uv: List[np.ndarray] = []
    out_w17: List[np.ndarray] = []
    out_part: List[int] = []
    out_weld: List[int] = []

    skin_vmap: Dict[Tuple[int, int], int] = {}
    def _get_skin_vert(vid: int, uid: int, part_hint: int) -> int:
        key = (vid, uid)
        if key in skin_vmap:
            return skin_vmap[key]
        idx = len(out_pos)
        out_pos.append(sub_V[vid].copy())
        out_uv.append(sub_UV[uid].copy())
        out_w17.append(sub_W17[vid].copy())
        out_part.append(part_hint)
        out_weld.append(vid)  # Shared 3D weld ID -> 0° normal discontinuity across UV & wrist seams!
        skin_vmap[key] = idx
        return idx

    tris_forearm: List[Tuple[int, int, int]] = []
    tris_hand: List[Tuple[int, int, int]] = []
    tris_nails: List[Tuple[int, int, int]] = []

    # Collect skin quads (part 0 = forearm, part 1 = hand)
    # Note: part 2 (nail) faces ALSO exist underneath as nail-bed skin OR solely as nail?
    # Keeping them solely in part 2 (fingernails) makes the surface single-sheet (zero z-fighting!)
    # while sharing exact boundary ring vertices (flush cuticle contact, subtle dorsal keratin arch!).
    nail_quads_by_digit: Dict[int, List[List[int]]] = defaultdict(list)
    for fi, (qv, qt, pt, dig) in enumerate(zip(sub_quads, sub_quvs, sub_parts, sub_digits)):
        if pt == 2:
            nail_quads_by_digit[dig].append(qv)
            continue
        m = [_get_skin_vert(qv[k], qt[k], pt) for k in range(4)]
        # Split quad along shorter diagonal for best triangle quality
        d02 = float(np.linalg.norm(sub_V[qv[0]] - sub_V[qv[2]]))
        d13 = float(np.linalg.norm(sub_V[qv[1]] - sub_V[qv[3]]))
        tpair = [(m[0], m[1], m[2]), (m[0], m[2], m[3])] if d02 <= d13 else [(m[0], m[1], m[3]), (m[1], m[2], m[3])]
        if pt == 0:
            tris_forearm.extend(tpair)
        else:
            tris_hand.extend(tpair)

    # Add proximal forearm cap triangles (part 0)
    if open_edges:
        # Map open edge ring vertices to an existing skin UV vertex
        v_to_any_skin = {}
        for (vid, uid), idx in skin_vmap.items():
            v_to_any_skin.setdefault(vid, idx)
        cap_idx = _get_skin_vert(cap_vid, cap_uid, 0)
        for a, b, _ in cap_tris:
            tris_forearm.append((v_to_any_skin[a], v_to_any_skin[b], cap_idx))

    # Build dedicated fingernail vertices (part 2) with exact canonical [0, 1]^2 nail UVs
    # AND subtle anatomical dorsal keratin elevation (0 mm on cuticle/side boundary, +0.20 mm center, +0.26 mm free tip)!
    next_nail_weld = len(sub_V)
    for dig in range(1, 6):
        nquads = nail_quads_by_digit.get(dig, [])
        if not nquads:
            continue
        # Find boundary vertices of this digit's nail plate
        nef = defaultdict(int)
        nverts_set = set()
        for qv in nquads:
            for k in range(4):
                a, b = qv[k], qv[(k + 1) % 4]
                nef[(min(a, b), max(a, b))] += 1
                nverts_set.add(a)
        bnd_nail = {v for (a, b), cnt in nef.items() if cnt == 1 for v in (a, b)}

        # Project nail vertices onto distal phalanx bone frame (bone_idx = 4, 7, 10, 13, 16)
        b_dist = 4 + (dig - 1) * 3
        b_o = an_orig[b_dist]
        b_R = an_rots[b_dist]  # columns: X_rad, Y_dors, Z_dist
        nv_list = sorted(nverts_set)
        loc = (sub_V[nv_list] - b_o[None, :]) @ b_R  # (K, 3): [x_across, y_dors, z_along]
        x_min, x_max = float(loc[:, 0].min()), float(loc[:, 0].max())
        z_min, z_max = float(loc[:, 2].min()), float(loc[:, 2].max())

        # Dedicated nail vertices get their own weld IDs for crisp nail-edge specular reflections!
        local_nv_map: Dict[int, int] = {}
        for k_i, vid in enumerate(nv_list):
            u_n = (loc[k_i, 0] - x_min) / max(x_max - x_min, 1e-6)
            v_n = (loc[k_i, 2] - z_min) / max(z_max - z_min, 1e-6)
            # Subtle keratin arch: flush on cuticle/lateral boundary, slightly proud on nail body & free edge
            pos_v = sub_V[vid].copy()
            if vid not in bnd_nail:
                lift = 0.00016 + 0.00012 * v_n  # 0.16..0.28 mm realistic nail plate thickness
                pos_v += rest_v_nrm[vid] * lift
            elif v_n > 0.78:
                # Distal free edge rises very gently (~0.10 mm) so nail edge catches light cleanly
                pos_v += rest_v_nrm[vid] * (0.00010 * (v_n - 0.78) / 0.22)
            # Pin nail weights strictly to distal phalanx bone so nail is rigid keratin (zero rubbery bending!)
            w_nail = np.zeros(NUM_BONES, dtype=np.float64)
            w_nail[b_dist] = 1.0

            idx = len(out_pos)
            out_pos.append(pos_v)
            out_uv.append(np.array([u_n, v_n], dtype=np.float64))
            out_w17.append(w_nail)
            out_part.append(2)
            out_weld.append(next_nail_weld)
            next_nail_weld += 1
            local_nv_map[vid] = idx

        for qv in nquads:
            m = [local_nv_map[v] for v in qv]
            tris_nails.append((m[0], m[1], m[2]))
            tris_nails.append((m[0], m[2], m[3]))

    # Convert final arrays
    V_final = np.array(out_pos, dtype=np.float64)
    UV_final = np.array(out_uv, dtype=np.float64)
    W17_final = np.array(out_w17, dtype=np.float64)
    part_final = np.array(out_part, dtype=np.int32)
    weld_final = np.array(out_weld, dtype=np.int32)
    num_welds = int(next_nail_weld)

    # Extract top-4 bone indices + normalized weights per vertex
    num_verts = len(V_final)
    b_idx4 = np.zeros((num_verts, 4), dtype=np.uint32)
    b_wt4 = np.zeros((num_verts, 4), dtype=np.float32)
    for i in range(num_verts):
        order = np.argsort(-W17_final[i])[:4]
        ws = W17_final[i, order]
        s = float(ws.sum())
        if s > 1e-12:
            ws = ws / s
        else:
            order = np.array([1, 0, 0, 0])
            ws = np.array([1.0, 0.0, 0.0, 0.0])
        b_idx4[i] = order.astype(np.uint32)
        b_wt4[i] = ws.astype(np.float32)

    # Apply smooth C2 anatomical fingertip pad rounding (softens MakeHuman distal wedges/beaks
    # into rounded human fingertip pads while keeping nail plates & UV/wrist seams flush!)
    V_final = _polish_fingertip_pads(
        V_final, part_final, b_idx4, b_wt4.astype(np.float64), an_orig, an_rots
    )

    tris_fa_arr = np.array(tris_forearm, dtype=np.uint32)
    tris_hd_arr = np.array(tris_hand, dtype=np.uint32)
    tris_nl_arr = np.array(tris_nails, dtype=np.uint32)

    # Compute smooth welded rest normals for texture baking
    weld_nrm = np.zeros((num_welds, 3), dtype=np.float64)
    for arr in (tris_fa_arr, tris_hd_arr, tris_nl_arr):
        p0 = V_final[arr[:, 0]]
        p1 = V_final[arr[:, 1]]
        p2 = V_final[arr[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        for c in range(3):
            np.add.at(weld_nrm, weld_final[arr[:, c]], fn)
    weld_nrm /= np.maximum(np.linalg.norm(weld_nrm, axis=1, keepdims=True), 1e-12)
    N_final = weld_nrm[weld_final]

    # Check triangle winding consistency (verify outward normals on forearm + hand)
    # Note: MakeHuman base.obj uses standard CCW outward winding; verify sign via wrist-to-surface dot!
    wrist_center = np.array([0.0, 0.0, -0.04])
    fa_sample = V_final[tris_fa_arr[:, 0]] - wrist_center
    fa_fn = np.cross(
        V_final[tris_fa_arr[:, 1]] - V_final[tris_fa_arr[:, 0]],
        V_final[tris_fa_arr[:, 2]] - V_final[tris_fa_arr[:, 0]],
    )
    outward_frac = float(np.mean(np.sum(fa_sample * fa_fn, axis=1) > 0.0))
    print(f"Outward triangle winding check on forearm: {outward_frac*100:.1f}%")
    if outward_frac < 0.5:
        print("  -> Flipping triangle winding to ensure strictly outward CCW normals!")
        tris_fa_arr = tris_fa_arr[:, [0, 2, 1]]
        tris_hd_arr = tris_hd_arr[:, [0, 2, 1]]
        tris_nl_arr = tris_nl_arr[:, [0, 2, 1]]
        N_final = -N_final

    # Serialize compact binary assets/hand/mh_hand_v2.bin
    bin_path = out_dir / "mh_hand_v2.bin"
    buf = bytearray()
    # Header: 16 words = 64 bytes
    buf += struct.pack(
        "<8I2f6I",
        HAND_ASSET_MAGIC,
        HAND_ASSET_VERSION,
        num_verts,
        num_welds,
        NUM_BONES,
        len(tris_fa_arr),
        len(tris_hd_arr),
        len(tris_nl_arr),
        0.186,  # ref_hand_length_m
        0.083,  # ref_hand_breadth_m
        0, 0, 0, 0, 0, 0,
    )
    # Section 1: 17 canonical rest bone frames (17 * 12 f32)
    for b in range(NUM_BONES):
        o = an_orig[b]
        R = an_rots[b]
        buf += struct.pack(
            "<12f",
            float(o[0]), float(o[1]), float(o[2]),
            float(R[0, 0]), float(R[1, 0]), float(R[2, 0]),
            float(R[0, 1]), float(R[1, 1]), float(R[2, 1]),
            float(R[0, 2]), float(R[1, 2]), float(R[2, 2]),
        )
    # Section 2: Vertex rest positions, UVs, part, weld_id (num_verts * 7 words: 5 f32 + 2 u32)
    for i in range(num_verts):
        buf += struct.pack(
            "<5f2I",
            float(V_final[i, 0]), float(V_final[i, 1]), float(V_final[i, 2]),
            float(UV_final[i, 0]), float(UV_final[i, 1]),
            int(part_final[i]), int(weld_final[i]),
        )
    # Section 3: Skinning bone indices (4 u32) + weights (4 f32)
    for i in range(num_verts):
        buf += struct.pack(
            "<4I4f",
            int(b_idx4[i, 0]), int(b_idx4[i, 1]), int(b_idx4[i, 2]), int(b_idx4[i, 3]),
            float(b_wt4[i, 0]), float(b_wt4[i, 1]), float(b_wt4[i, 2]), float(b_wt4[i, 3]),
        )
    # Section 4: Triangle index tables (forearm, hand, nails)
    for arr in (tris_fa_arr, tris_hd_arr, tris_nl_arr):
        buf += arr.astype("<u4").tobytes()

    bin_path.write_bytes(bytes(buf))
    bin_sha = hashlib.sha256(bytes(buf)).hexdigest()
    print(
        f"Wrote {bin_path} ({len(buf)/1024:.1f} KB, sha256={bin_sha[:16]}...)\n"
        f"  verts={num_verts} (welds={num_welds}), forearm_tris={len(tris_fa_arr)}, "
        f"hand_tris={len(tris_hd_arr)}, nail_tris={len(tris_nl_arr)}"
    )

    # Bake regional skin & nail PBR maps
    skin_tris_all = np.vstack([tris_fa_arr, tris_hd_arr])
    _bake_regional_skin_maps(V_final, N_final, UV_final, skin_tris_all, ansur_lms, out_dir, tex_size=1024)
    print(f"Baked regional PBR textures in {out_dir}")

    # Write provenance & CC0 license documentation
    (out_dir / "LICENSE_CC0.md").write_text(
        "# Hand + Forearm Asset Provenance & License (CC0 1.0 Universal)\n\n"
        "## Upstream Geometry & Skinning Weights\n"
        "- **Asset:** Right hand and forearm mesh subset extracted from MakeHuman `hm08` base mesh (`base.obj`),\n"
        "  skeleton (`default.mhskel`), and default vertex weights (`default_weights.mhw`).\n"
        "- **Upstream Repository:** `https://github.com/makehumancommunity/makehuman` (`master` branch).\n"
        "- **License:** **CC0 1.0 Universal** (explicitly released to CC0 in September 2020 by Data Collection AB,\n"
        "  Joel Palmius, and Jonas Hauquier; see MakeHuman `LICENSE.md` Section C and file headers).\n"
        "- **Derivative Preprocessing:** Extracted right hand + forearm (`body` group), trimmed cleanly at proximal\n"
        "  forearm ring, split semantically along wrist crease (`forearm_skin` vs `hand_skin` with shared welded\n"
        "  boundary vertices/normals), separated sculpted dorsal fingernail plates, calibrated rest pose to the\n"
        "  canonical ANSUR II 21-landmark skeleton (`L=186 mm, B=83 mm`), subdivided 1× via Catmull-Clark, and\n"
        "  packed into `mh_hand_v2.bin` via `scripts/prepare_hand_assets.py`.\n\n"
        "## Regional Skin & Nail PBR Maps\n"
        "- `skin_albedo.png`, `skin_rough_sss.png`, `skin_normal.png`, `skin_ao.png`, `nail_albedo.png`:\n"
        "  Procedurally synthesized in deterministic Python (`scripts/prepare_hand_assets.py`) directly from\n"
        "  3D anatomical coordinates of the calibrated mesh (original experiment code, zero external photo scans).\n",
        encoding="utf-8",
    )


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _polish_fingertip_pads(
    rest_pos: np.ndarray,
    part_ids: np.ndarray,
    bone_indices: np.ndarray,
    bone_weights: np.ndarray,
    rest_origins: np.ndarray,
    rest_rots: np.ndarray,
) -> np.ndarray:
    """Smooth C2 anatomical fingertip pad rounding in canonical distal bone frames.

    MakeHuman hm08's raw distal phalanges taper sharply upward on the palmar underside
    (forming beak-like wedges on fingers II-V and an overly elongated tapered thumb tip).
    This C2 sculpt:
      1. Gently rounds excess distal beak length identically on skin & nail vertices
         (keeping nail-bed boundary continuity at ~0.00-0.10 mm with zero stretching).
      2. Plumps the soft palmar fingertip cushion strictly below each digit's nail border
         (zero shift on dorsal nail plates or nail-bed border vertices).
      3. Preserves exact UV-seam and wrist-seam weld identity (`0.000000 mm` seam gap).
    """
    P = rest_pos.astype(np.float64).copy()
    # (bone_idx, z_start_mm, z_max_raw_mm, z_pull_mm, pulp_dy_mm, width_boost, y_fade_hi_mm)
    # y_fade_hi_mm is strictly below each digit's nail-plate minimum Y (thumb: +0.33, index: +2.15,
    # middle: +4.20, ring: +3.44, pinky: +3.27) so both skin nail-border and nail plate get
    # IDENTICAL dx=0, dy=0 and identical monotonic dz -> zero nail-border step or detachment!
    specs = [
        (4, 18.0, 34.76, 3.8, 1.30, 0.10, 0.10),   # thumb (nail y >= +0.33 mm)
        (7, 8.5, 19.90, 0.8, 1.75, 0.08, 1.85),    # index (nail y >= +2.15 mm)
        (10, 9.5, 21.24, 1.2, 2.00, 0.08, 3.00),   # middle (nail y >= +4.20 mm)
        (13, 9.5, 21.50, 1.9, 2.20, 0.10, 2.70),   # ring (nail y >= +3.44 mm)
        (16, 7.0, 17.18, 1.2, 1.90, 0.11, 2.60),   # pinky (nail y >= +3.27 mm)
    ]
    for b_idx, z0_mm, zmax_mm, z_pull_mm, pulp_dy_mm, w_boost, y_hi in specs:
        w_b = np.sum(np.where(bone_indices == b_idx, bone_weights, 0.0), axis=1)
        m = w_b > 0.01
        if not np.any(m):
            continue
        o = rest_origins[b_idx]
        R = rest_rots[b_idx]  # columns: X_rad, Y_dors, Z_dist
        loc = (P[m] - o[None, :]) @ R * 1e3
        x, y, z = loc[:, 0], loc[:, 1], loc[:, 2]

        t_z = np.clip((z - z0_mm) / max(zmax_mm - z0_mm, 1e-6), 0.0, 1.2)
        s_z = _smoothstep(0.0, 1.0, t_z)

        # 1. Monotonic axial tip rounding (shared identically across skin + nail!)
        dz = -z_pull_mm * (s_z ** 1.35)

        # Strict C2 fade strictly to 0.0 at y >= y_hi (always y_lo < y_hi!) so nail border stays 100% flush!
        y_lo = y_hi - 2.6
        palmar_fade = np.where(part_ids[m] == 2, 0.0, 1.0 - _smoothstep(y_lo, y_hi, y))

        # 2. Gentle distal palmar-lateral fullness (fades strictly to 0 before nail border!)
        lat_env = _smoothstep(0.25, 0.85, t_z) * (1.0 - 0.12 * _smoothstep(0.92, 1.05, t_z))
        dx = x * (w_boost * lat_env * palmar_fade)

        # 3. Rounded palmar fingertip pulp cushion (fades strictly to 0 before nail border!)
        dome_z = _smoothstep(0.10, 0.60, t_z) * (1.0 - 0.30 * _smoothstep(0.90, 1.06, t_z))
        r_x_norm = np.abs(x) / max(float(np.percentile(np.abs(x), 95)), 4.0)
        dome_x = np.cos(np.clip(r_x_norm, 0.0, 1.0) * 0.42 * math.pi) ** 1.25
        dy = -pulp_dy_mm * dome_z * dome_x * palmar_fade

        blend = _smoothstep(0.05, 0.65, w_b[m])
        loc_new = np.column_stack([x + blend * dx, y + blend * dy, z + blend * dz])
        P[m] = o[None, :] + (loc_new * 1e-3) @ R.T
    return P


RAW_HM08_BIN_SHA256 = "f076111719c1d1c2d71970400f8ca8ccc85a22ff78075960124f14e1871be763"


def polish_pads_from_bin(bin_path: Path, out_dir: Path, tex_size: int = 1024) -> None:
    """Deterministically apply `_polish_fingertip_pads` to the committed raw hm08 `mh_hand_v2.bin` and re-bake maps."""
    from handwriting_synth.hand_mesh import load_hand_rest_asset

    raw_bytes = bin_path.read_bytes()
    cur_sha = hashlib.sha256(raw_bytes).hexdigest()
    if cur_sha != RAW_HM08_BIN_SHA256:
        raise RuntimeError(
            f"Refusing to double-apply pad polish: {bin_path} sha256={cur_sha[:16]}... "
            f"does not match raw hm08 baseline {RAW_HM08_BIN_SHA256[:16]}..."
        )
    asset = load_hand_rest_asset(bin_path)
    V_new = _polish_fingertip_pads(
        asset.rest_pos,
        asset.part_ids,
        asset.bone_indices,
        asset.bone_weights,
        asset.rest_origins,
        asset.rest_rots,
    )

    buf = bytearray()
    buf += struct.pack(
        "<8I2f6I",
        HAND_ASSET_MAGIC,
        HAND_ASSET_VERSION,
        asset.num_verts,
        asset.num_welds,
        asset.num_bones,
        len(asset.tris_forearm),
        len(asset.tris_hand),
        len(asset.tris_nails),
        float(asset.ref_hand_length_m),
        float(asset.ref_hand_breadth_m),
        0, 0, 0, 0, 0, 0,
    )
    for b in range(asset.num_bones):
        o = asset.rest_origins[b]
        R = asset.rest_rots[b]
        buf += struct.pack(
            "<12f",
            float(o[0]), float(o[1]), float(o[2]),
            float(R[0, 0]), float(R[1, 0]), float(R[2, 0]),
            float(R[0, 1]), float(R[1, 1]), float(R[2, 1]),
            float(R[0, 2]), float(R[1, 2]), float(R[2, 2]),
        )
    for i in range(asset.num_verts):
        buf += struct.pack(
            "<5f2I",
            float(V_new[i, 0]), float(V_new[i, 1]), float(V_new[i, 2]),
            float(asset.uvs[i, 0]), float(asset.uvs[i, 1]),
            int(asset.part_ids[i]), int(asset.weld_ids[i]),
        )
    for i in range(asset.num_verts):
        buf += struct.pack(
            "<4I4f",
            int(asset.bone_indices[i, 0]), int(asset.bone_indices[i, 1]),
            int(asset.bone_indices[i, 2]), int(asset.bone_indices[i, 3]),
            float(asset.bone_weights[i, 0]), float(asset.bone_weights[i, 1]),
            float(asset.bone_weights[i, 2]), float(asset.bone_weights[i, 3]),
        )
    for arr in (asset.tris_forearm, asset.tris_hand, asset.tris_nails):
        buf += arr.astype("<u4").tobytes()

    bin_path.write_bytes(bytes(buf))
    new_sha = hashlib.sha256(bytes(buf)).hexdigest()
    print(f"Polished fingertip pads in {bin_path} ({len(buf)/1024:.1f} KB, sha256={new_sha[:16]}...)")
    retexture_from_bin(bin_path, out_dir, tex_size=tex_size)


def retexture_from_bin(bin_path: Path, out_dir: Path, tex_size: int = 1024) -> None:
    """Deterministically re-bake regional skin & nail PBR maps directly from `mh_hand_v2.bin`."""
    from handwriting_synth.hand_mesh import load_hand_rest_asset

    asset = load_hand_rest_asset(bin_path)
    weld_nrm = np.zeros((asset.num_welds, 3), dtype=np.float64)
    for arr in (asset.tris_forearm, asset.tris_hand, asset.tris_nails):
        p0 = asset.rest_pos[arr[:, 0]]
        p1 = asset.rest_pos[arr[:, 1]]
        p2 = asset.rest_pos[arr[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        for c in range(3):
            np.add.at(weld_nrm, asset.weld_ids[arr[:, c]], fn)
    weld_nrm /= np.maximum(np.linalg.norm(weld_nrm, axis=1, keepdims=True), 1e-12)
    N_final = weld_nrm[asset.weld_ids]
    ansur_lms = canonical_ansur_rest_landmarks(
        asset.ref_hand_length_m * 1e3, asset.ref_hand_breadth_m * 1e3
    )
    skin_tris_all = np.vstack([asset.tris_forearm, asset.tris_hand])
    out_dir.mkdir(parents=True, exist_ok=True)
    _bake_regional_skin_maps(asset.rest_pos, N_final, asset.uvs, skin_tris_all, ansur_lms, out_dir, tex_size=tex_size)
    print(f"Re-baked regional PBR textures from {bin_path} -> {out_dir}")


if __name__ == "__main__":
    if "--polish-pads-from-bin" in sys.argv:
        polish_pads_from_bin(EXP_ROOT / "assets" / "hand" / "mh_hand_v2.bin", EXP_ROOT / "assets" / "hand")
    elif "--retexture-from-bin" in sys.argv:
        retexture_from_bin(EXP_ROOT / "assets" / "hand" / "mh_hand_v2.bin", EXP_ROOT / "assets" / "hand")
    else:
        prepare_hand_assets(EXP_ROOT / "third_party" / "makehuman", EXP_ROOT / "assets" / "hand")
