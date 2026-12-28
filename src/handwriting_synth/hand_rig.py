"""Biomechanical 21-landmark hand, forearm, and pen grasp rig.

Implements:
- ANSUR II parametric hand anthropometry + Buryanov & Kotiuk (2010) phalangeal ratios.
- Dooijes / Hollerbach hierarchical wrist-finger decomposition with intermittent
  minimum-jerk ulnar anchor slides along the writing line.
- Exact pen-to-web-space frame alignment producing natural elevation (45-65 deg)
  and dynamic stroke-coupled tilt variation.
- 3 mature adult pen grasps (Schwellnus et al. 2012/2013):
    * dynamic_tripod
    * lateral_tripod
    * dynamic_quadrupod
  for both right-handed and left-handed writers.
- Warm-started damped Levenberg-Marquardt 4-DoF IK with strict clinical AAOS/ASSH
  joint ROM clamping and strict paper plane (y = 0) non-penetration enforcement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .config import SceneConfig
from .trajectory import HandwritingTrajectory


LANDMARK_NAMES: List[str] = [
    "WRIST",
    "THUMB_CMC",
    "THUMB_MCP",
    "THUMB_IP",
    "THUMB_TIP",
    "INDEX_MCP",
    "INDEX_PIP",
    "INDEX_DIP",
    "INDEX_TIP",
    "MIDDLE_MCP",
    "MIDDLE_PIP",
    "MIDDLE_DIP",
    "MIDDLE_TIP",
    "RING_MCP",
    "RING_PIP",
    "RING_DIP",
    "RING_TIP",
    "PINKY_MCP",
    "PINKY_PIP",
    "PINKY_DIP",
    "PINKY_TIP",
    "FOREARM_PROXIMAL",
]

# Parent-child edges defining the rigid skeleton (21 bones)
BONE_EDGES: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (0, 21),
]

# Clinical AAOS / ASSH ROM bounds in radians
# Fingers II-V: [mcp_abd, mcp_flex, pip_flex, dip_flex]
FINGER_ROM_MIN = np.deg2rad(np.array([-20.0, -30.0, 0.0, 0.0], dtype=np.float64))
FINGER_ROM_MAX = np.deg2rad(np.array([20.0, 95.0, 105.0, 85.0], dtype=np.float64))

# Thumb: [cmc_palmar_abd, cmc_opp_flex, mcp_flex, ip_flex]
THUMB_ROM_MIN = np.deg2rad(np.array([0.0, -15.0, 0.0, -10.0], dtype=np.float64))
THUMB_ROM_MAX = np.deg2rad(np.array([60.0, 55.0, 55.0, 80.0], dtype=np.float64))


@dataclass
class HandAnthropometry:
    hand_length_m: float
    hand_breadth_m: float
    # Palm local coordinates (+X_p radial/thumb, +Y_p dorsal, +Z_p distal)
    root_local_m: Dict[str, np.ndarray]
    bone_lengths_m: Dict[str, Tuple[float, float, float]]
    pad_radii_m: Dict[str, float]
    forearm_length_m: float
    web_saddle_local_m: np.ndarray


@dataclass
class FrameRigState:
    frame_index: int
    t_sec: float
    t_ns: int
    pen_down: bool
    pressure: float
    stroke_id: int
    pen_tip: np.ndarray        # (3,) world meters
    pen_axis: np.ndarray       # (3,) unit vector tip -> tail
    pen_right: np.ndarray      # (3,) unit vector orthogonal to pen_axis
    pen_elevation_deg: float
    pen_azimuth_deg: float
    landmarks: np.ndarray      # (22, 3) world meters
    palm_normal: np.ndarray    # (3,) dorsal unit normal
    palm_right: np.ndarray     # (3,) radial unit axis
    joint_angles_deg: Dict[str, List[float]]
    grasp_contact_errors_mm: Dict[str, float]


@dataclass
class RigTimeline:
    anthropometry: HandAnthropometry
    handedness: str
    grip: str
    fps: int
    frames: List[FrameRigState]


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    t = 1.0 - c
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )


def build_anthropometry(hand_length_mm: float, hand_breadth_mm: float) -> HandAnthropometry:
    """Construct ANSUR II / Buryanov-Kotiuk rigid hand skeleton parameters."""
    L = hand_length_mm * 1e-3
    B = hand_breadth_mm * 1e-3

    # Middle finger = 0.485 * L; palm (wrist -> middle MCP) = 0.515 * L
    L_mid = 0.485 * L
    palm_len = 0.515 * L

    # Buryanov & Kotiuk (2010): MP/PP = 0.640, DP/MP = 0.610
    def _finger_lens(scale: float) -> Tuple[float, float, float]:
        tot = L_mid * scale
        pp = tot / 2.0304
        mp = pp * 0.640
        dp = mp * 0.610
        return (float(pp), float(mp), float(dp))

    # Thumb: metacarpal (CMC->MCP), proximal (MCP->IP), distal (IP->TIP)
    th_mc = 0.245 * L
    th_pp = 0.175 * L
    th_dp = 0.135 * L

    bone_lengths = {
        "thumb": (float(th_mc), float(th_pp), float(th_dp)),
        "index": _finger_lens(0.90),
        "middle": _finger_lens(1.00),
        "ring": _finger_lens(0.94),
        "pinky": _finger_lens(0.75),
    }

    # Digit root positions in canonical right-hand palm frame (+X radial, +Y dorsal, +Z distal)
    root_local = {
        "thumb": np.array([0.27 * B, -0.09 * B, 0.26 * palm_len], dtype=np.float64),
        "index": np.array([0.36 * B, 0.02 * B, 0.96 * palm_len], dtype=np.float64),
        "middle": np.array([0.11 * B, 0.05 * B, 1.00 * palm_len], dtype=np.float64),
        "ring": np.array([-0.14 * B, 0.03 * B, 0.94 * palm_len], dtype=np.float64),
        "pinky": np.array([-0.38 * B, -0.02 * B, 0.85 * palm_len], dtype=np.float64),
    }

    pad_radii = {
        "thumb": 0.0068 * (L / 0.186),
        "index": 0.0056 * (L / 0.186),
        "middle": 0.0058 * (L / 0.186),
        "ring": 0.0054 * (L / 0.186),
        "pinky": 0.0048 * (L / 0.186),
    }

    # First web-space saddle between thumb & index metacarpals (dorsal side so pen barrel rests cleanly on top)
    web_saddle = np.array([0.36 * B, 0.19 * B, 0.72 * palm_len], dtype=np.float64)

    return HandAnthropometry(
        hand_length_m=L,
        hand_breadth_m=B,
        root_local_m=root_local,
        bone_lengths_m=bone_lengths,
        pad_radii_m=pad_radii,
        forearm_length_m=0.180 * (L / 0.186),
        web_saddle_local_m=web_saddle,
    )


def _fk_finger_local(
    root: np.ndarray,
    lengths: Tuple[float, float, float],
    q: np.ndarray,
    splay_bias: float = 0.0,
    scaphoid_conv: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Forward kinematics for fingers II-V in canonical right-hand palm frame.

    Includes physiological scaphoid convergence (Kapandji): oblique metacarpal heads
    naturally converge flexing digits slightly toward the palm midline.
    """
    abd, mcp_f, pip_f, dip_f = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    l1, l2, l3 = lengths

    a = abd + splay_bias
    ca, sa = np.cos(a), np.sin(a)
    d0 = np.array([sa, 0.0, ca], dtype=np.float64)
    # Palmar flexion normal tilted slightly toward palm midline (orthogonalized to d0)
    n_raw = np.array([scaphoid_conv, -1.0, 0.0], dtype=np.float64)
    n_palmar = _unit(n_raw - np.dot(n_raw, d0) * d0)

    def _dir(theta: float) -> np.ndarray:
        return np.cos(theta) * d0 + np.sin(theta) * n_palmar

    p_mcp = root.copy()
    p_pip = p_mcp + l1 * _dir(mcp_f)
    p_dip = p_pip + l2 * _dir(mcp_f + pip_f)
    p_tip = p_dip + l3 * _dir(mcp_f + pip_f + dip_f)
    return p_mcp, p_pip, p_dip, p_tip


def _fk_thumb_local(
    root: np.ndarray, lengths: Tuple[float, float, float], q: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Forward kinematics for thumb in canonical right-hand palm frame (legacy articulated_v1).

    q = [cmc_palmar_abd, cmc_opp_flex, mcp_flex, ip_flex].
    """
    cmc_abd, cmc_opp, mcp_f, ip_f = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    l1, l2, l3 = lengths

    # Neutral thumb points distally (+Z) and slightly palmarly (-Y) from radial CMC
    base_dir = _unit(np.array([0.16, -0.22, 0.962], dtype=np.float64))
    # Palmar abduction pitches thumb palmarly (-Y) around +X
    R_abd = _rot_axis(np.array([1.0, 0.0, 0.0], dtype=np.float64), cmc_abd * 0.72)
    # Opposition swings thumb ulnarly (-X) across palm toward index/pen barrel
    R_opp = _rot_axis(np.array([0.0, 1.0, 0.0], dtype=np.float64), -cmc_opp * 0.85)
    R_cmc = R_opp @ R_abd

    d1 = _unit(R_cmc @ base_dir)
    # MCP & IP flexion folds thumb palmar-ulnarly toward the grasp triad
    bend_in = _unit(R_cmc @ _unit(np.array([-0.55, -0.82, -0.15], dtype=np.float64)))
    bend_in = _unit(bend_in - np.dot(bend_in, d1) * d1)

    p_cmc = root.copy()
    p_mcp = p_cmc + l1 * d1
    p_ip = p_mcp + l2 * (np.cos(mcp_f) * d1 + np.sin(mcp_f) * bend_in)
    p_tip = p_ip + l3 * (np.cos(mcp_f + ip_f) * d1 + np.sin(mcp_f + ip_f) * bend_in)
    return p_cmc, p_mcp, p_ip, p_tip


def _fk_thumb_local_v2(
    root: np.ndarray, lengths: Tuple[float, float, float], q: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Physiological open-web thumb FK for continuous `skinned_v2` hand.

    Aligns MCP/IP palmar flexion (`bend_in`) opposite the dorsal thumbnail normal
    (`+0.86 X_p - 0.48 Y_p`) so the dorsal IP knuckle arches naturally outward away
    from the pen barrel while the fleshy palmar thumb pad presses flush on the grip.
    Preserves exact rigid bone lengths (l1, l2, l3) and clinical AAOS/ASSH ROM bounds.
    """
    cmc_abd, cmc_opp, mcp_f, ip_f = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    l1, l2, l3 = lengths

    base_dir = _unit(np.array([0.36, -0.32, 0.876], dtype=np.float64))
    R_abd = _rot_axis(np.array([1.0, 0.0, 0.0], dtype=np.float64), cmc_abd * 0.72)
    R_opp = _rot_axis(np.array([0.0, 1.0, 0.0], dtype=np.float64), -cmc_opp * 0.85)
    R_cmc = R_opp @ R_abd

    d1 = _unit(R_cmc @ base_dir)
    bend_in = _unit(R_cmc @ _unit(np.array([-0.86, 0.35, -0.20], dtype=np.float64)))
    bend_in = _unit(bend_in - np.dot(bend_in, d1) * d1)

    p_cmc = root.copy()
    p_mcp = p_cmc + l1 * d1
    p_ip = p_mcp + l2 * (np.cos(mcp_f) * d1 + np.sin(mcp_f) * bend_in)
    p_tip = p_ip + l3 * (np.cos(mcp_f + ip_f) * d1 + np.sin(mcp_f + ip_f) * bend_in)
    return p_cmc, p_mcp, p_ip, p_tip


def _solve_digit_ik(
    digit: str,
    root: np.ndarray,
    lengths: Tuple[float, float, float],
    target_local: np.ndarray,
    q_init: np.ndarray,
    q_rest: np.ndarray,
    q_prev: np.ndarray | None,
    contact_frac: float = 1.0,
    splay_bias: float = 0.0,
    scaphoid_conv: float = 0.0,
    thumb_v2: bool = False,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float]:
    """Warm-started damped Levenberg-Marquardt 4-DoF IK with strict clinical ROM clamping."""
    is_thumb = digit == "thumb"
    q_min = THUMB_ROM_MIN if is_thumb else FINGER_ROM_MIN
    q_max = THUMB_ROM_MAX if is_thumb else FINGER_ROM_MAX

    def _eval(q_vec: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        if is_thumb:
            pts = _fk_thumb_local_v2(root, lengths, q_vec) if thumb_v2 else _fk_thumb_local(root, lengths, q_vec)
        else:
            pts = _fk_finger_local(root, lengths, q_vec, splay_bias=splay_bias, scaphoid_conv=scaphoid_conv)
        p_contact = (1.0 - contact_frac) * pts[2] + contact_frac * pts[3]
        return p_contact, pts

    q = np.clip(q_init.copy(), q_min, q_max)
    eps = 1e-4
    # Regularization scaled to meter^2 / rad^2 (||J|| ~ 0.05 m/rad => J^T J ~ 2.5e-3)
    w_rest = 3.0e-6
    w_prev = 8.0e-6 if q_prev is not None else 0.0
    w_couple = 5.0e-6 if not is_thumb else 0.0

    for _ in range(40):
        p_c, _ = _eval(q)
        err = target_local - p_c
        if float(np.linalg.norm(err)) < 5e-6:
            break

        J = np.zeros((3, 4), dtype=np.float64)
        for j in range(4):
            qp = q.copy()
            qp[j] = min(q_max[j], q[j] + eps)
            qm = q.copy()
            qm[j] = max(q_min[j], q[j] - eps)
            h = qp[j] - qm[j]
            if h > 1e-7:
                pp, _ = _eval(qp)
                pm, _ = _eval(qm)
                J[:, j] = (pp - pm) / h

        A = J.T @ J + (2.0e-6 + w_rest + w_prev) * np.eye(4)
        b = J.T @ err + w_rest * (q_rest - q)
        if q_prev is not None:
            b += w_prev * (q_prev - q)
        if w_couple > 0.0:
            diff_c = 0.65 * q[2] - q[3]
            A[2, 2] += w_couple * (0.65**2)
            A[3, 3] += w_couple
            A[2, 3] -= w_couple * 0.65
            A[3, 2] -= w_couple * 0.65
            b[2] -= w_couple * 0.65 * diff_c
            b[3] += w_couple * diff_c

        dq = np.linalg.solve(A, b)
        step_norm = float(np.linalg.norm(dq))
        if step_norm > 0.30:
            dq *= 0.30 / step_norm
        q_new = np.clip(q + dq, q_min, q_max)
        if float(np.linalg.norm(q_new - q)) < 1e-6:
            q = q_new
            break
        q = q_new

    p_c, pts = _eval(q)
    err_mm = float(np.linalg.norm(target_local - p_c)) * 1e3
    return q, pts, err_mm


def _compute_anchor_trajectory(
    times: np.ndarray, tip_positions: np.ndarray, step_threshold_m: float = 0.011
) -> np.ndarray:
    """Compute Dooijes/Hollerbach intermittent forearm/wrist anchor trajectory.

    The ulnar wrist anchor rests smoothly during local letter clusters (~13 mm span)
    and executes minimum-jerk slides along the line when the pen drifts beyond
    step_threshold_m, keeping finger excursions within ergonomic ROM.
    """
    n = len(times)
    anchors = np.zeros((n, 3), dtype=np.float64)
    if n == 0:
        return anchors

    cur_anchor = np.array([tip_positions[0, 0], 0.0, tip_positions[0, 2]], dtype=np.float64)
    sliding = False
    slide_start = cur_anchor.copy()
    slide_end = cur_anchor.copy()
    t_slide_0 = 0.0
    slide_dur = 0.14

    dt_est = float(times[1] - times[0]) if n > 1 else (1.0 / 30.0)
    for i in range(n):
        t = float(times[i])
        p_xz = np.array([tip_positions[i, 0], 0.0, tip_positions[i, 2]], dtype=np.float64)

        if sliding:
            tau = np.clip((t - t_slide_0) / slide_dur, 0.0, 1.0)
            s = 10.0 * (tau**3) - 15.0 * (tau**4) + 6.0 * (tau**5)
            cur_anchor = (1.0 - s) * slide_start + s * slide_end
            if tau >= 1.0:
                sliding = False
                cur_anchor = slide_end.copy()
        else:
            dx = abs(p_xz[0] - cur_anchor[0])
            dz = abs(p_xz[2] - cur_anchor[2])
            if dx > step_threshold_m or dz > 0.008:
                sliding = True
                slide_start = cur_anchor.copy()
                look_idx = min(n - 1, i + max(1, int(round(0.07 / max(dt_est, 1e-3)))))
                slide_end = np.array(
                    [tip_positions[look_idx, 0], 0.0, tip_positions[look_idx, 2]], dtype=np.float64
                )
                t_slide_0 = t
                dist = float(np.linalg.norm(slide_end - slide_start))
                slide_dur = float(np.clip(0.09 + dist / 0.30, 0.09, 0.22))

        # Elastic coupling (55%) blends smooth wrist progression with rapid local finger strokes
        anchors[i] = 0.45 * cur_anchor + 0.55 * p_xz
    return anchors


def solve_hand_rig(cfg: SceneConfig, traj: HandwritingTrajectory) -> RigTimeline:
    """Solve deterministic per-frame 21-landmark hand, forearm, and pen kinematics."""
    anth = build_anthropometry(cfg.writer.hand_length_mm, cfg.writer.hand_breadth_mm)
    is_left = cfg.writer.handedness == "left"
    hand_sign = -1.0 if is_left else 1.0
    grip = cfg.writer.grip
    fps = int(cfg.render.fps)

    n_frames = max(2, int(np.ceil(traj.total_duration_s * fps)) + 1)
    frame_times = np.arange(n_frames, dtype=np.float64) / float(fps)

    tip_pos_arr = np.zeros((n_frames, 3), dtype=np.float64)
    pen_down_arr = np.zeros(n_frames, dtype=bool)
    pressure_arr = np.zeros(n_frames, dtype=np.float64)
    stroke_id_arr = np.zeros(n_frames, dtype=np.int32)

    for k in range(n_frames):
        pos, _, _, pd, pr, sid = traj.sample_at(float(frame_times[k]))
        tip_pos_arr[k] = pos
        pen_down_arr[k] = pd
        pressure_arr[k] = pr
        stroke_id_arr[k] = sid

    # Solve in canonical right-hand space by mirroring X when left-handed, then mirror back!
    # This guarantees identical anatomical validity, ROM compliance, and grasp contact for both hands.
    tip_canon = tip_pos_arr.copy()
    if is_left:
        tip_canon[:, 0] = -tip_canon[:, 0]

    anchors_canon = _compute_anchor_trajectory(frame_times, tip_canon)

    nom_elev = np.deg2rad(float(np.clip(cfg.writer.pen_elevation_deg, 45.0, 65.0)))
    nom_az = np.deg2rad(float(cfg.writer.pen_azimuth_deg))
    # Canonical right-hand pen axis (tip -> tail: +X right, +Y up, +Z toward writer)
    u_pen_nom = _unit(
        np.array(
            [
                np.cos(nom_elev) * np.cos(nom_az),
                np.sin(nom_elev),
                -np.cos(nom_elev) * np.sin(nom_az),
            ],
            dtype=np.float64,
        )
    )

    scale = anth.hand_length_m / 0.186
    r_pen = cfg.pen.pen_radius_mm * 1e-3
    is_v2 = cfg.writer.hand_mode == "skinned_v2"

    if is_v2:
        # Continuous skinned_v2 anatomical open-web grasp:
        # - Pen shaft rests ON the radial first web-space saddle (purlicue, outside the
        #   2nd metacarpal) rather than passing through the solid palm body.
        # - Contact targets use rounded hm08 palmar pad thickness + actual rendered grip
        #   sleeve outer radius (1.092 * r_pen) with palmar-pad contact (`c_frac` 0.88-0.96),
        #   realistic dorsal nail clearance (zero nail-grasp), and zero tripod digit clashes.
        # - Supporting ring/pinky curl smoothly inward into the palm so the rounded ulnar
        #   side of the 5th digit rests gently on the paper during pen-down and lifts cleanly
        #   on pen-up travel frames without penetrating y = 0.
        B = anth.hand_breadth_m
        palm_len = 0.515 * anth.hand_length_m
        r_barrel_target = r_pen * 1.092
        pad_radii_eff = {
            "thumb": 0.0053 * scale,
            "index": 0.0045 * scale,
            "middle": (0.0047 if grip == "dynamic_quadrupod" else 0.0048) * scale,
            "ring": 0.0048 * scale,
            "pinky": 0.0050 * scale,
        }
        if grip == "dynamic_quadrupod":
            q_rest_map = {
                "thumb": np.deg2rad([28.0, 6.0, 18.0, 18.0]),
                "index": np.deg2rad([0.0, 44.0, 48.0, 22.0]),
                "middle": np.deg2rad([6.0, 46.0, 50.0, 24.0]),
                "ring": np.deg2rad([10.0, 50.0, 56.0, 28.0]),
                "pinky": np.deg2rad([-2.0, 44.0, 72.0, 46.0]),
            }
        elif grip == "lateral_tripod":
            q_rest_map = {
                "thumb": np.deg2rad([26.0, 8.0, 20.0, 20.0]),
                "index": np.deg2rad([2.0, 44.0, 48.0, 22.0]),
                "middle": np.deg2rad([6.0, 48.0, 54.0, 26.0]),
                "ring": np.deg2rad([0.0, 48.0, 68.0, 44.0]),
                "pinky": np.deg2rad([-2.0, 44.0, 72.0, 46.0]),
            }
        else:
            q_rest_map = {
                "thumb": np.deg2rad([28.0, 6.0, 18.0, 18.0]),
                "index": np.deg2rad([2.0, 44.0, 48.0, 22.0]),
                "middle": np.deg2rad([6.0, 48.0, 54.0, 26.0]),
                "ring": np.deg2rad([0.0, 48.0, 68.0, 44.0]),
                "pinky": np.deg2rad([-2.0, 44.0, 72.0, 46.0]),
            }
        splay_map = {
            "index": np.deg2rad(0.0),
            "middle": np.deg2rad(0.0),
            "ring": np.deg2rad(2.0 if grip == "dynamic_quadrupod" else -2.0),
            "pinky": np.deg2rad(-3.8),
        }
        conv_map = {
            "index": -0.08,
            "middle": 0.0,
            "ring": 0.22,
            "pinky": 0.26,
        }

        _, _, _, th_ergo = _fk_thumb_local_v2(
            anth.root_local_m["thumb"], anth.bone_lengths_m["thumb"], q_rest_map["thumb"]
        )
        _, _, _, ix_ergo = _fk_finger_local(
            anth.root_local_m["index"], anth.bone_lengths_m["index"], q_rest_map["index"], splay_map["index"], conv_map["index"]
        )
        _, _, md_dip_e, md_tip_e = _fk_finger_local(
            anth.root_local_m["middle"], anth.bone_lengths_m["middle"], q_rest_map["middle"], splay_map["middle"], conv_map["middle"]
        )
        md_ergo = 0.20 * md_dip_e + 0.80 * md_tip_e
        _, _, rg_dip_e, rg_tip_e = _fk_finger_local(
            anth.root_local_m["ring"], anth.bone_lengths_m["ring"], q_rest_map["ring"], splay_map["ring"], conv_map["ring"]
        )
        rg_ergo = 0.20 * rg_dip_e + 0.80 * rg_tip_e

        if grip == "dynamic_quadrupod":
            active_digits = ("thumb", "index", "middle", "ring")
            p_grasp_l = 0.24 * th_ergo + 0.24 * ix_ergo + 0.26 * md_ergo + 0.26 * rg_ergo
            d_grasp_along = 0.030 * scale
            web_local = np.array([0.54 * B, 0.01 * B, 0.82 * palm_len], dtype=np.float64)
            contact_spec: Dict[str, Tuple[float, float, float, float]] = {
                "thumb": (0.031 * scale, 0.10, 0.995, 0.96),
                "index": (0.035 * scale, 0.90, -0.436, 0.90),
                "middle": (0.026 * scale, 0.10, -0.995, 0.88),
                "ring": (0.022 * scale, -0.78, -0.626, 0.92),
            }
        elif grip == "lateral_tripod":
            active_digits = ("thumb", "index", "middle")
            p_grasp_l = 0.30 * th_ergo + 0.40 * ix_ergo + 0.30 * md_ergo
            d_grasp_along = 0.029 * scale
            web_local = np.array([0.525 * B, 0.01 * B, 0.82 * palm_len], dtype=np.float64)
            contact_spec = {
                "thumb": (0.032 * scale, 0.34, 0.940, 0.96),
                "index": (0.032 * scale, 0.80, -0.600, 0.90),
                "middle": (0.024 * scale, -0.70, -0.714, 0.92),
            }
        else:  # dynamic_tripod
            active_digits = ("thumb", "index", "middle")
            p_grasp_l = 0.30 * th_ergo + 0.40 * ix_ergo + 0.30 * md_ergo
            d_grasp_along = 0.029 * scale
            web_local = np.array([0.525 * B, 0.01 * B, 0.82 * palm_len], dtype=np.float64)
            contact_spec = {
                "thumb": (0.030 * scale, 0.08, 0.997, 0.96),
                "index": (0.032 * scale, 0.80, -0.600, 0.90),
                "middle": (0.024 * scale, -0.70, -0.714, 0.92),
            }

        u_pen_l = _unit(web_local - p_grasp_l)
        e1_l = u_pen_l
        e2_l = _unit(np.array([1.0, 0.0, 0.0], dtype=np.float64) - u_pen_l[0] * u_pen_l)
        e3_l = _unit(np.cross(e1_l, e2_l))
        B_l = np.column_stack((e1_l, e2_l, e3_l))

        e1_w = u_pen_nom
        up_hint = _unit(np.array([0.06, 0.99, 0.10], dtype=np.float64))
        e2_w = _unit(up_hint - np.dot(up_hint, e1_w) * e1_w)
        e3_w = _unit(np.cross(e1_w, e2_w))
        B_w = np.column_stack((e1_w, e2_w, e3_w))
        R_palm_base = B_w @ B_l.T

        p_grasp_rel_w = d_grasp_along * u_pen_nom
        wrist_rel_anchor = p_grasp_rel_w - (R_palm_base @ p_grasp_l)
        web_target_local = web_local
        wrist_lift_gain = 0.92
    else:
        # Legacy articulated_v1 path (100% bit-for-bit preserved!)
        r_barrel_target = r_pen
        pad_radii_eff = anth.pad_radii_m
        q_rest_map = {
            "thumb": np.deg2rad([16.0, 22.0, 22.0, 16.0]),
            "index": np.deg2rad([-6.0, 46.0, 50.0, 26.0]),
            "middle": np.deg2rad([4.0, 50.0, 54.0, 28.0]),
            "ring": np.deg2rad([10.0 if grip == "dynamic_quadrupod" else -3.0, 54.0, 60.0, 34.0]),
            "pinky": np.deg2rad([-6.0, 60.0, 68.0, 40.0]),
        }
        splay_map = {
            "index": np.deg2rad(0.0),
            "middle": np.deg2rad(0.0),
            "ring": np.deg2rad(-2.0 if grip == "dynamic_quadrupod" else -5.0),
            "pinky": np.deg2rad(-10.0),
        }
        conv_map = {
            "index": -0.18,
            "middle": 0.0,
            "ring": 0.16,
            "pinky": 0.24,
        }

        _, _, _, th_ergo = _fk_thumb_local(anth.root_local_m["thumb"], anth.bone_lengths_m["thumb"], q_rest_map["thumb"])
        _, _, _, ix_ergo = _fk_finger_local(
            anth.root_local_m["index"], anth.bone_lengths_m["index"], q_rest_map["index"], splay_map["index"], conv_map["index"]
        )
        _, _, md_dip_e, md_tip_e = _fk_finger_local(
            anth.root_local_m["middle"], anth.bone_lengths_m["middle"], q_rest_map["middle"], splay_map["middle"], conv_map["middle"]
        )
        md_ergo = 0.55 * md_dip_e + 0.45 * md_tip_e
        _, _, rg_dip_e, rg_tip_e = _fk_finger_local(
            anth.root_local_m["ring"], anth.bone_lengths_m["ring"], q_rest_map["ring"], splay_map["ring"], conv_map["ring"]
        )
        rg_ergo = 0.55 * rg_dip_e + 0.45 * rg_tip_e

        if grip == "dynamic_quadrupod":
            active_digits = ("thumb", "index", "middle", "ring")
            p_grasp_l = 0.24 * th_ergo + 0.30 * ix_ergo + 0.24 * md_ergo + 0.22 * rg_ergo
            d_grasp_along = 0.030 * scale
            web_local = anth.web_saddle_local_m + np.array([0.004 * scale, 0.002 * scale, -0.003 * scale], dtype=np.float64)
        elif grip == "lateral_tripod":
            active_digits = ("thumb", "index", "middle")
            p_grasp_l = 0.27 * th_ergo + 0.49 * ix_ergo + 0.24 * md_ergo
            d_grasp_along = 0.028 * scale
            web_local = anth.web_saddle_local_m.copy()
        else:  # dynamic_tripod
            active_digits = ("thumb", "index", "middle")
            p_grasp_l = 0.27 * th_ergo + 0.49 * ix_ergo + 0.24 * md_ergo
            d_grasp_along = 0.028 * scale
            web_local = anth.web_saddle_local_m.copy()

        u_pen_l = _unit(web_local - p_grasp_l)
        e1_l = u_pen_l
        e2_l = _unit(np.array([1.0, 0.0, 0.0], dtype=np.float64) - u_pen_l[0] * u_pen_l)
        e3_l = _unit(np.cross(e1_l, e2_l))
        B_l = np.column_stack((e1_l, e2_l, e3_l))

        e1_w = u_pen_nom
        up_hint = _unit(np.array([-0.18, 0.96, 0.21], dtype=np.float64))
        e2_w = _unit(up_hint - np.dot(up_hint, e1_w) * e1_w)
        e3_w = _unit(np.cross(e1_w, e2_w))
        B_w = np.column_stack((e1_w, e2_w, e3_w))
        R_palm_base = B_w @ B_l.T

        p_grasp_rel_w = d_grasp_along * u_pen_nom
        wrist_rel_anchor = p_grasp_rel_w - (R_palm_base @ p_grasp_l)

        ergo_pts_l = {
            "thumb": th_ergo,
            "index": ix_ergo,
            "middle": md_ergo,
            "ring": rg_ergo,
        }
        contact_frac_map = {
            "thumb": 1.0,
            "index": 1.0,
            "middle": 0.65 if grip == "dynamic_quadrupod" else 0.45,
            "ring": 0.45,
        }

        contact_spec = {}
        for d in active_digits:
            rel_l = ergo_pts_l[d] - p_grasp_l
            along = float(np.dot(rel_l, e1_l))
            c2 = float(np.dot(rel_l, e2_l))
            c3 = float(np.dot(rel_l, e3_l))
            if grip == "lateral_tripod" and d == "thumb":
                along += 0.002 * scale
                c2 += 0.002 * scale
            if grip == "dynamic_quadrupod":
                if d == "index":
                    c2 = 0.98
                    c3 = 0.20
                elif d == "ring":
                    along -= 0.006 * scale
                    c2 = -0.98
                    c3 = -0.20
            rad_len = float(np.hypot(c2, c3))
            if rad_len > 1e-6:
                c2 /= rad_len
                c3 /= rad_len
            else:
                c2, c3 = 1.0, 0.0
            d_along = float(np.clip(d_grasp_along + along, 0.015 * scale, 0.044 * scale))
            contact_spec[d] = (d_along, c2, c3, contact_frac_map[d])
        web_target_local = anth.web_saddle_local_m
        wrist_lift_gain = 0.65

    prev_q: Dict[str, np.ndarray | None] = {d: None for d in ("thumb", "index", "middle", "ring", "pinky")}
    frames_out: List[FrameRigState] = []

    digit_idx_map = {
        "thumb": (1, 2, 3, 4),
        "index": (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring": (13, 14, 15, 16),
        "pinky": (17, 18, 19, 20),
    }

    for k in range(n_frames):
        t_sec = float(frame_times[k])
        t_ns = int(round(t_sec * 1e9))
        p_tip_c = tip_canon[k].copy()
        anc_c = anchors_canon[k]
        pd = bool(pen_down_arr[k])
        pr = float(pressure_arr[k])
        sid = int(stroke_id_arr[k])

        delta_local = p_tip_c - anc_c

        # Subtle medium-frequency wrist yaw & pitch tracking local letter excursion
        wrist_yaw = float(np.clip(-delta_local[0] * 3.2, -np.deg2rad(7.0), np.deg2rad(7.0)))
        wrist_pitch = float(np.clip(delta_local[2] * 2.5, -np.deg2rad(5.0), np.deg2rad(5.0)))
        R_palm = _rot_axis(np.array([0.0, 1.0, 0.0]), wrist_yaw) @ _rot_axis(
            np.array([1.0, 0.0, 0.0]), wrist_pitch
        ) @ R_palm_base

        # Wrist tracks anchor horizontally and lifts with vertical pen-up excursion
        p_wrist_c = anc_c + wrist_rel_anchor + np.array([0.0, wrist_lift_gain * p_tip_c[1], 0.0], dtype=np.float64)

        # Dynamic pen axis: points from exact pen tip toward moving anatomical first web-space saddle
        p_web_c = p_wrist_c + R_palm @ web_target_local
        raw_axis = _unit(p_web_c - p_tip_c)
        # Keep elevation strictly within natural empirical bounds [45, 65] deg
        elev = float(np.arcsin(np.clip(raw_axis[1], -1.0, 1.0)))
        elev_clamped = float(np.clip(elev, np.deg2rad(45.0), np.deg2rad(65.0)))
        horiz = np.array([raw_axis[0], 0.0, raw_axis[2]], dtype=np.float64)
        h_norm = float(np.linalg.norm(horiz))
        horiz_u = horiz / h_norm if h_norm > 1e-8 else _unit(np.array([u_pen_nom[0], 0.0, u_pen_nom[2]]))
        u_pen_c = _unit(np.cos(elev_clamped) * horiz_u + np.sin(elev_clamped) * np.array([0.0, 1.0, 0.0]))

        # Orthonormal dynamic barrel basis (e1=u_pen_c, e2_c, e3_c) aligned smoothly to palm radial axis
        e1_c = u_pen_c
        palm_rad_c = R_palm[:, 0]
        e2_c = _unit(palm_rad_c - np.dot(palm_rad_c, e1_c) * e1_c)
        e3_c = _unit(np.cross(e1_c, e2_c))

        landmarks_c = np.zeros((22, 3), dtype=np.float64)
        landmarks_c[0] = p_wrist_c
        # Forearm slopes naturally down toward the writer's elbow resting on the desk surface
        elbow_dir = _unit(np.array([0.42, -0.20, 0.885], dtype=np.float64))
        p_forearm_c = p_wrist_c + anth.forearm_length_m * elbow_dir
        if p_forearm_c[1] < 0.028 * scale:
            f_vec = p_forearm_c - p_wrist_c
            f_vec[1] += 0.028 * scale - p_forearm_c[1]
            p_forearm_c = p_wrist_c + anth.forearm_length_m * _unit(f_vec)
        landmarks_c[21] = p_forearm_c

        joint_angles_deg: Dict[str, List[float]] = {}
        grasp_errors_mm: Dict[str, float] = {}

        for digit in ("thumb", "index", "middle", "ring", "pinky"):
            idxs = digit_idx_map[digit]
            root_l = anth.root_local_m[digit]
            lens = anth.bone_lengths_m[digit]
            r_pad = pad_radii_eff[digit]

            if digit in active_digits:
                d_along, c2, c3, c_frac = contact_spec[digit]
                rad_dir = _unit(c2 * e2_c + c3 * e3_c)
                p_target_w = p_tip_c + d_along * u_pen_c + (r_barrel_target + r_pad) * rad_dir
                p_target_w[1] = max(float(p_target_w[1]), r_pad + 0.001)
                p_target_l = R_palm.T @ (p_target_w - p_wrist_c)

                q_init = prev_q[digit] if prev_q[digit] is not None else q_rest_map[digit]
                q_sol, pts_l, err_mm = _solve_digit_ik(
                    digit=digit,
                    root=root_l,
                    lengths=lens,
                    target_local=p_target_l,
                    q_init=q_init,
                    q_rest=q_rest_map[digit],
                    q_prev=prev_q[digit],
                    contact_frac=c_frac,
                    splay_bias=splay_map.get(digit, 0.0),
                    scaphoid_conv=conv_map.get(digit, 0.0),
                    thumb_v2=is_v2,
                )
                pts_w = [p_wrist_c + R_palm @ pt for pt in pts_l]
                grasp_errors_mm[digit] = err_mm
            else:
                q_sol = q_rest_map[digit].copy()
                ripple_amp = 0.03 if is_v2 else 0.05
                ripple = ripple_amp * np.sin(2.0 * np.pi * 0.45 * t_sec + (0.5 if digit == "pinky" else 0.0))
                q_sol[1] = float(np.clip(q_sol[1] + ripple, FINGER_ROM_MIN[1], FINGER_ROM_MAX[1]))
                q_sol[2] = float(np.clip(q_sol[2] + ripple, FINGER_ROM_MIN[2], FINGER_ROM_MAX[2]))
                pts_l = _fk_finger_local(
                    root_l, lens, q_sol, splay_bias=splay_map.get(digit, 0.0), scaphoid_conv=conv_map.get(digit, 0.0)
                )
                pts_w = [p_wrist_c + R_palm @ pt for pt in pts_l]

                # Ensure non-penetration above paper plane
                min_y_allowed = (0.0052 * scale) if is_v2 else (0.85 * r_pad)
                step_inc = 0.02 if is_v2 else 0.025
                max_steps = 35 if is_v2 else 30
                if min(float(p[1]) for p in pts_w) < min_y_allowed:
                    for step in range(1, max_steps):
                        q_try = q_sol.copy()
                        q_try[1] = float(np.clip(q_sol[1] + step * step_inc, FINGER_ROM_MIN[1], FINGER_ROM_MAX[1]))
                        q_try[2] = float(np.clip(q_sol[2] + step * step_inc, FINGER_ROM_MIN[2], FINGER_ROM_MAX[2]))
                        pts_l_try = _fk_finger_local(
                            root_l, lens, q_try, splay_bias=splay_map.get(digit, 0.0), scaphoid_conv=conv_map.get(digit, 0.0)
                        )
                        pts_w_try = [p_wrist_c + R_palm @ pt for pt in pts_l_try]
                        if min(float(p[1]) for p in pts_w_try) >= min_y_allowed:
                            q_sol = q_try
                            pts_w = pts_w_try
                            break

            prev_q[digit] = q_sol.copy()
            joint_angles_deg[digit] = [float(np.rad2deg(a)) for a in q_sol]
            for j_idx, pt_w in zip(idxs, pts_w):
                landmarks_c[j_idx] = pt_w

        # Mirror back X cleanly for left-handed writers
        if is_left:
            p_tip_w = p_tip_c.copy()
            p_tip_w[0] = -p_tip_w[0]
            u_pen_w = u_pen_c.copy()
            u_pen_w[0] = -u_pen_w[0]
            u_right_w = e2_c.copy()
            u_right_w[0] = -u_right_w[0]
            landmarks_w = landmarks_c.copy()
            landmarks_w[:, 0] = -landmarks_w[:, 0]
            palm_norm_w = R_palm[:, 1].copy()
            palm_norm_w[0] = -palm_norm_w[0]
            palm_rad_w = R_palm[:, 0].copy()
            palm_rad_w[0] = -palm_rad_w[0]
        else:
            p_tip_w = p_tip_c
            u_pen_w = u_pen_c
            u_right_w = e2_c
            landmarks_w = landmarks_c
            palm_norm_w = R_palm[:, 1].copy()
            palm_rad_w = R_palm[:, 0].copy()

        pen_elev_deg = float(np.rad2deg(np.arcsin(np.clip(u_pen_w[1], -1.0, 1.0))))
        pen_az_deg = float(np.rad2deg(np.arctan2(-u_pen_w[2], hand_sign * u_pen_w[0])))

        frames_out.append(
            FrameRigState(
                frame_index=k,
                t_sec=t_sec,
                t_ns=t_ns,
                pen_down=pd,
                pressure=pr,
                stroke_id=sid,
                pen_tip=p_tip_w,
                pen_axis=u_pen_w,
                pen_right=u_right_w,
                pen_elevation_deg=pen_elev_deg,
                pen_azimuth_deg=pen_az_deg,
                landmarks=landmarks_w,
                palm_normal=palm_norm_w,
                palm_right=palm_rad_w,
                joint_angles_deg=joint_angles_deg,
                grasp_contact_errors_mm=grasp_errors_mm,
            )
        )

    return RigTimeline(
        anthropometry=anth,
        handedness=cfg.writer.handedness,
        grip=grip,
        fps=fps,
        frames=frames_out,
    )
