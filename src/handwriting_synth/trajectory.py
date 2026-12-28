"""Biologically grounded handwriting trajectory and neuromotor kinematics engine.

Implements:
- Deterministic writer spatial variation (slant, baseline undulation, size/spacing jitter,
  optional cursive ligatures, subtle neuromotor micro-tremor).
- Curvature-coupled Two-Thirds Power Law velocity profile (Lacquaniti et al. 1983;
  Plamondon & Guerfali 1998) multiplied by an asymmetric lognormal-like stroke envelope
  (Plamondon 1995) ensuring smooth start/stop kinematics.
- Minimum-jerk quintic pen-up transitions (Flash & Hogan 1985) with smooth vertical lift arches.
- Biomechanically modulated axial contact pressure (downstroke loading, smooth ramps).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .config import SceneConfig
from .fonts import StrokeFont, load_stroke_font, resample_polyline


@dataclass
class StrokeRecord:
    stroke_id: int
    char_index: int
    char: str
    line_index: int
    is_pen_down: bool
    t_start: float
    t_end: float
    times: np.ndarray          # (M,) seconds
    positions_m: np.ndarray    # (M, 3) world meters (X right, Y up, Z down page)
    velocities_m_s: np.ndarray # (M, 3) m/s
    pressures: np.ndarray      # (M,) normalized [0, 1]
    curvatures_inv_m: np.ndarray  # (M,) 1/m (0 for pen-up)
    arc_length_m: float


@dataclass
class InkSegment:
    stroke_id: int
    x0: float
    z0: float
    x1: float
    z1: float
    width_m: float
    t_start: float
    t_end: float
    pressure: float


@dataclass
class HandwritingTrajectory:
    text: str
    font_name: str
    total_duration_s: float
    strokes: List[StrokeRecord]
    ink_segments: List[InkSegment]
    # Dense concatenated time-series for O(log N) continuous interpolation
    t_dense: np.ndarray        # (T,)
    pos_dense: np.ndarray      # (T, 3) meters
    vel_dense: np.ndarray      # (T, 3) m/s
    acc_dense: np.ndarray      # (T, 3) m/s^2
    pen_down_dense: np.ndarray # (T,) bool
    pressure_dense: np.ndarray # (T,) float
    stroke_id_dense: np.ndarray # (T,) int
    paper_bounds_m: Tuple[float, float, float, float]  # (x_min, x_max, z_min, z_max)

    def sample_at(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, float, int]:
        """Continuously sample (pos, vel, acc, pen_down, pressure, stroke_id) at time t."""
        tc = float(np.clip(t, self.t_dense[0], self.t_dense[-1]))
        idx = int(np.searchsorted(self.t_dense, tc, side="right")) - 1
        idx = max(0, min(idx, len(self.t_dense) - 2))
        t0, t1 = self.t_dense[idx], self.t_dense[idx + 1]
        alpha = 0.0 if t1 <= t0 + 1e-12 else (tc - t0) / (t1 - t0)
        pos = (1.0 - alpha) * self.pos_dense[idx] + alpha * self.pos_dense[idx + 1]
        vel = (1.0 - alpha) * self.vel_dense[idx] + alpha * self.vel_dense[idx + 1]
        acc = (1.0 - alpha) * self.acc_dense[idx] + alpha * self.acc_dense[idx + 1]
        # Pen-down state is strictly determined by whether the interval is an active pen-down segment
        pen_down = bool(self.pen_down_dense[idx] and self.pen_down_dense[idx + 1])
        if pen_down:
            pos[1] = 0.0
            vel[1] = 0.0
            acc[1] = 0.0
            pressure = float((1.0 - alpha) * self.pressure_dense[idx] + alpha * self.pressure_dense[idx + 1])
        else:
            pos[1] = max(0.0, float(pos[1]))
            pressure = 0.0
        sid = int(self.stroke_id_dense[idx])
        return pos, vel, acc, pen_down, pressure, sid


def _compute_curvature(pts_xz: np.ndarray) -> np.ndarray:
    """Compute smooth planar curvature kappa(s) in 1/m along uniformly sampled 2D points."""
    n = len(pts_xz)
    if n < 5:
        return np.zeros(n, dtype=np.float64)
    # Smooth gently to suppress polygonal digitization corners while preserving glyph loops
    sigma = min(2.0, max(0.8, n / 24.0))
    xs = gaussian_filter1d(pts_xz[:, 0], sigma=sigma, mode="nearest")
    zs = gaussian_filter1d(pts_xz[:, 1], sigma=sigma, mode="nearest")
    ds = np.linalg.norm(np.diff(pts_xz, axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(ds)))
    dx = np.gradient(xs, s, edge_order=2)
    dz = np.gradient(zs, s, edge_order=2)
    ddx = np.gradient(dx, s, edge_order=2)
    ddz = np.gradient(dz, s, edge_order=2)
    denom = np.power(dx * dx + dz * dz, 1.5) + 1e-12
    kappa = np.abs(dx * ddz - dz * ddx) / denom
    # Clamp extreme discretization spikes (> 1 / 0.15 mm)
    return np.clip(kappa, 0.0, 6500.0)


def _asymmetric_stroke_envelope(u: np.ndarray) -> np.ndarray:
    """Smooth asymmetric bell/plateau stroke speed envelope in (0, 1].

    Accelerates briskly at stroke onset (~6% arc length), maintains a smooth interior
    trajectory where the Two-Thirds Power Law governs curvature-velocity coupling,
    and decelerates gently at stroke offset (~9% arc length).
    """
    u_c = np.clip(u, 1e-4, 1.0 - 1e-4)
    rise = 1.0 - np.exp(-((u_c / 0.065) ** 2.0))
    fall = 1.0 - np.exp(-(((1.0 - u_c) / 0.095) ** 2.0))
    raw = rise * fall
    raw = raw / max(float(np.max(raw)), 1e-12)
    return 0.14 + 0.86 * raw


def _parameterize_pen_down_stroke(
    pts_xz_m: np.ndarray,
    t0: float,
    v_nom_m_s: float,
    beta: float,
    r0_m: float,
    pressure_mean: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Time-parameterize a single pen-down stroke with 2/3 power law + asymmetric envelope."""
    seg_lens = np.linalg.norm(np.diff(pts_xz_m, axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    L = float(s[-1])
    if L < 1e-6:
        times = np.array([t0, t0 + 0.025], dtype=np.float64)
        pos = np.array([[pts_xz_m[0, 0], 0.0, pts_xz_m[0, 1]]] * 2, dtype=np.float64)
        vel = np.zeros_like(pos)
        pres = np.array([pressure_mean, pressure_mean], dtype=np.float64)
        kap = np.zeros(2, dtype=np.float64)
        return times, pos, vel, pres, kap

    kappa = _compute_curvature(pts_xz_m)
    u = s / L

    # Two-Thirds Power Law tangential speed: v_curv = v_peak * ((1 + (r0 * kappa_ref)^2) / (1 + (r0 * kappa)^2))^(beta / 2)
    # Normalizing at typical adult letter-loop curvature kappa_ref = 280 m^-1 (R ~ 3.6 mm) preserves nominal speed
    # while obeying v ~ kappa^(-1/3) across all curved letter segments (Lacquaniti et al. 1983).
    iso_gain = float(np.clip((L / 0.006) ** 0.10, 0.90, 1.15))
    v_peak = v_nom_m_s * iso_gain * float(rng.uniform(0.95, 1.05))
    ref_norm = float(np.power(1.0 + (r0_m * 280.0) ** 2, 0.5 * beta))
    v_curv = v_peak * ref_norm * np.power(1.0 + (r0_m * kappa) ** 2, -0.5 * beta)
    # Cap straight-line speed so very flat segments stay within natural ballistic bounds
    v_curv = np.minimum(v_curv, v_peak * 1.85)

    env = _asymmetric_stroke_envelope(u)
    v_target = np.maximum(v_curv * env, 0.008)  # floor 8 mm/s inside integral

    # Integrate dt = ds / v_mid
    v_mid = 0.5 * (v_target[:-1] + v_target[1:])
    dt_segs = seg_lens / v_mid
    t_rel = np.concatenate(([0.0], np.cumsum(dt_segs)))

    # Resample to clean high-rate temporal grid (240 Hz) for exact derivative smoothness
    dur = max(float(t_rel[-1]), 0.035)
    n_t = max(8, int(np.ceil(dur * 240.0)) + 1)
    t_grid_rel = np.linspace(0.0, dur, n_t)
    # Apply gentle smoothstep S-curve at first/last 6% of duration so boundary velocity -> 0 cleanly
    tau = t_grid_rel / dur
    # Monotonic warped time with zero endpoint derivative
    tau_warp = tau - (0.04 / (2.0 * np.pi)) * np.sin(2.0 * np.pi * tau)
    t_eval = tau_warp * t_rel[-1]

    x_t = np.interp(t_eval, t_rel, pts_xz_m[:, 0])
    z_t = np.interp(t_eval, t_rel, pts_xz_m[:, 1])
    k_t = np.interp(t_eval, t_rel, kappa)
    y_t = np.zeros_like(x_t)

    pos = np.column_stack((x_t, y_t, z_t))
    times = t0 + t_grid_rel
    dt_u = float(t_grid_rel[1] - t_grid_rel[0])
    vx = np.gradient(x_t, dt_u, edge_order=2)
    vz = np.gradient(z_t, dt_u, edge_order=2)
    # Enforce exact rest at stroke start and end
    vx[0] = vx[-1] = 0.0
    vz[0] = vz[-1] = 0.0
    vel = np.column_stack((vx, np.zeros_like(vx), vz))

    # Biomechanical contact pressure: smooth touch-down/lift-off ramps + subtle downstroke (+z) loading
    ramp_in = np.clip(t_grid_rel / 0.018, 0.0, 1.0)
    ramp_out = np.clip((dur - t_grid_rel) / 0.018, 0.0, 1.0)
    ramp = np.minimum(ramp_in, ramp_out)
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)
    downstroke_bias = 0.12 * np.tanh(vz / max(v_nom_m_s, 0.02))
    pres = np.clip(pressure_mean * (0.25 + 0.75 * ramp) + downstroke_bias * ramp, 0.12, 1.0)
    return times, pos, vel, pres, k_t


def _min_jerk_transition(
    p0: np.ndarray,
    p1: np.ndarray,
    t0: float,
    dur: float,
    lift_height_m: float,
    start_height_m: float = 0.0,
    end_height_m: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a smooth minimum-jerk quintic pen-up arc between p0 and p1."""
    dur = max(dur, 0.04)
    n_t = max(10, int(np.ceil(dur * 240.0)) + 1)
    t_rel = np.linspace(0.0, dur, n_t)
    tau = t_rel / dur
    # Minimum-jerk polynomial s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5
    s = 10.0 * (tau**3) - 15.0 * (tau**4) + 6.0 * (tau**5)
    ds_dt = (30.0 * (tau**2) - 60.0 * (tau**3) + 30.0 * (tau**4)) / dur

    x = p0[0] + (p1[0] - p0[0]) * s
    z = p0[2] + (p1[2] - p0[2]) * s
    # Smooth arch clearance above linear blend of endpoints
    y_base = start_height_m + (end_height_m - start_height_m) * s
    arch = lift_height_m * (np.sin(np.pi * tau) ** 1.6)
    y = np.maximum(0.0, y_base + arch)
    # Guarantee strictly lifted interior so pen-up contact checks are crisp
    if start_height_m == 0.0 and end_height_m == 0.0:
        y[0] = 0.0
        y[-1] = 0.0

    vx = (p1[0] - p0[0]) * ds_dt
    vz = (p1[2] - p0[2]) * ds_dt
    vy = np.gradient(y, float(t_rel[1] - t_rel[0]), edge_order=2)
    vy[0] = vy[-1] = 0.0

    times = t0 + t_rel
    pos = np.column_stack((x, y, z))
    vel = np.column_stack((vx, vy, vz))
    pres = np.zeros(n_t, dtype=np.float64)
    kap = np.zeros(n_t, dtype=np.float64)
    return times, pos, vel, pres, kap


def _pause_segment(
    p: np.ndarray, t0: float, dur: float, pen_down: bool, pressure: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dur = max(dur, 0.015)
    n_t = max(4, int(np.ceil(dur * 120.0)) + 1)
    t_rel = np.linspace(0.0, dur, n_t)
    pos = np.repeat(p[None, :], n_t, axis=0)
    vel = np.zeros_like(pos)
    pres = np.full(n_t, pressure if pen_down else 0.0, dtype=np.float64)
    kap = np.zeros(n_t, dtype=np.float64)
    return t0 + t_rel, pos, vel, pres, kap


def _layout_text_strokes(
    cfg: SceneConfig, font: StrokeFont, rng: np.random.Generator
) -> List[Tuple[int, str, int, np.ndarray]]:
    """Lay out text onto paper XZ coordinates (meters) with organic writer personalization.

    Returns list of (char_index, char, line_index, pts_xz_m (N, 2)).
    """
    st = cfg.style
    pp = cfg.paper

    scale_m = (st.x_height_mm * 1e-3) / font.x_height
    slant_rad = np.deg2rad(st.slant_deg)

    # Paper centered at (0, 0, 0): X in [-W/2, +W/2], Z in [-D/2, +D/2]
    x_left = -0.5 * pp.width_m + pp.margin_left_m
    x_right = 0.5 * pp.width_m - pp.margin_left_m
    z_top = -0.5 * pp.depth_m + pp.margin_top_m

    # Wrap input text lines to fit within paper margins
    raw_lines = cfg.text.split("\n")
    wrapped_lines: List[str] = []
    space_adv_m = font.default_adv_x * scale_m * st.word_spacing_scale
    max_line_w = max(0.04, x_right - x_left)
    for raw in raw_lines:
        words = raw.split(" ")
        cur_line = ""
        cur_w = 0.0
        for wi, w in enumerate(words):
            w_adv = sum(
                (font.glyphs[c].horiz_adv_x if c in font.glyphs else font.default_adv_x)
                * scale_m
                * st.letter_spacing_scale
                for c in w
            )
            add_w = w_adv + (space_adv_m if cur_line else 0.0)
            if cur_line and cur_w + add_w > max_line_w:
                wrapped_lines.append(cur_line)
                cur_line = w
                cur_w = w_adv
            else:
                cur_line = f"{cur_line} {w}" if cur_line else w
                cur_w += add_w
        wrapped_lines.append(cur_line)

    # Center the text block vertically & horizontally slightly for balanced framing
    line_step_m = st.line_spacing_mm * 1e-3
    block_h = max(0.0, (len(wrapped_lines) - 1) * line_step_m)
    z_start = max(z_top, -0.5 * block_h + 0.004)

    laid_out: List[Tuple[int, str, int, np.ndarray]] = []
    global_char_idx = 0
    phase1 = float(rng.uniform(0.0, 2.0 * np.pi))
    phase2 = float(rng.uniform(0.0, 2.0 * np.pi))

    for li, line in enumerate(wrapped_lines):
        # Measure nominal line width to optionally keep short phrases near paper center
        line_w = sum(
            (
                space_adv_m
                if ch == " "
                else (font.glyphs[ch].horiz_adv_x if ch in font.glyphs else font.default_adv_x)
                * scale_m
                * st.letter_spacing_scale
            )
            for ch in line
        )
        # Anchor near center-left so the hand stays nicely framed in multicam rigs
        x_cursor = max(x_left, -0.5 * line_w - 0.008)
        z_baseline = z_start + li * line_step_m

        prev_char = ""
        for ch in line:
            if ch == " ":
                x_cursor += space_adv_m * float(rng.uniform(0.92, 1.08))
                prev_char = " "
                global_char_idx += 1
                continue

            glyph = font.glyphs.get(ch) or font.glyphs.get(ch.lower()) or font.glyphs.get("?")
            if glyph is None:
                x_cursor += space_adv_m * 0.6
                global_char_idx += 1
                continue

            # Organic per-character variations (seeded)
            char_scale = 1.0 + float(rng.normal(0.0, st.size_jitter))
            char_scale = float(np.clip(char_scale, 0.85, 1.16))
            char_slant = slant_rad + np.deg2rad(float(rng.normal(0.0, st.slant_jitter_deg)))
            # Smooth baseline wave along X
            b_drift = (st.baseline_drift_mm * 1e-3) * (
                0.65 * np.sin(24.0 * x_cursor + phase1) + 0.35 * np.cos(53.0 * x_cursor + phase2)
            )
            char_z_base = z_baseline + b_drift

            char_strokes: List[np.ndarray] = []
            for raw_s in glyph.strokes:
                # Font coordinates: +x right, +y up; world paper coordinates: +X right, -Z up (so z = z_base - y)
                fx = raw_s[:, 0] * scale_m * char_scale
                fy = raw_s[:, 1] * scale_m * char_scale
                # Apply slant shear along X proportional to height above baseline
                wx = x_cursor + fx + fy * np.tan(char_slant)
                wz = char_z_base - fy
                pts = resample_polyline(np.column_stack((wx, wz)), ds=0.00025)
                # Subtle organic neuromotor spatial wobble
                if st.motor_jitter_mm > 0.0 and len(pts) >= 4:
                    j_amp = st.motor_jitter_mm * 1e-3
                    s_idx = np.linspace(0.0, 1.0, len(pts))
                    ph = float(rng.uniform(0.0, 2.0 * np.pi))
                    wobble_x = j_amp * np.sin(2.0 * np.pi * 2.5 * s_idx + ph) * np.sin(np.pi * s_idx)
                    wobble_z = j_amp * np.cos(2.0 * np.pi * 2.1 * s_idx + ph) * np.sin(np.pi * s_idx)
                    pts[:, 0] += wobble_x
                    pts[:, 1] += wobble_z
                char_strokes.append(pts)

            # Optional cursive ligature bridging between consecutive lowercase glyphs
            if (
                st.cursive_connect
                and char_strokes
                and laid_out
                and prev_char.islower()
                and ch.islower()
                and laid_out[-1][2] == li
            ):
                p_prev_end = laid_out[-1][3][-1]
                p_next_start = char_strokes[0][0]
                gap = float(np.linalg.norm(p_next_start - p_prev_end))
                if 0.0004 < gap < (st.x_height_mm * 1e-3 * 1.4):
                    mid = 0.5 * (p_prev_end + p_next_start) + np.array([0.0, 0.00035])
                    t_b = np.linspace(0.0, 1.0, 8)[1:-1]
                    bridge = (
                        ((1 - t_b) ** 2)[:, None] * p_prev_end
                        + (2 * (1 - t_b) * t_b)[:, None] * mid
                        + (t_b**2)[:, None] * p_next_start
                    )
                    merged = np.vstack((laid_out[-1][3], bridge, char_strokes[0]))
                    laid_out[-1] = (laid_out[-1][0], laid_out[-1][1], li, resample_polyline(merged, ds=0.00025))
                    for extra_s in char_strokes[1:]:
                        laid_out.append((global_char_idx, ch, li, extra_s))
                else:
                    for s_pts in char_strokes:
                        laid_out.append((global_char_idx, ch, li, s_pts))
            else:
                for s_pts in char_strokes:
                    laid_out.append((global_char_idx, ch, li, s_pts))

            adv_m = glyph.horiz_adv_x * scale_m * char_scale * st.letter_spacing_scale
            x_cursor += adv_m * float(rng.uniform(0.95, 1.05))
            prev_char = ch
            global_char_idx += 1

    return laid_out


def generate_trajectory(cfg: SceneConfig, assets_root: Path) -> HandwritingTrajectory:
    """Generate complete deterministic time-parameterized handwriting trajectory."""
    rng = np.random.default_rng(cfg.seed)
    font = load_stroke_font(cfg.style.font, assets_root)
    laid_out = _layout_text_strokes(cfg, font, rng)
    if not laid_out:
        raise ValueError(f"Input text '{cfg.text}' produced zero drawable strokes")

    st = cfg.style
    v_nom = st.writing_speed_mm_s * 1e-3
    r0_m = st.curvature_r0_mm * 1e-3
    lift_base_m = st.lift_height_mm * 1e-3
    base_width_m = cfg.pen.base_stroke_width_mm * 1e-3

    strokes: List[StrokeRecord] = []
    ink_segments: List[InkSegment] = []
    sid = 0
    t_now = 0.0

    # 1. Approach phase: hover 14 mm above & slightly back-right of first stroke start -> touch down
    first_xz = laid_out[0][3][0]
    hand_sign = -1.0 if cfg.writer.handedness == "left" else 1.0
    p_hover_start = np.array([first_xz[0] + hand_sign * 0.010, 0.014, first_xz[1] + 0.008], dtype=np.float64)
    p_first = np.array([first_xz[0], 0.0, first_xz[1]], dtype=np.float64)
    t_arr, p_arr, v_arr, pr_arr, k_arr = _min_jerk_transition(
        p_hover_start, p_first, t_now, st.approach_s, lift_height_m=0.002, start_height_m=0.014, end_height_m=0.0
    )
    strokes.append(
        StrokeRecord(
            stroke_id=sid,
            char_index=-1,
            char="<approach>",
            line_index=0,
            is_pen_down=False,
            t_start=float(t_arr[0]),
            t_end=float(t_arr[-1]),
            times=t_arr,
            positions_m=p_arr,
            velocities_m_s=v_arr,
            pressures=pr_arr,
            curvatures_inv_m=k_arr,
            arc_length_m=float(np.sum(np.linalg.norm(np.diff(p_arr, axis=0), axis=1))),
        )
    )
    sid += 1
    t_now = float(t_arr[-1])

    # 2. Active strokes & pen-up transitions
    for idx_s, (c_idx, ch, line_idx, pts_xz) in enumerate(laid_out):
        if idx_s > 0:
            prev_c_idx, _, prev_line_idx, prev_pts = laid_out[idx_s - 1]
            p_prev = np.array([prev_pts[-1, 0], 0.0, prev_pts[-1, 1]], dtype=np.float64)
            p_next = np.array([pts_xz[0, 0], 0.0, pts_xz[0, 1]], dtype=np.float64)
            jump_d = float(np.linalg.norm(p_next - p_prev))

            # Optional brief pause before lifting (motor settling)
            is_new_line = line_idx != prev_line_idx
            is_word_gap = (c_idx - prev_c_idx) > 1
            if is_new_line:
                pause_d = (st.word_pause_ms * 1.45) * 1e-3 * float(rng.uniform(0.85, 1.15))
            elif is_word_gap:
                pause_d = st.word_pause_ms * 1e-3 * float(rng.uniform(0.80, 1.20))
            else:
                pause_d = st.stroke_pause_ms * 1e-3 * float(rng.uniform(0.70, 1.30))

            if pause_d >= 0.018:
                # Split small settling pause on-paper (35%) and in-air (rest folded into lift duration)
                on_paper_pause = min(0.025, 0.30 * pause_d)
                if on_paper_pause >= 0.015:
                    tp, pp_arr, vp, prp, kp = _pause_segment(
                        p_prev, t_now, on_paper_pause, pen_down=True, pressure=cfg.writer.pressure_mean * 0.45
                    )
                    strokes.append(
                        StrokeRecord(
                            stroke_id=sid,
                            char_index=prev_c_idx,
                            char="<pause_down>",
                            line_index=prev_line_idx,
                            is_pen_down=True,
                            t_start=float(tp[0]),
                            t_end=float(tp[-1]),
                            times=tp,
                            positions_m=pp_arr,
                            velocities_m_s=vp,
                            pressures=prp,
                            curvatures_inv_m=kp,
                            arc_length_m=0.0,
                        )
                    )
                    sid += 1
                    t_now = float(tp[-1])

            # Pen-up lift transition
            lift_h = float(np.clip(lift_base_m * (0.65 + 32.0 * jump_d), 0.0032, 0.016))
            if is_new_line:
                lift_h = max(lift_h, 0.011)
            air_speed = max(v_nom * 1.45, 0.085)
            air_dur = float(np.clip(0.065 + jump_d / air_speed + 0.55 * pause_d, 0.075, 0.48))
            ta, pa, va, pra, ka = _min_jerk_transition(p_prev, p_next, t_now, air_dur, lift_height_m=lift_h)
            strokes.append(
                StrokeRecord(
                    stroke_id=sid,
                    char_index=c_idx,
                    char="<pen_up>",
                    line_index=line_idx,
                    is_pen_down=False,
                    t_start=float(ta[0]),
                    t_end=float(ta[-1]),
                    times=ta,
                    positions_m=pa,
                    velocities_m_s=va,
                    pressures=pra,
                    curvatures_inv_m=ka,
                    arc_length_m=float(np.sum(np.linalg.norm(np.diff(pa, axis=0), axis=1))),
                )
            )
            sid += 1
            t_now = float(ta[-1])

        # Execute pen-down stroke
        ts, ps, vs, prs, ks = _parameterize_pen_down_stroke(
            pts_xz,
            t0=t_now,
            v_nom_m_s=v_nom,
            beta=st.curvature_beta,
            r0_m=r0_m,
            pressure_mean=cfg.writer.pressure_mean,
            rng=rng,
        )
        arc_len = float(np.sum(np.linalg.norm(np.diff(ps, axis=0), axis=1)))
        rec = StrokeRecord(
            stroke_id=sid,
            char_index=c_idx,
            char=ch,
            line_index=line_idx,
            is_pen_down=True,
            t_start=float(ts[0]),
            t_end=float(ts[-1]),
            times=ts,
            positions_m=ps,
            velocities_m_s=vs,
            pressures=prs,
            curvatures_inv_m=ks,
            arc_length_m=arc_len,
        )
        strokes.append(rec)

        # Build compact ink micro-segments (~0.45 mm spacing) for Bloodshot & 2D document
        seg_step_m = 0.00045
        acc_dist = 0.0
        seg_i0 = 0
        for j in range(1, len(ps)):
            acc_dist += float(np.linalg.norm(ps[j] - ps[j - 1]))
            if acc_dist >= seg_step_m or j == len(ps) - 1:
                p_a = ps[seg_i0]
                p_b = ps[j]
                if float(np.linalg.norm(p_b - p_a)) > 1e-6:
                    p_mid = 0.5 * (float(prs[seg_i0]) + float(prs[j]))
                    w_m = base_width_m * (0.68 + 0.62 * p_mid)
                    ink_segments.append(
                        InkSegment(
                            stroke_id=sid,
                            x0=float(p_a[0]),
                            z0=float(p_a[2]),
                            x1=float(p_b[0]),
                            z1=float(p_b[2]),
                            width_m=float(w_m),
                            t_start=float(ts[seg_i0]),
                            t_end=float(ts[j]),
                            pressure=float(p_mid),
                        )
                    )
                seg_i0 = j
                acc_dist = 0.0

        sid += 1
        t_now = float(ts[-1])

    # 3. Retract phase: lift smoothly off the final stroke end
    last_xz = laid_out[-1][3][-1]
    p_last = np.array([last_xz[0], 0.0, last_xz[1]], dtype=np.float64)
    p_hover_end = np.array([last_xz[0] + hand_sign * 0.012, 0.015, last_xz[1] + 0.009], dtype=np.float64)
    tr, pr_pos, vr, prr, kr = _min_jerk_transition(
        p_last, p_hover_end, t_now, st.retract_s, lift_height_m=0.002, start_height_m=0.0, end_height_m=0.015
    )
    strokes.append(
        StrokeRecord(
            stroke_id=sid,
            char_index=-1,
            char="<retract>",
            line_index=laid_out[-1][2],
            is_pen_down=False,
            t_start=float(tr[0]),
            t_end=float(tr[-1]),
            times=tr,
            positions_m=pr_pos,
            velocities_m_s=vr,
            pressures=prr,
            curvatures_inv_m=kr,
            arc_length_m=float(np.sum(np.linalg.norm(np.diff(pr_pos, axis=0), axis=1))),
        )
    )
    t_now = float(tr[-1])

    # Stitch continuous strictly-increasing dense trajectory arrays
    t_list, pos_list, vel_list, pd_list, pr_list, sid_list = [], [], [], [], [], []
    for k, rec in enumerate(strokes):
        sl = slice(0, None) if k == 0 else slice(1, None)
        t_list.append(rec.times[sl])
        pos_list.append(rec.positions_m[sl])
        vel_list.append(rec.velocities_m_s[sl])
        pd_list.append(np.full(len(rec.times[sl]), rec.is_pen_down, dtype=bool))
        pr_list.append(rec.pressures[sl])
        sid_list.append(np.full(len(rec.times[sl]), rec.stroke_id, dtype=np.int32))

    t_dense = np.concatenate(t_list)
    pos_dense = np.vstack(pos_list)
    vel_dense = np.vstack(vel_list)
    pen_down_dense = np.concatenate(pd_list)
    pressure_dense = np.concatenate(pr_list)
    stroke_id_dense = np.concatenate(sid_list)

    # Smooth acceleration via numerical differentiation on dense timeline
    dt_d = np.maximum(np.gradient(t_dense), 1e-6)
    acc_dense = np.column_stack(
        [np.gradient(vel_dense[:, c]) / dt_d for c in range(3)]
    )

    down_pts = pos_dense[pen_down_dense]
    bounds = (
        float(np.min(down_pts[:, 0])),
        float(np.max(down_pts[:, 0])),
        float(np.min(down_pts[:, 2])),
        float(np.max(down_pts[:, 2])),
    )

    return HandwritingTrajectory(
        text=cfg.text,
        font_name=font.name,
        total_duration_s=float(t_now),
        strokes=strokes,
        ink_segments=ink_segments,
        t_dense=t_dense,
        pos_dense=pos_dense,
        vel_dense=vel_dense,
        acc_dense=acc_dense,
        pen_down_dense=pen_down_dense,
        pressure_dense=pressure_dense,
        stroke_id_dense=stroke_id_dense,
        paper_bounds_m=bounds,
    )
