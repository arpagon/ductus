"""High-resolution 2D handwritten document renderer (PNG + SVG)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from .config import SceneConfig
from .trajectory import HandwritingTrajectory


def _srgb_to_bgr255(rgb: Tuple[float, float, float]) -> Tuple[int, int, int]:
    r = int(round(float(np.clip(rgb[0], 0.0, 1.0)) * 255.0))
    g = int(round(float(np.clip(rgb[1], 0.0, 1.0)) * 255.0))
    b = int(round(float(np.clip(rgb[2], 0.0, 1.0)) * 255.0))
    return (b, g, r)


def _srgb_to_hex(rgb: Tuple[float, float, float]) -> str:
    r = int(round(float(np.clip(rgb[0], 0.0, 1.0)) * 255.0))
    g = int(round(float(np.clip(rgb[1], 0.0, 1.0)) * 255.0))
    b = int(round(float(np.clip(rgb[2], 0.0, 1.0)) * 255.0))
    return f"#{r:02x}{g:02x}{b:02x}"


def render_document(
    cfg: SceneConfig,
    traj: HandwritingTrajectory,
    out_png: Path,
    out_svg: Path,
    px_per_mm: float = 10.0,
) -> dict:
    """Render deterministic orthographic handwritten document (PNG + vector SVG).

    In visible-ink mode, renders exact pressure-modulated strokes onto the paper sheet.
    In inkless mode (`cfg.pen.ink_visible == False`), renders the unmarked paper sheet
    in PNG (faithfully reflecting zero physical ink deposition) while exporting the
    stroke geometry in SVG with `data-ink-visible="false"` and faint dashed guide paths
    only in a separate non-ink metadata group (`visibility="hidden"`).
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_svg.parent.mkdir(parents=True, exist_ok=True)

    w_mm = cfg.paper.width_m * 1e3
    h_mm = cfg.paper.depth_m * 1e3
    w_px = int(round(w_mm * px_per_mm))
    h_px = int(round(h_mm * px_per_mm))

    def _world_to_px(x_m: float, z_m: float) -> Tuple[float, float]:
        u = (x_m + 0.5 * cfg.paper.width_m) * 1e3 * px_per_mm
        v = (z_m + 0.5 * cfg.paper.depth_m) * 1e3 * px_per_mm
        return u, v

    # Base paper canvas with subtle deterministic fiber grain
    rng = np.random.default_rng(cfg.seed + 7919)
    bg_bgr = np.array(_srgb_to_bgr255(cfg.paper.paper_rgb_srgb), dtype=np.float32)
    noise = rng.normal(0.0, 1.6, size=(h_px, w_px, 1)).astype(np.float32)
    img = np.clip(bg_bgr[None, None, :] + noise, 0.0, 255.0).astype(np.uint8)

    # Render paper ruling/grid matching 3D paper texture
    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" '
        f'viewBox="0 0 {w_mm:.3f} {h_mm:.3f}" data-ink-visible="{str(cfg.pen.ink_visible).lower()}">',
        f'  <rect x="0" y="0" width="{w_mm:.3f}" height="{h_mm:.3f}" fill="{_srgb_to_hex(cfg.paper.paper_rgb_srgb)}"/>',
    ]

    rule_bgr = (224, 206, 186)
    margin_bgr = (182, 182, 224)
    line_step_m = cfg.style.line_spacing_mm * 1e-3

    if cfg.paper.style == "ruled":
        z_first = -0.5 * cfg.paper.depth_m + cfg.paper.margin_top_m
        z_cur = z_first
        while z_cur < 0.5 * cfg.paper.depth_m - 0.010:
            _, y_p = _world_to_px(0.0, z_cur)
            yi = int(round(y_p))
            cv2.line(img, (0, yi), (w_px - 1, yi), rule_bgr, thickness=max(1, int(round(0.18 * px_per_mm))), lineType=cv2.LINE_AA)
            y_mm = (z_cur + 0.5 * cfg.paper.depth_m) * 1e3
            svg_lines.append(f'  <line x1="0" y1="{y_mm:.3f}" x2="{w_mm:.3f}" y2="{y_mm:.3f}" stroke="#bacce0" stroke-width="0.18"/>')
            z_cur += line_step_m
        # Left margin rule
        x_m_rule = -0.5 * cfg.paper.width_m + cfg.paper.margin_left_m - 0.004
        xm_px, _ = _world_to_px(x_m_rule, 0.0)
        cv2.line(img, (int(round(xm_px)), 0), (int(round(xm_px)), h_px - 1), margin_bgr, thickness=max(1, int(round(0.22 * px_per_mm))), lineType=cv2.LINE_AA)
        xm_mm = (x_m_rule + 0.5 * cfg.paper.width_m) * 1e3
        svg_lines.append(f'  <line x1="{xm_mm:.3f}" y1="0" x2="{xm_mm:.3f}" y2="{h_mm:.3f}" stroke="#e0b6b6" stroke-width="0.22"/>')
    elif cfg.paper.style == "grid":
        step_m = 0.005
        x_cur = -0.5 * cfg.paper.width_m + step_m
        while x_cur < 0.5 * cfg.paper.width_m:
            xp, _ = _world_to_px(x_cur, 0.0)
            cv2.line(img, (int(round(xp)), 0), (int(round(xp)), h_px - 1), rule_bgr, thickness=1, lineType=cv2.LINE_AA)
            xmm = (x_cur + 0.5 * cfg.paper.width_m) * 1e3
            svg_lines.append(f'  <line x1="{xmm:.3f}" y1="0" x2="{xmm:.3f}" y2="{h_mm:.3f}" stroke="#c8d6e4" stroke-width="0.14"/>')
            x_cur += step_m
        z_cur = -0.5 * cfg.paper.depth_m + step_m
        while z_cur < 0.5 * cfg.paper.depth_m:
            _, yp = _world_to_px(0.0, z_cur)
            cv2.line(img, (0, int(round(yp))), (w_px - 1, int(round(yp))), rule_bgr, thickness=1, lineType=cv2.LINE_AA)
            ymm = (z_cur + 0.5 * cfg.paper.depth_m) * 1e3
            svg_lines.append(f'  <line x1="0" y1="{ymm:.3f}" x2="{w_mm:.3f}" y2="{ymm:.3f}" stroke="#c8d6e4" stroke-width="0.14"/>')
            z_cur += step_m

    ink_bgr = _srgb_to_bgr255(cfg.pen.ink_rgb_srgb)
    ink_hex = _srgb_to_hex(cfg.pen.ink_rgb_srgb)

    # Render strokes on high-resolution supersampled overlay for crisp ink anti-aliasing
    if cfg.pen.ink_visible:
        # 2x supersampled ink alpha/color blend for smooth ballpoint/fountain/pencil stroke edges
        ink_mask = np.zeros((h_px * 2, w_px * 2), dtype=np.float32)
        for seg in traj.ink_segments:
            u0, v0 = _world_to_px(seg.x0, seg.z0)
            u1, v1 = _world_to_px(seg.x1, seg.z1)
            thick_px = max(1, int(round(seg.width_m * 1e3 * px_per_mm * 2.0)))
            opacity = float(np.clip(0.70 + 0.30 * seg.pressure, 0.55, 1.0))
            if cfg.pen.pen_type == "pencil":
                opacity *= 0.72
            cv2.line(
                ink_mask,
                (int(round(u0 * 2.0)), int(round(v0 * 2.0))),
                (int(round(u1 * 2.0)), int(round(v1 * 2.0))),
                color=opacity,
                thickness=thick_px,
                lineType=cv2.LINE_AA,
            )
        alpha = cv2.resize(ink_mask, (w_px, h_px), interpolation=cv2.INTER_AREA)
        alpha = np.clip(alpha, 0.0, 1.0)[..., None]
        ink_arr = np.array(ink_bgr, dtype=np.float32)[None, None, :]
        img = np.clip((1.0 - alpha) * img.astype(np.float32) + alpha * ink_arr, 0.0, 255.0).astype(np.uint8)

    # Export vector SVG stroke paths (hidden metadata layer if inkless)
    grp_attr = 'id="ink-strokes"' if cfg.pen.ink_visible else 'id="inkless-trajectory-gt" visibility="hidden"'
    svg_lines.append(f'  <g {grp_attr} fill="none" stroke="{ink_hex}" stroke-linecap="round" stroke-linejoin="round">')
    for rec in traj.strokes:
        if not rec.is_pen_down or rec.arc_length_m <= 1e-6:
            continue
        pts_mm = [
            ((float(p[0]) + 0.5 * cfg.paper.width_m) * 1e3, (float(p[2]) + 0.5 * cfg.paper.depth_m) * 1e3)
            for p in rec.positions_m
        ]
        d_str = "M " + " L ".join(f"{x:.3f} {y:.3f}" for x, y in pts_mm)
        w_stroke_mm = cfg.pen.base_stroke_width_mm * (0.68 + 0.62 * float(np.mean(rec.pressures)))
        svg_lines.append(
            f'    <path d="{d_str}" stroke-width="{w_stroke_mm:.3f}" '
            f'data-stroke-id="{rec.stroke_id}" data-t-start="{rec.t_start:.4f}" data-t-end="{rec.t_end:.4f}"/>'
        )
    svg_lines.append("  </g>")
    svg_lines.append("</svg>")

    cv2.imwrite(str(out_png), img)
    out_svg.write_text("\n".join(svg_lines) + "\n", encoding="utf-8")

    return {
        "png_path": str(out_png),
        "svg_path": str(out_svg),
        "width_px": w_px,
        "height_px": h_px,
        "px_per_mm": px_per_mm,
        "ink_visible": cfg.pen.ink_visible,
        "num_ink_segments": len(traj.ink_segments) if cfg.pen.ink_visible else 0,
    }
