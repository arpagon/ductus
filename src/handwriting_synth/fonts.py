"""SIL OFL EMS and Hershey single-line SVG 1.1 stroke font parser and sampler."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


TOKEN_RE = re.compile(r"[MLCmlc]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


@dataclass
class StrokeGlyph:
    char: str
    horiz_adv_x: float
    strokes: List[np.ndarray]  # Each stroke is (N, 2) in font units (+x right, +y up)


@dataclass
class StrokeFont:
    name: str
    path: str
    units_per_em: float
    x_height: float
    cap_height: float
    ascent: float
    descent: float
    default_adv_x: float
    glyphs: Dict[str, StrokeGlyph]


def _sample_cubic(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, n_steps: int
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, max(2, n_steps) + 1)[1:]
    u = 1.0 - t
    pts = (
        (u**3)[:, None] * p0
        + (3.0 * (u**2) * t)[:, None] * p1
        + (3.0 * u * (t**2))[:, None] * p2
        + (t**3)[:, None] * p3
    )
    return pts


def _parse_svg_path(d: str, sample_step_units: float = 18.0) -> List[np.ndarray]:
    tokens = TOKEN_RE.findall(d)
    if not tokens:
        return []
    strokes: List[np.ndarray] = []
    cur_pts: List[np.ndarray] = []
    cur = np.zeros(2, dtype=np.float64)
    i = 0
    cmd = ""
    while i < len(tokens):
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
            continue
        if cmd in ("M", "m"):
            if len(cur_pts) >= 2:
                strokes.append(np.asarray(cur_pts, dtype=np.float64))
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            cur = np.array([x, y], dtype=np.float64) if cmd == "M" else cur + np.array([x, y])
            cur_pts = [cur.copy()]
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            nxt = np.array([x, y], dtype=np.float64) if cmd == "L" else cur + np.array([x, y])
            dist = float(np.linalg.norm(nxt - cur))
            if dist > 1e-6:
                steps = max(1, int(np.ceil(dist / sample_step_units)))
                if steps == 1:
                    cur_pts.append(nxt.copy())
                else:
                    ts = np.linspace(0.0, 1.0, steps + 1)[1:]
                    for t in ts:
                        cur_pts.append(cur * (1.0 - t) + nxt * t)
                cur = nxt
        elif cmd in ("C", "c"):
            x1, y1 = float(tokens[i]), float(tokens[i + 1])
            x2, y2 = float(tokens[i + 2]), float(tokens[i + 3])
            x3, y3 = float(tokens[i + 4]), float(tokens[i + 5])
            i += 6
            if cmd == "C":
                p1 = np.array([x1, y1], dtype=np.float64)
                p2 = np.array([x2, y2], dtype=np.float64)
                p3 = np.array([x3, y3], dtype=np.float64)
            else:
                p1 = cur + np.array([x1, y1], dtype=np.float64)
                p2 = cur + np.array([x2, y2], dtype=np.float64)
                p3 = cur + np.array([x3, y3], dtype=np.float64)
            chord = (
                np.linalg.norm(p1 - cur)
                + np.linalg.norm(p2 - p1)
                + np.linalg.norm(p3 - p2)
            )
            steps = max(4, int(np.ceil(float(chord) / sample_step_units)))
            pts = _sample_cubic(cur, p1, p2, p3, steps)
            for p in pts:
                cur_pts.append(p)
            cur = p3
        else:
            # Skip unknown tokens defensively
            i += 1
    if len(cur_pts) >= 2:
        strokes.append(np.asarray(cur_pts, dtype=np.float64))
    return strokes


def resolve_font_path(font_name: str, assets_root: Path) -> Path:
    candidates = [
        assets_root / "fonts" / "EMS" / f"{font_name}.svg",
        assets_root / "fonts" / "Hershey" / f"{font_name}.svg",
        Path(font_name),
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Stroke font '{font_name}' not found under {assets_root / 'fonts'}")


def load_stroke_font(font_name: str, assets_root: Path) -> StrokeFont:
    path = resolve_font_path(font_name, assets_root)
    tree = ET.parse(path)
    root = tree.getroot()

    font_el = None
    face_el = None
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "font":
            font_el = el
        elif tag == "font-face":
            face_el = el

    default_adv = float(font_el.attrib.get("horiz-adv-x", "450")) if font_el is not None else 450.0
    units_per_em = float(face_el.attrib.get("units-per-em", "1000")) if face_el is not None else 1000.0
    x_height = float(face_el.attrib.get("x-height", "450")) if face_el is not None else 450.0
    cap_height = float(face_el.attrib.get("cap-height", "700")) if face_el is not None else 700.0
    ascent = float(face_el.attrib.get("ascent", "800")) if face_el is not None else 800.0
    descent = float(face_el.attrib.get("descent", "-200")) if face_el is not None else -200.0

    # Some EMS fonts store a low nominal x-height in header metadata; measure actual 'x'/'a'/'o' height
    glyphs: Dict[str, StrokeGlyph] = {}
    for el in root.iter():
        if el.tag.split("}")[-1] != "glyph":
            continue
        uni = el.attrib.get("unicode")
        if not uni:
            continue
        adv = float(el.attrib.get("horiz-adv-x", str(default_adv)))
        d = el.attrib.get("d", "")
        strokes = _parse_svg_path(d) if d else []
        glyphs[uni] = StrokeGlyph(char=uni, horiz_adv_x=adv, strokes=strokes)

    measured_x = []
    for ch in ("x", "a", "o", "n", "e"):
        g = glyphs.get(ch)
        if g and g.strokes:
            ys = np.concatenate([s[:, 1] for s in g.strokes])
            measured_x.append(float(np.max(ys) - np.min(ys)))
    if measured_x:
        x_height = float(np.median(measured_x))

    return StrokeFont(
        name=font_name,
        path=str(path),
        units_per_em=units_per_em,
        x_height=max(x_height, 100.0),
        cap_height=cap_height,
        ascent=ascent,
        descent=descent,
        default_adv_x=default_adv,
        glyphs=glyphs,
    )


def resample_polyline(pts: np.ndarray, ds: float) -> np.ndarray:
    """Resample 2D polyline to approximately uniform arc-length spacing ds."""
    if len(pts) < 2:
        return pts.copy()
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate(([True], seg_lens > 1e-9))
    pts = pts[keep]
    if len(pts) < 2:
        return pts.copy()
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total = float(cum[-1])
    if total <= 1e-9:
        return pts[:1].copy()
    n = max(3, int(np.ceil(total / ds)) + 1)
    s_new = np.linspace(0.0, total, n)
    x_new = np.interp(s_new, cum, pts[:, 0])
    y_new = np.interp(s_new, cum, pts[:, 1])
    return np.column_stack((x_new, y_new))
