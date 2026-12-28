#!/usr/bin/env python3
"""Build clean, unoccluded visual QA sheets & macro close-ups for hand_v2 inspection.

All text headers live in dedicated dark strips ABOVE rendered frames so zero
pixels of the hand, pen, or paper are ever covered by labels.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))

from handwriting_synth.cameras import build_camera_rig
from handwriting_synth.config import CameraConfig, SceneConfig
from handwriting_synth.exporter import write_timeline_bin
from handwriting_synth.hand_rig import solve_hand_rig
from handwriting_synth.trajectory import generate_trajectory


def _banner_panel(img: np.ndarray, title: str, banner_h: int = 28) -> np.ndarray:
    h, w = img.shape[:2]
    bar = np.full((banner_h, w, 3), (20, 22, 26), dtype=np.uint8)
    cv2.putText(bar, title, (10, banner_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (238, 240, 244), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def _resize_max_w(img: np.ndarray, max_w: int = 1920) -> np.ndarray:
    if img.shape[1] <= max_w:
        return img
    scale = max_w / float(img.shape[1])
    return cv2.resize(img, (max_w, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)


def build_ab_sheet(
    v1_dir: Path,
    v2_dir: Path,
    frame_idx: int,
    cam_names: List[str],
    out_png: Path,
    v1_label: str = "Baseline v1 (articulated_v1)",
    v2_label: str = "New v2 (skinned_v2 CC0 DQS + SSS + HDRI)",
) -> None:
    row1 = []
    row2 = []
    for ci, cname in enumerate(cam_names):
        p1 = v1_dir / "diagnostics" / f"still_cam_{ci:02d}_f{frame_idx:04d}.png"
        p2 = v2_dir / "diagnostics" / f"still_cam_{ci:02d}_f{frame_idx:04d}.png"
        im1 = cv2.imread(str(p1), cv2.IMREAD_COLOR)
        im2 = cv2.imread(str(p2), cv2.IMREAD_COLOR)
        if im1 is None or im2 is None:
            raise FileNotFoundError(f"Missing still for cam {ci}: {p1} or {p2}")
        row1.append(_banner_panel(im1, f"{v1_label} | {cname} (f{frame_idx})"))
        row2.append(_banner_panel(im2, f"{v2_label} | {cname} (f{frame_idx})"))

    sep = np.full((6, sum(x.shape[1] for x in row1), 3), (45, 48, 56), dtype=np.uint8)
    sheet = np.vstack([np.hstack(row1), sep, np.hstack(row2)])
    sheet = _resize_max_w(sheet, 1920)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)
    print(f"Wrote {out_png} ({sheet.shape[1]}x{sheet.shape[0]})")


def build_temporal_sheet(temporal_dir: Path, frames: List[int], out_png: Path) -> None:
    ann = json.loads((temporal_dir / "annotations.json").read_text(encoding="utf-8"))
    rows = []
    for ci, cname in ((0, "cam_00_overhead"), (1, "cam_01_oblique_left")):
        cols = []
        for k in frames:
            fr = ann["frames"][k]
            pd = fr["pen_contact"]["pen_down"]
            y_mm = fr["pen_contact"]["tip_height_mm"]
            p = temporal_dir / "diagnostics" / f"still_cam_{ci:02d}_f{k:04d}.png"
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is None:
                raise FileNotFoundError(f"Missing temporal still: {p}")
            # Resize each cell to 384x216 so 6 columns fit cleanly at 2304 -> 1920px wide!
            im_s = cv2.resize(im, (320, 180), interpolation=cv2.INTER_AREA)
            state = "DOWN" if pd else "UP"
            title = f"f{k:03d} | {state} | y={y_mm:.1f}mm"
            cols.append(_banner_panel(im_s, title, banner_h=24))
        row_img = np.hstack(cols)
        row_hdr = np.full((24, row_img.shape[1], 3), (30, 34, 42), dtype=np.uint8)
        cv2.putText(
            row_hdr,
            f"Temporal Lift / Carriage-Return / Touchdown QA - {cname} (skinned_v2, seed=42)",
            (10, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (230, 236, 246),
            1,
            cv2.LINE_AA,
        )
        rows.append(np.vstack([row_hdr, row_img]))
    sheet = np.vstack(rows)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)
    print(f"Wrote {out_png} ({sheet.shape[1]}x{sheet.shape[0]})")


def render_macro_closeups(out_dir: Path) -> None:
    cfg = SceneConfig.from_json(EXP_ROOT / "configs" / "visible_ink_tripod.json")
    cfg.writer.hand_mode = "skinned_v2"
    # Clean macro views at frame 120:
    #   cam 3: front-left close-up of pen grip, fingertip pad contact, aligned nails, pen tip & ink
    #   cam 4: dorsal close-up of knuckles, tendons, inter-digital webbing & non-waxy skin texture
    #   cam 5: dedicated elevated radial-oblique macro close-up of the first web-space saddle & barrel contact
    cfg.cameras.append(
        CameraConfig(
            name="cam_03_closeup_grip_nails",
            eye=(-0.090, 0.095, -0.085),
            target=(0.025, 0.022, 0.004),
            fov_y_deg=30.0,
            f_stop=11.0,
            exposure=1.10,
        )
    )
    cfg.cameras.append(
        CameraConfig(
            name="cam_04_closeup_dorsal_knuckles",
            eye=(0.115, 0.165, -0.105),
            target=(0.068, 0.048, 0.015),
            fov_y_deg=30.0,
            f_stop=11.0,
            exposure=1.10,
        )
    )
    cfg.cameras.append(
        CameraConfig(
            name="cam_05_closeup_web_saddle_right",
            eye=(-0.035, 0.215, 0.115),
            target=(0.045, 0.055, 0.026),
            fov_y_deg=28.0,
            f_stop=11.0,
            exposure=1.10,
        )
    )
    cfg.cameras.append(
        CameraConfig(
            name="cam_06_closeup_support_fingers",
            eye=(-0.095, 0.068, 0.125),
            target=(0.044, 0.017, 0.018),
            fov_y_deg=28.0,
            f_stop=11.0,
            exposure=1.10,
        )
    )
    traj = generate_trajectory(cfg, EXP_ROOT / "assets")
    rig = solve_hand_rig(cfg, traj)
    cams = build_camera_rig(cfg)
    tl_path = out_dir / "_tmp_closeup_timeline.bin"
    write_timeline_bin(cfg, traj, rig, cams, tl_path)

    bs_root = EXP_ROOT / "third_party" / "bloodshot"
    bs_bin = bs_root / "target" / "handwriting_studio"
    base_env = {
        **os.environ,
        "HW_TIMELINE": str(tl_path),
        "HW_ASSETS_DIR": str(EXP_ROOT / "assets"),
        "HW_SPP": str(cfg.render.beauty_spp),
        "HW_BOUNCES": str(cfg.render.beauty_bounces),
        "HW_DENOISE": str(cfg.render.beauty_denoise),
        "HW_SEED": str(cfg.seed),
        "HW_FRAME_START": "120",
        "HW_FRAME_END": "120",
        "BLOODSHOT_TRACE": cfg.render.beauty_trace_backend,
    }
    for ci, fname in (
        (3, "closeup_grip_nails_f0120.png"),
        (4, "closeup_dorsal_knuckles_f0120.png"),
        (5, "_tmp_web_right_f0120.png"),
        (6, "closeup_support_fingers_f0120.png"),
    ):
        out_p = out_dir / fname
        proc = subprocess.run(
            [str(bs_bin), "--size", "640x360", "--scale", "1", "--still", str(out_p), "--at", "f120"],
            cwd=str(bs_root),
            env={**base_env, "HW_CAM": str(ci), "HW_AOV": "0"},
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Close-up render failed: {proc.stderr}")
        print(f"Wrote {out_p}")

    # Adjacent frames sheet (f119, f120, f121, f122) across overhead (cam 0) & web close-up (cam 5)
    adj_frames = [119, 120, 121, 122]
    adj_rows = []
    for ci, cname in ((0, "cam_00_overhead"), (5, "cam_05_web_saddle_closeup")):
        cols = []
        for kf in adj_frames:
            tmp_p = out_dir / f"_tmp_adj_c{ci}_f{kf}.png"
            proc = subprocess.run(
                [str(bs_bin), "--size", "640x360", "--scale", "1", "--still", str(tmp_p), "--at", f"f{kf}"],
                cwd=str(bs_root),
                env={
                    **base_env,
                    "HW_CAM": str(ci),
                    "HW_AOV": "0",
                    "HW_FRAME_START": str(kf),
                    "HW_FRAME_END": str(kf),
                },
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Adjacent render failed: {proc.stderr}")
            im = cv2.imread(str(tmp_p), cv2.IMREAD_COLOR)
            tmp_p.unlink(missing_ok=True)
            im_s = cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA)
            fr_state = rig.frames[kf]
            cols.append(_banner_panel(im_s, f"f{kf:03d} | {'DOWN' if fr_state.pen_down else 'UP'} | {cname}", banner_h=24))
        adj_rows.append(np.hstack(cols))
    adj_sheet = _resize_max_w(np.vstack(adj_rows), 1920)
    adj_out = out_dir / "adjacent_frames_web_qa.png"
    cv2.imwrite(str(adj_out), adj_sheet)
    print(f"Wrote {adj_out} ({adj_sheet.shape[1]}x{adj_sheet.shape[0]})")
    tl_path.unlink(missing_ok=True)

    # Left-handed web-saddle macro close-up (occluded_lateral f154) -> combine with right into 2-panel web QA sheet
    cfg_l = SceneConfig.from_json(EXP_ROOT / "configs" / "occluded_lateral.json")
    cfg_l.writer.hand_mode = "skinned_v2"
    cfg_l.cameras.append(
        CameraConfig(
            name="cam_03_closeup_web_saddle_left",
            eye=(0.035, 0.215, 0.125),
            target=(-0.048, 0.056, 0.036),
            fov_y_deg=28.0,
            f_stop=11.0,
            exposure=1.10,
        )
    )
    traj_l = generate_trajectory(cfg_l, EXP_ROOT / "assets")
    rig_l = solve_hand_rig(cfg_l, traj_l)
    cams_l = build_camera_rig(cfg_l)
    tl_l = out_dir / "_tmp_closeup_left_timeline.bin"
    write_timeline_bin(cfg_l, traj_l, rig_l, cams_l, tl_l)
    web_l_p = out_dir / "_tmp_web_left_f0154.png"
    proc = subprocess.run(
        [str(bs_bin), "--size", "640x360", "--scale", "1", "--still", str(web_l_p), "--at", "f154"],
        cwd=str(bs_root),
        env={
            **os.environ,
            "HW_TIMELINE": str(tl_l),
            "HW_ASSETS_DIR": str(EXP_ROOT / "assets"),
            "HW_SPP": str(cfg_l.render.beauty_spp),
            "HW_BOUNCES": str(cfg_l.render.beauty_bounces),
            "HW_DENOISE": str(cfg_l.render.beauty_denoise),
            "HW_SEED": str(cfg_l.seed),
            "HW_CAM": "3",
            "HW_AOV": "0",
            "HW_FRAME_START": "154",
            "HW_FRAME_END": "154",
            "BLOODSHOT_TRACE": cfg_l.render.beauty_trace_backend,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Left web close-up render failed: {proc.stderr}")
    tl_l.unlink(missing_ok=True)

    im_wr = cv2.imread(str(out_dir / "_tmp_web_right_f0120.png"), cv2.IMREAD_COLOR)
    im_wl = cv2.imread(str(web_l_p), cv2.IMREAD_COLOR)
    web_sheet = np.hstack([
        _banner_panel(im_wr, "Right Dynamic Tripod Web Saddle Macro (visible_ink_tripod f120)"),
        _banner_panel(im_wl, "Left Lateral Tripod Web Saddle Macro (occluded_lateral f154)"),
    ])
    web_out = out_dir / "closeup_web_saddle_qa.png"
    cv2.imwrite(str(web_out), web_sheet)
    (out_dir / "_tmp_web_right_f0120.png").unlink(missing_ok=True)
    web_l_p.unlink(missing_ok=True)
    print(f"Wrote {web_out} ({web_sheet.shape[1]}x{web_sheet.shape[0]})")

    # 3-camera visual QA strip for inkless_quadrupod f100 (dynamic_quadrupod, fountain pen)
    cfg_q = SceneConfig.from_json(EXP_ROOT / "configs" / "inkless_quadrupod.json")
    cfg_q.writer.hand_mode = "skinned_v2"
    traj_q = generate_trajectory(cfg_q, EXP_ROOT / "assets")
    rig_q = solve_hand_rig(cfg_q, traj_q)
    cams_q = build_camera_rig(cfg_q)
    tl_q = out_dir / "_tmp_quad_timeline.bin"
    write_timeline_bin(cfg_q, traj_q, rig_q, cams_q, tl_q)
    q_cols = []
    for ci, cam in enumerate(cams_q):
        qp = out_dir / f"_tmp_quad_c{ci}.png"
        proc = subprocess.run(
            [str(bs_bin), "--size", "640x360", "--scale", "1", "--still", str(qp), "--at", "f100"],
            cwd=str(bs_root),
            env={
                **os.environ,
                "HW_TIMELINE": str(tl_q),
                "HW_ASSETS_DIR": str(EXP_ROOT / "assets"),
                "HW_SPP": str(cfg_q.render.beauty_spp),
                "HW_BOUNCES": str(cfg_q.render.beauty_bounces),
                "HW_DENOISE": str(cfg_q.render.beauty_denoise),
                "HW_SEED": str(cfg_q.seed),
                "HW_CAM": str(ci),
                "HW_AOV": "0",
                "HW_FRAME_START": "100",
                "HW_FRAME_END": "100",
                "BLOODSHOT_TRACE": cfg_q.render.beauty_trace_backend,
            },
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Quadrupod render failed: {proc.stderr}")
        q_cols.append(_banner_panel(cv2.imread(str(qp), cv2.IMREAD_COLOR), f"skinned_v2 Quadrupod (fountain) | {cam.name} (f100)"))
        qp.unlink(missing_ok=True)
    tl_q.unlink(missing_ok=True)
    q_sheet = _resize_max_w(np.hstack(q_cols), 1920)
    q_out = out_dir / "quadrupod_f0100_qa.png"
    cv2.imwrite(str(q_out), q_sheet)
    print(f"Wrote {q_out} ({q_sheet.shape[1]}x{q_sheet.shape[0]})")


def main() -> int:
    v2_root = EXP_ROOT / "outputs" / "hand_v2"
    build_ab_sheet(
        v1_dir=EXP_ROOT / "outputs" / "visible_ink_tripod",
        v2_dir=v2_root / "visible_ink_tripod_f120",
        frame_idx=120,
        cam_names=["cam_00_overhead", "cam_01_oblique_left", "cam_02_front_right"],
        out_png=v2_root / "ab_comparison_f0120.png",
    )
    build_ab_sheet(
        v1_dir=EXP_ROOT / "outputs" / "occluded_lateral",
        v2_dir=v2_root / "left_handed_f154",
        frame_idx=154,
        cam_names=["cam_00_overhead_clear", "cam_01_occluded_by_cup", "cam_02_low_self_occluding"],
        out_png=v2_root / "ab_left_handed_f0154.png",
        v1_label="Baseline v1 Left-Handed (articulated_v1)",
        v2_label="New v2 Left-Handed (skinned_v2)",
    )
    build_temporal_sheet(
        temporal_dir=v2_root / "temporal_lift_contact",
        frames=[120, 124, 128, 131, 135, 138],
        out_png=v2_root / "temporal_lift_contact_sheet.png",
    )
    render_macro_closeups(v2_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
