"""End-to-end deterministic multicamera synthetic handwriting generation pipeline."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

from .aov_decoder import AovIdDecoder, read_depth_exr, verify_pen_tip_in_aov
from .cameras import build_camera_rig
from .config import SceneConfig
from .document import render_document
from .exporter import (
    SEMANTIC_CLASSES,
    build_base_annotations,
    save_json_deterministic,
    sha256_file,
    write_timeline_bin,
)
from .hand_rig import BONE_EDGES, solve_hand_rig
from .trajectory import generate_trajectory


# Color palette (BGR) for semantic segmentation visualization
SEMANTIC_PALETTE_BGR: Dict[int, tuple] = {
    0: (25, 25, 25),       # background
    1: (60, 95, 130),      # desk
    2: (235, 232, 224),    # paper
    3: (210, 80, 35),      # ink
    4: (220, 140, 45),     # pen_barrel
    5: (40, 235, 255),     # pen_tip (bright yellow)
    6: (115, 175, 240),    # hand
    7: (145, 95, 65),      # forearm
    8: (185, 65, 210),     # occluder (magenta)
}


def _colorize_semantic(sem: np.ndarray) -> np.ndarray:
    out = np.zeros((sem.shape[0], sem.shape[1], 3), dtype=np.uint8)
    for cid, bgr in SEMANTIC_PALETTE_BGR.items():
        out[sem == cid] = bgr
    return out


def _colorize_depth(z: np.ndarray) -> np.ndarray:
    valid = np.isfinite(z)
    if not np.any(valid):
        return np.zeros((z.shape[0], z.shape[1], 3), dtype=np.uint8)
    lo = float(np.percentile(z[valid], 2))
    hi = float(np.percentile(z[valid], 98))
    span = max(hi - lo, 1e-4)
    norm = np.clip((z - lo) / span, 0.0, 1.0)
    u8 = np.where(valid, ((1.0 - norm) * 255.0), 0.0).astype(np.uint8)
    cm = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    cm[~valid] = (15, 15, 15)
    return cm


def _run_bloodshot(
    binary: Path,
    args: List[str],
    env_overrides: Dict[str, str],
    cwd: Path,
) -> float:
    env = os.environ.copy()
    env.update(env_overrides)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(binary)] + args,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Bloodshot failed (rc={proc.returncode}): {' '.join([str(binary)] + args)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return dt


def _extract_video_frame(mp4_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open rendered video {mp4_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not decode frame {frame_idx} from {mp4_path}")
    return frame


def _draw_gt_overlay(rgb: np.ndarray, cam_gt: Dict, frame_gt: Dict) -> np.ndarray:
    vis = rgb.copy()
    lms = cam_gt["hand_landmarks_2d_px"]
    # Draw 21-landmark hand skeleton edges (0..20)
    for a, b in BONE_EDGES:
        if a >= 21 or b >= 21:
            continue
        pa = (int(round(lms[a][0])), int(round(lms[a][1])))
        pb = (int(round(lms[b][0])), int(round(lms[b][1])))
        cv2.line(vis, pa, pb, (80, 230, 120), 1, cv2.LINE_AA)
    for j, pt in enumerate(lms):
        p = (int(round(pt[0])), int(round(pt[1])))
        col = (0, 180, 255) if j in (4, 8, 12, 16, 20) else (80, 255, 140)
        cv2.circle(vis, p, 2, col, -1, cv2.LINE_AA)

    # Draw projected 2D pen tip crosshair
    u, v = cam_gt["pen_tip_2d_px"]
    pu, pv = int(round(u)), int(round(v))
    is_vis = bool(cam_gt.get("pen_tip_visible_render", True))
    tip_col = (0, 255, 255) if is_vis else (40, 40, 255)
    cv2.drawMarker(vis, (pu, pv), tip_col, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
    cv2.circle(vis, (pu, pv), 5, tip_col, 1, cv2.LINE_AA)

    # Compact status badge
    pd = frame_gt["pen_contact"]["pen_down"]
    z_m = cam_gt["pen_tip_depth_m"]
    err_mm = cam_gt.get("pen_tip_depth_error_mm")
    err_str = f"err={err_mm:.2f}mm" if err_mm is not None else "occ"
    status = f"{'DOWN' if pd else 'UP'} | {'VIS?' if is_vis else 'OCC?'} | z={z_m:.3f}m ({err_str})"
    cv2.rectangle(vis, (6, 6), (min(vis.shape[1] - 6, 360), 28), (18, 18, 22), -1)
    cv2.putText(vis, status, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 245), 1, cv2.LINE_AA)
    return vis


def _build_overview_sheet(
    out_dir: Path,
    ann: Dict,
    sample_frame: int,
    out_png: Path,
) -> None:
    cams = ann["cameras"]
    fr = ann["frames"][sample_frame]
    cols = []
    for c_meta in cams:
        ci = c_meta["cam_index"]
        cname = c_meta["name"]
        cam_gt = fr["cameras"][cname]
        still_p = out_dir / "diagnostics" / f"still_cam_{ci:02d}_f{sample_frame:04d}.png"
        mp4 = out_dir / "videos" / f"cam_{ci:02d}.mp4"
        if still_p.is_file():
            rgb = cv2.imread(str(still_p), cv2.IMREAD_COLOR)
        else:
            rgb = _extract_video_frame(mp4, sample_frame)
        overlay = _draw_gt_overlay(rgb, cam_gt, fr)

        sem_path = out_dir / "aov" / f"cam_{ci:02d}" / "seg_semantic" / f"frame_{sample_frame:04d}.png"
        dep_path = out_dir / "aov" / f"cam_{ci:02d}" / "depth" / f"frame_{sample_frame:04d}.npy"
        sem = cv2.imread(str(sem_path), cv2.IMREAD_UNCHANGED)
        dep = np.load(str(dep_path))
        sem_vis = _colorize_semantic(sem)
        dep_vis = _colorize_depth(dep)

        # Add small camera header on RGB
        cv2.rectangle(rgb, (6, 6), (min(rgb.shape[1] - 6, 260), 28), (18, 18, 22), -1)
        cv2.putText(
            rgb,
            f"cam_{ci:02d}: {cname} (f{sample_frame})",
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        col_stack = np.vstack([rgb, overlay, sem_vis, dep_vis])
        cols.append(col_stack)

    sheet = np.hstack(cols)
    # Resize gently if very wide so PNG stays lightweight and crisp
    max_w = 1920
    if sheet.shape[1] > max_w:
        scale = max_w / float(sheet.shape[1])
        sheet = cv2.resize(sheet, (max_w, int(round(sheet.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)


def run_generation_pipeline(
    cfg: SceneConfig,
    experiment_root: Path,
    out_dir: Path,
    render_videos: bool = True,
    keep_raw_exr: bool = False,
    selected_frames: Optional[List[int]] = None,
) -> Dict:
    """Execute complete deterministic synthetic handwriting generation pipeline.

    When `selected_frames` is provided (lightweight opt-in frame mode), renders exact
    beauty PNG stills + CPU pinhole depth/ID AOVs strictly for those frame indices
    (avoiding bulky full-clip video/depth dumps) while preserving full manifest,
    annotations, AOV verification, and overview QA sheets.
    """
    t_total_0 = time.perf_counter()
    cfg.ensure_default_cameras()
    cfg.validate()
    out_dir = out_dir.resolve()
    experiment_root = experiment_root.resolve()
    assets_root = experiment_root / "assets"
    bs_root = experiment_root / "third_party" / "bloodshot"
    bs_bin = bs_root / "target" / "handwriting_studio"
    if not render_videos and selected_frames is not None:
        raise ValueError("Select either --no-render or --frames, not both")
    if render_videos and not bs_bin.is_file():
        raise FileNotFoundError(
            f"Compiled Bloodshot binary missing: {bs_bin}. "
            "Run bash scripts/build_renderer.sh --setup or use --no-render."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    timings: Dict[str, float] = {}

    # 1. Trajectory & Biomechanical Hand Rig
    t0 = time.perf_counter()
    traj = generate_trajectory(cfg, assets_root)
    rig = solve_hand_rig(cfg, traj)
    cameras = build_camera_rig(cfg)
    timings["simulation_s"] = round(time.perf_counter() - t0, 4)

    # 2. 2D Handwritten Document
    t0 = time.perf_counter()
    doc_info = render_document(
        cfg,
        traj,
        out_png=out_dir / "document.png",
        out_svg=out_dir / "document.svg",
    )
    doc_png_sha = sha256_file(out_dir / "document.png")
    timings["document_s"] = round(time.perf_counter() - t0, 4)

    # 3. Binary Timeline Export
    t0 = time.perf_counter()
    timeline_path = out_dir / "bloodshot_input" / "timeline.bin"
    timeline_sha = write_timeline_bin(cfg, traj, rig, cameras, timeline_path)
    ann = build_base_annotations(cfg, traj, rig, cameras)
    timings["export_bin_s"] = round(time.perf_counter() - t0, 4)

    n_frames = len(rig.frames)
    w_px = int(cfg.render.width_px)
    h_px = int(cfg.render.height_px)
    fps = int(cfg.render.fps)

    # 4. Bloodshot --lint check (Camera 0 beauty mode)
    base_env = {
        "HW_TIMELINE": str(timeline_path),
        "HW_ASSETS_DIR": str(assets_root),
        "HW_SPP": str(cfg.render.beauty_spp),
        "HW_BOUNCES": str(cfg.render.beauty_bounces),
        "HW_DENOISE": str(cfg.render.beauty_denoise),
        "HW_SEED": str(cfg.seed),
    }
    lint_status = "skipped (simulation only)"
    if render_videos:
        lint_proc = subprocess.run(
            [str(bs_bin), "--lint"],
            cwd=str(bs_root),
            env={
                **os.environ,
                **base_env,
                "HW_CAM": "0",
                "HW_AOV": "0",
                "HW_FRAME_START": "0",
                "HW_FRAME_END": "0",
            },
            capture_output=True,
            text=True,
            check=False,
        )
        lint_status = (lint_proc.stdout + lint_proc.stderr).strip()
        if lint_proc.returncode:
            raise RuntimeError(f"Bloodshot lint failed: {lint_status}")

    # 5. Per-Camera Beauty Render + Pinhole AOV Export & Decoding
    videos_dir = out_dir / "videos"
    if render_videos:
        if selected_frames is None:
            videos_dir.mkdir(parents=True, exist_ok=True)
        decoder = AovIdDecoder(
            max_label=64 + len(cfg.occluders) + len(traj.ink_segments) + 16,
            draw_manifest=ann["draw_order_manifest"],
        )

    beauty_times: Dict[str, float] = {}
    aov_times: Dict[str, float] = {}
    decode_times: Dict[str, float] = {}
    keyframe_hashes: Dict[str, str] = {}
    aov_unknown_pixels = 0

    # Pick deterministic representative mid-writing pen-down frame for keyframe stills & QA sheet
    pen_down_frames = [fr.frame_index for fr in rig.frames if fr.pen_down and fr.frame_index > n_frames // 3]
    rep_frame = pen_down_frames[len(pen_down_frames) // 2] if pen_down_frames else (n_frames // 2)
    target_frames: Optional[List[int]] = None
    if selected_frames is not None:
        target_frames = sorted(set(selected_frames))
        if not target_frames or target_frames[0] < 0 or target_frames[-1] >= n_frames:
            raise ValueError(f"Select at least one frame in the range 0..{n_frames - 1}")
        rep_frame = target_frames[len(target_frames) // 2]

    if render_videos and target_frames is not None:
        # Lightweight targeted-frame mode: beauty PNGs + exact pinhole CPU AOVs per requested frame
        for cam in cameras:
            ci = cam.cam_index
            cam_tag = f"cam_{ci:02d}"
            cam_aov_dir = out_dir / "aov" / cam_tag
            dep_dir = cam_aov_dir / "depth"
            sem_dir = cam_aov_dir / "seg_semantic"
            ins_dir = cam_aov_dir / "seg_instance"
            for d in (dep_dir, sem_dir, ins_dir, out_dir / "diagnostics"):
                d.mkdir(parents=True, exist_ok=True)

            dt_b_tot = 0.0
            dt_a_tot = 0.0
            dt_d_tot = 0.0
            for k in target_frames:
                still_out = out_dir / "diagnostics" / f"still_{cam_tag}_f{k:04d}.png"
                dt_b_tot += _run_bloodshot(
                    bs_bin,
                    [
                        "--size", f"{w_px}x{h_px}",
                        "--scale", "1",
                        "--still", str(still_out),
                        "--at", f"f{k}",
                    ],
                    {
                        **base_env,
                        "HW_CAM": str(ci),
                        "HW_AOV": "0",
                        "HW_FRAME_START": str(k),
                        "HW_FRAME_END": str(k),
                        "BLOODSHOT_TRACE": cfg.render.beauty_trace_backend,
                    },
                    cwd=bs_root,
                )
                if k == rep_frame:
                    keyframe_hashes[f"{cam_tag}_still_sha256"] = sha256_file(still_out)

                with tempfile.TemporaryDirectory(prefix=f"bs_aov_{cam_tag}_f{k}_") as tmp_dir_s:
                    tmp_dir = Path(tmp_dir_s)
                    dt_a_tot += _run_bloodshot(
                        bs_bin,
                        [
                            "--size", f"{w_px}x{h_px}",
                            "--scale", "1",
                            "--still", str(tmp_dir / "aov_dummy.png"),
                            "--at", f"f{k}",
                        ],
                        {
                            **base_env,
                            "HW_CAM": str(ci),
                            "HW_AOV": "1",
                            "HW_FRAME_START": str(k),
                            "HW_FRAME_END": str(k),
                            "BLOODSHOT_TRACE": cfg.render.aov_trace_backend,
                            "BLOODSHOT_AOV_DIR": str(tmp_dir),
                            "BLOODSHOT_AOV": "depth,id",
                        },
                        cwd=bs_root,
                    )
                    t_dec0 = time.perf_counter()
                    id_exr = tmp_dir / f"f{k}_id.exr"
                    dp_exr = tmp_dir / f"f{k}_depth.exr"
                    inst_map, sem_map, n_unk = decoder.decode_id_exr(id_exr)
                    aov_unknown_pixels += n_unk
                    z_map = read_depth_exr(dp_exr)
                    if keep_raw_exr and k == rep_frame:
                        shutil.copy2(id_exr, cam_aov_dir / f"f{k:04d}_id.exr")
                        shutil.copy2(dp_exr, cam_aov_dir / f"f{k:04d}_depth.exr")
                    np.save(str(dep_dir / f"frame_{k:04d}.npy"), z_map.astype(np.float32))
                    cv2.imwrite(str(sem_dir / f"frame_{k:04d}.png"), sem_map)
                    cv2.imwrite(str(ins_dir / f"frame_{k:04d}.png"), inst_map)

                    cam_gt = ann["frames"][k]["cameras"][cam.name]
                    u_px, v_px = cam_gt["pen_tip_2d_px"]
                    z_exp = cam_gt["pen_tip_depth_m"]
                    ver = verify_pen_tip_in_aov(u_px, v_px, z_exp, z_map, sem_map, search_radius_px=2)
                    cam_gt["pen_tip_visible_render"] = ver["visible_render"]
                    cam_gt["pen_tip_occluded_render"] = ver["occluded_render"]
                    cam_gt["pen_tip_rendered_depth_m"] = ver["rendered_depth_m"]
                    cam_gt["pen_tip_depth_error_mm"] = ver["depth_error_mm"]
                    cam_gt["pen_tip_rendered_class"] = ver["rendered_class"]
                    cam_gt["pen_tip_hit_within_2px"] = ver["tip_hit_within_radius"]
                    dt_d_tot += time.perf_counter() - t_dec0

            keyframe_hashes[f"{cam_tag}_depth_f{rep_frame:04d}_sha256"] = sha256_file(
                dep_dir / f"frame_{rep_frame:04d}.npy"
            )
            keyframe_hashes[f"{cam_tag}_seg_f{rep_frame:04d}_sha256"] = sha256_file(
                sem_dir / f"frame_{rep_frame:04d}.png"
            )
            beauty_times[cam_tag] = round(dt_b_tot, 4)
            aov_times[cam_tag] = round(dt_a_tot, 4)
            decode_times[cam_tag] = round(dt_d_tot, 4)
    elif render_videos:
        for cam in cameras:
            ci = cam.cam_index
            cam_tag = f"cam_{ci:02d}"
            mp4_out = videos_dir / f"{cam_tag}.mp4"
            still_out = out_dir / "diagnostics" / f"still_{cam_tag}_f{rep_frame:04d}.png"
            still_out.parent.mkdir(parents=True, exist_ok=True)

            # 5a. Beauty Video (GPU wgpu)
            dt_b = _run_bloodshot(
                bs_bin,
                [
                    "--size", f"{w_px}x{h_px}",
                    "--scale", "1",
                    "--fps", str(fps),
                    "--render", str(mp4_out),
                ],
                {
                    **base_env,
                    "HW_CAM": str(ci),
                    "HW_AOV": "0",
                    "BLOODSHOT_TRACE": cfg.render.beauty_trace_backend,
                },
                cwd=bs_root,
            )
            beauty_times[cam_tag] = round(dt_b, 4)

            # Also render exact deterministic PNG still at rep_frame for bit-exact hash checks
            _run_bloodshot(
                bs_bin,
                [
                    "--size", f"{w_px}x{h_px}",
                    "--scale", "1",
                    "--still", str(still_out),
                    "--at", f"f{rep_frame}",
                ],
                {
                    **base_env,
                    "HW_CAM": str(ci),
                    "HW_AOV": "0",
                    "HW_FRAME_START": str(rep_frame),
                    "HW_FRAME_END": str(rep_frame),
                    "BLOODSHOT_TRACE": cfg.render.beauty_trace_backend,
                },
                cwd=bs_root,
            )
            keyframe_hashes[f"{cam_tag}_still_sha256"] = sha256_file(still_out)

            # 5b. Crisp Pinhole AOV Pass (CPU 1spp) -> depth + id EXRs for every frame
            cam_aov_dir = out_dir / "aov" / cam_tag
            dep_dir = cam_aov_dir / "depth"
            sem_dir = cam_aov_dir / "seg_semantic"
            ins_dir = cam_aov_dir / "seg_instance"
            for d in (dep_dir, sem_dir, ins_dir):
                d.mkdir(parents=True, exist_ok=True)

            with tempfile.TemporaryDirectory(prefix=f"bs_aov_{cam_tag}_") as tmp_dir_s:
                tmp_dir = Path(tmp_dir_s)
                tmp_mp4 = tmp_dir / "aov_dummy.mp4"
                dt_a = _run_bloodshot(
                    bs_bin,
                    [
                        "--size", f"{w_px}x{h_px}",
                        "--scale", "1",
                        "--fps", str(fps),
                        "--render", str(tmp_mp4),
                    ],
                    {
                        **base_env,
                        "HW_CAM": str(ci),
                        "HW_AOV": "1",
                        "BLOODSHOT_TRACE": cfg.render.aov_trace_backend,
                        "BLOODSHOT_AOV_DIR": str(tmp_dir),
                        "BLOODSHOT_AOV": "depth,id",
                    },
                    cwd=bs_root,
                )
                aov_times[cam_tag] = round(dt_a, 4)

                # 5c. Decode EXRs -> float32 metric depth (.npy), semantic seg (.png), instance seg (.png)
                t_dec0 = time.perf_counter()
                for k in range(n_frames):
                    id_exr = tmp_dir / f"f{k}_id.exr"
                    dp_exr = tmp_dir / f"f{k}_depth.exr"
                    if not id_exr.is_file() or not dp_exr.is_file():
                        raise RuntimeError(f"Missing AOV EXR for frame {k} on {cam_tag}")
                    inst_map, sem_map, n_unk = decoder.decode_id_exr(id_exr)
                    aov_unknown_pixels += n_unk
                    z_map = read_depth_exr(dp_exr)
                    if keep_raw_exr and k == rep_frame:
                        shutil.copy2(id_exr, cam_aov_dir / f"f{k:04d}_id.exr")
                        shutil.copy2(dp_exr, cam_aov_dir / f"f{k:04d}_depth.exr")

                    np.save(str(dep_dir / f"frame_{k:04d}.npy"), z_map.astype(np.float32))
                    cv2.imwrite(str(sem_dir / f"frame_{k:04d}.png"), sem_map)
                    cv2.imwrite(str(ins_dir / f"frame_{k:04d}.png"), inst_map)

                    # Estimate local tip visibility from the mask and depth neighborhood.
                    cam_gt = ann["frames"][k]["cameras"][cam.name]
                    u_px, v_px = cam_gt["pen_tip_2d_px"]
                    z_exp = cam_gt["pen_tip_depth_m"]
                    ver = verify_pen_tip_in_aov(u_px, v_px, z_exp, z_map, sem_map, search_radius_px=2)
                    cam_gt["pen_tip_visible_render"] = ver["visible_render"]
                    cam_gt["pen_tip_occluded_render"] = ver["occluded_render"]
                    cam_gt["pen_tip_rendered_depth_m"] = ver["rendered_depth_m"]
                    cam_gt["pen_tip_depth_error_mm"] = ver["depth_error_mm"]
                    cam_gt["pen_tip_rendered_class"] = ver["rendered_class"]
                    cam_gt["pen_tip_hit_within_2px"] = ver["tip_hit_within_radius"]

                keyframe_hashes[f"{cam_tag}_depth_f{rep_frame:04d}_sha256"] = sha256_file(
                    dep_dir / f"frame_{rep_frame:04d}.npy"
                )
                keyframe_hashes[f"{cam_tag}_seg_f{rep_frame:04d}_sha256"] = sha256_file(
                    sem_dir / f"frame_{rep_frame:04d}.png"
                )
                decode_times[cam_tag] = round(time.perf_counter() - t_dec0, 4)

    timings["beauty_render_per_cam_s"] = beauty_times
    timings["aov_render_per_cam_s"] = aov_times
    timings["aov_decode_per_cam_s"] = decode_times

    # 6. Write simulation truth and any available render diagnostics.
    ann_path = out_dir / "annotations.json"
    ann_sha = save_json_deterministic(ann, ann_path)

    # 7. Generate Visual QA Overview Sheet
    if render_videos:
        _build_overview_sheet(
            out_dir=out_dir,
            ann=ann,
            sample_frame=rep_frame,
            out_png=out_dir / "diagnostics" / "overview_sheet.png",
        )

    # 8. Compute Total Disk Footprint & Write Machine-Readable scene.json
    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    timings["total_wall_s"] = round(time.perf_counter() - t_total_0, 4)

    rendered_frames = [] if not render_videos else (
        target_frames if target_frames is not None else list(range(n_frames))
    )
    scene_manifest = {
        "schema_version": "1.0.0",
        "generator": "handwriting_synth",
        "renderer": "bloodshot-0.1.0" if render_videos else None,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "config": cfg.to_dict(),
        "summary": {
            "hand_mode": cfg.writer.hand_mode,
            "use_hdri": cfg.render.use_hdri if cfg.render.use_hdri is not None else (cfg.writer.hand_mode == "skinned_v2"),
            "rendered_frames": rendered_frames,
            "num_frames": n_frames,
            "fps": fps,
            "duration_s": round(traj.total_duration_s, 6),
            "num_strokes": len(traj.strokes),
            "num_pen_down_strokes": sum(1 for s in traj.strokes if s.is_pen_down and s.arc_length_m > 0),
            "num_ink_segments_emitted": len(traj.ink_segments) if cfg.pen.ink_visible else 0,
            "num_cameras": len(cameras),
            "representative_frame": rep_frame,
            "bloodshot_lint": lint_status,
            "aov_unknown_pixels": aov_unknown_pixels,
            "disk_footprint_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        },
        "document": doc_info,
        "cameras": [c.to_metadata_dict() for c in cameras],
        "draw_order_manifest": ann["draw_order_manifest"],
        "hashes_sha256": {
            "timeline_bin": timeline_sha,
            "annotations_json": ann_sha,
            "document_png": doc_png_sha,
            **keyframe_hashes,
        },
        "timings": timings,
    }
    save_json_deterministic(scene_manifest, out_dir / "scene.json")
    return scene_manifest
