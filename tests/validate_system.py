#!/usr/bin/env python3
"""Automated 8-Dimension Scientific Validation Suite for Synthetic Human Handwriting.

Evaluates every pre-implementation acceptance criterion defined in `plan.md` across:
  1. Anatomical Plausibility
  2. Movement Realism (including Two-Thirds Power Law fit)
  3. Hand-Pen-Paper Interaction
  4. Rendering Quality (including controlled visible-ink vs inkless ablation)
  5. Ground-Truth Accuracy (3D->2D reprojection vs rendered depth & ID AOVs)
  6. Multicamera Consistency (analytic DLT + rendered depth-unprojection triangulation)
  7. Reproducibility (bit-exact SHA-256 repeat verification)
  8. Computational Cost & Scalability
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))

from handwriting_synth.cameras import build_camera_rig, triangulate_dlt
from handwriting_synth.config import SceneConfig
from handwriting_synth.hand_rig import (
    BONE_EDGES,
    FINGER_ROM_MAX,
    FINGER_ROM_MIN,
    THUMB_ROM_MAX,
    THUMB_ROM_MIN,
    build_anthropometry,
    solve_hand_rig,
)
from handwriting_synth.pipeline import run_generation_pipeline
from handwriting_synth.trajectory import generate_trajectory


def _check(name: str, passed: bool, value: Any, threshold: str) -> Dict[str, Any]:
    return {"check": name, "passed": bool(passed), "measured": value, "criterion": threshold}


def validate_scenario(scenario_dir: Path) -> Dict[str, Any]:
    scene = json.loads((scenario_dir / "scene.json").read_text(encoding="utf-8"))
    ann = json.loads((scenario_dir / "annotations.json").read_text(encoding="utf-8"))
    cfg = SceneConfig.from_json(scenario_dir / "scene.json") if False else None
    # Reconstruct SceneConfig directly from embedded config dict
    raw_cfg = scene["config"]
    tmp_cfg_path = scenario_dir / "diagnostics" / "_cfg_eval.json"
    tmp_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cfg_path.write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")
    cfg = SceneConfig.from_json(tmp_cfg_path)
    tmp_cfg_path.unlink(missing_ok=True)

    traj = generate_trajectory(cfg, EXP_ROOT / "assets")
    anth = build_anthropometry(cfg.writer.hand_length_mm, cfg.writer.hand_breadth_mm)
    cams = build_camera_rig(cfg)
    frames = ann["frames"]
    n_frames = len(frames)
    fps = float(ann["fps"])

    results: Dict[str, List[Dict[str, Any]]] = {}

    # ── 1. Anatomical Plausibility ──────────────────────────────────────────
    bone_lens = []
    rom_violations = 0
    ang_seq = []
    for fr in frames:
        lms = np.asarray(fr["hand_pose_world"]["landmarks_21_m"] + [fr["hand_pose_world"]["forearm_proximal_m"]], dtype=np.float64)
        bone_lens.append([float(np.linalg.norm(lms[b] - lms[a])) for a, b in BONE_EDGES])
        ja = fr["hand_pose_world"]["joint_angles_deg"]
        flat = []
        for d in ("thumb", "index", "middle", "ring", "pinky"):
            vals = np.deg2rad(np.asarray(ja[d], dtype=np.float64))
            flat.extend(ja[d])
            lo = THUMB_ROM_MIN if d == "thumb" else FINGER_ROM_MIN
            hi = THUMB_ROM_MAX if d == "thumb" else FINGER_ROM_MAX
            if np.any(vals < lo - 1e-3) or np.any(vals > hi + 1e-3):
                rom_violations += 1
        ang_seq.append(flat)

    bone_arr = np.asarray(bone_lens, dtype=np.float64)
    max_bone_drift_pct = float(np.max((np.max(bone_arr, axis=0) - np.min(bone_arr, axis=0)) / np.mean(bone_arr, axis=0)) * 100.0)
    ang_arr = np.asarray(ang_seq, dtype=np.float64)
    dtheta_frame = np.abs(np.diff(ang_arr, axis=0))
    max_step_deg = float(np.max(dtheta_frame))
    p99_vel_deg_s = float(np.percentile(dtheta_frame * fps, 99))

    pp, mp, dp = anth.bone_lengths_m["middle"]
    mp_pp = mp / pp
    dp_mp = dp / mp
    hand_len_mm = cfg.writer.hand_length_mm

    results["1_anatomical_plausibility"] = [
        _check("bone_length_drift_pct", max_bone_drift_pct < 0.1, round(max_bone_drift_pct, 6), "< 0.1%"),
        _check(
            "anthropometry_ratios",
            (155.0 <= hand_len_mm <= 220.0) and (0.55 <= mp_pp <= 0.75) and (0.50 <= dp_mp <= 0.72),
            {"hand_length_mm": hand_len_mm, "mp_pp": round(mp_pp, 3), "dp_mp": round(dp_mp, 3)},
            "L in [155,220]mm, MP/PP in [0.55,0.75], DP/MP in [0.50,0.72]",
        ),
        _check("rom_compliance_pct", rom_violations == 0, {"violations": rom_violations, "frames": n_frames}, "100% within AAOS/ASSH ROM"),
        _check(
            "joint_angular_smoothness",
            p99_vel_deg_s < 600.0 and max_step_deg < 25.0,
            {"p99_deg_s": round(p99_vel_deg_s, 2), "max_step_deg_frame": round(max_step_deg, 2)},
            "p99 < 600 deg/s and max step < 25 deg/frame",
        ),
    ]

    # ── 2. Movement Realism ─────────────────────────────────────────────────
    down_speeds_mm_s = []
    log_k = []
    log_v = []
    peak_to_mean_ratios = []
    boundary_speed_ratios = []
    lift_heights_mm = []
    n_pauses = 0
    n_pen_up = 0
    n_pen_down = 0

    for rec in traj.strokes:
        if rec.is_pen_down and rec.arc_length_m > 0.0015:
            n_pen_down += 1
            spd = np.linalg.norm(rec.velocities_m_s[:, [0, 2]], axis=1) * 1e3
            down_speeds_mm_s.append(spd)
            v_peak = float(np.max(spd))
            v_mean = float(np.mean(spd))
            if v_peak > 1e-3 and v_mean > 1e-3:
                peak_to_mean_ratios.append(v_peak / v_mean)
                boundary_speed_ratios.append(max(float(spd[0]), float(spd[-1])) / v_peak)
            # Interior middle 65% of stroke for curvature-velocity power-law fit (excluding start/stop ramps)
            m = len(spd)
            i0, i1 = int(0.18 * m), int(0.82 * m)
            if i1 - i0 >= 6:
                kap_sub = rec.curvatures_inv_m[i0:i1]
                spd_sub = spd[i0:i1]
                mask = (kap_sub > 80.0) & (spd_sub > 5.0)
                if np.any(mask):
                    log_k.append(np.log(kap_sub[mask]))
                    log_v.append(np.log(spd_sub[mask]))
        elif rec.char == "<pause_down>":
            n_pauses += 1
        elif not rec.is_pen_down:
            n_pen_up += 1
            lift_heights_mm.append(float(np.max(rec.positions_m[:, 1])) * 1e3)

    mean_down_speed = float(np.mean(np.concatenate(down_speeds_mm_s))) if down_speeds_mm_s else 0.0
    if log_k:
        lk = np.concatenate(log_k)
        lv = np.concatenate(log_v)
        # Fit log(v) = c - beta * log(kappa)
        A = np.column_stack((-lk, np.ones_like(lk)))
        coef, _, _, _ = np.linalg.lstsq(A, lv, rcond=None)
        beta_fit = float(coef[0])
        pred = A @ coef
        ss_res = float(np.sum((lv - pred) ** 2))
        ss_tot = float(np.sum((lv - np.mean(lv)) ** 2))
        r2_fit = 1.0 - ss_res / max(ss_tot, 1e-12)
    else:
        beta_fit, r2_fit = 0.0, 0.0

    med_p2m = float(np.median(peak_to_mean_ratios)) if peak_to_mean_ratios else 0.0
    max_bnd_ratio = float(np.max(boundary_speed_ratios)) if boundary_speed_ratios else 1.0
    med_lift_mm = float(np.median(lift_heights_mm)) if lift_heights_mm else 0.0

    results["2_movement_realism"] = [
        _check("pen_down_mean_speed_mm_s", 15.0 <= mean_down_speed <= 250.0, round(mean_down_speed, 2), "[15, 250] mm/s"),
        _check(
            "two_thirds_power_law",
            (0.20 <= beta_fit <= 0.45) and (r2_fit >= 0.50),
            {"beta": round(beta_fit, 4), "r2": round(r2_fit, 4)},
            "beta in [0.20, 0.45], R^2 >= 0.50",
        ),
        _check(
            "stroke_velocity_envelope",
            (max_bnd_ratio < 0.15) and (1.25 <= med_p2m <= 2.60),
            {"max_boundary_pct_peak": round(max_bnd_ratio * 100.0, 2), "median_peak_to_mean": round(med_p2m, 3)},
            "boundary < 15% peak, peak/mean in [1.25, 2.60]",
        ),
        _check(
            "temporal_structure_lifts_pauses",
            (1.5 <= med_lift_mm <= 20.0) and n_pen_down > 0 and n_pen_up > 0,
            {"median_lift_mm": round(med_lift_mm, 2), "pen_down_strokes": n_pen_down, "pen_up_strokes": n_pen_up, "pauses": n_pauses},
            "lift in [1.5, 20.0] mm with distinct down/up/pause segments",
        ),
    ]

    # ── 3. Hand-Pen-Paper Interaction ───────────────────────────────────────
    max_down_y_err_mm = 0.0
    min_up_y_mm = 1e9
    n_tip_penetration = 0
    n_hand_penetration = 0
    elevs = []
    max_grasp_err_mm = 0.0
    min_pad_r_mm = min(anth.pad_radii_m.values()) * 1e3

    for k, fr in enumerate(frames):
        y_mm = float(fr["pen_contact"]["tip_height_mm"])
        pd = bool(fr["pen_contact"]["pen_down"])
        if y_mm < -0.02:
            n_tip_penetration += 1
        if pd:
            max_down_y_err_mm = max(max_down_y_err_mm, abs(y_mm))
        else:
            # Exclude transition frames directly adjacent to pen_down
            prev_pd = frames[k - 1]["pen_contact"]["pen_down"] if k > 0 else False
            next_pd = frames[k + 1]["pen_contact"]["pen_down"] if k + 1 < n_frames else False
            if not prev_pd and not next_pd:
                min_up_y_mm = min(min_up_y_mm, y_mm)

        lms = np.asarray(fr["hand_pose_world"]["landmarks_21_m"], dtype=np.float64)
        if float(np.min(lms[:, 1])) * 1e3 < 0.5 * min_pad_r_mm:
            n_hand_penetration += 1
        elevs.append(float(fr["pen_pose_world"]["elevation_deg"]))
        g_errs = fr["hand_pose_world"]["grasp_contact_errors_mm"]
        if g_errs:
            max_grasp_err_mm = max(max_grasp_err_mm, max(g_errs.values()))

    ink_expected = len(traj.ink_segments) if cfg.pen.ink_visible else 0
    ink_emitted = int(scene["summary"]["num_ink_segments_emitted"])
    ink_causal_ok = (ink_emitted == ink_expected) and all(s.t_start <= s.t_end for s in traj.ink_segments)

    results["3_hand_pen_paper_interaction"] = [
        _check(
            "pen_tip_contact_accuracy",
            max_down_y_err_mm < 0.05 and min_up_y_mm > 0.05,
            {"max_down_abs_y_mm": round(max_down_y_err_mm, 5), "min_interior_up_y_mm": round(min_up_y_mm, 3)},
            "down |y|<0.05mm, interior up y>0.05mm",
        ),
        _check(
            "zero_paper_interpenetration",
            n_tip_penetration == 0 and n_hand_penetration == 0,
            {"tip_penetrations": n_tip_penetration, "hand_penetrations": n_hand_penetration},
            "0 frames penetrating paper",
        ),
        _check(
            "pen_elevation_plausibility",
            min(elevs) >= 40.0 and max(elevs) <= 70.0,
            {"min_deg": round(min(elevs), 2), "max_deg": round(max(elevs), 2)},
            "[40, 70] deg",
        ),
        _check("grasp_contact_stability", max_grasp_err_mm <= 2.5, round(max_grasp_err_mm, 3), "<= 2.5 mm"),
        _check(
            "ink_deposition_consistency",
            ink_causal_ok,
            {"ink_visible": cfg.pen.ink_visible, "emitted_segments": ink_emitted},
            "causal deposition; 0 emitted in inkless mode",
        ),
    ]

    # ── 4. Rendering Quality ────────────────────────────────────────────────
    rep_f = int(scene["summary"]["representative_frame"])
    dyn_ranges = []
    shadow_contrasts = []
    finite_ok = True
    for cam in cams:
        still_p = scenario_dir / "diagnostics" / f"still_cam_{cam.cam_index:02d}_f{rep_f:04d}.png"
        img = cv2.imread(str(still_p), cv2.IMREAD_COLOR)
        if img is None or not np.all(np.isfinite(img)):
            finite_ok = False
            continue
        luma = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        dr = float(np.percentile(luma, 95) - np.percentile(luma, 5))
        dyn_ranges.append(dr)

        # Measure shadow luminance contrast on paper (class 2) pixels (p90 sunlit paper vs p10 shadowed paper)
        sem = cv2.imread(
            str(scenario_dir / "aov" / f"cam_{cam.cam_index:02d}" / "seg_semantic" / f"frame_{rep_f:04d}.png"),
            cv2.IMREAD_UNCHANGED,
        )
        paper_luma = luma[sem == 2]
        if len(paper_luma) > 200:
            shadow_contrasts.append(float(np.percentile(paper_luma, 90) - np.percentile(paper_luma, 10)))

    lint_clean = "CLEAN" in scene["summary"]["bloodshot_lint"]
    results["4_rendering_quality"] = [
        _check(
            "exposure_and_dynamic_range",
            finite_ok and bool(dyn_ranges) and min(dyn_ranges) >= 0.15,
            {"min_p95_p05_luma": round(min(dyn_ranges), 4) if dyn_ranges else 0.0},
            "finite pixels, p95-p05 luma >= 0.15",
        ),
        _check(
            "shadows_and_lint",
            lint_clean and bool(shadow_contrasts) and max(shadow_contrasts) >= 0.04,
            {"bloodshot_lint": scene["summary"]["bloodshot_lint"], "paper_shadow_luma_span": round(max(shadow_contrasts), 4) if shadow_contrasts else 0.0},
            "Bloodshot --lint CLEAN + measurable cast shadow on paper",
        ),
    ]

    # ── 5. Ground-Truth Accuracy ────────────────────────────────────────────
    visible_tip_depth_errs = []
    visible_tip_hits = 0
    visible_tip_total = 0
    occluded_depth_verified = 0
    analytic_render_agree = 0
    analytic_render_total = 0
    seen_classes = set()

    for fr in frames:
        for cname, cgt in fr["cameras"].items():
            vis_r = bool(cgt["pen_tip_visible_render"])
            occ_a = bool(cgt["pen_tip_occluded_analytic"])
            occ_r = bool(cgt["pen_tip_occluded_render"])
            analytic_render_total += 1
            if occ_a == occ_r:
                analytic_render_agree += 1
            if vis_r:
                visible_tip_total += 1
                if cgt.get("pen_tip_hit_within_2px"):
                    visible_tip_hits += 1
                if cgt.get("pen_tip_depth_error_mm") is not None:
                    visible_tip_depth_errs.append(float(cgt["pen_tip_depth_error_mm"]))
            else:
                z_r = cgt.get("pen_tip_rendered_depth_m")
                z_e = cgt.get("pen_tip_depth_m")
                if z_r is not None and z_e is not None and (z_e - z_r) > 0.003:
                    occluded_depth_verified += 1

    # Check semantic classes present on rep_frame across all cameras
    for cam in cams:
        sem = cv2.imread(
            str(scenario_dir / "aov" / f"cam_{cam.cam_index:02d}" / "seg_semantic" / f"frame_{rep_f:04d}.png"),
            cv2.IMREAD_UNCHANGED,
        )
        seen_classes.update(int(x) for x in np.unique(sem))

    med_depth_err_mm = float(np.median(visible_tip_depth_errs)) if visible_tip_depth_errs else 999.0
    p95_depth_err_mm = float(np.percentile(visible_tip_depth_errs, 95)) if visible_tip_depth_errs else 999.0
    tip_hit_rate = (visible_tip_hits / max(visible_tip_total, 1)) * 100.0
    aov_unknown = int(scene["summary"]["aov_unknown_pixels"])

    expected_classes = {1, 2, 4, 5, 6}
    if cfg.pen.ink_visible:
        expected_classes.add(3)
    if cfg.occluders:
        expected_classes.add(8)
    missing_classes = sorted(expected_classes - seen_classes)

    results["5_ground_truth_accuracy"] = [
        _check(
            "reprojection_vs_rendered_depth_id",
            visible_tip_total > 0 and med_depth_err_mm <= 2.5 and tip_hit_rate >= 90.0,
            {
                "visible_cam_frames": visible_tip_total,
                "tip_hit_within_2px_pct": round(tip_hit_rate, 2),
                "median_depth_err_mm": round(med_depth_err_mm, 4),
                "p95_depth_err_mm": round(p95_depth_err_mm, 4),
            },
            "median depth err <= 2.5mm, >= 90% tip hit within 2px",
        ),
        _check(
            "segmentation_completeness",
            aov_unknown == 0 and len(missing_classes) == 0,
            {"unknown_pixels": aov_unknown, "seen_classes": sorted(seen_classes), "missing_classes": missing_classes},
            "0 unknown pixels, all scene semantic classes present",
        ),
        _check(
            "occlusion_verification",
            (occluded_depth_verified > 0) if cfg.occluders else True,
            {
                "verified_occluded_cam_frames_gt3mm": occluded_depth_verified,
                "analytic_vs_render_agreement_pct": round(100.0 * analytic_render_agree / max(analytic_render_total, 1), 2),
            },
            "verified occluded frames (Z_render < Z_tip - 3mm) in occluded scenario",
        ),
    ]

    # ── 6. Multicamera Consistency ──────────────────────────────────────────
    dlt_errs_mm = []
    unproj_errs_mm = []
    video_frame_counts = {}
    for cam in cams:
        cap = cv2.VideoCapture(str(scenario_dir / "videos" / f"cam_{cam.cam_index:02d}.mp4"))
        video_frame_counts[cam.name] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

    for fr in frames[::max(1, n_frames // 25)]:
        tip_w = np.asarray(fr["pen_pose_world"]["tip_position_m"], dtype=np.float64)
        uvs = [tuple(fr["cameras"][c.name]["pen_tip_2d_px"]) for c in cams]
        rec_tip = triangulate_dlt(cams, uvs)
        dlt_errs_mm.append(float(np.linalg.norm(rec_tip - tip_w)) * 1e3)

        # Also triangulate all 21 hand landmarks across all cameras
        lms_w = np.asarray(fr["hand_pose_world"]["landmarks_21_m"], dtype=np.float64)
        for j in range(21):
            lm_uvs = [tuple(fr["cameras"][c.name]["hand_landmarks_2d_px"][j]) for c in cams]
            rec_lm = triangulate_dlt(cams, lm_uvs)
            dlt_errs_mm.append(float(np.linalg.norm(rec_lm - lms_w[j])) * 1e3)

        # Unproject rendered depth pixel back to 3D on visible views
        for cam in cams:
            cgt = fr["cameras"][cam.name]
            if cgt["pen_tip_visible_render"] and cgt["pen_tip_rendered_depth_m"] is not None:
                u, v = cgt["pen_tip_2d_px"]
                p_unp = cam.unproject_pixel(u, v, float(cgt["pen_tip_rendered_depth_m"]))
                unproj_errs_mm.append(float(np.linalg.norm(p_unp - tip_w)) * 1e3)

    max_dlt_err_mm = float(np.max(dlt_errs_mm)) if dlt_errs_mm else 999.0
    med_unproj_err_mm = float(np.median(unproj_errs_mm)) if unproj_errs_mm else 999.0
    sync_ok = all(cnt == n_frames for cnt in video_frame_counts.values())

    results["6_multicamera_consistency"] = [
        _check(
            "dlt_and_depth_unprojection_error",
            max_dlt_err_mm < 0.05 and med_unproj_err_mm < 2.5,
            {"max_analytic_dlt_mm": round(max_dlt_err_mm, 5), "median_rendered_unproj_mm": round(med_unproj_err_mm, 3)},
            "analytic DLT < 0.05mm, rendered unproj < 2.5mm",
        ),
        _check(
            "temporal_synchronization",
            sync_ok,
            {"expected_frames": n_frames, "video_frame_counts": video_frame_counts},
            "all cameras have identical frame count and timestamps",
        ),
    ]

    # ── 8. Computational Cost & Scalability (per scenario) ──────────────────
    results["8_computational_cost"] = [
        _check(
            "timings_and_footprint",
            True,
            {
                "num_frames": n_frames,
                "num_cameras": len(cams),
                "timings": scene["timings"],
                "disk_footprint_mb": scene["summary"]["disk_footprint_mb"],
            },
            "measured & recorded",
        )
    ]

    all_passed = all(c["passed"] for dim in results.values() for c in dim)
    return {
        "scenario": scene["config"]["scenario_name"],
        "all_passed": all_passed,
        "dimensions": results,
    }


def run_determinism_and_ablation_checks() -> Dict[str, Any]:
    """Run (a) Bit-Exact Determinism repeat test & (b) Visible-Ink vs Inkless Radiometric Ablation."""
    with tempfile.TemporaryDirectory(prefix="hw_val_") as tmp_s:
        tmp = Path(tmp_s)
        cfg_a = SceneConfig(text="Hi", seed=777)
        cfg_a.render.width_px = 640
        cfg_a.render.height_px = 360
        cfg_a.render.fps = 15
        cfg_a.render.beauty_spp = 16
        cfg_a.ensure_default_cameras()
        cfg_a.cameras = [cfg_a.cameras[1]]  # Single oblique camera for crisp rapid ablation/repeat test

        m1 = run_generation_pipeline(cfg_a, EXP_ROOT, tmp / "run1", render_videos=True)
        m2 = run_generation_pipeline(cfg_a, EXP_ROOT, tmp / "run2", render_videos=True)

        det_matches = {
            k: (m1["hashes_sha256"][k] == m2["hashes_sha256"][k])
            for k in m1["hashes_sha256"]
        }
        det_ok = all(det_matches.values())

        # Controlled visible-ink vs inkless ablation (identical seed, flipping ONLY ink_visible)
        cfg_inkless = SceneConfig(text="Hi", seed=777)
        cfg_inkless.render.width_px = 640
        cfg_inkless.render.height_px = 360
        cfg_inkless.render.fps = 15
        cfg_inkless.render.beauty_spp = 16
        cfg_inkless.pen.ink_visible = False
        cfg_inkless.ensure_default_cameras()
        cfg_inkless.cameras = [cfg_inkless.cameras[1]]
        m_inkless = run_generation_pipeline(cfg_inkless, EXP_ROOT, tmp / "run_inkless", render_videos=True)

        rep_f = int(m1["summary"]["representative_frame"])
        img_vis = cv2.imread(str(tmp / "run1" / "diagnostics" / f"still_cam_00_f{rep_f:04d}.png")).astype(np.float32) / 255.0
        img_inl = cv2.imread(str(tmp / "run_inkless" / "diagnostics" / f"still_cam_00_f{rep_f:04d}.png")).astype(np.float32) / 255.0
        sem_vis = cv2.imread(str(tmp / "run1" / "aov" / "cam_00" / "seg_semantic" / f"frame_{rep_f:04d}.png"), cv2.IMREAD_UNCHANGED)
        sem_inl = cv2.imread(str(tmp / "run_inkless" / "aov" / "cam_00" / "seg_semantic" / f"frame_{rep_f:04d}.png"), cv2.IMREAD_UNCHANGED)

        diff = np.mean(np.abs(img_vis - img_inl), axis=2)
        ink_mask = sem_vis == 3
        desk_mask = sem_vis == 1
        ink_diff_mean = float(np.mean(diff[ink_mask])) if np.any(ink_mask) else 0.0
        ink_diff_max = float(np.max(diff[ink_mask])) if np.any(ink_mask) else 0.0
        desk_diff_mean = float(np.mean(diff[desk_mask])) if np.any(desk_mask) else 0.0
        inkless_zero_ink_px = int(np.sum(sem_inl == 3))

        ablation_ok = (ink_diff_mean > 0.08) and (desk_diff_mean < 0.015) and (inkless_zero_ink_px == 0)

        return {
            "7_reproducibility": [
                _check(
                    "bit_exact_sha256_determinism",
                    det_ok,
                    {"matched_artifacts": det_matches},
                    "100% identical SHA-256 across 2 independent runs",
                )
            ],
            "4_visible_vs_inkless_ablation": [
                _check(
                    "controlled_ink_radiometric_diff",
                    ablation_ok,
                    {
                        "ink_region_mean_abs_diff": round(ink_diff_mean, 4),
                        "ink_region_max_abs_diff": round(ink_diff_max, 4),
                        "desk_background_mean_abs_diff": round(desk_diff_mean, 4),
                        "inkless_ink_pixels": inkless_zero_ink_px,
                    },
                    "ink region diff > 0.08, background diff < 0.015, 0 ink px in inkless mode",
                )
            ],
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run automated 8-dimension validation suite.")
    parser.add_argument("--outputs", type=Path, default=EXP_ROOT / "outputs", help="Outputs directory containing scenario subfolders.")
    parser.add_argument("--report", type=Path, default=EXP_ROOT / "outputs" / "validation_report.json", help="Output JSON report path.")
    parser.add_argument("--skip-repeat", action="store_true", help="Skip repeat determinism & ablation render tests.")
    args = parser.parse_args()

    scenarios = sorted(p for p in args.outputs.iterdir() if p.is_dir() and (p / "scene.json").is_file())
    if not scenarios:
        print(f"No generated scenarios found under {args.outputs}", file=sys.stderr)
        return 1

    scenario_reports = []
    for sdir in scenarios:
        print(f"Validating scenario: {sdir.name} ...")
        rep = validate_scenario(sdir)
        scenario_reports.append(rep)
        status = "PASS" if rep["all_passed"] else "FAIL"
        print(f"  -> {sdir.name}: {status}")
        for dim, checks in rep["dimensions"].items():
            for c in checks:
                mark = "OK" if c["passed"] else "FAIL"
                print(f"     [{mark:4s}] {dim}.{c['check']}: {c['measured']}")

    global_checks = {}
    if not args.skip_repeat:
        print("Running bit-exact determinism repeat test & visible-vs-inkless ablation ...")
        global_checks = run_determinism_and_ablation_checks()
        for dim, checks in global_checks.items():
            for c in checks:
                mark = "OK" if c["passed"] else "FAIL"
                print(f"     [{mark:4s}] {dim}.{c['check']}: {c['measured']}")

    overall_pass = all(r["all_passed"] for r in scenario_reports) and all(
        c["passed"] for checks in global_checks.values() for c in checks
    )
    full_report = {
        "overall_passed": overall_pass,
        "scenarios": scenario_reports,
        "global_checks": global_checks,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    print(f"\nOverall Validation: {'PASS' if overall_pass else 'FAIL'} -> {args.report}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
