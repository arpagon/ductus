#!/usr/bin/env python3
"""Automated functional & quantitative validation suite for `hand_v2` (`skinned_v2`).

Verifies all acceptance criteria (M1-M8) with independent triangle-level pen intersection
checks against Bloodshot's exact 5-part rendered pen profile & lathe mesh, explicit
negative control, real posed M1 seam measurements, full biomechanical ROM/smoothness
verification, and exact pixel-center M5 ray-cast parity — without lowering any threshold:

  M1:  Actually measured posed wrist-seam, UV-seam, and nail-boundary continuity
  M2:  Rendered surface paper non-penetration across all frames of 6 combos + 3 benchmarks
  M2b: Ulnar support grounding on pen-down vs clean vertical lift on pen-up across all 9 cases
  M3n: Negative control — synthetic triangle crossing pen with all 3 vertices outside
  M3a: Independent triangle-level + pen-axis + exact tri-tri non-interpenetration against
       exact rendered pen profile (tip, cone, grip bulge, barrel, cap) across all frames
  M3b: Active digit non-floating contact against exact rendered pen profile (legacy M3b)
  M3c: Active digit actual triangle-surface & exact 3D pen-mesh contact (~0.1-0.2 mm) + nail clearance
  M3d: Negative control — naive blanket r_clear reduction without triangle-chord safety causes crossings
  M4a: 21-landmark-to-surface anatomical consistency
  M4b: Biomechanical rig integrity (0 ROM violations, <0.1% bone drift, smoothness, IK)
  M5:  Beauty + pinhole AOV parity + exact pixel-center Python-vs-Bloodshot ray-cast parity
  M6:  Bit-exact SHA-256 deterministic replay on GPU wgpu beauty + CPU pinhole AOV
  M7:  Photometric quality (`--lint CLEAN`, dynamic range >= 0.15, paper cast shadow >= 0.04)
  M8:  Legacy `articulated_v1` bit-exact preservation & baseline outputs intact
"""

from __future__ import annotations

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

from handwriting_synth.cameras import build_camera_rig
from handwriting_synth.config import SceneConfig
from handwriting_synth.hand_mesh import (
    deform_hand_mesh,
    evaluate_pen_mesh_intersection,
    evaluate_surface_metrics,
    load_hand_rest_asset,
)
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


def _check(name: str, passed: bool, measured: Any, criterion: str) -> Dict[str, Any]:
    return {"check": name, "passed": bool(passed), "measured": measured, "criterion": criterion}


def _ray_mesh_min_z(
    eye: np.ndarray,
    fwd: np.ndarray,
    ray_dir: np.ndarray,
    v0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
) -> float | None:
    """Exact vectorized Moller-Trumbore ray-triangle intersection returning planar camera depth Z_c."""
    pvec = np.cross(ray_dir[None, :], e2)
    det = np.sum(e1 * pvec, axis=1)
    valid = np.abs(det) > 1e-12
    if not np.any(valid):
        return None
    inv_det = 1.0 / det[valid]
    tvec = eye[None, :] - v0[valid]
    u = np.sum(tvec * pvec[valid], axis=1) * inv_det
    m1 = (u >= -1e-6) & (u <= 1.0 + 1e-6)
    if not np.any(m1):
        return None
    tvec_m = tvec[m1]
    e1_m = e1[valid][m1]
    e2_m = e2[valid][m1]
    inv_m = inv_det[m1]
    u_m = u[m1]
    qvec = np.cross(tvec_m, e1_m)
    v = np.sum(ray_dir[None, :] * qvec, axis=1) * inv_m
    m2 = (v >= -1e-6) & (u_m + v <= 1.0 + 1e-6)
    if not np.any(m2):
        return None
    t = np.sum(e2_m[m2] * qvec[m2], axis=1) * inv_m[m2]
    pos_t = t[t > 1e-5]
    if len(pos_t) == 0:
        return None
    t_min = float(np.min(pos_t))
    return float(t_min * np.dot(fwd, ray_dir))


def _check_rig_biomechanics(cfg: SceneConfig, rig) -> Dict[str, Any]:
    """Verify full biomechanical rig criteria (matching validate_system.py thresholds)."""
    anth = build_anthropometry(cfg.writer.hand_length_mm, cfg.writer.hand_breadth_mm)
    min_pad_r_mm = min(anth.pad_radii_m.values()) * 1e3
    fps = float(rig.fps)

    bone_lens = []
    rom_violations = 0
    ang_seq = []
    elevs = []
    max_grasp_err = 0.0
    hand_lm_paper_pens = 0
    min_lm_y_mm = 1e9

    for fr in rig.frames:
        lms = fr.landmarks
        bone_lens.append([float(np.linalg.norm(lms[b] - lms[a])) for a, b in BONE_EDGES])
        flat = []
        for d in ("thumb", "index", "middle", "ring", "pinky"):
            vals = np.deg2rad(np.asarray(fr.joint_angles_deg[d], dtype=np.float64))
            flat.extend(fr.joint_angles_deg[d])
            lo = THUMB_ROM_MIN if d == "thumb" else FINGER_ROM_MIN
            hi = THUMB_ROM_MAX if d == "thumb" else FINGER_ROM_MAX
            if np.any(vals < lo - 1e-3) or np.any(vals > hi + 1e-3):
                rom_violations += 1
        ang_seq.append(flat)
        elevs.append(float(fr.pen_elevation_deg))
        if fr.grasp_contact_errors_mm:
            max_grasp_err = max(max_grasp_err, max(fr.grasp_contact_errors_mm.values()))
        my = float(np.min(lms[:21, 1])) * 1e3
        min_lm_y_mm = min(min_lm_y_mm, my)
        if my < 0.5 * min_pad_r_mm:
            hand_lm_paper_pens += 1

    bone_arr = np.asarray(bone_lens, dtype=np.float64)
    max_bone_drift_pct = float(
        np.max((np.max(bone_arr, axis=0) - np.min(bone_arr, axis=0)) / np.mean(bone_arr, axis=0)) * 100.0
    )
    ang_arr = np.asarray(ang_seq, dtype=np.float64)
    dtheta = np.abs(np.diff(ang_arr, axis=0))
    max_step_deg = float(np.max(dtheta))
    p99_vel_deg_s = float(np.percentile(dtheta * fps, 99))

    passed = (
        max_bone_drift_pct < 0.1
        and rom_violations == 0
        and p99_vel_deg_s < 600.0
        and max_step_deg < 25.0
        and min(elevs) >= 40.0
        and max(elevs) <= 70.0
        and max_grasp_err <= 2.5
        and hand_lm_paper_pens == 0
    )
    return {
        "passed": passed,
        "frames": len(rig.frames),
        "bone_drift_pct": round(max_bone_drift_pct, 6),
        "rom_violations": rom_violations,
        "p99_vel_deg_s": round(p99_vel_deg_s, 2),
        "max_step_deg": round(max_step_deg, 2),
        "elev_min_deg": round(min(elevs), 2),
        "elev_max_deg": round(max(elevs), 2),
        "max_ik_err_mm": round(max_grasp_err, 4),
        "min_lm_y_mm": round(min_lm_y_mm, 3),
        "lm_paper_pens": hand_lm_paper_pens,
    }


def check_m3_negative_control() -> Dict[str, Any]:
    """Negative control: synthetic triangle crossing pen barrel with ALL 3 vertices strictly outside."""
    pen_tip = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    pen_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    pen_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    pen_r = 0.0044
    pen_l = 0.142

    # Construct an equilateral-like triangle at s = 0.080 m whose 3 vertices sit at r = 12 mm
    # (7.6 mm OUTSIDE the 4.4 mm pen barrel!), yet the triangle face slices directly through r = 0!
    synth_P = np.array(
        [
            [0.012, 0.080, 0.000],
            [-0.010, 0.079, 0.010],
            [-0.010, 0.081, -0.010],
        ],
        dtype=np.float64,
    )
    synth_tris = np.array([[0, 1, 2]], dtype=np.uint32)

    res = evaluate_pen_mesh_intersection(
        positions=synth_P,
        tris=synth_tris,
        pen_tip=pen_tip,
        pen_axis=pen_axis,
        pen_right=pen_right,
        pen_radius_m=pen_r,
        pen_length_m=pen_l,
        pen_type="ballpoint",
        run_exact_tri_tri=True,
    )
    # Vertex-only check MUST be fooled (0 pen verts, min_vert > +6mm), while triangle-level MUST catch it!
    passed = (
        res["vertex_penetrating_count"] == 0
        and res["min_vert_signed_dist_mm"] > 6.0
        and res["axis_hit_tris"] == 1
        and res["penetrating_tris"] == 1
        and res["min_tri_signed_dist_mm"] < -4.0
        and res["tri_tri_intersecting_pairs"] > 0
    )
    return _check(
        "M3_negative_control_synthetic_tri_crossing",
        passed,
        res,
        "vertex-only sees 0 pen verts (>+6mm) while triangle-level catches axis_hit=1, pen_tris=1, tri_tri>0, min_tri<-4mm",
    )


def check_m3d_blanket_r_clear_negative_control(asset: Any) -> Dict[str, Any]:
    """Negative control: naive blanket r_clear reduction without triangle-chord safety MUST fail with crossings,
    while default triangle-chord-safe conformity achieves 0 crossings & ~0.10-0.20 mm actual contact."""
    cfg = SceneConfig.from_json(EXP_ROOT / "configs" / "occluded_lateral.json")
    cfg.writer.hand_mode = "skinned_v2"
    traj = generate_trajectory(cfg, EXP_ROOT / "assets")
    rig = solve_hand_rig(cfg, traj)
    fr = rig.frames[154]

    pen_r = cfg.pen.pen_radius_mm * 1e-3
    pen_l = cfg.pen.pen_length_mm * 1e-3
    hl = cfg.writer.hand_length_mm * 1e-3
    hb = cfg.writer.hand_breadth_mm * 1e-3

    # Naive blanket reduction to +0.08 mm WITHOUT Pass 2 triangle-chord safety
    mesh_naive = deform_hand_mesh(
        asset=asset,
        landmarks_22=fr.landmarks,
        palm_right=fr.palm_right,
        palm_normal=fr.palm_normal,
        pen_tip=fr.pen_tip,
        pen_axis=fr.pen_axis,
        pen_radius_m=pen_r,
        pen_length_m=pen_l,
        hand_length_m=hl,
        hand_breadth_m=hb,
        left_handed=True,
        vertex_clearance_m=0.00008,
        tri_min_clearance_m=0.0,
        tri_chord_iters=0,
    )
    tris_naive = np.vstack([mesh_naive.tris_forearm, mesh_naive.tris_hand, mesh_naive.tris_nails])
    res_naive = evaluate_pen_mesh_intersection(
        positions=mesh_naive.positions,
        tris=tris_naive,
        pen_tip=fr.pen_tip,
        pen_axis=fr.pen_axis,
        pen_right=fr.pen_right,
        pen_radius_m=pen_r,
        pen_length_m=pen_l,
        pen_type=cfg.pen.pen_type,
        run_exact_tri_tri=True,
    )

    # Default triangle-chord-safe conformity
    mesh_safe = deform_hand_mesh(
        asset=asset,
        landmarks_22=fr.landmarks,
        palm_right=fr.palm_right,
        palm_normal=fr.palm_normal,
        pen_tip=fr.pen_tip,
        pen_axis=fr.pen_axis,
        pen_radius_m=pen_r,
        pen_length_m=pen_l,
        hand_length_m=hl,
        hand_breadth_m=hb,
        left_handed=True,
    )
    tris_safe = np.vstack([mesh_safe.tris_forearm, mesh_safe.tris_hand, mesh_safe.tris_nails])
    res_safe = evaluate_pen_mesh_intersection(
        positions=mesh_safe.positions,
        tris=tris_safe,
        pen_tip=fr.pen_tip,
        pen_axis=fr.pen_axis,
        pen_right=fr.pen_right,
        pen_radius_m=pen_r,
        pen_length_m=pen_l,
        pen_type=cfg.pen.pen_type,
        run_exact_tri_tri=True,
    )

    passed = (
        res_naive["vertex_penetrating_count"] == 0
        and res_naive["penetrating_tris"] > 0
        and res_naive["min_tri_signed_dist_mm"] < 0.0
        and res_naive["tri_tri_intersecting_pairs"] > 0
        and res_safe["penetrating_tris"] == 0
        and res_safe["tri_tri_intersecting_pairs"] == 0
        and res_safe["min_tri_signed_dist_mm"] >= 0.09
    )
    return _check(
        "M3d_negative_control_blanket_r_clear_reduction_vs_tri_chord_safe",
        passed,
        {
            "naive_blanket_0p08mm_no_chord_pass": res_naive,
            "default_tri_chord_safe_conformity": res_safe,
        },
        "naive blanket r_clear (+0.08mm, no chord pass) fools vertex check (0 pen verts) yet fails tri & tri-tri tests (>0 crossings); default tri-chord-safe pass has 0 crossings & min_tri >= +0.09mm",
    )


def check_m1_to_m4_all_grasps_and_benchmarks(asset_path: Path) -> List[Dict[str, Any]]:
    asset = load_hand_rest_asset(asset_path)

    # Full all-frame (frame_stride=1) evaluation across all 6 (grip, handedness) combos + all 3 benchmarks!
    cases = []
    base_cfg = SceneConfig.from_json(EXP_ROOT / "configs" / "visible_ink_tripod.json")
    base_cfg.text = "Hand v2\n2026"
    base_cfg.writer.hand_mode = "skinned_v2"
    base_traj = generate_trajectory(base_cfg, EXP_ROOT / "assets")

    for grip in ("dynamic_tripod", "lateral_tripod", "dynamic_quadrupod"):
        for handed in ("right", "left"):
            cfg = SceneConfig.from_json(EXP_ROOT / "configs" / "visible_ink_tripod.json")
            cfg.text = "Hand v2\n2026"
            cfg.writer.hand_mode = "skinned_v2"
            cfg.writer.grip = grip
            cfg.writer.handedness = handed
            cases.append((f"{grip}_{handed}", cfg, base_traj))

    for bench_name in ("visible_ink_tripod", "occluded_lateral", "inkless_quadrupod"):
        cfg = SceneConfig.from_json(EXP_ROOT / "configs" / f"{bench_name}.json")
        cfg.writer.hand_mode = "skinned_v2"
        traj = generate_trajectory(cfg, EXP_ROOT / "assets")
        cases.append((f"bench_{bench_name}", cfg, traj))

    reports: Dict[str, Dict[str, Any]] = {}
    bio_reports: Dict[str, Dict[str, Any]] = {}

    all_m1_ok = True
    all_m2_ok = True
    all_m2b_ok = True
    all_m3_tri_ok = True
    all_m3_contact_ok = True
    all_m3c_surface_ok = True
    all_m4_ok = True
    all_bio_ok = True
    total_frames_checked = 0
    total_tri_tri_frames = 0

    for key, cfg, traj in cases:
        rig = solve_hand_rig(cfg, traj)
        bio = _check_rig_biomechanics(cfg, rig)
        bio_reports[key] = bio
        if not bio["passed"]:
            all_bio_ok = False

        m = evaluate_surface_metrics(
            asset=asset,
            rig=rig,
            pen_radius_m=cfg.pen.pen_radius_mm * 1e-3,
            pen_length_m=cfg.pen.pen_length_mm * 1e-3,
            hand_length_m=cfg.writer.hand_length_mm * 1e-3,
            hand_breadth_m=cfg.writer.hand_breadth_mm * 1e-3,
            pen_type=cfg.pen.pen_type,
            frame_stride=1,
            exact_tri_tri_stride=5,
        )
        reports[key] = m
        total_frames_checked += m["frames_evaluated"]
        total_tri_tri_frames += m["M3_tri_tri_frames_checked"]

        if (
            m["M1_shared_wrist_weld_ids"] < 16
            or m["M1_unmatched_wrist_edges"] > 0
            or m["M1_wrist_seam_max_pos_diff_mm"] > 1e-4
            or m["M1_wrist_seam_max_nrm_deg"] > 1e-3
            or m["M1_uv_seam_max_pos_diff_mm"] > 1e-4
            or m["M1_uv_seam_max_nrm_deg"] > 1e-3
            or m["M1_posed_nail_bnd_median_mm"] > 0.30
            or m["M1_degenerate_tris"] > 0
            or not m["M1_finite_ok"]
        ):
            all_m1_ok = False

        if m["M2_paper_penetrating_verts"] > 0 or m["M2_min_surface_y_mm"] < 0.0:
            all_m2_ok = False

        down_med = m["M2_down_median_min_y_mm"]
        up_hi_med = m["M2_up_high_median_min_y_mm"]
        low_bones = {int(b) for b in m["M2_down_lowest_bones"].keys()}
        if (
            down_med is None
            or up_hi_med is None
            or down_med > 0.65
            or up_hi_med < 3.0
            or (up_hi_med - down_med) < 2.5
            or not low_bones.issubset({14, 15, 16})
        ):
            all_m2b_ok = False

        if (
            m["M3_axis_hit_frames"] > 0
            or m["M3_pen_tri_frames"] > 0
            or m["M3_min_tri_signed_dist_mm"] < 0.0
            or m["M3_tri_tri_hit_frames"] > 0
            or m["M3_web_min_signed_dist_mm"] < 0.0
            or m["M3_pen_penetrating_verts"] > 0
        ):
            all_m3_tri_ok = False

        for d, stats in m["M3_active_digit_gap_mm"].items():
            if stats["median"] is None or stats["median"] > 1.2 or stats["max"] > 2.5:
                all_m3_contact_ok = False

        for d, tstats in m["M3_active_digit_tri_surface_gap_mm"].items():
            if tstats["median"] is None or tstats["median"] > 0.20 or tstats["p95"] > 0.25 or tstats["max"] > 0.30:
                all_m3c_surface_ok = False
        for d, estats in m["M3_active_digit_exact_pen_mesh_gap_mm"].items():
            if estats["median"] is None or estats["median"] > 0.20 or estats["max"] > 0.30:
                all_m3c_surface_ok = False
        for d, ng in m["M3_active_digit_nail_min_gap_mm"].items():
            if ng is None or ng < 1.5:
                all_m3c_surface_ok = False

        lm = m["M4_landmark_to_surface_mm"]
        if not (0.05 <= lm["min"] and 3.0 <= lm["median"] <= 12.0 and lm["max"] <= 22.0):
            all_m4_ok = False

    m1_summary = {
        "cases_measured": len(reports),
        "shared_wrist_weld_ids": reports["dynamic_tripod_right"]["M1_shared_wrist_weld_ids"],
        "shared_wrist_vert_indices": reports["dynamic_tripod_right"]["M1_shared_wrist_seam_verts"],
        "max_unmatched_wrist_edges": max(v["M1_unmatched_wrist_edges"] for v in reports.values()),
        "max_wrist_seam_pos_diff_mm": max(v["M1_wrist_seam_max_pos_diff_mm"] for v in reports.values()),
        "max_wrist_seam_nrm_deg": max(v["M1_wrist_seam_max_nrm_deg"] for v in reports.values()),
        "max_uv_seam_pos_diff_mm": max(v["M1_uv_seam_max_pos_diff_mm"] for v in reports.values()),
        "max_uv_seam_nrm_deg": max(v["M1_uv_seam_max_nrm_deg"] for v in reports.values()),
        "posed_nail_bnd_median_max_mm": max(v["M1_posed_nail_bnd_median_mm"] for v in reports.values()),
        "posed_nail_bnd_p95_max_mm": max(v["M1_posed_nail_bnd_p95_mm"] for v in reports.values()),
        "posed_nail_bnd_worst_max_mm": max(v["M1_posed_nail_bnd_max_mm"] for v in reports.values()),
        "total_degenerate_tris": sum(v["M1_degenerate_tris"] for v in reports.values()),
        "all_finite": all(v["M1_finite_ok"] for v in reports.values()),
    }

    return [
        _check(
            "M1_posed_mesh_seams_and_nail_boundary",
            all_m1_ok,
            m1_summary,
            "0 unmatched wrist edges, 0 mm wrist/UV seam gap, 0 deg normal jump, posed nail boundary median <= 0.30 mm, 0 degen tris",
        ),
        _check(
            "M2_surface_paper_non_penetration_all_frames",
            all_m2_ok,
            {
                "total_frames_evaluated": total_frames_checked,
                "cases": {
                    k: {
                        "frames": v["frames_evaluated"],
                        "min_y_mm": v["M2_min_surface_y_mm"],
                        "down_min_y_mm": v["M2_down_min_y_mm"],
                        "down_med_min_y_mm": v["M2_down_median_min_y_mm"],
                        "up_min_y_mm": v["M2_up_min_y_mm"],
                        "up_high_med_min_y_mm": v["M2_up_high_median_min_y_mm"],
                        "down_lowest_bones": v["M2_down_lowest_bones"],
                        "pen_verts": v["M2_paper_penetrating_verts"],
                    }
                    for k, v in reports.items()
                },
            },
            "0 surface vertices below y = 0 across 100% of frames in all 6 combos + 3 benchmarks",
        ),
        _check(
            "M2b_ulnar_support_down_vs_lift_all_cases",
            all_m2b_ok,
            {
                k: {
                    "down_med_min_y_mm": v["M2_down_median_min_y_mm"],
                    "up_high_med_min_y_mm": v["M2_up_high_median_min_y_mm"],
                    "lift_delta_mm": round(v["M2_up_high_median_min_y_mm"] - v["M2_down_median_min_y_mm"], 3)
                    if (v["M2_up_high_median_min_y_mm"] is not None and v["M2_down_median_min_y_mm"] is not None)
                    else None,
                    "down_lowest_bones": v["M2_down_lowest_bones"],
                }
                for k, v in reports.items()
            },
            "pen-down grounded ulnar 5th-digit support (bones 14..16, med <= 0.65 mm), clean peak lift (tip_y>=3mm med >= 3.0 mm, delta >= 2.5 mm)",
        ),
        check_m3_negative_control(),
        check_m3d_blanket_r_clear_negative_control(asset),
        _check(
            "M3a_triangle_level_pen_and_web_non_interpenetration_all_frames",
            all_m3_tri_ok,
            {
                "total_frames_evaluated": total_frames_checked,
                "total_exact_tri_tri_frames": total_tri_tri_frames,
                "cases": {
                    k: {
                        "frames": v["frames_evaluated"],
                        "axis_hit_frames": v["M3_axis_hit_frames"],
                        "max_axis_inside_mm": v["M3_max_axis_inside_mm"],
                        "pen_tri_frames": v["M3_pen_tri_frames"],
                        "min_tri_signed_mm": v["M3_min_tri_signed_dist_mm"],
                        "tri_tri_checked": v["M3_tri_tri_frames_checked"],
                        "tri_tri_hit_frames": v["M3_tri_tri_hit_frames"],
                        "web_min_mm": v["M3_web_min_signed_dist_mm"],
                        "web_med_mm": v["M3_web_median_signed_dist_mm"],
                        "pen_verts": v["M3_pen_penetrating_verts"],
                    }
                    for k, v in reports.items()
                },
            },
            "0 axis-hit frames, 0 penetrating-triangle frames (min_tri >= 0 mm vs exact rendered pen profile), 0 tri-tri intersections, web_min >= 0 mm",
        ),
        _check(
            "M3b_active_digit_non_floating_contact_all_frames",
            all_m3_contact_ok,
            {k: v["M3_active_digit_gap_mm"] for k, v in reports.items()},
            "active grasping digits median gap <= 1.2 mm and max <= 2.5 mm vs exact rendered pen profile across all 9 cases",
        ),
        _check(
            "M3c_active_digit_actual_surface_contact_and_nail_clearance",
            all_m3c_surface_ok,
            {
                k: {
                    "tri_surface_gap_mm": v["M3_active_digit_tri_surface_gap_mm"],
                    "exact_pen_mesh_gap_mm": v["M3_active_digit_exact_pen_mesh_gap_mm"],
                    "nail_min_gap_mm": v["M3_active_digit_nail_min_gap_mm"],
                }
                for k, v in reports.items()
            },
            "every active digit actual continuous tri-surface & exact 3D pen-mesh contact median <= 0.20 mm (p95 <= 0.25, max <= 0.30 mm) and active nails >= 1.5 mm clear (zero nail-grasp)",
        ),
        _check(
            "M4a_landmark_to_surface_consistency_all_frames",
            all_m4_ok,
            {k: v["M4_landmark_to_surface_mm"] for k, v in reports.items()},
            "median in [3.0, 12.0] mm, max <= 22.0 mm across all 9 cases",
        ),
        _check(
            "M4b_biomechanical_rom_smoothness_and_ik_all_frames",
            all_bio_ok,
            bio_reports,
            "0 ROM violations, bone drift < 0.1%, p99 < 600 deg/s, max_step < 25 deg, elev in [40,70] deg, IK <= 2.5 mm, 0 landmark paper pens",
        ),
    ]


def check_m5_and_m7_rendered_outputs(asset_path: Path) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    asset = load_hand_rest_asset(asset_path)
    v2_root = EXP_ROOT / "outputs" / "hand_v2"

    for run_name, expect_occ in (
        ("visible_ink_tripod_f120", False),
        ("temporal_lift_contact", False),
        ("left_handed_f154", True),
    ):
        rdir = v2_root / run_name
        scene = json.loads((rdir / "scene.json").read_text(encoding="utf-8"))
        ann = json.loads((rdir / "annotations.json").read_text(encoding="utf-8"))
        rendered_frames = scene["summary"]["rendered_frames"]
        cams_meta = ann["cameras"]

        unk_px = int(scene["summary"]["aov_unknown_pixels"])
        seen_cls = set()
        vis_hits = 0
        vis_tot = 0
        depth_errs = []
        occ_verified = 0
        dyn_ranges = []
        shadow_spans = []
        finite_ok = True

        for k in rendered_frames:
            fr = ann["frames"][k]
            for cm in cams_meta:
                ci = cm["cam_index"]
                cname = cm["name"]
                cgt = fr["cameras"][cname]
                sem = cv2.imread(str(rdir / "aov" / f"cam_{ci:02d}" / "seg_semantic" / f"frame_{k:04d}.png"), cv2.IMREAD_UNCHANGED)
                seen_cls.update(int(x) for x in np.unique(sem))

                if cgt["pen_tip_visible_render"]:
                    vis_tot += 1
                    if cgt.get("pen_tip_hit_within_2px"):
                        vis_hits += 1
                    if cgt.get("pen_tip_depth_error_mm") is not None:
                        depth_errs.append(float(cgt["pen_tip_depth_error_mm"]))
                else:
                    zr = cgt.get("pen_tip_rendered_depth_m")
                    ze = cgt.get("pen_tip_depth_m")
                    if zr is not None and ze is not None and (ze - zr) > 0.003:
                        occ_verified += 1

                if k == scene["summary"]["representative_frame"]:
                    still_p = rdir / "diagnostics" / f"still_cam_{ci:02d}_f{k:04d}.png"
                    img = cv2.imread(str(still_p), cv2.IMREAD_COLOR)
                    if img is None or not np.all(np.isfinite(img)):
                        finite_ok = False
                    else:
                        luma = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                        dyn_ranges.append(float(np.percentile(luma, 95) - np.percentile(luma, 5)))
                        pluma = luma[sem == 2]
                        if len(pluma) > 200:
                            shadow_spans.append(float(np.percentile(pluma, 90) - np.percentile(pluma, 10)))

        expected = {1, 2, 3, 4, 5, 6, 7}
        if expect_occ:
            expected.add(8)
        missing = sorted(expected - seen_cls)
        med_err = float(np.median(depth_errs)) if depth_errs else 999.0
        hit_pct = 100.0 * vis_hits / max(vis_tot, 1)
        lint_clean = "CLEAN" in scene["summary"]["bloodshot_lint"]

        checks.append(
            _check(
                f"M5_aov_parity_{run_name}",
                (unk_px == 0)
                and (len(missing) == 0)
                and (vis_tot > 0)
                and (hit_pct >= 90.0)
                and (med_err <= 2.5)
                and ((occ_verified > 0) if expect_occ else True),
                {
                    "unknown_pixels": unk_px,
                    "seen_classes": sorted(seen_cls),
                    "missing_classes": missing,
                    "visible_cam_frames": vis_tot,
                    "tip_hit_within_2px_pct": round(hit_pct, 2),
                    "median_tip_depth_err_mm": round(med_err, 4),
                    "verified_occluded_cam_frames": occ_verified,
                },
                "0 unknown px, all classes incl hand(6)&forearm(7), >=90% tip hit, med err <= 2.5mm",
            )
        )
        checks.append(
            _check(
                f"M7_photometric_and_lint_{run_name}",
                lint_clean and finite_ok and bool(dyn_ranges) and min(dyn_ranges) >= 0.15 and bool(shadow_spans) and max(shadow_spans) >= 0.04,
                {
                    "lint": scene["summary"]["bloodshot_lint"],
                    "min_p95_p05_luma": round(min(dyn_ranges), 4) if dyn_ranges else 0.0,
                    "max_paper_shadow_span": round(max(shadow_spans), 4) if shadow_spans else 0.0,
                },
                "CLEAN lint, finite px, p95-p05 >= 0.15, paper shadow >= 0.04",
            )
        )

    # Exact pixel-center Python hand_mesh.py vs Bloodshot CPU pinhole depth EXR ray-cast parity check!
    # Verified against Bloodshot `guide.c:114` (`axis_ray(l, px+0.5, py+0.5, W, H)`) and `cameras.py:124`
    # (`cx=(W-1)/2, cy=(H-1)/2`): `cam.unproject_pixel(px, py, 1.0)` is the EXACT integer-centered pixel ray
    # (no +0.5 shift!). Compare shift=0.0 vs shifted +0.5 to prove zero half-pixel bias.
    cfg = SceneConfig.from_json(EXP_ROOT / "configs" / "visible_ink_tripod.json")
    cfg.writer.hand_mode = "skinned_v2"
    traj = generate_trajectory(cfg, EXP_ROOT / "assets")
    rig = solve_hand_rig(cfg, traj)
    cams = build_camera_rig(cfg)
    fr = rig.frames[120]
    mesh = deform_hand_mesh(
        asset=asset,
        landmarks_22=fr.landmarks.astype(np.float32).astype(np.float64),
        palm_right=fr.palm_right.astype(np.float32).astype(np.float64),
        palm_normal=fr.palm_normal.astype(np.float32).astype(np.float64),
        pen_tip=fr.pen_tip.astype(np.float32).astype(np.float64),
        pen_axis=fr.pen_axis.astype(np.float32).astype(np.float64),
        pen_radius_m=cfg.pen.pen_radius_mm * 1e-3,
        pen_length_m=cfg.pen.pen_length_mm * 1e-3,
        hand_length_m=cfg.writer.hand_length_mm * 1e-3,
        hand_breadth_m=cfg.writer.hand_breadth_mm * 1e-3,
        left_handed=False,
    )
    tris_all = np.vstack([mesh.tris_forearm, mesh.tris_hand, mesh.tris_nails])
    v0 = mesh.positions[tris_all[:, 0]]
    e1 = mesh.positions[tris_all[:, 1]] - v0
    e2 = mesh.positions[tris_all[:, 2]] - v0

    rdir = v2_root / "visible_ink_tripod_f120"
    ray_errs_exact: List[float] = []
    ray_signed_exact: List[float] = []
    ray_errs_halfpx: List[float] = []
    rng = np.random.default_rng(42)
    for ci in (0, 1, 2):
        cam = cams[ci]
        sem = cv2.imread(str(rdir / "aov" / f"cam_{ci:02d}" / "seg_semantic" / "frame_0120.png"), cv2.IMREAD_UNCHANGED)
        dep = np.load(str(rdir / "aov" / f"cam_{ci:02d}" / "depth" / "frame_0120.npy"))
        ys, xs = np.where(sem == 6)
        pick = rng.choice(len(ys), size=min(100, len(ys)), replace=False)
        for idx in pick:
            py, px = int(ys[idx]), int(xs[idx])
            z_bs = float(dep[py, px])
            if not np.isfinite(z_bs):
                continue
            # Exact pixel center (px, py) with cx=(W-1)/2, cy=(H-1)/2
            p0 = cam.unproject_pixel(float(px), float(py), 1.0)
            d0 = p0 - cam.eye
            d0 /= np.linalg.norm(d0)
            z0 = _ray_mesh_min_z(cam.eye, cam.forward, d0, v0, e1, e2)
            if z0 is not None:
                ray_errs_exact.append(abs(z0 - z_bs) * 1e3)
                ray_signed_exact.append((z0 - z_bs) * 1e3)
            # Diagnostic comparison with erroneously shifted (px+0.5, py+0.5)
            p5 = cam.unproject_pixel(px + 0.5, py + 0.5, 1.0)
            d5 = p5 - cam.eye
            d5 /= np.linalg.norm(d5)
            z5 = _ray_mesh_min_z(cam.eye, cam.forward, d5, v0, e1, e2)
            if z5 is not None:
                ray_errs_halfpx.append(abs(z5 - z_bs) * 1e3)

    med_exact = float(np.median(ray_errs_exact)) if ray_errs_exact else 999.0
    p95_exact = float(np.percentile(ray_errs_exact, 95)) if ray_errs_exact else 999.0
    signed_med = float(np.median(ray_signed_exact)) if ray_signed_exact else 999.0
    med_half = float(np.median(ray_errs_halfpx)) if ray_errs_halfpx else 999.0
    checks.append(
        _check(
            "M5_python_vs_bloodshot_surface_depth_parity",
            len(ray_errs_exact) >= 250 and med_exact < 0.25 and med_exact < med_half,
            {
                "rays_matched": len(ray_errs_exact),
                "exact_center_median_abs_diff_mm": round(med_exact, 5),
                "exact_center_p95_abs_diff_mm": round(p95_exact, 5),
                "exact_center_signed_median_mm": round(signed_med, 5),
                "half_px_shifted_median_abs_diff_mm": round(med_half, 5),
                "note": "Bloodshot writes depth EXR as IEEE-754 float16 (half-ULP ~0.122 mm at z~0.35m; expected median rounding ~0.061 mm)",
            },
            "exact pixel-center (px,py) median |dZ| < 0.25 mm (at float16 EXR floor) and strictly better than shifted (px+0.5,py+0.5)",
        )
    )
    return checks


def check_m6_determinism_and_m8_legacy() -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="hw_v2_val_") as tmp_s:
        tmp = Path(tmp_s)
        cfg = SceneConfig.from_json(EXP_ROOT / "configs" / "visible_ink_tripod.json")
        cfg.text = "Hi"
        cfg.seed = 777
        cfg.writer.hand_mode = "skinned_v2"
        cfg.render.beauty_spp = 16
        cfg.cameras = [cfg.cameras[1]]

        m1 = run_generation_pipeline(cfg, EXP_ROOT, tmp / "v2_run1", render_videos=True, selected_frames=[25])
        m2 = run_generation_pipeline(cfg, EXP_ROOT, tmp / "v2_run2", render_videos=True, selected_frames=[25])

        matches = {k: (m1["hashes_sha256"][k] == m2["hashes_sha256"][k]) for k in m1["hashes_sha256"]}
        checks.append(
            _check(
                "M6_bit_exact_sha256_determinism_skinned_v2",
                all(matches.values()),
                {"matched_artifacts": matches},
                "100% identical SHA-256 across 2 independent skinned_v2 runs (GPU wgpu + CPU AOV)",
            )
        )

        # M8: Verify legacy articulated_v1 path still works cleanly, matches baseline v1 rig bit-for-bit, & baseline untouched
        cfg_v1 = SceneConfig.from_json(EXP_ROOT / "configs" / "visible_ink_tripod.json")
        cfg_v1.text = "Hi"
        cfg_v1.seed = 777
        cfg_v1.writer.hand_mode = "articulated_v1"
        cfg_v1.render.beauty_spp = 8
        cfg_v1.cameras = [cfg_v1.cameras[0]]
        mv1 = run_generation_pipeline(cfg_v1, EXP_ROOT, tmp / "v1_legacy", render_videos=True, selected_frames=[25])

        # Verify articulated_v1 rig landmarks on visible_ink_tripod f120 are bit-exact with committed baseline!
        cfg_b = SceneConfig.from_json(EXP_ROOT / "configs" / "visible_ink_tripod.json")
        rig_b = solve_hand_rig(cfg_b, generate_trajectory(cfg_b, EXP_ROOT / "assets"))
        base_ann = json.loads((EXP_ROOT / "outputs" / "visible_ink_tripod" / "annotations.json").read_text(encoding="utf-8"))
        base_lms = np.asarray(base_ann["frames"][120]["hand_pose_world"]["landmarks_21_m"], dtype=np.float64)
        cur_lms = np.round(rig_b.frames[120].landmarks[:21].astype(np.float32).astype(np.float64), 6)
        v1_max_lm_diff_mm = float(np.max(np.abs(base_lms - cur_lms))) * 1e3

        baseline_files = [
            EXP_ROOT / "outputs" / "visible_ink_tripod" / "document.png",
            EXP_ROOT / "outputs" / "inkless_quadrupod" / "document.png",
            EXP_ROOT / "outputs" / "occluded_lateral" / "document.png",
            EXP_ROOT / "outputs" / "visible_ink_tripod" / "diagnostics" / "still_cam_00_f0120.png",
            EXP_ROOT / "outputs" / "visible_ink_tripod" / "diagnostics" / "overview_sheet.png",
        ]
        baseline_intact = all(p.is_file() for p in baseline_files)
        v1_ok = (
            mv1["summary"]["hand_mode"] == "articulated_v1"
            and mv1["draw_order_manifest"]["ink_start_index"] == 54
            and "CLEAN" in mv1["summary"]["bloodshot_lint"]
            and mv1["summary"]["aov_unknown_pixels"] == 0
            and v1_max_lm_diff_mm == 0.0
        )
        checks.append(
            _check(
                "M8_legacy_v1_preserved_and_baseline_intact",
                v1_ok and baseline_intact,
                {
                    "v1_lint": mv1["summary"]["bloodshot_lint"],
                    "v1_ink_start_index": mv1["draw_order_manifest"]["ink_start_index"],
                    "v1_aov_unknown_px": mv1["summary"]["aov_unknown_pixels"],
                    "v1_vs_baseline_f120_max_lm_diff_mm": v1_max_lm_diff_mm,
                    "baseline_files_intact": baseline_intact,
                },
                "legacy articulated_v1 bit-identical to baseline, 54-draw manifest, CLEAN lint, all baseline outputs intact",
            )
        )
    return checks


def main() -> int:
    asset_path = EXP_ROOT / "assets" / "hand" / "mh_hand_v2.bin"
    all_checks: List[Dict[str, Any]] = []

    print("Running M1-M4: All-frame posed seams, paper, negative control, triangle-level pen/web, contact & ROM across 6 combos + 3 benchmarks ...")
    all_checks.extend(check_m1_to_m4_all_grasps_and_benchmarks(asset_path))

    print("Running M5 & M7: AOV semantic/depth parity, exact pixel-center Python-vs-Bloodshot ray-cast parity, and photometrics ...")
    all_checks.extend(check_m5_and_m7_rendered_outputs(asset_path))

    print("Running M6 & M8: Bit-exact skinned_v2 determinism replay and legacy articulated_v1 bit-exact preservation ...")
    all_checks.extend(check_m6_determinism_and_m8_legacy())

    n_pass = sum(1 for c in all_checks if c["passed"])
    overall = n_pass == len(all_checks)
    for c in all_checks:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"  [{mark}] {c['check']}")

    out_json = EXP_ROOT / "outputs" / "hand_v2" / "validation_hand_v2.json"
    out_json.write_text(
        json.dumps(
            {
                "overall_passed": overall,
                "passed": n_pass,
                "total": len(all_checks),
                "checks": all_checks,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nHand v2 Validation: {'PASS' if overall else 'FAIL'} ({n_pass}/{len(all_checks)}) -> {out_json}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
