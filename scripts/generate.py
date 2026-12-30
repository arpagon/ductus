#!/usr/bin/env python3
"""Reproducible CLI for generating multicamera synthetic human handwriting datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))

from handwriting_synth.config import SceneConfig
from handwriting_synth.pipeline import run_generation_pipeline


def _parse_frames_spec(spec: Optional[str]) -> Optional[List[int]]:
    if spec is None:
        return None
    out: List[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            parts = [int(x) for x in tok.split(":")]
            if len(parts) == 2:
                out.extend(range(parts[0], parts[1] + 1))
            elif len(parts) == 3:
                out.extend(range(parts[0], parts[1] + 1, parts[2]))
            else:
                raise ValueError(f"Invalid --frames range token: {tok}")
        else:
            out.append(int(tok))
    return sorted(set(out))


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic multicamera human handwriting videos and GT.")
    parser.add_argument("--config", type=Path, default=None, help="Path to JSON scenario config file.")
    parser.add_argument("--text", type=str, default=None, help="Override text to be handwritten.")
    parser.add_argument("--seed", type=int, default=None, help="Override deterministic RNG seed.")
    parser.add_argument("--ink-visible", type=str, choices=("true", "false"), default=None, help="Override ink visibility.")
    parser.add_argument(
        "--hand-mode",
        type=str,
        choices=("articulated_v1", "skinned_v2"),
        default=None,
        help="Hand geometry mode (default preserves config: articulated_v1; opt-in continuous CC0 DQS: skinned_v2).",
    )
    parser.add_argument(
        "--handedness",
        type=str,
        choices=("right", "left"),
        default=None,
        help="Override writer handedness.",
    )
    parser.add_argument(
        "--grip",
        type=str,
        choices=("dynamic_tripod", "lateral_tripod", "dynamic_quadrupod"),
        default=None,
        help="Override pen grasp style.",
    )
    parser.add_argument(
        "--hdri",
        type=str,
        choices=("true", "false"),
        default=None,
        help="Override studio HDRI illumination (default: true for skinned_v2, false for articulated_v1).",
    )
    parser.add_argument("--spp", type=int, default=None, help="Override beauty samples per pixel.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--frames",
        type=str,
        default=None,
        help="Optional lightweight frame subset (e.g. '120' or '108,112,116,120' or '110:120:2') rendering stills + AOVs only.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory for generated dataset.")
    modes.add_argument("--no-render", action="store_true", help="Skip Bloodshot rendering (simulation + document only).")
    parser.add_argument("--keep-raw-exr", action="store_true", help="Keep representative raw EXR files for inspection.")
    args = parser.parse_args()

    cfg = SceneConfig.from_json(args.config) if args.config else SceneConfig()
    if args.text is not None:
        cfg.text = args.text
    if args.seed is not None:
        cfg.seed = args.seed
    if args.ink_visible is not None:
        cfg.pen.ink_visible = args.ink_visible == "true"
    if args.hand_mode is not None:
        cfg.writer.hand_mode = args.hand_mode
    if args.handedness is not None:
        cfg.writer.handedness = args.handedness
    if args.grip is not None:
        cfg.writer.grip = args.grip
    if args.hdri is not None:
        cfg.render.use_hdri = args.hdri == "true"
    if args.spp is not None:
        cfg.render.beauty_spp = args.spp
    cfg.ensure_default_cameras()

    selected_frames = _parse_frames_spec(args.frames)
    manifest = run_generation_pipeline(
        cfg=cfg,
        experiment_root=EXP_ROOT,
        out_dir=args.out.resolve(),
        render_videos=not args.no_render,
        keep_raw_exr=args.keep_raw_exr,
        selected_frames=selected_frames,
    )
    print(json.dumps(manifest["summary"], indent=2))
    print(json.dumps(manifest["timings"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
