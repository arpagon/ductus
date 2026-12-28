#!/usr/bin/env python3
"""Reproducible CLI for generating multicamera synthetic human handwriting datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))

from handwriting_synth.config import SceneConfig
from handwriting_synth.pipeline import run_generation_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic multicamera human handwriting videos and GT.")
    parser.add_argument("--config", type=Path, default=None, help="Path to JSON scenario config file.")
    parser.add_argument("--text", type=str, default=None, help="Override text to be handwritten.")
    parser.add_argument("--seed", type=int, default=None, help="Override deterministic RNG seed.")
    parser.add_argument("--ink-visible", type=str, choices=("true", "false"), default=None, help="Override ink visibility.")
    parser.add_argument("--spp", type=int, default=None, help="Override beauty samples per pixel.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for generated dataset.")
    parser.add_argument("--no-render", action="store_true", help="Skip Bloodshot rendering (simulation + document only).")
    parser.add_argument("--keep-raw-exr", action="store_true", help="Keep representative raw EXR files for inspection.")
    args = parser.parse_args()

    cfg = SceneConfig.from_json(args.config) if args.config else SceneConfig()
    if args.text is not None:
        cfg.text = args.text
    if args.seed is not None:
        cfg.seed = args.seed
    if args.ink_visible is not None:
        cfg.pen.ink_visible = args.ink_visible == "true"
    if args.spp is not None:
        cfg.render.beauty_spp = args.spp
    cfg.ensure_default_cameras()

    manifest = run_generation_pipeline(
        cfg=cfg,
        experiment_root=EXP_ROOT,
        out_dir=args.out.resolve(),
        render_videos=not args.no_render,
        keep_raw_exr=args.keep_raw_exr,
    )
    print(json.dumps(manifest["summary"], indent=2))
    print(json.dumps(manifest["timings"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
