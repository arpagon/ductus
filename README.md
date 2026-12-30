# Ductus

**A physically based 3D handwriting simulator built with Python and [Bloodshot](https://github.com/anomalyco/bloodshot).**

Give Ductus a line of text. It plans the strokes, moves a 3D hand and pen, and
renders the same action from synchronized cameras. Each frame comes with the
pen pose, contact state, 21 hand landmarks, camera projections, depth and masks.

![A simulated hand writes Ductus, seen from three cameras with landmark projections, semantic segmentation and depth below.](docs/ductus.webp)

*One motion, three views. The bottom row shows projected landmarks and pen tip
for the overhead view, semantic labels for the oblique view, and depth for the
low camera. Generated with [this scene](configs/ductus.json).*

## Try it without a GPU

Python 3.11+ is recommended. You can generate the document, motion timeline
and camera annotations without installing Bloodshot.

```bash
git clone https://github.com/arpagon/ductus.git
cd ductus
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/generate.py --config configs/ductus.json --no-render --out outputs/plan
```

Open `outputs/plan/document.svg` to inspect the writing or
`outputs/plan/annotations.json` to inspect the motion. In this mode there
are no videos, depth maps or masks, and render visibility is unset.

## Render a video

The tested rendering path is **Linux x86-64 with Vulkan**. First install the
[pinned Bloodshot prerequisites](https://github.com/anomalyco/bloodshot/blob/2d430d99d0ce8c589e4a0974941e642e71423b85/docs/setup.md#linux-headless),
including Clang with C23 `#embed`, FFmpeg 8+ with development headers,
`glslc` and wgpu-native 29.0.1.1. See [build notes](docs/rendering.md)
before setting up the toolchain.

```bash
# Downloads the pinned engine and Blood toolchain, then compiles the film.
bash scripts/build_renderer.sh --setup

# Preview one frame from each camera before spending time on a whole clip.
python scripts/generate.py --config configs/ductus.json --frames 57 --out outputs/still

# Write three MP4s plus per-frame depth and segmentation.
python scripts/generate.py --config configs/ductus.json --out outputs/demo
```

Inspect `outputs/still/diagnostics/overview_sheet.png` or play
`outputs/demo/videos/cam_00.mp4`. The example renders 92 frames at 30 fps
per camera and takes about 254 MiB including annotations and maps. Use a
fresh output directory for each run.

## Change the writing

```bash
# Same motion and cameras, no ink deposited.
python scripts/generate.py --config configs/ductus.json --ink-visible false --out outputs/dry

# Try a different text and a left-handed writer.
python scripts/generate.py --config configs/ductus.json --text "Hello" --handedness left \
  --seed 17 --no-render --out outputs/left

python scripts/generate.py --help
```

- **Style:** six SVG stroke fonts, slant, spacing, baseline drift, speed,
  pauses, lifts and seeded variation. Start with short Latin-script text.
- **Hand:** left or right, hand dimensions, dynamic or lateral tripod, or
  dynamic quadrupod. The demo uses the continuous `skinned_v2` mesh.
  `articulated_v1` is the simpler default when no hand mode is specified.
- **Scene:** ballpoint, fountain pen or pencil; blank, ruled or grid paper;
  cameras with configurable optics; box and cylinder occluders.
- **Examples:** [visible ink](configs/visible_ink_tripod.json),
  [inkless quadrupod](configs/inkless_quadrupod.json) and
  [left-handed with occlusion](configs/occluded_lateral.json).
  See [configuration fields and defaults](src/handwriting_synth/config.py).

## What the labels mean

The simulator knows where the virtual pen and hand are, even when the camera
cannot see them. A projected landmark is not a detection. The tip visibility
fields use local depth and mask heuristics; they do not prove direct sight
of the physical apex. The procedural grip can also produce intersections,
floating fingers or abrupt pose changes. Ductus does not recover handwriting
from real footage.

[Output formats and conventions](docs/outputs.md) ·
[Build and validation](docs/rendering.md) ·
[Renderer source](src/bloodshot/handwriting_studio.blood)

## License

Original code: [MIT](LICENSE). The hand, HDRI, fonts and renderer retain
their own terms. See [third-party notices](THIRD_PARTY_NOTICES.md).
