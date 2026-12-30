# Building and testing Ductus

Run commands from the checkout root with the Python environment activated.
The [Python quick start](../README.md#try-it-without-a-gpu) does not need a
compiler, GPU or Bloodshot checkout.

## Native renderer

Ductus is a Bloodshot film, not a plugin for a prebuilt video player.
The Python process creates a binary scene timeline. One compiled film reads
that timeline for every camera. Changing text or a scene JSON does not
require a rebuild.

1. Follow the [Linux headless requirements for this exact engine revision](https://github.com/anomalyco/bloodshot/blob/2d430d99d0ce8c589e4a0974941e642e71423b85/docs/setup.md#linux-headless).
   The upstream x86-64 compiler requires x86-64-v3 and glibc 2.27+.
   Install the Vulkan driver, C toolchain, FFmpeg libraries, shader compiler,
   fonts and native development packages listed there. Ductus does not install
   system packages.
2. Unpack [wgpu-native v29.0.1.1](https://github.com/gfx-rs/wgpu-native/releases/tag/v29.0.1.1)
   into `~/.local/opt/wgpu-29`, or export `WGPU_HOME` pointing to the
   directory containing both `include/webgpu/webgpu.h` and `lib/`.
   If necessary, set `BLOOD_CC` to a Clang-compatible compiler with C23
   `#embed` support.
3. Run `bash scripts/build_renderer.sh --setup`. This fetches
   [Bloodshot at 2d430d9](https://github.com/anomalyco/bloodshot/tree/2d430d99d0ce8c589e4a0974941e642e71423b85)
   into `third_party/bloodshot`, runs its setup for the Blood 0.0.23
   toolchain and packages, copies the Ductus film into the engine's studies
   directory and builds `third_party/bloodshot/target/handwriting_studio`.
   Use a dedicated checkout; the script refuses a different HEAD.
4. After editing [the film](../src/bloodshot/handwriting_studio.blood),
   run `bash scripts/build_renderer.sh` without the setup flag.
   Edit the version in Ductus, not the copy inside Bloodshot.

The preprocessed hand mesh, textures, HDRI and stroke fonts are already
included. You do not need MakeHuman or a separate asset download to run a scene.
The asset preparation script is for maintainers; it writes into the asset tree.

## Running a small render

```bash
python scripts/generate.py --config configs/ductus.json --frames 48,57,80 \
  --spp 8 --out outputs/sample
```

Frame lists are zero-based. A range such as `48:60:3` is inclusive. This
mode keeps the entire simulation timeline but only renders selected frames
as PNGs and corresponding maps. It does not write MP4s. The renderer uses
wgpu for the default color pass and CPU tracing for single-sample, pinhole
depth and IDs. Use an OpenCV build with OpenEXR support; the pipeline enables
the OpenCV EXR codec before importing it. Keep enough temporary disk space
for intermediate EXRs and set `TMPDIR` if needed.

For reproducible runs use the same seed, config, assets, software versions,
device and driver. Start in a clean shell without `HW_*` or `BLOODSHOT_*`
render overrides. GPU pixels and encoded video bytes are not guaranteed
to match across different stacks. Scene manifests include wall times and
platform metadata, so compare the individual artifact hashes instead.

### Optional film presets

The film also reads `HW_EXTENDED_STYLE=1` for an extended ballpoint and oak
desk, `HW_DESK_STYLE=1` for notebook materials, or `HW_DESK_STYLE=2` for
a formal desk and long sleeve. Choose one preset at a time. Use ruled
paper for the notebook. `HW_CLIP_ANGLE_DEG` rotates the clip where present.
These are renderer overrides, not simulation parameters: they can change
surface geometry without changing the solved motion. Record overrides
separately; the JSON configuration does not capture them. Leave them unset
for the tests below.

## Tests

The quick checks require only the Python dependencies. They exercise repeat
generation, wet/dry motion parity, camera projections, timing and error paths.

```bash
python -m unittest discover -s tests -v
```

The two rendering suites consume generated fixtures. Use a fresh checkout
with the renderer built and several GiB of free space. Generate these three
full clips first; do not put other scenes at the top level of `outputs/`
when running the system validator.

```bash
for name in visible_ink_tripod inkless_quadrupod occluded_lateral; do
  python scripts/generate.py --config "configs/$name.json" --out "outputs/$name"
done
python tests/validate_system.py
```

Then generate the continuous-hand fixtures and run the second suite:

```bash
python scripts/generate.py --config configs/visible_ink_tripod.json \
  --hand-mode skinned_v2 --frames 120 --out outputs/hand_v2/visible_ink_tripod_f120
python scripts/generate.py --config configs/visible_ink_tripod.json \
  --hand-mode skinned_v2 --frames 120,124,128,131,135,138 --out outputs/hand_v2/temporal_lift_contact
python scripts/generate.py --config configs/occluded_lateral.json \
  --hand-mode skinned_v2 --frames 154 --out outputs/hand_v2/left_handed_f154
python tests/validate_hand_v2.py
```

Reports: `outputs/validation_report.json` and
`outputs/hand_v2/validation_hand_v2.json`. The suites test specific poses and
scenes, including repeat renders. Some mesh intersection checks sample every
fifth frame. These tests do not certify every frame of an arbitrary scene.
