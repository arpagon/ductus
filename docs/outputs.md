# Reading a Ductus scene

All cameras observe the same simulation timeline. Join videos, arrays
and annotations by **zero-based frame index**, not by file creation time.
For example, `cam_01` is the second camera in the configuration. Its name
is the key in each frame’s `cameras` object.

## Files

| Output relative to `--out` | Contents |
| --- | --- |
| `scene.json` | Effective configuration, camera matrices, render summary, selected SHA-256 hashes, timings and host metadata |
| `annotations.json` | Text, stroke records, contact, hand and pen poses, camera projections and visibility diagnostics |
| `document.png`, `document.svg` | Final orthographic document, not a camera frame |
| `bloodshot_input/timeline.bin` | Little-endian input to the renderer, with camera and occluder tables, poses and ink segments |
| `videos/cam_01.mp4` | Color video for a full run only |
| `aov/cam_01/depth/frame_0057.npy` | Float32 camera-axis depth in meters; invalid background is NaN |
| `aov/cam_01/seg_semantic/frame_0057.png` | Single-channel uint8 semantic IDs |
| `aov/cam_01/seg_instance/frame_0057.png` | Single-channel uint16 renderer draw IDs; 65535 is the background or unresolved sentinel |
| `diagnostics/` | Selected color stills and a representative overview with projections, false-color masks and depth |

An AOV is an auxiliary render output. The last three map types and diagnostics
exist only when rendering. `--keep-raw-exr` also saves the representative
frame's raw ID and depth EXRs per camera. In `--frames` mode, use
`scene.json → summary.rendered_frames` to find which frames have maps.
The annotation timeline still spans the whole motion.

```python
import json
from pathlib import Path

import cv2
import numpy as np

root = Path("outputs/demo")
ann = json.loads((root / "annotations.json").read_text())
k, i = 57, 1
camera = ann["cameras"][i]
frame = ann["frames"][k]
view = frame["cameras"][camera["name"]]
aov = root / "aov" / f"cam_{i:02d}"
depth = np.load(aov / "depth" / f"frame_{k:04d}.npy")
labels = cv2.imread(str(aov / "seg_semantic" / f"frame_{k:04d}.png"), cv2.IMREAD_UNCHANGED)
print(frame["t_sec"], frame["pen_contact"], view["pen_tip_2d_px"])
print("Ink samples:", np.count_nonzero(labels == 3), "Depth shape:", depth.shape)
```

Use `cv2.IMREAD_UNCHANGED` for instance PNGs as well: the default color
reader discards precision. The semantic IDs are:

| ID | Class | ID | Class | ID | Class |
| --- | --- | --- | --- | --- | --- |
| 0 | Background | 3 | Ink | 6 | Hand |
| 1 | Desk | 4 | Pen barrel | 7 | Forearm |
| 2 | Paper | 5 | Pen tip | 8 | Occluder |

Use `draw_order_manifest` to interpret draw IDs. The ranges depend on the
hand mode and occluders. Progressive ink can emit several overlapping pieces;
a draw ID identifies the renderer's chosen surface, not a persistent stroke
ID. The decoder also accepts near matches for half-precision ID colors.
Do not treat individual ink draw IDs as unique physical ownership labels.

## Coordinates and timing

- World coordinates are right-handed, in meters. The paper is at Y = 0,
  +Y is up, +X runs left to right and +Z goes down the page.
- Cameras use OpenCV pixel centers, with principal point
  `((width - 1) / 2, (height - 1) / 2)`. Project a homogeneous world point
  with `P_opencv` and divide the first two components by the third.
  The third component is planar camera depth, not Euclidean range.
- `coordinate_system.landmark_names_21` gives the order of the wrist and
  finger landmarks. The proximal forearm point is stored separately.
- Frame `k` samples the motion at `k / fps`. JSON coordinates and times
  are rounded. The motion duration may differ slightly from the video
  duration (`num_frames / fps`). See [the binary layout](../src/handwriting_synth/exporter.py)
  for full frame records. Stroke point lists in JSON are subsampled.

## Ground truth versus visibility

The pose, pressure and contact fields describe the **simulation**. Pressure
is a control value, not a force measurement. Projections exist even behind
an occluder. Check the in-frame flags before indexing an image.

`pen_tip_occluded_analytic` uses approximate hand and occluder geometry.
`pen_tip_visible_render` checks the local mask and depth near the projected
point and can accept a depth match on paper or ink. `pen_tip_hit_within_2px`
records the presence of a nib-class sample in a 5×5 neighborhood. None of
these establishes that the precise apex is visible in the color video.
AOVs use a sharp pinhole camera with a single sample that can be offset
within a pixel; color frames can include depth of field and motion blur.

**Inkless does not mean redacted.** The dry video omits visible ink, but
the JSON still contains the input text, the binary timeline contains the
motion, and the SVG retains hidden stroke paths. Do not share these files
as blind inputs. Inspect any text and metadata before sharing a dataset.
