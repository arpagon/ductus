"""Typed configuration dataclasses for synthetic handwriting scene generation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass
class StyleConfig:
    font: str = "EMSCasualHand"  # EMSCasualHand | EMSReadability | EMSAllure | EMSDelight | HersheyScript1 | HersheySans1
    x_height_mm: float = 5.5
    slant_deg: float = 10.0
    letter_spacing_scale: float = 1.05
    word_spacing_scale: float = 1.0
    line_spacing_mm: float = 14.0
    baseline_drift_mm: float = 0.35
    size_jitter: float = 0.055
    slant_jitter_deg: float = 2.2
    motor_jitter_mm: float = 0.045
    cursive_connect: bool = False
    writing_speed_mm_s: float = 65.0
    curvature_beta: float = 0.3333
    curvature_r0_mm: float = 12.0  # Straight-line cutoff R_max = 12 mm (kappa_0 = 83 m^-1)
    stroke_pause_ms: float = 35.0
    word_pause_ms: float = 140.0
    lift_height_mm: float = 6.0
    approach_s: float = 0.25
    retract_s: float = 0.25


@dataclass
class WriterConfig:
    handedness: str = "right"  # "right" | "left"
    grip: str = "dynamic_tripod"  # "dynamic_tripod" | "lateral_tripod" | "dynamic_quadrupod"
    hand_mode: str = "articulated_v1"  # "articulated_v1" (legacy) | "skinned_v2" (continuous CC0 DQS)
    hand_length_mm: float = 186.0  # ANSUR II unisex median
    hand_breadth_mm: float = 83.0
    pen_elevation_deg: float = 55.0
    pen_azimuth_deg: float = -38.0  # Right-handed default (mirrored for left)
    skin_rgb_srgb: Tuple[float, float, float] = (0.76, 0.56, 0.44)
    sleeve_rgb_srgb: Tuple[float, float, float] = (0.16, 0.22, 0.32)
    pressure_mean: float = 0.65


@dataclass
class PenConfig:
    pen_type: str = "ballpoint"  # "ballpoint" | "fountain" | "pencil"
    ink_visible: bool = True
    ink_rgb_srgb: Tuple[float, float, float] = (0.07, 0.16, 0.48)
    barrel_rgb_srgb: Tuple[float, float, float] = (0.12, 0.20, 0.42)
    base_stroke_width_mm: float = 0.52
    pen_length_mm: float = 142.0
    pen_radius_mm: float = 4.4


@dataclass
class PaperConfig:
    width_m: float = 0.210
    depth_m: float = 0.148
    style: str = "ruled"  # "blank" | "ruled" | "grid"
    margin_left_m: float = 0.025
    margin_top_m: float = 0.032
    paper_rgb_srgb: Tuple[float, float, float] = (0.95, 0.94, 0.90)
    desk_rgb_srgb: Tuple[float, float, float] = (0.34, 0.23, 0.15)


@dataclass
class OccluderConfig:
    name: str
    kind: str = "box"  # "box" | "cylinder"
    center: Tuple[float, float, float] = (0.0, 0.02, 0.0)
    size: Tuple[float, float, float] = (0.04, 0.04, 0.04)  # full extents for box; (diam, height, diam) for cylinder
    yaw_deg: float = 0.0
    rgb_srgb: Tuple[float, float, float] = (0.28, 0.30, 0.34)
    roughness: float = 0.45
    metallic: float = 0.0


@dataclass
class CameraConfig:
    name: str
    eye: Tuple[float, float, float]
    target: Tuple[float, float, float]
    fov_y_deg: float = 34.0
    roll_deg: float = 0.0
    sensor_height_m: float = 0.024
    f_stop: float = 8.0
    focus_distance_m: Optional[float] = None  # Defaults to distance(eye, target)
    exposure: float = 1.10


@dataclass
class RenderConfig:
    width_px: int = 800
    height_px: int = 450
    fps: int = 30
    beauty_spp: int = 24
    beauty_bounces: int = 4
    beauty_denoise: int = 3
    aov_trace_backend: str = "cpu"  # Sharp pinhole pass; a single sample can be offset from pixel center.
    beauty_trace_backend: str = "wgpu"  # Vulkan on Linux
    shutter_deg: float = 120.0
    aov_stride: int = 1  # 1 = every frame
    use_hdri: Optional[bool] = None  # None -> True for skinned_v2, False for articulated_v1


@dataclass
class SceneConfig:
    scenario_name: str = "visible_ink_tripod"
    text: str = "Hello world\n2026"
    seed: int = 42
    style: StyleConfig = field(default_factory=StyleConfig)
    writer: WriterConfig = field(default_factory=WriterConfig)
    pen: PenConfig = field(default_factory=PenConfig)
    paper: PaperConfig = field(default_factory=PaperConfig)
    occluders: List[OccluderConfig] = field(default_factory=list)
    cameras: List[CameraConfig] = field(default_factory=list)
    render: RenderConfig = field(default_factory=RenderConfig)

    def ensure_default_cameras(self) -> None:
        if self.cameras:
            return
        self.cameras = [
            CameraConfig(
                name="cam_00_overhead",
                eye=(-0.015, 0.34, 0.055),
                target=(0.005, 0.0, 0.005),
                fov_y_deg=34.0,
                f_stop=8.0,
            ),
            CameraConfig(
                name="cam_01_oblique_left",
                eye=(-0.18, 0.20, 0.17),
                target=(0.005, 0.008, 0.005),
                fov_y_deg=32.0,
                f_stop=7.1,
            ),
            CameraConfig(
                name="cam_02_front_right",
                eye=(0.16, 0.22, -0.18),
                target=(0.005, 0.008, 0.005),
                fov_y_deg=32.0,
                f_stop=7.1,
            ),
        ]

    def validate(self) -> None:
        """Reject settings that break timing, labels or the current Bloodshot film."""
        if not self.text.strip():
            raise ValueError("text must contain at least one non-space character")
        if self.style.line_spacing_mm <= 0 or self.style.writing_speed_mm_s <= 0:
            raise ValueError("Line spacing and writing speed must be positive")
        if len({camera.name for camera in self.cameras}) != len(self.cameras):
            raise ValueError("Camera names must be unique: they key the frame annotations")
        r = self.render
        if not isinstance(r.fps, int) or r.fps < 1:
            raise ValueError("fps must be a positive integer")
        if any(not isinstance(n, int) or n < 64 or n % 2 for n in (r.width_px, r.height_px)):
            raise ValueError("Render dimensions must be even integers of at least 64 pixels")
        if r.shutter_deg != 120.0 or r.aov_stride != 1:
            raise ValueError("This film supports a 120-degree beauty shutter and aov_stride=1")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "SceneConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = cls(
            scenario_name=raw.get("scenario_name", "custom"),
            text=raw["text"],
            seed=int(raw.get("seed", 42)),
            style=StyleConfig(**raw.get("style", {})),
            writer=WriterConfig(**raw.get("writer", {})),
            pen=PenConfig(**raw.get("pen", {})),
            paper=PaperConfig(**raw.get("paper", {})),
            occluders=[OccluderConfig(**o) for o in raw.get("occluders", [])],
            cameras=[CameraConfig(**c) for c in raw.get("cameras", [])],
            render=RenderConfig(**raw.get("render", {})),
        )
        cfg.ensure_default_cameras()
        return cfg

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
