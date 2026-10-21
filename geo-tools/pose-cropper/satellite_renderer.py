#!/usr/bin/env python3
"""Prediction-conditioned satellite reference rendering for VLM verification."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class ReferenceRenderMetadata:
    """Numeric provenance safe to expose to a deployable verifier."""

    mode: str
    center_satellite_pixel_xy: tuple[float, float]
    predicted_yaw_deg_clockwise_from_north: float
    ground_footprint_m: float
    map_extent_m: float
    footprint_pixels: float
    source_size_pixels: tuple[int, int]
    output_size_pixels: tuple[int, int]
    valid_pixel_fraction: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RenderedSatelliteReference:
    image: Image.Image
    metadata: ReferenceRenderMetadata


def _finite_float(value: Any, field: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return result


def _positive_float(value: Any, field: str) -> float:
    result = _finite_float(value, field)
    if result <= 0:
        raise ValueError(f"{field} must be positive, got {result:g}")
    return result


def _output_size(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, int):
        result = (value, value)
    else:
        if len(value) != 2:
            raise ValueError("output_size must contain width and height")
        result = (int(value[0]), int(value[1]))
    if result[0] <= 0 or result[1] <= 0:
        raise ValueError(f"output_size must be positive, got {result}")
    return result


def render_satellite_reference(
    satellite: Image.Image,
    center_xy: tuple[float, float] | list[float],
    yaw_deg: float,
    ground_footprint_m: float,
    map_extent_m: float,
    output_size: int | tuple[int, int],
) -> RenderedSatelliteReference:
    """Render one nadir reference centered exactly on a predicted pose.

    CityRSI-Sim yaw is clockwise from north.  With image coordinates pointing
    right/down, applying the same positive angle through ``PIL.Image.rotate``
    places the predicted viewing direction at the top of the reference image.
    The prediction is never clamped toward the map interior: unavailable map
    pixels are black and quantified by ``valid_pixel_fraction``.
    """

    satellite = satellite.convert("RGB")
    width, height = satellite.size
    if width != height:
        raise ValueError(
            "Prediction-conditioned rendering currently requires a square "
            f"satellite map, got {(width, height)}"
        )
    if len(center_xy) != 2:
        raise ValueError("center_xy must contain x and y")
    center = (
        _finite_float(center_xy[0], "center_x"),
        _finite_float(center_xy[1], "center_y"),
    )
    yaw = _finite_float(yaw_deg, "yaw_deg") % 360.0
    footprint_m = _positive_float(ground_footprint_m, "ground_footprint_m")
    extent_m = _positive_float(map_extent_m, "map_extent_m")
    target_size = _output_size(output_size)
    footprint_pixels = footprint_m * width / extent_m
    if footprint_pixels <= 0:
        raise ValueError("Computed footprint_pixels must be positive")

    rotated = satellite.rotate(
        yaw,
        resample=Image.Resampling.BICUBIC,
        center=center,
        fillcolor=(0, 0, 0),
    )
    half = footprint_pixels / 2.0
    crop_box = (
        center[0] - half,
        center[1] - half,
        center[0] + half,
        center[1] + half,
    )
    reference = rotated.crop(crop_box).resize(
        target_size, Image.Resampling.BICUBIC
    )

    valid_mask = Image.new("L", satellite.size, 255).rotate(
        yaw,
        resample=Image.Resampling.NEAREST,
        center=center,
        fillcolor=0,
    )
    valid_mask = valid_mask.crop(crop_box).resize(
        target_size, Image.Resampling.NEAREST
    )
    valid_pixels = sum(valid_mask.histogram()[1:])
    valid_fraction = valid_pixels / float(target_size[0] * target_size[1])

    return RenderedSatelliteReference(
        image=reference,
        metadata=ReferenceRenderMetadata(
            mode="prediction_conditioned_top1",
            center_satellite_pixel_xy=center,
            predicted_yaw_deg_clockwise_from_north=yaw,
            ground_footprint_m=footprint_m,
            map_extent_m=extent_m,
            footprint_pixels=float(footprint_pixels),
            source_size_pixels=(width, height),
            output_size_pixels=target_size,
            valid_pixel_fraction=float(valid_fraction),
        ),
    )


def render_prediction_conditioned_reference(
    satellite_path: str | Path,
    localization_estimate: Mapping[str, Any],
    ground_footprint_m: float,
    map_extent_m: float,
    output_size: int | tuple[int, int],
) -> RenderedSatelliteReference:
    """Load the original map and render a top-1 reference without using GT."""

    path = Path(satellite_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Satellite map does not exist: {path}")
    pose = localization_estimate.get("pose_3dof") or {}
    if not isinstance(pose, Mapping):
        raise ValueError("localization_estimate.pose_3dof must be a mapping")
    center = pose.get("satellite_pixel_xy")
    if not isinstance(center, (list, tuple)) or len(center) != 2:
        raise ValueError("Top-1 pose requires satellite_pixel_xy")
    yaw = pose.get(
        "yaw_degrees_clockwise_from_north",
        localization_estimate.get("yaw_pred_deg"),
    )
    if yaw is None:
        raise ValueError("Top-1 pose requires a predicted yaw")

    with Image.open(path) as source:
        satellite = source.convert("RGB")
    return render_satellite_reference(
        satellite=satellite,
        center_xy=center,
        yaw_deg=float(yaw),
        ground_footprint_m=ground_footprint_m,
        map_extent_m=map_extent_m,
        output_size=output_size,
    )
