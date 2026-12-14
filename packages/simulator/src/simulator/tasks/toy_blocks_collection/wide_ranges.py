"""Collection settings of the wide ("v2") toy blocks task, as plain Python (no Isaac Lab imports).

The default collection task (``toy_blocks_collection_env_cfg.py``) draws block positions from boxes that
almost miss the evaluation boxes (``eval/toy_blocks_collection_eval.py``). The wide task draws every block
from the bounding box of (evaluation box, default collection box), grown by ``DEFAULT_MARGIN`` on every side.

Coordinates are env-local metres, the same frame as the dataset columns ``object_position.<name>``.
The nominal positions and half widths below are copies of the numbers in the two files above;
``tests/test_wide_collection_v2.py`` re-reads both files and fails when a copy drifts.

Overrides (read when the env cfg is built, so set them before launching ``generate.py``):

* ``TOYBLOCKS_WIDE_MARGIN``: extra metres around the union box (default 0.02).
* ``TOYBLOCKS_WIDE_RANGES``: JSON, absolute env-local ranges that replace the computed ones, e.g.
  ``{"green_block": {"x": [3.2, 3.5], "y": [0.8, 1.0]}, "red_block": {"y": [0.7, 0.9]}}``.
  Objects and axes that are left out keep the computed range.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping

OBJECT_NAMES: tuple[str, ...] = ("green_block", "blue_block", "red_block")

# init_state.pos (x, y) of each block in the default collection cfg and in the evaluation file.
COLLECTION_NOMINAL_XY: dict[str, tuple[float, float]] = {
    "green_block": (3.25, 0.95),
    "blue_block": (3.40, 0.80),
    "red_block": (3.50, 0.90),
}
COLLECTION_HALF_WIDTH = 0.05

EVAL_NOMINAL_XY: dict[str, tuple[float, float]] = {
    "green_block": (3.45, 0.82),
    "blue_block": (3.33, 0.82),
    "red_block": (3.39, 0.72),
}
EVAL_HALF_WIDTH = 0.03

DEFAULT_MARGIN = 0.02
MIN_DISTANCE = 0.08  # same as the default cfg and the evaluation file
MAX_RETRIES = 10  # the default cfg uses 5; the wide boxes of green and blue overlap, so resample more often

# Lighting: the evaluation range (2500-8000, 3000-6500 K) plus a margin for the private evaluation.
LIGHT_INTENSITY_RANGE: tuple[float, float] = (2000.0, 9000.0)
LIGHT_COLOR_TEMPERATURE_RANGE: tuple[float, float] = (2800.0, 6800.0)

# How the task text names the objects: half of the episodes by name, half by color (as the evaluation does).
REFERENCE_WEIGHTS: dict[str, float] = {"name": 0.5, "color": 0.5}

ENV_MARGIN = "TOYBLOCKS_WIDE_MARGIN"
ENV_RANGES = "TOYBLOCKS_WIDE_RANGES"

Box = dict[str, tuple[float, float]]  # {"x": (lo, hi), "y": (lo, hi)}


def _box(nominal: tuple[float, float], half: float) -> Box:
    return {"x": (nominal[0] - half, nominal[0] + half), "y": (nominal[1] - half, nominal[1] + half)}


def collection_box(name: str) -> Box:
    return _box(COLLECTION_NOMINAL_XY[name], COLLECTION_HALF_WIDTH)


def eval_box(name: str) -> Box:
    return _box(EVAL_NOMINAL_XY[name], EVAL_HALF_WIDTH)


def default_wide_boxes(margin: float = DEFAULT_MARGIN) -> dict[str, Box]:
    """Per block: bounding box of the evaluation box and the default collection box, grown by ``margin``."""
    boxes: dict[str, Box] = {}
    for name in OBJECT_NAMES:
        a, b = eval_box(name), collection_box(name)
        boxes[name] = {
            axis: (round(min(a[axis][0], b[axis][0]) - margin, 6), round(max(a[axis][1], b[axis][1]) + margin, 6))
            for axis in ("x", "y")
        }
    return boxes


def parse_range_overrides(text: str) -> dict[str, Box]:
    """Parse the JSON of ``TOYBLOCKS_WIDE_RANGES`` into ``{name: {axis: (lo, hi)}}``; raises ValueError."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{ENV_RANGES} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{ENV_RANGES} must be a JSON object {{name: {{axis: [lo, hi]}}}}")
    out: dict[str, Box] = {}
    for name, axes in raw.items():
        if name not in OBJECT_NAMES:
            raise ValueError(f"{ENV_RANGES}: unknown object {name!r}, expected one of {OBJECT_NAMES}")
        if not isinstance(axes, dict):
            raise ValueError(f"{ENV_RANGES}: {name!r} must map axes to [lo, hi]")
        out[name] = {}
        for axis, bounds in axes.items():
            if axis not in ("x", "y"):
                raise ValueError(f"{ENV_RANGES}: {name!r} has unknown axis {axis!r} (use x or y)")
            if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2):
                raise ValueError(f"{ENV_RANGES}: {name!r}.{axis} must be [lo, hi]")
            lo, hi = float(bounds[0]), float(bounds[1])
            if not lo < hi:
                raise ValueError(f"{ENV_RANGES}: {name!r}.{axis} needs lo < hi, got [{lo}, {hi}]")
            out[name][axis] = (lo, hi)
    return out


def resolve_wide_boxes(environ: Mapping[str, str] | None = None) -> dict[str, Box]:
    """Absolute position boxes per block, after the environment overrides."""
    environ = os.environ if environ is None else environ
    margin = float(environ.get(ENV_MARGIN, DEFAULT_MARGIN))
    if margin < 0:
        raise ValueError(f"{ENV_MARGIN} must be >= 0, got {margin}")
    boxes = default_wide_boxes(margin)
    text = environ.get(ENV_RANGES)
    if text:
        for name, axes in parse_range_overrides(text).items():
            boxes[name].update(axes)
    return boxes


def pose_ranges_from_boxes(boxes: Mapping[str, Box], nominal_xy: Mapping[str, tuple[float, float]]) -> dict:
    """Offsets from each block's ``init_state`` for ``randomize_objects_apart(pose_ranges=...)`` (z stays 0)."""
    ranges = {}
    for name in OBJECT_NAMES:
        nx, ny = nominal_xy[name]
        ranges[name] = {
            "x": (round(boxes[name]["x"][0] - nx, 6), round(boxes[name]["x"][1] - nx, 6)),
            "y": (round(boxes[name]["y"][0] - ny, 6), round(boxes[name]["y"][1] - ny, 6)),
            "z": (0.0, 0.0),
        }
    return ranges
