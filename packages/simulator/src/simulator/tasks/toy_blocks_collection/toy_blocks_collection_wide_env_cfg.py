"""Wide ("v2") data collection variant of the toy blocks task.

Same scene, robot, cameras and success term as ``ToyBlocksCollectionEnvCfg``. Only the reset randomization
differs (see ``wide_ranges.py`` for the numbers and the environment overrides):

* block positions: per block, the bounding box of the evaluation box and the default collection box, +2 cm;
* lighting: intensity 2000-9000, color temperature 2800-6800 K;
* task text: ``reference_weights`` name 0.5 / color 0.5.

Collection only. Evaluation files (``eval/``) are untouched.
"""

from isaaclab.utils import configclass

from leisaac.utils.domain_randomization import domain_randomization
from simulator.utils.domain_randomization import (
    choose_object_reference_forms,
    randomize_light_conditions,
    randomize_objects_apart,
)

from . import wide_ranges
from .toy_blocks_collection_env_cfg import ToyBlocksCollectionEnvCfg


@configclass
class ToyBlocksCollectionWideEnvCfg(ToyBlocksCollectionEnvCfg):
    """Toy blocks collection with randomization that covers the evaluation range (and a margin)."""

    reference_weights: dict[str, float] = dict(wide_ranges.REFERENCE_WEIGHTS)

    def __post_init__(self) -> None:
        super().__post_init__()
        # The parent registered its narrow randomization as domain_randomize_0..2 (positions, light, task text).
        # Registering the wide one under the same three names replaces it; nothing else changes.
        parent_events = [f"domain_randomize_{i}" for i in range(3)]
        assert all(hasattr(self.events, name) for name in parent_events) and not hasattr(
            self.events, "domain_randomize_3"
        ), "parent cfg no longer registers exactly three randomization events; update the wide cfg"

        boxes = wide_ranges.resolve_wide_boxes()
        nominal_xy = {name: tuple(getattr(self.scene, name).init_state.pos[:2]) for name in wide_ranges.OBJECT_NAMES}
        domain_randomization(
            self,
            random_options=[
                randomize_objects_apart(
                    pose_ranges=wide_ranges.pose_ranges_from_boxes(boxes, nominal_xy),
                    min_distance=wide_ranges.MIN_DISTANCE,
                    max_retries=wide_ranges.MAX_RETRIES,
                ),
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=wide_ranges.LIGHT_INTENSITY_RANGE,
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=wide_ranges.LIGHT_COLOR_TEMPERATURE_RANGE,
                ),
                choose_object_reference_forms(self.reference_weights),
            ],
        )
