"""Pure local-plane rubbing path planner; safe to test without hardware."""

import math
from typing import List, Tuple

from .config import RouFaConfig


def ellipse_offsets(config: RouFaConfig) -> List[Tuple[float, float]]:
    """Return a closed local (long-axis, short-axis) ellipse in mm."""
    config.validate()
    offsets = [
        (
            config.radius_long_mm * math.cos(math.tau * index / config.segments_per_circle),
            config.radius_short_mm * math.sin(math.tau * index / config.segments_per_circle),
        )
        for index in range(config.segments_per_circle)
    ]
    return offsets + [offsets[0]]
