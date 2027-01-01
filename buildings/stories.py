"""Story numbers as the map writes them, and the building heights they stand for."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .materials import MASONRY, Material

METERS_PER_FOOT = 0.3048

# The map gives stories, not measured heights. These are typical figures for the period, not
# surveyed ones. Change them here and every height follows.
FIRST_FLOOR_M = 0.6  # ground to first floor
FIRST_FLOOR_OVER_BASEMENT_M = 1.2
HALF_STORY_M = 1.7


@dataclass(frozen=True)
class StoryHeights:
    first_m: float
    upper_m: float


WOOD_STORIES = StoryHeights(first_m=3.2, upper_m=3.0)
MASONRY_STORIES = StoryHeights(first_m=4.0, upper_m=3.3)


@dataclass(frozen=True)
class Stories:
    """A story number. The map's "2½B" is ``Stories(2.5, basement=True)``."""

    count: float
    basement: bool = False

    @classmethod
    def parse(cls, text: str) -> Stories:
        """Read "2", "2.5" or "2.5B"."""
        match = re.fullmatch(r"(\d\d?(?:\.5)?)(B?)", text)
        if not match:
            raise ValueError(f"{text!r} is not a story number such as 2, 1.5 or 3B")
        return cls(float(match[1]), match[2] == "B")

    def __str__(self) -> str:
        return f"{self.count:g}{'B' if self.basement else ''}"

    def height_m(self, material: Material) -> float:
        """Estimated height from the ground to the top of the walls."""
        heights = MASONRY_STORIES if material in MASONRY else WOOD_STORIES
        whole_stories = int(self.count)
        base = FIRST_FLOOR_OVER_BASEMENT_M if self.basement else FIRST_FLOOR_M
        height = base + heights.first_m + (whole_stories - 1) * heights.upper_m
        if self.count > whole_stories:
            height += HALF_STORY_M
        return round(height, 2)


def parse_label(text: str) -> tuple[Stories, Stories | None]:
    """Read "3B", or "1=3", which means one story that is as tall as three."""
    stories, equals, as_tall_as = text.partition("=")
    return Stories.parse(stories), Stories.parse(as_tall_as) if equals else None


ONE_STORY = Stories(1)
