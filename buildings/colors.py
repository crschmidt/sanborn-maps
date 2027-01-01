"""Sort the map's pixels into ink, paper and building materials.

The limits below were found by trial on the 1900 Cambridge atlas. Another atlas, or another scan,
may need different ones. A city can set the ones in `ColorLimits` in its ``config.json``. Channels
run from 0 to 255.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .images import as_bytes, draw_long_lines, fill_from_nearest, on_third_size_copy, opened
from .materials import Material

INK_DARKNESS = 125  # an average below this is ink
FAINT_INK_DARKNESS = 155  # so is one below this, in a long straight line
MIN_FAINT_LINE_PX = 90
FAINT_LINE_WIDTH_PX = 5
MIN_BRIGHTNESS = 100
MIN_GREEN = 25  # how much more green than red there is in green paint
PAPER_GRAIN_BLUR_PX = 1.5  # smooths out the texture of the paper before judging its color


@dataclass(frozen=True)
class ColorLimits:
    """Limits that depend on how strong an atlas's colors are."""

    min_saturation: float = 0.2  # share by which the channels differ in yellow, pink and tan
    min_pink: int = 45  # how much more red than green there is in brick pink
    min_cool: int = 14  # how much more green than red there is in blue and green
    max_stone_red: int = 178  # a blue with more red in it than this is water, not stone
    min_green_over_blue: int = 12  # special hazard green has this much more green than blue
    green_lift: int = 0  # added to the brightness of green paint that is as dark as ink
    max_tan_saturation: float = 0  # yellow duller than this is fireproof tan
    pale_ink: int = 0  # how much brighter than Cambridge's this atlas's ink is


CAMBRIDGE = ColorLimits()


@dataclass
class ColorLayers:
    material: np.ndarray  # a Material number for each pixel, or 0
    ink: np.ndarray
    faint: np.ndarray  # the ink, and everything nearly as dark
    red: np.ndarray  # hydrants and alarm boxes: a much stronger red than brick pink

    @property
    def bare_paper(self) -> np.ndarray:
        return ~self.ink & (self.material == 0)

    @property
    def ink_with_faint_lines(self) -> np.ndarray:
        """The ink, with the gaps filled in long straight lines that are pale in places."""
        lines = draw_long_lines(self.faint, MIN_FAINT_LINE_PX, FAINT_LINE_WIDTH_PX)
        return self.ink | (self.faint & (lines > 0))


def brightness_shift(image: np.ndarray, limits: ColorLimits) -> np.ndarray | np.int16:
    """What to add to each pixel's brightness before looking for ink.

    Some atlases have a green so dark that whole buildings would pass for ink. Others have ink so
    pale that walls and story numbers would break into specks.
    """
    if not limits.green_lift:
        return np.int16(-limits.pale_ink)
    smooth = cv2.GaussianBlur(image, (0, 0), PAPER_GRAIN_BLUR_PX).astype(np.int16)
    is_green = smooth[..., 1] - smooth[..., 0] > MIN_GREEN
    return np.where(is_green, limits.green_lift, 0) - limits.pale_ink


def sort_colors(image: np.ndarray, limits: ColorLimits = CAMBRIDGE) -> ColorLayers:
    average = cv2.transform(image, np.full((1, 3), 1 / 3, np.float32))
    brightness = average + brightness_shift(image, limits)
    ink = brightness < INK_DARKNESS

    smooth = cv2.GaussianBlur(image, (0, 0), PAPER_GRAIN_BLUR_PX).astype(np.int16)
    red, green, blue = smooth[..., 0], smooth[..., 1], smooth[..., 2]
    brightest = np.maximum(np.maximum(red, green), blue)
    darkest = np.minimum(np.minimum(red, green), blue)
    bright = (brightest > MIN_BRIGHTNESS) & ~ink
    vivid = bright & (brightest - darkest > limits.min_saturation * brightest)

    # Later rules win over earlier ones.
    material = np.zeros(ink.shape, np.uint8)
    yellowish = vivid & (red > green - 5)
    material[yellowish & (green - blue > 22)] = Material.WOOD
    # Tan leans further toward red than any stained yellow does.
    leans_red = (red - green) * 20 > (red - blue) * 7
    material[vivid & (green - blue > 22) & (red - green > 22) & leans_red] = Material.FIREPROOF
    if limits.max_tan_saturation:
        is_dull = brightest - darkest < limits.max_tan_saturation * brightest
        material[yellowish & (green - blue > 22) & is_dull] = Material.FIREPROOF
    material[vivid & (red - green > limits.min_pink) & (blue > green - 25)] = Material.BRICK
    # Green and blue inks are often too pale to count as vivid.
    cool = bright & (green - red > limits.min_cool)
    is_green = green - blue >= limits.min_green_over_blue
    material[cool & is_green] = Material.SPECIAL
    material[cool & ~is_green] = Material.STONE

    faint = brightness < FAINT_INK_DARKNESS
    return ColorLayers(material, ink, faint, red=(red > 140) & (green < 90))


def spread_material(material: np.ndarray, buildings: np.ndarray) -> np.ndarray:
    """Give every building pixel a material, including the inked and unclear ones.

    Strips too thin to be a building part take the color around them. They are usually the
    blurred edge between two colors.
    """
    min_strip = 9  # pixels, on a third-size copy
    nearest = np.where(buildings, fill_from_nearest(material), 0).astype(np.uint8)
    wide = np.zeros_like(nearest)
    for kind in Material:
        this_kind = nearest == kind
        if this_kind.any():
            wide[on_third_size_copy(opened, as_bytes(this_kind), min_strip) > 0] = kind
    return np.where(buildings, fill_from_nearest(wide), 0)
