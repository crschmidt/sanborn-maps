"""Sort the map's pixels into ink, paper and building materials.

The limits below were found by trial on the 1900 Cambridge atlas. Another atlas, or another scan,
will probably need different ones. Channels run from 0 to 255.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .images import as_bytes, fill_from_nearest, on_third_size_copy, opened
from .materials import Material

INK_DARKNESS = 125  # an average below this is ink
MIN_BRIGHTNESS = 100
PAPER_GRAIN_BLUR_PX = 1.5  # smooths out the texture of the paper before judging its color


@dataclass
class ColorLayers:
    material: np.ndarray  # a Material number for each pixel, or 0
    ink: np.ndarray
    red: np.ndarray  # hydrants and alarm boxes: a much stronger red than brick pink

    @property
    def bare_paper(self) -> np.ndarray:
        return ~self.ink & (self.material == 0)


def sort_colors(image: np.ndarray) -> ColorLayers:
    average = cv2.transform(image, np.full((1, 3), 1 / 3, np.float32))
    ink = average < INK_DARKNESS

    smooth = cv2.GaussianBlur(image, (0, 0), PAPER_GRAIN_BLUR_PX).astype(np.int16)
    red, green, blue = smooth[..., 0], smooth[..., 1], smooth[..., 2]
    brightest = np.maximum(np.maximum(red, green), blue)
    darkest = np.minimum(np.minimum(red, green), blue)
    bright = (brightest > MIN_BRIGHTNESS) & ~ink
    vivid = bright & ((brightest - darkest) * 5 > brightest)

    # Later rules win over earlier ones.
    material = np.zeros(ink.shape, np.uint8)
    yellowish = vivid & (red > green - 5)
    material[yellowish & (green - blue > 22)] = Material.WOOD
    # Tan leans further toward red than any stained yellow does.
    leans_red = (red - green) * 20 > (red - blue) * 7
    material[vivid & (green - blue > 22) & (red - green > 22) & leans_red] = Material.FIREPROOF
    material[vivid & (red - green > 45) & (blue > green - 25)] = Material.BRICK
    # Green and blue inks are often too pale to count as vivid.
    cool = bright & (green - red > 14)
    material[cool & (blue - green <= -12)] = Material.SPECIAL
    material[cool & (blue - green > -12)] = Material.STONE

    return ColorLayers(material, ink, red=(red > 140) & (green < 90))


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
