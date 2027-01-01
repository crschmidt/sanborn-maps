"""Sort the map's pixels into ink, paper and building materials.

The limits below were found by trial on the 1900 Cambridge atlas. Another atlas, or another scan,
may need different ones. A city can set the ones in `ColorLimits` in its ``config.json``. Channels
run from 0 to 255.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

from .images import (
    as_bytes,
    disk,
    draw_long_lines,
    fill_from_nearest,
    on_third_size_copy,
    opened,
    square,
)
from .materials import Material

INK_DARKNESS = 125  # an average below this is ink
FAINT_INK_DARKNESS = 155  # so is one below this, in a long straight line
MIN_FAINT_LINE_PX = 90
FAINT_LINE_WIDTH_PX = 5
MIN_BRIGHTNESS = 100
MIN_YELLOW = 22  # how much more green than blue there is in yellow and tan paint
MIN_GREEN = 25  # how much more green than red there is in green paint
# Gray paint is as yellow as this at most. Paper in the shade is as dark, but yellower.
MIN_IRON_BRIGHTNESS = 140  # anything darker is ink, or the blurred edge of it
MAX_IRON_YELLOW = 13  # how much more red than blue there is
MAX_IRON_RED = 9  # how much more red than green
MAX_IRON_GREEN = 5  # how much more green than red. The pale blue along the shore has more
MAX_IRON_BLUE = 7  # how much more blue than red
IRON_LEEWAY = 4  # single pixels vary this much around those limits
MIN_IRON_SHARE = 0.5  # of a patch that is within the limits without any leeway
MIN_PATCH_PX = 9  # the soft edges of ink lines are gray or tan too, but thinner than this
MAX_IRON_SPREAD = 10  # standard deviation of its brightness. The library's date stamps are uneven
IRON_MIDDLE_PX = 7  # leaves out the edges of a patch, where letters and walls darken it
IRON_REACH_PX = 21  # look this far around a patch for the gray between its letters
# Tan can fade until it is hardly yellower than stained paper, but it stays darker and less gray.
MIN_FADED_TAN_SATURATION = 0.14
MAX_FADED_TAN_BRIGHTNESS = 212
MIN_SURE_TAN_SHARE = 0.08  # of a patch that passes as tan without this
MIN_OLIVE_YELLOW = 45  # how much more green than blue there is in olive
MIN_OLIVE_PX = 31  # yellow paint over the edge of blue or gray looks olive too, in thinner strips
PAINT_OVERLAP_PX = 17  # twice how far from both paints their overlap can be
MIN_OVERLAP_BRIGHTNESS = 105  # the middle of an ink line is darker than green over brick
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
    min_faded_tan: int = MIN_YELLOW  # beside clear tan, this much more green than blue is tan too
    min_olive: int | None = None  # paint this much greener than red, if also yellow, is a hazard
    max_iron_brightness: int = 0  # gray darker than this is iron. Bare paper is brighter
    pale_ink: int = 0  # how much brighter than Cambridge's this atlas's ink is


CAMBRIDGE = ColorLimits()


@dataclass
class ColorLayers:
    material: np.ndarray  # a Material number for each pixel, or 0
    ink: np.ndarray
    faint: np.ndarray  # the ink, and everything nearly as dark
    green_over_brick: np.ndarray  # a dark line around green rooms, where paints overlap. Not ink.
    red: np.ndarray  # hydrants and alarm boxes: a much stronger red than brick pink

    @property
    def bare_paper(self) -> np.ndarray:
        return ~self.ink & (self.material == 0)

    @property
    def ink_with_faint_lines(self) -> np.ndarray:
        """The ink, with the gaps filled in long straight lines that are pale in places."""
        lines = draw_long_lines(self.faint, MIN_FAINT_LINE_PX, FAINT_LINE_WIDTH_PX)
        return (self.ink | (self.faint & (lines > 0))) & ~self.green_over_brick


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


def is_iron_gray(image: np.ndarray, limits: ColorLimits, leeway: int = 0) -> np.ndarray:
    """Which pixels have the gray of iron buildings. So do the soft edges of lines and letters."""
    red, green, blue = (image[..., channel].astype(np.int16) for channel in range(3))
    brightness = (red + green + blue) / 3
    is_gray = (red - blue < MAX_IRON_YELLOW + leeway) & (red - green < MAX_IRON_RED + leeway)
    is_gray &= (green - red < MAX_IRON_GREEN + leeway) & (blue - red < MAX_IRON_BLUE + leeway)
    is_gray &= brightness < limits.max_iron_brightness + leeway
    return is_gray & (brightness > MIN_IRON_BRIGHTNESS)


def _patches_with(
    sure: np.ndarray, loose: np.ndarray, min_share: float
) -> tuple[np.ndarray, np.ndarray]:
    """Number the patches in a loose mask, and say which are sure in enough of it."""
    patches, count = ndi.label(opened(as_bytes(loose), MIN_PATCH_PX))
    size = np.bincount(patches.ravel(), minlength=count + 1)
    enough = np.bincount(patches.ravel(), sure.ravel(), count + 1) > min_share * size
    enough[0] = False
    return patches, enough


def find_iron(smooth: np.ndarray, unpainted: np.ndarray, limits: ColorLimits) -> np.ndarray:
    """The areas of gray paint. `unpainted` is where there is no ink and no other color."""
    loosely_gray = is_iron_gray(smooth, limits, IRON_LEEWAY) & unpainted
    patches, is_iron = _patches_with(is_iron_gray(smooth, limits), loosely_gray, MIN_IRON_SHARE)
    middles = np.where(cv2.erode(as_bytes(patches > 0), disk(IRON_MIDDLE_PX)) > 0, patches, 0)
    spread = ndi.standard_deviation(smooth.mean(axis=2), middles, np.arange(len(is_iron)))
    is_iron &= ~(spread > MAX_IRON_SPREAD)
    near_iron = cv2.dilate(as_bytes(is_iron[patches]), disk(IRON_REACH_PX)) > 0
    return loosely_gray & near_iron


def find_faded_tan(
    smooth: np.ndarray, unpainted: np.ndarray, tan: np.ndarray, limits: ColorLimits
) -> np.ndarray:
    """Tan paint too faded to count by itself, in patches that are clearly tan elsewhere."""
    red, green, blue = smooth[..., 0], smooth[..., 1], smooth[..., 2]
    brightness = smooth.mean(axis=2)
    faded = unpainted & (green - blue > limits.min_faded_tan) & (red > green - 5)
    faded &= red - blue > MIN_FADED_TAN_SATURATION * red
    faded &= (brightness > MIN_BRIGHTNESS) & (brightness < MAX_FADED_TAN_BRIGHTNESS)
    patches, is_tan = _patches_with(tan, faded | tan, MIN_SURE_TAN_SHARE)
    return faded & is_tan[patches]


def find_olive(smooth: np.ndarray, unpainted: np.ndarray, min_olive: int) -> np.ndarray:
    """Special hazard green that is so yellow that it would pass for the yellow of wood."""
    red, green, blue = smooth[..., 0], smooth[..., 1], smooth[..., 2]
    olive = unpainted & (green - red > min_olive) & (green - blue > MIN_OLIVE_YELLOW)
    wide = opened(as_bytes(olive), MIN_OLIVE_PX) > 0
    patches, is_olive = _patches_with(wide, olive, 0)
    return olive & is_olive[patches]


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
    material[yellowish & (green - blue > MIN_YELLOW)] = Material.WOOD
    # Tan leans further toward red than any stained yellow does.
    leans_red = (red - green) * 20 > (red - blue) * 7
    material[vivid & (green - blue > MIN_YELLOW) & (red - green > 22) & leans_red] = (
        Material.FIREPROOF
    )
    if limits.max_tan_saturation:
        is_dull = brightest - darkest < limits.max_tan_saturation * brightest
        material[yellowish & (green - blue > MIN_YELLOW) & is_dull] = Material.FIREPROOF
    material[vivid & (red - green > limits.min_pink) & (blue > green - 25)] = Material.BRICK
    # Green and blue inks are often too pale to count as vivid.
    cool = bright & (green - red > limits.min_cool)
    is_green = green - blue >= limits.min_green_over_blue
    material[cool & is_green] = Material.SPECIAL
    material[cool & ~is_green] = Material.STONE
    if limits.min_olive is not None:
        material[find_olive(smooth, bright & ~cool, limits.min_olive)] = Material.SPECIAL
    if limits.min_faded_tan < MIN_YELLOW:
        tan = material == Material.FIREPROOF
        faded = find_faded_tan(smooth, ~ink & (material == 0), tan, limits)
        material[faded] = Material.FIREPROOF
    if limits.max_iron_brightness:
        material[find_iron(smooth, ~ink & (material == 0), limits)] = Material.IRON

    faint = brightness < FAINT_INK_DARKNESS
    near_green, near_brick = (
        cv2.dilate(as_bytes(material == paint), disk(PAINT_OVERLAP_PX)) > 0
        for paint in (Material.SPECIAL, Material.BRICK)
    )
    near_sure_ink = cv2.dilate(as_bytes(average < MIN_OVERLAP_BRIGHTNESS), square(5)) > 0
    green_over_brick = near_green & near_brick & ~near_sure_ink
    return ColorLayers(material, ink, faint, green_over_brick, red=(red > 140) & (green < 90))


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
