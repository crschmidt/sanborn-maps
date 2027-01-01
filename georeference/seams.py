"""Decide which sheet to show at each point, so that the seams run along streets.

Neighboring sheets overlap. In the overlap, one of them usually draws the buildings, and the other
leaves them out. The ground is first split into patches, with each building or row of buildings
whole in one patch. Then every patch gets a sheet, so that as little as possible is lost:

- a sheet that leaves out what another one draws costs something, and
- so does a seam. It costs much more across buildings than across bare paper.

The cheapest choice for all patches at once is found with minimum cuts (alpha expansion).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
from skimage.segmentation import watershed

from .bend import BentSheet
from .ground import Grid
from .sheets import SHRUNK, WORKERS, Sheet

PIXEL = 0.5  # meters

# What it costs to leave out a pixel of paint or ink that another sheet has, or to choose a sheet
# that doesn't reach.
LOST_PAINT, LOST_INK, NOT_REACHED = 5.0, 0.5, 4.0
NEAR_EDGE = 0.05  # for each pixel at the very edge of a page, fading to nothing by EDGE_FADE
EDGE_FADE = 80  # pixels
# What each pixel along a seam costs, on bare paper, and how much paint and ink add.
SEAM, SEAM_IN_PAINT, SEAM_IN_INK = 1.0, 20.0, 2.0

SAME_PLACE = 3  # pixels. Two sheets can draw one thing about this far apart.
PAINTED = 0.3  # the share of a pixel that is painted, for it to belong to a building
NECK = 2  # buildings joined by less than twice this many pixels are split there
COMPACT = 30  # keeps patches from spreading far over bare paper
PATCH = 14  # pixels across, for the patches between buildings
ROUNDS = 4
_UNITS = 100  # the minimum cut needs whole numbers


@dataclass(frozen=True)
class LaidSheet:
    """A sheet's pictures on the ground, from 0 to 1, and where they go in the whole atlas."""

    where: tuple[slice, slice]
    paint: np.ndarray
    ink: np.ndarray
    reaches: np.ndarray  # whether the page reaches each pixel


def lay_sheet(sheet: Sheet, position: BentSheet, everything: Grid) -> LaidSheet:
    grid = Grid.covering(position.to_ground(sheet.corners), everything.pixel, margin=2)
    top = round((everything.north - grid.north) / grid.pixel)
    left = round((grid.west - everything.west) / grid.pixel)
    where = np.s_[top : top + grid.height, left : left + grid.width]

    def lay(picture: np.ndarray, blur: float = grid.pixel / position.straight.scale / SHRUNK / 2):
        softened = cv2.GaussianBlur(picture, (0, 0), blur) if blur else picture
        return position.lay_on(softened, grid, SHRUNK).astype(np.float32) / 255

    return LaidSheet(where, lay(sheet.paint), lay(sheet.ink), lay(sheet.page, 0) > 0.99)


def hide_below(lower: LaidSheet, upper: LaidSheet) -> None:
    """Take out the part of a sheet that another one covers, such as a later drawing."""
    top, left = (axis.start for axis in lower.where)
    upper_top, upper_left = (axis.start for axis in upper.where)
    rows, columns = np.nonzero(upper.reaches)
    rows, columns = rows + upper_top - top, columns + upper_left - left
    height, width = lower.reaches.shape
    inside = (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)
    for picture in (lower.paint, lower.ink, lower.reaches):
        picture[rows[inside], columns[inside]] = 0


def combine_sheets(chosen: np.ndarray, laid: list[LaidSheet]) -> LaidSheet:
    """What the chosen sheets show together, as if they were one large sheet."""
    paint, ink = np.zeros(chosen.shape, np.float32), np.zeros(chosen.shape, np.float32)
    for number, sheet in enumerate(laid, 1):
        here = chosen[sheet.where] == number
        paint[sheet.where][here] = sheet.paint[here]
        ink[sheet.where][here] = sheet.ink[here]
    return LaidSheet(np.s_[: chosen.shape[0], : chosen.shape[1]], paint, ink, chosen > 0)


def choose_sheets(laid: list[LaidSheet], shape: tuple[int, int]) -> np.ndarray:
    """Which sheet to show at each pixel, counting from 1. 0 where there is none."""
    reached = np.zeros(shape, np.uint8)
    paint, ink = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    only = np.zeros(shape, np.uint8)
    for number, sheet in enumerate(laid, 1):
        reached[sheet.where] += sheet.reaches
        only[sheet.where][sheet.reaches] = number
        np.maximum(paint[sheet.where], sheet.paint, out=paint[sheet.where])
        np.maximum(ink[sheet.where], sheet.ink, out=ink[sheet.where])
    only[reached != 1] = 0

    # Patches 1 to len(laid) stand for the ground that only one sheet reaches.
    patches = _split_into_patches(paint, ink, reached > 1, first=len(laid) + 1)
    patches = np.where(only > 0, only, patches)
    costs = _patch_costs(laid, patches, paint, ink)
    chosen = _cheapest(costs, *_seam_costs(patches, paint, ink))
    chosen = np.append(0, chosen + 1).astype(np.uint8)[patches]
    return _fill_unreached(chosen, laid)


def _split_into_patches(
    paint: np.ndarray, ink: np.ndarray, inside: np.ndarray, first: int
) -> np.ndarray:
    """Number the patches from ``first``. 0 is outside."""
    painted = (paint > PAINTED).astype(np.uint8)
    # Two sheets that draw a row of houses a little apart make them all touch. Shrink them, so that
    # each house is a patch of its own.
    apart = cv2.erode(painted, np.ones((3, 3), np.uint8), iterations=NECK)
    count, seeds = cv2.connectedComponents(apart, ltype=cv2.CV_32S)
    open_ground = cv2.distanceTransform(1 - painted, cv2.DIST_L2, 3) > SAME_PLACE
    spots = np.zeros(paint.shape, bool)
    spots[PATCH // 2 :: PATCH, PATCH // 2 :: PATCH] = True
    spots &= open_ground
    seeds[spots] = np.arange(count, count + spots.sum())
    seeds[~inside] = 0
    # Patches grow over paint and ink first, so that they meet on bare paper.
    height = 255 - 255 * np.clip(cv2.GaussianBlur(paint + ink, (0, 0), 1), 0, 1)
    patches = watershed(height.astype(np.uint8), seeds, mask=inside, compactness=COMPACT)
    # Number them again, without the ones that aren't inside.
    used = np.zeros(patches.max() + 1, np.int32)
    used[np.unique(patches[patches > 0])] = 1
    used = np.where(used > 0, np.cumsum(used) + first - 1, 0)
    return used[patches]


def _patch_costs(
    laid: list[LaidSheet], patches: np.ndarray, paint: np.ndarray, ink: np.ndarray
) -> np.ndarray:
    """The cost of each patch (rows) with each sheet (columns). Infinite where it's far away."""
    count = int(patches.max())
    area = np.bincount(patches.ravel(), minlength=count + 1)
    costs = np.full((count, len(laid)), np.inf, np.float32)

    def cost_with(sheet: LaidSheet) -> tuple[np.ndarray, np.ndarray]:
        lost = np.zeros(sheet.paint.shape, np.float32)
        for most, own, price in (
            (paint, sheet.paint, LOST_PAINT),
            (ink, sheet.ink, LOST_INK),
        ):
            lost += price * _left_out(most[sheet.where], own)
        inside = cv2.distanceTransform(sheet.reaches.astype(np.uint8), cv2.DIST_L2, 3)
        lost += NEAR_EDGE * np.maximum(1 - inside / EDGE_FADE, 0)
        lost[~sheet.reaches] = 0
        here = patches[sheet.where]
        total = np.bincount(here.ravel(), lost.ravel(), count + 1)
        reached = np.bincount(here[sheet.reaches], minlength=count + 1)
        total += NOT_REACHED * (area - reached)
        near = np.flatnonzero(reached[1:])
        return near, total[near + 1]

    with ThreadPoolExecutor(WORKERS) as workers:
        for number, (near, cost) in enumerate(workers.map(cost_with, laid)):
            costs[near, number] = cost
    # The ground that only one sheet reaches.
    costs[: len(laid)] = np.inf
    np.fill_diagonal(costs[: len(laid)], 0)
    return costs


def _left_out(most: np.ndarray, own: np.ndarray) -> np.ndarray:
    """How much is missing, ignoring things that are only drawn in a slightly different place."""
    return np.maximum(cv2.GaussianBlur(most - own, (0, 0), SAME_PLACE), 0)


def lost_paint(chosen: np.ndarray, laid: list[LaidSheet]) -> tuple[float, float]:
    """Square meters of buildings that no chosen sheet shows, and of all buildings."""
    paint, shown = np.zeros(chosen.shape, np.float32), np.zeros(chosen.shape, np.float32)
    for number, sheet in enumerate(laid, 1):
        np.maximum(paint[sheet.where], sheet.paint, out=paint[sheet.where])
        here = chosen[sheet.where] == number
        shown[sheet.where][here] = sheet.paint[here]
    lost = _left_out(paint, shown) > PAINTED
    return lost.sum() * PIXEL**2, (paint > PAINTED).sum() * PIXEL**2


def _seam_costs(
    patches: np.ndarray, paint: np.ndarray, ink: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of patches that touch, counting from 0, and what a seam between them costs."""
    price = SEAM + SEAM_IN_PAINT * paint + SEAM_IN_INK * ink
    count = int(patches.max())
    keys, prices = [], []
    for one, other in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        first, second = patches[one], patches[other]
        border = (first != second) & (first > 0) & (second > 0)
        low, high = np.sort([first[border] - 1, second[border] - 1], axis=0).astype(np.int64)
        keys.append(low * count + high)
        prices.append((price[one][border] + price[other][border]) / 2)
    pairs, which = np.unique(np.concatenate(keys), return_inverse=True)
    totals = np.bincount(which, np.concatenate(prices), len(pairs))
    return np.column_stack([pairs // count, pairs % count]), totals


def _cheapest(costs: np.ndarray, pairs: np.ndarray, seams: np.ndarray) -> np.ndarray:
    """The sheet for each patch that makes the total of all costs small.

    Takes the sheets in turn, and finds the best set of patches to switch to each one.
    """
    chosen = costs.argmin(axis=1)
    for _ in range(ROUNDS):
        before = chosen.copy()
        for sheet in range(costs.shape[1]):
            _switch_to(sheet, chosen, costs, pairs, seams)
        if (chosen == before).all():
            break
    return chosen


def _switch_to(
    sheet: int, chosen: np.ndarray, costs: np.ndarray, pairs: np.ndarray, seams: np.ndarray
) -> None:
    """Switch the patches to ``sheet`` that are better off with it. Changes ``chosen``."""
    can_switch = np.isfinite(costs[:, sheet]) & (chosen != sheet)
    patches = np.flatnonzero(can_switch)
    if not len(patches):
        return
    index = np.full(len(costs), -1)
    index[patches] = np.arange(len(patches))
    # What switching adds to each patch's cost, first by itself and then because of its seams.
    added = (costs[patches, sheet] - costs[patches, chosen[patches]]).astype(float)

    involved = can_switch[pairs].any(axis=1)
    pairs, seams = pairs[involved], seams[involved]
    one, other = pairs.T
    neither = seams * (chosen[one] != chosen[other])
    only_one, only_other = seams * (chosen[other] != sheet), seams * (chosen[one] != sheet)
    both = can_switch[one] & can_switch[other]
    single = ~both
    # Where just one of the two can switch, the seam's cost belongs to that one.
    mover = np.where(can_switch[one], one, other)
    change = np.where(can_switch[one], only_one, only_other) - neither
    np.add.at(added, index[mover[single]], change[single])
    # Otherwise split it into a cost for each, and one for when only the second switches.
    np.add.at(added, index[one[both]], (only_one - neither)[both])
    np.add.at(added, index[other[both]], -only_one[both])
    apart = (only_one + only_other - neither)[both]

    source, sink = len(patches), len(patches) + 1
    here = np.arange(len(patches))
    starts = np.concatenate([np.full(len(patches), source), here, index[one[both]]])
    ends = np.concatenate([here, np.full(len(patches), sink), index[other[both]]])
    # Patches left on the source's side stay as they are.
    limits = np.concatenate([np.maximum(added, 0), np.maximum(-added, 0), apart])
    limits = np.round(limits * _UNITS).astype(np.int32)
    size = (sink + 1, sink + 1)
    graph = csr_array((limits, (starts, ends)), shape=size)
    left = graph - maximum_flow(graph, source, sink).flow
    left.data = np.maximum(left.data, 0)
    left.eliminate_zeros()
    stay = breadth_first_order(left, source, return_predecessors=False)
    switch = np.ones(sink + 1, bool)
    switch[stay] = False
    chosen[patches[switch[: len(patches)]]] = sheet


def _fill_unreached(chosen: np.ndarray, laid: list[LaidSheet]) -> np.ndarray:
    """Where the chosen sheet stops short, show the one that reaches farthest past there."""
    reached = np.zeros(chosen.shape, bool)
    farthest = np.zeros(chosen.shape, np.float32)
    instead = np.zeros_like(chosen)
    for number, sheet in enumerate(laid, 1):
        reached[sheet.where] |= (chosen[sheet.where] == number) & sheet.reaches
        inside = cv2.distanceTransform(sheet.reaches.astype(np.uint8), cv2.DIST_L2, 3)
        better = inside > farthest[sheet.where]
        farthest[sheet.where][better] = inside[better]
        instead[sheet.where][better] = number
    return np.where(reached, chosen, instead)
