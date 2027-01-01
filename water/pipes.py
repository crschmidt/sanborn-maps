"""Find water pipes: two thin dashed lines side by side, with the dashes level with each other.

First every pair of dashes that lie side by side is found. Then each pair looks along its own
direction for the next one. Where two pairs choose each other, they are joined, so a chain of them
can bend with a street, but never branches or jumps to the pipe next to it.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .ink import Marks

# Lengths are in scan pixels, and angles in radians.
DASH_LENGTHS = (9, 48)
DASH_AREAS = (14, 280)
MIN_DASH_STRETCH = 2.0  # length over thickness, both as standard deviations
MAX_DASH_THICKNESS = 2.6

# Two lines drawn very close together touch here and there, and their dashes come as one mark.
TOUCHING_THICKNESS = (1.9, 4.6)
MIN_TOUCHING_STRETCH = 1.2
MIN_HOLLOW = 0.89  # 0.87 for a solid bar, 1 for two thin lines

PAIR_GAPS = (4, 17)  # from line to line
MAX_PAIR_SHIFT = 13  # of one dash along the other
MAX_PAIR_TURN = 0.3
MAX_LENGTH_RATIO = 2.3

NEXT_PAIR = (12, 150)  # how far along the next pair may be
USUAL_STEP = 32  # from one pair to the next
MAX_STEP_TURN = 0.30
MAX_ASIDE, MAX_ASIDE_SHARE = 4.0, 0.07  # how far off the line the next pair may be
MAX_GAP_CHANGE = 5  # between the two lines

MIN_PAIRS = 3
MIN_LENGTH = 55
MIN_FILLED = 0.45  # share of the usual number of pairs
# Letters can look like touching dashes, but aren't as even as the lines of a pipe.
SOME_TOUCHING = 0.3  # share of a pipe's pairs
MAX_GAP_SPREAD, SHORT, MAX_SHORT_SPREAD = 0.6, 4, 0.35


@dataclass
class Pipe:
    points: np.ndarray  # (x, y) from end to end, through the middle of each pair
    pairs: int
    filled: float  # share of the usual number of pairs along its length

    @property
    def length(self) -> float:
        return float(np.hypot(*np.diff(self.points, axis=0).T).sum())


@dataclass
class _Pairs:
    middles: np.ndarray
    angles: np.ndarray
    gaps: np.ndarray
    lengths: np.ndarray


def _turn_between(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """The smallest turn between two lines, which have no front or back."""
    return (one - other + np.pi / 2) % np.pi - np.pi / 2


def find_dashes(fine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Short straight strokes, as rows of x, y, angle and length.

    The second array has touching pairs of them, with the gap between the two as a fifth column.
    """
    count, pieces, stats, middles = cv2.connectedComponentsWithStats(fine)
    longest, area = stats[:, 2:4].max(axis=1), stats[:, 4]
    fits = (longest >= DASH_LENGTHS[0]) & (longest <= DASH_LENGTHS[1])
    fits &= (area >= DASH_AREAS[0]) & (area <= DASH_AREAS[1])
    fits[0] = False
    rows, columns = np.nonzero(fits[pieces])
    piece = pieces[rows, columns]
    across, down = columns - middles[piece, 0], rows - middles[piece, 1]

    def spread(one: np.ndarray, other: np.ndarray) -> np.ndarray:
        return np.bincount(piece, one * other, count) / np.maximum(area, 1)

    xx, yy, xy = spread(across, across), spread(down, down), spread(across, down)
    half, bend = (xx + yy) / 2, np.hypot((xx - yy) / 2, xy)
    stretch, thickness = np.sqrt(half + bend), np.sqrt(np.maximum(half - bend, 0))
    angle = np.arctan2(2 * xy, xx - yy) / 2
    # A line's spread is its length divided by the square root of 12.
    found = np.column_stack([middles, angle, stretch * np.sqrt(12), 2 * thickness])
    single = fits & (stretch > MIN_DASH_STRETCH * np.maximum(thickness, 0.5))
    single &= thickness < MAX_DASH_THICKNESS

    off = np.abs(down * np.cos(angle[piece]) - across * np.sin(angle[piece]))
    hollow = np.bincount(piece, off, count) / np.maximum(area * thickness, 1)
    double = fits & (stretch > MIN_TOUCHING_STRETCH * thickness) & (hollow > MIN_HOLLOW)
    double &= (thickness > TOUCHING_THICKNESS[0]) & (thickness < TOUCHING_THICKNESS[1])
    return found[single & ~double, :4], found[double]


def _pair_dashes(dashes: np.ndarray, touching: np.ndarray) -> _Pairs:
    """Join dashes that lie side by side. Each is used once, in its best pair."""
    reach = np.hypot(PAIR_GAPS[1], MAX_PAIR_SHIFT)
    near = cKDTree(dashes[:, :2]).query_pairs(reach, output_type="ndarray")
    one, other = dashes[near[:, 0]], dashes[near[:, 1]]
    turn = _turn_between(one[:, 2], other[:, 2])
    angle = one[:, 2] - turn / 2
    along, across = np.cos(angle), np.sin(angle)
    apart = other[:, :2] - one[:, :2]
    shift = np.abs(apart[:, 0] * along + apart[:, 1] * across)
    gap = np.abs(apart[:, 1] * along - apart[:, 0] * across)
    ratio = np.maximum(one[:, 3], other[:, 3]) / np.minimum(one[:, 3], other[:, 3])
    fits = (np.abs(turn) < MAX_PAIR_TURN) & (ratio < MAX_LENGTH_RATIO) & (shift < MAX_PAIR_SHIFT)
    fits &= (gap > PAIR_GAPS[0]) & (gap < PAIR_GAPS[1])
    cost = shift / 6 + np.abs(turn) / 0.15 + np.abs(gap - 9) / 4 + ratio
    used, chosen = np.zeros(len(dashes), bool), []
    for index in np.flatnonzero(fits)[np.argsort(cost[fits], kind="stable")]:
        if not used[near[index]].any():
            used[near[index]] = True
            chosen.append(index)
    middles = (one[chosen, :2] + other[chosen, :2]) / 2
    lengths = (one[chosen, 3] + other[chosen, 3]) / 2
    return _Pairs(
        np.vstack([middles, touching[:, :2]]),
        np.concatenate([angle[chosen], touching[:, 2]]),
        np.concatenate([gap[chosen], touching[:, 4]]),
        np.concatenate([lengths, touching[:, 3]]),
    )


def _choose_next(pairs: _Pairs) -> dict[tuple[int, int], int]:
    """For each pair, and each way along it (1 or -1), the pair that best continues it."""
    near = cKDTree(pairs.middles).query_pairs(NEXT_PAIR[1], output_type="ndarray")
    here, there = np.vstack([near, near[:, ::-1]]).T
    away = pairs.middles[there] - pairs.middles[here]
    distance = np.hypot(*away.T)
    angle = pairs.angles[here]
    ahead = away[:, 0] * np.cos(angle) + away[:, 1] * np.sin(angle)
    turn = _turn_between(pairs.angles[there], angle)
    # On a curve, the line between two pairs leans as far from one as from the other.
    heading = np.arctan2(away[:, 1], away[:, 0])
    lean = _turn_between(heading, angle + turn / 2)
    aside = distance * np.abs(np.sin(lean))
    fits = (distance > NEXT_PAIR[0]) & (np.abs(turn) < MAX_STEP_TURN)
    fits &= aside < np.maximum(MAX_ASIDE, MAX_ASIDE_SHARE * distance)
    fits &= np.abs(pairs.gaps[here] - pairs.gaps[there]) < MAX_GAP_CHANGE
    fits &= np.abs(ahead) > 0.8 * distance
    cost = distance + 5 * aside + 60 * np.abs(turn)
    best: dict[tuple[int, int], int] = {}
    for index in np.flatnonzero(fits)[np.argsort(cost[fits], kind="stable")]:
        best.setdefault((int(here[index]), 1 if ahead[index] > 0 else -1), int(there[index]))
    return best


def _chain(pairs: _Pairs) -> list[list[int]]:
    """Follow the pairs that chose each other, from end to end."""
    best = _choose_next(pairs)
    joined: dict[int, list[int]] = {index: [] for index in range(len(pairs.middles))}
    for (here, _), there in best.items():
        if here < there and here in (best.get((there, 1)), best.get((there, -1))):
            joined[here].append(there)
            joined[there].append(here)
    chains, seen = [], set()
    # Start at the ends. Anything left after that is a closed loop.
    for start in sorted(joined, key=lambda index: len(joined[index])):
        if start in seen:
            continue
        chain = [start]
        seen.add(start)
        while following := [index for index in joined[chain[-1]] if index not in seen]:
            chain.append(following[0])
            seen.add(following[0])
        chains.append(chain)
    return chains


def _is_even(gaps: np.ndarray) -> bool:
    if len(gaps) <= SHORT:
        return gaps.std() < MAX_SHORT_SPREAD
    # One odd pair, such as at a corner, doesn't spoil a longer pipe.
    return np.median(np.abs(gaps - np.median(gaps))) < MAX_GAP_SPREAD


def find_pipes(marks: Marks) -> list[Pipe]:
    dashes, touching = (
        some[~marks.is_painted(some[:, :2])] if len(some) else some
        for some in find_dashes(marks.fine)
    )
    pairs = _pair_dashes(dashes, touching)
    if len(pairs.middles) < MIN_PAIRS:
        return []
    found, first_touching = [], len(pairs.middles) - len(touching)
    for chain in _chain(pairs):
        points = pairs.middles[chain]
        if len(chain) < MIN_PAIRS:
            continue
        pipe = Pipe(points, len(chain), 0)
        pipe.filled = min(len(chain) / (pipe.length / USUAL_STEP + 1), 1)
        touching_share = np.mean([index >= first_touching for index in chain])
        is_even = touching_share < SOME_TOUCHING or _is_even(pairs.gaps[chain])
        if pipe.length >= MIN_LENGTH and pipe.filled >= MIN_FILLED and is_even:
            found.append(pipe)
    return found


def split_pipe(pipe: Pipe, at: float) -> tuple[Pipe, Pipe] | None:
    """Two pipes that meet ``at`` scan pixels along this one, or None at its very end."""
    steps = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pipe.points, axis=0).T))])
    here = int(np.searchsorted(steps, at))
    if not 1 <= here < len(steps):
        return None
    middle = [np.interp(at, steps, pipe.points[:, axis]) for axis in (0, 1)]
    first = np.vstack([pipe.points[:here], middle])
    second = np.vstack([middle, pipe.points[here:]])
    share = at / steps[-1]
    pairs = max(round(pipe.pairs * share), 1)
    return Pipe(first, pairs, pipe.filled), Pipe(second, max(pipe.pairs - pairs, 1), pipe.filled)
