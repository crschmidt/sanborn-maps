"""Place all the sheets together: one turn, scale and shift for each."""

from __future__ import annotations

import numpy as np

from .ground import Placement
from .matches import CROSSING, JOIN, NEIGHBOR, POINT, Match

# How far off, in meters, a good match of each kind usually is.
USUAL_ERROR = {NEIGHBOR: 0.5, CROSSING: 2.0, POINT: 1.0, JOIN: 1.0}
USUAL_BUILDING_ERROR = 1.0
SCALE_SPREAD = 0.01  # sheets of one atlas differ in scale by about this share
ROUNDS = 30
DOUBTFUL = 1.5  # matches that are this many times their usual error off count half


def usual_error(match: Match) -> float:
    return USUAL_ERROR.get(match.kind, USUAL_BUILDING_ERROR)


def _changes(ground: np.ndarray, middle: np.ndarray) -> np.ndarray:
    """How a point moves for a small growth, turn, and shift east and north of its sheet."""
    east, north = ground - middle
    return np.array([[east, -north, 1, 0], [north, east, 0, 1]])


def _improve(
    placements: dict[str, Placement], matches: list[Match], usual_scales: dict[str, float]
) -> dict[str, Placement]:
    """One step of a least squares fit that pays less attention to poor matches."""
    unknowns = 4 * len(placements)
    columns = {name: np.arange(4 * n, 4 * n + 4) for n, name in enumerate(placements)}
    # Sheets grow and turn around the middle of their matches. One without any uses its own corner.
    # Around the far origin of the ground's coordinates, a little growth would move it by miles.
    middles = {name: placement.matrix[:, 2] for name, placement in placements.items()}
    for name in placements:
        points = [match.scan for match in matches if match.sheet == name]
        points += [match.neighbor_scan for match in matches if match.neighbor == name]
        if points:
            middles[name] = placements[name].to_ground(np.mean(points, axis=0))

    # Least squares as "normal equations", which stay small however many matches there are.
    normal, wanted = np.zeros((unknowns, unknowns)), np.zeros(unknowns)

    def add(equations: np.ndarray, which: np.ndarray, values: np.ndarray) -> None:
        normal[np.ix_(which, which)] += equations.T @ equations
        wanted[which] += equations.T @ values

    for match in matches:
        here = placements[match.sheet].to_ground(match.scan)
        equations = _changes(here, middles[match.sheet])
        which = columns[match.sheet]
        if match.neighbor:
            there = placements[match.neighbor].to_ground(match.neighbor_scan)
            equations = np.hstack([equations, -_changes(there, middles[match.neighbor])])
            which = np.concatenate([which, columns[match.neighbor]])
        else:
            there = match.ground
        error = (there - here) / usual_error(match)
        weight = 1 / np.sqrt(1 + (np.hypot(*error) / DOUBTFUL) ** 2)
        add(equations * weight / usual_error(match), which, error * weight)

    for name, placement in placements.items():
        # Hold the scale near the shared one. The tiny weights keep sheets without matches still.
        steady = np.diag([1 / SCALE_SPREAD, 1e-3, 1e-3, 1e-3])
        off = (usual_scales[name] / placement.scale - 1) / SCALE_SPREAD
        add(steady, columns[name], np.array([off, 0, 0, 0]))

    changes = np.linalg.solve(normal, wanted).reshape(-1, 4)
    improved = {}
    for (name, placement), (growth, turn, east, north) in zip(placements.items(), changes):
        along, across = (1 + growth) * np.cos(turn), (1 + growth) * np.sin(turn)
        change = np.array([[along, -across], [across, along]])
        turned = change @ placement.matrix[:, :2]
        shift = change @ (placement.matrix[:, 2] - middles[name]) + middles[name] + [east, north]
        improved[name] = Placement(np.column_stack([turned, shift]))
    return improved


def fit_placements(
    placements: dict[str, Placement],
    matches: list[Match],
    relative_scales: dict[str, float] | None = None,
) -> dict[str, Placement]:
    """Fit all the sheets. ``relative_scales`` has the sheets drawn at another scale."""
    relative = {name: (relative_scales or {}).get(name, 1.0) for name in placements}
    for _ in range(ROUNDS):
        shared = np.median([place.scale / relative[name] for name, place in placements.items()])
        usual_scales = {name: float(shared) * relative[name] for name in placements}
        before = placements
        placements = _improve(placements, matches, usual_scales)
        moved = [abs(placements[name].matrix - before[name].matrix)[:, 2].max() for name in before]
        if max(moved) < 0.001:
            break
    return placements
