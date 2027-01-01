"""Hydrants and pipes drawn on a made-up sheet."""

import cv2
import numpy as np
import pytest

from water.hydrants import find_dots
from water.ink import find_marks
from water.pipes import find_pipes, split_pipe

PAPER, INK = (236, 230, 216), (40, 38, 36)


@pytest.fixture
def sheet():
    return np.full((1000, 1000, 3), PAPER, np.uint8)


def draw_pipe(sheet, points, step=32, apart=10):
    """Two rows of dashes along a path of (x, y) points."""
    points = np.array(points, float)
    at = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    for start in np.arange(0, at[-1] - 20, step):
        ends = np.array(
            [[np.interp(d, at, points[:, a]) for a in (0, 1)] for d in (start, start + 20)]
        )
        way = (ends[1] - ends[0]) / np.hypot(*(ends[1] - ends[0]))
        for side in (-apart / 2, apart / 2):
            line = np.round(ends + side * np.array([-way[1], way[0]])).astype(int)
            cv2.line(sheet, tuple(line[0].tolist()), tuple(line[1].tolist()), INK, 2, cv2.LINE_AA)


def marks_of(sheet):
    return find_marks(sheet, np.full(sheet.shape[:2], 255, np.uint8))


def test_a_straight_pipe_is_found_whole(sheet):
    draw_pipe(sheet, [(100, 300), (800, 340)])
    [pipe] = find_pipes(marks_of(sheet))
    assert pipe.length == pytest.approx(680, abs=45)
    assert (
        np.abs(pipe.points[:, 1] - np.interp(pipe.points[:, 0], [100, 800], [300, 340])).max() < 3
    )


def test_side_by_side_pipes_stay_apart(sheet):
    for y in (300, 345, 390):
        draw_pipe(sheet, [(100, y), (800, y)])
    pipes = find_pipes(marks_of(sheet))
    assert len(pipes) == 3
    assert all(np.ptp(pipe.points[:, 1]) < 4 for pipe in pipes)


def test_a_curved_pipe_is_followed(sheet):
    turn = np.linspace(0, np.pi / 2, 40)
    draw_pipe(sheet, np.column_stack([200 + 500 * np.sin(turn), 800 - 500 * np.cos(turn)]))
    [pipe] = find_pipes(marks_of(sheet))
    radius = np.hypot(pipe.points[:, 0] - 200, pipe.points[:, 1] - 800)
    assert np.abs(radius - 500).max() < 5
    assert pipe.length == pytest.approx(500 * np.pi / 2, abs=60)


def test_a_pipe_whose_lines_touch_is_found(sheet):
    draw_pipe(sheet, [(100, 300), (800, 300)], apart=7)
    for x in range(100, 800, 32):  # ink has run between the two lines
        cv2.line(sheet, (x + 10, 297), (x + 10, 303), INK, 2)
    [pipe] = find_pipes(marks_of(sheet))
    assert pipe.length == pytest.approx(672, abs=45)


def test_a_single_dashed_line_is_no_pipe(sheet):
    for x in range(100, 800, 32):
        cv2.line(sheet, (x, 300), (x + 20, 300), INK, 2)
    assert find_pipes(marks_of(sheet)) == []


def test_a_pipe_inside_a_painted_building_is_left_out(sheet):
    sheet[200:400, 50:900] = (225, 170, 180)
    draw_pipe(sheet, [(100, 300), (800, 300)])
    assert find_pipes(marks_of(sheet)) == []


def test_hydrants_are_told_from_smaller_dots_and_letters(sheet):
    cv2.circle(sheet, (300, 300), 20, INK, -1, cv2.LINE_AA)
    cv2.circle(sheet, (500, 300), 8, INK, -1, cv2.LINE_AA)  # a roof symbol
    cv2.rectangle(sheet, (680, 200), (720, 400), INK, -1)  # a thick letter
    cv2.circle(sheet, (300, 600), 20, (190, 50, 60), -1)  # a fire alarm box
    [dot] = find_dots(sheet, marks_of(sheet))
    assert (dot.x, dot.y) == pytest.approx((300, 300), abs=1)


def test_a_pipe_can_run_through_a_hydrant(sheet):
    draw_pipe(sheet, [(100, 300), (800, 300)])
    cv2.circle(sheet, (450, 300), 20, INK, -1, cv2.LINE_AA)
    marks = marks_of(sheet)
    assert len(find_dots(sheet, marks)) == 1
    assert len(find_pipes(marks)) == 1


def test_splitting_keeps_the_whole_length(sheet):
    draw_pipe(sheet, [(100, 300), (800, 300)])
    [pipe] = find_pipes(marks_of(sheet))
    first, second = split_pipe(pipe, 200)
    assert first.length == pytest.approx(200, abs=1)
    assert first.length + second.length == pytest.approx(pipe.length, abs=1)
