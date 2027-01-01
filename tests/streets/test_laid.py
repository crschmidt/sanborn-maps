import numpy as np

from streets.laid import Laid, barriers_in


def page(left=0, top=1000, size=1000):
    return Laid(np.zeros((size, size), np.uint8), left, top)


def test_a_curb_that_one_page_hides_comes_from_another():
    title, drawn = page(), page()
    title.barrier[400:420, 300:500] = 1
    drawn.barrier[600, :] = 1
    together = np.max(barriers_in([title, drawn], (0, 0, 200, 200)), axis=0)
    assert together[600].all()


def test_notes_on_one_page_do_not_cover_the_buildings_of_another():
    notes, block = page(), page()
    notes.barrier[500, 400:600] = 1
    block.barrier[510:600, 400:600] = 2
    together = np.max(barriers_in([notes, block], (0, 0, 200, 200)), axis=0)
    assert not together[500, 400:600].any()
    assert together[550, 500]


def test_pages_line_up_on_the_ground():
    laid = page(left=100, top=900, size=100)
    laid.barrier[0, 0] = 1
    (part,) = barriers_in([laid], (10, 170, 30, 190))
    assert part[50, 50] == 1
    assert part.sum() == 1


def test_a_page_is_kept_in_a_file(tmp_path):
    laid = page(left=3, top=7, size=5)
    laid.save(tmp_path / "4-1.npz")
    again = Laid.load(tmp_path / "4-1.npz")
    assert (again.left, again.top) == (3, 7)
