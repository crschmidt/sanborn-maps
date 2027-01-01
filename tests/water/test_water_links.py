"""Links between drawn pipes are only made where direction and size agree."""

import numpy as np
from shapely.geometry import LineString

from water.links import Streets, find_links
from water.merge import Main

NO_STREETS = Streets([("Far Street", np.array([[5000.0, 5000], [5100, 5000]]))])


def main(points, size, service="ordinary"):
    return Main(LineString(points), size, service if size else None, 0.9, "", 6, 1, "1-1")


def links(mains, streets=NO_STREETS, blocked=lambda line: False):
    return find_links(mains, streets, blocked)


def test_facing_ends_with_one_size_are_linked():
    [link] = links([main([(0, 0), (20, 0)], 6), main([(100, 1), (120, 1)], 6)])
    assert link.size == 6
    assert list(link.line.coords) == [(20, 0), (100, 1)]


def test_other_sizes_and_services_are_not():
    assert not links([main([(0, 0), (20, 0)], 6), main([(100, 0), (120, 0)], 8)])
    fire = main([(100, 0), (120, 0)], 12, "fire service")
    assert not links([main([(0, 0), (20, 0)], 12), fire])


def test_an_unread_size_is_no_agreement_over_a_long_gap():
    assert not links([main([(0, 0), (20, 0)], 6), main([(100, 0), (120, 0)], None)])


def test_a_size_carries_over_a_street_corner():
    row = [
        main([(0, 0), (20, 0)], 6),
        main([(28, 0), (40, 0)], None),
        main([(100, 0), (120, 0)], 6),
    ]
    assert [link.size for link in links(row)] == [6, 6]


def test_a_link_never_skips_a_main_of_another_size():
    row = [main([(0, 0), (20, 0)], 6), main([(60, 0), (80, 0)], 8), main([(120, 0), (140, 0)], 6)]
    assert not links(row)


def test_mains_around_a_corner_are_not_linked():
    assert not links([main([(0, 0), (20, 0)], 6), main([(60, 40), (60, 60)], 6)])


def test_buildings_block_a_link():
    pair = [main([(0, 0), (20, 0)], 6), main([(100, 0), (120, 0)], 6)]
    assert not links(pair, blocked=lambda line: True)


def test_a_curved_street_shows_the_way():
    turn = np.linspace(0, np.pi / 2, 30)
    arc = np.column_stack([100 * np.sin(turn), 100 * np.cos(turn)])
    streets = Streets([("Curved Street", arc)])
    near, far = arc[:6] + [0, 2], arc[20:] + [2, 0]
    [link] = links([main(near, 6), main(far, 6)], streets)
    assert link.follows == "street"
    middle = np.array(link.line.interpolate(0.5, normalized=True).coords[0])
    assert abs(np.hypot(*middle) - 102) < 1.5


def test_a_link_follows_the_nearest_of_two_streets():
    def curve(aside):
        angles = np.linspace(0, np.pi / 2, 20)
        return np.column_stack([np.sin(angles), 1 - np.cos(angles)]) * 60 + [0, aside]

    mains = [main([(-30, 0), (0, 0)], 6), main([(60, 60), (60, 90)], 6)]
    for names in (("A", "B"), ("B", "A")):
        streets = Streets([(names[0], curve(0)), (names[1], curve(-5))])
        [link] = links(mains, streets)
        middle = link.line.interpolate(0.5, normalized=True)
        assert LineString(curve(0)).distance(middle) < 0.5
