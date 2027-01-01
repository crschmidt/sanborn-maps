"""Story numbers and the heights they stand for."""

import pytest

from buildings.materials import Material
from buildings.stories import Stories


@pytest.mark.parametrize(
    ("text", "count", "basement"),
    [("1", 1, False), ("2.5", 2.5, False), ("3B", 3, True), ("2.5B", 2.5, True), ("12B", 12, True)],
)
def test_reads_and_writes_story_numbers(text, count, basement):
    stories = Stories.parse(text)
    assert stories == Stories(count, basement)
    assert str(stories) == text


@pytest.mark.parametrize("text", ["", "B", "2½B", "123", "2.7", "2b"])
def test_rejects_anything_else(text):
    with pytest.raises(ValueError, match="not a story number"):
        Stories.parse(text)


@pytest.mark.parametrize(
    ("text", "material", "height_m"),
    [
        ("1", Material.WOOD, 3.8),  # 0.6 to the first floor + 3.2
        ("2.5", Material.WOOD, 8.5),  # one more full story (3.0) and a half story (1.7)
        ("2.5B", Material.WOOD, 9.1),  # the first floor is 0.6 higher over a basement
        ("3", Material.BRICK, 11.2),  # taller stories: 4.0 + 3.3 + 3.3
    ],
)
def test_height(text, material, height_m):
    assert Stories.parse(text).height_m(material) == height_m
