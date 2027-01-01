"""What the colors on a Sanborn map stand for."""

from enum import IntEnum


class Material(IntEnum):
    """Building materials. Zero in an image of materials means no building color."""

    WOOD = 1  # yellow
    BRICK = 2  # pink
    SPECIAL = 3  # green
    STONE = 4  # blue
    FIREPROOF = 5  # tan
    IRON = 6  # gray

    @property
    def label(self) -> str:
        return self.name.lower()

    @classmethod
    def from_label(cls, label: str) -> "Material":
        return cls[label.upper()]


MASONRY = frozenset({Material.BRICK, Material.STONE, Material.FIREPROOF, Material.IRON})
