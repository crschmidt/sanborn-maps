"""Trace the streets of one volume of a city's atlas.

    python -m streets read atlases/boston 4    read the lettering on every sheet of volume 4
    python -m streets trace atlases/boston 4   trace the streets and write streets-4.geojson

Both keep what is finished in the city's ``streets/work`` folder, so they can be stopped and started
again.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

from .pages import read_volume
from .sections import build


def main() -> None:
    commands = {"read": read_volume, "trace": build}
    if len(sys.argv) != 4 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    cv2.setNumThreads(1)
    commands[sys.argv[1]](Path(sys.argv[2]), sys.argv[3])


if __name__ == "__main__":
    main()
