"""Map the hydrants and water pipes that an atlas draws in its streets.

    python -m water search atlases/boston   find dots and pipes on every scan
    python -m water read atlases/boston     read the lettering along the pipes
    python -m water save atlases/boston     join the sheets and write the GeoJSON files
    python -m water train atlases/boston    train the letter readers again, after adding labels

The sheets come from the city's ``map`` and ``volumes`` folders. The results go into its ``water``
folder, where ``work`` holds the progress. ``search`` and ``read`` skip the sheets that are done.
``by_hand.json`` has the dots that were judged by eye, by name: L, B, P, unknown or not.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import shapely

from georeference.atlas import Atlas

from .city import City, MapPaint, find_hydrants, find_mains, gather_labels, read_labels
from .export import (
    LINK_NOTE,
    NOTE,
    hydrant_features,
    link_features,
    main_features,
    write_geojson,
)
from .letters import SEEDS, load_networks, save_networks, train
from .links import Streets, find_links
from .merge import merge_hydrants, merge_mains
from .sheets import look_through

MODEL = Path(__file__).parent / "model"
THREADS = 2


def _read(city: City) -> None:
    ocr = city.folder / "ocr"
    if not ocr.exists():
        source = Path(__file__).with_name("ocr.swift")
        subprocess.run(["swiftc", "-O", str(source), "-o", str(ocr)], check=True)
    read_labels(city, ocr)


def _train(city: City) -> None:
    """Train on the saved labels, after adding this city's from by_hand.json."""
    with np.load(MODEL / "labels.npz") as saved:
        crops, labels, names = saved["crops"], saved["label"], saved["dot"]
    more_crops, more_labels, more_names = gather_labels(city)
    if more_names:
        kept = ~np.isin(names, more_names)
        crops = np.concatenate([crops[kept], more_crops])
        labels = np.concatenate([labels[kept], more_labels])
        names = np.concatenate([names[kept], more_names])
        np.savez_compressed(MODEL / "labels.npz", crops=crops, label=labels, dot=names)
    print(f"{len(more_names)} labels from by_hand.json, {len(labels)} in all", flush=True)
    save_networks(MODEL, [train(crops, labels, seed) for seed in SEEDS])


def _save(city: City, out: Path) -> None:
    atlas = city.atlas
    found = find_hydrants(city, load_networks(MODEL))
    hydrants = merge_hydrants(found, city.owners(np.array([each.place for each in found])))
    print(f"{len(hydrants)} hydrants, from {len(found)} on the sheets", flush=True)
    distances = city.from_streets([shapely.Point(each.place) for each in hydrants])
    features = hydrant_features(hydrants, distances)
    write_geojson(out / "hydrants.geojson", NOTE, atlas.crs, features)

    pieces = find_mains(city)
    middles = np.array([each.line.interpolate(0.5, normalized=True).coords[0] for each in pieces])
    mains = merge_mains(pieces, city.owners(middles))
    print(f"{len(mains)} pipes, from {len(pieces)} on the sheets", flush=True)
    features = main_features(mains, city.from_streets([each.line.centroid for each in mains]))
    write_geojson(out / "pipes.geojson", NOTE, atlas.crs, features)

    links = find_links(mains, Streets(city.streets), MapPaint(atlas).blocks)
    print(f"{len(links)} links", flush=True)
    write_geojson(out / "links.geojson", LINK_NOTE, atlas.crs, link_features(links, mains))


def main(arguments: list[str]) -> None:
    cv2.setNumThreads(THREADS)
    if len(arguments) != 2 or arguments[0] not in ("search", "read", "save", "train"):
        sys.exit(__doc__)
    command, folder = arguments[0], Path(arguments[1])
    city = City(Atlas.load(folder / "map"), folder / "water" / "work")
    if command == "search":
        look_through(city.atlas, city.marks)
    elif command == "read":
        _read(city)
    elif command == "train":
        _train(city)
    else:
        _save(city, folder / "water")


if __name__ == "__main__":
    main(sys.argv[1:])
