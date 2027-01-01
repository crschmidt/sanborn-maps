"""A small page for checking finished buildings by eye, one at a time.

It shows each building's outline on the map beside what we say about it. Answers are saved in
``data/checks.json``, tied to a point on the map. They don't change the buildings.
"""

from __future__ import annotations

import json
import random
import webbrowser
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
import shapely
from rasterio.warp import transform

from .city import Box, City, save_json_rows
from .export import LONGITUDE_LATITUDE
from .materials import Material
from .shapes import ring_points
from .stories import parse_label

PAGE = Path(__file__).with_suffix(".html")
VIEW_WIDTHS = (1.3, 2.5, 6)  # how wide each view is, for each length of the building
MIN_VIEW_M = (16, 35, 90)
MAX_IMAGE_PX = 1400
SQUARE_FEET_PER_M2 = 10.7639
FIELDS = ("shape", "material", "stories", "height", "mansard")
VERDICTS = ("right", "wrong", "unsure")
SHAPE_PROBLEMS = ("kinks", "misses part", "covers too much", "several buildings", "only a piece")


class Checker:
    """The chosen buildings, and the answers about them."""

    def __init__(self, city: City, count: int, min_area_m2: float, seed: int):
        self.city = city
        self.lock = Lock()
        features = json.loads((city.folder / "buildings.geojson").read_text())["features"]
        self.facts = [feature["properties"] for feature in features]
        globe = shapely.from_geojson([json.dumps(feature["geometry"]) for feature in features])
        self.outlines = _on_the_map(city, globe)
        self.tree = shapely.STRtree(self.outlines)
        min_sq_ft = min_area_m2 * SQUARE_FEET_PER_M2
        large = [i for i, facts in enumerate(self.facts) if facts["ground_sq_ft"] >= min_sq_ft]
        self.chosen = random.Random(seed).sample(large, min(count, len(large)))
        whole = city.map_size_m()
        self.map_px = [round(length / city.pixel_m) for length in whole]

    def _view(self, index: int, view: int) -> Box:
        left, top, right, bottom = self.outlines[index].bounds
        length = max(right - left, bottom - top)
        reach = max(VIEW_WIDTHS[view] * length, MIN_VIEW_M[view] / self.city.pixel_m) / 2
        x, y = (left + right) / 2, (top + bottom) / 2
        width, height = self.map_px
        return Box(
            max(int(x - reach), 0),
            max(int(y - reach), 0),
            min(int(x + reach), width),
            min(int(y + reach), height),
        )

    def place(self, index: int) -> tuple[float, float]:
        point = self.outlines[index].representative_point()
        return round(point.x, 1), round(point.y, 1)

    def describe(self) -> dict[str, Any]:
        """Everything the page needs, apart from the pictures."""
        saved = {(row["x"], row["y"]): row for row in self.city.read_data("checks.json", [])}
        buildings = []
        for index in self.chosen:
            boxes = [self._view(index, view) for view in range(len(VIEW_WIDTHS))]
            near = self.tree.query(shapely.box(*boxes[-1]))
            x, y = self.place(index)
            point = self.globe_point(x, y)
            buildings.append(
                {
                    "x": x,
                    "y": y,
                    "latitude": point[1],
                    "longitude": point[0],
                    "facts": self.facts[index],
                    "views": [list(box) for box in boxes],
                    "outline": _rings(self.outlines[index]),
                    "neighbors": [_rings(self.outlines[i]) for i in near if i != index],
                    "answer": saved.get((x, y)),
                }
            )
        return {
            "city": self.city.name,
            "buildings": buildings,
            "materials": [material.label for material in Material],
            "shapeProblems": SHAPE_PROBLEMS,
        }

    def globe_point(self, x: float, y: float) -> tuple[float, float]:
        east = self.city.origin_x + x * self.city.pixel_m
        north = self.city.origin_y - y * self.city.pixel_m
        longitude, latitude = transform(self.city.crs, LONGITUDE_LATITUDE, [east], [north])
        return round(longitude[0], 6), round(latitude[0], 6)

    def picture(self, number: int, view: int) -> bytes:
        box = self._view(self.chosen[number], view)
        shrink = max(1, max(box.width, box.height) // MAX_IMAGE_PX)
        image = self.city.read_small_map(box, shrink)
        _, encoded = cv2.imencode(".jpg", image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        return encoded.tobytes()

    def save(self, number: int, answer: dict[str, Any]) -> None:
        """Keep one building's answer, in place of any older one for the same spot."""
        index = self.chosen[number]
        x, y = self.place(index)
        row = {"x": x, "y": y, "checked": date.today().isoformat(), **clean_answer(answer)}
        # What was shown, since tracing the city again can change it.
        shown = self.facts[index]
        row["shown"] = {
            name: shown[name]
            for name in ("material", "stories", "basement", "height_m", "mansard")
            if name in shown
        }
        with self.lock:
            rows = self.city.read_data("checks.json", [])
            rows = [old for old in rows if (old["x"], old["y"]) != (x, y)]
            save_json_rows([*rows, row], self.city.data / "checks.json")


def clean_answer(answer: dict[str, Any]) -> dict[str, Any]:
    """Check an answer from the page. Raises ValueError if something in it makes no sense."""
    clean: dict[str, Any] = {}
    for field in FIELDS:
        verdict = answer.get(field)
        if verdict is None:
            continue
        if verdict not in VERDICTS:
            raise ValueError(f"{field} can't be {verdict!r}")
        clean[field] = verdict
    if clean.get("shape") == "wrong":
        problems = answer.get("shape_problems") or []
        clean["shape_problems"] = [name for name in SHAPE_PROBLEMS if name in problems]
    if clean.get("material") == "wrong" and answer.get("right_material"):
        clean["right_material"] = Material.from_label(answer["right_material"]).label
    if clean.get("stories") == "wrong" and answer.get("right_stories"):
        text = str(answer["right_stories"]).strip().upper().replace("½", ".5")
        parse_label(text)
        clean["right_stories"] = text
    if clean.get("height") == "wrong" and answer.get("right_height_ft"):
        clean["right_height_ft"] = float(answer["right_height_ft"])
    if answer.get("note", "").strip():
        clean["note"] = answer["note"].strip()
    return clean


def _rings(outline: shapely.Polygon) -> list[list[list[float]]]:
    return [np.round(ring, 1).tolist() for ring in ring_points(outline)]


def _on_the_map(city: City, outlines: np.ndarray) -> np.ndarray:
    """Turn longitude and latitude into map pixels."""
    points = shapely.get_coordinates(outlines)
    east, north = transform(LONGITUDE_LATITUDE, city.crs, points[:, 0], points[:, 1])
    x = (np.array(east) - city.origin_x) / city.pixel_m
    y = (city.origin_y - np.array(north)) / city.pixel_m
    return shapely.set_coordinates(outlines, np.c_[x, y])


class CheckServer(ThreadingHTTPServer):
    """Serves the page on this computer only."""

    def __init__(self, checker: Checker, port: int):
        super().__init__(("127.0.0.1", port), _Handler)
        self.checker = checker


class _Handler(BaseHTTPRequestHandler):
    server: CheckServer

    def _reply(self, body: bytes, kind: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _reply_json(self, value: Any, status: int = 200) -> None:
        self._reply(json.dumps(value).encode(), "application/json", status)

    def do_GET(self) -> None:
        match self.path.strip("/").split("/"):
            case [""]:
                self._reply(PAGE.read_bytes(), "text/html; charset=utf-8")
            case ["buildings"]:
                self._reply_json(self.server.checker.describe())
            case ["map", number, view] if self._is_known(number, view):
                self._reply(self.server.checker.picture(int(number), int(view)), "image/jpeg")
            case _:
                self._reply_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        # Other websites can't send JSON here without asking, and we never say yes.
        is_json = self.headers.get("Content-Type") == "application/json"
        match self.path.strip("/").split("/"):
            case ["answers", number] if is_json and self._is_known(number, "0"):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                try:
                    self.server.checker.save(int(number), json.loads(body))
                except (ValueError, KeyError) as error:
                    self._reply_json({"error": str(error)}, 400)
                else:
                    self._reply_json({"saved": True})
            case _:
                self._reply_json({"error": "not found"}, 404)

    def _is_known(self, number: str, view: str) -> bool:
        return (
            number.isdecimal()
            and int(number) < len(self.server.checker.chosen)
            and view.isdecimal()
            and int(view) < len(VIEW_WIDTHS)
        )

    def log_message(self, *_: Any) -> None:
        pass


def check_city(
    city: City, count: int, min_area_m2: float, seed: int, port: int, open_page: bool = True
) -> None:
    """Serve the page until Ctrl-C."""
    checker = Checker(city, count, min_area_m2, seed)
    server = CheckServer(checker, port)
    address = f"http://127.0.0.1:{server.server_port}/"
    print(f"{len(checker.chosen)} buildings to check at {address}", flush=True)
    print(f"answers go to {city.data / 'checks.json'}. Ctrl-C stops.", flush=True)
    if open_page:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
