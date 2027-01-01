"""The command line: ``python -m buildings COMMAND CITY``. Training doesn't need a city."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from .assemble import assemble_city
from .check import check_city
from .city import City
from .export import export_city
from .feet import read_feet, train_feet_reader
from .figures import find_city_figures
from .mansards import read_mansards, train_mansard_reader
from .measure import measure_city
from .notes import collect_notes, crop_buildings
from .plan import plan_city
from .reader import read_city, test_training, train_readers, train_upright_readers
from .review import draw_view, list_missed, make_review_sheets, save_answers
from .trace import trace_city

STEPS: dict[str, tuple[Callable[[City], None], str]] = {
    "plan": (plan_city, "1. split the map into windows that never cut a building"),
    "trace": (trace_city, "2. outline every building part (the slow step)"),
    "measure": (measure_city, "3. check how much of each outline is inked"),
    "figures": (find_city_figures, "4. cut out the ink that might be a story number"),
    "read": (read_city, "5. read the story numbers"),
    "mansards": (read_mansards, "6. find the marks for French roofs"),
    "feet": (read_feet, "7. read the heights that are written in feet"),
    "assemble": (assemble_city, "8. combine outlines, numbers and corrections"),
    "export": (export_city, "9. write the GeoJSON, totals and web data"),
}
OTHER_COMMANDS: dict[str, tuple[Callable[[City], None], str]] = {
    "crop-notes": (crop_buildings, "cut out large buildings, to search for written heights"),
    "collect-notes": (collect_notes, "list the written heights that ocr.swift found"),
    "missed": (list_missed, "list areas of building color that nothing covers"),
}
TRAINING_COMMANDS: dict[str, tuple[Callable[[], None], str]] = {
    "train": (train_readers, "train the number reader that most cities share"),
    "train-upright": (
        train_upright_readers,
        "train the one for cities that know how their sheets were turned",
    ),
    "train-mansards": (train_mansard_reader, "train the network that finds French roofs"),
    "train-feet": (train_feet_reader, "train the network that reads heights in feet"),
    "test-training": (test_training, "train on part of the labels and test on the rest"),
}
# The file or folder each step leaves behind. `build` skips the steps that are already done.
FINISHED_FILES = {
    "plan": "plan",
    "measure": "appearance.pkl",
    "read": "readings.npz",
    "mansards": "mansards.pkl",
    "feet": "feet.pkl",
}


def build(city: City) -> None:
    """Run every step, skipping work that is already done."""
    city.download_map()
    for name, (step, _) in STEPS.items():
        finished = FINISHED_FILES.get(name)
        if finished and (city.work / finished).exists():
            print(f"{name}: already done")
            continue
        print(f"{name}:")
        step(city)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m buildings", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name: str, summary: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=summary, description=summary)
        command.add_argument(
            "city", type=City.load, help="the buildings folder, such as atlases/cambridge/buildings"
        )
        return command

    add("build", "run steps 1 to 9, skipping any that are done")
    for name, (_, summary) in (STEPS | OTHER_COMMANDS).items():
        add(name, summary)
    for name, (_, summary) in TRAINING_COMMANDS.items():
        commands.add_parser(name, help=summary, description=summary)
    review = add("review", "draw sheets of parts whose number is missing or doubtful")
    review.add_argument("--min-area", type=float, default=14, metavar="M2", help="default: 14")
    answer = add("answer", "save story numbers read from a review sheet")
    answer.add_argument("sheet", type=int)
    answer.add_argument("answers", nargs="+", metavar="CROP=STORIES", help="12=2.5B or 12=none")
    check = add("check", "open a page for checking finished buildings by eye")
    check.add_argument("--count", type=int, default=10, help="how many buildings (default: 10)")
    check.add_argument("--min-area", type=float, default=14, metavar="M2", help="default: 14")
    check.add_argument("--seed", type=int, default=1, help="another number picks other buildings")
    check.add_argument("--port", type=int, default=8050, help="default: 8050")
    check.add_argument("--no-open", action="store_true", help="don't open a browser")
    view = add("view", "draw the outlines over part of the map")
    for name in ("x", "y", "width"):
        view.add_argument(name, type=float, help="meters, from the map's top left corner")
    return parser.parse_args()


def main() -> None:
    arguments = _parse_arguments()
    if arguments.command in TRAINING_COMMANDS:
        train, _ = TRAINING_COMMANDS[arguments.command]
        train()
        return
    city: City = arguments.city
    match arguments.command:
        case "build":
            build(city)
        case "review":
            make_review_sheets(city, arguments.min_area)
        case "answer":
            save_answers(city, arguments.sheet, arguments.answers)
        case "check":
            check_city(
                city,
                arguments.count,
                arguments.min_area,
                arguments.seed,
                arguments.port,
                open_page=not arguments.no_open,
            )
        case "view":
            draw_view(city, arguments.x, arguments.y, arguments.width)
        case command:
            step, _ = (STEPS | OTHER_COMMANDS)[command]
            step(city)


if __name__ == "__main__":
    main()
