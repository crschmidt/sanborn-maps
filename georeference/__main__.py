"""The command line: ``python -m georeference COMMAND ATLAS``."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from .atlas import Atlas
from .check import check_atlas
from .draw import draw_atlas
from .join import join_atlas
from .library_of_congress import download_atlas
from .look import draw_close, draw_review, draw_scan
from .place import find_atlas, fit_atlas
from .points import draw_points
from .view import view_atlas

FOR_ALL_VOLUMES = {"download", "join", "view"}  # commands for a map of several volumes


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m georeference", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name: str, run: Callable[..., None], summary: str) -> argparse.ArgumentParser:
        """Add a command. ``run`` gets the atlas, and then the command's other arguments."""
        command = commands.add_parser(name, help=summary, description=summary)
        command.add_argument(
            "atlas", type=Atlas.load, help="the atlas map folder, like atlases/somerville/map"
        )
        command.set_defaults(run=run)
        return command

    add("download", download_atlas, "download the scans, skipping any that are already here")
    scan = add("scan", draw_scan, "draw a scan with rulers, to read positions from")
    scan.add_argument("sheet")
    scan.add_argument(
        "area", nargs="*", type=int, help="left, top, right and bottom, for just a part of it"
    )
    find = add("find", find_atlas, "find about where each sheet goes, skipping any already found")
    find.add_argument("again", nargs="*", metavar="SHEET", help="a sheet to find again")
    review = add("review", draw_review, "draw where the sheets were found, twelve to a picture")
    review.add_argument("names", nargs="*", metavar="SHEET", help="only draw these")
    add("points", draw_points, "make a page to check the positions that were read by eye")
    add("fit", fit_atlas, "match, fit and bend all the sheets, once they have been found")
    add("check", check_atlas, "measure how far off the sheets are, and look for any that slid")
    add("draw", draw_atlas, "draw the placed sheets under today's buildings")
    close = add("close", draw_close, "draw every sheet that reaches one spot")
    close.add_argument("sheet")
    close.add_argument("x", type=float, help="the spot, in pixels of this sheet's scan")
    close.add_argument("y", type=float)
    close.add_argument("--meters", type=float, default=120, help="how wide a spot (default 120)")
    join = add("join", join_atlas, "join the placed sheets into one map, cut along the streets")
    join.add_argument(
        "--keep", action="store_true", help="keep the drawn tiles, to only draw changes next time"
    )
    view = add("view", view_atlas, "look at the joined map in a browser, under today's buildings")
    view.add_argument("--port", type=int, default=8020)
    view.add_argument("--no-open", dest="open_page", action="store_false", help="only serve it")

    arguments = vars(parser.parse_args())
    if len(arguments.get("area", [])) not in (0, 4):
        parser.error("an area needs four numbers: left, top, right and bottom")
    command = arguments.pop("command")
    if arguments["atlas"].volumes and command not in FOR_ALL_VOLUMES:
        parser.error(f"{command} works on one volume at a time: give it the volume's folder")
    arguments.pop("run")(**arguments)


if __name__ == "__main__":
    main()
