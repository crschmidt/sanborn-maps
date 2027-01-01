"""Turn what was read on the sheets into street names and widths on the ground."""

from __future__ import annotations

import difflib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from georeference.atlas import Atlas
from georeference.sheets import usable_page

KINDS = {
    "ST": "Street", "AV": "Avenue", "AVE": "Avenue", "PL": "Place", "CT": "Court", "SQ": "Square",
    "TER": "Terrace", "RD": "Road", "PK": "Park", "EXT": "Extension",
}  # fmt: skip
WORDS = {"Street", "Avenue", "Place", "Court", "Square", "Terrace", "Road", "Alley", "Extension"}
SIDES = {"E": "EAST", "W": "WEST", "N": "NORTH", "S": "SOUTH", "MT": "MOUNT", "ST": "SAINT"}
NUMBERS = {
    "1ST": "FIRST", "2ND": "SECOND", "2D": "SECOND", "3RD": "THIRD", "3D": "THIRD",
    "4TH": "FOURTH", "5TH": "FIFTH", "6TH": "SIXTH", "7TH": "SEVENTH", "8TH": "EIGHTH",
    "9TH": "NINTH",
}  # fmt: skip
NOT_STREETS = {
    "ROXBURY",
    "SOUTH BOSTON",
    "BOSTON MASS",
    "PIPE",
    "PIPES",
    "BOSTON VOL",
    "SCALE",
    "FEET",
    "FLATS",
    "VACANT",
    "DWELLING",
}
# Part of the title in the corner of every page, in large letters. Some are streets too.
DISTRICTS = {"DORCHESTER", "ROXBURY", "BOSTON", "BRIGHTON", "CHARLESTOWN", "WEST ROXBURY"}
TITLE = 115  # scan pixels
SAME_PLACE = 95  # scan pixels between two readings of one label
# On the sheets, the kind of a street is always shortened. Spelled out, as in "Bowling Alley" or
# "Under Street", it is a note.
LABEL = re.compile(r"[A-Z][A-Z.' -]* (ST|AVE?|PL|CT|SQ|TER|RD|R'D|PK)\.?")
CLEAR = 3  # readings that a name needs if the volume's index doesn't have it
KIND_AHEAD = 1500  # scan pixels: how far after a name its ST. or AV. can stand
SAME_LINE = 40  # scan pixels
LOOKALIKE, NEARBY = 0.75, 150.0  # how alike two names are, and meters between their labels
SHORTEST = 30  # scan pixels: lettering lower than this is not a street name


def words_of(name: str) -> tuple[str, str | None]:
    """A street's own name in capitals, and its kind: E. 4TH ST. is EAST FOURTH and Street."""
    words = re.sub(r"[^A-Z0-9 ]", "", name.upper().replace(".", " ").replace("-", " ")).split()
    kind = None
    long = {word.upper(): word for word in WORDS}
    while len(words) > 1 and (words[-1] in KINDS or words[-1] in long):
        last = words.pop()
        kind = KINDS.get(last) or long[last]
    if words and len(words) > 1 and words[0] in SIDES:
        words[0] = SIDES[words[0]]
    return " ".join(NUMBERS.get(word, word) for word in words), kind


@dataclass(eq=False)  # so that results can be cached for each index
class Index:
    """Street names by their own names in capitals: the printed ones, and more from the sheets."""

    printed: dict[str, list[str]]
    added: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def of(cls, names: list[str], added: list[str] = ()) -> Index:
        groups = []
        for some in (names, added):
            groups.append({})
            for name in some:
                groups[-1].setdefault(words_of(name)[0], []).append(name)
        return cls(*groups)

    @classmethod
    def read(cls, file: Path) -> Index:
        return cls.of(file.read_text(encoding="utf-8").splitlines())

    def __contains__(self, own: str | None) -> bool:
        return own in self.printed or own in self.added

    def __iter__(self):
        return iter({**self.printed, **self.added})

    def names(self, own: str) -> list[str]:
        return self.printed.get(own, []) + self.added.get(own, [])

    def all_printed(self) -> list[str]:
        return [name for names in self.printed.values() for name in names]

    def prints(self, name: str) -> bool:
        return name in self.printed.get(words_of(name)[0], [])


def _find_part(own: str, index: Index) -> tuple[str, float] | None:
    """The street that a part of its name stands for."""
    # E. FOURTH may be read without its E, and FOURTH without its TH.
    for side in ("EAST ", "WEST "):
        if own.startswith(side) and own[5:] in index:
            return own[5:], 0.97
    # Words far apart are read one by one. THOMAS is enough for THOMAS PARK.
    # HARBOR is not: it can be from HARBOR VIEW or OLD HARBOR.
    begun = [name for name in index if f" {own} " in f" {name} "]
    if (
        len(begun) == 1
        and begun[0].startswith(own)
        and len(own) >= 5
        and own not in ("EAST", "WEST", "MOUNT", "SAINT")
    ):
        return begun[0], 0.95
    return None


@cache
def find_name(text: str, index: Index) -> tuple[str, float] | None:
    """The street in the index that some lettering names, and how alike they are.

    Streets with one letter for a name are left out: single letters are all over the map.
    """
    own, _ = words_of(text)
    if own in NOT_STREETS or len(own) < 3 or own.endswith("WHARF"):
        return None
    if own in index:
        return own, 1.0
    # The E. or W. may stand too far away to be read with FOURTH.
    if len(own) >= 5 and any(f"{side} {own}" in index for side in ("EAST", "WEST")):
        return own, 1.0
    partial = _find_part(own, index)
    if partial:
        return partial
    letters = re.sub("[^A-Z]", "", own)
    if len(letters) < 4 or len(letters) < 0.7 * len(own.replace(" ", "")):
        return None
    close = difflib.get_close_matches(own, index, 1, 0.82)
    return (close[0], difflib.SequenceMatcher(None, own, close[0]).ratio()) if close else None


def _merge(readings: list[dict]) -> list[dict]:
    """One label from the readings of it at several turns."""
    labels: list[dict] = []
    for one in sorted(readings, key=lambda one: -one["alike"] * min(len(one["name"]), 8)):
        for label in labels:
            if np.hypot(*(one["middle"] - label["middle"])) < max(SAME_PLACE, 0.3 * one["long"]):
                label["readings"].append(one)
                break
        else:
            labels.append({"middle": one["middle"], "readings": [one]})
    merged = []
    for label in labels:
        votes = Counter()
        for one in label["readings"]:
            votes[one["name"]] += one["alike"] * (1 + len(one["name"]) / 10)
        name = votes.most_common(1)[0][0]
        best = max(one["alike"] for one in label["readings"] if one["name"] == name)
        if len(label["readings"]) < 2 and (best < 0.97 or len(name) < 5):
            continue  # read at only one turn, and poorly
        kinds = Counter(one["kind"] for one in label["readings"] if one["kind"])
        level = sorted((one for one in label["readings"]), key=lambda one: one["tall"])
        turn, tall = level[0]["turn"], level[0]["tall"]
        other = next((one for one in level if abs(one["turn"] - turn) == 30), None)
        if other:  # the lettering's own slope lies between the two turns that read it flattest
            first, second = tall - 0.75 * tall, other["tall"] - 0.75 * tall
            turn += (other["turn"] - turn) * max(0, first) / max(1, first + second)
        merged.append(
            {"name": name, "kind": kinds.most_common(1)[0][0] if kinds else None,
             "middle": level[0]["middle"], "turn": turn, "tall": tall,
             "count": len(label["readings"]), "alike": best}
        )  # fmt: skip
    return merged


def names_on_page(text: list[dict], index: Index) -> list[dict]:
    """The street names among a page's text, in scan pixels."""
    found = []
    for one in text:
        corners = np.array(one["corners"])
        long, tall = np.hypot(*(corners[1] - corners[0])), np.hypot(*(corners[3] - corners[0]))
        if tall < SHORTEST or tall > 130 + 0.75 * long:
            continue
        for reading in one["texts"]:
            if sum(map(str.islower, reading)) > sum(map(str.isupper, reading)):
                continue  # not a street: they are in capitals. "Library of Congress" is stamped on
            match = find_name(reading, index)
            if match and not (match[0] in DISTRICTS and tall > TITLE):
                found.append(
                    {
                        "name": match[0],
                        "alike": match[1],
                        "kind": words_of(reading)[1],
                        "middle": corners.mean(axis=0),
                        "long": long,
                        "tall": tall,
                        "turn": one["turn"],
                    }
                )
                break
    labels = _merge(found)
    _find_kinds(labels, text)
    return labels


def _find_kinds(labels: list[dict], text: list[dict]) -> None:
    """Give names without a kind the ST. or AV. that stands by itself farther along the street."""
    alone = []
    for one in text:
        kind = KINDS.get(one["texts"][0].upper().strip(" .,"))
        if kind:
            alone.append((kind, np.mean(one["corners"], axis=0)))
    for label in labels:
        turn = np.radians(-label["turn"])
        ahead = np.array([np.cos(turn), np.sin(turn)])
        best = KIND_AHEAD
        for kind, middle in alone:
            apart = middle - label["middle"]
            along, aside = apart @ ahead, abs(apart @ [-ahead[1], ahead[0]])
            # The turn is only known roughly, so the line gets wider farther along.
            if label["kind"] is None and 0 < along < best and aside < SAME_LINE + 0.08 * along:
                best, label["far_kind"] = along, kind
    for label in labels:
        label["kind"] = label["kind"] or label.pop("far_kind", None)


def without_misspelled(labels: list[dict], index: Index) -> list[dict]:
    """Leave out names from the sheets that are a printed name, spelled wrong on the next sheet.

    Howes Avenue is HAWES ST. on the sheet beside it.
    """
    kept = []
    for label in labels:
        if label["name"] not in index.printed and any(
            other["name"] in index.printed
            and np.hypot(*(other["point"] - label["point"])) < NEARBY
            and difflib.SequenceMatcher(None, other["name"], label["name"]).ratio() >= LOOKALIKE
            for other in labels
        ):
            print("another spelling of a name nearby:", label["name"], label["sheet"], flush=True)
            continue
        kept.append(label)
    return kept


def _by_place(text: list[dict]) -> list[list[str]]:
    """The best readings on a page, in one list for each place."""
    places: list[tuple[np.ndarray, list[str]]] = []
    for one in text:
        corners = np.array(one["corners"])
        if np.hypot(*(corners[3] - corners[0])) < SHORTEST:
            continue
        middle = corners.mean(axis=0)
        near = (found for place, found in places if np.hypot(*(middle - place)) < SAME_PLACE)
        readings = next(near, None)
        if readings is None:
            places.append((middle, readings := []))
        readings.append(one["texts"][0])
    return [readings for _, readings in places]


def _clearest(readings: list[str]) -> tuple[str, int] | None:
    """The full name that most readings of one label agree on, and how many do."""
    votes = Counter()
    for reading in readings:
        own, kind = words_of(reading.replace("'", ""))
        if LABEL.fullmatch(reading.strip().upper()) and len(own) >= 4 and kind:
            votes[f"{own.title()} {kind}"] += 1
    return votes.most_common(1)[0] if votes else None


def names_not_printed(text: list[dict], index: Index, elsewhere: set[str]) -> list[str]:
    """Streets lettered on a page that the volume's index leaves out.

    Each has to be read clearly at several turns, or once if the index of another volume has it. A
    place where some reading matches the index is a misread name instead.
    """
    found = set()
    for readings in _by_place(text):
        clearest = _clearest(readings)
        if clearest is None:
            continue
        name, count = clearest
        own, _ = words_of(name)
        matches = [match for match in (find_name(one, index) for one in readings) if match]
        if any(match[0] != own for match in matches) or index.prints(name):
            continue
        if any(f" {name} " in f" {known} " for known in index.all_printed()):
            continue  # part of a longer name, such as East Fourth Street
        if count >= CLEAR or name in elsewhere:
            found.add(name)
    return sorted(found)


def place_labels(
    atlas: Atlas, volume: str, sheet: str, position, folder: Path, index: Index
) -> tuple[list[dict], list[dict]]:
    """A sheet's street names and printed widths, on the ground."""
    page = json.loads((folder / f"{volume}-{atlas.page(sheet).name}.json").read_text())
    usable = cv2.resize(usable_page(atlas, sheet), None, fx=0.1, fy=0.1) > 127
    names = names_on_page(page["text"], index)
    widths = [{**one, "middle": np.array(one["scan"], float)} for one in page["widths"]]

    def on_sheet(one: dict) -> bool:
        x, y = (one["middle"] / 10).astype(int)
        return 0 <= y < usable.shape[0] and 0 <= x < usable.shape[1] and bool(usable[y, x])

    names, widths = filter(on_sheet, names), filter(on_sheet, widths)
    placed = []
    for group in (list(names), list(widths)):
        out = []
        if group:
            middles = np.array([one["middle"] for one in group])
            turns = np.radians([-one.get("turn", 0) for one in group])
            ahead = middles + 200 * np.column_stack([np.cos(turns), np.sin(turns)])
            ground, beyond = position.to_ground(middles), position.to_ground(ahead)
            for one, point, other in zip(group, ground, beyond):
                way = float(np.degrees(np.arctan2(*(other - point)[::-1])) % 180)
                kept = {key: value for key, value in one.items() if key not in ("middle", "scan")}
                out.append({**kept, "point": point, "way": way, "sheet": f"{volume}-{sheet}"})
        placed.append(out)
    return placed[0], placed[1]


def printed_width(votes: dict[str, float], feet: float) -> int | None:
    """The printed number that the readings and the measured width agree on."""
    near = {
        int(number): count
        for number, count in votes.items()
        if abs(int(number) - feet) <= max(4, 0.1 * feet)
    }
    return max(near, key=near.get) if near else None
