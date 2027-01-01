from pathlib import Path

import numpy as np

from streets.labels import (
    Index,
    find_name,
    names_not_printed,
    names_on_page,
    printed_width,
    without_misspelled,
    words_of,
)

INDEX = Index.read(Path(__file__).parents[2] / "atlases/boston/streets/index/4.txt")


def test_names_are_spelled_out():
    assert words_of("E. FOURTH ST.") == ("EAST FOURTH", "Street")
    assert words_of("SAVIN HILL AV.") == ("SAVIN HILL", "Avenue")
    assert words_of("E. 4TH") == ("EAST FOURTH", None)


def test_lettering_is_matched_to_the_index():
    assert find_name("TELEGRAPH ST.", INDEX) == ("TELEGRAPH", 1.0)
    assert find_name("TELEGRAPK", INDEX)[0] == "TELEGRAPH"
    assert find_name("W. PIPE", INDEX) is None
    assert find_name("FOSTER WHARF", INDEX) is None


def test_readings_of_one_label_are_merged():
    def reading(text, turn, tall):
        corners = [[0, 0], [400, 0], [400, tall], [0, tall]]
        return {"texts": [text], "turn": turn, "corners": corners}

    page = [reading("TELEGRAPH", 0, 70), reading("TELEGRAPH", 30, 160), reading("PACIFIC?", 30, 90)]
    found = names_on_page(page, INDEX)
    assert [one["name"] for one in found] == ["TELEGRAPH"]
    assert found[0]["count"] >= 2
    assert abs(found[0]["turn"]) < 15


def test_a_printed_width_has_to_agree_with_the_map():
    assert printed_width({"50": 3, "20": 5}, 48.2) == 50
    assert printed_width({"20": 5}, 48.2) is None
    assert np.isfinite(48.2)


def page_of(*labels):
    """A page with several readings of each label, each label in a place of its own."""
    page = []
    for place, readings in enumerate(labels):
        corners = [[0, 1000 * place + y] for y in (0, 0, 50, 50)]
        page += [{"texts": [text], "turn": 0, "corners": corners} for text in readings]
    return page


def test_clear_names_are_taken_from_the_sheet_when_the_index_lacks_them():
    page = page_of(["HAWES ST.", "HAWES ST", "HAWES ST."], ["EVERETT AV."] * 3)
    assert names_not_printed(page, INDEX, set()) == ["Everett Avenue", "Hawes Street"]


def test_one_reading_is_enough_if_another_volume_lists_the_street():
    page = page_of(["MAPLE ST."])
    assert names_not_printed(page, INDEX, set()) == []
    assert names_not_printed(page, INDEX, {"Maple Street"}) == ["Maple Street"]


def test_notes_and_misread_or_partial_names_are_not_new_streets():
    notes = ["UNDER STREET."] * 3, ["BOWLING ALLEY"] * 3, ["MACHINE SHOP /ST"] * 3
    misread = ["FARBO ST.", "FARBO ST.", "FARBO ST.", "FARGO ST."]
    page = page_of(*notes, misread, ["FOURTH ST."] * 3, ["SUMMER ST."] * 3)
    assert names_not_printed(page, INDEX, set()) == []


def test_a_kind_far_along_the_street_belongs_to_the_name():
    def reading(text, x, y):
        corners = [[x, y], [x + 200, y], [x + 200, y + 50], [x, y + 50]]
        return {"texts": [text], "turn": 0, "corners": corners}

    page = [reading("HOWES", 0, 0), reading("HOWES", 3, 0), reading("AV.", 800, 5)]
    assert names_on_page(page, INDEX)[0]["kind"] == "Avenue"
    page[2] = reading("AV.", 800, 400)
    assert names_on_page(page, INDEX)[0]["kind"] is None


def test_a_word_that_several_names_share_names_none():
    assert find_name("HARBOR", INDEX) is None
    assert find_name("THOMAS", INDEX)[0] == "THOMAS PARK"


def test_another_spelling_on_the_next_sheet_is_not_a_new_street():
    index = Index.of(["Howes Avenue"], ["Hawes Street", "Maple Street"])
    places = {"HOWES": 0, "HAWES": 90, "MAPLE": 50}
    labels = [
        {"name": name, "sheet": "4-1", "point": np.array([float(x), 0])}
        for name, x in places.items()
    ]
    assert [label["name"] for label in without_misspelled(labels, index)] == ["HOWES", "MAPLE"]


def test_the_library_stamp_is_not_congress_street():
    stamp = page_of(["of Congress", "Congress", "Congress"])
    assert names_on_page(stamp, INDEX) == []
    assert [one["name"] for one in names_on_page(page_of(["CONGRESS"] * 2), INDEX)] == ["CONGRESS"]
