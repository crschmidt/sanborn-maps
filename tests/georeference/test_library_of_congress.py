import io
import json

import pytest

from georeference import library_of_congress
from georeference.atlas import Atlas
from georeference.library_of_congress import pages_in_record


def record(*names):
    files = [
        [
            {"mimetype": "image/tiff", "url": f"https://example.org/03849_1900-{name}.tif"},
            {
                "mimetype": "image/jp2",
                "url": f"https://example.org/03849_1900-{name}.jp2",
                "size": 10,
                "width": 3,
                "height": 4,
            },
        ]
        for name in names
    ]
    return {"resources": [{"files": files}]}


def test_finds_the_jpeg_2000_scan_of_each_page():
    pages = pages_in_record(record("ind1", "0001"))
    assert [page.name for page in pages] == ["0001", "ind1"]
    assert pages[0].url == "https://example.org/03849_1900-0001.jp2"
    assert (pages[0].file_size, pages[0].width, pages[0].height) == (10, 3, 4)


def test_refuses_pages_with_the_same_name():
    with pytest.raises(ValueError):
        pages_in_record(record("0001", "0001"))


def test_leaves_out_the_outline_copies_of_sheets(tmp_path, monkeypatch):
    reply = io.BytesIO(json.dumps(record("0001", "0001s", "0002")).encode())
    monkeypatch.setattr(library_of_congress, "_open", lambda _: reply)
    atlas = Atlas(tmp_path, "", "", "", 0, (), (), None, None, skip_pages_ending="s")
    assert [page.name for page in library_of_congress._find_pages(atlas)] == ["0001", "0002"]
