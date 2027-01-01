"""Reading what is drawn on the sheets."""

from types import SimpleNamespace

import numpy as np
import pytest

from georeference import sheets


def test_a_page_being_saved_is_not_read(tmp_path, monkeypatch):
    """An inset and its main sheet are on one page, and may be read at the same moment."""
    atlas = SimpleNamespace(
        work=tmp_path,
        paint_color=14,
        paper_color=None,
        page=lambda name: SimpleNamespace(name="0069"),
    )
    scan = np.full((400, 400, 3), 230, np.uint8)
    monkeypatch.setattr(sheets, "read_scan", lambda atlas, name: scan)
    save = np.savez_compressed

    def stop_halfway(file, **pictures):
        file.write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(np, "savez_compressed", stop_halfway)
    with pytest.raises(KeyboardInterrupt):
        sheets._read_pictures(atlas, "69")

    monkeypatch.setattr(np, "savez_compressed", save)
    paint, ink = sheets._read_pictures(atlas, "69b")
    again = sheets._read_pictures(atlas, "69")
    assert np.array_equal(paint, again[0]) and np.array_equal(ink, again[1])
