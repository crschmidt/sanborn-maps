"""The page for checking positions that were read by eye."""

import numpy as np
import pytest

from georeference import points
from georeference.ground import Placement


@pytest.mark.parametrize("turn", [0, 90, 200])
def test_the_spot_is_in_the_middle_with_north_up(turn):
    scan = np.full((3000, 3000, 3), 255, np.uint8)
    spot = (1700, 1200)
    turned = Placement.from_middle(np.zeros(2), turn, 0.05, np.array(spot))
    # A dark block 20 m north of the spot
    x, y = np.round(turned.to_scan(np.array([0, 20]))).astype(int)
    scan[y - 60 : y + 60, x - 60 : x + 60] = 0

    picture = points._cut_out(scan, spot, turned, around=90)

    rows, columns = np.nonzero(picture.max(axis=2) < 60)
    meters = 90 / points.PICTURE
    assert (points.PICTURE / 2 - rows.mean()) * meters == pytest.approx(20, abs=0.5)
    assert (columns.mean() - points.PICTURE / 2) * meters == pytest.approx(0, abs=0.5)
