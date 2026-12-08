import pytest

from src.common.counting.model import TrackedObject


@pytest.mark.parametrize("box, expected", [
    ((100, 520, 160, 600), (130, 560)),
    ((0, 0, 10, 20), (5, 10)),
    ((1.5, 2.5, 8.0, 10.0), (4.75, 6.25)),
])
def test_bounding_box_center(box, expected):
    obj = TrackedObject(1, *box, confidence=0.95)
    assert (obj.center_x, obj.center_y) == pytest.approx(expected)
