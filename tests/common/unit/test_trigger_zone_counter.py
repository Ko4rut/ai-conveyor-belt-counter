import pytest

from configs.common.counting import CountingConfig
from src.common.counting.counter import TriggerZoneCounter
from src.common.counting.model import TrackedObject


@pytest.fixture
def counter():
    return TriggerZoneCounter(CountingConfig(line_y=550, trigger_buffer=40, belt_divider=540))


def lemon(track_id, cx=100, cy=570):
    """Tạo box giả lập 20 x 20 với tâm cho trước."""
    return TrackedObject(track_id, cx - 10, cy - 10, cx + 10, cy + 10, 0.95)


def assert_counts(counter, a, b, ids):
    assert counter.count_a == a
    assert counter.count_b == b
    assert counter.total == a + b
    assert counter.counted_ids == ids


def test_initial_state_and_empty_frame(counter):
    assert_counts(counter, 0, 0, set())
    counter.update([])
    assert_counts(counter, 0, 0, set())


@pytest.mark.parametrize("cy, expected", [
    (549, False), (550, False), (550.5, True), (570, True),
    (589.5, True), (590, False), (591, False),
])
def test_trigger_zone_boundaries(counter, cy, expected):
    # Hai biên của vùng đếm bị loại trừ theo logic hiện tại.
    obj = lemon(1, cy=cy)
    assert counter.is_in_trigger_zone(obj) is expected
    counter.update([obj])
    assert_counts(counter, int(expected), 0, {1} if expected else set())


@pytest.mark.parametrize("cx, a, b", [
    (539.5, 1, 0), (540, 0, 1), (540.5, 0, 1),
])
def test_lane_divider_boundary(counter, cx, a, b):
    counter.update([lemon(1, cx=cx)])
    assert_counts(counter, a, b, {1})


def test_multiple_objects_in_one_frame(counter):
    counter.update([lemon(1), lemon(2, cx=700), lemon(3, cy=100), lemon(4)])
    assert_counts(counter, 2, 1, {1, 2, 4})


def test_same_id_in_one_frame_counted_once(counter):
    counter.update([lemon(1), lemon(1)])
    assert_counts(counter, 1, 0, {1})


def test_same_id_across_frames_counted_once(counter):
    for cy in (560, 565, 580):
        counter.update([lemon(1, cy=cy)])
        assert_counts(counter, 1, 0, {1})


def test_object_enters_zone_after_outside_frames(counter):
    counter.update([lemon(1, cy=500)])
    assert_counts(counter, 0, 0, set())
    counter.update([lemon(1, cy=560)])
    assert_counts(counter, 1, 0, {1})
    counter.update([lemon(1, cy=620)])
    assert_counts(counter, 1, 0, {1})


def test_counted_id_reappears_after_empty_frame(counter):
    counter.update([lemon(1)])
    counter.update([])
    assert_counts(counter, 1, 0, {1})
    counter.update([lemon(1)])
    assert_counts(counter, 1, 0, {1})


def test_counted_id_changes_lane_without_double_counting(counter):
    counter.update([lemon(1)])
    counter.update([lemon(1, cx=700)])
    assert_counts(counter, 1, 0, {1})


def test_distinct_ids_at_same_position_count_separately(counter):
    counter.update([lemon(1)])
    counter.update([lemon(2)])
    assert_counts(counter, 2, 0, {1, 2})


def test_custom_zone_and_divider():
    counter = TriggerZoneCounter(CountingConfig(line_y=300, trigger_buffer=60, belt_divider=400))
    counter.update([lemon(1, cx=399, cy=330), lemon(2, cx=400, cy=330), lemon(3)])
    assert_counts(counter, 1, 1, {1, 2})


def test_counters_have_independent_state(counter):
    another = TriggerZoneCounter(CountingConfig(line_y=550, trigger_buffer=40, belt_divider=540))
    counter.update([lemon(1)])
    assert_counts(another, 0, 0, set())
    another.update([lemon(1, cx=700)])
    assert_counts(counter, 1, 0, {1})
    assert_counts(another, 0, 1, {1})


def test_jump_over_entire_zone_is_not_counted(counter):
    # Ghi nhận giới hạn hiện tại của Trigger Zone, không phải yêu cầu Line Crossing.
    counter.update([lemon(1, cy=549)])
    counter.update([lemon(1, cy=591)])
    assert_counts(counter, 0, 0, set())
