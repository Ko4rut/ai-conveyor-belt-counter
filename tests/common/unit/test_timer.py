import pytest

from src.common.profiling import Timer, TimingStats


class FakeClock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now

    def advance(self, ms):
        self.now += ms * 1_000_000


def test_repeated_measurements_and_percentiles():
    clock = FakeClock()
    timer = Timer(clock=clock)
    for ms in range(1, 21):
        with timer.measure("watershed"):
            clock.advance(ms)
    assert timer.summary()["watershed"] == TimingStats(
        20, 210., 210., 10.5, 10., 19., 20., 1., 20.)


def test_nested_scopes_do_not_double_count_self_time():
    clock = FakeClock()
    timer = Timer(clock=clock)
    with timer.measure("frame"):
        clock.advance(2)
        with timer.measure("separation"):
            clock.advance(3)
            with timer.measure("watershed"):
                clock.advance(5)
        with timer.measure("tracking"):
            clock.advance(4)
    stats = timer.summary()
    assert stats["frame"].total_ms == 14
    assert stats["frame"].self_ms == 2
    assert stats["separation"].total_ms == 8
    assert stats["separation"].self_ms == 3
    assert sum(s.self_ms for s in stats.values()) == 14


def test_recursive_name():
    clock = FakeClock()
    timer = Timer(clock=clock)
    with timer.measure("phase"):
        clock.advance(2)
        with timer.measure("phase"):
            clock.advance(3)
    s = timer.summary()["phase"]
    assert (s.calls, s.total_ms, s.self_ms) == (2, 8, 5)


def test_exception_propagates_and_timer_recovers():
    clock = FakeClock()
    timer = Timer(clock=clock)
    with pytest.raises(RuntimeError, match="failed"):
        with timer.measure("phase"):
            clock.advance(7)
            raise RuntimeError("failed")
    with timer.measure("phase"):
        clock.advance(1)
    assert timer.summary()["phase"].total_ms == 8


def test_disabled_does_not_read_clock():
    def forbidden():
        pytest.fail("disabled timer must not read the clock")
    timer = Timer(enabled=False, clock=forbidden)
    with timer.measure("phase"):
        pass
    assert timer.summary() == {}


def test_reset_after_warmup_and_reject_active_reset():
    clock = FakeClock()
    timer = Timer(clock=clock)
    with timer.measure("warmup"):
        with pytest.raises(RuntimeError, match="active"):
            timer.reset()
        clock.advance(2)
    snapshot = timer.summary()
    timer.reset()
    assert timer.summary() == {}
    assert snapshot["warmup"].total_ms == 2


@pytest.mark.parametrize("name", ["", "   ", None, 42])
def test_invalid_names(name):
    with pytest.raises(ValueError):
        Timer().measure(name)
