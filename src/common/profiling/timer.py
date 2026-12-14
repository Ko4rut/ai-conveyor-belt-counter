from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from math import ceil
from time import perf_counter_ns
from typing import Callable, ContextManager


@dataclass(frozen=True)
class TimingStats:
    calls: int
    total_ms: float
    self_ms: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float


def _percentile(sorted_values: list[int], p: float) -> float:
    """Nearest-rank percentile, including for a single sample."""
    return sorted_values[ceil(len(sorted_values) * p) - 1] / 1_000_000


class Timer:
    """Named elapsed-time measurements for one sequential pipeline/session.

    Nesting is supported: total_ms includes child scopes, self_ms excludes them.
    Use one Timer per worker/video; instances are not thread-safe or async-safe.
    """

    def __init__(self, enabled: bool = True, *,
                 clock: Callable[[], int] = perf_counter_ns):
        self.enabled = enabled
        self._clock = clock
        self._samples: dict[str, list[int]] = {}
        self._self_ns: dict[str, int] = {}
        self._children: list[int] = []

    def measure(self, name: str) -> ContextManager[None]:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Timer name must be a nonempty string")
        return self._measure(name) if self.enabled else nullcontext()

    @contextmanager
    def _measure(self, name: str):
        self._children.append(0)
        start = self._clock()
        try:
            yield
        finally:
            elapsed = self._clock() - start
            child_ns = self._children.pop()
            if self._children:
                self._children[-1] += elapsed
            self._samples.setdefault(name, []).append(elapsed)
            self._self_ns[name] = self._self_ns.get(name, 0) + elapsed - child_ns

    def summary(self) -> dict[str, TimingStats]:
        """Snapshot of completed scopes; no printing or file I/O."""
        report = {}
        for name, samples in self._samples.items():
            ordered = sorted(samples)
            total = sum(samples) / 1_000_000
            report[name] = TimingStats(
                calls=len(samples), total_ms=total,
                self_ms=self._self_ns[name] / 1_000_000,
                mean_ms=total / len(samples),
                p50_ms=_percentile(ordered, .50),
                p95_ms=_percentile(ordered, .95),
                p99_ms=_percentile(ordered, .99),
                min_ms=ordered[0] / 1_000_000,
                max_ms=ordered[-1] / 1_000_000,
            )
        return report

    def samples_ms(self, name: str) -> tuple[float, ...]:
        """Completed durations in recording order; missing names return ()."""
        return tuple(value / 1_000_000 for value in self._samples.get(name, ()))

    def reset(self) -> None:
        """Clear collected samples, for example after warm-up."""
        if self._children:
            raise RuntimeError("Cannot reset Timer inside an active measurement")
        self._samples.clear()
        self._self_ns.clear()
