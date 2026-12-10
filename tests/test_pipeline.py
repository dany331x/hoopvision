"""Tests for the decode prefetcher that feeds the batched detector."""

from __future__ import annotations

import numpy as np

from hoopvision.pipeline import _Prefetcher


class FakeCapture:
    def __init__(self, count: int) -> None:
        self.count = count
        self.index = 0

    def read(self):
        if self.index >= self.count:
            return False, None
        self.index += 1
        return True, np.full((2, 2, 3), self.index, dtype=np.uint8)


def test_prefetcher_batches_and_stops_at_eof():
    prefetcher = _Prefetcher(FakeCapture(5), 2).start()
    try:
        batches = list(prefetcher)
    finally:
        prefetcher.close()
    assert [len(batch) for batch in batches] == [2, 2, 1]


def test_prefetcher_drops_frames_before_the_batch():
    prefetcher = _Prefetcher(FakeCapture(6), 2, stride=2).start()
    try:
        values = [int(frame[0, 0, 0]) for batch in prefetcher for frame in batch]
    finally:
        prefetcher.close()
    assert values == [1, 3, 5]
