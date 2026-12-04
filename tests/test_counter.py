import unittest
from src.counter import DualLaneCounter


class CounterTests(unittest.TestCase):
    def test_two_lanes_and_duplicates(self):
        c = DualLaneCounter(100, 200, 20)
        for track, x in [(1, 50), (2, 250)]:
            self.assertIsNone(c.update(track, x, 70))
            self.assertIsNotNone(c.update(track, x, 140))
            self.assertIsNone(c.update(track, x, 160))
        self.assertEqual(c.counts, {'A': 1, 'B': 1})
        self.assertEqual(c.total, 2)

    def test_start_downstream_and_reverse(self):
        c = DualLaneCounter(100, 200, 20)
        self.assertIsNone(c.update(1, 50, 120))
        self.assertIsNone(c.update(1, 50, 70))
        self.assertEqual(c.total, 0)

    def test_upward(self):
        c = DualLaneCounter(100, 200, 20, 'up')
        c.update(1, 250, 130)
        self.assertEqual(c.update(1, 250, 90).lane, 'B')

    def test_buffer_filters_jitter(self):
        c = DualLaneCounter(100, 200, 20)
        c.update(1, 50, 99)
        self.assertIsNone(c.update(1, 50, 101))
        self.assertEqual(c.total, 0)

    def test_interpolated_lane(self):
        c = DualLaneCounter(100, 200, 20)
        c.update(1, 100, 50)
        self.assertEqual(c.update(1, 250, 150).lane, 'A')

    def test_zero_buffer_and_exact_line(self):
        c = DualLaneCounter(100, 200, 0)
        self.assertIsNone(c.update(1, 200, 100))
        c.update(1, 200, 99)
        self.assertEqual(c.update(1, 200, 100).lane, 'B')
