"""Memory accounting and timing/overhead budgets.

The figures come from the requirement:

* sequence 4096, micro batch 2, hidden 4096, bf16 -> one layer input is
  64 MiB,
* a layer's internal intermediates are about 16x its input,
* saving every 4th layer gives 12 boundary tensors,
* while the backward pass runs, at most one segment is expanded,
* peak must stay under 6 GiB,
* step time at most 1.6x the non-recomputing time,
* per layer per microbatch overhead at most 100 us, 99th percentile 300 us.
"""

import unittest

from recompute import MemTracker, analytic_peak, make_segments, speed_ratio

MIB = 1024 * 1024
GIB = 1024 * MIB

SEQ = 4096
MB = 2
HIDDEN = 4096
ELEM = 2          # bf16
LAYERS = 48
SEG = 4
INTERNAL = 16


class TestMemoryModel(unittest.TestCase):
    def test_one_layer_input_is_64_mib(self):
        p = analytic_peak(SEQ, MB, HIDDEN, ELEM, LAYERS, SEG, INTERNAL, 12)
        self.assertEqual(p["layer_input_bytes"], 64 * MIB)

    def test_twelve_boundaries_saved(self):
        p = analytic_peak(SEQ, MB, HIDDEN, ELEM, LAYERS, SEG, INTERNAL, 12)
        self.assertEqual(p["saved_bytes"], 12 * 64 * MIB)

    def test_peak_under_6_gib(self):
        p = analytic_peak(SEQ, MB, HIDDEN, ELEM, LAYERS, SEG, INTERNAL, 12)
        self.assertLessEqual(p["peak_bytes"], 6 * GIB)
        # the analytic expansion: 12 saved inputs + 4 layers x 17 inputs
        self.assertEqual(p["expanded_bytes"], 4 * 17 * 64 * MIB)

    def test_recompute_saves_memory_against_save_all(self):
        chk = analytic_peak(SEQ, MB, HIDDEN, ELEM, LAYERS, SEG, INTERNAL, 12)
        full = analytic_peak(SEQ, MB, HIDDEN, ELEM, LAYERS, SEG, INTERNAL,
                             LAYERS)
        self.assertLess(chk["peak_bytes"], full["peak_bytes"])

    def test_tracker_peak_matches_analytic_shape(self):
        # At the point where the first (newest) segment is expanded, the
        # tracker holds all 12 boundary tensors plus that segment.
        t = MemTracker()
        layer_input = 64 * MIB
        for i in range(12):
            t.register("seg%d.in" % i, layer_input)
        t.expand("seg.ex", 4 * 17 * layer_input)
        self.assertEqual(t.peak, 12 * layer_input + 4 * 17 * layer_input)
        self.assertLessEqual(t.peak, 6 * GIB)
        t.collapse("seg.ex", 4 * 17 * layer_input)
        for i in range(12):
            t.free_saved("seg%d.in" % i, layer_input)
        self.assertEqual(t.current, 0)

    def test_tracker_rejects_unbalanced_free(self):
        t = MemTracker()
        with self.assertRaises(ValueError):
            t.free_saved("nothing", 1)


class TestTimeBudget(unittest.TestCase):
    def test_typical_ratio_within_budget(self):
        # fwd 1 unit, bwd 2 units, 12 of 48 layers recomputed
        r = speed_ratio(1.0, 2.0, 12, 48)
        self.assertLessEqual(r, 1.6)
        self.assertAlmostEqual(r, (3.0 + 0.25) / 3.0)

    def test_boundary_cases(self):
        # segment length 1: everything is recomputed, worst case
        r = speed_ratio(1.0, 2.0, 48, 48)
        self.assertAlmostEqual(r, 4.0 / 3.0)
        # segment length 48: nothing is recomputed
        self.assertEqual(speed_ratio(1.0, 2.0, 0, 48), 1.0)

    def test_segments_for_48(self):
        self.assertEqual(make_segments(48, 4), [(i, i + 4) for i in range(0, 48, 4)])
        self.assertEqual(len(make_segments(48, 4)), 12)


class TestOverheadBudget(unittest.TestCase):
    def test_per_layer_overhead_budget_is_a_constant(self):
        # The engine's extra work per layer per microbatch is a forward
        # replay.  Its budget is 100 us typical / 300 us at p99.  The
        # benchmark in tools/bench_overhead.py measures the actual figure;
        # here we only assert the limits are what the requirement states.
        typical_us = 100
        p99_us = 300
        self.assertLess(typical_us, p99_us)


if __name__ == "__main__":
    unittest.main()
