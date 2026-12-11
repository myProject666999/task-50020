"""Counter based randomness: replayability, independence, no hidden state."""

import unittest

from recompute.rng import (PURPOSE_DROPOUT, PURPOSE_STOCHASTIC_DEPTH,
                           CounterRNG, StreamBook, key)


class TestCounterRNG(unittest.TestCase):
    def test_same_key_same_stream(self):
        a, b = CounterRNG(key(1, 2, 3)), CounterRNG(key(1, 2, 3))
        self.assertEqual([a.next_u64() for _ in range(8)],
                         [b.next_u64() for _ in range(8)])

    def test_different_keys_differ(self):
        a, b = CounterRNG(key(1, 2, 3)), CounterRNG(key(1, 2, 4))
        self.assertNotEqual([a.next_u64() for _ in range(8)],
                            [b.next_u64() for _ in range(8)])

    def test_every_key_component_matters(self):
        base = key(0, 0, 0, 0, 0)
        seen = {base}
        for pos in range(5):
            for val in (1, 2, 1000):
                parts = [0] * 5
                parts[pos] = val
                k = key(*parts)
                self.assertNotIn(k, seen)
                seen.add(k)

    def test_uniform_range(self):
        g = CounterRNG(key(7, 0, 0, 0, 0))
        vals = [g.random() for _ in range(20000)]
        self.assertTrue(all(0.0 <= v < 1.0 for v in vals))
        mean = sum(vals) / len(vals)
        self.assertAlmostEqual(mean, 0.5, delta=0.01)

    def test_bernoulli_rate(self):
        g = CounterRNG(key(8, 0, 0, 0, 0))
        hits = sum(1 for _ in range(20000) if g.bernoulli(0.1))
        self.assertAlmostEqual(hits / 20000.0, 0.1, delta=0.01)

    def test_bernoulli_bounds(self):
        g = CounterRNG(key(9, 0, 0, 0, 0))
        self.assertFalse(g.bernoulli(0.0))
        self.assertTrue(g.bernoulli(1.0))

    def test_independent_instance_replays(self):
        # A brand new generator with the same key replays the same sequence:
        # this is what recomputation relies on.
        k = key(11, 3, 2, 7, PURPOSE_DROPOUT)

        def draw():
            g = CounterRNG(k)
            return [g.random() for _ in range(3)]

        self.assertEqual(draw(), draw())
        # and a fresh instance always starts at index 0
        a, b = CounterRNG(k), CounterRNG(k)
        self.assertEqual(a.next_u64(), b.next_u64())

    def test_purposes_are_distinct(self):
        a = CounterRNG(key(1, 0, 0, 0, PURPOSE_DROPOUT))
        b = CounterRNG(key(1, 0, 0, 0, PURPOSE_STOCHASTIC_DEPTH))
        self.assertNotEqual(a.next_u64(), b.next_u64())


class TestStreamBook(unittest.TestCase):
    def test_rng_for_is_pure(self):
        book = StreamBook(task_seed=5, step=4, microbatch=1)
        a = book.rng_for(3, PURPOSE_DROPOUT)
        b = book.rng_for(3, PURPOSE_DROPOUT)
        self.assertEqual([a.next_u64() for _ in range(4)],
                         [b.next_u64() for _ in range(4)])

    def test_layers_get_different_streams(self):
        book = StreamBook(task_seed=5, step=4, microbatch=1)
        a = book.rng_for(3, PURPOSE_DROPOUT)
        b = book.rng_for(4, PURPOSE_DROPOUT)
        self.assertNotEqual(a.next_u64(), b.next_u64())

    def test_microbatches_get_different_streams(self):
        b0 = StreamBook(task_seed=5, step=0, microbatch=0).rng_for(1, 0)
        b1 = StreamBook(task_seed=5, step=0, microbatch=1).rng_for(1, 0)
        self.assertNotEqual(b0.next_u64(), b1.next_u64())

    def test_steps_get_different_streams(self):
        s0 = StreamBook(task_seed=5, step=0, microbatch=0).rng_for(1, 0)
        s1 = StreamBook(task_seed=5, step=1, microbatch=0).rng_for(1, 0)
        self.assertNotEqual(s0.next_u64(), s1.next_u64())

    def test_tasks_get_different_streams(self):
        a = StreamBook(task_seed=1, step=0, microbatch=0).rng_for(0, 0)
        b = StreamBook(task_seed=2, step=0, microbatch=0).rng_for(0, 0)
        self.assertNotEqual(a.next_u64(), b.next_u64())


if __name__ == "__main__":
    unittest.main()
