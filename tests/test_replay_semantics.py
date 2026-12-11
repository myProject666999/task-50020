"""Stochastic choices replay exactly, and the replay touches no side effect.

A layer that draws a dropout mask and makes a stochastic-depth decision must
draw the same ones when its segment is recomputed.  At the same time the
recomputation must not update running statistics and must not call the
monitor hook again: those happen once per layer per microbatch.
"""

import unittest

import helpers as H
from recompute import Layer
from recompute.rng import PURPOSE_DROPOUT, PURPOSE_STOCHASTIC_DEPTH, StreamBook


def _rngs(step, mb, layer):
    book = StreamBook(task_seed=1, step=step, microbatch=mb)
    return (book.rng_for(layer, PURPOSE_DROPOUT),
            book.rng_for(layer, PURPOSE_STOCHASTIC_DEPTH))


class TestMasksAreReplayed(unittest.TestCase):
    def test_dropout_mask_is_identical_on_replay(self):
        layer = Layer(0, dim=16, dtype="bf16", dropout_p=0.5)
        x = [0.1 * i for i in range(16)]
        y1, ctx1 = layer.forward(x, 1, *_rngs(0, 0, 0), True)
        y2, ctx2 = layer.forward(x, 1, *_rngs(0, 0, 0), False)
        self.assertEqual(ctx1["mask"], ctx2["mask"])
        self.assertEqual(y1, y2)

    def test_stochastic_depth_decision_is_identical_on_replay(self):
        layer = Layer(0, dim=8, dtype="bf16", drop_path_p=0.5)
        x = [1.0] * 8
        outcomes = []
        for step in range(12):
            _, ctx1 = layer.forward(x, 1, *_rngs(step, 0, 0), True)
            _, ctx2 = layer.forward(x, 1, *_rngs(step, 0, 0), False)
            self.assertEqual(ctx1["skipped"], ctx2["skipped"])
            outcomes.append(ctx1["skipped"])
        # 0.5 probability: both outcomes should actually occur over 12 tries
        self.assertIn(True, outcomes)
        self.assertIn(False, outcomes)

    def test_different_microbatches_draw_different_masks(self):
        layer = Layer(0, dim=64, dtype="bf16", dropout_p=0.5)
        x = [1.0] * 64
        _, c0 = layer.forward(x, 1, *_rngs(0, 0, 0), False)
        _, c1 = layer.forward(x, 1, *_rngs(0, 1, 0), False)
        self.assertNotEqual(c0["mask"], c1["mask"])

    def test_different_steps_draw_different_masks(self):
        layer = Layer(0, dim=64, dtype="bf16", dropout_p=0.5)
        x = [1.0] * 64
        _, c0 = layer.forward(x, 1, *_rngs(0, 0, 0), False)
        _, c1 = layer.forward(x, 1, *_rngs(1, 0, 0), False)
        self.assertNotEqual(c0["mask"], c1["mask"])

    def test_different_layers_draw_different_masks(self):
        x = [1.0] * 64
        layer0 = Layer(0, dim=64, dtype="bf16", dropout_p=0.5)
        layer1 = Layer(1, dim=64, dtype="bf16", dropout_p=0.5)
        _, c0 = layer0.forward(x, 1, *_rngs(0, 0, 0), False)
        _, c1 = layer1.forward(x, 1, *_rngs(0, 0, 1), False)
        self.assertNotEqual(c0["mask"], c1["mask"])


class TestSideEffectsHappenOnce(unittest.TestCase):
    def test_running_stats_update_only_on_real_forward(self):
        layer = Layer(0, dim=4, dtype="bf16", use_norm=True)
        x = [0.5, 1.5, -0.5, 2.0] * 3
        before_mean = list(layer.running_mean)
        before_var = list(layer.running_var)
        layer.forward(x, 3, *_rngs(0, 0, 0), True)
        self.assertEqual(layer.stats_updates, 1)
        mean_after = list(layer.running_mean)
        var_after = list(layer.running_var)
        self.assertNotEqual(before_mean, mean_after)

        # replay: same numbers, no further updates
        layer.forward(x, 3, *_rngs(0, 0, 0), False)
        self.assertEqual(layer.stats_updates, 1)
        self.assertEqual(layer.running_mean, mean_after)
        self.assertEqual(layer.running_var, var_after)

    def test_monitor_hook_called_once(self):
        layer = Layer(0, dim=4, dtype="bf16", use_monitor=True)
        x = [0.1, 0.2, 0.3, 0.4]
        layer.forward(x, 1, *_rngs(0, 0, 0), True)
        self.assertEqual(layer.monitor_calls, 1)
        total = layer.monitor_norm_sum
        layer.forward(x, 1, *_rngs(0, 0, 0), False)
        self.assertEqual(layer.monitor_calls, 1)
        self.assertEqual(layer.monitor_norm_sum, total)

    def test_engine_updates_stats_once_per_microbatch(self):
        batches = H.make_batches(seed=1, num_microbatches=3, tokens=2, dim=4)
        net = H.make_net(num_layers=4, dim=4, norm_every=1, dropout_p=0.0,
                         drop_path_p=0.0)
        net.step(batches, segment_len=2, recompute=True, tokens=2, lr=0.0,
                 loss=H.mean_loss)
        for layer in net.layers:
            self.assertEqual(layer.stats_updates, 3)  # one per microbatch

    def test_engine_monitor_count_matches_reference(self):
        batches = H.make_batches(seed=2, num_microbatches=3, tokens=2, dim=4)
        ref = H.make_net(num_layers=4, dim=4)
        chk = H.make_net(num_layers=4, dim=4)
        for _ in range(2):
            ref.step(batches, segment_len=2, recompute=False, tokens=2,
                     lr=0.0, loss=H.mean_loss)
            chk.step(batches, segment_len=2, recompute=True, tokens=2,
                     lr=0.0, loss=H.mean_loss)
        self.assertEqual([l.monitor_calls for l in ref.layers],
                         [l.monitor_calls for l in chk.layers])


if __name__ == "__main__":
    unittest.main()
