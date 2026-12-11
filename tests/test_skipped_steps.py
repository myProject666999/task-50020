"""Skipped steps: a non-finite forward loss aborts the whole step.

When the loss is Inf (or NaN) the framework does not run the backward pass
at all.  No recomputation may happen either, no parameter may move, and the
random stream must still be at the same place the next step so that the
following steps match the reference run exactly.
"""

import unittest

import helpers as H


def _inf_loss(out, mb_index):
    return float("inf"), [0.0] * len(out)


def _nan_loss(out, mb_index):
    return float("nan"), [0.0] * len(out)


def _inf_on_microbatch(k):
    def loss(out, mb_index):
        if mb_index == k:
            return float("-inf"), [0.0] * len(out)
        n = len(out)
        return sum(out) / n, [1.0 / n] * n
    return loss


class TestSkippedStep(unittest.TestCase):
    def _run(self, loss_fn, segment_len, steps=3):
        batches = H.make_batches(seed=11, num_microbatches=8, tokens=3, dim=8)
        ref = H.make_net()
        chk = H.make_net()
        for _ in range(steps):
            rr = ref.step(batches, segment_len=segment_len, recompute=False,
                          tokens=3, lr=0.01, loss=loss_fn)
            rc = chk.step(batches, segment_len=segment_len, recompute=True,
                          tokens=3, lr=0.01, loss=loss_fn)
            self.assertTrue(rr["skipped"])
            self.assertTrue(rc["skipped"])
            # no gradients were produced and no parameter moved
            self.assertIsNone(rr["grad_checksums"])
            self.assertIsNone(rc["grad_checksums"])
            self.assertEqual([l.state_dict() for l in ref.layers],
                             [l.state_dict() for l in chk.layers])
        return ref, chk

    def test_inf_loss_first_microbatch(self):
        # The forward pass still runs (and, as in the reference mode, still
        # advances running statistics and fires monitor hooks for the
        # microbatches that were reached).  What must not happen is a
        # backward pass, a recomputation, or a parameter update.
        batches = H.make_batches(seed=11, num_microbatches=8, tokens=3, dim=8)
        ref, chk = H.make_net(), H.make_net()
        for _ in range(3):
            rr = ref.step(batches, segment_len=4, recompute=False, tokens=3,
                          lr=0.01, loss=_inf_loss)
            rc = chk.step(batches, segment_len=4, recompute=True, tokens=3,
                          lr=0.01, loss=_inf_loss)
            self.assertEqual([l.state_dict() for l in ref.layers],
                             [l.state_dict() for l in chk.layers])
        # and no weights moved relative to a fresh net
        fresh = H.make_net()
        for a, b in zip(fresh.layers, ref.layers):
            self.assertEqual(a.w, b.w)
            self.assertEqual(a.b, b.b)

    def test_inf_loss_later_microbatch(self):
        self._run(_inf_on_microbatch(5), 3)

    def test_nan_loss(self):
        self._run(_nan_loss, 2)

    def test_recompute_does_not_run_on_skipped_step(self):
        batches = H.make_batches(seed=12, num_microbatches=4, tokens=3, dim=8)
        net = H.make_net()
        net.step(batches, segment_len=4, recompute=True, tokens=3, lr=0.0,
                 loss=_inf_loss)
        kinds = {e[0] for e in net.tracker.events}
        self.assertNotIn("expand", kinds,
                         "recomputation must not run in a skipped step")
        self.assertEqual(net.tracker.current, 0)
        # and the next step still lines up with the reference
        ref = H.make_net()
        ref.step(batches, segment_len=4, recompute=False, tokens=3, lr=0.0,
                 loss=_inf_loss)
        for _ in range(2):
            rr = ref.step(batches, segment_len=4, recompute=False, tokens=3,
                          lr=0.0, loss=H.mean_loss)
            rc = net.step(batches, segment_len=4, recompute=True, tokens=3,
                          lr=0.0, loss=H.mean_loss)
            self.assertEqual(rr["outputs"], rc["outputs"])
            self.assertEqual(rr["grad_checksums"], rc["grad_checksums"])
        self.assertEqual([l.state_dict() for l in ref.layers],
                         [l.state_dict() for l in net.layers])

    def test_skipped_step_still_advances_random_stream(self):
        # Step 0 is skipped; step 1 must match a reference run that also
        # had step 0 skipped (the RNG key includes the step number, so the
        # draws of step 1 are untouched by whether step 0 did any work).
        batches = H.make_batches(seed=13, num_microbatches=2, tokens=3, dim=8)
        ref, chk = H.make_net(), H.make_net()
        for fn in (_inf_loss, H.mean_loss, H.mean_loss):
            rr = ref.step(batches, segment_len=2, recompute=False, tokens=3,
                          lr=0.0, loss=fn)
            rc = chk.step(batches, segment_len=2, recompute=True, tokens=3,
                          lr=0.0, loss=fn)
            self.assertEqual(rr["losses"], rc["losses"])
            self.assertEqual(rr["grad_checksums"], rc["grad_checksums"])

    def test_loss_values_recorded_up_to_abort(self):
        batches = H.make_batches(seed=14, num_microbatches=6, tokens=3, dim=8)
        net = H.make_net()
        rep = net.step(batches, segment_len=2, recompute=True, tokens=3,
                       lr=0.0, loss=_inf_on_microbatch(2))
        self.assertEqual(len(rep["losses"]), 3)
        self.assertEqual(rep["losses"][2], float("-inf"))


if __name__ == "__main__":
    unittest.main()
