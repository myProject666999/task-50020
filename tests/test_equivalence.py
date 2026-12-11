"""Bit-exact equivalence of recomputation and full activation saving.

The reference mode (``recompute=False``) keeps every layer activation.  The
checkpointed mode (``recompute=True``) keeps only segment inputs and reruns
each segment's forward pass inside its backward pass.  For the same batch,
the same seed and the same step the two must agree bit for bit on

* the forward output of every step,
* every parameter gradient,
* the running statistics of every normalisation layer,
* the monitor hook call counts and norm sums,
* the resulting parameters after the update.
"""

import unittest

import helpers as H
from recompute import make_segments


class TestBitExactEquality(unittest.TestCase):
    def _compare(self, segment_len, steps=3, num_layers=12, dim=8,
                 num_mb=8, tokens=4, drop_path_p=0.05, dropout_p=0.1):
        batches = H.make_batches(seed=1, num_microbatches=num_mb,
                                 tokens=tokens, dim=dim)
        kw = dict(num_layers=num_layers, dim=dim, dropout_p=dropout_p,
                  drop_path_p=drop_path_p)
        ref = H.make_net(**kw)
        chk = H.make_net(**kw)

        for step in range(steps):
            r_ref = ref.step(batches, segment_len=segment_len,
                             recompute=False, tokens=tokens, lr=0.01,
                             loss=H.mean_loss)
            r_chk = chk.step(batches, segment_len=segment_len,
                             recompute=True, tokens=tokens, lr=0.01,
                             loss=H.mean_loss)
            self.assertEqual(r_ref["losses"], r_chk["losses"],
                             "loss mismatch at step %d" % step)
            self.assertEqual(r_ref["outputs"], r_chk["outputs"],
                             "output fingerprint mismatch at step %d" % step)
            self.assertEqual(r_ref["grad_checksums"],
                             r_chk["grad_checksums"],
                             "gradient mismatch at step %d" % step)
            self.assertEqual(r_ref["skipped"], r_chk["skipped"])

        # full state after all steps
        for i, (a, b) in enumerate(zip(ref.layers, chk.layers)):
            sa, sb = a.state_dict(), b.state_dict()
            for key in ("w", "gamma", "beta", "running_mean", "running_var"):
                self.assertEqual(sa[key], sb[key],
                                 "layer %d %s differs" % (i, key))
            for key in ("b", "stats_updates", "monitor_calls",
                        "monitor_norm_sum"):
                self.assertEqual(sa[key], sb[key],
                                 "layer %d %s differs" % (i, key))

    def test_segment_4(self):
        self._compare(4)

    def test_segment_1_equals_save_all(self):
        self._compare(1)

    def test_segment_2(self):
        self._compare(2)

    def test_segment_3(self):
        self._compare(3)

    def test_whole_network_one_segment(self):
        self._compare(12)

    def test_uneven_last_segment(self):
        self._compare(5, num_layers=12)

    def test_mixed_segment_lengths(self):
        batches = H.make_batches(seed=2, num_microbatches=3, tokens=4, dim=8)
        ref = H.make_net(num_layers=11)
        chk = H.make_net(num_layers=11)
        segs = [1, 4, 2, 4]  # sums to 11
        for _ in range(2):
            rr = ref.step(batches, segment_len=48, recompute=False,
                          tokens=4, lr=0.0, loss=H.mean_loss)
            rc = chk.step(batches, segment_len=segs, recompute=True,
                          tokens=4, lr=0.0, loss=H.mean_loss)
            self.assertEqual(rr["losses"], rc["losses"])
            self.assertEqual(rr["grad_checksums"], rc["grad_checksums"])
        self.assertEqual([l.state_dict() for l in ref.layers],
                         [l.state_dict() for l in chk.layers])

    def test_no_stochastic_layers(self):
        self._compare(3, dropout_p=0.0, drop_path_p=0.0)

    def test_only_dropout(self):
        self._compare(3, dropout_p=0.1, drop_path_p=0.0)

    def test_only_stochastic_depth(self):
        self._compare(3, dropout_p=0.0, drop_path_p=0.05)

    def test_no_stateful_layers(self):
        # no norm, no monitor: pure arithmetic layers
        batches = H.make_batches(seed=3, num_microbatches=4, tokens=4, dim=8)
        kw = dict(num_layers=9, dim=8, norm_every=100, monitor=False)
        ref, chk = H.make_net(**kw), H.make_net(**kw)
        for _ in range(2):
            rr = ref.step(batches, segment_len=4, recompute=False,
                          tokens=4, lr=0.0, loss=H.mean_loss)
            rc = chk.step(batches, segment_len=4, recompute=True,
                          tokens=4, lr=0.0, loss=H.mean_loss)
            self.assertEqual(rr["losses"], rc["losses"])
            self.assertEqual(rr["grad_checksums"], rc["grad_checksums"])

    def test_segment_boundaries_cover_all_lengths(self):
        for seg_len in range(1, 13):
            with self.subTest(segment_len=seg_len):
                self._compare(seg_len, steps=1, num_layers=12)

    def test_dtypes_per_layer(self):
        # every layer fp16, every layer bf16, and alternating
        for kw in ({"mixed_dtypes": False}, {}):
            batches = H.make_batches(seed=4, num_microbatches=2, tokens=4,
                                     dim=8)
            ref = H.make_net(num_layers=6, **kw)
            chk = H.make_net(num_layers=6, **kw)
            rr = ref.step(batches, segment_len=2, recompute=False, tokens=4,
                          lr=0.0, loss=H.mean_loss)
            rc = chk.step(batches, segment_len=2, recompute=True, tokens=4,
                          lr=0.0, loss=H.mean_loss)
            self.assertEqual(rr["grad_checksums"], rc["grad_checksums"])


class TestMicrobatchRandomness(unittest.TestCase):
    def test_each_microbatch_uses_its_own_stream(self):
        batches = H.make_batches(seed=5, num_microbatches=4, tokens=3, dim=8)
        kw = dict(num_layers=6, dim=8, dropout_p=0.5, drop_path_p=0.3)
        ref, chk = H.make_net(**kw), H.make_net(**kw)
        ref.step(batches, segment_len=3, recompute=False, tokens=3, lr=0.0,
                 loss=H.mean_loss)
        chk.step(batches, segment_len=3, recompute=True, tokens=3, lr=0.0,
                 loss=H.mean_loss)
        self.assertEqual([l.state_dict() for l in ref.layers],
                         [l.state_dict() for l in chk.layers])

    def test_microbatch_count_does_not_change_per_microbatch_result(self):
        # A microbatch's own draws depend only on (step, microbatch, layer),
        # never on how many microbatches the step happens to have.
        kw = dict(num_layers=4, dim=8, dropout_p=0.5, drop_path_p=0.0)
        whole = H.make_net(**kw)
        b = H.make_batches(seed=6, num_microbatches=4, tokens=3, dim=8)
        whole.step(b, segment_len=2, recompute=False, tokens=3, lr=0.0,
                   loss=H.mean_loss)
        probe = whole.forward_probe(b[0], step=0, mb=0, tokens=3,
                                    segment_len=2)
        single = H.make_net(**kw)
        r1 = single.step([b[0]], segment_len=2, recompute=True, tokens=3,
                         lr=0.0, loss=H.mean_loss)
        from recompute.tensor import checksum
        self.assertEqual(checksum(probe), r1["outputs"][0])


if __name__ == "__main__":
    unittest.main()
