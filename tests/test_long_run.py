"""Memory stays flat over a long run, and the random stream is stable.

Requirement: over a long training run the registered byte count stays
steady, fluctuating by no more than 16 MB.  Since the ledger is
deterministic, the check is that every step's peak and post-step current
bytes are identical, and that nothing is left registered between steps.
"""

import unittest

import helpers as H

MAX_DRIFT = 16 * 1024 * 1024


class TestLongRunStability(unittest.TestCase):
    def _run(self, mode, steps=25, segment_len=3):
        batches = H.make_batches(seed=31, num_microbatches=4, tokens=3, dim=8)
        net = H.make_net(num_layers=9, dim=8, seed=1, task_seed=1)
        peaks, currents = [], []
        for _ in range(steps):
            rep = net.step(batches, segment_len=segment_len,
                           recompute=(mode == "recompute"), tokens=3,
                           lr=0.001, loss=H.mean_loss)
            peaks.append(rep["peak_bytes"])
            currents.append(rep["current_bytes"])
            # nothing may leak between steps
            self.assertEqual(net.tracker.current, 0)
        return peaks, currents, net

    def test_peak_is_flat_over_long_run_recompute(self):
        peaks, currents, net = self._run("recompute")
        self.assertEqual(max(peaks) - min(peaks), 0)
        self.assertLessEqual(max(peaks) - min(peaks), MAX_DRIFT)
        self.assertEqual(set(currents), {0})
        self.assertEqual(net.tracker.saved, 0)
        self.assertEqual(net.tracker.expanded, 0)

    def test_peak_is_flat_over_long_run_save_all(self):
        peaks, currents, net = self._run("save_all")
        self.assertEqual(max(peaks) - min(peaks), 0)
        self.assertEqual(set(currents), {0})

    def test_peak_independent_of_step_index(self):
        # steps 20 and 21 must show the same peak, i.e. no per-step growth
        peaks, _, _ = self._run("recompute", steps=22)
        self.assertEqual(peaks[20], peaks[21])
        self.assertEqual(peaks[0], peaks[-1])

    def test_long_run_still_matches_reference(self):
        steps = 15
        batches = H.make_batches(seed=32, num_microbatches=2, tokens=2, dim=6)
        ref = H.make_net(num_layers=8, dim=6, seed=2, task_seed=2)
        chk = H.make_net(num_layers=8, dim=6, seed=2, task_seed=2)
        for _ in range(steps):
            rr = ref.step(batches, segment_len=2, recompute=False, tokens=2,
                          lr=0.005, loss=H.mean_loss)
            rc = chk.step(batches, segment_len=2, recompute=True, tokens=2,
                          lr=0.005, loss=H.mean_loss)
            self.assertEqual(rr["losses"], rc["losses"])
            self.assertEqual(rr["grad_checksums"], rc["grad_checksums"])
        self.assertEqual([l.state_dict() for l in ref.layers],
                         [l.state_dict() for l in chk.layers])


if __name__ == "__main__":
    unittest.main()
