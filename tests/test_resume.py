"""Checkpoint / resume must be bit-exact with an uninterrupted run.

The engine's randomness is counter based and keyed on the step number, so
nothing about the random stream needs to be serialised: the checkpoint only
has to carry the step index, the parameters and the running statistics.
"""

import copy
import unittest

import helpers as H


class TestResume(unittest.TestCase):
    def _batches(self):
        return H.make_batches(seed=21, num_microbatches=3, tokens=3, dim=8)

    def _run(self, net, batches, steps, segment_len=3):
        for _ in range(steps):
            net.step(batches, segment_len=segment_len, recompute=True,
                     tokens=3, lr=0.01, loss=H.mean_loss)

    def test_resume_matches_uninterrupted(self):
        batches = self._batches()
        straight = H.make_net(num_layers=9, dim=8, seed=3, task_seed=77)
        self._run(straight, batches, 6)

        first = H.make_net(num_layers=9, dim=8, seed=3, task_seed=77)
        self._run(first, batches, 3)          # 3 steps, then "crash"
        ckpt = copy.deepcopy(first.state_dict())
        resumed = H.make_net(num_layers=9, dim=8, seed=99, task_seed=77)
        resumed.load_state_dict(ckpt)
        self._run(resumed, batches, 3)

        self.assertEqual([l.state_dict() for l in straight.layers],
                         [l.state_dict() for l in resumed.layers])
        self.assertEqual(straight._step_number, resumed._step_number)

    def test_checkpoint_is_self_contained(self):
        net = H.make_net(num_layers=4, dim=8, seed=5, task_seed=9)
        self._run(net, self._batches(), 2)
        ck = net.state_dict()
        other = H.make_net(num_layers=4, dim=8, seed=1234, task_seed=9)
        other.load_state_dict(ck)
        self.assertEqual([l.state_dict() for l in net.layers],
                         [l.state_dict() for l in other.layers])
        # resuming does not depend on the new net's initial weights at all
        self.assertEqual(other._step_number, 2)

    def test_resume_under_both_modes(self):
        batches = self._batches()
        ref = H.make_net(num_layers=8, dim=8, seed=6, task_seed=5)
        for _ in range(4):
            ref.step(batches, segment_len=2, recompute=False, tokens=3,
                     lr=0.01, loss=H.mean_loss)

        chk = H.make_net(num_layers=8, dim=8, seed=6, task_seed=5)
        for _ in range(2):
            chk.step(batches, segment_len=2, recompute=True, tokens=3,
                     lr=0.01, loss=H.mean_loss)
        ckpt = copy.deepcopy(chk.state_dict())
        chk2 = H.make_net(num_layers=8, dim=8, seed=6, task_seed=5)
        chk2.load_state_dict(ckpt)
        for _ in range(2):
            chk2.step(batches, segment_len=2, recompute=True, tokens=3,
                      lr=0.01, loss=H.mean_loss)

        self.assertEqual([l.state_dict() for l in ref.layers],
                         [l.state_dict() for l in chk2.layers])

    def test_resume_at_various_steps(self):
        batches = self._batches()
        straight = H.make_net(num_layers=7, dim=8, seed=8, task_seed=3)
        self._run(straight, batches, 5)
        for split in range(1, 5):
            with self.subTest(split=split):
                a = H.make_net(num_layers=7, dim=8, seed=8, task_seed=3)
                self._run(a, batches, split)
                ck = copy.deepcopy(a.state_dict())
                b = H.make_net(num_layers=7, dim=8, seed=8, task_seed=3)
                b.load_state_dict(ck)
                self._run(b, batches, 5 - split)
                self.assertEqual([l.state_dict() for l in straight.layers],
                                 [l.state_dict() for l in b.layers])


if __name__ == "__main__":
    unittest.main()
