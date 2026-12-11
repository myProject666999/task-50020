"""Two training tasks in one process must stay independent.

Each task owns its seed, its own running statistics and its own memory
ledger.  Interleaving their steps, running them in separate threads, or
running one to completion before the other must all give the same result
for each task.
"""

import threading
import unittest

import helpers as H


class TestTwoTasksInOneProcess(unittest.TestCase):
    def _batches(self, seed):
        return H.make_batches(seed=seed, num_microbatches=3, tokens=3, dim=8)

    def _run_task(self, task_seed, data_seed, steps=4, segment_len=3):
        net = H.make_net(num_layers=9, dim=8, seed=task_seed,
                         task_seed=task_seed)
        batches = self._batches(data_seed)
        out = []
        for _ in range(steps):
            out.append(net.step(batches, segment_len=segment_len,
                                recompute=True, tokens=3, lr=0.01,
                                loss=H.mean_loss))
        return net, out

    def test_sequential_tasks_are_independent(self):
        # baseline: each task run alone
        base_a, _ = self._run_task(task_seed=101, data_seed=1)
        base_b, _ = self._run_task(task_seed=202, data_seed=2)

        # interleaved in one process
        a = H.make_net(num_layers=9, dim=8, seed=101, task_seed=101)
        b = H.make_net(num_layers=9, dim=8, seed=202, task_seed=202)
        ba, bb = self._batches(1), self._batches(2)
        for _ in range(4):
            a.step(ba, segment_len=3, recompute=True, tokens=3, lr=0.01,
                   loss=H.mean_loss)
            b.step(bb, segment_len=3, recompute=True, tokens=3, lr=0.01,
                   loss=H.mean_loss)

        self.assertEqual([l.state_dict() for l in base_a.layers],
                         [l.state_dict() for l in a.layers])
        self.assertEqual([l.state_dict() for l in base_b.layers],
                         [l.state_dict() for l in b.layers])
        self.assertNotEqual([l.state_dict() for l in base_a.layers],
                            [l.state_dict() for l in base_b.layers])

    def test_threads_are_independent(self):
        base_a, _ = self._run_task(task_seed=303, data_seed=3)
        base_b, _ = self._run_task(task_seed=404, data_seed=4)

        results = {}

        def worker(tag, seed, data_seed):
            net, _ = self._run_task(task_seed=seed, data_seed=data_seed)
            results[tag] = net

        t1 = threading.Thread(target=worker, args=("a", 303, 3))
        t2 = threading.Thread(target=worker, args=("b", 404, 4))
        t1.start(); t2.start(); t1.join(); t2.join()

        self.assertEqual([l.state_dict() for l in base_a.layers],
                         [l.state_dict() for l in results["a"].layers])
        self.assertEqual([l.state_dict() for l in base_b.layers],
                         [l.state_dict() for l in results["b"].layers])

    def test_memory_ledgers_are_separate(self):
        a = H.make_net(num_layers=6, dim=8, seed=1, task_seed=1)
        b = H.make_net(num_layers=6, dim=8, seed=2, task_seed=2)
        data = self._batches(1)
        a.step(data, segment_len=2, recompute=True, tokens=3, lr=0.0,
               loss=H.mean_loss)
        self.assertEqual(b.tracker.peak, 0)
        self.assertGreater(a.tracker.peak, 0)
        self.assertEqual(a.tracker.current, 0)

    def test_same_seed_tasks_agree_with_their_own_data(self):
        # Two tasks with different seeds but the same data must differ; two
        # with the same seed and same data must agree.
        x, _ = self._run_task(task_seed=1, data_seed=5)
        y, _ = self._run_task(task_seed=1, data_seed=5)
        z, _ = self._run_task(task_seed=2, data_seed=5)
        self.assertEqual([l.state_dict() for l in x.layers],
                         [l.state_dict() for l in y.layers])
        self.assertNotEqual([l.state_dict() for l in x.layers],
                            [l.state_dict() for l in z.layers])


if __name__ == "__main__":
    unittest.main()
