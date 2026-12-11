"""Reproduce the original symptom and show the fix.

The bug report: with activation recomputation switched on the loss curve
drifts from the save-all curve starting around step 500 and is 0.06 off by
step 3000, and the recomputing run is not even repeatable.

This script runs four configurations on a small network whose layers have
the same features as production (dropout, stochastic depth, running
statistics, monitor hook, per layer dtype):

* ``save_all``      -- the reference, every activation kept,
* ``naive rng``     -- recomputation replays the segment with *fresh*
  random masks and stochastic-depth decisions instead of reusing the first
  pass's.  This alone explains both the drift and the run-to-run variation.
* ``naive side fx`` -- the naive one, and the replay also updates the
  normalisation running statistics and fires the monitor hook again.
* ``fixed``         -- the engine in ``recompute/``.

Note: the naive implementations are deliberately left in the tree so the
symptom can be reproduced; ``recompute/`` never contains that code.

Run:  python3 tools/reproduce_drift.py [--steps 300]
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))

import helpers as H
from recompute import Network, make_segments
from recompute.rng import StreamBook


class FreshRNG:
    """A *global stream* generator: each replay consumes the next draws.

    This is what the naïve implementation uses, and why its runs differ from
    each other: the draws come from an unseeded process-wide stream.
    """

    def __init__(self, source):
        self._src = source

    def random(self):
        return self._src.random()

    def bernoulli(self, p):
        return self._src.random() < p


class NaiveNetwork(Network):
    """The drifting implementation, kept only to reproduce the bug.

    ``side_effects`` also lets the replay update running statistics and
    fire the monitor hook, which the correct implementation never does.
    """

    def __init__(self, *a, task_seed=0, run_seed=0, side_effects=False,
                 **kw):
        for k in ("num_layers", "dim", "dropout_p", "drop_path_p", "seed"):
            kw.pop(k, None)
        super().__init__(*a, rng_task_seed=task_seed, **kw)
        # Each *run* seeds its own global stream: the replay's draws come
        # from a stream that has nothing to do with the forward pass's.
        self._global_stream = random.Random(run_seed)
        self.side_effects = side_effects

    def _fresh_streams(self):
        return _FreshStreamBook(self._global_stream)

    def step(self, batches, *, segment_len, tokens, lr=0.0, loss=None,
             recompute=True):
        segments = make_segments(self.num_layers, segment_len)
        grads = [layer.zero_grads() for layer in self.layers]
        losses = []
        step_no = self._step_number
        for mb, x0 in enumerate(batches):
            fwd_streams = StreamBook(self.task_seed, step_no, mb)
            x = x0
            seg_inputs = []
            for lo, hi in segments:
                seg_inputs.append(x)
                x, _ = self.forward_segment(lo, hi, x, tokens, fwd_streams,
                                            side_effects=True)
            out = x
            loss_val, grad_out = loss(out, mb)
            losses.append(loss_val)
            if loss_val != loss_val or loss_val in (float("inf"),
                                                    float("-inf")):
                break
            rep_streams = self._fresh_streams()
            g = grad_out
            for seg_i in range(len(segments) - 1, -1, -1):
                lo, hi = segments[seg_i]
                # replay with fresh randomness and, if configured, wrongly
                # with side effects again
                _, ctxs = self.forward_segment(
                    lo, hi, seg_inputs[seg_i], tokens, rep_streams,
                    side_effects=self.side_effects)
                g = self.backward_segment(lo, hi, g, ctxs, grads)
        for layer, gl in zip(self.layers, grads):
            layer.apply_grads(gl, lr)
        self._step_number += 1
        return {"losses": losses}


class _FreshStreamBook:
    def __init__(self, source):
        self._src = source

    def rng_for(self, layer, purpose):
        return FreshRNG(self._src)


def run(make_net, batches, steps, recompute, lr=2e-6):
    net = make_net()
    curve = []
    for _ in range(steps):
        rep = net.step(batches, segment_len=4, tokens=4, lr=lr,
                       loss=H.mean_loss, recompute=recompute)
        curve.append(rep["losses"][0])
    return curve, net


def counters(net):
    return ([layer.stats_updates for layer in net.layers],
            [layer.monitor_calls for layer in net.layers])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-6)
    args = ap.parse_args()
    batches = H.make_batches(seed=1, num_microbatches=4, tokens=4, dim=8)
    kw = dict(num_layers=12, dim=8, dropout_p=0.1, drop_path_p=0.05,
              task_seed=3)

    ref, ref_net = run(lambda: H.make_net(**kw), batches, args.steps,
                       recompute=False, lr=args.lr)
    rng1, _ = run(lambda: NaiveNetwork(H.make_layers(12, 8), run_seed=1, **kw),
                  batches, args.steps, recompute=True, lr=args.lr)
    rng2, _ = run(lambda: NaiveNetwork(H.make_layers(12, 8), run_seed=2, **kw),
                  batches, args.steps, recompute=True, lr=args.lr)
    side, side_net = run(
        lambda: NaiveNetwork(H.make_layers(12, 8), run_seed=1,
                             side_effects=True, **kw),
        batches, args.steps, recompute=True, lr=args.lr)
    fixed, fixed_net = run(lambda: H.make_net(**kw), batches, args.steps,
                           recompute=True, lr=args.lr)

    print("%-6s %-13s %-13s %-13s %-13s %-13s" % (
        "step", "save_all", "naive rng #1", "naive rng #2",
        "naive side fx", "fixed"))
    for i in range(0, args.steps, max(1, args.steps // 8)):
        print("%-6d %-13.8f %-13.8f %-13.8f %-13.8f %-13.8f" % (
            i, ref[i], rng1[i], rng2[i], side[i], fixed[i]))
    i = args.steps - 1
    print("%-6d %-13.8f %-13.8f %-13.8f %-13.8f %-13.8f" % (
        i, ref[i], rng1[i], rng2[i], side[i], fixed[i]))

    finite = [i for i in range(args.steps)
              if rng1[i] == rng1[i] and rng2[i] == rng2[i]]
    last = finite[-1]
    drift = abs(rng1[last] - ref[last])
    run_diff = abs(rng1[last] - rng2[last])
    side_gap = abs(side[last] - ref[last])
    fixed_diff = max(abs(fixed[i] - ref[i]) for i in range(args.steps))
    print()
    print("last step where the naive runs are finite: %d" % last)
    print("naive(rng) vs save_all gap             : %.8f" % drift)
    print("naive(rng) run-to-run variation        : %.8f" % run_diff)
    print("naive(side effects) vs save_all gap    : %.8f" % side_gap)
    print("fixed vs save_all max gap, all steps   : %.8f" % fixed_diff)

    ref_stats, ref_mon = counters(ref_net)
    side_stats, side_mon = counters(side_net)
    fixed_stats, fixed_mon = counters(fixed_net)
    n_mb = 4 * args.steps
    print()
    print("running statistics updates per norm layer (expect %d):" % n_mb)
    print("  save_all=%s" % (sorted(set(ref_stats)),))
    print("  naive   =%s" % (sorted(set(side_stats)),))
    print("  fixed   =%s" % (sorted(set(fixed_stats)),))
    print("monitor hook calls (norm layers expect %d):" % n_mb)
    print("  save_all=%s" % (sorted(set(ref_mon)),))
    print("  naive   =%s" % (sorted(set(side_mon)),))
    print("  fixed   =%s" % (sorted(set(fixed_mon)),))

    ok = (fixed_diff == 0.0 and drift > 1e-3 and run_diff > 0.0
          and side_gap > 0.0 and ref_stats == fixed_stats
          and ref_mon == fixed_mon and side_stats != ref_stats)
    print()
    print("RESULT:", "reproduced the drift, fixed run is bit-identical"
          if ok else "unexpected")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
