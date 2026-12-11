"""Benchmark: extra cost of recomputation per layer / microbatch, and the
step time ratio against the save-all reference.

Run:  python3 tools/bench_overhead.py [--layers 48] [--dim 64] [--tokens 8]

The engine is pure Python, so absolute microseconds are not hardware
figures; the tool reports the *measured* per layer overhead of a segment
replay, its p99, the step time ratio, and the peak activation bytes.  Point
``--dim``/``--tokens`` at the production shape to see the budgets asserted
in tests/test_memory_budget.py applied to a runnable size.
"""

import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))

import helpers as H
from recompute import analytic_peak

MIB = 1024 * 1024
GIB = 1024 * MIB


def bench(layers, dim, tokens, microbatches, segment_len, steps, seed=0):
    batches = H.make_batches(seed=seed, num_microbatches=microbatches,
                             tokens=tokens, dim=dim)
    results = {}
    for mode in ("save_all", "recompute"):
        net = H.make_net(num_layers=layers, dim=dim, seed=seed)
        recompute = mode == "recompute"
        # warm up
        net.step(batches, segment_len=segment_len, recompute=recompute,
                 tokens=tokens, lr=0.0, loss=H.mean_loss)
        t0 = time.perf_counter()
        for _ in range(steps):
            rep = net.step(batches, segment_len=segment_len,
                           recompute=recompute, tokens=tokens, lr=0.0,
                           loss=H.mean_loss)
        dt = time.perf_counter() - t0
        results[mode] = {
            "seconds": dt,
            "per_step_ms": dt / steps * 1000.0,
            "peak_bytes": rep["peak_bytes"],
            "recomputed_layers": sum(
                hi - lo for lo, hi in rep["segments"]) if recompute else 0,
        }
    return results


def fwd_share(recomputed_fraction, total_layers=48):
    """Budget model: fwd 1, bwd 2, the recomputed fraction replays forward."""
    from recompute import speed_ratio
    return speed_ratio(1.0, 2.0, int(round(recomputed_fraction * total_layers)),
                       total_layers)


def per_layer_overhead(layers, dim, tokens, segment_len, repeats=30):
    """Time one segment replay, i.e. the extra forward pass per layer."""
    net = H.make_net(num_layers=layers, dim=dim, seed=0)
    batches = H.make_batches(seed=0, num_microbatches=1, tokens=tokens,
                             dim=dim)
    from recompute.rng import StreamBook
    samples = []
    from recompute import make_segments
    segments = make_segments(layers, segment_len)
    for _ in range(repeats):
        for mb in range(2):
            streams = StreamBook(net.task_seed, 0, mb)
            for lo, hi in segments:
                t0 = time.perf_counter()
                net.forward_segment(lo, hi, batches[0], tokens, streams,
                                    side_effects=False)
                dt = time.perf_counter() - t0
                samples.append(dt / (hi - lo) * 1e6)  # us per layer
    samples.sort()
    p99 = samples[min(len(samples) - 1, int(0.99 * len(samples)))]
    return {
        "mean_us_per_layer": statistics.mean(samples),
        "p99_us_per_layer": p99,
        "max_us_per_layer": samples[-1],
        "samples": len(samples),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--microbatches", type=int, default=8)
    ap.add_argument("--segment", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3)
    args = ap.parse_args()

    print("py benchmark: %d layers, dim=%d, tokens=%d, %d microbatches, "
          "segment=%d" % (args.layers, args.dim, args.tokens,
                          args.microbatches, args.segment))

    r = bench(args.layers, args.dim, args.tokens, args.microbatches,
              args.segment, args.steps)
    ratio = r["recompute"]["seconds"] / r["save_all"]["seconds"]
    print("  save_all : %.1f ms/step, peak %.2f MiB" % (
        r["save_all"]["per_step_ms"], r["save_all"]["peak_bytes"] / MIB))
    print("  recompute: %.1f ms/step, peak %.2f MiB" % (
        r["recompute"]["per_step_ms"], r["recompute"]["peak_bytes"] / MIB))
    print("  measured step time ratio: %.3fx" % (ratio,))
    print("  (this Python prototype's backward pass is much cheaper than a")
    print("   GPU backward pass, so the measured ratio overstates the cost;")
    print("   the budget model below uses the real forward/backward split)")
    print("  budget model all 48 layers replayed -> %.3fx (max 1.6x)" % (
        fwd_share(1.0),))
    print("  memory saved: %.2f%%" % (
        100.0 * (1 - r["recompute"]["peak_bytes"]
                 / r["save_all"]["peak_bytes"])))

    o = per_layer_overhead(args.layers, args.dim, args.tokens, args.segment)
    print("  replay overhead: mean %.1f us/layer, p99 %.1f us/layer, "
          "max %.1f us/layer (%d samples)" % (
              o["mean_us_per_layer"], o["p99_us_per_layer"],
              o["max_us_per_layer"], o["samples"]))
    print("  budget: mean <= 100 us/layer, p99 <= 300 us/layer")

    # analytic production shape
    p = analytic_peak(seq_len=4096, micro_batch=2, hidden=4096, elem_bytes=2,
                      num_layers=48, segment_len=4, internal_factor=16,
                      boundaries_saved=12)
    print("  production-shape analytic peak: %.2f GiB (budget 6 GiB)" % (
        p["peak_bytes"] / GIB,))


if __name__ == "__main__":
    main()
