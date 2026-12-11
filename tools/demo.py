"""End-to-end demo: show that the checkpointed run and the save-all run are
bit-identical, and print the memory / replay figures.

Run:  python3 tools/demo.py [--layers 12] [--dim 8] [--segment 4] [--steps 5]

The production shape is 48 layers / dim 4096 / seq 4096 / bf16, whose one
step is far too large for a Python prototype; the demo uses a small network
with every feature enabled (dropout, stochastic depth, running statistics,
monitor hooks, per layer dtype) and the same segment scheduling, and
compares the two modes state by state.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))

import helpers as H


def compare(ref, chk, steps):
    for layer_a, layer_b in zip(ref.layers, chk.layers):
        a, b = layer_a.state_dict(), layer_b.state_dict()
        if a != b:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--dim", type=int, default=8)
    ap.add_argument("--segment", type=int, default=4)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--tokens", type=int, default=4)
    ap.add_argument("--microbatches", type=int, default=8)
    args = ap.parse_args()

    batches = H.make_batches(seed=1, num_microbatches=args.microbatches,
                             tokens=args.tokens, dim=args.dim)
    kw = dict(num_layers=args.layers, dim=args.dim, dropout_p=0.1,
              drop_path_p=0.05)
    ref = H.make_net(**kw)
    chk = H.make_net(**kw)

    print("steps: %d, layers: %d, segment: %d, microbatches: %d"
          % (args.steps, args.layers, args.segment, args.microbatches))
    print("%-6s %-16s %-16s %-10s %-10s %-8s" % (
        "step", "loss save_all", "loss recompute", "grad==", "state==",
        "replayed"))
    ok = True
    for step in range(args.steps):
        r_ref = ref.step(batches, segment_len=args.segment,
                         recompute=False, tokens=args.tokens, lr=0.01,
                         loss=H.mean_loss)
        r_chk = chk.step(batches, segment_len=args.segment,
                         recompute=True, tokens=args.tokens, lr=0.01,
                         loss=H.mean_loss)
        same_grad = r_ref["grad_checksums"] == r_chk["grad_checksums"]
        same_state = compare(ref, chk, step + 1)
        ok = ok and same_grad and same_state
        print("%-6d %-16.10f %-16.10f %-10s %-10s %-8d" % (
            step, r_ref["losses"][0], r_chk["losses"][0],
            str(same_grad), str(same_state), r_chk["replayed_layers"]))

    print()
    print("peak activation bytes: save_all=%d recompute=%d (%.1f%% saved)"
          % (r_ref["peak_bytes"], r_chk["peak_bytes"],
             100.0 * (1 - r_chk["peak_bytes"] / r_ref["peak_bytes"])))
    print("registered bytes after the last step: save_all=%d recompute=%d"
          % (r_ref["current_bytes"], r_chk["current_bytes"]))
    print()
    print("RESULT:", "BIT-IDENTICAL" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
