"""Segmented evaluation of the layered network with activation recomputation.

The network is cut into consecutive segments.  With recomputation enabled,
only each segment's input tensor is kept for the backward pass; inside the
backward pass the segment is run forward once more (without side effects)
and differentiated immediately, so at most one segment's intermediates are
alive at a time.

The recomputation is bit-exact because every nondeterministic or stateful
effect in a layer is either

* derived from a counter based key (dropout masks, stochastic depth), which
  the replay reproduces exactly, or
* suppressed during replay (running statistics, monitor hooks), so it is
  applied once per microbatch on the first forward pass only.

Mode ``save_all`` is the reference configuration: it saves every layer's
output and never runs a second forward pass during backward.
"""

from . import memory as _mem
from .layers import build_layer_rngs
from .rng import StreamBook
from .tensor import checksum


def make_segments(num_layers, segment_len):
    """Split ``num_layers`` into consecutive segments.

    Segment lengths may be any value from 1 to 48.  When ``segment_len`` is
    given it applies to every segment; the final segment takes the
    remainder, which may be shorter.  A list may also be passed for mixed
    lengths in one network.
    """
    if isinstance(segment_len, (list, tuple)):
        segs = []
        i = 0
        for L in segment_len:
            if L <= 0:
                raise ValueError("segment length must be positive")
            if i >= num_layers:
                break
            j = min(i + L, num_layers)
            segs.append((i, j))
            i = j
        while i < num_layers:
            j = min(i + segment_len[-1], num_layers)
            segs.append((i, j))
            i = j
        return segs
    if segment_len < 1:
        raise ValueError("segment length must be positive")
    return [(i, min(i + segment_len, num_layers))
            for i in range(0, num_layers, segment_len)]


class Network:
    def __init__(self, layers, rng_task_seed=0, tracker=None, elem_bytes=2,
                 internal_factor=16):
        self.layers = layers
        self.num_layers = len(layers)
        self.task_seed = rng_task_seed
        self.tracker = tracker or _mem.MemTracker()
        self.elem_bytes = elem_bytes          # bf16 storage
        self.internal_factor = internal_factor
        self._step_number = 0

    # ------------------------------------------------------------------
    def forward_segment(self, lo, hi, x, tokens, streams, side_effects):
        """Run layers ``[lo, hi)`` on ``x``; return ``(y, ctxs)``."""
        ctxs = []
        for i in range(lo, hi):
            layer = self.layers[i]
            r_drop, r_depth = build_layer_rngs(streams, i)
            x, ctx = layer.forward(x, tokens, r_drop, r_depth, side_effects)
            ctxs.append(ctx)
        return x, ctxs

    def backward_segment(self, lo, hi, grad_y, ctxs, grads):
        g = grad_y
        for i in range(hi - 1, lo - 1, -1):
            g = self.layers[i].backward(g, ctxs[i - lo], grads[i])
        return g

    # ------------------------------------------------------------------
    def step(self, batches, *, segment_len, recompute, tokens, lr=0.0,
             loss=None):
        """Run one optimisation step over ``batches`` (one per microbatch).

        ``tokens`` is the number of token positions per microbatch.
        ``loss`` is a callable ``(output, index) -> (loss, grad_output)``;
        when it returns an infinite loss the whole step is skipped exactly
        as the framework does: no backward, no recomputation, no parameter
        update, and the random stream is unaffected.

        Returns a dict describing the step (losses, checksums, memory).
        """
        segments = make_segments(self.num_layers, segment_len)
        grads = [layer.zero_grads() for layer in self.layers]
        report = {
            "segments": segments,
            "recompute": recompute,
            "losses": [],
            "skipped": False,
            "outputs": [],
            "grad_checksums": None,
        }
        step_no = self._step_number
        live = []  # (label, nbytes) saved tensors still registered
        replayed = 0
        try:
            for mb, x0 in enumerate(batches):
                streams = StreamBook(self.task_seed, step_no, mb)
                if recompute:
                    # forward: keep only segment inputs; drop everything else
                    x = x0
                    seg_records = []  # (seg_i, lo, hi, input, bytes, label)
                    for seg_i, (lo, hi) in enumerate(segments):
                        label = "step%d.mb%d.seg%d.in" % (step_no, mb, seg_i)
                        nbytes = len(x) * self.elem_bytes
                        self.tracker.register(label, nbytes)
                        live.append((label, nbytes))
                        seg_records.append((seg_i, lo, hi, x, nbytes, label))
                        x, _ = self.forward_segment(
                            lo, hi, x, tokens, streams, side_effects=True)
                    out = x
                else:
                    x = x0
                    ctxs_by_seg = []
                    for seg_i, (lo, hi) in enumerate(segments):
                        x, ctxs = self.forward_segment(
                            lo, hi, x, tokens, streams, side_effects=True)
                        ctxs_by_seg.append(ctxs)
                        # every layer output is kept, in the compute dtype
                        label = "step%d.mb%d.seg%d" % (step_no, mb, seg_i)
                        nbytes = len(x) * self.elem_bytes * (hi - lo)
                        self.tracker.register(label, nbytes)
                        live.append((label, nbytes))
                    out = x

                loss_val, grad_out = loss(out, mb)
                report["losses"].append(loss_val)
                report["outputs"].append(checksum(out))
                if loss_val != loss_val or loss_val in (
                        float("inf"), float("-inf")):
                    # the whole step is skipped: no backward, no recompute.
                    # Free this microbatch's saved tensors and stop.
                    report["skipped"] = True
                    break

                if recompute:
                    g = grad_out
                    # newest segment first; each segment releases its input
                    # as soon as its gradients are done, so at most one
                    # segment is expanded at any moment.
                    for seg_i, lo, hi, seg_in, in_bytes, label in reversed(
                            seg_records):
                        expand_bytes = (
                            len(seg_in) * self.elem_bytes
                            * (hi - lo) * (1 + self.internal_factor))
                        self.tracker.expand(
                            "step%d.mb%d.seg%d.ex" % (step_no, mb, seg_i),
                            expand_bytes)
                        _, ctxs = self.forward_segment(
                            lo, hi, seg_in, tokens, streams, side_effects=False)
                        g = self.backward_segment(lo, hi, g, ctxs, grads)
                        self.tracker.collapse(
                            "step%d.mb%d.seg%d.ex" % (step_no, mb, seg_i),
                            expand_bytes)
                        self.tracker.free_saved(label, in_bytes)
                        live.remove((label, in_bytes))
                        replayed += hi - lo
                else:
                    g = grad_out
                    for seg_i in range(len(segments) - 1, -1, -1):
                        lo, hi = segments[seg_i]
                        g = self.backward_segment(
                            lo, hi, g, ctxs_by_seg[seg_i], grads)

            if not report["skipped"]:
                for layer, gl in zip(self.layers, grads):
                    layer.apply_grads(gl, lr)
                report["grad_checksums"] = [_grad_checksum(gl) for gl in grads]
        finally:
            while live:
                label, nbytes = live.pop()
                self.tracker.free_saved(label, nbytes)
            self._step_number += 1
        report["peak_bytes"] = self.tracker.peak
        report["current_bytes"] = self.tracker.current
        report["replayed_layers"] = replayed
        return report

    _step_number = 0

    # ------------------------------------------------------------------
    def forward_probe(self, x, step, mb, tokens, segment_len):
        """Run a plain forward pass for one microbatch; returns the output.

        Used to show that a microbatch's forward result is independent of
        how many microbatches the step has and of the recompute mode.
        """
        segments = make_segments(self.num_layers, segment_len)
        streams = StreamBook(self.task_seed, step, mb)
        for lo, hi in segments:
            x, _ = self.forward_segment(lo, hi, x, tokens, streams,
                                        side_effects=False)
        return x

    # ------------------------------------------------------------------
    def state_dict(self):
        return {
            "step": self._step_number,
            "layers": [layer.state_dict() for layer in self.layers],
        }

    def load_state_dict(self, st):
        self._step_number = st["step"]
        for layer, ls in zip(self.layers, st["layers"]):
            layer.load_state_dict(ls)


def _grad_checksum(gl):
    return (
        checksum(gl["w"]),
        checksum([gl["b"]]),
        checksum(gl["gamma"]),
        checksum(gl["beta"]),
    )
