"""Memory accounting for saved and expanded activation tensors.

Only activation memory is counted: tensors the engine registers as saved
at segment boundaries and tensors that exist while a segment is expanded
during the backward pass.  Weights and optimizer state are excluded, as
required.

``MemTracker`` is a per-task ledger.  It supports the two accounting modes
the engine needs:

* ``register`` / ``free`` for long lived saved tensors,
* ``expand`` / ``collapse`` for the transient tensors of one segment.

The tracker also keeps a log of events so tests can assert that nothing
leaks across steps and that the peak matches the analytic model.
"""


class MemTracker:
    __slots__ = ("name", "current", "peak", "saved", "expanded", "events")

    def __init__(self, name="task"):
        self.name = name
        self.current = 0
        self.peak = 0
        self.saved = 0      # bytes currently registered as saved
        self.expanded = 0   # bytes currently expanded for recomputation
        self.events = []

    def _add(self, nbytes, kind, label):
        if nbytes < 0:
            raise ValueError("negative byte count")
        self.current += nbytes
        if self.current > self.peak:
            self.peak = self.current
        self.events.append((kind, label, nbytes, self.current))

    def _sub(self, nbytes, kind, label):
        if nbytes > self.current:
            raise ValueError("freeing more than tracked: %s" % (label,))
        self.current -= nbytes
        self.events.append((kind, label, -nbytes, self.current))

    # saved (checkpointed) tensors -------------------------------------
    def register(self, label, nbytes):
        self.saved += nbytes
        self._add(nbytes, "save", label)

    def free_saved(self, label, nbytes):
        self.saved -= nbytes
        self._sub(nbytes, "free-saved", label)

    # expanded (recomputation) tensors --------------------------------
    def expand(self, label, nbytes):
        self.expanded += nbytes
        self._add(nbytes, "expand", label)

    def collapse(self, label, nbytes):
        self.expanded -= nbytes
        self._sub(nbytes, "collapse", label)

    # reporting --------------------------------------------------------
    def snapshot(self):
        return {
            "saved": self.saved,
            "expanded": self.expanded,
            "current": self.current,
            "peak": self.peak,
        }

    def reset_peak(self):
        self.peak = self.current


def activation_bytes(rows, cols, dtype_bytes):
    return rows * cols * dtype_bytes


def analytic_peak(seq_len, micro_batch, hidden, elem_bytes, num_layers,
                  segment_len, internal_factor, boundaries_saved):
    """Peak activation bytes for the checkpointing scheme.

    * ``boundaries_saved`` segment inputs are kept for the whole backward
      pass: ``boundaries_saved * layer_input``.
    * during backward exactly one segment is expanded.  A segment of
      ``segment_len`` layers holds the live input of every layer in it
      plus the ``internal_factor`` x intermediates of one layer being
      differentiated.  Conservatively, ``segment_len * layer_input *
      (1 + internal_factor)``.
    """
    layer_input = seq_len * micro_batch * hidden * elem_bytes
    saved = boundaries_saved * layer_input
    expanded = segment_len * layer_input * (1 + internal_factor)
    return {
        "layer_input_bytes": layer_input,
        "saved_bytes": saved,
        "expanded_bytes": expanded,
        "peak_bytes": saved + expanded,
    }


def speed_ratio(forward_share, backward_share, recomputed_layers, total_layers):
    """Cost model: one step without recompute is F + B.

    With checkpointing the same forward runs once, ``recomputed_layers``
    layers run forward a second time, then the backward pass runs as
    before.  Returns the wall clock ratio.
    """
    base = forward_share + backward_share
    extra = forward_share * (recomputed_layers / float(total_layers))
    return (base + extra) / base
