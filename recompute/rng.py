"""Counter-based (keyed) pseudo random numbers.

The engine must replay exactly the same random choices when a segment is
recomputed during the backward pass, and a step must end at the same
"position" in the random stream whether or not recomputation happened.
A sequential global stream cannot offer both properties: recomputation
either consumes extra draws (shifting every later step) or needs the
position saved for every layer of every segment.

We therefore use a *counter based* generator: every draw is derived from a
key that names what the draw is for -- (task, step, microbatch, layer,
purpose) -- plus an index inside that purpose.  No hidden state exists, so

* recomputation derives the same key and gets the same value;
* a finished step leaves no stream position to advance, so the next step
  starts from exactly the same place with or without recomputation;
* two tasks in one process never share a key (the task id is part of it);
* resuming from a checkpoint needs no RNG state at all: the step number is
  part of the key and is stored in the checkpoint.

The mixing function is splitmix64; keys are folded with the same primitive.
"""

MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15


def _mix(z: int) -> int:
    z = (z + GOLDEN) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def key(*parts: int) -> int:
    """Fold a tuple of integers into one 64 bit key."""
    h = 0x243F6A8885A308D3
    for p in parts:
        if not isinstance(p, int):
            raise TypeError("rng key parts must be integers")
        h = _mix((h ^ (p & MASK64)) & MASK64)
    return h


class CounterRNG:
    """Deterministic stream for one (key, index) pair.

    ``next_u64`` advances a private counter; callers that need to replay a
    computation simply construct a new instance with the same key.
    """

    __slots__ = ("_k", "_i")

    def __init__(self, k: int):
        self._k = k & MASK64
        self._i = 0

    def next_u64(self) -> int:
        v = _mix((self._k ^ _mix(self._i)) & MASK64)
        self._i = (self._i + 1) & MASK64
        return v

    def random(self) -> float:
        """Uniform double in [0, 1) with 53 random bits."""
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))

    def bernoulli(self, p: float) -> bool:
        """True with probability ``p`` (kept exactly comparable)."""
        if p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return self.random() < p

    def state(self):
        """Explicit position, for debugging / introspection only."""
        return (self._k, self._i)


class StreamBook:
    """Derives per-purpose generators for one training step / microbatch.

    ``rng_for`` is the only entry point used by layers; it is a pure
    function of its arguments so the same call during recomputation yields
    the same generator.
    """

    def __init__(self, task_seed: int, step: int, microbatch: int):
        self.task_seed = task_seed & MASK64
        self.step = step
        self.microbatch = microbatch

    def rng_for(self, layer: int, purpose: int) -> CounterRNG:
        return CounterRNG(
            key(self.task_seed, self.step, self.microbatch, layer, purpose)
        )


# purpose tags (stable integers; never reuse for a different meaning)
PURPOSE_DROPOUT = 0x01
PURPOSE_STOCHASTIC_DEPTH = 0x02
