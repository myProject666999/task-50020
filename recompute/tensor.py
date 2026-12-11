"""Small dense tensor helpers.

Activations are flat Python lists in (seq, batch, hidden) order; shape is
carried alongside and never inferred from the list length.  The helpers
here are the only arithmetic the layers use, so both the ordinary forward
pass and a recomputed one run exactly the same instructions on exactly the
same inputs.
"""


def zeros(n):
    return [0.0] * n


def cast_vec(x, dtype, cast):
    return [cast(v, dtype) for v in x]


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def mul_scalar(a, s):
    return [x * s for x in a]


def mul(a, b):
    return [x * y for x, y in zip(a, b)]


def sum_of(a):
    total = 0.0
    for v in a:
        total += v
    return total


def mean_std(values):
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    m = sum_of(values) / n
    acc = 0.0
    for v in values:
        d = v - m
        acc += d * d
    return m, acc / n


def l2_norm(a):
    acc = 0.0
    for v in a:
        acc += v * v
    return acc ** 0.5


def max_abs(a):
    m = 0.0
    for v in a:
        av = -v if v < 0 else v
        if av > m:
            m = av
    return m


def checksum(a):
    """Order sensitive 64 bit fingerprint; used for fast trace comparison."""
    h = 0xCBF29CE484222325
    for v in a:
        # v is fp32 exact; pack its bits to avoid float hashing surprises
        import struct

        b = struct.unpack(">I", struct.pack(">f", v))[0]
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h
