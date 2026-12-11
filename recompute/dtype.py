"""Deterministic low precision casts (bf16 / fp16) without numpy or torch.

The engine stores activations at layer boundaries in the layer's configured
compute dtype.  Casting must be a pure function of the fp32 value so a
recomputed segment sees exactly the same numbers as the original forward
pass, and so two runs of the same step agree bit for bit.

``cast`` implements round-to-nearest-even, the same rule IEEE hardware
uses.  Only the value is modelled -- the engine never needs the packed
representation, but ``dtype_bytes`` gives the storage size used by the
memory accounting.
"""

import struct

FP32 = "fp32"
FP16 = "fp16"
BF16 = "bf16"

ALL_DTYPES = (FP32, FP16, BF16)

_INFS = (float("inf"), float("-inf"))


def _f32_bits(x: float) -> int:
    try:
        return struct.unpack(">I", struct.pack(">f", x))[0]
    except OverflowError:  # finite Python float beyond fp32 range
        return 0x7F800000 if x > 0 else 0xFF800000


def _bits_f32(b: int) -> float:
    return struct.unpack(">f", struct.pack(">I", b))[0]


def _round_f32(x: float) -> float:
    """Round a Python double into fp32 (no-op for values that fit)."""
    return _bits_f32(_f32_bits(x))


def cast(x: float, dtype: str) -> float:
    """Cast one fp32 value to ``dtype`` and back to a Python float."""
    if dtype == BF16:
        return _narrow_bf16(x)
    if dtype == FP16:
        return _narrow_fp16(x)
    if dtype == FP32:
        return _round_f32(x)
    raise ValueError("unknown dtype %r" % (dtype,))


def _narrow_bf16(x: float) -> float:
    """bf16 keeps 8 significand bits: truncate the low 16 bits with RNE."""
    if x != x or x in _INFS:
        return x
    try:
        bits = struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return x
    if (bits & 0x7FFFFFFF) == 0:
        return x
    low = bits & 0xFFFF
    bits &= 0xFFFF0000
    # Narrowing an fp32 NaN must stay a NaN.
    if (bits & 0x7F800000) == 0x7F800000:
        return x
    if low > 0x8000 or (low == 0x8000 and (bits & 0x10000)):
        bits += 0x10000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _narrow_fp16(x: float) -> float:
    """fp16 keeps 11 significand bits and a 5 bit exponent."""
    if x != x or x in _INFS:
        return x
    if x == 0.0:
        return x
    ax = -x if x < 0 else x
    # The smallest positive fp16 subnormal is 2**-24; below half of it the
    # value rounds to zero.
    if ax < 2.0 ** -25:
        return -0.0 if x < 0 else 0.0
    if ax >= 65520.0:
        return float("-inf") if x < 0 else float("inf")
    try:
        f16 = struct.unpack("<e", struct.pack("<e", x))[0]
    except OverflowError:
        return float("-inf") if x < 0 else float("inf")
    return f16


def cast_vector(v, dtype: str):
    if dtype == BF16:
        return [_narrow_bf16(x) for x in v]
    if dtype == FP16:
        return [_narrow_fp16(x) for x in v]
    return [_round_f32(x) for x in v]


def dtype_bytes(dtype: str) -> int:
    return 4 if dtype == FP32 else 2
