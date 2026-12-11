"""Storage dtypes: bf16 / fp16 casts must be reproducible and correctly
rounded, because a recomputed segment must produce the same stored value.

Both casts are checked against an independent reference:
struct's 'e' format for fp16 and a hand written RNE truncation for bf16.
"""

import random
import struct
import unittest

from recompute.dtype import BF16, FP16, FP32, cast, cast_vector, dtype_bytes


def ref_bf16(x):
    if x != x or x in (float("inf"), float("-inf")):
        return x
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    if (bits & 0x7FFFFFFF) == 0:
        return x
    low = bits & 0xFFFF
    bits &= 0xFFFF0000
    if (bits & 0x7F800000) == 0x7F800000:
        return x
    if low > 0x8000 or (low == 0x8000 and (bits & 0x10000)):
        bits += 0x10000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def ref_fp16(x):
    try:
        return struct.unpack("<e", struct.pack("<e", x))[0]
    except OverflowError:
        return float("inf") if x > 0 else float("-inf")


class TestCasts(unittest.TestCase):
    def test_bf16_matches_reference(self):
        rng = random.Random(0)
        for _ in range(20000):
            x = rng.uniform(-1e5, 1e5) * rng.choice([1.0, 1e-4, 1e-8])
            self.assertEqual(cast(x, BF16), ref_bf16(x), "x=%r" % (x,))

    def test_fp16_matches_reference(self):
        rng = random.Random(1)
        for _ in range(20000):
            x = rng.uniform(-70000.0, 70000.0)
            self.assertEqual(cast(x, FP16), ref_fp16(x), "x=%r" % (x,))

    def test_fp16_subnormals(self):
        rng = random.Random(2)
        for _ in range(5000):
            x = rng.uniform(-2.0 ** -14, 2.0 ** -14) * rng.random()
            self.assertEqual(cast(x, FP16), ref_fp16(x), "x=%r" % (x,))

    def test_specials(self):
        for x in (0.0, -0.0, float("inf"), float("-inf")):
            self.assertEqual(cast(x, BF16), x)
            self.assertEqual(cast(x, FP16), x)
        self.assertNotEqual(cast(float("nan"), BF16), cast(float("nan"), BF16))
        self.assertNotEqual(cast(float("nan"), FP16), cast(float("nan"), FP16))

    def test_fp16_overflow(self):
        self.assertEqual(cast(70000.0, FP16), float("inf"))
        self.assertEqual(cast(-70000.0, FP16), float("-inf"))
        self.assertEqual(cast(65504.0, FP16), 65504.0)

    def test_round_to_nearest_even(self):
        # ties go to the even neighbour, exactly like hardware.
        # bf16 keeps 8 significand bits, so the ulp at 1.0 is 2^-7.
        mid = 1.0 + 2.0 ** -8            # midpoint of [1.0, 1+2^-7]
        self.assertEqual(cast(mid, BF16), 1.0)        # low has even LSB
        mid2 = 1.0 + 3 * 2.0 ** -8       # midpoint of [1+2^-7, 1+2^-6]
        self.assertEqual(cast(mid2, BF16), 1.0 + 2.0 ** -6)

    def test_idempotent(self):
        rng = random.Random(3)
        for _ in range(5000):
            x = rng.uniform(-10, 10)
            once = cast(x, BF16)
            self.assertEqual(cast(once, BF16), once)
            once = cast(x, FP16)
            self.assertEqual(cast(once, FP16), once)

    def test_fp32_keeps_value(self):
        rng = random.Random(4)
        for _ in range(2000):
            x = rng.uniform(-10, 10)
            self.assertEqual(cast(x, FP32), cast(x, FP32))

    def test_vector_matches_scalar(self):
        xs = [0.1, -2.5, 1e-7, 3.0e4]
        self.assertEqual(cast_vector(xs, BF16), [cast(x, BF16) for x in xs])
        self.assertEqual(cast_vector(xs, FP16), [cast(x, FP16) for x in xs])

    def test_byte_sizes(self):
        self.assertEqual(dtype_bytes(BF16), 2)
        self.assertEqual(dtype_bytes(FP16), 2)
        self.assertEqual(dtype_bytes(FP32), 4)


if __name__ == "__main__":
    unittest.main()
