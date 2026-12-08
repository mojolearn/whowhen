"""The core's random generator, hash and numerics against numpy, hashlib and scikit-learn: every
value bit for bit. Needs libwhowhen (WHOWHEN_LIB, or build/libwhowhen.* of this checkout)."""
import ctypes
import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _lib():
    path = os.environ.get("WHOWHEN_LIB")
    if not path:
        for ext in ("dylib", "so"):
            p = ROOT / "build" / f"libwhowhen.{ext}"
            if p.exists():
                path = str(p)
    if not path:
        pytest.skip("libwhowhen is not built (mojo/build.sh)")
    return ctypes.CDLL(path)


LIB = None


@pytest.fixture(scope="module")
def lib():
    global LIB
    LIB = LIB or _lib()
    for name in ("whowhen_test_rng", "whowhen_test_numeric", "whowhen_test_blake2b8"):
        getattr(LIB, name).restype = ctypes.c_int64
    LIB.whowhen_test_rng.argtypes = [ctypes.c_int64] * 7
    LIB.whowhen_test_blake2b8.argtypes = [ctypes.c_int64] * 2
    LIB.whowhen_test_numeric.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                         ctypes.c_double, ctypes.c_int64]
    return LIB


def _rng(lib, op, seed, a, b, n, dtype):
    out = np.zeros(max(n, 1), dtype)
    sa, sb = (seed, -1) if isinstance(seed, int) else seed
    assert lib.whowhen_test_rng(op, sa, sb, a, b, n, out.ctypes.data) == 0
    return out[:n]


SEEDS = [0, 1, 7, 12345, 2**31 - 1, 2**40 + 3, (0, 0), (3, 1), (17, 2), (5, 100000)]


@pytest.mark.parametrize("seed", SEEDS)
def test_random_and_integers(lib, seed):
    g = np.random.default_rng(list(seed) if isinstance(seed, tuple) else seed)
    assert np.array_equal(_rng(lib, 0, seed, 0, 0, 1000, np.float64), g.random(1000))
    for low, high in [(0, 2), (0, 7), (3, 1000), (0, 2**31 + 5), (0, 2**33), (-5, 5)]:
        g = np.random.default_rng(list(seed) if isinstance(seed, tuple) else seed)
        want = np.array([g.integers(low, high) for _ in range(300)])
        assert np.array_equal(_rng(lib, 1, seed, low, high, 300, np.int64), want), (low, high)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("n", [0, 1, 2, 3, 10, 257, 5000])
def test_shuffle(lib, seed, n):
    g = np.random.default_rng(list(seed) if isinstance(seed, tuple) else seed)
    x = np.arange(n, dtype=np.int64)
    g.shuffle(x)
    assert np.array_equal(_rng(lib, 2, seed, 0, 0, n, np.int64), x)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("pop,size", [(2, 2), (5, 2), (40, 2), (1000, 37), (20000, 300), (20000, 500),
                                      (50000, 2000)])
def test_choice(lib, seed, pop, size):
    g = np.random.default_rng(list(seed) if isinstance(seed, tuple) else seed)
    want = g.choice(pop, size, replace=False)
    assert np.array_equal(_rng(lib, 3, seed, pop, 0, size, np.int64), want)


@pytest.mark.parametrize("label", ["0", "1", "patient_17", "x" * 127, "y" * 128, "z" * 129,
                                   "é unicode ✓", "", "3.0", "a" * 1000])
def test_blake2b8(lib, label):
    b = label.encode()
    buf = ctypes.create_string_buffer(b, len(b) + 1)
    got = lib.whowhen_test_blake2b8(ctypes.addressof(buf), len(b)) & (2**64 - 1)
    want = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "big")
    assert got == want


def test_sum_percentile_argsort(lib):
    rng = np.random.default_rng(3)
    for n in list(range(1, 40)) + [127, 128, 129, 1000, 8193, 70001]:
        a = rng.random(n) * rng.integers(1, 1000) - 3.0
        out = np.zeros(max(n, 1))
        assert lib.whowhen_test_numeric(0, a.ctypes.data, n, 0.0, out.ctypes.data) == 0
        assert out[0] == np.sum(a), n
        for q in (0.0, 2.5, 50.0, 97.5, 100.0):
            assert lib.whowhen_test_numeric(1, a.ctypes.data, n, q, out.ctypes.data) == 0
            assert out[0] == np.percentile(a, q), (n, q)
        a = np.round(a)  # ties
        a[::7] = np.nan
        idx = np.zeros(n, np.int64)
        assert lib.whowhen_test_numeric(2, a.ctypes.data, n, 0.0, idx.ctypes.data) == 0
        assert np.array_equal(idx, np.argsort(a, kind="stable")), n
