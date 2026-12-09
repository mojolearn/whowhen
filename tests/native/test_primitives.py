# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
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


def _fmt(lib, op, x=0.0, n=0):
    lib.whowhen_test_fmt.restype = ctypes.c_int64
    lib.whowhen_test_fmt.argtypes = [ctypes.c_int64, ctypes.c_double, ctypes.c_int64, ctypes.c_int64,
                                     ctypes.c_int64]
    lib.whowhen_free.argtypes = [ctypes.c_int64]
    p, ln = ctypes.c_int64(0), ctypes.c_int64(0)
    assert lib.whowhen_test_fmt(op, x, n, ctypes.addressof(p), ctypes.addressof(ln)) == 0
    s = ctypes.string_at(p.value, ln.value).decode()
    lib.whowhen_free(p.value)
    return s


def _doubles():
    rng = np.random.default_rng(11)
    out = [0.0, -0.0, 1.0, 0.1, 0.3, 1e16, 1e15, 123456789.0, 1e-4, 1e-5, 0.30000000000000004, 2.75, 4.5,
           5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 0.0005, 0.0015, 0.0025, -0.0005, 2**52 + 0.5,
           9007199254740993.0, 0.1 + 0.2, 1 / 3, 2 / 3]
    out += list(rng.random(300))
    out += list(rng.normal(0, 0.05, 300))
    out += list(rng.random(200) * 10.0 ** rng.integers(-12, 20, 200))
    out += [k / 1000 + 0.0005 for k in range(-50, 50)]
    out += list(np.frombuffer(rng.integers(0, 2**63, 200, dtype=np.int64).tobytes(), np.float64))
    return [float(x) for x in out if np.isfinite(x)]


def test_text_formats(lib):
    import pandas as pd
    for x in _doubles():
        assert _fmt(lib, 0, x) == repr(x), x
        if abs(x) < 1e12:
            assert _fmt(lib, 1, x) == format(x, ".3f"), x
            assert _fmt(lib, 2, x) == format(x, "+.3f"), x
            assert _fmt(lib, 5, x) == "%.3f" % np.round(x, 3), x
    rng = np.random.default_rng(5)
    ns = [0, 1, 500, 1500000000, 90 * 10**9, 6 * 3600 * 10**9, 86400 * 10**9 * 3 + 5, -10**9, -1,
          -86400 * 10**9, -86400 * 10**9 - 1]
    ns += [int(v) for v in rng.integers(-10**15, 10**15, 300)]
    ns += [int(v) * 1000 for v in rng.integers(-10**12, 10**12, 100)]
    for v in ns:
        assert _fmt(lib, 3, n=v) == str(pd.Timedelta(v, unit="ns")), v
    for v in [0, 7, 999, 1000, 123456, -98765432, 10**15]:
        assert _fmt(lib, 4, n=v) == format(v, ","), v


def test_duration(lib):
    import pandas as pd
    lib.whowhen_test_duration.restype = ctypes.c_int64
    lib.whowhen_test_duration.argtypes = [ctypes.c_int64] * 5
    ok = ["12h", "90min", "45s", "30D", "2W", "1.5h", "1h30min", "500ms", "10us", "100ns", "1 days", "2 hours",
          "0.5D", "3d", "1m", "7 minutes", "1.25s", "2w", "36h", "0.001s"]
    for s in ok + ["1M", "1Y", "1y", "1T", "x"]:
        b = s.encode()
        buf = ctypes.create_string_buffer(b, len(b) + 1)
        out = np.zeros(1, np.int64)
        p, ln = ctypes.c_int64(0), ctypes.c_int64(0)
        code = lib.whowhen_test_duration(ctypes.addressof(buf), len(b), out.ctypes.data, ctypes.addressof(p),
                                         ctypes.addressof(ln))
        msg = ctypes.string_at(p.value, ln.value).decode()
        lib.whowhen_free(p.value)
        try:
            want = pd.Timedelta(s).value
        except ValueError as e:
            assert code == 1 and msg == "ValueError: " + str(e), (s, msg, str(e))
            continue
        assert code == 0 and int(out[0]) == want, (s, msg, int(out[0]), want)
