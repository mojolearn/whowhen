# SPDX-License-Identifier: Apache-2.0
"""The whowhen library: whowhen's checks behind a plain C interface (include/whowhen.h).

Every address is passed as an integer. Every function returns 0 on success and a negative code on
a refusal, whose words whowhen_last_error answers.
"""
from whowhen.rng import Generator
from whowhen.blake2b import blake2b8
from whowhen.util import np_sum, percentile, argsort_stable

comptime WHOWHEN_ABI_VERSION = 1


@always_inline
def _f64(address: Int) -> MutPointer[Float64, MutUntrackedOrigin]:
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)


@always_inline
def _i64(address: Int) -> MutPointer[Int64, MutUntrackedOrigin]:
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)


@export
def whowhen_abi_version() abi("C") -> Int:
    return WHOWHEN_ABI_VERSION


@export
def whowhen_test_rng(op: Int, seed_a: Int, seed_b: Int, a: Int, b: Int, n: Int, dst: Int) abi("C") -> Int:
    """Test surface for the generator against numpy. seed_b < 0: default_rng(seed_a), else
    default_rng([seed_a, seed_b]). op 0: n x random() (f64); 1: n x integers(a, b) (i64, one call each);
    2: shuffle(arange(n)) (i64); 3: choice(a, n, replace=False) (i64); 4: n x next64 (i64 bits)."""
    var g = Generator.seeded(seed_a) if seed_b < 0 else Generator.seeded2(seed_a, seed_b)
    if op == 0:
        for i in range(n):
            _f64(dst)[i] = g.random()
    elif op == 1:
        for i in range(n):
            _i64(dst)[i] = Int64(g.integers(a, b))
    elif op == 2:
        var x = List[Int](capacity=n)
        for i in range(n):
            x.append(i)
        g.shuffle(x)
        for i in range(n):
            _i64(dst)[i] = Int64(x[i])
    elif op == 3:
        var c = g.choice(a, n)
        for i in range(n):
            _i64(dst)[i] = Int64(c[i])
    elif op == 4:
        for i in range(n):
            _i64(dst)[i] = Int64(Int(g.next64()))
    else:
        return -1
    return 0


@export
def whowhen_test_blake2b8(data: Int, n: Int) abi("C") -> Int:
    return Int(blake2b8(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=data), n))


@export
def whowhen_test_numeric(op: Int, x: Int, n: Int, q: Float64, dst: Int) abi("C") -> Int:
    """op 0: np.sum; 1: np.percentile(x, q); 2: np.argsort(x, kind="stable") (i64 into out)."""
    var a = List[Float64](capacity=n)
    for i in range(n):
        a.append(_f64(x)[i])
    if op == 0:
        _f64(dst)[0] = np_sum(a)
    elif op == 1:
        _f64(dst)[0] = percentile(a, q)
    elif op == 2:
        var o = argsort_stable(a)
        for i in range(n):
            _i64(dst)[i] = Int64(o[i])
    else:
        return -1
    return 0
