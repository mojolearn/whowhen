# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""NumPy's numerics where whowhen's results depend on their exact bits.

`np.sum` / `np.mean` of a float64 array is a pairwise sum over the whole array, starting from -0.0
(numpy/_core/src/umath/loops_utils.h.src); `np.percentile` and `np.quantile` with the default
method are the linear rule with numpy's two-sided lerp (numpy/lib/_function_base_impl.py). Sorting
is a stable merge sort, NaN last, as numpy's `kind="stable"`. Every helper here works on integer
positions or follows numpy's order of float operations, so the same inputs give the same bits on
every machine.
"""
from std.memory import bitcast



def pairwise_sum(a: List[Float64], start: Int, n: Int) -> Float64:
    if n < 8:
        var res: Float64 = -0.0
        for i in range(n):
            res += a[start + i]
        return res
    if n <= 128:
        var r0 = a[start + 0]
        var r1 = a[start + 1]
        var r2 = a[start + 2]
        var r3 = a[start + 3]
        var r4 = a[start + 4]
        var r5 = a[start + 5]
        var r6 = a[start + 6]
        var r7 = a[start + 7]
        var i = 8
        while i < n - (n % 8):
            r0 += a[start + i + 0]
            r1 += a[start + i + 1]
            r2 += a[start + i + 2]
            r3 += a[start + i + 3]
            r4 += a[start + i + 4]
            r5 += a[start + i + 5]
            r6 += a[start + i + 6]
            r7 += a[start + i + 7]
            i += 8
        var res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        while i < n:
            res += a[start + i]
            i += 1
        return res
    var n2 = n // 2
    n2 -= n2 % 8
    return pairwise_sum(a, start, n2) + pairwise_sum(a, start + n2, n - n2)


def np_sum(a: List[Float64]) -> Float64:
    return pairwise_sum(a, 0, len(a))


def np_mean(a: List[Float64]) -> Float64:
    return np_sum(a) / Float64(len(a))


def nan64() -> Float64:
    var z: Float64 = 0.0
    return z / z


def is_nan(x: Float64) -> Bool:
    return x != x


@always_inline
def _less(a: Float64, b: Float64) -> Bool:
    """numpy's sort order: NaN after every number."""
    if is_nan(a):
        return False
    if is_nan(b):
        return True
    return a < b


def argsort_stable(keys: List[Float64]) -> List[Int]:
    """np.argsort(keys, kind="stable")."""
    var n = len(keys)
    var idx = List[Int](capacity=n)
    for i in range(n):
        idx.append(i)
    var tmp = List[Int](length=n, fill=0)
    var width = 1
    while width < n:
        var lo = 0
        while lo < n:
            var mid = min(lo + width, n)
            var hi = min(lo + 2 * width, n)
            var i = lo
            var j = mid
            var k = lo
            while i < mid and j < hi:
                if _less(keys[idx[j]], keys[idx[i]]):
                    tmp[k] = idx[j]
                    j += 1
                else:
                    tmp[k] = idx[i]
                    i += 1
                k += 1
            while i < mid:
                tmp[k] = idx[i]
                i += 1
                k += 1
            while j < hi:
                tmp[k] = idx[j]
                j += 1
                k += 1
            lo += 2 * width
        for t in range(n):
            idx[t] = tmp[t]
        width *= 2
    return idx^


def argsort_stable_int(keys: List[Int]) -> List[Int]:
    var f = List[Float64](capacity=len(keys))
    for k in keys:
        f.append(Float64(k))
    return argsort_stable(f)


def lexsort2(primary: List[Int], secondary: List[Float64]) -> List[Int]:
    """np.lexsort((secondary, primary)): by primary, then secondary, then position."""
    var o = argsort_stable(secondary)
    var p = List[Float64](capacity=len(o))
    for i in o:
        p.append(Float64(primary[i]))
    var o2 = argsort_stable(p)
    var out = List[Int](capacity=len(o))
    for i in o2:
        out.append(o[i])
    return out^


def searchsorted_left(a: List[Float64], lo: Int, hi: Int, v: Float64) -> Int:
    """First position in a[lo:hi] (sorted, NaN last) where v could go keeping order, as lo + numpy's index."""
    var l = lo
    var h = hi
    while l < h:
        var m = (l + h) // 2
        if _less(a[m], v):
            l = m + 1
        else:
            h = m
    return l


def searchsorted_right(a: List[Float64], lo: Int, hi: Int, v: Float64) -> Int:
    var l = lo
    var h = hi
    while l < h:
        var m = (l + h) // 2
        if _less(v, a[m]):
            h = m
        else:
            l = m + 1
    return l


def searchsorted_left_int(a: List[Int], lo: Int, hi: Int, v: Int) -> Int:
    var l = lo
    var h = hi
    while l < h:
        var m = (l + h) // 2
        if a[m] < v:
            l = m + 1
        else:
            h = m
    return l


def searchsorted_right_int(a: List[Int], lo: Int, hi: Int, v: Int) -> Int:
    var l = lo
    var h = hi
    while l < h:
        var m = (l + h) // 2
        if v < a[m]:
            h = m
        else:
            l = m + 1
    return l


def sorted_copy(a: List[Float64]) -> List[Float64]:
    var o = argsort_stable(a)
    var out = List[Float64](capacity=len(a))
    for i in o:
        out.append(a[i])
    return out^


def lerp(a: Float64, b: Float64, t: Float64) -> Float64:
    var d = b - a
    if t >= 0.5:
        return b - d * (1.0 - t)
    return a + d * t


def quantile(a: List[Float64], q: Float64) -> Float64:
    """np.quantile(a, q), method "linear". NaN if a holds a NaN (numpy's answer)."""
    var s = sorted_copy(a)
    var n = len(s)
    if n == 0:
        return nan64()
    if is_nan(s[n - 1]):
        return s[n - 1]
    var v = Float64(n - 1) * q
    var prev = Float64(Int(v))  # floor: v >= 0
    var p = Int(prev)
    var nx = p + 1
    var g = v - prev
    if p < 0:
        p = 0
        nx = 0
    if p > n - 1:
        p = n - 1
    if nx > n - 1:
        nx = n - 1
    if p == n - 1:
        nx = n - 1
    return lerp(s[p], s[nx], g)


def percentile(a: List[Float64], q: Float64) -> Float64:
    """np.percentile(a, q): q / 100 then the linear quantile."""
    return quantile(a, q / 100.0)


def unique_sorted_int(a: List[Int]) -> List[Int]:
    var o = argsort_stable_int(a)
    var out = List[Int]()
    for k in range(len(o)):
        var v = a[o[k]]
        if k == 0 or v != out[len(out) - 1]:
            out.append(v)
    return out^


def bits_hex(x: Float64) -> String:
    """A float64's IEEE-754 bits as 16 hex digits: whowhen's JSON writes floats this way so every
    language reads back the same double."""
    var b = bitcast[DType.uint64](x)
    comptime digits = "0123456789abcdef"
    var s = String("")
    for k in range(16):
        var nib = Int((b >> UInt64(60 - 4 * k)) & 0xF)
        s += String(digits[byte=nib])
    return s^
