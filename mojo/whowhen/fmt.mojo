# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""Text exactly as Python, numpy and pandas write it, for the printed report.

Every number is turned into text from its exact binary value with integer arithmetic (Mojo's own
float-to-text does not round-trip): Python's `format(x, ".3f")` / `"+.3f"`, Python's shortest
`repr(float)`, `format(n, ",")`, numpy's `round(x, 3)` as pandas prints it, pandas' `str(Timedelta)`,
and `DataFrame.round(3).to_string(index=False)` for the report's tables (text columns right-justified
to their widest entry; a number column at least one wider than its header; one space between
columns; a float column with the fewest decimals, at least one, that every value needs).
"""
from std.memory import bitcast
from whowhen.util import is_nan


# ------------------------------------------------------------------ small big integers (base 1e9)


struct Big(Copyable, Movable):
    """A non-negative integer, little-endian limbs of 9 decimal digits."""

    var d: List[UInt64]

    def __init__(out self, v: UInt64):
        self.d = List[UInt64]()
        var x = v
        if x == 0:
            self.d.append(0)
        while x > 0:
            self.d.append(x % 1000000000)
            x //= 1000000000

    def mul(mut self, k: UInt64):
        var carry: UInt64 = 0
        for i in range(len(self.d)):
            var t = UInt128(self.d[i]) * UInt128(k) + UInt128(carry)
            self.d[i] = UInt64(t % 1000000000)
            carry = UInt64(t // 1000000000)
        while carry > 0:
            self.d.append(carry % 1000000000)
            carry //= 1000000000

    def pow2(mut self, n: Int):
        var k = n
        while k >= 30:
            self.mul(UInt64(1) << 30)
            k -= 30
        if k > 0:
            self.mul(UInt64(1) << UInt64(k))

    def pow10(mut self, n: Int):
        var k = n
        while k >= 9:
            self.mul(1000000000)
            k -= 9
        if k > 0:
            var p: UInt64 = 1
            for _ in range(k):
                p *= 10
            self.mul(p)

    def add(mut self, o: Big):
        var n = max(len(self.d), len(o.d))
        while len(self.d) < n:
            self.d.append(0)
        var carry: UInt64 = 0
        for i in range(n):
            var t = self.d[i] + (o.d[i] if i < len(o.d) else 0) + carry
            self.d[i] = t % 1000000000
            carry = t // 1000000000
        if carry > 0:
            self.d.append(carry)

    def trim(mut self):
        while len(self.d) > 1 and self.d[len(self.d) - 1] == 0:
            _ = self.d.pop()


def cmp(a: Big, b: Big) -> Int:
    var x = a.copy()
    var y = b.copy()
    x.trim()
    y.trim()
    if len(x.d) != len(y.d):
        return -1 if len(x.d) < len(y.d) else 1
    var i = len(x.d) - 1
    while i >= 0:
        if x.d[i] != y.d[i]:
            return -1 if x.d[i] < y.d[i] else 1
        i -= 1
    return 0


def _scaled(m: UInt64, two: Int, ten: Int) -> Big:
    """m * 2**two * 10**ten for two, ten >= 0."""
    var b = Big(m)
    b.pow2(two)
    b.pow10(ten)
    return b^


# ------------------------------------------------------------------ Python's repr(float)


def _parts(x: Float64, mut m: UInt64, mut e: Int):
    """|x| = m * 2**e, m an integer (53 bits, fewer for a subnormal)."""
    var b = bitcast[DType.uint64](x) & 0x7FFFFFFFFFFFFFFF
    var be = Int(b >> 52)
    var frac = b & 0xFFFFFFFFFFFFF
    if be == 0:
        m = frac
        e = -1074
    else:
        m = frac | (UInt64(1) << 52)
        e = be - 1075


def _digits(v: UInt64) -> String:
    return String(Int(v)) if v < 9223372036854775807 else String(v)


def py_repr(x: Float64) -> String:
    """repr(x) for a Python float (and str() of a numpy float64)."""
    if is_nan(x):
        return "nan"
    var neg = (bitcast[DType.uint64](x) >> 63) == 1
    var sign = String("-") if neg else String("")
    var ax = -x if neg else x
    if ax == Float64.MAX_FINITE * 2.0:
        return sign + "inf"
    if ax == 0:
        return sign + "0.0"
    var m: UInt64 = 0
    var e = 0
    _parts(ax, m, e)
    # the value and the two ends of its rounding interval, as integers over 2**(2 - e):
    # x = 4m, high = 4m + 2, low = 4m - 2 (4m - 1 just above a power of two, where the gap below halves)
    var boundary = m == (UInt64(1) << 52) and e > -1074
    var lo_off: UInt64 = 1 if boundary else 2
    var even = m % 2 == 0
    # exponent of the leading digit: 10**E10 <= x < 10**(E10 + 1)
    var e10 = _floor_log10(ax)
    # fix the estimate exactly
    while True:
        if _cmp_pow10(m, e, 4, e10) < 0:  # x < 10**e10
            e10 -= 1
            continue
        if _cmp_pow10(m, e, 4, e10 + 1) >= 0:  # x >= 10**(e10+1)
            e10 += 1
            continue
        break
    for p in range(1, 18):
        # candidate digits c (p of them): c = round_half_even(x * 10**(p - 1 - e10))
        var t = p - 1 - e10
        var c = _round_scaled(m, e, t)
        var ee = e10
        var top: UInt64 = 1
        for _ in range(p):
            top *= 10
        if c >= top:  # rounded up to 10**p
            c //= 10
            ee += 1
            t -= 1
        # try c, then its neighbours, keeping the closest that reads back as x
        var best: UInt64 = 0
        var found = False
        for delta in range(3):
            var cc = c
            if delta == 1:
                cc = c + 1
            elif delta == 2:
                if c == 0:
                    continue
                cc = c - 1
            if cc == 0:
                continue
            if _inside(m, e, cc, t, lo_off, even):
                best = cc
                found = True
                break
        if found:
            return sign + _layout(best, ee, p)
    return sign + "nan"


def _floor_log10(ax: Float64) -> Int:
    var k = 0
    var v = ax
    if v >= 1.0:
        while v >= 10.0:
            v /= 10.0
            k += 1
    else:
        while v < 1.0:
            v *= 10.0
            k -= 1
    return k


def _cmp_pow10(m: UInt64, e: Int, mul4: Int, k: Int) -> Int:
    """Sign of x - 10**k, x = m * 2**e."""
    # compare m * 2**e with 10**k: bring both to integers
    var two_l = e if e > 0 else 0
    var two_r = -e if e < 0 else 0
    var ten_l = -k if k < 0 else 0
    var ten_r = k if k > 0 else 0
    var left = _scaled(m, two_l, ten_l)
    var right = _scaled(1, two_r, ten_r)
    _ = mul4
    return cmp(left, right)


def _round_scaled(m: UInt64, e: Int, t: Int) -> UInt64:
    """round_half_even(m * 2**e * 10**t), known to be below 10**18."""
    # value = A / B with A = m * 2**max(e,0) * 10**max(t,0), B = 2**max(-e,0) * 10**max(-t,0)
    var A = _scaled(m, e if e > 0 else 0, t if t > 0 else 0)
    var B = _scaled(1, -e if e < 0 else 0, -t if t < 0 else 0)
    # q = floor(A / B) by binary search on q < 10**18
    var lo: UInt64 = 0
    var hi: UInt64 = 2000000000000000000
    while lo < hi:
        var mid = lo + (hi - lo + 1) // 2
        var mb = B.copy()
        mb.mul(mid)
        if cmp(mb, A) <= 0:
            lo = mid
        else:
            hi = mid - 1
    var q = lo
    # remainder test: 2*(A - q*B) vs B
    var qb = B.copy()
    qb.mul(q)
    var twoA = A.copy()
    twoA.mul(2)
    var twoqb = qb.copy()
    twoqb.mul(2)
    var bb = B.copy()
    var lhs = twoqb.copy()
    lhs.add(bb)  # 2qB + B: the midpoint between q and q+1, times 2B
    var c = cmp(twoA, lhs)
    if c > 0 or (c == 0 and q % 2 == 1):
        return q + 1
    return q


def _inside(m: UInt64, e: Int, c: UInt64, t: Int, lo_off: UInt64, even: Bool) -> Bool:
    """Is c * 10**(-t) within x's rounding interval (ends included when m is even)?
    Compare 4 * c * 10**(-t) with (4m - lo_off) * 2**e and (4m + 2) * 2**e."""
    var lo_m = UInt64(4) * m - lo_off
    var hi_m = UInt64(4) * m + 2
    # left: 4c * 2**max(-e,0) * 10**max(-t,0) ; right: n * 2**max(e,0) * 10**max(t,0)
    var cl = _scaled(UInt64(4) * c, -e if e < 0 else 0, -t if t < 0 else 0)
    var lo_r = _scaled(lo_m, e if e > 0 else 0, t if t > 0 else 0)
    var hi_r = _scaled(hi_m, e if e > 0 else 0, t if t > 0 else 0)
    var a = cmp(cl, lo_r)
    var b = cmp(cl, hi_r)
    if even:
        return a >= 0 and b <= 0
    return a > 0 and b < 0


def _layout(c: UInt64, e10: Int, p: Int) -> String:
    """Python's repr layout of the digits of c (p digits, trailing zeros dropped) times 10**(e10 - p + 1)."""
    var s = _digits(c)
    # drop trailing zeros
    var n = s.byte_length()
    var b = s.as_bytes()
    while n > 1 and b[n - 1] == 48:
        n -= 1
    var ds = String(unsafe_from_utf8=b[0:n])
    _ = p
    if e10 >= -4 and e10 < 16:
        if e10 >= 0:
            var ip = String("")
            var fp = String("")
            var db = ds.as_bytes()
            for i in range(len(db)):
                if i <= e10:
                    ip += chr(Int(db[i]))
                else:
                    fp += chr(Int(db[i]))
            while ip.byte_length() < e10 + 1:
                ip += "0"
            if fp.byte_length() == 0:
                fp = "0"
            return ip + "." + fp
        var z = String("0.")
        for _ in range(-e10 - 1):
            z += "0"
        return z + ds
    # scientific: d[.ddd]e+XX
    var db2 = ds.as_bytes()
    var mant = String(chr(Int(db2[0])))
    if len(db2) > 1:
        mant += "."
        for i in range(1, len(db2)):
            mant += chr(Int(db2[i]))
    var ex = e10
    var es = String("+") if ex >= 0 else String("-")
    var ax = ex if ex >= 0 else -ex
    var en = String(ax)
    if ax < 10:
        en = "0" + en
    return mant + "e" + es + en


# ------------------------------------------------------------------ format(x, ".3f") and friends


def fixed(x: Float64, d: Int, plus: Bool = False) -> String:
    """format(x, ".{d}f"), or "+.{d}f" with plus: rounded half-even from the exact value."""
    if is_nan(x):
        return "nan"
    var neg = (bitcast[DType.uint64](x) >> 63) == 1
    var ax = -x if neg else x
    var m: UInt64 = 0
    var e = 0
    _parts(ax, m, e)
    var q = _round_scaled(m, e, d) if ax != 0 else UInt64(0)
    var s = _digits(q)
    while s.byte_length() < d + 1:
        s = "0" + s
    var b = s.as_bytes()
    var n = len(b)
    var out = String(unsafe_from_utf8=b[0 : n - d])
    if d > 0:
        out += "." + String(unsafe_from_utf8=b[n - d : n])
    if neg:
        return "-" + out
    if plus:
        return "+" + out
    return out^


def commas(n: Int) -> String:
    """format(n, ",")."""
    var neg = n < 0
    var s = String(-n if neg else n)
    var b = s.as_bytes()
    var out = String("")
    for i in range(len(b)):
        if i > 0 and (len(b) - i) % 3 == 0:
            out += ","
        out += chr(Int(b[i]))
    return ("-" + out) if neg else out^


def np_round3(x: Float64) -> Float64:
    """numpy's round(x, 3): x * 1000, rounded half-even to an integer, / 1000."""
    var y = x * 1000.0
    var f = Float64(Int(y))
    if y < 0 and f != y:
        f -= 1.0
    var r: Float64
    var diff = y - f
    if diff > 0.5:
        r = f + 1.0
    elif diff < 0.5:
        r = f
    else:
        r = f if Int(f) % 2 == 0 else f + 1.0
    if r == 0 and (bitcast[DType.uint64](y) >> 63) == 1:
        r = -0.0
    return r / 1000.0


def timedelta(ns: Int) -> String:
    """pandas' str(Timedelta(ns, unit="ns"))."""
    comptime DAY = 86400 * 1000000000
    var days = ns // DAY
    if ns < 0 and ns % DAY != 0:
        days = -((-ns) // DAY) - 1
    var rem = ns - days * DAY
    var secs = rem // 1000000000
    var frac = rem % 1000000000
    var h = secs // 3600
    var mi = (secs % 3600) // 60
    var s = secs % 60
    var out = String(days) + " days " + ("+" if days < 0 else "") + _two(h) + ":" + _two(mi) + ":" + _two(s)
    if frac != 0:
        if frac % 1000 == 0:
            out += "." + _pad(frac // 1000, 6)
        else:
            out += "." + _pad(frac, 9)
    return out^


def _two(v: Int) -> String:
    return ("0" + String(v)) if v < 10 else String(v)


def _pad(v: Int, w: Int) -> String:
    var s = String(v)
    while s.byte_length() < w:
        s = "0" + s
    return s^


# ------------------------------------------------------------------ DataFrame.round(3).to_string(index=False)


struct Column(Copyable, Movable):
    """kind 0: text; 1: float (printed rounded to 3 decimals); 2: integer."""

    var name: String
    var kind: Int
    var text: List[String]
    var num: List[Float64]
    var ints: List[Int]

    def __init__(out self, name: String, kind: Int):
        self.name = name
        self.kind = kind
        self.text = List[String]()
        self.num = List[Float64]()
        self.ints = List[Int]()


def _cells(c: Column) -> List[String]:
    var out = List[String]()
    if c.kind == 0:
        for t in c.text:
            out.append(t)
        return out^
    if c.kind == 2:
        for v in c.ints:
            out.append(String(v))
        return out^
    var three = List[String]()
    var dec = 1
    for v in c.num:
        if is_nan(v):
            three.append("")
            continue
        var s = fixed(np_round3(v), 3)
        var b = s.as_bytes()
        var n = len(b)
        var need = 3
        while need > 0 and b[n - 4 + need] == 48:
            need -= 1
        if need > dec:
            dec = need
        three.append(s)
    for s in three:
        if s.byte_length() == 0:
            out.append("NaN")
        else:
            var b = s.as_bytes()
            out.append(String(unsafe_from_utf8=b[0 : len(b) - 3 + dec]))
    return out^


def _rjust(s: String, w: Int) -> String:
    var out = String("")
    for _ in range(w - _width(s)):
        out += " "
    return out + s


def _width(s: String) -> Int:
    return s.count_codepoints()


def table(cols: List[Column], rows: Int) -> String:
    var cells = List[List[String]]()
    var widths = List[Int]()
    for c in cols:
        var cs = _cells(c)
        var w = _width(c.name) + (0 if c.kind == 0 else 1)
        for s in cs:
            w = max(w, _width(s))
        widths.append(w)
        cells.append(cs^)
    var lines = List[String]()
    var head = String("")
    for j in range(len(cols)):
        if j > 0:
            head += " "
        head += _rjust(cols[j].name, widths[j])
    lines.append(head)
    for i in range(rows):
        var line = String("")
        for j in range(len(cols)):
            if j > 0:
                line += " "
            line += _rjust(cells[j][i], widths[j])
        lines.append(line)
    var out = String("")
    for i in range(len(lines)):
        if i > 0:
            out += "\n"
        out += lines[i]
    return out^
