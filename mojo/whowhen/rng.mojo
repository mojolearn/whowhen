# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""NumPy's default generator, bit for bit: `np.random.default_rng(seed)` and `default_rng([a, b])`.

PCG64 (XSL-RR 128/64) seeded through SeedSequence, and the Generator methods whowhen calls:
`random`, `integers` (Lemire's method, the 32-bit path drawing from PCG64's buffered 32-bit output),
`shuffle` (masked rejection, `random_interval`), and `choice(n, size, replace=False)` (Floyd's
algorithm or a tail shuffle, then a Lemire shuffle). Ported from numpy 2.5.5:
numpy/random/bit_generator.pyx, src/pcg64/pcg64.h, src/distributions/distributions.c,
_generator.pyx. Integer arithmetic only, so every machine draws the same numbers.
"""

comptime _MULT: UInt128 = (UInt128(2549297995355413924) << 64) | UInt128(4865540595714422341)
comptime _M64: UInt128 = UInt128(0xFFFFFFFFFFFFFFFF)

comptime _INIT_A: UInt32 = 0x43B0D7E5
comptime _MULT_A: UInt32 = 0x931E8875
comptime _INIT_B: UInt32 = 0x8B51F9DD
comptime _MULT_B: UInt32 = 0x58F38DED
comptime _MIX_MULT_L: UInt32 = 0xCA01F9DD
comptime _MIX_MULT_R: UInt32 = 0x4973F715
comptime _POOL = 4


def _hashmix(value: UInt32, mut hash_const: UInt32) -> UInt32:
    var v = value ^ hash_const
    hash_const = hash_const * _MULT_A
    v = v * hash_const
    v ^= v >> 16
    return v


def _mix(x: UInt32, y: UInt32) -> UInt32:
    var r = _MIX_MULT_L * x - _MIX_MULT_R * y
    r ^= r >> 16
    return r


def _words(n: UInt64) -> List[UInt32]:
    """A non-negative integer as uint32 words, lowest first; 0 is one word."""
    var out = List[UInt32]()
    if n == 0:
        out.append(0)
        return out^
    var v = n
    while v > 0:
        out.append(UInt32(v & 0xFFFFFFFF))
        v >>= 32
    return out^


def seed_state(entropy: List[UInt64]) -> List[UInt64]:
    """SeedSequence(entropy).generate_state(4, uint64) for a sequence of non-negative integers."""
    var ent = List[UInt32]()
    for e in entropy:
        for w in _words(e):
            ent.append(w)
    var pool = List[UInt32](length=_POOL, fill=0)
    var hc = _INIT_A
    for i in range(_POOL):
        if i < len(ent):
            pool[i] = _hashmix(ent[i], hc)
        else:
            pool[i] = _hashmix(0, hc)
    for i_src in range(_POOL):
        for i_dst in range(_POOL):
            if i_src != i_dst:
                pool[i_dst] = _mix(pool[i_dst], _hashmix(pool[i_src], hc))
    for i_src in range(_POOL, len(ent)):
        for i_dst in range(_POOL):
            pool[i_dst] = _mix(pool[i_dst], _hashmix(ent[i_src], hc))
    var hb = _INIT_B
    var words = List[UInt32](length=8, fill=0)
    for i in range(8):
        var d = pool[i % _POOL]
        d ^= hb
        hb = hb * _MULT_B
        d = d * hb
        d ^= d >> 16
        words[i] = d
    var out = List[UInt64](length=4, fill=0)
    for k in range(4):
        out[k] = (UInt64(words[2 * k]) & 0xFFFFFFFF) | ((UInt64(words[2 * k + 1]) & 0xFFFFFFFF) << 32)
    return out^


def _gen_mask(max: UInt64) -> UInt64:
    var m = max
    m |= m >> 1
    m |= m >> 2
    m |= m >> 4
    m |= m >> 8
    m |= m >> 16
    m |= m >> 32
    return m


struct Generator(Movable):
    """np.random.Generator(PCG64(seed)), the methods whowhen uses."""

    var state: UInt128
    var inc: UInt128
    var has32: Bool
    var u32: UInt32

    @staticmethod
    def seeded(seed: Int) -> Generator:
        """default_rng(seed) for a non-negative integer seed."""
        var e = List[UInt64]()
        e.append(UInt64(seed))
        return Generator(e)

    @staticmethod
    def seeded2(a: Int, b: Int) -> Generator:
        """default_rng([a, b])."""
        var e = List[UInt64]()
        e.append(UInt64(a))
        e.append(UInt64(b))
        return Generator(e)

    def __init__(out self, entropy: List[UInt64]):
        """default_rng(entropy) for a list of non-negative integers (default_rng([seed, b]))."""
        var v = seed_state(entropy)
        var s = (UInt128(v[0]) << 64) | UInt128(v[1])
        var i = (UInt128(v[2]) << 64) | UInt128(v[3])
        self.state = 0
        self.inc = (i << 1) | 1
        self.has32 = False
        self.u32 = 0
        self._step()
        self.state = self.state + s
        self._step()

    @always_inline
    def _step(mut self):
        self.state = self.state * _MULT + self.inc

    def next64(mut self) -> UInt64:
        self._step()
        var hi = UInt64(self.state >> 64)
        var lo = UInt64(self.state & _M64)
        var x = hi ^ lo
        var rot = hi >> 58
        return (x >> rot) | (x << ((64 - rot) & 63))

    def next32(mut self) -> UInt32:
        if self.has32:
            self.has32 = False
            return self.u32
        var n = self.next64()
        self.has32 = True
        self.u32 = UInt32(n >> 32)
        return UInt32(n & 0xFFFFFFFF)

    def random(mut self) -> Float64:
        """Generator.random(): a double in [0, 1)."""
        return Float64(self.next64() >> 11) * (1.0 / 9007199254740992.0)

    def _lemire32(mut self, rng: UInt32) -> UInt32:
        var excl = rng + 1
        var m = (UInt64(self.next32()) & 0xFFFFFFFF) * (UInt64(excl) & 0xFFFFFFFF)
        var left = UInt32(m & 0xFFFFFFFF)
        if left < excl:
            var threshold = (UInt32(0xFFFFFFFF) - rng) % excl
            while left < threshold:
                m = (UInt64(self.next32()) & 0xFFFFFFFF) * (UInt64(excl) & 0xFFFFFFFF)
                left = UInt32(m & 0xFFFFFFFF)
        return UInt32(m >> 32)

    def _lemire64(mut self, rng: UInt64) -> UInt64:
        var excl = rng + 1
        var m = UInt128(self.next64()) * UInt128(excl)
        var left = UInt64(m & _M64)
        if left < excl:
            var threshold = (UInt64(0xFFFFFFFFFFFFFFFF) - rng) % excl
            while left < threshold:
                m = UInt128(self.next64()) * UInt128(excl)
                left = UInt64(m & _M64)
        return UInt64(m >> 64)

    def bounded(mut self, rng: UInt64) -> UInt64:
        """random_bounded_uint64(off=0, rng, use_masked=False): a value in [0, rng]."""
        if rng == 0:
            return 0
        if rng <= 0xFFFFFFFF:
            if rng == 0xFFFFFFFF:
                return UInt64(self.next32()) & 0xFFFFFFFF
            return UInt64(self._lemire32(UInt32(rng & 0xFFFFFFFF))) & 0xFFFFFFFF
        if rng == 0xFFFFFFFFFFFFFFFF:
            return self.next64()
        return self._lemire64(rng)

    def integers(mut self, low: Int, high: Int) -> Int:
        """Generator.integers(low, high): one int64 in [low, high). high > low."""
        return low + Int(self.bounded(UInt64(high - 1 - low)))

    def interval(mut self, max: UInt64) -> UInt64:
        """random_interval(max): masked rejection, used by Generator.shuffle."""
        if max == 0:
            return 0
        var mask = _gen_mask(max)
        var value: UInt64
        if max <= 0xFFFFFFFF:
            value = (UInt64(self.next32()) & 0xFFFFFFFF) & mask
            while value > max:
                value = (UInt64(self.next32()) & 0xFFFFFFFF) & mask
        else:
            value = self.next64() & mask
            while value > max:
                value = self.next64() & mask
        return value

    def shuffle(mut self, mut x: List[Int]):
        """Generator.shuffle on a 1-D array."""
        var n = len(x)
        if n == 0:
            return
        var i = n - 1
        while i >= 1:
            var j = Int(self.interval(UInt64(i)))
            var t = x[j]
            x[j] = x[i]
            x[i] = t
            i -= 1

    def _shuffle_int(mut self, mut data: List[Int], n: Int, first: Int):
        var i = n - 1
        while i >= first:
            var j = Int(self.bounded(UInt64(i)))
            var t = data[j]
            data[j] = data[i]
            data[i] = t
            i -= 1

    def choice(mut self, pop: Int, size: Int) -> List[Int]:
        """Generator.choice(pop, size, replace=False): `size` distinct values of 0 .. pop-1."""
        if pop > 10000 and size > pop // 50:
            var idx = List[Int](capacity=pop)
            for k in range(pop):
                idx.append(k)
            self._shuffle_int(idx, pop, max(pop - size, 1))
            var out = List[Int](capacity=size)
            for k in range(pop - size, pop):
                out.append(idx[k])
            return out^
        var out = List[Int](length=size, fill=0)
        var set_size = UInt64(1.2 * Float64(size))
        var mask = _gen_mask(set_size)
        set_size = 1 + mask
        comptime EMPTY = UInt64(0xFFFFFFFFFFFFFFFF)
        var hash_set = List[UInt64](length=Int(set_size), fill=EMPTY)
        for j in range(pop - size, pop):
            var val = self.bounded(UInt64(j))
            var loc = val & mask
            while hash_set[Int(loc)] != EMPTY and hash_set[Int(loc)] != val:
                loc = (loc + 1) & mask
            if hash_set[Int(loc)] == EMPTY:
                hash_set[Int(loc)] = val
                out[j - pop + size] = Int(val)
            else:
                loc = UInt64(j) & mask
                while hash_set[Int(loc)] != EMPTY:
                    loc = (loc + 1) & mask
                hash_set[Int(loc)] = UInt64(j)
                out[j - pop + size] = j
        self._shuffle_int(out, size, 1)
        return out^
