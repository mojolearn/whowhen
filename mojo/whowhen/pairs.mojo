# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""Pair construction for the pair tests: whowhen/pairs.py, line for line, in the same order of
random draws. Every function takes and returns row positions into a Frame."""
from whowhen.blake2b import blake2b8
from whowhen.frame import Frame
from whowhen.rng import Generator
from whowhen.util import lexsort2, searchsorted_left, searchsorted_right, searchsorted_left_int, \
    searchsorted_right_int, argsort_stable


def unit_groups(f: Frame, n_groups: Int) -> List[Int]:
    """A fixed group 0 .. n_groups-1 per unit, from BLAKE2b of the unit's label."""
    var out = List[Int](capacity=len(f.unit_labels))
    for lab in f.unit_labels:
        var b = lab.as_bytes()
        var h = blake2b8(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(b.unsafe_ptr())),
                         len(b))
        out.append(Int(h % UInt64(n_groups)))
    return out^


def split_units(f: Frame, k: Int, repeats: Int, use_rng: Bool, mut rng: Generator) -> List[Bool]:
    """Per unit: True = training side."""
    var out = List[Bool](capacity=f.n_units())
    if use_rng:
        var share = 1.0 / Float64(repeats + 1)
        for _ in range(f.n_units()):
            out.append(rng.random() >= share)
        return out^
    var g = unit_groups(f, repeats + 1)
    for u in range(f.n_units()):
        out.append(g[u] != k)
    return out^


@fieldwise_init
struct Pair(Copyable, Movable, ImplicitlyCopyable):
    var a: Int
    var b: Int


def _unique_pairs(pairs: List[Pair]) -> List[Pair]:
    """np.unique(pairs, axis=0): sorted by (a, b), duplicates dropped."""
    var aa = List[Int](capacity=len(pairs))
    var bb = List[Float64](capacity=len(pairs))
    for p in pairs:
        aa.append(p.a)
        bb.append(Float64(p.b))
    var o = lexsort2(aa, bb)
    var out = List[Pair]()
    for i in o:
        var p = pairs[i]
        if len(out) > 0 and out[len(out) - 1].a == p.a and out[len(out) - 1].b == p.b:
            continue
        out.append(p)
    return out^


def within_unit(f: Frame, units: List[Int], lo: Float64, hi: Float64, n_pairs: Int, max_per_unit: Int,
                mut rng: Generator) -> List[Pair]:
    """(first row, second row) of one unit with lo <= time gap <= hi; without a time column any
    two rows of one unit, in either order."""
    var eligible = List[Int]()
    for u in units:
        if f.has_time:
            var span = f.time[f.starts[u + 1] - 1] - f.time[f.starts[u]]
            if span >= lo:
                eligible.append(u)
        elif f.starts[u + 1] - f.starts[u] >= 2:
            eligible.append(u)
    rng.shuffle(eligible)
    var out = List[Pair]()
    for _ in range(max_per_unit):
        for u in eligible:
            if len(out) >= n_pairs:
                break
            var s = f.starts[u]
            var e = f.starts[u + 1]
            if not f.has_time:
                var c = rng.choice(e - s, 2)
                out.append(Pair(s + c[0], s + c[1]))
                continue
            var i = rng.integers(0, e - s)
            var j0 = searchsorted_left(f.time, s, e, f.time[s + i] + lo) - s
            var j1 = searchsorted_right(f.time, s, e, f.time[s + i] + hi) - s
            j0 = max(j0, i + 1)
            if j1 <= j0:
                continue
            out.append(Pair(s + i, s + rng.integers(j0, j1)))
        if len(out) >= n_pairs:
            break
    return _unique_pairs(out)


struct Pool(Movable):
    """Rows of one side, ordered by matching group then time, for control draws."""

    var rows: List[Int]
    var g: List[Int]
    var t: List[Float64]

    def __init__(out self, f: Frame, rows: List[Int]):
        var g = List[Int](capacity=len(rows))
        var t = List[Float64](capacity=len(rows))
        for r in rows:
            g.append(f.stratum[f.unit[r]] if f.has_stratum else 0)
            t.append(f.time[r] if f.has_time else 0.0)
        var o = lexsort2(g, t)
        self.rows = List[Int](capacity=len(rows))
        self.g = List[Int](capacity=len(rows))
        self.t = List[Float64](capacity=len(rows))
        for i in o:
            self.rows.append(rows[i])
            self.g.append(g[i])
            self.t.append(t[i])

    def pick(self, f: Frame, row: Int, unit: Int, mut rng: Generator) -> Int:
        """A random row of another unit in `unit`'s matching group observed at `row`'s time
        (any time without a time column); -1 if there is none."""
        var g = f.stratum[unit] if f.has_stratum else 0
        var i0 = searchsorted_left_int(self.g, 0, len(self.g), g)
        var i1 = searchsorted_right_int(self.g, 0, len(self.g), g)
        if f.has_time:
            var t = f.time[row]
            var a = searchsorted_left(self.t, i0, i1, t)
            var b = searchsorted_right(self.t, i0, i1, t)
            i0 = a
            i1 = b
        if i1 <= i0:
            return -1
        for _ in range(8):
            var j = self.rows[rng.integers(i0, i1)]
            if f.unit[j] != unit:
                return j
        var cand = List[Int]()
        for q in range(i0, i1):
            if f.unit[self.rows[q]] != unit:
                cand.append(self.rows[q])
        if len(cand) == 0:
            return -1
        return cand[rng.integers(0, len(cand))]


def time_order_pairs(f: Frame, lo: Float64, hi: Float64, n_pairs: Int, max_per_unit: Int, mut rng: Generator,
                     placebo: Bool, mut rows: List[Int], mut labels: List[Int]):
    """Rows and labels for the time-order test (label 1 = the later row). With `placebo` the later
    row comes from a different unit observed at the same time."""
    var all_units = List[Int](capacity=f.n_units())
    for u in range(f.n_units()):
        all_units.append(u)
    var pairs = within_unit(f, all_units, lo, hi, n_pairs, max_per_unit, rng)
    if placebo and len(pairs) > 0:
        var every = List[Int](capacity=f.n_rows())
        for r in range(f.n_rows()):
            every.append(r)
        var pool = Pool(f, every)
        var keep = List[Pair]()
        for p in pairs:
            var j = pool.pick(f, p.b, f.unit[p.a], rng)
            if j >= 0:
                keep.append(Pair(p.a, j))
        pairs = keep^
    # rows a then rows b; each (row, label) kept at its first appearance, in order
    var ra = List[Int]()
    var la = List[Int]()
    for p in pairs:
        ra.append(p.a)
        la.append(0)
    for p in pairs:
        ra.append(p.b)
        la.append(1)
    var seen = Dict[Int, Bool]()
    rows = List[Int]()
    labels = List[Int]()
    for i in range(len(ra)):
        var key = ra[i] * 2 + la[i]
        if key in seen:
            continue
        seen[key] = True
        rows.append(ra[i])
        labels.append(la[i])


def reidentification_pairs(f: Frame, lo: Float64, hi: Float64, n_pairs: Int, max_per_unit: Int,
                           mut rng: Generator, train: List[Bool], mut row_a: List[Int], mut row_b: List[Int],
                           mut label: List[Int], mut is_train: List[Bool]):
    """Two rows of one unit (label 1) and the first of them with a row of a matched control unit
    (label 0); anchors and controls from one side of the unit split."""
    var n_tr = 0
    for v in train:
        if v:
            n_tr += 1
    var share = Float64(n_tr) / Float64(len(train))
    var n_train = py_round(Float64(n_pairs) * share)
    row_a = List[Int]()
    row_b = List[Int]()
    label = List[Int]()
    is_train = List[Bool]()
    for side_i in range(2):
        var side = side_i == 0
        var n = n_train if side else n_pairs - n_train
        var units = List[Int]()
        for u in range(len(train)):
            if train[u] == side:
                units.append(u)
        var same = within_unit(f, units, lo, hi, n, max_per_unit, rng)
        var side_rows = List[Int]()
        for r in range(f.n_rows()):
            if train[f.unit[r]] == side:
                side_rows.append(r)
        var pool = Pool(f, side_rows)
        for p in same:
            var j = pool.pick(f, p.b, f.unit[p.a], rng)
            if j >= 0:
                row_a.append(p.a)
                row_b.append(p.b)
                label.append(1)
                is_train.append(side)
                row_a.append(p.a)
                row_b.append(j)
                label.append(0)
                is_train.append(side)


def py_round(x: Float64) -> Int:
    """Python's round(): to the nearest integer, halves to even."""
    var f = Float64(Int(x))
    if x < 0 and f != x:
        f -= 1.0  # floor
    var d = x - f
    var r = Int(f)
    if d > 0.5:
        return r + 1
    if d < 0.5:
        return r
    return r if r % 2 == 0 else r + 1
