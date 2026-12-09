# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""The table as the core receives it, the Panel (rows deduplicated and sorted) and the Frame each
check draws from: whowhen/panel.py, line for line.

An adapter hands over plain columns. The unit column arrives as codes numbered in the order the
adapter's language sorts the unit values (so sorting by code is sorting by unit), with each unit's
label as text (Python's `str(value)`), which the fixed unit groups hash. A datetime time column
arrives as int64 nanoseconds. Every other column arrives as float64: numbers as they are, text and
categories as codes with NaN for a missing value.
"""
from whowhen.util import argsort_stable, is_nan, nan64, sorted_copy, lexsort2, bits_hex

comptime GROUP_MIN_UNITS = 10


struct Table(Movable):
    var n: Int
    var unit: List[Int]
    var unit_label: List[String]
    var has_time: Bool
    var datetime: Bool
    var time: List[Float64]
    var time_ns: List[Int]
    var has_event: Bool
    var event: List[Float64]
    var cols: List[List[Float64]]
    var col_names: List[String]
    var col_numeric: List[Bool]
    var unit_name: String
    var time_name: String
    var event_name: String

    def __init__(out self):
        self.n = 0
        self.unit = List[Int]()
        self.unit_label = List[String]()
        self.has_time = False
        self.datetime = False
        self.time = List[Float64]()
        self.time_ns = List[Int]()
        self.has_event = False
        self.event = List[Float64]()
        self.cols = List[List[Float64]]()
        self.col_names = List[String]()
        self.col_numeric = List[Bool]()
        self.unit_name = String("")
        self.time_name = String("")
        self.event_name = String("")


@always_inline
def same(a: Float64, b: Float64) -> Bool:
    """Equality with NaN equal to NaN (pandas' grouping and deduplication)."""
    if is_nan(a):
        return is_nan(b)
    return a == b


def _distinct_count(values: List[Float64]) -> Int:
    """nunique(dropna=False)."""
    if len(values) == 0:
        return 0
    var s = sorted_copy(values)
    var c = 1
    for i in range(1, len(s)):
        if not same(s[i], s[i - 1]):
            c += 1
    return c


struct Panel(Movable):
    """whowhen.panel.Panel after its constructor: rows deduplicated on (unit, time) and sorted."""

    var t: Table          # rows in panel order
    var n_units_all: Int
    var groups: List[Int]  # group columns (indices into t.cols), computed once
    var groups_done: Bool

    def __init__(out self, var table: Table):
        var n = table.n
        var keep = List[Int]()
        if not table.has_time:
            keep = argsort_stable_ints(table.unit)
        else:
            var order = lexsort2(table.unit, table.time)
            for k in range(len(order)):
                var i = order[k]
                if k > 0:
                    var j = order[k - 1]
                    if table.unit[i] == table.unit[j] and same(table.time[i], table.time[j]):
                        continue
                keep.append(i)
        self.t = _take(table, keep)
        self.n_units_all = _count_units(self.t.unit)
        self.groups = List[Int]()
        self.groups_done = False
        _ = n

    def group_columns(mut self) -> List[Int]:
        if self.groups_done:
            return self.groups.copy()
        var out = List[Int]()
        var n_units = self.n_units_all
        var starts = unit_starts(self.t.unit)
        for c in range(len(self.t.cols)):
            var col = self.t.cols[c].copy()
            var one_per_unit = True
            for u in range(len(starts) - 1):
                for r in range(starts[u] + 1, starts[u + 1]):
                    if not same(col[r], col[starts[u]]):
                        one_per_unit = False
                        break
                if not one_per_unit:
                    break
            if not one_per_unit:
                continue
            var nv = _distinct_count(col)
            if nv >= 2 and nv * GROUP_MIN_UNITS <= n_units:
                out.append(c)
        self.groups = out.copy()
        self.groups_done = True
        return out^

    def matched_on(mut self) -> List[String]:
        var out = List[String]()
        if self.t.has_time:
            out.append("time")
        if self.t.has_event:
            out.append("event status")
        for c in self.group_columns():
            out.append(self.t.col_names[c])
        return out^


def argsort_stable_ints(a: List[Int]) -> List[Int]:
    var f = List[Float64](capacity=len(a))
    for v in a:
        f.append(Float64(v))
    return argsort_stable(f)


def _count_units(unit: List[Int]) -> Int:
    var c = 0
    for i in range(len(unit)):
        if i == 0 or unit[i] != unit[i - 1]:
            c += 1
    return c


def unit_starts(unit: List[Int]) -> List[Int]:
    """Row positions where each unit starts, and the row count at the end (rows sorted by unit)."""
    var s = List[Int]()
    for i in range(len(unit)):
        if i == 0 or unit[i] != unit[i - 1]:
            s.append(i)
    s.append(len(unit))
    return s^


def _take(t: Table, rows: List[Int]) -> Table:
    var o = Table()
    o.n = len(rows)
    o.has_time = t.has_time
    o.datetime = t.datetime
    o.has_event = t.has_event
    o.unit_label = t.unit_label.copy()
    o.col_names = t.col_names.copy()
    o.col_numeric = t.col_numeric.copy()
    o.unit_name = t.unit_name
    o.time_name = t.time_name
    o.event_name = t.event_name
    for r in rows:
        o.unit.append(t.unit[r])
        if t.has_time:
            o.time.append(t.time[r])
            if t.datetime:
                o.time_ns.append(t.time_ns[r])
        if t.has_event:
            o.event.append(t.event[r])
    for c in range(len(t.cols)):
        var col = List[Float64](capacity=len(rows))
        for r in rows:
            col.append(t.cols[c][r])
        o.cols.append(col^)
    return o^


struct Frame(Movable):
    """whowhen.panel.Frame: plain arrays, rows sorted by (unit, time), units numbered 0.. in order."""

    var unit: List[Int]
    var has_time: Bool
    var time: List[Float64]
    var X: List[Float32]     # rows x k, row-major
    var k: Int
    var columns: List[Int]   # table column indices, in X's order
    var starts: List[Int]
    var unit_labels: List[String]
    var has_y: Bool
    var y: List[Int]
    var n_units_all: Int
    var has_stratum: Bool
    var stratum: List[Int]
    var repeats: Int
    var random: Bool

    def __init__(out self):
        self.unit = List[Int]()
        self.has_time = False
        self.time = List[Float64]()
        self.X = List[Float32]()
        self.k = 0
        self.columns = List[Int]()
        self.starts = List[Int]()
        self.unit_labels = List[String]()
        self.has_y = False
        self.y = List[Int]()
        self.n_units_all = 0
        self.has_stratum = False
        self.stratum = List[Int]()
        self.repeats = 3
        self.random = False

    def n_units(self) -> Int:
        return len(self.starts) - 1

    def n_rows(self) -> Int:
        return len(self.unit)

    def col_pos(self, table_col: Int) -> Int:
        for j in range(len(self.columns)):
            if self.columns[j] == table_col:
                return j
        return -1


def _factorize_first(values: List[Float64]) -> List[Float64]:
    """pd.factorize codes in order of first appearance, NaN for a missing value."""
    var out = List[Float64](capacity=len(values))
    var seen = List[Float64]()
    var order = argsort_stable(values)
    # first appearance of each distinct value: walk values in sorted order, keep the smallest row
    var first_row = List[Int](length=len(values), fill=-1)
    var rep = List[Int](length=len(values), fill=-1)
    var k = 0
    while k < len(order):
        var i = order[k]
        if is_nan(values[i]):
            break
        var j = k
        var minrow = i
        while j < len(order) and values[order[j]] == values[i]:
            if order[j] < minrow:
                minrow = order[j]
            j += 1
        for q in range(k, j):
            rep[order[q]] = minrow
        k = j
    # number the distinct values by their first row
    var firsts = List[Int]()
    for i in range(len(values)):
        if rep[i] == i:
            firsts.append(i)
    var code_of_first = List[Int](length=len(values), fill=-1)
    for c in range(len(firsts)):
        code_of_first[firsts[c]] = c
    for i in range(len(values)):
        if rep[i] < 0:
            out.append(nan64())
        else:
            out.append(Float64(code_of_first[rep[i]]))
    _ = seen^
    _ = first_row^
    return out^


def make_frame(mut p: Panel, columns: List[Int], keep_event_units: Bool, matched: Bool) -> Frame:
    """Panel.frame(columns, keep_event_units, match)."""
    ref t = p.t
    var rows = List[Int]()
    var n = t.n
    if t.has_event and not keep_event_units:
        var bad = List[Bool](length=len(t.unit_label), fill=False)
        for r in range(n):
            var e = t.event[r]
            if not is_nan(e) and e != 0:
                bad[t.unit[r]] = True
        for r in range(n):
            if not bad[t.unit[r]]:
                rows.append(r)
    else:
        for r in range(n):
            rows.append(r)
    var f = Frame()
    f.n_units_all = p.n_units_all
    f.columns = columns.copy()
    f.k = len(columns)
    var code = -1
    var prev = -1
    for r in rows:
        if t.unit[r] != prev:
            code += 1
            prev = t.unit[r]
            f.unit_labels.append(t.unit_label[t.unit[r]])
        f.unit.append(code)
    f.has_time = t.has_time
    if t.has_time:
        for r in rows:
            f.time.append(t.time[r])
    var m = len(rows)
    f.X = List[Float32](length=m * len(columns), fill=0)
    for j in range(len(columns)):
        var c = columns[j]
        var vals = List[Float64](capacity=m)
        for r in rows:
            vals.append(t.cols[c][r])
        if not t.col_numeric[c]:
            vals = _factorize_first(vals)
        for i in range(m):
            f.X[i * len(columns) + j] = Float32(vals[i])
    f.has_y = t.has_event
    if t.has_event:
        for r in rows:
            var e = t.event[r]
            f.y.append(1 if (not is_nan(e) and e != 0) else 0)
    f.starts = unit_starts(f.unit)
    if matched:
        var keys = p.group_columns()
        var nu = f.n_units()
        # per unit: the group columns' values on its first row, then whether it had any event
        var tuples = List[List[Float64]]()
        for u in range(nu):
            var row = rows[f.starts[u]]
            var tup = List[Float64]()
            for c in keys:
                tup.append(t.cols[c][row])
            if t.has_event:
                var any = False
                for i in range(f.starts[u], f.starts[u + 1]):
                    var e = t.event[rows[i]]
                    if not is_nan(e) and e != 0:
                        any = True
                tup.append(1.0 if any else 0.0)
            tuples.append(tup^)
        f.has_stratum = True
        var ids = Dict[String, Int]()
        for u in range(nu):
            var key = String("")
            for q in range(len(tuples[u])):
                var v = tuples[u][q]
                key += "nan," if is_nan(v) else bits_hex(v + 0.0) + ","  # -0.0 + 0.0 is 0.0: one group
            var found = ids.get(key, -1)
            if found < 0:
                found = len(ids)
                ids[key] = found
            f.stratum.append(found)
    return f^
