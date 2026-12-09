# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""The whowhen library: whowhen's checks behind a plain C interface (include/whowhen.h).

Every address is passed as an integer. Every function returns 0 on success and a negative code on
a refusal, whose words whowhen_last_error answers.
"""
from std.ffi import external_call
from std.memory import bitcast
from whowhen.rng import Generator
from whowhen.blake2b import blake2b8
from whowhen.util import np_sum, percentile, argsort_stable, is_nan
from whowhen.frame import Table
from whowhen.json import Doc, parse
from whowhen.report import Options, run_report, py_repr
from whowhen.scorer import Scorer
from whowhen.duration import duration_ns, number as parse_number
from whowhen.fmt import py_repr as float_repr, fixed, timedelta, commas, np_round3
from whowhen.citation import citation_text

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


def _give(text: String, out_ptr: Int, out_len: Int):
    """Copy text into a malloc'd buffer (NUL-ended) the caller frees with whowhen_free."""
    var b = text.as_bytes()
    var n = len(b)
    var mem = external_call["malloc", Int](n + 1)
    var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=mem)
    for i in range(n):
        dst[i] = b[i]
    dst[n] = 0
    _i64(out_ptr)[0] = Int64(mem)
    _i64(out_len)[0] = Int64(n)


@export
def whowhen_citation(out_ptr: Int, out_len: Int) abi("C") -> Int:
    """The citation text of this library (whowhen/citation.mojo): the paper's BibTeX entry, then a software entry
    with this library's version and where that release's Version DOI is found. *out_ptr: a malloc'd NUL-ended UTF-8
    text of *out_len bytes, freed with whowhen_free. Every language package prints it and adds nothing."""
    _give(citation_text(), out_ptr, out_len)
    return 0


@export
def whowhen_free(ptr: Int) abi("C") -> Int:
    if ptr != 0:
        external_call["free", NoneType](ptr)
    return 0


def _num(d: Doc, i: Int) raises -> Float64:
    """A number: a JSON number, or "f64:<16 hex digits>" (exact bits)."""
    if d.nodes[i].kind == 2:
        return d.nodes[i].num
    if d.nodes[i].kind == 3 and d.nodes[i].s.startswith("f64:"):
        var bits = UInt64(0)
        var h = d.nodes[i].s.as_bytes()
        for q in range(4, 20):
            var c = Int(h[q])
            var dg = c - 48 if c <= 57 else (c - 87 if c >= 97 else c - 55)
            bits = (bits << 4) | UInt64(dg)
        return bitcast[DType.float64](bits)
    raise Error("whowhen: a number was expected in the request")


def _int(d: Doc, i: Int, default: Int) raises -> Int:
    if d.missing(i):
        return default
    return Int(_num(d, i))


def _bool(d: Doc, i: Int, default: Bool) -> Bool:
    if d.missing(i):
        return default
    return d.nodes[i].b


def _str(d: Doc, i: Int) -> String:
    if d.missing(i):
        return String("")
    return d.nodes[i].s


def _col_index(t: Table, name: String, mut missing: List[String]) -> Int:
    for i in range(len(t.col_names)):
        if t.col_names[i] == name:
            return i
    missing.append(name)
    return -1


def _py_list(names: List[String]) -> String:
    var out = String("[")
    for i in range(len(names)):
        if i > 0:
            out += ", "
        out += py_repr(names[i])
    out += "]"
    return out^


def _add_name(mut names: List[String], name: String):
    for q in names:
        if q == name:
            return
    names.append(name)


def _options(d: Doc, t: Table) raises -> Options:
    var o = Options()
    o.repeats = _int(d, d.get(0, "repeats"), 3)
    o.random = _bool(d, d.get(0, "random"), False)
    o.seed = _int(d, d.get(0, "seed"), 0)
    o.n_pairs = _int(d, d.get(0, "n_pairs"), 20000)
    o.bootstrap = _int(d, d.get(0, "bootstrap"), 2000)
    if not d.missing(d.get(0, "whowhen_version")):
        o.whowhen_version = _str(d, d.get(0, "whowhen_version"))
    if not d.missing(d.get(0, "whowhen_doi")):
        o.whowhen_doi = _str(d, d.get(0, "whowhen_doi"))
    var sd = d.get(0, "scorer_doi")
    if sd >= 0:
        o.scorer_doi = _str(d, sd)  # null: no DOI line
    var hz = d.get(0, "horizon")
    var hv = d.get(0, "horizon_value")
    if not d.missing(hz) or not d.missing(hv):
        if not t.has_time:
            raise Error("ValueError: a horizon needs a time column")
        o.has_horizon = True
        var text = _str(d, d.get(0, "horizon_text"))
        if not d.missing(hv):
            # the adapter already read it (Python: pandas.Timedelta), in the time column's scale
            o.horizon = _num(d, hv)
        elif d.nodes[hz].kind == 3 and not d.nodes[hz].s.startswith("f64:"):
            var given = d.nodes[hz].s
            if text.byte_length() == 0:
                text = given
            if t.datetime:
                o.horizon = Float64(duration_ns(given))
            else:
                o.horizon = parse_number(given)
        else:
            var x = _num(d, hz)
            var shown = String(Int(x)) if Float64(Int(x)) == x else float_repr(x)
            if text.byte_length() == 0:
                text = shown
            if t.datetime:
                raise Error("TypeError: time column " + py_repr(t.time_name) + " is a datetime, so offsets need a "
                            + "unit, for example '6h' or '30D'; got " + shown)
            o.horizon = x
        o.horizon_text = text
    var only = d.get(0, "only")
    if not d.missing(only):
        for c in d.nodes[only].children:
            o.only.append(d.nodes[c].s)
    var f = d.get(0, "features")
    var missing = List[String]()
    var names_flat = List[String]()
    var is_all = False
    if d.missing(f):
        is_all = True
        o.ranked = False
    else:
        o.ranked = True
        var kind = d.nodes[f].kind
        var ch = d.nodes[f].children.copy()
        if kind == 4 and len(ch) == 1 and d.nodes[ch[0]].s == "whowhenall":
            is_all = True
        elif kind == 4:
            o.set_names.append("all")
            var cols = List[Int]()
            for c in ch:
                names_flat.append(d.nodes[c].s)
                cols.append(_col_index(t, d.nodes[c].s, missing))
            o.sets.append(cols^)
        elif kind == 5:
            var keys = d.nodes[f].keys.copy()
            for q in range(len(keys)):
                o.set_names.append(keys[q])
                var cols = List[Int]()
                for c in d.nodes[ch[q]].children:
                    cols.append(_col_index(t, d.nodes[c].s, missing))
                    _add_name(names_flat, d.nodes[c].s)
                o.sets.append(cols^)
        else:
            raise Error("TypeError: features is a list of columns, [\"whowhenall\"], or a dict of named lists")
    if is_all:
        var cols = List[Int]()
        for i in range(len(t.col_names)):
            if t.col_numeric[i]:
                cols.append(i)
                names_flat.append(t.col_names[i])
        o.set_names = List[String]()
        o.set_names.append("all")
        o.sets = List[List[Int]]()
        o.sets.append(cols^)
    for q in names_flat:
        if q == "whowhenall":
            raise Error("ValueError: \"whowhenall\" goes alone: features=[\"whowhenall\"]")
    if len(names_flat) == 0:
        raise Error("ValueError: there are no columns to check")
    for st in o.sets:
        if len(st) == 0:
            raise Error("ValueError: every feature set needs at least one column")
    if len(missing) > 0:
        raise Error("KeyError: feature columns not in the table: " + _py_list(missing))
    var missing2 = List[String]()
    for q in names_flat:
        o.flat.append(_col_index(t, q, missing2))
    return o^


@export
def whowhen_report(request: Int, request_len: Int, n_rows: Int, unit: Int, labels: Int, label_offsets: Int,
                   n_labels: Int, time: Int, event: Int, columns: Int, n_columns: Int, out_ptr: Int,
                   out_len: Int) abi("C") -> Int:
    """Run every check the table supports. request: UTF-8 JSON (request_len bytes) naming the columns
    and options; unit: int64 codes 0 .. n_labels-1 in sorted unit order; labels / label_offsets: each
    unit's label as UTF-8 (n_labels + 1 offsets); time: float64 per row, or int64 nanoseconds when the
    request says datetime, or 0; event: float64 per row or 0; columns: n_columns addresses of float64
    columns. On return *out_ptr holds a malloc'd NUL-ended text of *out_len bytes, freed with
    whowhen_free: the report JSON when the call returns 0, the refusal text otherwise."""
    try:
        var raw = List[UInt8](capacity=request_len)
        var rp = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=request)
        for i in range(request_len):
            raw.append(rp[i])
        var req = parse(String(unsafe_from_utf8=Span(raw)))
        _ = raw^
        var t = Table()
        t.n = n_rows
        t.unit_name = _str(req, req.get(0, "unit_name"))
        t.time_name = _str(req, req.get(0, "time_name"))
        t.event_name = _str(req, req.get(0, "event_name"))
        t.datetime = _bool(req, req.get(0, "datetime"), False)
        var up = _i64(unit)
        for i in range(n_rows):
            t.unit.append(Int(up[i]))
        var lp = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=labels)
        var lo = _i64(label_offsets)
        for u in range(n_labels):
            var bytes = List[UInt8]()
            for q in range(Int(lo[u]), Int(lo[u + 1])):
                bytes.append(lp[q])
            t.unit_label.append(String(unsafe_from_utf8=Span(bytes)))
        if time != 0:
            t.has_time = True
            if t.datetime:
                var tp = _i64(time)
                for i in range(n_rows):
                    t.time_ns.append(Int(tp[i]))
                    t.time.append(Float64(Int(tp[i])))
            else:
                var tp = _f64(time)
                for i in range(n_rows):
                    t.time.append(tp[i])
        if event != 0:
            t.has_event = True
            var ep = _f64(event)
            for i in range(n_rows):
                t.event.append(ep[i])
        var cols_j = req.get(0, "columns")
        if req.missing(cols_j) or len(req.nodes[cols_j].children) != n_columns:
            raise Error("whowhen: the request's columns do not match the column count")
        var cp = _i64(columns)
        for c in range(n_columns):
            var col = List[Float64](capacity=n_rows)
            var p = _f64(Int(cp[c]))
            for i in range(n_rows):
                col.append(p[i])
            t.cols.append(col^)
            var cj = req.nodes[cols_j].children[c]
            t.col_names.append(_str(req, req.get(cj, "name")))
            t.col_numeric.append(_bool(req, req.get(cj, "numeric"), True))
        var opt = _options(req, t)
        var path = _str(req, req.get(0, "mojolearn"))
        if path.byte_length() == 0:
            raise Error("whowhen: the request names no Mojolearn core library (\"mojolearn\")")
        var scorer = Scorer(path)
        var text = run_report(t^, opt, scorer)
        _give(text, out_ptr, out_len)
        return 0
    except e:
        _give(String(e), out_ptr, out_len)
        return 1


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


@export
def whowhen_test_fmt(op: Int, x: Float64, n: Int, out_ptr: Int, out_len: Int) abi("C") -> Int:
    """Test surface for the report's text: op 0 repr(x); 1 format(x, ".3f"); 2 format(x, "+.3f");
    3 str(pd.Timedelta(n, unit="ns")); 4 format(n, ","); 5 format(np.round(x, 3), ".3f")."""
    var s: String
    if op == 0:
        s = float_repr(x)
    elif op == 1:
        s = fixed(x, 3)
    elif op == 2:
        s = fixed(x, 3, True)
    elif op == 3:
        s = timedelta(n)
    elif op == 4:
        s = commas(n)
    else:
        s = fixed(np_round3(x), 3)
    _give(s, out_ptr, out_len)
    return 0


@export
def whowhen_test_duration(text: Int, n: Int, dst: Int, out_ptr: Int, out_len: Int) abi("C") -> Int:
    """Test surface: a horizon string to nanoseconds (into *dst), or the refusal's words."""
    var raw = List[UInt8](capacity=n)
    var tp = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=text)
    for i in range(n):
        raw.append(tp[i])
    try:
        _i64(dst)[0] = Int64(duration_ns(String(unsafe_from_utf8=Span(raw))))
        _give(String(""), out_ptr, out_len)
        return 0
    except e:
        _give(String(e), out_ptr, out_len)
        return 1
