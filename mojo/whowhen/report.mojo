# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""Everything in one call: whowhen/report.py's `report`, from a Table and the request's options to
the report as JSON. The parts run in report.py's order with its skip rules and messages; a part
that raises is listed under "skipped" with its words."""
from whowhen.checks import (
    REID, TIME_ORDER, PLACEBO, kind_name, pair_tests, column_importance, PairTestsOut, TableRow, ImportanceRow,
)
from whowhen.frame import Panel, Table
from whowhen.citation import WHOWHEN_VERSION, WHOWHEN_DOI
from whowhen.json import Obj, jarray, jnum, jstr, jstrs, jint, jbool
from whowhen.scorer import Scorer, N_ESTIMATORS, LEARNING_RATE, MAX_DEPTH
from whowhen.util import is_nan, sorted_copy, argsort_stable
from whowhen.fmt import Column, table as fmt_table, fixed, commas, py_repr as float_repr, timedelta
from whowhen.validation import (
    record_wise_validation, time_only_baseline, Validation, TimeOnly, SPLIT_NONE, SPLIT_CALENDAR,
    SPLIT_CHRONOLOGICAL,
)


struct Options(Movable):
    var set_names: List[String]
    var sets: List[List[Int]]
    var flat: List[Int]
    var ranked: Bool
    var has_horizon: Bool
    var horizon: Float64
    var horizon_text: String
    var repeats: Int
    var random: Bool
    var seed: Int
    var n_pairs: Int
    var bootstrap: Int
    var only: List[String]
    var whowhen_version: String
    var whowhen_doi: String
    var scorer_doi: String

    def __init__(out self):
        self.set_names = List[String]()
        self.sets = List[List[Int]]()
        self.flat = List[Int]()
        self.ranked = False
        self.has_horizon = False
        self.horizon = 0
        self.horizon_text = String("")
        self.repeats = 3
        self.random = False
        self.seed = 0
        self.n_pairs = 20000
        self.bootstrap = 2000
        self.only = List[String]()
        self.whowhen_version = String(WHOWHEN_VERSION)
        self.whowhen_doi = String(WHOWHEN_DOI)
        self.scorer_doi = String("10.5281/zenodo.22068632")


def py_repr(s: String) -> String:
    """Python's repr of a plain string (the quotes report.py's f"{event!r}" prints)."""
    var has_single = False
    var has_double = False
    for c in s.as_bytes():
        if c == 39:
            has_single = True
        if c == 34:
            has_double = True
    var q = "\"" if (has_single and not has_double) else "'"
    var out = String(q)
    for c in s.as_bytes():
        if c == 92:
            out += "\\\\"
        elif c == 39 and q == "'":
            out += "\\'"
        elif c == 10:
            out += "\\n"
        elif c == 9:
            out += "\\t"
        elif c == 13:
            out += "\\r"
        else:
            out += String(unsafe_from_utf8=Span([c]))
    out += q
    return out^


def _median(values: List[Float64]) -> Float64:
    """Series.median(): NaN skipped; the mean of the two middle values for an even count."""
    var v = List[Float64]()
    for x in values:
        if not is_nan(x):
            v.append(x)
    var n = len(v)
    if n == 0:
        var z: Float64 = 0
        return z / z
    var s = sorted_copy(v)
    if n % 2 == 1:
        return s[n // 2]
    return ((-0.0 + s[n // 2 - 1]) + s[n // 2]) / 2.0


def _trunc(x: Float64) -> Float64:
    return Float64(Int(x))


def default_offset(p: Panel, mut lo: Float64, mut hi: Float64) raises:
    """Panel.default_offset: from the median gap between a unit's consecutive rows up to half the
    median span of a unit. A datetime column's medians are whole nanoseconds, truncated as pandas
    does, and so is the halving."""
    var n = p.t.n
    var steps = List[Float64]()
    var spans = List[Float64]()
    var i = 0
    while i < n:
        var j = i
        while j < n and p.t.unit[j] == p.t.unit[i]:
            j += 1
        var mn: Float64 = 0
        var mx: Float64 = 0
        var seen = False
        for q in range(i, j):
            if q > i:
                if p.t.datetime:
                    steps.append(Float64(p.t.time_ns[q] - p.t.time_ns[q - 1]))
                else:
                    steps.append(p.t.time[q] - p.t.time[q - 1])
            var v = Float64(p.t.time_ns[q]) if p.t.datetime else p.t.time[q]
            if is_nan(v):
                continue
            if not seen:
                mn = v
                mx = v
                seen = True
            else:
                if v < mn:
                    mn = v
                if v > mx:
                    mx = v
        if p.t.datetime and seen:
            # exact int64 span
            var a = 0
            var b = 0
            var first = True
            for q in range(i, j):
                var t = p.t.time_ns[q]
                if first:
                    a = t
                    b = t
                    first = False
                else:
                    a = min(a, t)
                    b = max(b, t)
            spans.append(Float64(b - a))
        elif seen:
            spans.append(mx - mn)
        else:
            var z: Float64 = 0
            spans.append(z / z)
        i = j
    var step_med = _median(steps)
    var span_med = _median(spans)
    if is_nan(step_med) or is_nan(span_med):
        raise Error("units have one row each; nothing to pair")
    var span: Float64
    if p.t.datetime:
        step_med = _trunc(step_med)
        span = _trunc(_trunc(span_med) / 2.0)
    else:
        span = span_med / 2.0
    lo = step_med
    hi = span if span > step_med else step_med


struct Report:
    var parts: List[String]
    var skipped: List[String]  # "part" then message, as Obj members

    def __init__(out self):
        self.parts = List[String]()
        self.skipped = List[String]()


def _table_json(rows: List[TableRow]) -> String:
    var items = List[String]()
    for r in rows:
        var o = Obj()
        o.str("features", r.features)
        o.num("auc", r.auc)
        o.num("lo", r.lo)
        o.num("hi", r.hi)
        o.num("lowest_run", r.lowest)
        o.num("highest_run", r.highest)
        o.int("test_rows", r.test_rows)
        items.append(o.text())
    return jarray(items)


def _sets_json(names: List[String], sets: List[List[Int]], t: Table) -> String:
    var o = Obj()
    for i in range(len(names)):
        var cols = List[String]()
        for c in sets[i]:
            cols.append(t.col_names[c])
        o.raw(names[i], jstrs(cols))
    return o.text()


def _pair_tests_json(r: PairTestsOut, mut p: Panel, opt: Options, has_offset: Bool, lo: Float64, hi: Float64,
                     scorer_json: String) -> String:
    var info = Obj()
    info.int("n_units", p.n_units_all)
    if r.has_reid:
        info.int("n_units_reidentification", r.n_units_reid)
    else:
        info.null("n_units_reidentification")
    if r.has_time_order:
        info.int("n_units_time_order", r.n_units_time_order)
    else:
        info.null("n_units_time_order")
    if r.has_reid:
        info.raw("matched_on", jstrs(p.matched_on()))
    else:
        info.null("matched_on")
    if has_offset:
        info.raw("offset", jarray([jnum(lo), jnum(hi)]))
    else:
        info.null("offset")
    info.int("repeats", opt.repeats)
    info.int("bootstrap", opt.bootstrap)
    info.int("seed", opt.seed)
    info.bool("random", opt.random)
    info.raw("feature_sets", _sets_json(opt.set_names, opt.sets, p.t))
    info.int("workers", 1)
    var o = Obj()
    o.raw("scorer", scorer_json)
    o.raw("info", info.text())
    for i in range(len(r.kinds)):
        o.raw(kind_name(r.kinds[i]), _table_json(r.tables[i]))
    return o.text()


def _validation_json(v: Validation, features: List[String], opt: Options, split: Int, scorer_json: String,
                     n_units: Int) -> String:
    var info = Obj()
    info.raw("features", jstrs(features))
    info.int("n_units", v.n_units)
    info.int("n_rows", v.n_rows)
    info.num("event_rate", v.event_rate)
    info.bool("random", opt.random)
    if split == SPLIT_NONE:
        info.null("time_split")
    elif split == SPLIT_CALENDAR:
        info.str("time_split", "calendar")
    else:
        info.str("time_split", "chronological")
    if opt.has_horizon:
        info.str("horizon", opt.horizon_text)
    else:
        info.null("horizon")
    if v.has_unfollowed:
        info.int("rows_without_follow_up", v.unfollowed)
    else:
        info.null("rows_without_follow_up")
    info.bool("labels_settled_by_cut", v.settled_by_cut)
    info.int("repeats_requested", opt.repeats)
    info.int("seed", opt.seed)
    info.int("workers", 1)
    var reps = List[String]()
    for r in v.reps:
        var o = Obj()
        o.int("replicate", r.b)
        o.num("auc_record_wise", r.auc_rw)
        o.num("auc_subject_wise", r.auc_sw)
        o.num("gap", r.gap)
        o.int("n_test", r.n_test)
        o.int("n_train", r.n_train)
        o.int("n_test_units", r.n_test_units)
        o.num("leak_share_0", r.share0)
        o.num("leak_share_1", r.share1)
        reps.append(o.text())
    var o = Obj()
    o.num("gap", v.gap)
    o.num("lo", v.lo)
    o.num("hi", v.hi)
    o.num("auc_record_wise", v.auc_rw)
    o.num("auc_subject_wise", v.auc_sw)
    o.int("repeats", len(v.reps))
    o.raw("scorer", scorer_json)
    o.raw("info", info.text())
    o.raw("per_replicate", jarray(reps))
    _ = n_units
    return o.text()


def _time_only_json(t: TimeOnly, features: List[String], opt: Options, scorer_json: String) -> String:
    var rows = List[String]()
    for i in range(len(t.names)):
        var o = Obj()
        o.str("input", t.names[i])
        o.num("auc", t.auc[i])
        o.num("lo", t.lo[i])
        o.num("hi", t.hi[i])
        rows.append(o.text())
    var info = Obj()
    info.raw("features", jstrs(features))
    info.int("n_units", t.n_units)
    info.int("n_rows", t.n_rows)
    info.num("event_rate", t.event_rate)
    if opt.has_horizon:
        info.str("horizon", opt.horizon_text)
    else:
        info.null("horizon")
    if t.has_unfollowed:
        info.int("rows_without_follow_up", t.unfollowed)
    else:
        info.null("rows_without_follow_up")
    info.int("repeats_requested", opt.repeats)
    info.int("seed", opt.seed)
    var o = Obj()
    o.raw("table", jarray(rows))
    o.num("gain", t.gain)
    o.num("gain_lo", t.gain_lo)
    o.num("gain_hi", t.gain_hi)
    o.int("repeats", t.repeats)
    o.raw("scorer", scorer_json)
    o.raw("info", info.text())
    return o.text()


def _names(t: Table, cols: List[Int]) -> List[String]:
    var out = List[String]()
    for c in cols:
        out.append(t.col_names[c])
    return out^


def _less_text(a: String, b: String) -> Bool:
    var x = a.as_bytes()
    var y = b.as_bytes()
    for i in range(min(len(x), len(y))):
        if x[i] != y[i]:
            return x[i] < y[i]
    return len(x) < len(y)


comptime SCORER_NAME = "mojolearn.GradientBoosting"


def _offset_text(p: Panel, x: Float64) -> String:
    """str() of an offset as Python holds it: a numpy float, or a pandas Timedelta."""
    if p.t.datetime:
        return timedelta(Int(x))
    return float_repr(x)


def _rows_text(rows: List[TableRow], with_gap: Bool, tests: List[String], gaps: List[String]) -> String:
    var cols = List[Column]()
    if with_gap:
        var c1 = Column("test", 0)
        var c2 = Column("gap", 0)
        for i in range(len(rows)):
            c1.text.append(tests[i])
            c2.text.append(gaps[i])
        cols.append(c1^)
        cols.append(c2^)
    var f = Column("features", 0)
    var a = Column("auc", 1)
    var lo = Column("lo", 1)
    var hi = Column("hi", 1)
    var lw = Column("lowest_run", 1)
    var hg = Column("highest_run", 1)
    var tr = Column("test_rows", 2)
    for r in rows:
        f.text.append(r.features)
        a.num.append(r.auc)
        lo.num.append(r.lo)
        hi.num.append(r.hi)
        lw.num.append(r.lowest)
        hg.num.append(r.highest)
        tr.ints.append(r.test_rows)
    cols.append(f^)
    cols.append(a^)
    cols.append(lo^)
    cols.append(hi^)
    cols.append(lw^)
    cols.append(hg^)
    cols.append(tr^)
    return fmt_table(cols, len(rows))


def _follow_up(has: Bool, n: Int) -> String:
    if has and n != 0:
        return "\n  " + commas(n) + " rows left out: their unit's record ends before the horizon does"
    return String("")


def _validation_text(v: Validation, split: Int, opt: Options) -> String:
    var how: String
    if split == SPLIT_NONE:
        how = "a random half of each test unit's rows is tested"
    elif split == SPLIT_CHRONOLOGICAL:
        how = "the later half of each test unit's rows is tested"
    else:
        how = "rows after a cut in time are tested, earlier rows are trained on"
    var out = ("record-wise vs subject-wise validation (" + String(len(v.reps)) + " repeats, split: " + how
               + ", scorer: " + SCORER_NAME + ")\n"
               + "  AUC record-wise  " + fixed(v.auc_rw, 3) + "\n"
               + "  AUC subject-wise " + fixed(v.auc_sw, 3) + "\n"
               + "  gap              " + fixed(v.gap, 3, True) + "  [" + fixed(v.lo, 3, True) + ", "
               + fixed(v.hi, 3, True) + "]"
               + _follow_up(v.has_unfollowed, v.unfollowed))
    if v.settled_by_cut:
        out += "\n  training rows from before the cut are used only if their horizon has passed by the cut"
    _ = opt
    return out^


def _time_only_text(t: TimeOnly) -> String:
    var c0 = Column("input", 0)
    var c1 = Column("auc", 1)
    var c2 = Column("lo", 1)
    var c3 = Column("hi", 1)
    for i in range(len(t.names)):
        c0.text.append(t.names[i])
        c1.num.append(t.auc[i])
        c2.num.append(t.lo[i])
        c3.num.append(t.hi[i])
    var cols = List[Column]()
    cols.append(c0^)
    cols.append(c1^)
    cols.append(c2^)
    cols.append(c3^)
    return ("time-only baseline (" + String(t.repeats) + " repeats, units held out, scorer: " + SCORER_NAME + ")\n"
            + fmt_table(cols, len(t.names)) + "\n  features add " + fixed(t.gain, 3, True) + " ["
            + fixed(t.gain_lo, 3, True) + ", " + fixed(t.gain_hi, 3, True) + "] to time alone"
            + _follow_up(t.has_unfollowed, t.unfollowed))


def _join(lines: List[String]) -> String:
    var out = String("")
    for i in range(len(lines)):
        if i > 0:
            out += "\n"
        out += lines[i]
    return out^


def skip(mut skipped: Obj, mut lines: List[String], part: String, why: String):
    skipped.str(part, why)
    lines.append("  " + part + ": " + why)


def run_report(var table: Table, opt: Options, scorer: Scorer) raises -> String:
    var p = Panel(table^)
    var has_time = p.t.has_time
    var has_event = p.t.has_event
    var any_event = False
    if has_event:
        for e in p.t.event:
            if not is_nan(e) and e != 0:
                any_event = True
                break
    var params = Obj()
    params.str("loss", "Logloss")
    params.int("n_estimators", N_ESTIMATORS)
    params.num("learning_rate", LEARNING_RATE)
    params.int("max_depth", MAX_DEPTH)
    params.str("grow_policy", "SymmetricTree")
    params.str("boosting_type", "Plain")
    params.str("version", scorer.version)
    var sc = Obj()
    sc.str("name", "mojolearn.GradientBoosting")
    sc.raw("params", params.text())
    var scorer_json = sc.text()
    var lo: Float64 = 0
    var hi: Float64 = 0
    var no_pairs = String("")
    var has_offset = False
    if has_time:
        try:
            default_offset(p, lo, hi)
            has_offset = True
        except e:
            no_pairs = String(e)
    var info = Obj()
    info.int("n_units", p.n_units_all)
    info.raw("features", jstrs(_names(p.t, opt.flat)))
    if has_time:
        info.str("time", p.t.time_name)
    else:
        info.null("time")
    info.raw("matched_on", jstrs(p.matched_on()))
    if has_offset:
        info.raw("offset", jarray([jnum(lo), jnum(hi)]))
    else:
        info.null("offset")
    if opt.has_horizon:
        info.str("horizon", opt.horizon_text)
    else:
        info.null("horizon")
    info.int("repeats", opt.repeats)
    info.bool("random", opt.random)
    info.int("seed", opt.seed)
    var out = Obj()
    out.raw("scorer", scorer_json)
    out.raw("info", info.text())
    var text = List[String]()
    text.append("whowhen report: " + commas(p.n_units_all) + " units, " + String(len(opt.flat)) + " columns checked, "
                + String(opt.repeats) + " repeats" + ((" (random, seed " + String(opt.seed) + ")") if opt.random else ""))
    if has_offset:
        text.append("rows of a pair are " + _offset_text(p, lo) + " to " + _offset_text(p, hi)
                    + " apart (chosen from the data)")
    var mo = p.matched_on()
    var mtext = String("")
    for i in range(len(mo)):
        if i > 0:
            mtext += ", "
        mtext += mo[i]
    text.append("re-identification controls are matched on: "
                + (mtext if len(mo) > 0 else "nothing (no time, event or group column)"))
    text.append("whowhen " + opt.whowhen_version + " (doi:" + opt.whowhen_doi + ")")
    text.append("scorer: " + SCORER_NAME + " " + scorer.version
                + ((" (doi:" + opt.scorer_doi + ")") if opt.scorer_doi.byte_length() > 0 else ""))
    var skip_lines = List[String]()
    var skipped = Obj()
    var body = Obj()
    var event_parts: List[String] = ["record_wise", "temporal_split", "out_of_time", "time_only"]
    var needs_time: List[String] = ["by_gap", "temporal_split", "out_of_time", "time_only"]
    var parts: List[String] = ["pair_tests", "by_gap", "importance", "record_wise", "temporal_split", "out_of_time",
                               "time_only"]
    for part in parts:
        if len(opt.only) > 0:
            var wanted = False
            for w in opt.only:
                if w == part:
                    wanted = True
            if not wanted:
                continue
        var is_event_part = False
        for q in event_parts:
            if q == part:
                is_event_part = True
        var is_time_part = False
        for q in needs_time:
            if q == part:
                is_time_part = True
        if part == "importance" and not opt.ranked:
            skip(skipped, skip_lines, part, "runs when features names columns; features=[\"whowhenall\"] ranks every column")
            continue
        if not has_time and is_time_part:
            skip(skipped, skip_lines, part, "no time column was given")
            continue
        if (part == "pair_tests" or part == "by_gap" or part == "importance") and no_pairs.byte_length() > 0:
            skip(skipped, skip_lines, part, no_pairs)
            continue
        if is_event_part and not has_event:
            skip(skipped, skip_lines, part, "no event column was given")
            continue
        if is_event_part and not any_event:
            skip(skipped, skip_lines, part, "no row of " + py_repr(p.t.event_name) + " marks an event")
            continue
        var part_text = List[String]()
        try:
            if part == "pair_tests":
                var which = List[Int]()
                which.append(REID)
                if has_time:
                    which.append(TIME_ORDER)
                    which.append(PLACEBO)
                var r = pair_tests(p, opt.set_names, opt.sets, which, lo, hi, opt.n_pairs, opt.repeats,
                                   opt.bootstrap, opt.random, opt.seed, scorer)
                body.raw(part, _pair_tests_json(r, p, opt, has_offset, lo, hi, scorer_json))
                var none = List[String]()
                for ki in range(len(r.kinds)):
                    if r.kinds[ki] == REID or r.kinds[ki] == TIME_ORDER:
                        text.append("")
                        text.append(("re-identification test" if r.kinds[ki] == REID else "time-order test")
                                    + " (AUC; 0.5 = no signal)")
                        text.append(_rows_text(r.tables[ki], False, none, none))
                for ki in range(len(r.kinds)):
                    if r.kinds[ki] == PLACEBO:
                        text.append("")
                        text.append("placebo test: the time-order test with the later row taken from a different unit")
                        text.append(_rows_text(r.tables[ki], False, none, none))
                        text.append("near 0.5: the time-order signal is each unit's own. near the time-order test: "
                                    + "it is change shared by all units.")
            elif part == "by_gap":
                if not lo < hi:
                    raise Error("every pair of rows is the same gap apart")
                var mid = lo + (hi - lo) / 2.0
                if p.t.datetime:
                    mid = lo + _trunc((hi - lo) / 2.0)
                var rows = List[String]()
                var keys_test = List[String]()
                var keys_feat = List[String]()
                var trows = List[TableRow]()
                var gap_text = List[String]()
                var which: List[Int] = [REID, TIME_ORDER]
                for half in range(2):
                    var a = lo if half == 0 else mid
                    var b = mid if half == 0 else hi
                    if not (0.0 < a and a <= b):
                        raise Error("offset needs 0 < min <= max")
                    var r = pair_tests(p, opt.set_names, opt.sets, which, a, b, opt.n_pairs, opt.repeats,
                                       opt.bootstrap, opt.random, opt.seed, scorer)
                    for ki in range(len(r.kinds)):
                        for tr in r.tables[ki]:
                            var o = Obj()
                            o.str("test", kind_name(r.kinds[ki]))
                            o.str("gap_name", "short" if half == 0 else "long")
                            o.num("gap_lo", a)
                            o.num("gap_hi", b)
                            o.str("features", tr.features)
                            o.num("auc", tr.auc)
                            o.num("lo", tr.lo)
                            o.num("hi", tr.hi)
                            o.num("lowest_run", tr.lowest)
                            o.num("highest_run", tr.highest)
                            o.int("test_rows", tr.test_rows)
                            rows.append(o.text())
                            keys_test.append(kind_name(r.kinds[ki]))
                            keys_feat.append(tr.features)
                            trows.append(tr.copy())
                            gap_text.append(("short" if half == 0 else "long") + ": " + _offset_text(p, a) + " to "
                                            + _offset_text(p, b))
                # sorted by (test, features), stable
                var idx = List[Int]()
                for i in range(len(rows)):
                    idx.append(i)
                for i in range(1, len(idx)):
                    var j = i
                    while j > 0:
                        var x = idx[j]
                        var y = idx[j - 1]
                        var less = _less_text(keys_test[x], keys_test[y]) or (
                            keys_test[x] == keys_test[y] and _less_text(keys_feat[x], keys_feat[y]))
                        if not less:
                            break
                        idx[j] = y
                        idx[j - 1] = x
                        j -= 1
                var sorted_rows = List[String]()
                var st = List[TableRow]()
                var stest = List[String]()
                var sgap = List[String]()
                for i in idx:
                    sorted_rows.append(rows[i])
                    st.append(trows[i].copy())
                    stest.append(keys_test[i])
                    sgap.append(gap_text[i])
                body.raw(part, jarray(sorted_rows))
                text.append("")
                text.append("results by time gap between the two rows")
                text.append(_rows_text(st, True, stest, sgap))
            elif part == "importance":
                var which = List[Int]()
                which.append(REID)
                if has_time:
                    which.append(TIME_ORDER)
                var kinds = List[Int]()
                var tabs = column_importance(p, opt.flat, which, lo, hi, opt.n_pairs, opt.repeats, opt.random,
                                             opt.seed, scorer, kinds)
                var o = Obj()
                for ki in range(len(kinds)):
                    var items = List[String]()
                    for row in tabs[ki]:
                        var r = Obj()
                        r.str("column", p.t.col_names[row.column])
                        r.num("single_column_auc", row.single)
                        r.num("drop_column_importance", row.drop)
                        r.num("all_columns_auc", row.all)
                        items.append(r.text())
                    o.raw(kind_name(kinds[ki]), jarray(items))
                    var c0 = Column("column", 0)
                    var c1 = Column("single_column_auc", 1)
                    var c2 = Column("drop_column_importance", 1)
                    var c3 = Column("all_columns_auc", 1)
                    var shown = min(10, len(tabs[ki]))
                    for q in range(shown):
                        c0.text.append(p.t.col_names[tabs[ki][q].column])
                        c1.num.append(tabs[ki][q].single)
                        c2.num.append(tabs[ki][q].drop)
                        c3.num.append(tabs[ki][q].all)
                    var cols = List[Column]()
                    cols.append(c0^)
                    cols.append(c1^)
                    cols.append(c2^)
                    cols.append(c3^)
                    text.append("")
                    text.append("column importance, " + ("re-identification test" if kinds[ki] == REID
                                                        else "time-order test"))
                    text.append(fmt_table(cols, shown))
                body.raw(part, o.text())
            elif part == "time_only":
                var o = Obj()
                for si in range(len(opt.sets)):
                    var t = time_only_baseline(p, opt.sets[si], opt.repeats, opt.has_horizon, opt.horizon,
                                               opt.random, opt.seed, scorer)
                    o.raw(opt.set_names[si], _time_only_json(t, _names(p.t, opt.sets[si]), opt, scorer_json))
                    part_text.append("")
                    if len(opt.sets) > 1:
                        part_text.append("columns: " + opt.set_names[si])
                    part_text.append(_time_only_text(t))
                body.raw(part, o.text())
            else:
                var split = SPLIT_NONE
                if part == "temporal_split":
                    split = SPLIT_CHRONOLOGICAL
                elif part == "out_of_time":
                    split = SPLIT_CALENDAR
                var o = Obj()
                for si in range(len(opt.sets)):
                    var v = record_wise_validation(p, opt.sets[si], opt.repeats, split, opt.has_horizon,
                                                   opt.horizon, opt.random, opt.seed, scorer)
                    o.raw(opt.set_names[si], _validation_json(v, _names(p.t, opt.sets[si]), opt, split,
                                                              scorer_json, p.n_units_all))
                    part_text.append("")
                    if len(opt.sets) > 1:
                        part_text.append("columns: " + opt.set_names[si])
                    part_text.append(_validation_text(v, split, opt))
                body.raw(part, o.text())
            for q in part_text:
                text.append(q)
        except e:
            skip(skipped, skip_lines, part, String(e))
    out.raw("skipped", skipped.text())
    if len(skip_lines) > 0:
        text.append("")
        text.append("not run:")
        for q in skip_lines:
            text.append(q)
    out.raw("text", jstr(_join(text)))
    for q in body.parts:
        out.parts.append(q)
    return out.text()
