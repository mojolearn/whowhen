# SPDX-License-Identifier: Apache-2.0
"""Everything in one call: whowhen/report.py's `report`, from a Table and the request's options to
the report as JSON. The parts run in report.py's order with its skip rules and messages; a part
that raises is listed under "skipped" with its words."""
from whowhen.checks import (
    REID, TIME_ORDER, PLACEBO, kind_name, pair_tests, column_importance, PairTestsOut, TableRow, ImportanceRow,
)
from whowhen.frame import Panel, Table
from whowhen.json import Obj, jarray, jnum, jstr, jstrs, jint, jbool
from whowhen.scorer import Scorer, N_ESTIMATORS, LEARNING_RATE, MAX_DEPTH
from whowhen.util import is_nan, sorted_copy, argsort_stable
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
            skipped.str(part, "runs when features names columns; features=[\"whowhenall\"] ranks every column")
            continue
        if not has_time and is_time_part:
            skipped.str(part, "no time column was given")
            continue
        if (part == "pair_tests" or part == "by_gap" or part == "importance") and no_pairs.byte_length() > 0:
            skipped.str(part, no_pairs)
            continue
        if is_event_part and not has_event:
            skipped.str(part, "no event column was given")
            continue
        if is_event_part and not any_event:
            skipped.str(part, "no row of " + py_repr(p.t.event_name) + " marks an event")
            continue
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
            elif part == "by_gap":
                if not lo < hi:
                    raise Error("every pair of rows is the same gap apart")
                var mid = lo + (hi - lo) / 2.0
                if p.t.datetime:
                    mid = lo + _trunc((hi - lo) / 2.0)
                var rows = List[String]()
                var keys_test = List[String]()
                var keys_feat = List[String]()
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
                for i in idx:
                    sorted_rows.append(rows[i])
                body.raw(part, jarray(sorted_rows))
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
                body.raw(part, o.text())
            elif part == "time_only":
                var o = Obj()
                for si in range(len(opt.sets)):
                    var t = time_only_baseline(p, opt.sets[si], opt.repeats, opt.has_horizon, opt.horizon,
                                               opt.random, opt.seed, scorer)
                    o.raw(opt.set_names[si], _time_only_json(t, _names(p.t, opt.sets[si]), opt, scorer_json))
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
                body.raw(part, o.text())
        except e:
            skipped.str(part, String(e))
    out.raw("skipped", skipped.text())
    for q in body.parts:
        out.parts.append(q)
    return out.text()
