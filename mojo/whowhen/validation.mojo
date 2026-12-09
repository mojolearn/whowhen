# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""Record-wise vs subject-wise validation and the time-only baseline: whowhen/validation.py and
whowhen/time_only.py."""
from whowhen.frame import Frame, Panel, make_frame
from whowhen.pairs import unit_groups
from whowhen.rng import Generator
from whowhen.scorer import Scorer
from whowhen.stats import auc
from whowhen.util import np_mean, quantile, percentile, is_nan, unique_sorted_int

comptime SPLIT_NONE = 0
comptime SPLIT_CALENDAR = 1
comptime SPLIT_CHRONOLOGICAL = 2

comptime _INF = Float64.MAX_FINITE * 2.0


def _inf() -> Float64:
    var big = Float64.MAX_FINITE
    return big * 2.0


def _np_min(a: Float64, b: Float64) -> Float64:
    """np.minimum: NaN if either is NaN."""
    if is_nan(a) or is_nan(b):
        return a + b
    return a if a <= b else b


def _np_max(a: Float64, b: Float64) -> Float64:
    if is_nan(a) or is_nan(b):
        return a + b
    return a if a >= b else b


struct Masks(Movable):
    var test: List[Bool]
    var leak: List[Bool]
    var base: List[Bool]

    def __init__(out self, n: Int):
        self.test = List[Bool](length=n, fill=False)
        self.leak = List[Bool](length=n, fill=False)
        self.base = List[Bool](length=n, fill=False)


def split_masks(unit: List[Int], time: List[Float64], mut rng: Generator, test_units: List[Bool], split: Int,
                settle: Float64) -> Masks:
    var n = len(unit)
    var m = Masks(n)
    if split == SPLIT_NONE:
        for i in range(n):
            var half = rng.random() < 0.5
            var tu = test_units[unit[i]]
            m.test[i] = tu and half
            m.leak[i] = tu and not half
            m.base[i] = not tu
        return m^
    if split == SPLIT_CALENDAR:
        var cnt = 0
        for v in test_units:
            if v:
                cnt += 1
        var cut = quantile(time, 1.0 - Float64(cnt) / Float64(len(test_units)))
        for i in range(n):
            var tu = test_units[unit[i]]
            var early = time[i] + settle <= cut
            m.test[i] = tu and time[i] > cut
            m.leak[i] = tu and early
            m.base[i] = (not tu) and early
        return m^
    # chronological: rows sorted by (unit, time); the later half of each test unit's rows is tested
    var late = List[Bool](length=n, fill=False)
    var i = 0
    while i < n:
        var j = i
        while j < n and unit[j] == unit[i]:
            j += 1
        var cnt = j - i
        for q in range(i, j):
            late[q] = Float64(q - i) >= Float64(cnt) / 2.0
        i = j
    var max_unit = 0
    for u in unit:
        if u > max_unit:
            max_unit = u
    var cut = List[Float64](length=max_unit + 1, fill=-_inf())
    for q in range(n):
        if not late[q]:
            cut[unit[q]] = _np_max(cut[unit[q]], time[q])
    for q in range(n):
        var tu = test_units[unit[q]]
        var settled = time[q] + settle <= cut[unit[q]]
        m.test[q] = tu and late[q]
        m.leak[q] = tu and (not late[q]) and settled
        m.base[q] = not tu
    return m^


struct Forecast(Movable):
    var keep: List[Bool]
    var label: List[Int]
    var unfollowed: Int

    def __init__(out self):
        self.keep = List[Bool]()
        self.label = List[Int]()
        self.unfollowed = 0


def forecast_labels(unit: List[Int], time: List[Float64], y: List[Int], horizon: Float64) raises -> Forecast:
    var n = len(unit)
    var n_units = 0
    for u in unit:
        if u + 1 > n_units:
            n_units = u + 1
    var onset = List[Float64](length=n_units, fill=_inf())
    var first = List[Float64](length=n_units, fill=_inf())
    var last = List[Float64](length=n_units, fill=-_inf())
    for i in range(n):
        if y[i] == 1:
            onset[unit[i]] = _np_min(onset[unit[i]], time[i])
        first[unit[i]] = _np_min(first[unit[i]], time[i])
        last[unit[i]] = _np_max(last[unit[i]], time[i])
    var had = 0
    var early = 0
    for u in range(n_units):
        var o = onset[u]
        if not is_nan(o) and o != _inf() and o != -_inf():
            had += 1
            if o <= first[u]:
                early += 1
    if had > 0 and Float64(early) / Float64(had) > 0.5:
        raise Error("most units with an event are flagged from their first row, so the event column says whether a "
                    + "unit had the event, not when; a horizon needs the flag to start on the row where the event "
                    + "happens")
    var f = Forecast()
    var any_pos = False
    for i in range(n):
        var t_on = onset[unit[i]]
        var before = time[i] < t_on
        var finite = not is_nan(t_on) and t_on != _inf() and t_on != -_inf()
        var followed = finite or (time[i] + horizon <= last[unit[i]])
        var keep = before and followed
        f.keep.append(keep)
        if keep:
            var lab = 1 if (t_on - time[i] <= horizon) else 0
            f.label.append(lab)
            if lab == 1:
                any_pos = True
        if before and not followed:
            f.unfollowed += 1
    if not any_pos:
        raise Error("no row falls within the horizon before an event")
    return f^


def held_out(groups: List[Int], b: Int, random: Bool, mut rng: Generator) -> List[Bool]:
    var out = List[Bool](capacity=len(groups))
    if random:
        var gmax = 0
        for g in groups:
            if g > gmax:
                gmax = g
        var share = 1.0 / Float64(gmax + 1)
        for _ in range(len(groups)):
            out.append(rng.random() < share)
        return out^
    for g in groups:
        out.append(g == b)
    return out^


def _choice_of(a: List[Int], size: Int, mut rng: Generator) -> List[Int]:
    var idx = rng.choice(len(a), size)
    var out = List[Int](capacity=size)
    for i in idx:
        out.append(a[i])
    return out^


def _take_rows(X: List[Float32], k: Int, rows: List[Int]) -> List[Float32]:
    var out = List[Float32](capacity=len(rows) * k)
    for r in rows:
        for j in range(k):
            out.append(X[r * k + j])
    return out^


def _take_int(a: List[Int], rows: List[Int]) -> List[Int]:
    var out = List[Int](capacity=len(rows))
    for r in rows:
        out.append(a[r])
    return out^


def _two_classes(y: List[Int]) -> Bool:
    if len(y) == 0:
        return False
    var lo = y[0]
    var hi = y[0]
    for v in y:
        lo = min(lo, v)
        hi = max(hi, v)
    return lo != hi


struct Replicate(Copyable, Movable):
    var status: Int  # 0 a gap, 1 a class absent (None), 2 no leak
    var b: Int
    var auc_rw: Float64
    var auc_sw: Float64
    var gap: Float64
    var n_test: Int
    var n_train: Int
    var n_test_units: Int
    var share0: Float64
    var share1: Float64

    def __init__(out self, status: Int, b: Int):
        self.status = status
        self.b = b
        self.auc_rw = 0
        self.auc_sw = 0
        self.gap = 0
        self.n_test = 0
        self.n_train = 0
        self.n_test_units = 0
        self.share0 = 0
        self.share1 = 0


def _replicate(X: List[Float32], k: Int, y: List[Int], unit: List[Int], time: List[Float64], b: Int, seed: Int,
               groups: List[Int], random: Bool, split: Int, settle: Float64, scorer: Scorer) raises -> Replicate:
    var e = List[UInt64]()
    e.append(UInt64(seed))
    e.append(UInt64(b))
    var rng = Generator(e)
    var tu = held_out(groups, b, random, rng)
    var m = split_masks(unit, time, rng, tu, split, settle)
    var any_leak = False
    for v in m.leak:
        if v:
            any_leak = True
    if not any_leak:
        return Replicate(2, b)
    # matched training sets
    var ov = List[Int]()
    var dj = List[Int]()
    var share = List[Float64]()
    for c in range(2):
        var bb = List[Int]()
        var lk = List[Int]()
        for i in range(len(y)):
            if y[i] == c:
                if m.base[i]:
                    bb.append(i)
                if m.leak[i]:
                    lk.append(i)
        var n = len(bb)
        var n_lk = len(lk)
        if n_lk >= n:
            lk = _choice_of(lk, n, rng)
            for v in lk:
                ov.append(v)
        else:
            var fill = _choice_of(bb, n - n_lk, rng)
            for v in lk:
                ov.append(v)
            for v in fill:
                ov.append(v)
        for v in bb:
            dj.append(v)
        share.append(Float64(n_lk if n_lk < n else n) / Float64(max(n, 1)))
    var tei = List[Int]()
    for i in range(len(m.test)):
        if m.test[i]:
            tei.append(i)
    var yte = _take_int(y, tei)
    if not (_two_classes(yte) and _two_classes(_take_int(y, dj))):
        return Replicate(1, b)
    var fit_seed = seed + b
    var xte = _take_rows(X, k, tei)
    var s_ov = scorer.fit_score(fit_seed, _take_rows(X, k, ov), _take_int(y, ov), len(ov), xte, len(tei), k)
    var s_dj = scorer.fit_score(fit_seed, _take_rows(X, k, dj), _take_int(y, dj), len(dj), xte, len(tei), k)
    var r = Replicate(0, b)
    r.auc_rw = auc(yte, s_ov)
    r.auc_sw = auc(yte, s_dj)
    r.gap = r.auc_rw - r.auc_sw
    r.n_test = len(tei)
    r.n_train = len(dj)
    r.n_test_units = len(unique_sorted_int(_take_int(unit, tei)))
    r.share0 = share[0]
    r.share1 = share[1]
    return r^


struct Validation(Movable):
    var gap: Float64
    var lo: Float64
    var hi: Float64
    var auc_rw: Float64
    var auc_sw: Float64
    var reps: List[Replicate]
    var n_units: Int
    var n_rows: Int
    var event_rate: Float64
    var unfollowed: Int
    var has_unfollowed: Bool
    var settled_by_cut: Bool

    def __init__(out self):
        self.gap = 0
        self.lo = 0
        self.hi = 0
        self.auc_rw = 0
        self.auc_sw = 0
        self.reps = List[Replicate]()
        self.n_units = 0
        self.n_rows = 0
        self.event_rate = 0
        self.unfollowed = 0
        self.has_unfollowed = False
        self.settled_by_cut = False


def record_wise_validation(mut p: Panel, features: List[Int], repeats: Int, split: Int, has_horizon: Bool,
                           horizon: Float64, random: Bool, seed: Int, scorer: Scorer) raises -> Validation:
    if not p.t.has_event:
        raise Error("record-wise vs subject-wise validation needs a panel with an event column; pass event= to Panel")
    if not p.t.has_time and (split != SPLIT_NONE or has_horizon):
        raise Error("a time split or a horizon needs a time column")
    if len(features) == 0:
        raise Error("the feature set needs at least one column")
    var f = make_frame(p, features, True, False)
    if f.n_units() < 10:
        raise Error("only " + String(f.n_units()) + " units; record-wise vs subject-wise validation needs many units")
    var X = f.X.copy()
    var y = f.y.copy()
    var unit = f.unit.copy()
    var time = f.time.copy()
    var k = f.k
    var settle: Float64 = 0.0
    var out = Validation()
    if has_horizon:
        settle = horizon
        var fc = forecast_labels(unit, time, y, settle)
        var rows = List[Int]()
        for i in range(len(fc.keep)):
            if fc.keep[i]:
                rows.append(i)
        X = _take_rows(X, k, rows)
        unit = _take_int(unit, rows)
        var t2 = List[Float64]()
        for r in rows:
            t2.append(time[r])
        time = t2^
        y = fc.label.copy()
        out.unfollowed = fc.unfollowed
        out.has_unfollowed = True
    var groups = unit_groups(f, repeats + 1)
    var reps = List[Replicate]()
    for b in range(repeats):
        reps.append(_replicate(X, k, y, unit, time, b, seed, groups, random, split, settle, scorer))
    var kept = List[Replicate]()
    var all_no_leak = True
    var any_run = False
    for r in reps:
        if r.status == 1:
            continue
        any_run = True
        if r.status != 2:
            all_no_leak = False
    if any_run and all_no_leak:
        raise Error("no earlier row of a test unit has its label known by the cut; the horizon is too long for this "
                    + "split")
    for r in reps:
        if r.status == 0:
            kept.append(r.copy())
    if len(kept) == 0:
        if settle != 0 and split != SPLIT_NONE:
            raise Error("no repeat had both classes in its test rows and in the training rows whose labels are known "
                        + "by the cut")
        raise Error("no replicate had both classes in its test and training rows; the panel has too few events")
    var gaps = List[Float64]()
    var rws = List[Float64]()
    var sws = List[Float64]()
    for r in kept:
        gaps.append(r.gap)
        rws.append(r.auc_rw)
        sws.append(r.auc_sw)
    out.gap = np_mean(gaps)
    out.lo = percentile(gaps, 2.5)
    out.hi = percentile(gaps, 97.5)
    out.auc_rw = np_mean(rws)
    out.auc_sw = np_mean(sws)
    out.reps = kept^
    out.n_units = f.n_units()
    out.n_rows = len(y)
    var ysum: Float64 = 0
    for v in y:
        ysum += Float64(v)
    out.event_rate = ysum / Float64(len(y))
    out.settled_by_cut = settle != 0 and split != SPLIT_NONE
    return out^


struct TimeOnly(Movable):
    var names: List[String]
    var auc: List[Float64]
    var lo: List[Float64]
    var hi: List[Float64]
    var gain: Float64
    var gain_lo: Float64
    var gain_hi: Float64
    var repeats: Int
    var n_units: Int
    var n_rows: Int
    var event_rate: Float64
    var unfollowed: Int
    var has_unfollowed: Bool

    def __init__(out self):
        self.names = List[String]()
        self.auc = List[Float64]()
        self.lo = List[Float64]()
        self.hi = List[Float64]()
        self.gain = 0
        self.gain_lo = 0
        self.gain_hi = 0
        self.repeats = 0
        self.n_units = 0
        self.n_rows = 0
        self.event_rate = 0
        self.unfollowed = 0
        self.has_unfollowed = False


def time_only_baseline(mut p: Panel, features: List[Int], repeats: Int, has_horizon: Bool, horizon: Float64,
                       random: Bool, seed: Int, scorer: Scorer) raises -> TimeOnly:
    if not p.t.has_event:
        raise Error("the time-only baseline needs a panel with an event column; pass event= to Panel")
    if not p.t.has_time:
        raise Error("the time-only baseline needs a time column")
    var f = make_frame(p, features, True, False)
    var X = f.X.copy()
    var k = f.k
    var y = f.y.copy()
    var unit = f.unit.copy()
    var time = f.time.copy()
    var first = List[Float64](length=f.n_units(), fill=_inf())
    for i in range(len(unit)):
        first[unit[i]] = _np_min(first[unit[i]], time[i])
    var clock = List[Float32](capacity=len(unit))
    for i in range(len(unit)):
        var c = Float32(time[i] - first[unit[i]])
        if p.t.datetime:
            c = c / Float32(3.6e12)
        clock.append(c)
    var out = TimeOnly()
    if has_horizon:
        var fc = forecast_labels(unit, time, y, horizon)
        var rows = List[Int]()
        for i in range(len(fc.keep)):
            if fc.keep[i]:
                rows.append(i)
        X = _take_rows(X, k, rows)
        unit = _take_int(unit, rows)
        var c2 = List[Float32]()
        for r in rows:
            c2.append(clock[r])
        clock = c2^
        y = fc.label.copy()
        out.unfollowed = fc.unfollowed
        out.has_unfollowed = True
    var n = len(y)
    # the inputs: the clock, the features, the features with the clock; with missing values the
    # count of observed values per row beside the clock
    var any_nan = False
    for v in X:
        if v != v:
            any_nan = True
            break
    var names = List[String]()
    var inputs = List[List[Float32]]()
    var widths = List[Int]()
    var fx = List[Float32](capacity=n * (k + 1))
    for i in range(n):
        for j in range(k):
            fx.append(X[i * k + j])
        fx.append(clock[i])
    names.append("time")
    inputs.append(clock.copy())
    widths.append(1)
    if any_nan:
        var tc = List[Float32](capacity=n * 2)
        for i in range(n):
            var cnt = 0
            for j in range(k):
                var v = X[i * k + j]
                if v == v:
                    cnt += 1
            tc.append(clock[i])
            tc.append(Float32(cnt))
        names.append("time + counts")
        inputs.append(tc^)
        widths.append(2)
    names.append("features")
    inputs.append(X.copy())
    widths.append(k)
    names.append("features + time")
    inputs.append(fx^)
    widths.append(k + 1)
    var groups = unit_groups(f, repeats + 1)
    var per = List[List[Float64]]()  # per[input] over kept replicates
    for _ in range(len(names)):
        per.append(List[Float64]())
    var kept = 0
    for b in range(repeats):
        var e = List[UInt64]()
        e.append(UInt64(seed))
        e.append(UInt64(b))
        var rng = Generator(e)
        var ho = held_out(groups, b, random, rng)
        var te = List[Int]()
        var tr = List[Int]()
        for i in range(n):
            if ho[unit[i]]:
                te.append(i)
            else:
                tr.append(i)
        if len(te) == 0 or len(tr) == 0:
            raise Error("zero-size array to reduction operation minimum which has no identity")
        var yte = _take_int(y, te)
        var ytr = _take_int(y, tr)
        if not _two_classes(yte) or not _two_classes(ytr):
            continue
        kept += 1
        for q in range(len(names)):
            var w = widths[q]
            var s = scorer.fit_score(seed + b, _take_rows(inputs[q], w, tr), ytr, len(tr),
                                     _take_rows(inputs[q], w, te), len(te), w)
            per[q].append(auc(yte, s))
    if kept == 0:
        raise Error("no replicate had both classes in its test and training rows; the panel has too few events")
    for q in range(len(names)):
        out.names.append(names[q])
        out.auc.append(np_mean(per[q]))
        out.lo.append(percentile(per[q], 2.5))
        out.hi.append(percentile(per[q], 97.5))
    var g = List[Float64]()
    var ft = len(names) - 1
    for i in range(kept):
        g.append(per[ft][i] - per[0][i])
    out.gain = np_mean(g)
    out.gain_lo = percentile(g, 2.5)
    out.gain_hi = percentile(g, 97.5)
    out.repeats = kept
    out.n_units = f.n_units()
    out.n_rows = n
    var ysum: Float64 = 0
    for v in y:
        ysum += Float64(v)
    out.event_rate = ysum / Float64(n)
    return out^
