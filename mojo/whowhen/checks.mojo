# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""The re-identification, time-order and placebo tests and the column importance:
whowhen/pair_tests.py and whowhen/importance.py."""
from whowhen.frame import Frame, Panel, make_frame
from whowhen.pairs import split_units, reidentification_pairs, time_order_pairs, unit_groups
from whowhen.rng import Generator
from whowhen.scorer import Scorer
from whowhen.stats import auc, bootstrap_auc
from whowhen.util import np_mean, percentile, unique_sorted_int, argsort_stable
from whowhen.parallel import run_tasks

comptime REID = 0
comptime TIME_ORDER = 1
comptime PLACEBO = 2


def kind_name(kind: Int) -> String:
    if kind == REID:
        return "reidentification"
    if kind == TIME_ORDER:
        return "time_order"
    return "placebo"


struct Draw(Movable):
    var kind: Int
    var k: Int
    var rows_a: List[Int]
    var rows_b: List[Int]
    var has_b: Bool
    var y: List[Int]
    var tr: List[Bool]
    var roles: List[List[Int]]
    var n_test_units: Int

    def __init__(out self, kind: Int, k: Int):
        self.kind = kind
        self.k = k
        self.rows_a = List[Int]()
        self.rows_b = List[Int]()
        self.has_b = False
        self.y = List[Int]()
        self.tr = List[Bool]()
        self.roles = List[List[Int]]()
        self.n_test_units = 0

    def features(self, f: Frame, cols: List[Int], train: Bool, mut rows: Int) -> List[Float32]:
        """The scorer's input for the training (or held-out) rows: pairs as both rows and their
        absolute difference, single rows as they are. Row-major; rows set to the row count."""
        var kc = len(cols)
        var width = kc * 3 if self.has_b else kc
        var out = List[Float32]()
        rows = 0
        for i in range(len(self.rows_a)):
            if self.tr[i] != train:
                continue
            rows += 1
            var a = self.rows_a[i]
            if self.has_b:
                var b = self.rows_b[i]
                for c in cols:
                    out.append(f.X[a * f.k + c])
                for c in cols:
                    out.append(f.X[b * f.k + c])
                for c in cols:
                    out.append(abs(f.X[a * f.k + c] - f.X[b * f.k + c]))
            else:
                for c in cols:
                    out.append(f.X[a * f.k + c])
        _ = width
        return out^

    def fit(self, f: Frame, cols: List[Int], scorer: Scorer, seed: Int) raises -> List[Float64]:
        var ntr = 0
        var nte = 0
        var xtr = self.features(f, cols, True, ntr)
        var xte = self.features(f, cols, False, nte)
        var ytr = List[Int]()
        for i in range(len(self.y)):
            if self.tr[i]:
                ytr.append(self.y[i])
        var width = len(cols) * 3 if self.has_b else len(cols)
        return scorer.fit_score(seed, xtr, ytr, ntr, xte, nte, width)

    def y_test(self) -> List[Int]:
        var out = List[Int]()
        for i in range(len(self.y)):
            if not self.tr[i]:
                out.append(self.y[i])
        return out^


def draw(f: Frame, kind: Int, k: Int, seed: Int, lo: Float64, hi: Float64, n_pairs: Int,
         max_per_unit: Int) raises -> Draw:
    """The pairs and unit split of repeat k: deterministic in (seed, k)."""
    var rng = Generator.seeded(seed + k)
    var train = split_units(f, k, f.repeats, f.random, rng)
    var d = Draw(kind, k)
    if kind == REID:
        var ra = List[Int]()
        var rb = List[Int]()
        var y = List[Int]()
        var tr = List[Bool]()
        reidentification_pairs(f, lo, hi, n_pairs, 20 if max_per_unit <= 0 else max_per_unit, rng, train,
                               ra, rb, y, tr)
        d.has_b = True
        var r0 = List[Int]()
        var r1 = List[Int]()
        for i in range(len(ra)):
            r0.append(f.unit[ra[i]])
            r1.append(f.unit[rb[i]])
        d.rows_a = ra^
        d.rows_b = rb^
        d.y = y^
        d.tr = tr^
        d.roles.append(r0^)
        d.roles.append(r1^)
    else:
        var rows = List[Int]()
        var labels = List[Int]()
        time_order_pairs(f, lo, hi, n_pairs, max_per_unit, rng, kind == PLACEBO, rows, labels)
        var r0 = List[Int]()
        for r in rows:
            d.tr.append(train[f.unit[r]])
            r0.append(f.unit[r])
        d.rows_a = rows^
        d.y = labels^
        d.roles.append(r0^)
    var ntr = 0
    var nte = 0
    for v in d.tr:
        if v:
            ntr += 1
        else:
            nte += 1
    if ntr < 20 or nte < 20:
        raise Error("the " + kind_name(kind) + " test drew " + String(ntr) + " training and " + String(nte)
                    + " held-out rows; too few units have two rows" + (" this offset apart" if f.has_time else ""))
    # held-out rows' units, renumbered 0 .. n_test_units-1 in sorted order, one array per role
    var all = List[Int]()
    for r in d.roles:
        for i in range(len(r)):
            if not d.tr[i]:
                all.append(r[i])
    var codes = unique_sorted_int(all)
    var index = Dict[Int, Int]()
    for c in range(len(codes)):
        index[codes[c]] = c
    var new_roles = List[List[Int]]()
    for r in d.roles:
        var nr = List[Int]()
        for i in range(len(r)):
            if not d.tr[i]:
                nr.append(index[r[i]])
        new_roles.append(nr^)
    d.roles = new_roles^
    d.n_test_units = len(codes)
    return d^


struct SetRun(Copyable, Movable):
    var auc: Float64
    var boot: List[Float64]

    def __init__(out self, auc: Float64, var boot: List[Float64]):
        self.auc = auc
        self.boot = boot^


struct Run(Copyable, Movable):
    var kind: Int
    var k: Int
    var n_train: Int
    var n_test: Int
    var n_test_units: Int
    var sets: List[SetRun]

    def __init__(out self, kind: Int, k: Int):
        self.kind = kind
        self.k = k
        self.n_train = 0
        self.n_test = 0
        self.n_test_units = 0
        self.sets = List[SetRun]()


def one_seed(f: Frame, kind: Int, k: Int, seed: Int, set_cols: List[List[Int]], lo: Float64, hi: Float64,
             n_pairs: Int, max_per_unit: Int, n_boot: Int, scorer: Scorer) raises -> Run:
    var d = draw(f, kind, k, seed, lo, hi, n_pairs, max_per_unit)
    var brng = Generator.seeded(seed + 7 + 1000 * k)
    var yte = d.y_test()
    var r = Run(kind, k)
    for v in d.tr:
        if v:
            r.n_train += 1
        else:
            r.n_test += 1
    r.n_test_units = d.n_test_units
    for cols in set_cols:
        var s = d.fit(f, cols, scorer, seed)
        var a = auc(yte, s)
        var boot = bootstrap_auc(yte, s, d.roles, d.n_test_units, n_boot, brng)
        r.sets.append(SetRun(a, boot^))
    return r^


struct TableRow(Copyable, Movable):
    var features: String
    var auc: Float64
    var lo: Float64
    var hi: Float64
    var lowest: Float64
    var highest: Float64
    var test_rows: Int

    def __init__(out self, features: String, auc: Float64, lo: Float64, hi: Float64, lowest: Float64,
                 highest: Float64, test_rows: Int):
        self.features = features
        self.auc = auc
        self.lo = lo
        self.hi = hi
        self.lowest = lowest
        self.highest = highest
        self.test_rows = test_rows


def table(runs: List[Run], kind: Int, set_names: List[String]) -> List[TableRow]:
    var rows = List[TableRow]()
    for si in range(len(set_names)):
        var aucs = List[Float64]()
        var boot = List[Float64]()
        var tests = List[Float64]()
        for r in runs:
            if r.kind != kind:
                continue
            aucs.append(r.sets[si].auc)
            for b in r.sets[si].boot:
                boot.append(b)
            tests.append(Float64(r.n_test))
        var lowest = aucs[0]
        var highest = aucs[0]
        for a in aucs:
            if a < lowest:
                lowest = a
            if a > highest:
                highest = a
        rows.append(TableRow(set_names[si], np_mean(aucs), percentile(boot, 2.5), percentile(boot, 97.5),
                             lowest, highest, Int(np_mean(tests))))
    return rows^


struct PairTestsOut(Movable):
    var kinds: List[Int]
    var tables: List[List[TableRow]]
    var n_units_reid: Int
    var n_units_time_order: Int
    var has_reid: Bool
    var has_time_order: Bool

    def __init__(out self):
        self.kinds = List[Int]()
        self.tables = List[List[TableRow]]()
        self.n_units_reid = 0
        self.n_units_time_order = 0
        self.has_reid = False
        self.has_time_order = False


def frames_for(mut p: Panel, columns: List[Int], which: List[Int], repeats: Int, random: Bool,
               mut reid: Frame, mut plain: Frame, mut have_reid: Bool, mut have_plain: Bool) raises:
    """The rows each pair test draws from: every unit with its matching group for
    re-identification; units with no event for time order and its placebo."""
    for kind in which:
        if kind == REID:
            reid = make_frame(p, columns, True, True)
            reid.repeats = repeats
            reid.random = random
            have_reid = True
            if reid.n_units() < 10:
                raise Error("only " + String(reid.n_units()) + " units; the reidentification test needs many units")
        else:
            if not have_plain:
                plain = make_frame(p, columns, False, False)
                plain.repeats = repeats
                plain.random = random
                have_plain = True
            if plain.n_units() < 10:
                raise Error("only " + String(plain.n_units()) + " units without an event; the " + kind_name(kind)
                            + " test needs many units")


def union_columns(sets: List[List[Int]]) -> List[Int]:
    var out = List[Int]()
    for s in sets:
        for c in s:
            var seen = False
            for o in out:
                if o == c:
                    seen = True
            if not seen:
                out.append(c)
    return out^


def positions(f: Frame, cols: List[Int]) -> List[Int]:
    var out = List[Int]()
    for c in cols:
        out.append(f.col_pos(c))
    return out^


def pair_tests(mut p: Panel, set_names: List[String], sets: List[List[Int]], which: List[Int], lo: Float64,
               hi: Float64, n_pairs: Int, repeats: Int, n_boot: Int, random: Bool, seed: Int,
               scorer: Scorer) raises -> PairTestsOut:
    for s in sets:
        if len(s) == 0:
            raise Error("every feature set needs at least one column")
    var columns = union_columns(sets)
    var reid = Frame()
    var plain = Frame()
    var have_reid = False
    var have_plain = False
    frames_for(p, columns, which, repeats, random, reid, plain, have_reid, have_plain)
    var set_cols = List[List[Int]]()
    for s in sets:
        set_cols.append(positions(reid if have_reid else plain, s))
    # one task per (test, repeat), every task independent: run them across the cores
    var task_kind = List[Int]()
    var task_k = List[Int]()
    var runs = List[Run]()
    for kind in which:
        for k in range(repeats):
            task_kind.append(kind)
            task_k.append(k)
            runs.append(Run(kind, k))
    var errs = List[String](length=len(runs), fill=String(""))

    def task(i: Int) {mut runs, mut errs, imm task_kind, imm task_k, imm reid, imm plain, imm set_cols, imm scorer,
                       imm seed, imm lo, imm hi, imm n_pairs, imm n_boot}:
        try:
            if task_kind[i] == REID:
                runs[i] = one_seed(reid, task_kind[i], task_k[i], seed, set_cols, lo, hi, n_pairs, 20, n_boot, scorer)
            else:
                runs[i] = one_seed(plain, task_kind[i], task_k[i], seed, set_cols, lo, hi, n_pairs, 20, n_boot,
                                   scorer)
        except e:
            errs[i] = String(e)

    run_tasks(task, len(runs))
    for i in range(len(errs)):
        if errs[i].byte_length() > 0:
            raise Error(errs[i])
    var out = PairTestsOut()
    for kind in which:
        out.kinds.append(kind)
        out.tables.append(table(runs, kind, set_names))
    out.has_reid = have_reid
    out.n_units_reid = reid.n_units() if have_reid else 0
    out.has_time_order = have_plain
    out.n_units_time_order = plain.n_units() if have_plain else 0
    return out^


struct ImportanceRow(Copyable, Movable):
    var column: Int
    var single: Float64
    var drop: Float64
    var all: Float64

    def __init__(out self, column: Int, single: Float64, drop: Float64, all: Float64):
        self.column = column
        self.single = single
        self.drop = drop
        self.all = all


def column_importance(mut p: Panel, columns_in: List[Int], which: List[Int], lo: Float64, hi: Float64,
                      n_pairs: Int, repeats: Int, random: Bool, seed: Int, scorer: Scorer,
                      mut kinds_out: List[Int]) raises -> List[List[ImportanceRow]]:
    var columns = List[Int]()
    for c in columns_in:
        var seen = False
        for o in columns:
            if o == c:
                seen = True
        if not seen:
            columns.append(c)
    if len(columns) == 0:
        raise Error("column_importance needs at least one column")
    var reid = Frame()
    var plain = Frame()
    var have_reid = False
    var have_plain = False
    frames_for(p, columns, which, repeats, random, reid, plain, have_reid, have_plain)
    var nc = len(columns)
    # column sets, as Python's sorted set of tuples: (all), each (j,), each all-but-j; none empty
    var sets = List[List[Int]]()
    var full = List[Int]()
    for j in range(nc):
        full.append(j)
    sets.append(full.copy())
    for j in range(nc):
        sets.append([j])
        var rest = List[Int]()
        for i in range(nc):
            if i != j:
                rest.append(i)
        if len(rest) > 0:
            sets.append(rest^)
    var uniq = _sorted_unique_tuples(sets)
    var out = List[List[ImportanceRow]]()
    kinds_out = List[Int]()
    for kind in which:
        var draws = List[Draw]()
        for k in range(repeats):
            if kind == REID:
                draws.append(draw(reid, kind, k, seed, lo, hi, n_pairs, 20))
            else:
                draws.append(draw(plain, kind, k, seed, lo, hi, n_pairs, 20))
        # auc[set][k]
        var aucs = List[List[Float64]]()
        for s in uniq:
            var per_k = List[Float64]()
            for k in range(repeats):
                var sc: List[Float64]
                if kind == REID:
                    sc = draws[k].fit(reid, s, scorer, seed)
                else:
                    sc = draws[k].fit(plain, s, scorer, seed)
                per_k.append(auc(draws[k].y_test(), sc))
            aucs.append(per_k^)
        var a_full = aucs[_find(uniq, full)].copy()
        var rows = List[ImportanceRow]()
        for j in range(nc):
            var single = aucs[_find(uniq, [j])].copy()
            var rest = List[Int]()
            for i in range(nc):
                if i != j:
                    rest.append(i)
            var r_auc = List[Float64]()
            if len(rest) == 0:
                for _ in range(repeats):
                    r_auc.append(0.5)
            else:
                r_auc = aucs[_find(uniq, rest)].copy()
            var diff = List[Float64]()
            for k in range(repeats):
                diff.append(a_full[k] - r_auc[k])
            rows.append(ImportanceRow(columns[j], np_mean(single), np_mean(diff), np_mean(a_full)))
        # sorted by single-column AUC, highest first, ties in column order
        var keys = List[Float64]()
        for r in rows:
            keys.append(-r.single)
        var o = argsort_stable(keys)
        var sorted_rows = List[ImportanceRow]()
        for i in o:
            sorted_rows.append(rows[i].copy())
        out.append(sorted_rows^)
        kinds_out.append(kind)
    return out^


def _less_tuple(a: List[Int], b: List[Int]) -> Bool:
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return a[i] < b[i]
    return len(a) < len(b)


def _same_tuple(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _sorted_unique_tuples(sets: List[List[Int]]) -> List[List[Int]]:
    var out = List[List[Int]]()
    for s in sets:
        var dup = False
        for o in out:
            if _same_tuple(o, s):
                dup = True
        if not dup:
            out.append(s.copy())
    # insertion sort (a few dozen sets)
    for i in range(1, len(out)):
        var j = i
        while j > 0 and _less_tuple(out[j], out[j - 1]):
            var t = out[j].copy()
            out[j] = out[j - 1].copy()
            out[j - 1] = t^
            j -= 1
    return out^


def _find(sets: List[List[Int]], t: List[Int]) -> Int:
    for i in range(len(sets)):
        if _same_tuple(sets[i], t):
            return i
    return -1
