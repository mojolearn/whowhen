# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""AUC and the unit-cluster bootstrap: whowhen/_stats.py.

The AUC follows scikit-learn's roc_auc_score step by step (sklearn/metrics/_ranking.py 1.9:
the ROC curve's counts at each distinct score, collinear points dropped, then scipy's trapezoid
rule summed pairwise as numpy sums). Its counts are whole numbers, so only the final ratios and the
trapezoid sum round, in numpy's order. The bootstrap's sums are of whole and half-whole numbers
far below 2**52, so they are exact in any order.
"""
from whowhen.rng import Generator
from whowhen.util import argsort_stable, np_sum


def auc(y: List[Int], s: List[Float64]) raises -> Float64:
    var n = len(y)
    var has0 = False
    var has1 = False
    for v in y:
        if v == 0:
            has0 = True
        else:
            has1 = True
    if not (has0 and has1):
        raise Error("the held-out pairs contain one class only; the panel has too few eligible units for this "
                    + "offset range")
    for v in s:
        if v != v:
            raise Error("Input contains NaN.")
    # descending order of score (ties in any order: only whole groups of ties are counted)
    var neg = List[Float64](capacity=n)
    for v in s:
        neg.append(-v)
    var o = argsort_stable(neg)
    var tps = List[Float64]()
    var fps = List[Float64]()
    var cum: Float64 = 0.0
    for i in range(n):
        cum += Float64(y[o[i]])
        if i == n - 1 or s[o[i + 1]] != s[o[i]]:
            tps.append(cum)
            fps.append(Float64(1 + i) - cum)
    # drop points collinear with their neighbours
    var m = len(fps)
    var tp2 = List[Float64]()
    var fp2 = List[Float64]()
    tp2.append(0.0)
    fp2.append(0.0)
    for j in range(m):
        var keep = True
        if m > 2 and j > 0 and j < m - 1:
            var df = (fps[j + 1] - fps[j]) - (fps[j] - fps[j - 1])
            var dt = (tps[j + 1] - tps[j]) - (tps[j] - tps[j - 1])
            keep = df != 0 or dt != 0
        if keep:
            tp2.append(tps[j])
            fp2.append(fps[j])
    var last_f = fp2[len(fp2) - 1]
    var last_t = tp2[len(tp2) - 1]
    var terms = List[Float64](capacity=len(fp2))
    for j in range(1, len(fp2)):
        var x1 = fp2[j] / last_f
        var x0 = fp2[j - 1] / last_f
        var y1 = tp2[j] / last_t
        var y0 = tp2[j - 1] / last_t
        terms.append(((x1 - x0) * (y1 + y0)) / 2.0)
    return np_sum(terms)


def bootstrap_auc(y: List[Int], scores: List[Float64], roles: List[List[Int]], n_units: Int, n_boot: Int,
                  mut rng: Generator) -> List[Float64]:
    """Unit-cluster bootstrap of the AUC: units resampled with replacement, each row weighted by the
    product over its roles of its unit's multiplicity; replicates with no pair of classes dropped."""
    var n = len(y)
    var order = argsort_stable(scores)
    var ys = List[Float64](capacity=n)
    var starts = List[Int]()
    for i in range(n):
        ys.append(Float64(y[order[i]]))
        if i == 0 or scores[order[i]] != scores[order[i - 1]] or scores[order[i]] != scores[order[i]]:
            starts.append(i)
    starts.append(n)
    var r_roles = List[List[Int]]()
    for r in roles:
        var rr = List[Int](capacity=n)
        for i in range(n):
            rr.append(r[order[i]])
        r_roles.append(rr^)
    var out = List[Float64]()
    var counts = List[Float64](length=n_units, fill=0)
    for _ in range(n_boot):
        for u in range(n_units):
            counts[u] = 0
        for _ in range(n_units):
            counts[rng.integers(0, n_units)] += 1
        var below: Float64 = 0.0
        var num: Float64 = 0.0
        var sp: Float64 = 0.0
        var sn: Float64 = 0.0
        for g in range(len(starts) - 1):
            var gp: Float64 = 0.0
            var gn: Float64 = 0.0
            for i in range(starts[g], starts[g + 1]):
                var w: Float64 = 1.0
                for r in r_roles:
                    w = w * counts[r[i]]
                gp += w * ys[i]
                gn += w * (1.0 - ys[i])
            num += gp * (below + 0.5 * gn)
            below += gn
            sp += gp
            sn += gn
        var den = sp * sn
        if den > 0:
            out.append(num / den)
    return out^
