# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""Time-only baseline: how much of the task does elapsed time alone predict?

Many event tasks on panel data can be scored well above chance from one
number, the time since the unit was first observed. A model's score
means little until it is set beside that.

Each replicate holds out one group of the units and fits the same
scorer on several inputs: the clock alone, the features alone, and the
features with the clock. When rows have missing values, the count of
observed values per row is added as a second cheap input.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ._stats import auc
from .pair_tests import cores, n_workers, pick_seed
from .validation import follow_up_note, forecast_labels, held_out
from .pairs import unit_groups
from .panel import Panel
from .scorers import Scorer, fit_score, resolve


def _replicate(sets: dict, y, unit, b: int, seed: int, groups, random: bool,
               scorer: Scorer, threads: int) -> dict | None:
    rng = np.random.default_rng([seed, b])
    te = held_out(groups, b, random, rng)[unit]
    if y[te].min() == y[te].max() or y[~te].min() == y[~te].max():
        return None
    return {name: auc(y[te], fit_score(scorer, seed + b, threads, X[~te],
                                       y[~te], X[te]))
            for name, X in sets.items()}


@dataclass
class TimeOnlyResult:
    """What the time-only baseline found.

    table : one row per input, with the mean held-out AUC and the 2.5
        and 97.5 percentiles over repeats.
    gain, gain_lo, gain_hi : AUC of features with the clock minus AUC of
        the clock alone, per replicate: what the features add once the
        clock is known.
    """
    table: pd.DataFrame
    gain: float
    gain_lo: float
    gain_hi: float
    repeats: int
    scorer: dict
    info: dict

    def to_dict(self) -> dict:
        return {"table": self.table.to_dict(orient="records"),
                "gain": self.gain, "gain_lo": self.gain_lo,
                "gain_hi": self.gain_hi, "repeats": self.repeats,
                "scorer": self.scorer, "info": self.info}

    def __repr__(self) -> str:
        return (f"time-only baseline ({self.repeats} repeats, units held "
                f"out, scorer: {self.scorer['name']})\n"
                f"{self.table.round(3).to_string(index=False)}\n"
                f"  features add {self.gain:+.3f} "
                f"[{self.gain_lo:+.3f}, {self.gain_hi:+.3f}] to time alone"
                + follow_up_note(self.info))


def time_only_baseline(panel: Panel, features, *, horizon=None, model=None,
                   repeats: int = 3,
                   random: bool = False, seed: int | None = None,
                   n_jobs: int | None = None) -> TimeOnlyResult:
    """Score the event task from elapsed time alone, and beside the features.

    Parameters are as in ``record_wise_validation``. The clock is the time since
    the unit's first row. ``features`` should not themselves include a
    clock column if the comparison is to mean anything.
    """
    if not panel.event:
        raise ValueError("the time-only baseline needs a panel with an event "
                         "column; pass event= to Panel")
    if panel.time is None:
        raise ValueError("the time-only baseline needs a time column")
    features = list(features)
    seed = pick_seed(seed, random)
    sc = resolve(model)
    frame = panel.frame(features, keep_event_units=True)
    X, y, unit, time = frame.X, frame.y, frame.unit, frame.time
    first = np.full(frame.n_units, np.inf)
    np.minimum.at(first, unit, time)
    clock = (time - first[unit]).astype(np.float32)
    if panel.datetime:
        clock = (clock / 3.6e12).astype(np.float32)      # hours
    clock = clock[:, None]
    unfollowed = None
    if horizon is not None:
        keep, y, unfollowed = forecast_labels(unit, time, y,
                                              panel.offset(horizon))
        X, unit, clock = X[keep], unit[keep], clock[keep]
    sets = {"time": clock, "features": X,
            "features + time": np.hstack([X, clock])}
    if np.isnan(X).any():
        counts = (~np.isnan(X)).sum(1, keepdims=True).astype(np.float32)
        sets = {"time": clock, "time + counts": np.hstack([clock, counts]),
                "features": X, "features + time": sets["features + time"]}
    groups = unit_groups(frame, repeats + 1)
    workers = n_workers(n_jobs, repeats)
    threads = max(1, cores() // workers)
    runs = Parallel(n_jobs=workers)(
        delayed(_replicate)(sets, y, unit, b, seed, groups, random, sc,
                            threads)
        for b in range(repeats))
    per = pd.DataFrame([r for r in runs if r is not None])
    if per.empty:
        raise ValueError("no replicate had both classes in its test and "
                         "training rows; the panel has too few events")
    table = pd.DataFrame([{"input": c, "auc": per[c].mean(),
                           "lo": np.percentile(per[c], 2.5),
                           "hi": np.percentile(per[c], 97.5)}
                          for c in per.columns])
    g = per["features + time"] - per["time"]
    info = {"features": features, "n_units": frame.n_units,
            "n_rows": int(len(y)), "event_rate": float(y.mean()),
            "horizon": None if horizon is None else str(horizon),
            "rows_without_follow_up": unfollowed,
            "repeats_requested": repeats, "seed": seed}
    return TimeOnlyResult(table=table, gain=float(g.mean()),
                       gain_lo=float(np.percentile(g, 2.5)),
                       gain_hi=float(np.percentile(g, 97.5)),
                       repeats=len(per), scorer=sc.describe(), info=info)
