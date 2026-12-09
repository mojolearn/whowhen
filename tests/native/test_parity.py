# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""The compiled core against the Python checks, report against report, bit for bit.

Both engines score with the same classifier: the Python checks get a scorer that calls the same
libmojolearn_core through ctypes, so any difference is the port's. Needs libwhowhen (WHOWHEN_LIB or
build/) and libmojolearn_core (MOJOLEARN_CORE_LIB).
"""
import ctypes
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import whowhen as ww
from whowhen import _native

ROOT = Path(__file__).resolve().parents[2]
if not os.environ.get("WHOWHEN_LIB"):
    for ext in ("dylib", "so"):
        p = ROOT / "build" / f"libwhowhen.{ext}"
        if p.exists():
            os.environ["WHOWHEN_LIB"] = str(p)

pytestmark = pytest.mark.skipif(
    not (os.environ.get("WHOWHEN_LIB") and os.environ.get("MOJOLEARN_CORE_LIB")),
    reason="needs WHOWHEN_LIB and MOJOLEARN_CORE_LIB")

_CORE = None


def _core():
    global _CORE
    if _CORE is None:
        L = ctypes.CDLL(os.environ["MOJOLEARN_CORE_LIB"])
        for f in ("mojolearn_estimator_new_named", "mojolearn_member_fit", "mojolearn_member_call",
                  "mojolearn_member_free", "mojolearn_core_last_error"):
            getattr(L, f).restype = ctypes.c_int64
        _CORE = L
    return _CORE


class CoreGBDT:
    """mojolearn's GradientBoosting through libmojolearn_core, with whowhen's settings."""

    def __init__(self, seed):
        self.seed = seed

    def _err(self):
        buf = ctypes.create_string_buffer(8192)
        _core().mojolearn_core_last_error(buf, ctypes.c_int64(8192))
        return buf.value.decode()

    def fit(self, X, y):
        L = _core()
        i64 = ctypes.c_int64
        keys = [b"loss", b"n_estimators", b"learning_rate", b"max_depth", b"grow_policy", b"boosting_type",
                b"random_state"]
        K = len(keys)
        kinds = (i64 * K)(3, 0, 1, 0, 3, 3, 0)
        nums = (ctypes.c_double * K)(0, 300, 0.05, 6, 0, 0, 0)
        ints = (i64 * K)(0, 300, 0, 6, 0, 0, self.seed)
        texts = (ctypes.c_char_p * K)(b"Logloss", None, None, None, b"SymmetricTree", b"Plain", None)
        fam, st = i64(), i64()
        r = L.mojolearn_estimator_new_named(b"GradientBoosting", i64(K), (ctypes.c_char_p * K)(*keys), kinds,
                                            nums, ints, texts, None, ctypes.byref(fam), ctypes.byref(st))
        assert r == 0, self._err()
        self.fam, self.st = fam, st
        X = np.ascontiguousarray(X, np.float32)
        yf = np.ascontiguousarray(y, np.float32)
        r = L.mojolearn_member_fit(fam, st, X.ctypes.data_as(ctypes.c_void_p), i64(X.shape[0]), i64(X.shape[1]),
                                   i64(0), yf.ctypes.data_as(ctypes.c_void_p), i64(len(yf)), i64(1), i64(0),
                                   None, i64(0), i64(0), i64(0), i64(0), i64(0), None, i64(0), i64(0), i64(0),
                                   i64(0), None, None, None, None, None, None)
        assert r == 0, self._err()
        return self

    def predict_proba(self, X):
        L = _core()
        i64 = ctypes.c_int64
        X = np.ascontiguousarray(X, np.float32)
        P = np.zeros((X.shape[0], 2))
        r = L.mojolearn_member_call(self.fam, self.st, i64(5), X.ctypes.data_as(ctypes.c_void_p),
                                    i64(X.shape[0]), i64(X.shape[1]), i64(0), None, i64(0), i64(0), i64(0),
                                    None, i64(0), i64(0), P.ctypes.data_as(ctypes.c_void_p), i64(X.shape[0]),
                                    i64(2), i64(1), i64(0), None)
        assert r == 0, self._err()
        L.mojolearn_member_free(self.fam, self.st)
        return P


def core_factory(seed):
    return CoreGBDT(seed)


def panel(n_units=60, n_times=10, seed=0, datetime=False, with_time=True, nan=True, text=True):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        site = u % 3
        sick = u % 4 == 0
        onset = rng.integers(4, n_times) if sick else None
        lvl = rng.normal(0, 1)
        for t in range(n_times):
            if rng.random() < 0.15:
                continue
            x1 = lvl + rng.normal(0, 0.5)
            x2 = 0.1 * t + rng.normal(0, 1)
            x3 = rng.normal(0, 1) if not (nan and rng.random() < 0.1) else np.nan
            ev = int(onset is not None and t >= onset)
            rows.append((f"p{u:03d}", t, x1, x2, x3, f"site{site}", ev, ["a", "b", "c"][(u + t) % 3]))
    df = pd.DataFrame(rows, columns=["unit", "t", "x1", "x2", "x3", "site", "ev", "cat"])
    if not text:
        df = df.drop(columns=["cat"])
    if datetime:
        df["t"] = pd.Timestamp("2024-01-01") + pd.to_timedelta(df["t"] * 6, unit="h")
    if not with_time:
        df = df.drop(columns=["t"])
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _strip(v, path=""):
    """The report as plain values, without what names the engine (scorer, workers)."""
    if isinstance(v, dict):
        return {k: _strip(x, path + "/" + k) for k, x in v.items() if k not in ("scorer", "workers")}
    if isinstance(v, list):
        return [_strip(x, path) for x in v]
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _same(a, b, path=""):
    if isinstance(a, dict):
        assert set(a) == set(b), (path, sorted(set(a) ^ set(b)))
        for k in a:
            _same(a[k], b[k], path + "/" + str(k))
    elif isinstance(a, list):
        assert len(a) == len(b), (path, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        assert (math.isnan(a) and math.isnan(b)) or a == b, (path, a, b)
    else:
        assert a == b, (path, a, b)


CASES = {
    "numeric_time_event": dict(df=lambda: panel(), unit="unit", time="t", event="ev", features=None),
    "ranked_sets": dict(df=lambda: panel(seed=1), unit="unit", time="t", event="ev",
                        features={"raw": ["x1", "x2"], "more": ["x2", "x3", "cat"]}),
    "datetime_horizon": dict(df=lambda: panel(seed=2, datetime=True), unit="unit", time="t", event="ev",
                             features=["x1", "x2", "x3"], horizon="12h"),
    "no_time": dict(df=lambda: panel(seed=3, with_time=False), unit="unit", time=None, event="ev",
                    features=["whowhenall"]),
    "no_event": dict(df=lambda: panel(seed=4, nan=False, text=False), unit="unit", time="t", event=None,
                     features=None),
}


@pytest.mark.parametrize("name", list(CASES))
def test_native_equals_python(name, monkeypatch):
    c = CASES[name]
    df = c["df"]()
    kw = dict(unit=c["unit"], time=c["time"], event=c["event"], features=c["features"], repeats=2, n_pairs=1500)
    if c.get("horizon"):
        kw["horizon"] = c["horizon"]
    monkeypatch.setenv("WHOWHEN_JOBS", "1")
    py = ww.report(df, **kw, _scorer=core_factory)
    nat = ww.report(df, **kw)
    assert _native.available()
    a, b = _strip(py.to_dict()), _strip(nat.to_dict())
    _same(a, b)
    keep = lambda r: [line for line in repr(r).splitlines() if "scorer" not in line]
    assert keep(py) == keep(nat)
    # the core prints the report itself, for every language: exactly Python's text
    assert nat.core_text == repr(nat)
