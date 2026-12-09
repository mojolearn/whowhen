# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""The compiled core: whowhen's checks in libwhowhen, called through its C interface.

`report()` runs here when libwhowhen and the Mojolearn core library (libmojolearn_core) can be
loaded and the scorer is the default one; otherwise it runs the Python checks in this package,
which stay as the fallback (Windows and Intel Macs, where Mojo does not run, and any custom
scorer). Both give the same numbers: the core reproduces numpy's random generator, sorting and
sums, scikit-learn's AUC and pandas' rounding bit for bit.

The libraries are found by WHOWHEN_LIB (libwhowhen) and MOJOLEARN_CORE_LIB (libmojolearn_core), or
next to this file in _lib/ (a platform wheel carries libwhowhen there), or, for libmojolearn_core,
inside the installed mojolearn package. WHOWHEN_ENGINE=python forces the Python checks; =native refuses to fall
back.
"""
from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ABI = 1
_EXT = "dylib" if sys.platform == "darwin" else "so"
_lib = None


def _find(env: str, name: str) -> str | None:
    p = os.environ.get(env)
    if p:
        return p
    here = Path(__file__).resolve().parent / "_lib" / f"{name}.{_EXT}"
    return str(here) if here.exists() else None


def library() -> ctypes.CDLL | None:
    """libwhowhen, loaded once; None when it cannot be."""
    global _lib
    if _lib is None:
        path = _find("WHOWHEN_LIB", "libwhowhen")
        core = mojolearn_core()
        if not path or not core:
            return None
        # libmojolearn_core first: it brings the Mojo runtime libwhowhen links to, so the process
        # holds one runtime and libwhowhen needs no search path of its own
        ctypes.CDLL(core, mode=ctypes.RTLD_GLOBAL)
        lib = ctypes.CDLL(path)
        lib.whowhen_abi_version.restype = ctypes.c_int64
        if lib.whowhen_abi_version() != ABI:
            raise RuntimeError(f"{path} has ABI {lib.whowhen_abi_version()}, this package needs {ABI}")
        lib.whowhen_report.restype = ctypes.c_int64
        lib.whowhen_report.argtypes = [ctypes.c_int64] * 13
        lib.whowhen_free.restype = ctypes.c_int64
        lib.whowhen_free.argtypes = [ctypes.c_int64]
        _lib = lib
    return _lib


def mojolearn_core() -> str | None:
    """MOJOLEARN_CORE_LIB, else _lib/ beside this file, else the CPU core library inside an installed
    mojolearn package (where its wheel carries one)."""
    p = _find("MOJOLEARN_CORE_LIB", "libmojolearn_core")
    if p:
        return p
    import importlib.util
    spec = importlib.util.find_spec("mojolearn")
    if spec is None or not spec.submodule_search_locations:
        return None
    for root in spec.submodule_search_locations:
        hits = sorted(Path(root).rglob(f"libmojolearn_core.{_EXT}"))
        if hits:
            return str(hits[0])
    return None


def citation() -> str | None:
    """The core's citation text (whowhen_citation), or None when libwhowhen cannot be loaded."""
    if os.environ.get("WHOWHEN_ENGINE") == "python":
        return None
    try:
        lib = library()
    except (OSError, RuntimeError):
        return None
    if lib is None:
        return None
    try:
        fn = lib.whowhen_citation
    except AttributeError:      # a libwhowhen built before the entry existed
        return None
    fn.restype = ctypes.c_int64
    fn.argtypes = [ctypes.c_int64] * 2
    out_ptr, out_len = ctypes.c_int64(0), ctypes.c_int64(0)
    fn(ctypes.addressof(out_ptr), ctypes.addressof(out_len))
    text = ctypes.string_at(out_ptr.value, out_len.value).decode()
    lib.whowhen_free(out_ptr.value)
    return text


def available() -> bool:
    if os.environ.get("WHOWHEN_ENGINE") == "python":
        return False
    try:
        return library() is not None and mojolearn_core() is not None
    except OSError:
        return False


def _f64(x: float) -> str:
    return "f64:" + struct.pack(">d", float(x)).hex()


def _decode(v):
    if isinstance(v, str) and v.startswith("f64:"):
        return struct.unpack(">d", bytes.fromhex(v[4:]))[0]
    if isinstance(v, list):
        return [_decode(x) for x in v]
    if isinstance(v, dict):
        return {k: _decode(x) for k, x in v.items()}
    return v


def _columns_of(panel, unit, time, event):
    """Every column but unit, time and event, as float64: numbers as they are, anything else as
    codes (equal values, equal codes) with NaN for a missing value."""
    names, numeric, arrays = [], [], []
    for c in panel.df.columns:
        if c in (unit, time, event):
            continue
        col = panel.df[c]
        if pd.api.types.is_numeric_dtype(col):
            a = col.to_numpy(np.float64, na_value=np.nan)
            numeric.append(True)
        else:
            codes = pd.factorize(col)[0].astype(np.float64)
            codes[codes < 0] = np.nan
            a = codes
            numeric.append(False)
        names.append(str(c))
        arrays.append(np.ascontiguousarray(a, dtype=np.float64))
    return names, numeric, arrays


def run(df: pd.DataFrame, unit: str, time, event, *, features, horizon, repeats: int, random: bool,
        n_pairs: int, seed: int, only=None) -> dict:
    """The report as the core returns it, floats decoded; raises what the core refuses with."""
    text, panel = run_text(df, unit, time, event, features=features, horizon=horizon, repeats=repeats,
                           random=random, n_pairs=n_pairs, seed=seed, only=only)
    out = _decode(json.loads(text))
    out["_panel"] = panel
    return out


def run_text(df: pd.DataFrame, unit: str, time, event, *, features, horizon, repeats: int, random: bool,
             n_pairs: int, seed: int, only=None):
    """(the core's report JSON text, the Panel); raises what the core refuses with."""
    from .panel import Panel
    lib = library()
    panel = Panel(df, unit=unit, time=time, event=event)
    d = panel.df
    codes, uniques = pd.factorize(d[unit], sort=False)
    labels = [str(u) for u in uniques]
    blob = b"".join(s.encode() for s in labels)
    offsets = np.zeros(len(labels) + 1, np.int64)
    offsets[1:] = np.cumsum([len(s.encode()) for s in labels])
    unit_arr = np.ascontiguousarray(codes, np.int64)
    t_arr = None
    if time is not None:
        if panel.datetime:
            t_arr = np.ascontiguousarray(d[time].astype("datetime64[ns]").astype("int64").to_numpy())
        else:
            t_arr = np.ascontiguousarray(d[time].to_numpy(np.float64))
    e_arr = None
    if event is not None:
        e_arr = np.ascontiguousarray(d[event].to_numpy(np.float64, na_value=np.nan))
    names, numeric, arrays = _columns_of(panel, unit, time, event)
    ptrs = np.array([a.ctypes.data for a in arrays] or [0], np.int64)
    feats = features
    if isinstance(feats, dict):
        feats = {str(k): [str(c) for c in v] for k, v in feats.items()}
    elif feats is not None:
        feats = [str(c) for c in feats]
    req = {"unit_name": str(unit), "time_name": None if time is None else str(time),
           "event_name": None if event is None else str(event), "datetime": bool(panel.datetime),
           "columns": [{"name": n, "numeric": b} for n, b in zip(names, numeric)],
           "features": feats, "repeats": int(repeats), "random": bool(random), "seed": int(seed),
           "n_pairs": int(n_pairs), "mojolearn": mojolearn_core()}
    from . import __doi__, __version__
    from .scorers import _doi
    req["whowhen_version"], req["whowhen_doi"] = __version__, __doi__
    req["scorer_doi"] = _doi("mojolearn").get("doi")
    if horizon is not None:
        # what the user wrote, and pandas' reading of it, so Python reads every format pandas does
        req["horizon"] = horizon if isinstance(horizon, str) else _f64(horizon)
        req["horizon_value"] = _f64(panel.offset(horizon))
        req["horizon_text"] = str(horizon)
    if only is not None:
        req["only"] = list(only)
    raw = json.dumps(req).encode()
    rbuf = ctypes.create_string_buffer(raw, len(raw))
    lbuf = ctypes.create_string_buffer(blob, len(blob) + 1)
    out_ptr, out_len = ctypes.c_int64(0), ctypes.c_int64(0)
    code = lib.whowhen_report(
        ctypes.addressof(rbuf), len(raw), len(d), unit_arr.ctypes.data,
        ctypes.addressof(lbuf),
        offsets.ctypes.data, len(labels), 0 if t_arr is None else t_arr.ctypes.data,
        0 if e_arr is None else e_arr.ctypes.data, ptrs.ctypes.data, len(arrays),
        ctypes.addressof(out_ptr), ctypes.addressof(out_len))
    text = ctypes.string_at(out_ptr.value, out_len.value).decode()
    lib.whowhen_free(out_ptr.value)
    del arrays, ptrs, rbuf, lbuf
    if code != 0:
        kind, _, msg = text.partition(": ")
        if kind == "KeyError":
            raise KeyError(msg)
        if kind == "TypeError":
            raise TypeError(msg)
        if kind == "ValueError":
            raise ValueError(msg)
        raise RuntimeError(text)
    return text, panel


def _offset_value(panel, x):
    return pd.Timedelta(int(x), unit="ns") if panel.datetime else np.float64(x)


def to_report(raw: dict, df_cols_unused=None):
    """The core's JSON as the Report object the Python checks return."""
    from . import __doi__, __version__
    from .pair_tests import PairTestResult, KINDS
    from .report import Report
    from .scorers import _doi
    from .time_only import TimeOnlyResult
    from .validation import ValidationResult
    panel = raw.pop("_panel")
    doi = _doi("mojolearn")

    def add_doi(v):
        if isinstance(v, dict):
            if "name" in v and "params" in v and isinstance(v["params"], dict):
                v["params"].update(doi)
            for x in v.values():
                add_doi(x)
        elif isinstance(v, list):
            for x in v:
                add_doi(x)
    add_doi(raw)
    scorer = raw["scorer"]
    info = {"whowhen": {"version": __version__, "doi": __doi__}, **raw["info"]}
    if info.get("offset") is not None:
        info["offset"] = [str(_offset_value(panel, x)) for x in info["offset"]]
    rep = Report(scorer=scorer, info=info, skipped=raw.get("skipped", {}))
    rep.core_text = raw.get("text")   # the report as the core prints it, for every language
    pt = raw.get("pair_tests")
    if pt is not None:
        pinfo = pt["info"]
        if pinfo.get("offset") is not None:
            pinfo["offset"] = [str(_offset_value(panel, x)) for x in pinfo["offset"]]
        kw = {k: pd.DataFrame(pt[k]) for k in KINDS if k in pt}
        rep.pair_tests = PairTestResult(scorer=pt["scorer"], info=pinfo, **kw)
    if raw.get("by_gap") is not None:
        rows = []
        for r in raw["by_gap"]:
            a, b = _offset_value(panel, r.pop("gap_lo")), _offset_value(panel, r.pop("gap_hi"))
            name = r.pop("gap_name")
            rows.append({"test": r.pop("test"), "gap": f"{name}: {a} to {b}", **r})
        rep.by_gap = pd.DataFrame(rows)
    if raw.get("importance") is not None:
        imp = {}
        for kind, rows in raw["importance"].items():
            t = pd.DataFrame(rows)
            t.attrs["scorer"] = scorer
            imp[kind] = t
        rep.importance = imp
    for part in ("record_wise", "temporal_split", "out_of_time"):
        if raw.get(part) is not None:
            setattr(rep, part, {name: ValidationResult(
                gap=v["gap"], lo=v["lo"], hi=v["hi"], auc_record_wise=v["auc_record_wise"],
                auc_subject_wise=v["auc_subject_wise"], repeats=v["repeats"], scorer=v["scorer"],
                per_replicate=pd.DataFrame(v["per_replicate"]), info=v["info"])
                for name, v in raw[part].items()})
    if raw.get("time_only") is not None:
        rep.time_only = {name: TimeOnlyResult(
            table=pd.DataFrame(v["table"]), gain=v["gain"], gain_lo=v["gain_lo"], gain_hi=v["gain_hi"],
            repeats=v["repeats"], scorer=v["scorer"], info=v["info"])
            for name, v in raw["time_only"].items()}
    return rep
