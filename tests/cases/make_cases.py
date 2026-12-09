# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""Write the shared cases every language package replays: a table (table.csv), the call
(args.json) and the core's report (expected.json, floats as exact bits). A package passes a case
when its own call on that table gives the same JSON, member for member and bit for bit.

    WHOWHEN_LIB=... MOJOLEARN_CORE_LIB=... python tests/cases/make_cases.py

The expected reports hold for the libmojolearn_core they were made with (args.json records its
version); remake them when that changes.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "native"))

from test_parity import panel  # noqa: E402
from whowhen import _native  # noqa: E402

CASES = {
    "numeric_time_event": (dict(), dict(unit="unit", time="t", event="ev", features=None)),
    "named_sets": (dict(seed=1), dict(unit="unit", time="t", event="ev",
                                      features={"raw": ["x1", "x2"], "more": ["x2", "x3", "cat"]})),
    "datetime_horizon": (dict(seed=2, datetime=True), dict(unit="unit", time="t", event="ev",
                                                           features=["x1", "x2", "x3"], horizon="12h")),
    "no_time": (dict(seed=3, with_time=False), dict(unit="unit", time=None, event="ev",
                                                     features=["whowhenall"])),
}

for name, (tab, call) in CASES.items():
    d = HERE / name
    d.mkdir(exist_ok=True)
    df = panel(**tab)
    if tab.get("datetime"):
        df["t"] = df["t"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    df.to_csv(d / "table.csv", index=False)
    import pandas as pd
    back = pd.read_csv(d / "table.csv")
    if tab.get("datetime"):
        back["t"] = pd.to_datetime(back["t"])
    args = {**call, "repeats": 2, "n_pairs": 1500, "random": False, "seed": 0,
            "datetime_columns": ["t"] if tab.get("datetime") else []}
    text, _ = _native.run_text(back, call["unit"], call["time"], call["event"], features=call["features"],
                               horizon=call.get("horizon"), repeats=2, random=False, n_pairs=1500, seed=0)
    rep = json.loads(text)
    args["mojolearn_version"] = rep["scorer"]["params"]["version"]
    (d / "args.json").write_text(json.dumps(args, indent=1) + "\n")
    (d / "expected.json").write_text(json.dumps(rep, indent=1, sort_keys=False) + "\n")
    print(name, len(back), "rows")
