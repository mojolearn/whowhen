# Whowhen.jl

Julia front end for whowhen. It checks a table of repeated observations per unit (patients,
machines, loans, users, vessels) for two signals a model can exploit without predicting anything:

- **who**: can a row be matched to the unit it came from?
- **when**: can two rows of one unit be put in time order?

The checks run in the compiled core, libwhowhen, which every whowhen package (Python, R, Julia,
MATLAB/Octave) calls, so every language gets the same numbers, bit for bit. See the whowhen
README for what each check means.

## Setup

Two shared libraries are found from the environment at first use:

```bash
export WHOWHEN_LIB=/path/to/libwhowhen.dylib               # .so on Linux
export MOJOLEARN_CORE_LIB=/path/to/libmojolearn_core.dylib  # the core scores with it
```

## Use

```julia
using Whowhen, CSV, DataFrames

df = DataFrame(CSV.File("stays.csv"))
r = report(df; unit="patient_id", time="hour", event="sepsis")
display(r)                       # the printed report, exactly as Python prints it
r["pair_tests"]["reidentification"][1]["auc"]   # exact Float64
```

`report(table; unit, time=nothing, event=nothing, features=nothing, horizon=nothing, repeats=3,
random=false, n_pairs=20000)` takes any Tables.jl table, its rows in any order: the core drops
repeated (unit, time) rows, keeping the first, and sorts by (unit, time) itself.

| Argument | What it is |
|---|---|
| `unit` | the column naming the unit (numbers or text, no missing values) |
| `time` | the column giving when the row was observed; `nothing` if rows are not ordered in time. Numbers keep their scale; `Date`, `DateTime` and ISO 8601 text make it a datetime column |
| `event` | a column that is nonzero where the event happens (missing counts as 0) |
| `features` | `nothing`, `["whowhenall"]`, a vector of column names, or named sets as an ordered dictionary or a vector of `name => names` pairs (a plain `Dict` is unordered, so its keys are sorted) |
| `horizon` | for forecasting: a number in the time column's scale, or for a datetime column `"45s"`, `"90min"`, `"12h"`, `"30D"`, `"2W"`, `"500ms"` (read by the core as pandas.Timedelta reads it) or a `Dates.Period` (sent as its exact nanoseconds); months and years are refused |
| `repeats` | how many times every check is run |
| `random` | draw held-out units at random; the seed drawn is recorded in the report |
| `n_pairs` | the most row pairs each run uses |

The result is a `Report`: `r.data` is the core's report as a `Dict{String,Any}`, every float
decoded to its exact `Float64`; `r["text"]` is the whole printed report, which `show` prints.
Offsets are in the time column's scale, nanoseconds for a
datetime column. The core's refusals are thrown as `ArgumentError` (Python's `ValueError` and
`TypeError`) or `KeyError`.

Unit labels are written as Python's `str()` writes them, because the fixed unit groups hash that
text. Integers, text, logicals and `Float64` units follow it exactly; other float types are
widened to `Float64` first.

## Tests

```bash
WHOWHEN_LIB=... MOJOLEARN_CORE_LIB=... julia --project=. -e 'using Pkg; Pkg.test()'
```

The tests replay the shared cases in the whowhen repository's `tests/cases` (or
`WHOWHEN_CASES`) and require the report to equal `expected.json` member for member and bit for
bit, its printed text included. Without the two libraries those cases are skipped.
