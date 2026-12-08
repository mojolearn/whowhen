# whowhen for C++

A header-only C++17 wrapper over the compiled whowhen core (libwhowhen, `include/whowhen.h`).
It hands the core the table as columns (unit codes in sorted unit order, labels as Python's
`str()` writes them); the core deduplicates and sorts the rows, reads the horizon and writes the
printed report, so the report is the same as Python's and R's, bit for bit. No third-party dependency; it loads libwhowhen at run time with `dlopen`, so it runs
on Linux and macOS. Windows is not supported.

## Libraries

Two libraries are named by environment variables (or passed to `report_json`):

- `WHOWHEN_LIB`: libwhowhen (`libwhowhen.so` / `libwhowhen.dylib`, built with `pixi run build`)
- `MOJOLEARN_CORE_LIB`: mojolearn's core library (`libmojolearn_core.so` / `.dylib`)

## Use

```cpp
#include <whowhen.hpp>

whowhen::Table t;
t.add_text("patient_id", {"p1", "p1", "p2", "p2"})
 .add_numeric("hour", {0, 6, 0, 6})
 .add_numeric("hr", {72, 80, 95, NAN})          // NaN is missing
 .add_integer("sepsis", {0, 1, 0, 0});
t.set_unit("patient_id").set_time("hour").set_event("sepsis");

whowhen::Options o;
o.features = std::vector<std::string>{"whowhenall"};   // every column, ranked
o.repeats = 3;

std::string report = whowhen::report_json(t, o);      // throws std::runtime_error on refusal
std::cout << whowhen::report_text(report);            // the report as Python prints it
```

- Columns: `add_numeric` (double, NaN missing), `add_integer` (int64), `add_text`
  (`std::optional<std::string>`, nullopt missing), `add_datetime_ns` (int64 nanoseconds since
  1970-01-01 UTC, `whowhen::kNaT` missing).
- Unit columns may be integer, numeric or text. Labels are written as Python's `str()` writes
  them; prefer integer or text identifiers (see the limits in `whowhen.hpp`).
- `Options::feature_sets` gives named sets of columns, in order. `features = {"whowhenall"}`
  checks and ranks every column.
- Rows may come in any order and repeat a (unit, time); the core drops repeats (keeping the
  first) and sorts.
- Horizon: `horizon_string` as the user writes it ("12h", "30D" for a datetime time column, read
  by the core as pandas.Timedelta reads it, months and years refused; a number such as "6"
  otherwise), or `horizon` as a number in a numeric time column's scale. `horizon_text`, if set,
  is how the report shows it.
- `whowhen::report_text(report)` returns the report's `"text"` member: the whole printed report,
  exactly as Python prints it.
- Every float in the report is a string `"f64:<16 hex digits>"`; `whowhen::decode_f64` gives the
  exact double.

## Build

Header only: add `cpp/include` to the include path and link `-ldl` on Linux with glibc older than
2.34. With CMake, `add_subdirectory(cpp)` and link `whowhen::whowhen`.

## Shared cases

```
c++ -std=c++17 -O2 -Icpp/include cpp/tests/run_cases.cpp -o run_cases   # add -ldl on older Linux
WHOWHEN_LIB=build/libwhowhen.dylib MOJOLEARN_CORE_LIB=/path/to/libmojolearn_core.dylib \
  ./run_cases tests/cases
```

It prints PASS or FAIL per case and exits nonzero on any failure. Each case's whole report,
`"text"` included, must equal its `expected.json`.
