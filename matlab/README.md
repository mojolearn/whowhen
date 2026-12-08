# whowhen for MATLAB and GNU Octave

A thin front end over the compiled whowhen core, libwhowhen (see `../include/whowhen.h`), through
one C MEX file. It hands the core the table's columns as given; the core drops repeated
(unit, time) rows, sorts, reads the horizon and writes the printed report itself, so the report
holds the same numbers and the same text as the Python package, bit for bit. It runs where libwhowhen runs (Linux and Apple silicon macOS). It needs
GNU Octave 7 or later (for `jsondecode`) or MATLAB R2016b or later.

## Build

Compile the MEX once, from MATLAB or Octave:

```matlab
addpath('/path/to/whowhen/matlab/whowhen')
build_whowhen
```

Octave compiles it with `mkoctfile --mex` and MATLAB with `mex`. The MEX does not link
libwhowhen. It loads the library when you first call it.

## Libraries

Two environment variables, read with `getenv`, name the libraries:

| Variable | Library |
|---|---|
| `WHOWHEN_LIB` | libwhowhen (`libwhowhen.dylib` or `libwhowhen.so`) |
| `MOJOLEARN_CORE_LIB` | the Mojolearn core library, `libmojolearn_core`, which scores the checks |

When a variable is not set, the package looks in `matlab/whowhen/lib/`. You can also pass the
paths per call with `'lib', P` and `'mojolearn', P`.

## Example

Octave has no table type, so the data is a struct of equal-length columns. Field order is column
order. Columns can be numeric, logical, an integer class, or a cellstr for text, where `''` means
missing. MATLAB also accepts a table.

```matlab
n = 8; units = 40;
[t, u] = meshgrid(0:n-1, 1:units);
data = struct('patient', int32(u(:)), 'hour', t(:), ...
              'hr', 60 + u(:) + randn(numel(u), 1), 'map', 80 + t(:) + randn(numel(u), 1), ...
              'sepsis', zeros(numel(u), 1));
rep = whowhen_report(data, 'unit', 'patient', 'time', 'hour', 'event', 'sepsis', ...
                     'repeats', 3, 'n_pairs', 20000);
whowhen_show(rep)
```

Options are `unit`, `time` (`[]` when rows are not ordered in time), `event`, `features` (`[]`,
a cellstr such as `{'hr', 'map'}` or `{'whowhenall'}`, or a struct of named sets such as
`struct('raw', {{'hr'}}, 'filled', {{'hr', 'map'}})`), `horizon`, `repeats` (3), `random`
(false) and `n_pairs` (20000). They mean the same as in the Python package (see the top-level
README).

A time column holding ISO 8601 text such as `'2024-01-02T12:00:00'` or `'2024-01-02 12:00:00'`, or
a MATLAB `datetime`, is read as date-times. It is converted to integer nanoseconds since
1970-01-01 UTC, and naive times are taken as UTC. A horizon for such a column is text with a unit:
`'45s'`, `'90min'`, `'12h'`, `'30D'`, `'2W'`, and also `'ms'`, `'us'` and `'ns'`. Months and years
are refused. The horizon goes to the core as written, and the core reads it.

`rep` is the core's report JSON decoded by `jsondecode`, with every float decoded exactly
(`whowhen_decode`). `rep.text` is the whole printed report, exactly as Python prints it, and
`whowhen_show(rep)` prints it. A check that did not run is listed with its reason under `rep.skipped`. When
the core refuses the input, `whowhen_report` raises an error with the identifier
`whowhen:ValueError`, `whowhen:KeyError` or `whowhen:TypeError`.

### Matching Python bit for bit

- Units are labeled as Python's `str()` writes them. An integer-class unit column (`int32`,
  `int64`, ...) gives `"17"`. A double column gives `"17.0"`, because pandas would hold it as a
  float. Pass integer ids as an integer class.
- Text columns (and MATLAB categorical columns) are sent as codes where equal values share a code
  and missing is NaN. The core renumbers them by first appearance, as `pandas.factorize` does, so
  the coding sent does not change the report.

## Tests

`tests/run_cases.m` replays the shared cases in `../tests/cases` (or `WHOWHEN_CASES`). It requires
each report to equal `expected.json` member by member, with every double equal bit for bit, and
its printed text (`text`) to equal the expected text:

```bash
cd whowhen/matlab/whowhen
WHOWHEN_LIB=/path/to/libwhowhen.dylib MOJOLEARN_CORE_LIB=/path/to/libmojolearn_core.dylib \
  octave --no-gui --eval "build_whowhen; run('tests/run_cases.m')"
```

It prints PASS or FAIL for each case and exits non-zero when any case fails.
