# whowhen for R

A thin R front end over the compiled whowhen core (`libwhowhen`, a C library). It checks a table
of repeated observations per unit for two signals a model can exploit without predicting
anything: can a row be matched to its unit (re-identification), and can two rows of one unit be
put in time order. R gets the same numbers as the Python package, bit for bit, because both call
the same library. See the repository's main README for what each check means.

## Install

```
R CMD INSTALL r/whowhen
```

The package builds without `libwhowhen`: it opens the library at run time. It needs `jsonlite`,
and runs on macOS and Linux.

## The two libraries

| Variable | What it names |
|---|---|
| `WHOWHEN_LIB` | `libwhowhen` (`build/libwhowhen.dylib` on macOS, `.so` on Linux) |
| `MOJOLEARN_CORE_LIB` | the Mojolearn core library `libmojolearn_core`, which scores every check |

Both can also be passed to `whowhen_report()` as `lib =` and `mojolearn =`.

## Example

```r
library(whowhen)
Sys.setenv(WHOWHEN_LIB = "/path/to/libwhowhen.dylib",
           MOJOLEARN_CORE_LIB = "/path/to/libmojolearn_core.dylib")

set.seed(1)
df <- expand.grid(unit = 1:200, time = 0:7)
df$unit_level <- df$unit / 200 + rnorm(nrow(df), 0, 0.01)
df$clock <- df$time / 8

r <- whowhen_report(df, unit = "unit", time = "time", repeats = 1L, n_pairs = 1000L)
print(r)
r$pair_tests$reidentification[[1]]$auc
```

`whowhen_report(df, unit, time = NULL, event = NULL, features = NULL, horizon = NULL,
repeats = 3L, random = FALSE, n_pairs = 20000L)` takes the same settings as the Python
`whowhen.report`. `features` is a character vector, `"whowhenall"`, or a named list of character
vectors. The time column may be numbers, `Date`, `POSIXct`, or ISO 8601 UTC text; for a datetime
column `horizon` is a string such as `"45s"`, `"90min"`, `"12h"`, `"30D"` or `"2W"`. The package
hands the horizon to the core as written (a number exactly, as its IEEE bits); the core reads it
as `pandas.Timedelta` does and refuses months and years (their length varies) and a bare number
for a datetime column.

The rows go to the core in the table's order: the core drops repeated (unit, time) rows, keeping
the first, and sorts by (unit, time) itself.

The result is the core's report as a list of class `"whowhen_report"` (members `scorer`, `info`,
`skipped`, `text`, and one per part that ran), every float the exact double the core computed.
Offsets are in the time column's scale, nanoseconds for a datetime column. `text` is the whole
printed report, exactly as Python prints it, and `print()` writes it.

Unit labels are written as Python's `str()` writes them. A double unit value of magnitude 1e16 or
more, or below 1e-4, is written differently from Python and can change the fixed unit groups:
use integer or text unit identifiers.

## Tests

The tests replay the shared cases in the repository's `tests/cases` (or `WHOWHEN_CASES`) and
compare the report to the recorded one bit for bit, the printed text included, and check that
`print()` writes exactly the recorded text. They are skipped unless both variables are set.

```
WHOWHEN_LIB=... MOJOLEARN_CORE_LIB=... Rscript -e 'testthat::test_dir("r/whowhen/tests/testthat", package = "whowhen", load_package = "installed")'
```
