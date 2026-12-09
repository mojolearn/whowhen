# Changelog

## (unreleased)

- The checks run in a compiled core, libwhowhen (written in Mojo, with a C interface), on macOS on Apple silicon and on Linux x86-64 and arm64. It scores through mojolearn's core library. The report is the same, bit for bit, as the Python checks with the same classifier: the core follows numpy's random generator, sums, percentiles and stable sorting, scikit-learn's AUC and pandas' rounding of time gaps. `tests/native` checks this.
- The Python checks stay, unchanged, for Windows, Intel Macs and any custom classifier. `WHOWHEN_ENGINE=python` selects them.
- R, Julia, MATLAB/Octave and C++ packages (`r/`, `julia/`, `matlab/`, `cpp/`) call the same core and give the same report. Each replays the shared cases in `tests/cases`.
- mojolearn is now the classifier on Linux arm64 as well.
- `whowhen --cite` (also `python -m whowhen --cite`) prints BibTeX for the paper (arXiv:2611.34493) and a software entry with the installed version and where to find that release's Version DOI. The text is built in the core and comes out through the C entry `whowhen_citation`, so every language prints the same: `whowhen.cite()`, R `whowhen_cite()`, Julia `Whowhen.cite()`, MATLAB/Octave `whowhen_cite`, C++ `whowhen::cite()`. A finished report and a passing `whowhen demo` end with a reminder line on stderr.

## 0.3.1

- Internal modules, classes and functions renamed to the standard terms: `pair_tests` (was `audit`), `validation` with `record_wise_validation` (was `overlap` with `overlap_check`), `time_only` with `time_only_baseline` (was `clock` with `clock_baseline`), `importance` with `column_importance` (was `columns` with `rank_columns`). `ww.report` and its results are unchanged.

## 0.3.0

- Re-identification controls are matched on everything the table records about a unit other than who it is: the same time (as before), the same event status, and the same value in every group column (a column with one value per unit and on average at least 10 units per value, such as site, batch or scanner, found automatically). A site, batch or calendar effect shared by a unit's rows no longer passes for identity, and the report lists what controls were matched on. This replaces nearest-neighbour controls, which matched on column averages and so also removed each unit's own level; `reidentification_nearest_neighbour` is gone.
- Units with an event are kept in the re-identification test, matched to controls that also had the event. They were left out before, which with a per-unit label dropped most units. The time-order test and its placebo still leave them out.
- A same-unit pair whose unit has no matching control is now left out with it; it was kept before, which tilted the classes toward same-unit pairs when controls were scarce.
- `repeats` defaults to 3 instead of 4: each run holds out a quarter of the units instead of a fifth, and every report does a quarter fewer model fits.
- The checks now use standard names. Scripts that read the JSON, call `headline()` or use `--fail-if` need the new names:

| Before | Now |
|---|---|
| identity audit, `identity` | re-identification test, `reidentification` |
| timing audit, `timing` | time-order test, `time_order` |
| `impostors` column (`random`, `nearest`) | removed: one row per feature set, against matched controls |
| `identity_nearest` | removed |
| timing placebo | placebo test, `placebo` |
| report part `audit` | `pair_tests` |
| `gaps` | `by_gap` (its `audit` column is now `test`) |
| `columns` (`alone`, `drop`, `all`) | `importance` (`single_column_auc`, `drop_column_importance`, `all_columns_auc`) |
| overlap check, `overlap`, `overlap_gap` | record-wise vs subject-wise validation, `record_wise`, `record_wise_gap` |
| `auc_overlap`, `auc_disjoint` | `auc_record_wise`, `auc_subject_wise` |
| chronological control, `chronological`, `chronological_gap` | within-unit temporal split, `temporal_split`, `temporal_split_gap` |
| time-cut split, `time_cut`, `time_cut_gap` | out-of-time validation, `out_of_time`, `out_of_time_gap` |
| clock baseline, `clock`, `clock_gain` | time-only baseline, `time_only`, `time_only_gain` (inputs `time`, `features + time`) |

- Column importance (single-column AUC and drop-column importance) runs only when `features` names columns. Left out, every check runs on every numeric column without it. `features=["whowhenall"]` checks and ranks every numeric column; a list checks and ranks those columns. On the command line, `--features whowhenall` or `--features COLUMN ...`. Column importance costs two model fits per column for each test and repeat, so on a table with hundreds of columns it took far longer than every other check together.

## 0.2.1

- `time` can be left out, for tables whose rows are not ordered in time: `ww.report(df, unit="patient_id")` or `whowhen TABLE --unit patient_id`. The identity audit and its per-column ranking run on pairs that are not matched on time, and the overlap check runs when an event column is given. The timing audit, its placebo, the audits by gap, the chronological control, the time-cut split and the clock baseline are listed as not run. Calls that give `time` are unchanged.

## 0.2.0

- Run `whowhen TABLE --unit ... --time ...` directly. This replaces the `whowhen report ...` command. `whowhen demo` and the Python interface are unchanged.

Results change for calls that use `horizon` or named feature sets.

- With `horizon`, a row of a unit with no event is used only if the unit was still observed one horizon later. Such rows were all counted as negative before. The report says how many rows are left out.
- With `horizon`, the chronological and time-cut splits train only on rows whose horizon has passed by the cut, so no label is used before it could have been known.
- With named feature sets, the overlap check, chronological control, time-cut split and clock baseline run once per set. They ran once on all the columns together before. In the report and its JSON these four results are keyed by the set's name (`all` when no names were given).
- For scripts, `overlap_gap`, `chronological_gap` and `time_cut_gap` are the highest across sets and `clock_gain` is the lowest.
- The README no longer says the overlap check tests whether your model uses a signal. It measures what unit overlap is worth to whowhen's classifier.

## 0.1.2

- The report records the whowhen version and DOI, and the classifier's DOI beside its version.

## 0.1.1

Same code as 0.1.0. Adds the DOI to the README and the citation file.

## 0.1.0

First release.

- `report(df, unit, time, event)`: every check the table supports, in one call.
- Identity and timing audits, with random and nearest-unit impostors.
- Timing placebo: the timing audit with the later row taken from a different unit.
- Both audits by short and long gap between the two rows.
- Per-column ranking.
- Overlap check, chronological control, time-cut split and clock baseline for tables with an event column, as row labels or as a forecast (`horizon`).
- `repeats=N` runs every check N times on fixed groups of units; `random=True` draws them instead.
- mojolearn as the classifier, CatBoost where mojolearn has no wheel.
- `--fail-if "NAME > NUMBER"` on the command line, for scripts.
- Synthetic demo and command line (`whowhen report`, `whowhen demo`).
