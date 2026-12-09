/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 Andrew Hendel
 *
 * whowhen.h -- the whowhen core (libwhowhen) as a plain C library.
 *
 * whowhen checks a table of repeated observations per unit for two signals a model can exploit
 * without predicting anything: can a row be matched to its unit (re-identification), and can two
 * rows of one unit be put in time order. Every language package (Python, R, Julia, MATLAB/Octave)
 * calls this one library, so every language gets the same numbers, bit for bit.
 *
 * The library scores with mojolearn's GradientBoosting through the Mojolearn core library
 * (libmojolearn_core), which the request names by path.
 *
 * ------------------------------------------------------------------------------------------------
 * THE TABLE: one row per observation, n_rows rows, handed over as plain columns.
 *
 *   unit           int64[n_rows]: the unit of each row as a code 0 .. n_labels-1. Codes are numbered
 *                  in SORTED order of the unit values (sorting rows by code is sorting them by unit:
 *                  numbers by value, text by its UTF-8 bytes).
 *   labels         the n_labels unit labels as UTF-8, concatenated; label_offsets (int64[n_labels+1])
 *                  gives where each starts. Label k is the text of unit code k, written as Python's
 *                  str() writes the value: an integer in decimal ("17"), text as it is ("p017"), a
 *                  float with its decimals ("17.0"). The fixed unit groups hash this text, so it
 *                  must be the same in every language.
 *   time           0 for a table whose rows are not ordered in time. Otherwise float64[n_rows] of the
 *                  time column's values, or, when the request says "datetime": true, int64[n_rows] of
 *                  nanoseconds since 1970-01-01 UTC.
 *   event          0, or float64[n_rows]: nonzero where the event happens (NaN counts as 0).
 *   columns        n_columns addresses of float64[n_rows] columns: every column of the table except
 *                  unit, time and event, in the table's order. A numeric (or logical, as 0/1) column
 *                  as its values; any other column (text, categories) as codes where equal values
 *                  have equal codes and a missing value is NaN.
 *
 * Rows need not be sorted or unique: the core drops repeated (unit, time) rows, keeping the first,
 * and sorts by (unit, time) itself.
 *
 * THE REQUEST: UTF-8 JSON, request_len bytes:
 *   {
 *     "mojolearn":   "/path/to/libmojolearn_core.so",   required
 *     "unit_name":   "patient_id",                       the unit column's name (messages only)
 *     "time_name":   "hour" | null,
 *     "event_name":  "sepsis" | null,
 *     "datetime":    false,                              true: time holds int64 nanoseconds
 *     "columns":     [{"name": "hr", "numeric": true}, ...],   one per entry of columns, same order
 *     "features":    null | ["whowhenall"] | ["hr", "map"] | {"raw": ["hr"], "filled": ["hr_ffill"]},
 *     "horizon":     null | "12h" | number,              as the user wrote it. For a datetime column a
 *                                                        duration ("45s", "90min", "12h", "30D", "2W",
 *                                                        "1.5h", "1h30min", "500ms", "2 hours"), read to
 *                                                        exact nanoseconds; months and years are refused.
 *                                                        For a numeric column a number (or its text).
 *     "horizon_value": number,                           optional: the horizon already read, in the time
 *                                                        column's scale (the Python package sends pandas'
 *                                                        reading); the core then uses it as it is
 *     "horizon_text": "12h",                             optional: how to show it; by default what was given
 *     "repeats":     3,
 *     "random":      false,
 *     "seed":        0,                                  with random true, the caller draws a seed
 *                                                        and passes it; it is recorded in the report
 *     "n_pairs":     20000
 *   }
 *   A number may be written as JSON text or, exactly, as the string "f64:" followed by the 16 hex
 *   digits of its IEEE-754 bits (big-endian), as the core writes its own floats.
 *
 * THE RESULT: whowhen_report allocates the result text and sets *out_ptr and *out_len (bytes, NUL
 *   not counted). Free it with whowhen_free. The return value is 0 when the text is the report JSON,
 *   1 when it is a refusal ("ValueError: ...", "KeyError: ...", "TypeError: ..." or other words).
 *
 *   The report JSON: {"scorer": {...}, "info": {...}, "skipped": {"<part>": "<why>"}, "text": "<the whole
 *   report as it prints, exactly as the Python package prints it>", and one member per part that ran: "pair_tests", "by_gap", "importance", "record_wise", "temporal_split",
 *   "out_of_time", "time_only"}. Every float in it is a string "f64:<16 hex digits>": decode it to
 *   the exact double (JSON text cannot carry every double exactly, nor NaN). Offsets ("info.offset",
 *   "by_gap[].gap_lo/gap_hi") are in the time column's scale, nanoseconds for a datetime column.
 *   The members follow whowhen's Python Report.to_dict().
 *
 * THREADS: whowhen_report may be called from any thread; each call is independent.
 */
#ifndef WHOWHEN_H
#define WHOWHEN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WHOWHEN_ABI_VERSION 1

/* The ABI version this library implements (WHOWHEN_ABI_VERSION). */
int64_t whowhen_abi_version(void);

/* Run every check the table supports (see above). */
int64_t whowhen_report(const char *request, int64_t request_len, int64_t n_rows,
                       const int64_t *unit, const char *labels, const int64_t *label_offsets,
                       int64_t n_labels, const void *time, const double *event,
                       const double *const *columns, int64_t n_columns,
                       char **out_ptr, int64_t *out_len);

/* The citation text of this library: the paper's BibTeX entry (arXiv), then a software entry with
 * this library's version and where that release's Version DOI is found on Zenodo. Sets *out_ptr
 * to a NUL-ended UTF-8 text of *out_len bytes (free it with whowhen_free) and returns 0. Every
 * language package prints this text as it is. Added in 0.3.1 without an ABI change: look it up by
 * name, and treat its absence as a library built before it. */
int64_t whowhen_citation(char **out_ptr, int64_t *out_len);

/* Free a text whowhen_report or whowhen_citation returned. */
int64_t whowhen_free(char *ptr);

#ifdef __cplusplus
}
#endif

#endif /* WHOWHEN_H */
