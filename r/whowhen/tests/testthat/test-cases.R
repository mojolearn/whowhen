# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
# Every shared case: the R package's report on the case's table equals the core's report the
# case recorded, member for member and bit for bit (identical() on the doubles' bits, so NaN
# equals NaN and 0 differs from -0), the printed text included; and print() writes exactly that
# text.

test_that("the shared cases give the recorded reports, bit for bit", {
  skip_if(!nzchar(Sys.getenv("WHOWHEN_LIB")) || !nzchar(Sys.getenv("MOJOLEARN_CORE_LIB")),
          "needs WHOWHEN_LIB and MOJOLEARN_CORE_LIB")
  root <- cases_dir()
  skip_if(is.null(root), "tests/cases not found; set WHOWHEN_CASES")
  cases <- sort(list.dirs(root, full.names = TRUE, recursive = FALSE))
  cases <- cases[file.exists(file.path(cases, "expected.json"))]
  expect_gt(length(cases), 0L)
  for (d in cases) {
    name <- basename(d)
    a <- jsonlite::fromJSON(file.path(d, "args.json"), simplifyVector = FALSE)
    df <- read_case_table(file.path(d, "table.csv"),
                          as.character(unlist(a$datetime_columns)))
    got <- do.call(whowhen_report, c(list(df), case_args(a)))
    expect_s3_class(got, "whowhen_report")
    got <- unclass(got)
    attr(got, "datetime") <- NULL
    want <- read_expected(file.path(d, "expected.json"))
    diff <- first_difference(got, want)
    expect_true(is.null(diff), label = sprintf("case %s matches (first difference: %s)", name,
                                               if (is.null(diff)) "none" else diff))
    expect_true(identical(got, want, num.eq = FALSE), label = sprintf("case %s identical", name))
    expect_true(is.character(want$text) && length(want$text) == 1L,
                label = sprintf("case %s records the printed text", name))
    printed <- utils::capture.output(print(structure(got, class = "whowhen_report")))
    expect_identical(paste(printed, collapse = "\n"), want$text,
                     label = sprintf("case %s printed text", name))
  }
})

test_that("inputs are built as the Python adapter builds them", {
  expect_identical(whowhen:::.py_str(c(17, -0, 2.5, 0.1, 1e15)),
                   c("17.0", "-0.0", "2.5", "0.1", "1000000000000000.0"))
  expect_identical(whowhen:::.py_str(c(3L, 10L)), c("3", "10"))
  expect_identical(whowhen:::.py_str(c(TRUE, FALSE)), c("True", "False"))
  u <- whowhen:::.unit_codes(c("b", "a", "é", "B"), "u")
  expect_identical(u$labels, c("B", "a", "b", "é"))
  expect_identical(u$code, c(2L, 1L, 3L, 0L))
  expect_identical(whowhen:::.unit_codes(c(10L, 9L, 10L), "u")$code, c(1L, 0L, 1L))
  expect_error(whowhen:::.unit_codes(c("a", NA), "u"), "missing")
  expect_identical(whowhen:::.f64(1), "f64:3ff0000000000000")
  expect_identical(whowhen:::.f64_value("f64:3fa999999999999a"), 0.05)
  expect_true(is.nan(whowhen:::.f64_value("f64:7ff8000000000000")))
  # POSIXct to nanoseconds by integer arithmetic: 2^31 s + 0.5 s.
  s <- .Call(whowhen:::C_ww_split_posix, 2147483648.5)
  expect_identical(c(s$sec, s$sub), c(2147483648, 5e8))
  # The int64 in the doubles' bits, read back as its two 32-bit words (low, high).
  words <- function(b) readBin(writeBin(b, raw(), endian = "little"), "integer", n = 2L * length(b),
                               size = 4L, endian = "little")
  expect_identical(words(.Call(whowhen:::C_ww_ns_bits, 1, 5)), c(1000000005L, 0L))
  expect_identical(words(.Call(whowhen:::C_ww_ns_bits, 3, 0)), c(-1294967296L, 0L))
  expect_identical(words(.Call(whowhen:::C_ww_ns_bits, NA_real_, NA_real_)), c(0L, NA_integer_))
  t <- whowhen:::.parse_time_text(c("2024-01-02T12:00:00", "2024-01-02", NA, "2024-01-02 12:00:00.25Z"))
  expect_identical(t$sec, c(1704196800, 1704153600, NA, 1704196800))
  expect_identical(t$sub, c(0, 0, NA, 25e7))
  # Text columns coded in order of first appearance, missing -> NaN.
  cv <- whowhen:::.column_values(c("b", NA, "a", "b"))
  expect_identical(cv$values, c(0, NaN, 1, 0))
  expect_false(cv$numeric)
})

test_that("whowhen_cite prints the core's citation", {
  skip_if(!nzchar(Sys.getenv("WHOWHEN_LIB")), "needs WHOWHEN_LIB")
  out <- capture.output(c <- whowhen_cite())
  expect_true(grepl("doi           = {10.48550/arXiv.2611.34493}", c, fixed = TRUE))
  expect_true(grepl("@software{whowhen_software,", c, fixed = TRUE))
  expect_false(grepl("@VERSION@", c, fixed = TRUE))
})
