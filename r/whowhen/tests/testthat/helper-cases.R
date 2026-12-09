# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
# Reading the shared cases (tests/cases/<name>/{table.csv,args.json,expected.json} in the whowhen
# repo) the way tests/cases/make_cases.py read them back with pandas.

# The cases directory: WHOWHEN_CASES, or tests/cases found walking up from here (the package
# lives at r/whowhen in the repo, so from r/whowhen/tests/testthat it is four levels up).
cases_dir <- function() {
  env <- Sys.getenv("WHOWHEN_CASES")
  if (nzchar(env)) return(normalizePath(env, mustWork = TRUE))
  d <- normalizePath(getwd(), mustWork = TRUE)
  for (i in 1:8) {
    p <- file.path(d, "tests", "cases")
    if (file.exists(file.path(p, "make_cases.py"))) return(p)
    up <- dirname(d)
    if (up == d) break
    d <- up
  }
  NULL
}

# The strings pandas.read_csv reads as missing by default.
PANDAS_NA <- c("", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND",
               "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null")

# table.csv as pandas.read_csv reads it: a column of whole numbers without missing values is
# integer (int64); any other column of numbers is double, parsed with the C library's correctly
# rounded strtod; True/False is logical; anything else is text. The columns named in
# datetime_columns are parsed as ISO 8601 UTC into POSIXct (pandas.to_datetime).
read_case_table <- function(path, datetime_columns = character()) {
  raw <- utils::read.csv(path, colClasses = "character", na.strings = character(),
                         check.names = FALSE, stringsAsFactors = FALSE, encoding = "UTF-8")
  for (c in names(raw)) {
    x <- raw[[c]]
    na <- x %in% PANDAS_NA
    x[na] <- NA
    if (c %in% datetime_columns) {
      s <- whowhen:::.parse_time_text(x, c)
      # Whole seconds in the cases, so the POSIXct double is exact.
      raw[[c]] <- as.POSIXct(s$sec + s$sub / 1e9, origin = "1970-01-01", tz = "UTC")
      next
    }
    v <- x[!na]
    if (length(v) && all(v %in% c("True", "False", "TRUE", "FALSE", "true", "false"))) {
      raw[[c]] <- ifelse(na, NA, x %in% c("True", "TRUE", "true"))
    } else if (length(v) && all(grepl("^[+-]?[0-9]+$", v)) && !any(na) &&
               all(abs(as.numeric(v)) <= .Machine$integer.max)) {
      raw[[c]] <- as.integer(x)
    } else if (length(v) && !anyNA(whowhen:::.strtod(v))) {
      raw[[c]] <- whowhen:::.strtod(x)
    } else {
      raw[[c]] <- x
    }
  }
  raw
}

# A report as decoded data: the core's JSON with every "f64:" string as its exact double.
read_expected <- function(path) {
  text <- paste(readLines(path, encoding = "UTF-8", warn = FALSE), collapse = "\n")
  whowhen:::.decode(jsonlite::fromJSON(text, simplifyVector = FALSE))
}

# The call recorded in args.json, as R arguments.
case_args <- function(a) {
  f <- a$features
  if (!is.null(f)) {
    f <- if (!is.null(names(f))) lapply(f, function(v) as.character(unlist(v)))
         else as.character(unlist(f))
  }
  list(unit = a$unit, time = a$time, event = a$event, features = f, horizon = a$horizon,
       repeats = as.integer(a$repeats), random = isTRUE(a$random),
       n_pairs = as.integer(a$n_pairs))
}

# Where two decoded reports first differ (for the failure message).
first_difference <- function(a, b, path = "") {
  if (is.list(a) && is.list(b)) {
    if (!identical(names(a), names(b))) {
      return(sprintf("%s: names %s vs %s", path, paste(names(a), collapse = ","),
                     paste(names(b), collapse = ",")))
    }
    if (length(a) != length(b)) return(sprintf("%s: length %d vs %d", path, length(a), length(b)))
    for (i in seq_along(a)) {
      key <- if (is.null(names(a))) sprintf("[%d]", i) else paste0("/", names(a)[i])
      d <- first_difference(a[[i]], b[[i]], paste0(path, key))
      if (!is.null(d)) return(d)
    }
    return(NULL)
  }
  if (identical(a, b, num.eq = FALSE)) return(NULL)
  sprintf("%s: %s vs %s", path, paste(format(a, digits = 17), collapse = " "),
          paste(format(b, digits = 17), collapse = " "))
}
