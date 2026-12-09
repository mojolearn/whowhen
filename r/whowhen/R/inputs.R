# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
# Building libwhowhen's inputs from a data frame, as include/whowhen.h describes them and as the
# Python adapter (src/whowhen/_native.py) builds them, so the numbers equal Python's bit for bit.
#
# The rows go to the core in the table's own order: the core drops repeated (unit, time) rows
# (keeping the first) and sorts by (unit, time) itself, and it renumbers every text column by
# first appearance within each check, so any coding where equal values get equal codes and
# missing is NaN gives the same report. Unit codes are still numbered in sorted order of the unit
# values, with labels written as Python's str().

# Python's str() of a unit value. Integers in decimal, text as it is, logicals as True/False,
# doubles as Python's repr: a whole double below 1e16 in magnitude with ".0" ("17.0"); any other
# finite double with the fewest significant digits that read back to the same double, which is
# Python's repr while it writes no exponent. LIMITATION: Python writes an exponent for magnitudes
# of 1e16 and above or below 1e-4 ("1e+16", "1.5e-05"); R's format() does not write those the same
# way, so such unit values give labels that differ from Python's, and the fixed unit groups (which
# hash the label text) can differ. Use integer or text unit identifiers.
.py_str <- function(x) {
  if (is.logical(x)) return(ifelse(x, "True", "False"))
  if (is.integer(x)) return(as.character(x))
  if (is.character(x)) return(enc2utf8(x))
  vapply(x, .py_str_double, "")
}

.py_str_double <- function(v) {
  if (is.nan(v)) return("nan")
  if (is.infinite(v)) return(if (v > 0) "inf" else "-inf")
  a <- abs(v)
  if (v == trunc(v) && a < 1e16) return(sprintf("%.1f", v))
  if (a >= 1e-4 && a < 1e16) {
    for (d in 1:17) {
      s <- sprintf("%.*g", d, v)
      if (as.numeric(s) == v && !grepl("e", s, fixed = TRUE)) return(s)
    }
  }
  format(v, digits = 17)
}

.not_in_table <- function(col) {
  stop(sprintf("KeyError: column '%s' is not in the table", col), call. = FALSE)
}

# Unit codes 0 .. n_labels-1 in sorted order of the unit values, and the labels.
.unit_codes <- function(x, name) {
  if (anyNA(x)) {
    stop(sprintf("ValueError: unit column '%s' has missing values; every row needs a unit", name),
         call. = FALSE)
  }
  if (is.factor(x)) x <- as.character(x)
  if (is.object(x)) {
    stop(sprintf(paste0("TypeError: unit column '%s' must hold numbers, text, logicals or a ",
                        "factor, not %s"), name, class(x)[1]), call. = FALSE)
  }
  if (is.character(x)) {
    x <- enc2utf8(x)
    # radix sort orders text by its bytes (C locale): UTF-8 byte order, as Python sorts str.
    lev <- sort(unique(x), method = "radix")
  } else if (is.logical(x) || is.integer(x) || is.double(x)) {
    lev <- sort(unique(x), method = "radix")
  } else {
    stop(sprintf("TypeError: unit column '%s' has unsupported type %s", name, typeof(x)),
         call. = FALSE)
  }
  list(code = match(x, lev) - 1L, labels = .py_str(lev))
}

# ISO 8601 text -> list(sec, sub): whole seconds since 1970-01-01 UTC and nanoseconds, exactly.
# Accepts "YYYY-MM-DD", "YYYY-MM-DD HH:MM", "YYYY-MM-DDTHH:MM:SS" and fractional seconds to the
# nanosecond, with an optional trailing "Z". The text is read as UTC (pandas reads text without an
# offset as naive and whowhen counts its nanoseconds as UTC). Missing text stays missing.
.parse_time_text <- function(x, name = "time") {
  x <- trimws(as.character(x))
  na <- is.na(x) | x == ""
  re <- paste0("^([0-9]{4}-[0-9]{2}-[0-9]{2})(?:[T ]([0-9]{2}):([0-9]{2})",
               "(?::([0-9]{2})(?:\\.([0-9]{1,9}))?)?)?Z?$")
  ok <- grepl(re, x, perl = TRUE)
  bad <- which(!na & !ok)
  if (length(bad)) {
    stop(sprintf(paste0("ValueError: time column '%s' has text that is not an ISO 8601 UTC time ",
                        "(row %d: '%s'); write 'YYYY-MM-DD', 'YYYY-MM-DD HH:MM:SS' or ",
                        "'YYYY-MM-DDTHH:MM:SS[.fff]', or pass a POSIXct column"),
                 name, bad[1], x[bad[1]]), call. = FALSE)
  }
  part <- function(i) {
    p <- sub(re, sprintf("\\%d", i), x, perl = TRUE)
    p[na] <- NA
    p
  }
  date <- as.Date(part(1), format = "%Y-%m-%d")
  badd <- which(!na & (is.na(date) | format(date, "%Y-%m-%d") != part(1)))
  if (length(badd)) {
    stop(sprintf("ValueError: time column '%s' has an invalid date at row %d: '%s'",
                 name, badd[1], x[badd[1]]), call. = FALSE)
  }
  num <- function(p) ifelse(is.na(p) | p == "", 0, as.numeric(p))
  hh <- num(part(2)); mm <- num(part(3)); ss <- num(part(4))
  if (any(!na & (hh > 23 | mm > 59 | ss > 60))) {
    stop(sprintf("ValueError: time column '%s' has an invalid clock time", name), call. = FALSE)
  }
  frac <- part(5)
  frac[is.na(frac)] <- ""
  sub_ns <- as.numeric(substr(paste0(frac, "000000000"), 1L, 9L))
  sec <- as.numeric(date) * 86400 + hh * 3600 + mm * 60 + ss
  sec[na] <- NA_real_
  sub_ns[na] <- NA_real_
  list(sec = sec, sub = sub_ns)
}

# The time column -> list(datetime, sec, sub) for datetimes (exact split), or list(datetime,
# value) for numbers.
.time_keys <- function(t, name) {
  if (inherits(t, "POSIXct")) {
    s <- .Call(C_ww_split_posix, as.double(unclass(t)))
    return(list(datetime = TRUE, sec = s$sec, sub = s$sub))
  }
  if (inherits(t, "Date")) {
    d <- as.double(unclass(t))
    if (any(is.finite(d) & d != trunc(d))) {
      s <- .Call(C_ww_split_posix, d * 86400)
      return(list(datetime = TRUE, sec = s$sec, sub = s$sub))
    }
    sec <- d * 86400
    sec[!is.finite(sec)] <- NA_real_
    return(list(datetime = TRUE, sec = sec, sub = ifelse(is.na(sec), NA_real_, 0)))
  }
  if (is.factor(t)) t <- as.character(t)
  if (is.character(t)) {
    s <- .parse_time_text(t, name)
    return(list(datetime = TRUE, sec = s$sec, sub = s$sub))
  }
  if (is.object(t)) {
    stop(sprintf(paste0("TypeError: time column '%s' must be numbers, Date, POSIXct or ISO 8601 ",
                        "text, not %s"), name, class(t)[1]), call. = FALSE)
  }
  if (is.numeric(t) || is.logical(t)) {
    v <- as.double(t)
    v[is.na(v)] <- NaN
    return(list(datetime = FALSE, value = v))
  }
  stop(sprintf("TypeError: time column '%s' has unsupported type %s", name, typeof(t)),
       call. = FALSE)
}

# One table column -> list(values = double, numeric = logical), as _columns_of() in Python:
# numbers and logicals as their values (NA -> NaN), anything else as codes 0, 1, ... in order of
# first appearance (equal values, equal codes; missing -> NaN), as pandas.factorize.
.column_values <- function(x) {
  if ((is.numeric(x) || is.logical(x)) && !is.object(x)) {
    v <- as.double(x)
    v[is.na(v)] <- NaN
    return(list(values = v, numeric = TRUE))
  }
  if (is.factor(x)) x <- as.character(x)
  if (is.character(x)) x <- enc2utf8(x)
  if (is.list(x)) {
    stop("TypeError: list columns are not supported", call. = FALSE)
  }
  miss <- is.na(x)
  u <- unique(x[!miss])
  v <- as.double(match(x, u) - 1L)
  v[miss] <- NaN
  list(values = v, numeric = FALSE)
}

# Text -> double with the C library's correctly rounded strtod; text that is not a whole number
# literal -> NA. The tests read the shared cases' tables with it, as pandas.read_csv does.
.strtod <- function(x) .Call(C_ww_strtod, enc2native(as.character(x)))

# A double as the core writes floats: "f64:" and the 16 hex digits of its IEEE bits, big-endian.
.f64 <- function(x) {
  paste0("f64:", paste(as.character(writeBin(as.double(x), raw(), endian = "big")),
                       collapse = ""))
}

.features_json <- function(features) {
  if (is.null(features)) return(NULL)
  if (is.list(features)) {
    if (is.null(names(features)) || any(names(features) == "")) {
      stop("TypeError: features as a list must be named sets of columns, for example ",
           "list(raw = c(\"hr\"), filled = c(\"hr_ffill\"))", call. = FALSE)
    }
    # I() keeps a one-column set a JSON array under auto_unbox.
    return(lapply(features, function(v) I(enc2utf8(as.character(v)))))
  }
  if (is.character(features) || is.factor(features)) {
    return(I(enc2utf8(as.character(features))))
  }
  stop("TypeError: features must be NULL, a character vector or a named list of character ",
       "vectors", call. = FALSE)
}
