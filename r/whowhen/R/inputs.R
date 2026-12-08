# Building libwhowhen's inputs from a data frame, as include/whowhen.h describes them and as the
# Python adapter (src/whowhen/_native.py, with src/whowhen/panel.py) builds them, so the numbers
# equal Python's bit for bit.
#
# The Python adapter hands the core the table AFTER Panel has dropped repeated (unit, time) rows
# (keeping the first) and stably sorted the rest by (unit, time), or by unit alone without a time
# column. The core does the same itself, but the codes of a text column are numbered in order of
# first appearance IN THAT SORTED TABLE, so this file sorts and deduplicates first, exactly as
# Panel does, and only then numbers anything.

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

# Equal, with missing equal to missing (pandas drop_duplicates treats NaN/NaT as equal).
.same <- function(a, b) (is.na(a) & is.na(b)) | (!is.na(a) & !is.na(b) & a == b)

# Row order of Panel: drop repeated (unit, time) rows keeping the first, then sort stably by
# (unit, time) (missing times last); by unit alone without a time column. Done as one stable
# sort followed by dropping each row equal to the one before it, which keeps the first
# occurrence of each (unit, time) and is the same result.
.panel_rows <- function(code, tk) {
  if (is.null(tk)) return(order(code, method = "radix"))
  keys <- if (tk$datetime) list(tk$sec, tk$sub) else list(tk$value)
  o <- do.call(order, c(list(code), keys, list(method = "radix", na.last = TRUE)))
  n <- length(o)
  if (n < 2) return(o)
  a <- o[-n]
  b <- o[-1]
  dup <- code[a] == code[b]
  for (k in keys) dup <- dup & .same(k[a], k[b])
  o[c(TRUE, !dup)]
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

# A horizon for a datetime time column, as pandas.Timedelta reads it -> nanoseconds (double).
# Accepts one or more <number><unit> parts ("12h", "1h30min", "1.5D"); units W, D, h, min (or m,
# T), s, ms, us, ns and their long names. Months and years are refused because their length
# varies. LIMITATION: the parts are summed in doubles, which is exact up to 2^53 ns (104 days)
# for any total and beyond that for a single part; pandas sums int64.
.horizon_ns <- function(h, time_name) {
  if (is.numeric(h)) {
    stop(sprintf(paste0("TypeError: time column '%s' is a datetime, so offsets need a unit, for ",
                        "example '6h' or '30D'; got %s"), time_name, .py_str(h)), call. = FALSE)
  }
  s <- gsub("[[:space:]]+", "", h)
  if (grepl("[0-9](M|Y|y|months?|years?)($|[0-9])", s) || grepl("^(M|Y|y)$", s)) {
    stop(sprintf(paste0("ValueError: horizon '%s': months and years are refused because their ",
                        "length varies; give days or weeks, for example '30D'"), h), call. = FALSE)
  }
  units <- c(weeks = 604800e9, week = 604800e9, W = 604800e9, w = 604800e9,
             days = 86400e9, day = 86400e9, D = 86400e9, d = 86400e9,
             hours = 3600e9, hour = 3600e9, hrs = 3600e9, hr = 3600e9, h = 3600e9, H = 3600e9,
             minutes = 60e9, minute = 60e9, mins = 60e9, min = 60e9, T = 60e9,
             milliseconds = 1e6, millisecond = 1e6, millis = 1e6, milli = 1e6, ms = 1e6, L = 1e6,
             microseconds = 1e3, microsecond = 1e3, micros = 1e3, micro = 1e3, us = 1e3, U = 1e3,
             nanoseconds = 1, nanosecond = 1, nanos = 1, nano = 1, ns = 1, N = 1,
             seconds = 1e9, second = 1e9, secs = 1e9, sec = 1e9, s = 1e9, S = 1e9,
             m = 60e9)
  # Longest unit names first so "min" is not read as "m" followed by "in".
  alt <- paste(names(units)[order(-nchar(names(units)))], collapse = "|")
  sign <- 1
  if (startsWith(s, "-")) { sign <- -1; s <- substring(s, 2) }
  else if (startsWith(s, "+")) s <- substring(s, 2)
  total <- 0
  n_parts <- 0
  re <- paste0("^([0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(", alt, ")")
  while (nchar(s) > 0) {
    m <- regmatches(s, regexec(re, s, perl = TRUE))[[1]]
    if (length(m) == 0) {
      stop(sprintf(paste0("ValueError: horizon '%s' is not a duration; write a number and a ",
                          "unit, for example '45s', '90min', '12h', '30D' or '2W'"), h),
           call. = FALSE)
    }
    num <- m[2]
    mult <- units[[m[3]]]
    if (grepl(".", num, fixed = TRUE)) {
      whole <- sub("\\..*$", "", num)
      fr <- sub("^[^.]*\\.", "", num)
      wv <- if (whole == "") 0 else as.numeric(whole)
      fv <- if (fr == "") 0 else round(.strtod(paste0("0.", fr)) * mult)
      total <- total + wv * mult + fv
    } else {
      total <- total + as.numeric(num) * mult
    }
    n_parts <- n_parts + 1
    s <- substring(s, nchar(m[1]) + 1)
  }
  if (n_parts == 0) {
    stop(sprintf("ValueError: horizon '%s' is not a duration", h), call. = FALSE)
  }
  sign * total
}

# Text -> double with the C library's correctly rounded strtod; text that is not a whole number
# literal -> NA.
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
