# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
#' Check a table of repeated observations per unit for re-identification and time-order signals
#'
#' Runs every check the table supports in the compiled whowhen core (libwhowhen), which scores
#' with mojolearn's GradientBoosting (libmojolearn_core). R gets the same numbers as the Python
#' package, bit for bit.
#'
#' @param df a data frame, one row per observation.
#' @param unit the name of the column naming the unit (patient, machine, loan, vessel).
#' @param time optional name of the column giving when the row was observed: numbers, Date,
#'   POSIXct, or ISO 8601 UTC text. Leave it out if the rows are not ordered in time.
#' @param event optional name of a column that is nonzero where the event happens.
#' @param features NULL (every numeric column, no column importance); "whowhenall" (every
#'   numeric column, each ranked by column importance); a character vector of columns; or a named
#'   list of character vectors, each set checked side by side.
#' @param horizon optional: how far ahead the event is predicted, in the time column's scale (a
#'   number), or for a datetime time column a string with a unit: "45s", "90min", "12h", "30D",
#'   "2W" (also "ms", "us", "ns"). The core reads it as pandas.Timedelta does and refuses months
#'   and years (their length varies) and a bare number for a datetime column.
#' @param repeats how many times every check is run.
#' @param random draw held-out units at random instead of the fixed groups; the seed drawn (with
#'   R's random number generator) is recorded in the report.
#' @param n_pairs the most row pairs each run uses.
#' @param lib path of libwhowhen; default the environment variable WHOWHEN_LIB.
#' @param mojolearn path of libmojolearn_core; default the environment variable
#'   MOJOLEARN_CORE_LIB.
#' @return the report as a list of class "whowhen_report", with the members of the core's report
#'   JSON (scorer, info, skipped, text, and one member per part that ran: pair_tests, by_gap,
#'   importance, record_wise, temporal_split, out_of_time, time_only). text is the whole printed
#'   report, exactly as Python prints it; print() writes it. Every float is the exact
#'   double the core computed. Offsets (info$offset, by_gap gap_lo/gap_hi) are in the time
#'   column's scale, nanoseconds for a datetime time column.
#' @export
whowhen_report <- function(df, unit, time = NULL, event = NULL, features = NULL, horizon = NULL,
                           repeats = 3L, random = FALSE, n_pairs = 20000L,
                           lib = Sys.getenv("WHOWHEN_LIB"),
                           mojolearn = Sys.getenv("MOJOLEARN_CORE_LIB")) {
  lib <- .library_path(lib, "libwhowhen", "WHOWHEN_LIB")
  mojolearn <- .library_path(mojolearn, "libmojolearn_core", "MOJOLEARN_CORE_LIB")
  if (!is.data.frame(df)) stop("TypeError: df must be a data frame", call. = FALSE)
  .one_name <- function(x, what, optional) {
    if (optional && is.null(x)) return(NULL)
    if (!is.character(x) || length(x) != 1L || is.na(x)) {
      stop(sprintf("TypeError: %s must be one column name", what), call. = FALSE)
    }
    enc2utf8(x)
  }
  unit <- .one_name(unit, "unit", FALSE)
  time <- .one_name(time, "time", TRUE)
  event <- .one_name(event, "event", TRUE)
  cols <- enc2utf8(names(df))
  for (c in c(unit, time, event)) if (!(c %in% cols)) .not_in_table(c)
  .count <- function(x, what, lo) {
    if (!is.numeric(x) || length(x) != 1L || is.na(x) || x != trunc(x) || x < lo) {
      stop(sprintf("ValueError: %s must be a whole number of at least %d", what, lo),
           call. = FALSE)
    }
    as.integer(x)
  }
  repeats <- .count(repeats, "repeats", 1L)
  n_pairs <- .count(n_pairs, "n_pairs", 1L)
  if (!is.logical(random) || length(random) != 1L || is.na(random)) {
    stop("TypeError: random must be TRUE or FALSE", call. = FALSE)
  }
  if (nrow(df) == 0L) stop("ValueError: the table has no rows", call. = FALSE)

  # Unit codes in sorted order of the unit values. The rows stay in the table's order: the core
  # drops repeated (unit, time) rows and sorts by (unit, time) itself.
  uc <- .unit_codes(df[[unit]], unit)
  tk <- if (is.null(time)) NULL else .time_keys(df[[time]], time)
  datetime <- !is.null(tk) && tk$datetime

  t_arr <- NULL
  if (!is.null(tk)) {
    t_arr <- if (datetime) .Call(C_ww_ns_bits, tk$sec, tk$sub) else tk$value
  }
  e_arr <- NULL
  if (!is.null(event)) {
    e <- df[[event]]
    if (!((is.numeric(e) || is.logical(e)) && !is.object(e))) {
      stop(sprintf("TypeError: event column '%s' must be numbers or logicals", event),
           call. = FALSE)
    }
    e_arr <- as.double(e)
    e_arr[is.na(e_arr)] <- NaN
  }
  keep <- which(!(cols %in% c(unit, time, event)))
  columns <- vector("list", length(keep))
  meta <- vector("list", length(keep))
  for (j in seq_along(keep)) {
    cv <- .column_values(df[[keep[j]]])
    columns[[j]] <- cv$values
    meta[[j]] <- list(name = cols[keep[j]], numeric = cv$numeric)
  }

  # The horizon as the user wrote it; the core reads it (durations as pandas.Timedelta does) and
  # shows it in the report. Text goes as the JSON string itself ("12h"); a number exactly, as
  # "f64:" and its IEEE bits (JSON number text is not read exactly).
  horizon_json <- NULL
  if (!is.null(horizon)) {
    if (length(horizon) != 1L || is.na(horizon)) {
      stop("TypeError: horizon must be one number or one duration string", call. = FALSE)
    }
    if (is.null(time)) {
      stop("ValueError: an offset or a horizon needs a time column", call. = FALSE)
    }
    if (is.factor(horizon)) horizon <- as.character(horizon)
    horizon_json <- if (is.character(horizon)) {
      enc2utf8(horizon)
    } else if (is.numeric(horizon) && !is.object(horizon)) {
      .f64(horizon)
    } else {
      stop("TypeError: horizon must be one number or one duration string", call. = FALSE)
    }
  }
  seed <- if (random) as.integer(floor(stats::runif(1L) * 2^31)) else 0L

  req <- list(
    mojolearn = mojolearn,
    unit_name = unit,
    time_name = time,
    event_name = event,
    datetime = datetime,
    columns = meta,
    features = .features_json(features),
    repeats = repeats,
    random = random,
    seed = seed,
    n_pairs = n_pairs
  )
  if (!is.null(horizon_json)) req$horizon <- horizon_json
  json <- jsonlite::toJSON(req, auto_unbox = TRUE, null = "null", na = "null")
  request <- charToRaw(enc2utf8(as.character(json)))

  res <- .Call(C_ww_report, lib, request, uc$code, uc$labels, t_arr, e_arr, columns)
  text <- rawToChar(res$text)
  Encoding(text) <- "UTF-8"
  if (res$code != 0L) stop(text, call. = FALSE)
  out <- .decode(jsonlite::fromJSON(text, simplifyVector = FALSE))
  structure(out, class = "whowhen_report", datetime = datetime)
}

.library_path <- function(path, what, env) {
  if (is.null(path) || length(path) != 1L || is.na(path) || !nzchar(path)) {
    stop(sprintf(paste0("whowhen needs %s: set the environment variable %s to its path ",
                        "(or pass it as an argument)"), what, env), call. = FALSE)
  }
  path <- path.expand(path)
  if (!file.exists(path)) {
    stop(sprintf("whowhen: %s not found at '%s' (from %s)", what, path, env), call. = FALSE)
  }
  normalizePath(path, mustWork = TRUE)
}

# The double a "f64:<16 hex digits>" string names, exactly.
.f64_value <- function(s) {
  h <- substring(s, 5L)
  if (nchar(h) != 16L || grepl("[^0-9a-fA-F]", h)) {
    stop(sprintf("whowhen: malformed float '%s' in the core's report", s), call. = FALSE)
  }
  b <- as.raw(strtoi(substring(h, seq(1L, 15L, 2L), seq(2L, 16L, 2L)), 16L))
  readBin(b, "double", n = 1L, size = 8L, endian = "big")
}

# Every string starting "f64:" in a parsed report, at any depth, as its exact double.
.decode <- function(v) {
  if (is.list(v)) {
    out <- lapply(v, .decode)
    if (!is.null(names(v))) names(out) <- names(v)
    return(out)
  }
  if (is.character(v) && length(v) == 1L && !is.na(v) && startsWith(v, "f64:")) {
    return(.f64_value(v))
  }
  v
}
