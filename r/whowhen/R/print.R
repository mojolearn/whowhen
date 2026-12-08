# Printing a report: the headline tables, as the Python Report prints them.

.titles <- c(reidentification = "re-identification test", time_order = "time-order test")

# A list of records (each a named list of scalars) as a data frame; NULL -> NA.
.records <- function(rows) {
  if (length(rows) == 0L) return(NULL)
  keys <- unique(unlist(lapply(rows, names)))
  cols <- lapply(keys, function(k) {
    vals <- lapply(rows, function(r) if (is.null(r[[k]])) NA else r[[k]])
    unlist(vals)
  })
  names(cols) <- keys
  as.data.frame(cols, stringsAsFactors = FALSE, check.names = FALSE)
}

# An offset in the time column's scale; nanoseconds as a duration for a datetime column.
.fmt_offset <- function(x, datetime) {
  if (is.null(x) || is.na(x)) return("NA")
  if (!datetime) return(format(signif(x, 6)))
  s <- x / 1e9
  for (u in list(c(604800, "W"), c(86400, "D"), c(3600, "h"), c(60, "min"), c(1, "s"))) {
    k <- as.numeric(u[1])
    if (abs(s) >= k && s %% k == 0) return(paste0(s / k, u[2]))
  }
  if (abs(s) >= 3600) return(sprintf("%.4gh", s / 3600))
  if (abs(s) >= 1) return(sprintf("%.4gs", s))
  sprintf("%gns", x)
}

.show_table <- function(df, digits = 3L) {
  if (is.null(df)) return(invisible())
  num <- vapply(df, is.double, TRUE)
  df[num] <- lapply(df[num], round, digits)
  print(df, row.names = FALSE)
}

.follow_up_note <- function(info) {
  n <- info$rows_without_follow_up
  if (is.null(n) || n == 0) return("")
  sprintf("\n  %s rows left out: their unit's record ends before the horizon does",
          format(n, big.mark = ","))
}

# As Python's ValidationResult.__repr__.
.validation_text <- function(v) {
  split <- v$info$time_split
  split <- if (is.null(split)) "a random half of each test unit's rows is tested"
    else switch(split,
      chronological = "the later half of each test unit's rows is tested",
      calendar = "rows after a cut in time are tested, earlier rows are trained on",
      split)
  paste0(sprintf("record-wise vs subject-wise validation (%d repeats, split: %s, scorer: %s)\n",
                 as.integer(v$repeats), split, v$scorer$name),
         sprintf("  AUC record-wise  %.3f\n", v$auc_record_wise),
         sprintf("  AUC subject-wise %.3f\n", v$auc_subject_wise),
         sprintf("  gap              %+.3f  [%+.3f, %+.3f]", v$gap, v$lo, v$hi),
         .follow_up_note(v$info),
         if (isTRUE(v$info$labels_settled_by_cut))
           paste0("\n  training rows from before the cut are used only if their horizon has ",
                  "passed by the cut") else "")
}

#' @export
print.whowhen_report <- function(x, ...) {
  dt <- isTRUE(attr(x, "datetime"))
  i <- x$info
  cat(sprintf("whowhen report: %s units, %d columns checked, %d repeats%s\n",
              format(i$n_units, big.mark = ","), length(i$features), as.integer(i$repeats),
              if (isTRUE(i$random)) sprintf(" (random, seed %s)", i$seed) else ""))
  if (length(i$offset)) {
    cat(sprintf("rows of a pair are %s to %s apart (chosen from the data)\n",
                .fmt_offset(i$offset[[1]], dt), .fmt_offset(i$offset[[2]], dt)))
  }
  if (!is.null(i$horizon)) cat(sprintf("horizon: %s\n", i$horizon))
  if ("matched_on" %in% names(i)) {
    m <- unlist(i$matched_on)
    cat("re-identification controls are matched on: ",
        if (length(m)) paste(m, collapse = ", ") else "nothing (no time, event or group column)",
        "\n", sep = "")
  }
  p <- x$scorer$params
  cat(sprintf("scorer: %s%s\n", x$scorer$name, if (!is.null(p$version)) paste0(" ", p$version)
              else ""))

  pt <- x$pair_tests
  if (!is.null(pt)) {
    for (kind in names(.titles)) {
      if (!is.null(pt[[kind]])) {
        cat("\n", .titles[[kind]], " (AUC; 0.5 = no signal)\n", sep = "")
        .show_table(.records(pt[[kind]]))
      }
    }
    if (!is.null(pt$placebo)) {
      cat("\nplacebo test: the time-order test with the later row taken from a different unit\n")
      .show_table(.records(pt$placebo))
      cat(paste0("near 0.5: the time-order signal is each unit's own. near the time-order test: ",
                 "it is change shared by all units.\n"))
    }
  }
  if (!is.null(x$by_gap)) {
    rows <- lapply(x$by_gap, function(r) {
      gap <- sprintf("%s: %s to %s", r$gap_name, .fmt_offset(r$gap_lo, dt),
                     .fmt_offset(r$gap_hi, dt))
      c(list(test = r$test, gap = gap),
        r[setdiff(names(r), c("test", "gap_name", "gap_lo", "gap_hi"))])
    })
    cat("\nresults by time gap between the two rows\n")
    .show_table(.records(rows))
  }
  if (!is.null(x$importance)) {
    for (kind in names(x$importance)) {
      title <- if (kind %in% names(.titles)) .titles[[kind]] else kind
      cat("\ncolumn importance, ", title, "\n", sep = "")
      t <- .records(x$importance[[kind]])
      .show_table(if (is.null(t)) NULL else utils::head(t, 10L))
    }
  }
  for (part in c("record_wise", "temporal_split", "out_of_time")) {
    r <- x[[part]]
    for (name in names(r)) {
      cat("\n")
      cat("[", part, "]", if (length(r) > 1L) paste0(" columns: ", name), "\n", sep = "")
      cat(.validation_text(r[[name]]), "\n", sep = "")
    }
  }
  r <- x$time_only
  for (name in names(r)) {
    v <- r[[name]]
    cat("\n")
    if (length(r) > 1L) cat("columns: ", name, "\n", sep = "")
    cat(sprintf("time-only baseline (%d repeats, units held out, scorer: %s)\n",
                as.integer(v$repeats), v$scorer$name))
    .show_table(.records(v$table))
    cat(sprintf("  features add %+.3f [%+.3f, %+.3f] to time alone%s\n",
                v$gain, v$gain_lo, v$gain_hi, .follow_up_note(v$info)))
  }
  if (length(x$skipped)) {
    cat("\nnot run:\n")
    for (k in names(x$skipped)) cat("  ", k, ": ", x$skipped[[k]], "\n", sep = "")
  }
  invisible(x)
}
