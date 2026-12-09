# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
# Printing a report: the core writes the whole printed report, exactly as the Python Report
# prints it, into the report's "text" member.

#' @export
print.whowhen_report <- function(x, ...) {
  cat(x$text, "\n", sep = "")
  invisible(x)
}
