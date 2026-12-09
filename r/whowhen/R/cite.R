# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
#' BibTeX for whowhen
#'
#' The paper's BibTeX entry, then a software entry with the library's version. The text is the
#' core's (the C entry whowhen_citation), the same in every language.
#'
#' @param lib path of libwhowhen; default the environment variable WHOWHEN_LIB.
#' @return the text, invisibly, after printing it.
#' @export
whowhen_cite <- function(lib = Sys.getenv("WHOWHEN_LIB")) {
  lib <- .library_path(lib, "libwhowhen", "WHOWHEN_LIB")
  text <- rawToChar(.Call(C_ww_citation, lib))
  Encoding(text) <- "UTF-8"
  cat(text)
  invisible(text)
}
