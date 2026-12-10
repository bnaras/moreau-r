## Writes inst/AUTHORS and LICENSE.note from the Cargo.toml files of the
## vendored Rust crates.
##
## Adapted from the script by Hiroaki Yutani in the string2path package, as
## used in the clarabel package.
##
## Usage, from the package root:
##
##   Rscript update_authors.R
##
## It reads the crates in src/rust/vendor.tar.xz, the archive that the package
## ships and that src/rust/vendor.sh writes. Run it after every run of that
## script.

if (!requireNamespace("RcppTOML", quietly = TRUE)) {
  stop("This script needs the RcppTOML package.")
}
if (!file.exists("DESCRIPTION")) {
  stop("Run this script from the package root.")
}

VENDOR_ARCHIVE <- "src/rust/vendor.tar.xz"
if (!file.exists(VENDOR_ARCHIVE)) {
  stop("No ", VENDOR_ARCHIVE, ". Run `sh vendor.sh` in src/rust first.")
}
unpacked <- tempfile("vendor")
dir.create(unpacked)
if (utils::untar(VENDOR_ARCHIVE, exdir = unpacked) != 0L) {
  stop("Could not unpack ", VENDOR_ARCHIVE, ".")
}
VENDOR_PATH <- file.path(unpacked, "vendor")

## One directory per crate. Sorted in the C locale, so that the output does not
## depend on the locale of the machine.
dirs <- list.dirs(VENDOR_PATH, recursive = FALSE, full.names = FALSE)
dirs <- dirs[file.exists(file.path(VENDOR_PATH, dirs, "Cargo.toml"))]
dirs <- sort(dirs, method = "radix")
l <- lapply(dirs, \(d) RcppTOML::parseTOML(file.path(VENDOR_PATH, d, "Cargo.toml"))$package)

field <- function(x, name) {
  value <- x[[name]]
  if (is.character(value) && length(value) == 1L) value else NA_character_
}

names <- vapply(l, field, "name", FUN.VALUE = character(1L))
versions <- vapply(l, field, "version", FUN.VALUE = character(1L))
licenses <- vapply(l, field, "license", FUN.VALUE = character(1L))
if (anyNA(names) || anyNA(versions)) {
  stop("A crate without a name or a version: ", paste(dirs[is.na(names) | is.na(versions)], collapse = ", "))
}
if (anyNA(licenses)) {
  stop("A crate without a `license` field: ", paste(dirs[is.na(licenses)], collapse = ", "),
       ". Read its license file and extend this script.")
}

## The authors of each crate, without email addresses. A crate need not state
## its authors; its repository is given in that case.
authors <- lapply(l, \(x) {
  authors <- x[["authors"]]
  if (is.character(authors) && length(authors) > 0L) {
    return(trimws(sub("\\s*<[^>]*>", "", authors)))
  }
  where <- field(x, "repository")
  if (is.na(where)) where <- field(x, "homepage")
  if (is.na(where)) {
    "(no authors stated in the crate's Cargo.toml)"
  } else {
    paste0("(no authors stated in the crate's Cargo.toml; see ", where, ")")
  }
})

## The part of this package that is not a Rust crate: the active-set solver.
ACTIVE_SET_AUTHORS <- c("The Moreau Project", "Daniel Arnström (author of DAQP)")

dir.create("inst", showWarnings = FALSE)

## Update inst/AUTHORS

con <- file("inst/AUTHORS", open = "w", encoding = "UTF-8")
writeLines(enc2utf8(c(
  "This package is built from code written by others. The authors of that code",
  "are listed below; its licenses are in the file LICENSE.note of the source",
  "package.",
  "",
  "The authors of Moreau (https://github.com/moreau-project/moreau), version",
  "0.5.0. This package contains its interior point solver, which is the Rust",
  "crate moreau-cpu, and its active-set solver, which is the C++ code in",
  "src/active_set. From the file NOTICE of Moreau, a copy of which is",
  "src/active_set/NOTICE:",
  "",
  "Moreau:",
  "  The Moreau Project",
  "",
  "Clarabel.rs (https://github.com/oxfordcontrol/Clarabel.rs), from which Moreau",
  "is derived:",
  "  Paul Goulart",
  "  Yuwen Chen",
  "",
  "diffqcp (https://github.com/cvxgrp/diffqcp), from which the differentiation",
  "pass is derived:",
  "  Quill Healey III",
  "  Parth Nobel",
  "",
  "DAQP (https://github.com/darnstrom/daqp), from which the active-set solver is",
  "derived:",
  "  Daniel Arnström",
  "",
  "The authors of the dependency Rust crates:",
  "",
  paste0(
    names, " (version ", versions, "):\n",
    vapply(authors, \(x) paste0("  ", x, collapse = "\n"), FUN.VALUE = character(1L)),
    "\n"
  )
)), con = con, useBytes = TRUE)
close(con)

## Update LICENSE.note

license_table <- sort(table(licenses), decreasing = TRUE)

con <- file("LICENSE.note", open = "w", encoding = "UTF-8")
writeLines(enc2utf8(c(
  "This package is built from the Rust source code of the crates that",
  "`cargo vendor` collects for it (src/rust/vendor.tar.xz), and from the C++",
  "source code of the Moreau active-set solver (src/active_set). The authorships",
  "and the licenses are listed below. The license of each crate is the one that",
  "its Cargo.toml states:",
  "",
  paste0(formatC(as.integer(license_table), width = 5L), "  ", names(license_table)),
  "",
  "===============================",
  "",
  "Name:    Moreau active-set solver",
  "Files:   src/active_set/*",
  paste0("Authors: ", paste(ACTIVE_SET_AUTHORS, collapse = ", ")),
  "License: Apache-2.0; derived from DAQP, which is under the MIT license",
  "         (text in src/active_set/NOTICE)",
  "",
  "------------------------------",
  "",
  paste(
    "Name:    ", names, "\n",
    "Files:   vendor/", dirs, "/*\n",
    "Authors: ", vapply(authors, paste, collapse = ", ", FUN.VALUE = character(1L)), "\n",
    "License: ", licenses, "\n",
    sep = "",
    collapse = "\n------------------------------\n\n"
  )
)), con = con, useBytes = TRUE)
close(con)

cat("Wrote inst/AUTHORS and LICENSE.note for", length(dirs), "crates.\n")
