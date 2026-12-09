# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""The citation whowhen answers: the paper's BibTeX entry (arXiv), then a software entry carrying THIS library's
version and where to find that release's Version DOI on Zenodo. One text, built in the core, so every language prints
the same words: the C entry `whowhen_citation` (whowhen_capi.mojo) returns it and each language package prints it as
it is (Python `whowhen.cite()` and `whowhen --cite`, R `whowhen_cite()`, Julia `Whowhen.cite()`, MATLAB/Octave
`whowhen_cite`, C++ `whowhen::cite()`).

WHOWHEN_VERSION is the library's version: bump it with pyproject.toml (RELEASING.md step 1). The Python package keeps a
copy of this text for where the core does not run (src/whowhen/_citation.py); tests/native/test_citation.py checks the
two are the same bytes.
Serial by nature: one short text built once per ask (one replace over under 2 KB); nothing to split.
"""

comptime WHOWHEN_VERSION = "0.3.1"
# The Zenodo concept DOI: it resolves to the newest release and lists every version's own DOI.
comptime WHOWHEN_DOI = "10.5281/zenodo.24406266"
comptime CITATION_VERSION_MARK = "@VERSION@"
comptime CITATION_TEXT = (
    "To cite whowhen, cite the paper:\n"
    "\n"
    "@misc{hendel2026whowhen,\n"
    "  author        = {Hendel, Andrew},\n"
    "  title         = {Auditing Identity and Timing Signals in Operational Logs},\n"
    "  year          = {2026},\n"
    "  eprint        = {2611.34493},\n"
    "  archivePrefix = {arXiv},\n"
    "  primaryClass  = {cs.LG},\n"
    "  doi           = {10.48550/arXiv.2611.34493},\n"
    "  url           = {https://arxiv.org/abs/2611.34493}\n"
    "}\n"
    "\n"
    "To cite the software release you ran (version @VERSION@), use this entry. Each release has its own\n"
    "Version DOI: open https://doi.org/10.5281/zenodo.24406266, choose version @VERSION@ in the list of\n"
    "versions, and put its DOI in the doi field.\n"
    "\n"
    "@software{whowhen_software,\n"
    "  author    = {Hendel, Andrew},\n"
    "  title     = {whowhen},\n"
    "  version   = {@VERSION@},\n"
    "  year      = {2026},\n"
    "  publisher = {Zenodo},\n"
    "  doi       = {PUT-THE-VERSION-DOI-HERE},\n"
    "  url       = {https://github.com/mojolearn/whowhen}\n"
    "}\n"
)


def citation_text() -> String:
    """The citation text with this library's version in place of each mark. Once per ask."""
    return String(CITATION_TEXT).replace(String(CITATION_VERSION_MARK), String(WHOWHEN_VERSION))
