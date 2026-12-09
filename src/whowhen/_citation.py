# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""The citation text, for where the compiled core does not run.

The text is the core's (mojo/whowhen/citation.mojo, out through the C entry whowhen_citation):
`whowhen.cite()` asks the core whenever libwhowhen loads. This copy serves only where it cannot
(Windows, Intel Macs, a machine without the library); tests/native/test_citation.py checks it is
the same bytes as the core's. Edit the core's text first, then this copy.
"""
VERSION_MARK = "@VERSION@"
TEXT = (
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


def text(version: str) -> str:
    return TEXT.replace(VERSION_MARK, version)
