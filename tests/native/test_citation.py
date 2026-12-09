# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""The citation text: the core's (whowhen_citation) and the Python package's copy are the same bytes,
and every command shows it. Needs libwhowhen (WHOWHEN_LIB or build/) and MOJOLEARN_CORE_LIB for the
core half."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

import whowhen as ww
from whowhen import _citation, _native

ROOT = Path(__file__).resolve().parents[2]
if not os.environ.get("WHOWHEN_LIB"):
    for ext in ("dylib", "so"):
        p = ROOT / "build" / f"libwhowhen.{ext}"
        if p.exists():
            os.environ["WHOWHEN_LIB"] = str(p)

needs_core = pytest.mark.skipif(
    not (os.environ.get("WHOWHEN_LIB") and os.environ.get("MOJOLEARN_CORE_LIB")),
    reason="needs WHOWHEN_LIB and MOJOLEARN_CORE_LIB")


def test_copy_names_paper_and_version():
    text = _citation.text(ww.__version__)
    assert "@misc{hendel2026whowhen," in text
    assert "doi           = {10.48550/arXiv.2611.34493}" in text
    assert f"version   = {{{ww.__version__}}}" in text
    assert "https://doi.org/" + ww.__doi__ in text
    assert "@VERSION@" not in text


@needs_core
def test_core_text_is_the_copy():
    core = _native.citation()
    assert core is not None
    assert core == _citation.text(ww.__version__)
    assert ww.cite() == core


def test_cli_cite_and_help():
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    out = subprocess.run([sys.executable, "-m", "whowhen", "--cite"], capture_output=True,
                         text=True, env=env, check=True).stdout
    assert out == ww.cite()
    helptext = subprocess.run([sys.executable, "-m", "whowhen", "--help"], capture_output=True,
                              text=True, env=env, check=True).stdout
    assert "--cite" in helptext and "Print BibTeX citation for whowhen" in helptext
