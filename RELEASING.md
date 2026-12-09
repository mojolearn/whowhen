# Releasing

Two things cannot be undone: a PyPI version number can never be reused, even after the release is deleted, and a Zenodo record can never be deleted. Check everything before step 6.

1. Bump the version in `pyproject.toml`, `src/whowhen/__init__.py`, `CITATION.cff` and `mojo/whowhen/citation.mojo` (`WHOWHEN_VERSION`: the version the core prints in every report and in the citation, which the R, Julia, MATLAB and C++ packages show).
2. Update `CHANGELOG.md`: rename the "(unreleased)" heading to the new version.
3. Run the tests: `python -m pytest -q`.
4. Commit and push, then wait for the test workflow to pass.
5. Tag the commit: `git tag vX.Y.Z && git push origin vX.Y.Z`.
6. Create the GitHub Release from that tag. This triggers:
   - Zenodo archiving and a new DOI, once the repository is switched on at zenodo.org/account/settings/github.
   - PyPI publishing by `.github/workflows/release.yml`, once the trusted publisher exists on pypi.org (see the comment at the top of that file).
7. After the first Zenodo DOI exists, add the concept DOI badge to `README.md` and a `doi:` field to `CITATION.cff`.

## The compiled core and the language packages

Before the release:

- mojolearn must be on PyPI for every platform `pyproject.toml` installs it on (macOS arm64, Linux x86-64 and arm64), and its core library (libmojolearn_core) must be available to users. Check PyPI; `pip install whowhen` on Linux arm64 fails if mojolearn has no wheel there.
- Remake the shared cases against the released mojolearn (`tests/cases/make_cases.py`) and run every package's case test: `tests/native` (Python), `r/whowhen`, `julia/Whowhen.jl`, `matlab/whowhen/tests/run_cases.m`, `cpp/tests/run_cases.cpp`.

The wheels: on each of macOS arm64, Linux x86-64 and Linux arm64, run `pixi run build` then `mojo/wheels.sh`. The first run also builds the pure wheel (`py3-none-any`, the Python checks only), which serves Windows and Intel Macs; upload it once. A Linux platform wheel must also pass `auditwheel show`; libwhowhen links only the Mojo runtime, which it takes from mojolearn's core library at load time, so do not let `auditwheel repair` copy and rename the runtime into the wheel.
