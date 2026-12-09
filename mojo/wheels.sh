#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
# mojo/wheels.sh -- the wheels of one release on this machine, into dist/:
#   whowhen-X-py3-none-any.whl         the Python checks only (Windows, Intel Macs: the fallback)
#   whowhen-X-py3-none-<platform>.whl  the same package plus libwhowhen in whowhen/_lib/, for the
#                                      platform this script runs on (macOS arm64, Linux x86-64 or arm64)
# Build libwhowhen first (mojo/build.sh). pip prefers the platform wheel where one matches.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here"
py="${PYTHON:-python3}"
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) plat="macosx_14_0_arm64"; ext=dylib ;;
    Linux-x86_64) plat="manylinux_2_34_x86_64"; ext=so ;;
    Linux-aarch64) plat="manylinux_2_34_aarch64"; ext=so ;;
    *) echo "wheels.sh: Mojo does not run on $(uname -s)-$(uname -m); build only the pure wheel" >&2; plat="" ;;
esac
rm -rf src/whowhen/_lib build/lib build/bdist.* src/*.egg-info
"$py" -m build --wheel --outdir dist .
if [ -n "$plat" ]; then
    lib="build/libwhowhen.$ext"
    [ -f "$lib" ] || { echo "wheels.sh: $lib is missing: run mojo/build.sh first" >&2; exit 2; }
    mkdir -p src/whowhen/_lib
    cp "$lib" src/whowhen/_lib/
    rm -rf build/lib build/bdist.*
    "$py" -m build --wheel --outdir dist -C--build-option=--plat-name="$plat" .
    rm -rf src/whowhen/_lib
fi
ls -l dist/
