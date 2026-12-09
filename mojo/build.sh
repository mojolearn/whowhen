#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
# mojo/build.sh -- build libwhowhen (build/libwhowhen.{dylib,so}) with this repository's pixi toolchain
# (pixi.toml: Mojo 1.2.0), or run it as `pixi run build`.
#
# One compile of one root, serial by nature, and run with ONE compiler thread by default: mojolearn
# measured a Mojo 1.2 shared library built with every compiler thread coming out with wrong
# constants (mojolearn pixi.toml, 2026-12-06). WHOWHEN_BUILD_JOBS raises it.
#
# Built with --fp-mode contract=off: no multiply is fused into the add after it, so every float
# operation rounds as numpy's does and the results are the same bits on every machine.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
case "$(uname -s)" in Darwin) ext=dylib; origin='@loader_path' ;; *) ext=so; origin='\$ORIGIN' ;; esac
jobs="${WHOWHEN_BUILD_JOBS:-1}"
mkdir -p "$here/build"
cmd="cd '$here/mojo' && mojo build -j $jobs --fp-mode contract=off --emit shared-lib -Xlinker -rpath -Xlinker $origin -I . -o '$here/build/libwhowhen.$ext' whowhen_capi.mojo"
# Inside the pixi environment (pixi run build) mojo is already set up; otherwise go through pixi,
# which activates it: a mojo binary found on PATH alone cannot locate its standard library.
if [ -n "${PIXI_ENVIRONMENT_NAME:-}" ]; then
    bash -c "$cmd"
else
    (cd "$here" && pixi run bash -c "$cmd")
fi
echo "built $here/build/libwhowhen.$ext"
