#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# mojo/build.sh -- build libwhowhen (build/libwhowhen.{dylib,so}) with the Mojo toolchain of a mojolearn checkout.
#   MOJOLEARN_ROOT  a mojolearn checkout whose pixi environment holds Mojo (default ../mojolearn)
#   WHOWHEN_BUILD_JOBS  compiler threads (default: every core of the machine)
# Built with --fp-mode contract=off: no multiply is fused into the add after it, so every float
# operation rounds as numpy's does and the results are the same bits on every machine.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
root="${MOJOLEARN_ROOT:-$here/../mojolearn}"
case "$(uname -s)" in Darwin) ext=dylib; cores=$(sysctl -n hw.ncpu) ;; *) ext=so; cores=$(nproc) ;; esac
jobs="${WHOWHEN_BUILD_JOBS:-$cores}"
mkdir -p "$here/build"
cd "$root"
pixi run bash -c "cd '$here/mojo' && mojo build -j $jobs --fp-mode contract=off --emit shared-lib -I . -o '$here/build/libwhowhen.$ext' whowhen_capi.mojo"
echo "built $here/build/libwhowhen.$ext"
