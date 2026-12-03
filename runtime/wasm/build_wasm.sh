#!/usr/bin/env sh
# Build runtime/wasm/pico2.wasm from the portable C99 sources.
# Prerequisite: `python -m pip install ziglang` (bundles clang + wasm-ld), or set CC to a clang with wasm32 support.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
CC="${CC:-python -m ziglang cc}"
$CC -target wasm32-freestanding -std=c99 -O2 -ffp-contract=off -fno-builtin -nostdlib \
    -Wall -Wextra -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -Wl,-z,stack-size=65536 \
    -o "$HERE/pico2.wasm" \
    "$HERE/pico2_wasm.c" "$HERE/../c/pico2_rt.c" "$HERE/../c/pico2_model.c" "$HERE/../c/pico2_kernels.c"
ls -l "$HERE/pico2.wasm"
