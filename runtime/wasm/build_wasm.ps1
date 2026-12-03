# Build runtime/wasm/pico2.wasm from the portable C99 sources (Windows PowerShell).
# Prerequisite: python -m pip install ziglang
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
python -m ziglang cc -target wasm32-freestanding -std=c99 -O2 -ffp-contract=off -fno-builtin -nostdlib `
    -Wall -Wextra "-Wl,--no-entry" "-Wl,--export-dynamic" "-Wl,--strip-all" "-Wl,-z,stack-size=65536" `
    -o "$here/pico2.wasm" `
    "$here/pico2_wasm.c" "$here/../c/pico2_rt.c" "$here/../c/pico2_model.c" "$here/../c/pico2_kernels.c"
if ($LASTEXITCODE -ne 0) { throw "wasm build failed" }
Get-Item "$here/pico2.wasm" | Select-Object Name, Length
