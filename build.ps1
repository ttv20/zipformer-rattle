# What `./build.sh windows` builds, on Windows itself: build\zfr-avx2.dll and build\zfr-vnni.dll.
# Needs rustup's rustc 1.100.1 with the target x86_64-pc-windows-gnu, whose MinGW links them, and no MSVC.
#   powershell -ExecutionPolicy Bypass -File build.ps1
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force build | Out-Null
$env:RUSTC_BOOTSTRAP = '1'
$env:PATH = "$HOME\.cargo\bin;$env:PATH"
foreach ($b in @(@('avx2', '+avx2,+fma,+bmi2'), @('vnni', '+avx2,+fma,+bmi2,+avxvnni'))) {
    # Where rustup has the sources of std, their folder in the user's home would end up in the file.
    rustc '-Zcrate-attr=feature(portable_simd)' --edition 2024 --target x86_64-pc-windows-gnu -C "target-feature=$($b[1])" `
        -C opt-level=3 -C codegen-units=1 -C panic=abort -C strip=symbols --remap-path-prefix "$HOME=~" `
        --crate-type cdylib -o "build/zfr-$($b[0]).dll" src/lib.rs
    if ($LASTEXITCODE) { throw "rustc failed for $($b[0])" }
}
