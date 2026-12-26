#!/bin/bash
# build.sh [rattle|x86|wasm|arm|android|windows|calibrate|test]...: builds src/ into build/, all but the last three by default.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
# What .toolchain/ has comes before the system's: README.md says what may be there.
T=$PWD/.toolchain
NDK=${ANDROID_NDK:-$T/ndk}
[ ! -d "$T/cargo" ] || export RUSTUP_HOME=$T/rustup CARGO_HOME=$T/cargo PATH=$T/cargo/bin:$PATH

rust() { # OUT TARGET FEATURES ROOT [FLAG]...
    local out=$1 target=$2 features=$3 root=$4
    shift 4
    # The portable vectors of std are still unstable in rustc.
    RUSTC_BOOTSTRAP=1 rustc -Zcrate-attr='feature(portable_simd)' \
        --edition 2024 --target "$target" -C target-feature="$features" -C opt-level=3 -C codegen-units=1 -C panic=abort -C strip=symbols \
        "$@" -o "build/$out" "$root"
}

rattle() { # OUT ROOT, with a folder's sources and no network
    local lib=/lib-src all=core,os,access,heap,global,alloc,std
    bwrap --unshare-all --die-with-parent --ro-bind "$T/rattle/rattle" /rattle --ro-bind "$T/rattle/lib" $lib --ro-bind "$PWD" /p \
        --bind "$PWD/build" /out --tmpfs /tmp --proc /proc --dev /dev /rattle build --unproved -O3 --whole-program --feature app/rattle \
        --crate-name app --output "/out/$1" --library-crates $all \
        core=$lib/core/src/lib.rt os=$lib/os/src/lib.rt,core access=$lib/access/src/lib.rt,core,os \
        heap=$lib/heap/src/lib.rt,core,os,access global=$lib/global/src/lib.rt,core,os,access,heap \
        alloc=$lib/alloc/src/lib.rt,core,access,global std=$lib/std/src/lib.rt,core,os,access,heap,global,alloc \
        "app=/p/$2,core,alloc,std"
}

library() { # EXTENSION TARGET, for any computer with AVX2 and for those with AVX-VNNI
    rust "zfr-avx2.$1" "$2" +avx2,+fma,+bmi2 src/lib.rs --crate-type cdylib
    rust "zfr-vnni.$1" "$2" +avx2,+fma,+bmi2,+avxvnni src/lib.rs --crate-type cdylib
}

one() {
    case $1 in
    rattle) rattle zfr-rattle src/main.rs ;;
    x86) rust zfr-x86 x86_64-unknown-linux-gnu +avx2,+fma,+bmi2 src/main.rs
         rust zfr-x86-vnni x86_64-unknown-linux-gnu +avx2,+fma,+bmi2,+avxvnni src/main.rs
         library so x86_64-unknown-linux-gnu ;;
    windows) library dll x86_64-pc-windows-gnu ;;
    wasm) for kind in "" -relaxed; do
              rust zfr$kind.wasm wasm32-unknown-unknown +simd128${kind:+,+relaxed-simd} src/lib.rs --crate-type cdylib &
              # With threads. The target is WASI's only for its std, and web/zfr.js gives what that imports.
              rust zfr$kind-threads.wasm wasm32-wasip1-threads +simd128${kind:+,+relaxed-simd},+atomics,+bulk-memory src/lib.rs --crate-type cdylib \
                  -C link-arg=--max-memory=4294967296 -A warnings &
          done
          for p in $(jobs -p); do wait "$p"; done ;;
    arm) rust zfr-arm aarch64-unknown-linux-musl +neon,+dotprod,+fp16 src/main.rs -C linker=rust-lld
         rust zfr-arm-neon aarch64-unknown-linux-musl +neon src/main.rs -C linker=rust-lld ;;
    android) rust libzfr.so aarch64-linux-android +neon,+dotprod,+fp16 src/lib.rs --crate-type cdylib \
          -C linker="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang" -C link-arg=-Wl,-z,max-page-size=16384 ;;
    calibrate) rust zfr-calibrate x86_64-unknown-linux-gnu +avx2,+fma,+bmi2,+avxvnni src/main.rs --cfg 'feature="calibrate"' ;;
    test) rust zfr-test x86_64-unknown-linux-gnu +avx2,+fma,+bmi2 src/main.rs --test -C panic=unwind -A warnings
          build/zfr-test ;;
    *) echo "unknown target $1" >&2; exit 1 ;;
    esac
}

[ $# -gt 0 ] || set -- rattle x86 wasm arm android
jobs=()
for t in "$@"; do one "$t" & jobs+=($!); done
for j in "${jobs[@]}"; do wait "$j"; done
