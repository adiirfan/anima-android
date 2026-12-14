#!/usr/bin/env bash
# Rebuilds app/src/main/jniLibs/arm64-v8a/libdjl_tokenizer.so: DJL's Hugging Face tokenizer library for phones, from
# the same source version as the Java side (ai.djl.huggingface:tokenizers in app/build.gradle.kts), laid out for
# 16 KB memory pages. The published ai.djl.android:tokenizer-native 0.33.0 (the last one) uses 4 KB pages, which makes
# Android 16 show an "app isn't 16 KB compatible" box. Needs Rust with the aarch64-linux-android target, cargo-ndk
# and the NDK version named in app/build.gradle.kts.
#   tools/build-djl-tokenizer.sh [work folder, default ~/build-src]
set -euo pipefail
VER=0.33.0
APP="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${1:-$HOME/build-src}"
NDK_VER=$(sed -n 's/.*ndkVersion = "\(.*\)".*/\1/p' "$APP/app/build.gradle.kts")
export ANDROID_NDK_HOME="${ANDROID_NDK_HOME:-$HOME/Android/Sdk/ndk/$NDK_VER}"
mkdir -p "$WORK"
[ -d "$WORK/djl" ] || git clone --depth 1 --branch "v$VER" https://github.com/deepjavalibrary/djl.git "$WORK/djl"
cd "$WORK/djl/extensions/tokenizers/rust"
RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384" cargo ndk -t arm64-v8a -o ../build/jnilib --platform=21 build --release
BIN="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
"$BIN/llvm-strip" --strip-unneeded -o "$APP/app/src/main/jniLibs/arm64-v8a/libdjl_tokenizer.so" ../build/jnilib/arm64-v8a/libdjl_tokenizer.so
"$BIN/llvm-readelf" -lW "$APP/app/src/main/jniLibs/arm64-v8a/libdjl_tokenizer.so" | awk '/LOAD/{ if ($NF != "0x4000") { print "not 16 KB aligned"; exit 1 } } END { print "16 KB aligned" }'
