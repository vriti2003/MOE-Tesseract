#!/usr/bin/env bash
# Build and run the MoE gradient check against the patched Tesseract build.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${BUILD_DIR:-$HOME/tesseract_moe_build}/tesseract"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT
# Query each library separately: pkg-config fails as a whole if one is unknown.
LIBS="$(pkg-config --libs lept)"
for lib in libcurl libarchive; do
    LIBS="$LIBS $(pkg-config --libs "$lib" 2>/dev/null || true)"
done
g++ -std=c++17 -O1 -fopenmp \
    -I"$SRC/include" -I"$SRC/build/include" -I"$SRC/src/lstm" -I"$SRC/src/ccutil" \
    -I"$SRC/src/ccstruct" -I"$SRC/src/arch" -I"$SRC/src/viewer" \
    "$HERE/moe_gradcheck.cpp" "$SRC/build/libtesseract.a" \
    $LIBS \
    -lpthread -o "$OUT/moe_gradcheck"
"$OUT/moe_gradcheck"
