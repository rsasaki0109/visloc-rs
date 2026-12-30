#!/usr/bin/env bash
# Builds the page in web/: the store mapper's wasm (web/pkg), the browser
# VIO's worker and both its builds (web/vio, from ../wasm: run its build.sh
# first), the floor plan's attempts.js, and three.js and ONNX Runtime Web from npm at package-lock.json's
# versions (web/vendor).
#
# Needs: the wasm32-unknown-unknown target, wasm-bindgen-cli matching
# Cargo.lock's wasm-bindgen, and npm. wasm-opt is used if it is on PATH.
set -euo pipefail
cd "$(dirname "$0")"
TARGET=wasm32-unknown-unknown

for pkg in pkg pkg-mt; do
  [[ -f "../wasm/web/$pkg/visloc_wasm_bg.wasm" ]] || { echo "../wasm/web/$pkg is missing: run ../wasm/build.sh first" >&2; exit 1; }
done

RUSTFLAGS="-C target-feature=+simd128" cargo build --release --lib --target "$TARGET"
wasm-bindgen --target web --no-typescript --out-dir web/pkg \
  "target/$TARGET/release/visloc_store_web.wasm"
if command -v wasm-opt > /dev/null; then
  wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int \
    -o web/pkg/visloc_store_web_bg.wasm web/pkg/visloc_store_web_bg.wasm
fi

rm -rf web/vio web/vendor
mkdir -p web/vio web/vendor/ort
cp -r ../wasm/web/worker.js ../wasm/web/profiles.js ../wasm/web/pkg ../wasm/web/pkg-mt web/vio/
cp ../wasm/web/coi-sw.js ../plan-web/web/attempts.js web/

npm ci --ignore-scripts --no-audit --no-fund
three=node_modules/three
cp "$three/build/three.module.min.js" "$three/build/three.core.min.js" web/vendor/
cp "$three/examples/jsm/controls/OrbitControls.js" web/vendor/
cp "$three/LICENSE" web/vendor/three.LICENSE
ort=node_modules/onnxruntime-web/dist
cp "$ort/ort.webgpu.min.mjs" "$ort/ort-wasm-simd-threaded.asyncify.mjs" \
  "$ort/ort-wasm-simd-threaded.asyncify.wasm" \
  "$ort/ort.wasm.min.mjs" "$ort/ort-wasm-simd-threaded.mjs" \
  "$ort/ort-wasm-simd-threaded.wasm" web/vendor/ort/
du -sh web/pkg web/vio web/vendor
