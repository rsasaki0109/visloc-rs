#!/usr/bin/env bash
# Builds the page in web/: the planner's wasm (web/pkg), the browser VIO's
# worker and both its builds (web/vio, from ../wasm: run its build.sh first),
# the store map's camera code (phone.js), and ONNX Runtime Web from npm at
# package-lock.json's version (web/vendor).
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
  "target/$TARGET/release/visloc_plan_web.wasm"
if command -v wasm-opt > /dev/null; then
  wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int \
    -o web/pkg/visloc_plan_web_bg.wasm web/pkg/visloc_plan_web_bg.wasm
fi

rm -rf web/vio web/vendor
mkdir -p web/vio web/vendor/ort
cp -r ../wasm/web/worker.js ../wasm/web/profiles.js ../wasm/web/pkg ../wasm/web/pkg-mt web/vio/
cp ../wasm/web/coi-sw.js ../store-web/web/phone.js web/

npm ci --ignore-scripts --no-audit --no-fund
ort=node_modules/onnxruntime-web/dist
cp "$ort/ort.webgpu.min.mjs" "$ort/ort-wasm-simd-threaded.asyncify.mjs" \
  "$ort/ort-wasm-simd-threaded.asyncify.wasm" \
  "$ort/ort.wasm.min.mjs" "$ort/ort-wasm-simd-threaded.mjs" \
  "$ort/ort-wasm-simd-threaded.wasm" web/vendor/ort/
du -sh web/pkg web/vio web/vendor
