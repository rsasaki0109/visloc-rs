#!/usr/bin/env bash
# GPU smoke test for the 3DGS tools: live training view, studio, SPZ / SOG.
#
# Meant for a rented GPU machine (RunPod, Lambda, vast.ai, ...) or any Linux
# box with a GPU, from a checkout of this repository:
#
#   bash scripts/gpu_smoke.sh [--out DIR] [--steps 3000] [--interop]
#
# It builds the tools, then
#   1. trains the bundled 38 courtyard photos with `gsplat_photos --viewer`,
#      fetching frames from the live view while it trains;
#   2. trains the same again without the viewer, to measure what an open
#      page costs (each frame request renders between training steps);
#   3. drives `gsplat_studio` on the result through its HTTP API: stats, a
#      floater filter previewed and applied, a crop box, saving SPZ and SOG;
#   4. converts the splat to SPZ and SOG with `gsplat_edit` and back;
#   5. with --interop (needs Node.js and network): converts the SPZ and SOG
#      back to PLY with PlayCanvas's splat-transform (MIT, from npm) and
#      checks the gaussian counts.
# It ends with a PASS / FAIL summary and writes everything under --out.
#
# wgpu needs Vulkan. In a container, the NVIDIA Vulkan driver is only
# mounted when the container is started with graphics capability: on RunPod
# set the environment variable NVIDIA_DRIVER_CAPABILITIES=all in the pod
# template (or `docker run --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all`),
# and install the loader and the GL dispatch libraries the NVIDIA Vulkan driver
# links against (missing from the nvidia/cuda base images):
#   apt-get install -y libvulkan1 libglvnd0 libgl1 libegl1 libx11-6 libxext6
# The script prints
# the adapter wgpu picked; "llvmpipe" means the CPU fallback, not the GPU.
#
# The courtyard photos are ETH3D's, CC BY-NC-SA 4.0
# (bindings/sfm-web/web/samples/README.md).

set -u
cd "$(dirname "$0")/.."

OUT=/tmp/visloc_gpu_smoke
STEPS=3000
INTEROP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT="$2"; shift 2 ;;
        --steps) STEPS="$2"; shift 2 ;;
        --interop) INTEROP=1; shift ;;
        -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
mkdir -p "$OUT"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"

RESULTS=()
pass() { RESULTS+=("PASS  $1"); echo "PASS  $1"; }
fail() { RESULTS+=("FAIL  $1"); echo "FAIL  $1"; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "needs $1 on PATH" >&2; exit 2; }; }
need cargo
need curl

echo "== environment"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "nvidia-smi: none"
echo "NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:-unset}"
ls /usr/share/vulkan/icd.d /etc/vulkan/icd.d 2>/dev/null || true

echo "== build"
cargo build --release -p visloc-gsplat-train --features gpu,euroc --example gsplat_photos \
    && cargo build --release -p visloc-gsplat-train --features studio --example gsplat_studio \
    && cargo build --release -p visloc-gsplat-core --features compressed-formats --example gsplat_edit \
    || { echo "build failed" >&2; exit 1; }
BIN=target/release/examples
PHOTOS=bindings/sfm-web/web/samples/courtyard

# Wait until URL answers (up to $2 seconds).
wait_http() {
    for _ in $(seq 1 "$2"); do
        curl -s -o /dev/null "$1" && return 0
        sleep 1
    done
    return 1
}

# A COLMAP-convention pose request for the live view: identity rotation,
# camera 3 units behind the origin.
FRAME_Q='r=1,0,0,0,1,0,0,0,1&t=0,0,3'

echo "== 1. training with the live view"
PORT=8195
start=$(date +%s)
"$BIN/gsplat_photos" --images "$PHOTOS" --out "$OUT/viewer" --focal 440 --steps "$STEPS" \
    --no-mesh --viewer "$PORT" > "$OUT/viewer.log" 2>&1 &
PID=$!
frames=0
if wait_http "http://127.0.0.1:$PORT/status" 30; then
    # Fetch frames while the run goes (one every half second).
    while kill -0 "$PID" 2>/dev/null; do
        if curl -s "http://127.0.0.1:$PORT/status" | grep -q '"rendering":true'; then
            # Start from the first training camera's pose.
            pose=$(curl -s "http://127.0.0.1:$PORT/cameras" | python3 -c '
import json, sys
c = json.load(sys.stdin)["cameras"][0]
print("r=" + ",".join(map(str, c["r"])) + "&t=" + ",".join(map(str, c["t"])))' 2>/dev/null || echo "$FRAME_Q")
            code=$(curl -s -o "$OUT/frame_$frames.jpg" -w '%{http_code}' "http://127.0.0.1:$PORT/frame?$pose")
            [ "$code" = 200 ] && frames=$((frames + 1))
        fi
        sleep 0.5
    done
fi
wait "$PID"; rc=$?
t_viewer=$(( $(date +%s) - start ))
grep -E "adapter|GPU|trained|held-out|live view" "$OUT/viewer.log" | head -5
if [ "$rc" = 0 ] && [ -s "$OUT/viewer/scene.ply" ]; then pass "gsplat_photos --viewer trained ($t_viewer s)"; else fail "gsplat_photos --viewer (exit $rc, see $OUT/viewer.log)"; fi
last=$((frames - 1))
if [ "$frames" -gt 3 ] && [ "$(stat -c %s "$OUT/frame_$last.jpg")" -gt 5000 ]; then
    pass "live view served $frames frames during training"
else
    fail "live view served $frames frames"
fi

echo "== 2. training without the viewer (its cost)"
start=$(date +%s)
"$BIN/gsplat_photos" --images "$PHOTOS" --out "$OUT/plain" --focal 440 --steps "$STEPS" --no-mesh > "$OUT/plain.log" 2>&1
rc=$?
t_plain=$(( $(date +%s) - start ))
if [ "$rc" = 0 ]; then pass "gsplat_photos without viewer ($t_plain s; with a page fetching frames: $t_viewer s)"; else fail "gsplat_photos without viewer (exit $rc)"; fi
grep -E "held-out" "$OUT/plain.log" "$OUT/viewer.log" | sed 's/^/    /'

echo "== 3. studio"
SCENE="$OUT/viewer/scene.ply"
SPORT=8196
mkdir -p "$OUT/studio"
"$BIN/gsplat_studio" --in "$SCENE" --out-dir "$OUT/studio" --port "$SPORT" > "$OUT/studio.log" 2>&1 &
SPID=$!
api() { curl -s -w '\n%{http_code}' -X POST -H 'X-Visloc-Studio: 1' -H 'Content-Type: application/json' \
    --data "$2" "http://127.0.0.1:$SPORT/api/$1"; }
if wait_http "http://127.0.0.1:$SPORT/status" 60; then
    head -3 "$OUT/studio.log"
    r=$(api stats '{}'); [ "$(echo "$r" | tail -1)" = 200 ] && pass "studio stats" || fail "studio stats: $r"
    r=$(api edit '{"pending":{"op":"floaters","min_opacity":0.05,"max_scale":null,"max_aspect":null},"show_removed":true}')
    [ "$(echo "$r" | tail -1)" = 200 ] && pass "studio preview: $(echo "$r" | head -1 | cut -c1-120)" || fail "studio preview: $r"
    code=$(curl -s -o "$OUT/studio_frame.jpg" -w '%{http_code}' "http://127.0.0.1:$SPORT/frame?$FRAME_Q")
    [ "$code" = 200 ] && pass "studio frame with the preview" || fail "studio frame ($code)"
    r=$(api edit '{"pending":{"op":"floaters","min_opacity":0.05,"max_scale":null,"max_aspect":null},"commit":true}')
    [ "$(echo "$r" | tail -1)" = 200 ] && pass "studio apply" || fail "studio apply: $r"
    for f in edited.spz edited.sog edited.ply; do
        r=$(api save "{\"name\":\"$f\"}")
        [ "$(echo "$r" | tail -1)" = 200 ] && [ -s "$OUT/studio/$f" ] && pass "studio save $f" || fail "studio save $f: $r"
    done
    r=$(api save '{"name":"../escape.ply"}')
    [ "$(echo "$r" | tail -1)" = 400 ] && pass "studio refuses a path outside --out-dir" || fail "studio path check: $r"
    code=$(curl -s -o /dev/null -w '%{http_code}' -X POST --data '{}' "http://127.0.0.1:$SPORT/api/stats")
    [ "$code" = 403 ] && pass "studio refuses commands without its header" || fail "studio header check ($code)"
else
    fail "studio did not start (see $OUT/studio.log)"
fi
kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null

echo "== 4. SPZ / SOG round trip"
for ext in spz sog; do
    if "$BIN/gsplat_edit" --in "$SCENE" --out "$OUT/scene.$ext" > "$OUT/edit_$ext.log" 2>&1 \
        && "$BIN/gsplat_edit" --in "$OUT/scene.$ext" --out "$OUT/scene_from_$ext.ply" >> "$OUT/edit_$ext.log" 2>&1; then
        pass "$ext round trip: $(grep wrote "$OUT/edit_$ext.log" | head -1)"
    else
        fail "$ext round trip (see $OUT/edit_$ext.log)"
    fi
done

if [ "$INTEROP" = 1 ]; then
    echo "== 5. interop with PlayCanvas splat-transform"
    if command -v npx >/dev/null 2>&1; then
        n_in=$(grep -m1 -o '[0-9]* gaussians' "$OUT/edit_spz.log" | head -1 | cut -d' ' -f1)
        for ext in spz sog; do
            if npx -y @playcanvas/splat-transform -w "$OUT/scene.$ext" "$OUT/st_from_$ext.ply" > "$OUT/st_$ext.log" 2>&1; then
                n=$("$BIN/gsplat_edit" --in "$OUT/st_from_$ext.ply" | head -1 | grep -o '[0-9]* gaussians' | cut -d' ' -f1)
                [ "$n" = "$n_in" ] && pass "splat-transform reads our $ext ($n gaussians)" || fail "splat-transform $ext: $n vs $n_in gaussians"
            else
                fail "splat-transform could not read our $ext (see $OUT/st_$ext.log)"
            fi
        done
    else
        fail "--interop needs npx (Node.js)"
    fi
fi

echo
echo "== summary"
printf '%s\n' "${RESULTS[@]}" | tee "$OUT/summary.txt"
! printf '%s\n' "${RESULTS[@]}" | grep -q '^FAIL'
