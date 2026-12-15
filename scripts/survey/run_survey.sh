#!/usr/bin/env bash
# One command from drone photos to the survey outputs, with per-stage times.
#
# usage: run_survey.sh --images DIR --camera "W H FX FY CX CY" --out DIR \
#          [--gps-priors FILE (NAME LAT LON ALT, WGS 84)] \
#          [--gcps FILE --marks FILE] [--epsg CODE --offset X,Y,Z] \
#          [--image-suffix .jpg] [--dense-size 1218] [--mesh-voxel-pixels 4] \
#          [--slope 0.4] [--title TEXT] [--refine-distortion] [--skip-build] \
#          [--gps-std H,V (1,2)] [--refine-intrinsics] [--keypoints 8192]
#
# The images must be undistorted (pinhole), as mvs and ortho need, unless
# --refine-intrinsics is given: SfM then also fits the focal length,
# principal point and lens distortion, and an undistort stage writes
# pinhole images and model for the later stages. --gps-std sets the GPS
# priors' standard deviations in metres (0.1,0.2 for RTK positions).
# --keypoints caps SIFT keypoints per image for SfM.
# Without --gcps the model stays in SfM's frame (local ENU from the GPS).
# --refine-distortion lets georeference fit lens distortion, which then
# needs undistorted images rewritten before dense matching: off by default.
#
# Stages (each one existing visloc-rs command, run in order):
#   sfm        unordered_sfm_demo with the speed flags of docs/odm_baseline.md
#   georef     georeference to the control points (with --gcps / --marks)
#   undistort  pinhole images and model (with --refine-intrinsics)
#   dense      mvs at --dense-size px with the light schedule, plus a TSDF mesh
#              and a looser second fusion (fused_loose.ply) for DSM holes
#   texture    texture_mesh on that mesh -> textured/textured.obj
#   ortho      DSM (holes from fused_loose.ply, cliff tops closed) + true
#              orthomosaic GeoTIFFs
#   ground     ground classification + DTM GeoTIFF (classified LAZ); the
#              minimum surface takes each cell's 5 % height quantile
#   las        the dense cloud as LAZ
#   report     HTML quality report
# The binaries are built first (not timed). timings.tsv in --out has one row
# per stage and the total; stage logs go to --out/logs/.
set -euo pipefail

images= camera= out= priors= gcps= marks= epsg= offset=0,0,0 suffix=.jpg
dense_size=1218 voxel_pixels=4 slope=0.4 title="visloc-rs survey" build=1 refine=()
gps_std=1,2 intrinsics=0 keypoints=8192
while [ $# -gt 0 ]; do
  case "$1" in
    --images) images=$2; shift 2 ;;
    --camera) camera=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    --gps-priors) priors=$2; shift 2 ;;
    --gcps) gcps=$2; shift 2 ;;
    --marks) marks=$2; shift 2 ;;
    --epsg) epsg=$2; shift 2 ;;
    --offset) offset=$2; shift 2 ;;
    --image-suffix) suffix=$2; shift 2 ;;
    --dense-size) dense_size=$2; shift 2 ;;
    --mesh-voxel-pixels) voxel_pixels=$2; shift 2 ;;
    --slope) slope=$2; shift 2 ;;
    --title) title=$2; shift 2 ;;
    --refine-distortion) refine=(--refine-distortion); shift ;;
    --skip-build) build=0; shift ;;
    --gps-std) gps_std=$2; shift 2 ;;
    --refine-intrinsics) intrinsics=1; shift ;;
    --keypoints) keypoints=$2; shift 2 ;;
    -h|--help) awk 'NR>1 && /^#/{print; next} NR>1{exit}' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$images" ] && [ -n "$camera" ] && [ -n "$out" ] || { awk 'NR>1 && /^#/{print; next} NR>1{exit}' "$0"; exit 2; }
read -r W H FX FY CX CY <<<"$camera"
repo=$(cd "$(dirname "$0")/../.." && pwd)
bin=$repo/target/release/examples

if [ "$build" = 1 ]; then
  feats=image-io
  if grep -qw avx512_vnni /proc/cpuinfo 2>/dev/null; then feats=image-io,simd-avx512; fi
  # PatchMatch's AVX-512 gathers need AVX-512 F only (same outputs).
  mvs_feats=laz
  if grep -qw avx512f /proc/cpuinfo 2>/dev/null; then mvs_feats=laz,simd-avx512; fi
  (cd "$repo" && cargo build --release --features "$feats" --example unordered_sfm_demo --example georeference \
     && cargo build --release -p visloc-mvs --features "$mvs_feats" --example mvs --example texture_mesh \
          --example ortho --example ground --example las --example quality_report --example undistort)
fi

mkdir -p "$out/logs"
printf 'stage\tseconds\n' > "$out/timings.tsv"
crs=(); [ -n "$epsg" ] && crs=(--epsg "$epsg" --offset "$offset")
started=$(date +%s.%N)
stage() {  # stage NAME command...
  local name=$1; shift
  local s; s=$(date +%s.%N)
  echo "== $name: $*" | tee "$out/logs/$name.log"
  if ! "$@" >> "$out/logs/$name.log" 2>&1; then
    echo "FAILED $name (see $out/logs/$name.log):" >&2; tail -3 "$out/logs/$name.log" >&2; exit 1
  fi
  local t; t=$(echo "$(date +%s.%N) - $s" | bc)
  printf '%s\t%.1f\n' "$name" "$t" | tee -a "$out/timings.tsv"
}

gps=(); [ -n "$priors" ] && gps=(--gps-priors "$priors" --gps-priors-format wgs84 \
  --gps-prior-std "${gps_std%,*}" --gps-prior-std-vertical "${gps_std#*,}" \
  --pair-source spatial --spatial-max-neighbors 20)
calib=(); [ "$intrinsics" = 1 ] && calib=(--refine-intrinsics --refine-distortion)
stage sfm "$bin/unordered_sfm_demo" --feature-extractor sift --images-dir "$images" \
  --image-suffix "$suffix" --width "$W" --height "$H" --fx "$FX" --fy "$FY" --cx "$CX" --cy "$CY" \
  --sift-max-keypoints "$keypoints" --verification-mode full --min-matches 15 --min-pnp-inliers 10 \
  --periodic-ba-growth-ratio 1.5 "${gps[@]}" "${calib[@]}" --out-colmap "$out/sfm/"
model=$out/sfm
if [ -n "$gcps" ]; then
  stage georef "$bin/georeference" --sparse "$out/sfm" --gcps "$gcps" --marks "$marks" \
    "${refine[@]}" --out "$out/georef/"
  model=$out/georef
fi
if [ "$intrinsics" = 1 ]; then
  stage undistort "$bin/undistort" --sparse "$model" --images "$images" --out "$out/undistorted"
  model=$out/undistorted/sparse
  images=$out/undistorted/images
fi
stage dense "$bin/mvs" --sparse "$model" --images "$images" --out "$out/dense" \
  --max-image-size "$dense_size" --scales 1 --geom-passes 0 --sources 6 --iterations 2 \
  --no-planar-prior --loose-fusion --mesh --mesh-voxel-pixels "$voxel_pixels"
stage texture "$bin/texture_mesh" --sparse "$model" --images "$images" --mesh "$out/dense/mesh.ply" \
  --out "$out/textured" --max-image-size "$dense_size" --offset "$offset"
stage ortho "$bin/ortho" --sparse "$model" --images "$images" --points "$out/dense/fused.ply" \
  --out "$out/ortho" --hole-points "$out/dense/fused_loose.ply" --close-cliffs 3,1.0 "${crs[@]}"
stage ground "$bin/ground" --sparse "$model" --points "$out/dense/fused.ply" --out "$out/ground" \
  --slope "$slope" --min-quantile 0.05 --laz "${crs[@]}"
stage las "$bin/las" --sparse "$model" --points "$out/dense/fused.ply" --out "$out/cloud.laz" "${crs[@]}"
stage report "$bin/quality_report" --sparse "$model" --out "$out/report" --ortho "$out/ortho" \
  --images "$images" --initial-cameras "$out/sfm/cameras.txt" --title "$title"
printf 'total\t%.1f\n' "$(echo "$(date +%s.%N) - $started" | bc)" | tee -a "$out/timings.tsv"
