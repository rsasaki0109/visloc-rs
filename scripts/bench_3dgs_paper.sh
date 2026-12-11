#!/usr/bin/env bash
# The 3DGS paper's benchmark (Kerbl et al. 2023, table 1) with the CUDA
# trainer: Mip-NeRF 360 (nine scenes), Tanks and Temples (truck, train) and
# Deep Blending (drjohnson, playroom), 30k steps, every 8th view held out,
# PSNR / SSIM / LPIPS(VGG) on the 8-bit renders as the paper scores them.
#
#   bash scripts/bench_3dgs_paper.sh --data DIR --out DIR [--download] [--scenes "garden truck"] \
#       [--steps 30000] [--max-gaussians 2500000] [--train-args "--growth-stop 20000"]
#
# --max-gaussians is passed to the trainer explicitly, so it sets the cap
# under --train-args "--quality high" too: run that preset as
# --max-gaussians 10000000 --train-args "--quality high".
#
# DIR holds the datasets as their archives unpack:
#   DIR/360_v2/<scene>/{images_2,images_4,sparse/0}   360_v2.zip, 360_extra_scenes.zip
#   DIR/tandt_db/{tandt,db}/<scene>/{images,sparse/0}  tandt_db.zip (the 3DGS authors' copy)
# --download fetches and unpacks them (about 14 GB). Their licences are their
# owners'; this only reads them and publishes scores, never the data.
#
# Needs: cargo, nvcc (scripts/build_gsplat_cuda.sh), python3 with torch,
# lpips, pillow and numpy. Writes OUT/results.jsonl, one row per scene, and
# OUT/<scene>/{train.log,renders/,scores.json}.
set -u
cd "$(dirname "$0")/.."

DATA= OUT= DOWNLOAD=0 STEPS=30000 CAP=2500000 EXTRA=
SCENES="bicycle flowers garden stump treehill room counter kitchen bonsai truck train drjohnson playroom"
while [ $# -gt 0 ]; do
    case "$1" in
        --data) DATA="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --download) DOWNLOAD=1; shift ;;
        --scenes) SCENES="$2"; shift 2 ;;
        --steps) STEPS="$2"; shift 2 ;;
        --max-gaussians) CAP="$2"; shift 2 ;;
        --train-args) EXTRA="$2"; shift 2 ;;
        -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
[ -n "$DATA" ] && [ -n "$OUT" ] || { sed -n '2,22p' "$0"; exit 2; }
mkdir -p "$DATA" "$OUT"
DATA=$(cd "$DATA" && pwd) OUT=$(cd "$OUT" && pwd)

if [ "$DOWNLOAD" = 1 ]; then
    fetch() { # url, directory to unpack into, unzip patterns...
        local url=$1 dir=$2; shift 2
        local zip="$DATA/$(basename "$url")"
        [ -s "$zip" ] || curl -fL --retry 3 -o "$zip" "$url" || return 1
        mkdir -p "$dir" && unzip -q -o "$zip" "$@" -d "$dir" && rm -f "$zip"
    }
    needs() { for x in "$@"; do case " $SCENES " in *" $x "*) return 0 ;; esac; done; return 1; }
    if needs bicycle garden stump room counter kitchen bonsai && [ ! -d "$DATA/360_v2/bicycle" ]; then fetch https://storage.googleapis.com/gresearch/refraw360/360_v2.zip "$DATA/360_v2" '*/images_2/*' '*/images_4/*' '*/sparse/*' || exit 1; fi
    if needs flowers treehill && [ ! -d "$DATA/360_v2/flowers" ]; then fetch https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip "$DATA/360_v2" '*/images_2/*' '*/images_4/*' '*/sparse/*' || exit 1; fi
    if needs truck train drjohnson playroom && [ ! -d "$DATA/tandt_db/tandt" ]; then fetch https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip "$DATA/tandt_db" || exit 1; fi
fi

LIBDIR="$OUT/lib"
[ -s "$LIBDIR/libvisloc_gsplat_cuda.so" ] || scripts/build_gsplat_cuda.sh "$LIBDIR" || exit 1
export VISLOC_GSPLAT_CUDA_LIB="$LIBDIR/libvisloc_gsplat_cuda.so"
cargo build --release -q -p visloc-gsplat-cuda --example gsplat_train_cuda || exit 1
TRAIN=target/release/examples/gsplat_train_cuda

for s in $SCENES; do
    case "$s" in
        bicycle|flowers|garden|stump|treehill) set="mipnerf360"; src="$DATA/360_v2/$s"; res=images_4 ;;
        room|counter|kitchen|bonsai) set="mipnerf360"; src="$DATA/360_v2/$s"; res=images_2 ;;
        truck|train) set="tandt"; src="$DATA/tandt_db/tandt/$s"; res=images ;;
        drjohnson|playroom) set="db"; src="$DATA/tandt_db/db/$s"; res=images ;;
        *) echo "unknown scene $s" >&2; continue ;;
    esac
    dir="$OUT/$s"; mkdir -p "$dir"
    # The cameras are at the full resolution in Mip-NeRF 360 and in this copy
    # of Tanks and Temples (whose images are half that); scale them to the images.
    scene="$dir/data"
    python3 scripts/colmap_scale_cameras.py --model "$src/sparse/0" --images "$src/$res" --out "$scene" > "$dir/prepare.log" || { echo "$s: prepare failed"; continue; }
    echo "== $s ($set, $res)"
    "$TRAIN" --data "$scene" --steps "$STEPS" --eval-every "$STEPS" --max-gaussians "$CAP" --holdout 8 $EXTRA \
        --out "$dir/scene.ply" --save-eval "$dir/renders" > "$dir/train.log" 2>&1 || { echo "$s: training failed"; tail -5 "$dir/train.log"; continue; }
    grep -E "eval psnr|trained" "$dir/train.log" | tail -2
    python3 scripts/score_renders.py --renders "$dir/renders" --gt "$scene/images" --json "$dir/scores.json" || continue
    python3 - "$s" "$set" "$dir" "$STEPS" >> "$OUT/results.jsonl" <<'PY'
import json, re, sys
s, ds, d, steps = sys.argv[1:]
log = open(f"{d}/train.log").read()
t = re.findall(r"trained \d+ steps in ([\d.]+)s", log)
ev = re.findall(r"eval psnr ([\d.]+)\s+ssim ([\d.]+)", log)
g = re.findall(r"gaussians (\d+)", log)
m = json.load(open(f"{d}/scores.json"))["mean"]
print(json.dumps({"scene": s, "dataset": ds, "steps": int(steps), **m,
                  "float_psnr": float(ev[-1][0]) if ev else None, "float_ssim": float(ev[-1][1]) if ev else None,
                  "gaussians": int(g[-1]) if g else None, "train_s": float(t[-1]) if t else None}))
PY
done

python3 - "$OUT/results.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
paper = {"mipnerf360": (27.21, 0.815, 0.214), "tandt": (23.14, 0.841, 0.183), "db": (29.41, 0.903, 0.243)}
print("| Scene | PSNR | SSIM | LPIPS | Gaussians | Train s |\n|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['scene']} | {r['psnr']:.2f} | {r['ssim']:.3f} | {r['lpips']:.3f} | {r['gaussians']/1e6:.2f}M | {r['train_s']:.0f} |")
print("\n| Dataset | Scenes | PSNR | SSIM | LPIPS | 3DGS paper |\n|---|---|---|---|---|---|")
for ds, p in paper.items():
    rs = [r for r in rows if r["dataset"] == ds]
    if rs:
        m = {k: sum(r[k] for r in rs) / len(rs) for k in ("psnr", "ssim", "lpips")}
        print(f"| {ds} | {len(rs)} | {m['psnr']:.2f} | {m['ssim']:.3f} | {m['lpips']:.3f} | {p[0]:.2f} / {p[1]:.3f} / {p[2]:.3f} |")
PY
