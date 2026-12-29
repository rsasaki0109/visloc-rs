#!/usr/bin/env bash
# SmallCity (5,822 photos): the visloc-rs mapper vs COLMAP 4.2.1's two mappers
# with every GPU solver COLMAP has, each run to the end.
#
#   bash scripts/benchmark_smallcity_gpu.sh [all|build|data|run|report]
#
# Why: in the earlier GPU run (docs/eth3d_auc_benchmark.md, "On a GPU")
# COLMAP was linked to Ubuntu's Ceres, which has neither CUDA nor cuDSS. Its
# global positioning fell back to the CPU (54 of its minutes), and both COLMAP
# mappers were stopped before they finished. Here COLMAP is linked to a Ceres
# built with CUDA and cuDSS, and any mapper whose log says it fell back to the
# CPU is marked UNFAIR in the report.
#
# The *-caspar runs are the ones to quote: bundle adjustment on COLMAP's GPU
# solver, global positioning on cuDSS. In *-ceres runs COLMAP itself chooses a
# CPU solver for bundle adjustment over more than 4,000 images, by default.
#
# Needs Ubuntu 24.04, root, an NVIDIA GPU (compute capability >= 7.0, i.e. not
# a GTX 10 series; 16 GB or more advised), 48 GB RAM and 60 GB free disk. In a
# container the GPU must be visible to Vulkan too: set
# NVIDIA_DRIVER_CAPABILITIES=all in the pod template (RunPod).
#
# The steps, each skipped if its result is already there:
#   build   CUDA toolkit (if there is no nvcc), cuDSS, Ceres, COLMAP, pycolmap,
#           the visloc-rs tools
#   data    the photos (3 GB zip) and the release's camera poses, then one
#           gsplat_photos front end whose matches feed every mapper
#   run     the mappers, one at a time (RUNS says which)
#   report  a Markdown table: $WORK/report.md
#
# Settings (environment):
#   WORK=/workspace/smallcity   everything is written here
#   RUNS="visloc global-caspar global-ceres incremental-caspar"
#        also available: incremental-ceres (slow)
#   REPEAT=1                    runs per mapper; COLMAP is not deterministic
#   CAP=43200                   seconds before a run is stopped (12 h: a guard
#                               against a hang, not a limit on the comparison)
#   THREADS                     default: every CPU this container may use
#   CUDA_ARCH=native            e.g. 86, to build on a machine without a GPU
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-/workspace/smallcity}"
RUNS="${RUNS:-visloc global-caspar global-ceres incremental-caspar}"
REPEAT="${REPEAT:-1}"
CAP="${CAP:-43200}"
CUDA_ARCH="${CUDA_ARCH:-native}"

# The commit of Ceres' main branch this was tested with: no release has cuDSS.
CERES_COMMIT=03dd8bdad6385b42c2154ab2385dd81566086720
COLMAP_TAG=4.2.1
CUDSS=libcudss-linux-x86_64-1.0.0.35_cuda12-archive
CUDSS_URL="https://developer.download.nvidia.com/compute/cudss/redist/libcudss/linux-x86_64/$CUDSS.tar.xz"
PHOTOS_URL="https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/datasets/full_scenes/small_city.zip"

# nproc ignores a container's CPU quota.
cpus() {
    local n quota period
    n=$(nproc)
    if read -r quota period 2>/dev/null </sys/fs/cgroup/cpu.max && [ "$quota" != max ]; then
        quota=$((quota / period))
        [ "$quota" -ge 1 ] && [ "$quota" -lt "$n" ] && n=$quota
    fi
    echo "$n"
}
THREADS="${THREADS:-$(cpus)}"

PREFIX="$WORK/prefix"
PY="$WORK/venv/bin/python"
say() { echo "== $*"; }
die() { echo "error: $*" >&2; exit 1; }

# fetch URL FILE: resumes; FILE appears only once it is complete.
fetch() {
    [ -f "$2" ] && return
    curl -fL --retry 5 -C - -o "$2.part" "$1"
    mv "$2.part" "$2"
}

build_env() {
    [ -d /usr/local/cuda/bin ] && export PATH="/usr/local/cuda/bin:$PATH"
    export LD_LIBRARY_PATH="$PREFIX/lib:$WORK/$CUDSS/lib:${LD_LIBRARY_PATH:-}"
}

build() {
    [ "$(id -u)" = 0 ] || die "build needs root (apt-get)"
    grep -q 'VERSION_ID="24.04"' /etc/os-release || die "build needs Ubuntu 24.04"
    export DEBIAN_FRONTEND=noninteractive
    say "packages"
    apt-get update -q
    # COLMAP's Dockerfile, minus Qt (no GUI) and libceres-dev (built below).
    apt-get install -y -q build-essential cmake ninja-build git curl unzip time \
        xz-utils gnupg python3-venv python3-dev \
        libboost-program-options-dev libboost-graph-dev libboost-system-dev \
        libeigen3-dev libopenimageio-dev openimageio-tools libmetis-dev \
        libgoogle-glog-dev libgtest-dev libgmock-dev libsqlite3-dev libglew-dev \
        libcgal-dev libsuitesparse-dev libcurl4-openssl-dev libssl-dev \
        libopenblas-dev liblapack-dev \
        libvulkan1 vulkan-tools libglvnd0 libgl1 libegl1 libx11-6 libxext6
    mkdir -p /usr/include/opencv4 # Ubuntu's OpenImageIO config wants it to exist
    build_env
    if ! command -v nvcc >/dev/null; then
        say "CUDA toolkit"
        curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/3bf863cc.pub |
            gpg --dearmor --yes -o /usr/share/keyrings/cuda.gpg
        echo "deb [signed-by=/usr/share/keyrings/cuda.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/ /" \
            >/etc/apt/sources.list.d/cuda.list
        apt-get update -q
        apt-get install -y -q --no-install-recommends cuda-nvcc-12-9 \
            cuda-cudart-dev-12-9 cuda-nvrtc-dev-12-9 cuda-profiler-api-12-9 libcurand-dev-12-9 libnvjitlink-12-9 \
            libcublas-dev-12-9 libcusolver-dev-12-9 libcusparse-dev-12-9
        export PATH="/usr/local/cuda-12.9/bin:$PATH"
        [ -e /usr/local/cuda ] || ln -s /usr/local/cuda-12.9 /usr/local/cuda
        ldconfig
    fi
    nvcc --version | tail -2

    mkdir -p "$WORK/src" "$PREFIX"
    if [ ! -d "$WORK/$CUDSS" ]; then
        say "cuDSS"
        fetch "$CUDSS_URL" "$WORK/src/cudss.tar.xz"
        tar -xJf "$WORK/src/cudss.tar.xz" -C "$WORK"
    fi

    if [ ! -f "$WORK/ceres.ok" ]; then
        say "Ceres with CUDA and cuDSS"
        [ -d "$WORK/src/ceres" ] || git clone -q https://github.com/ceres-solver/ceres-solver "$WORK/src/ceres"
        git -C "$WORK/src/ceres" checkout -q "$CERES_COMMIT"
        git -C "$WORK/src/ceres" submodule update --init --recursive -q
        cmake -S "$WORK/src/ceres" -B "$WORK/src/ceres-build" -GNinja \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
            -DCMAKE_PREFIX_PATH="$WORK/$CUDSS" -DBUILD_SHARED_LIBS=ON \
            -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF \
            -DUSE_CUDA=ON -DWITH_CUDSS=ON
        ninja -C "$WORK/src/ceres-build" -j "$THREADS" install
        # CMake turns a missing solver off without failing.
        local config
        config=$(find "$PREFIX/include/ceres" -name config.h -path '*internal*' | head -1)
        ! grep -qE '^#define CERES_NO_(CUDA|CUDSS)' "$config" ||
            die "Ceres was built without CUDA or cuDSS: see $config"
        touch "$WORK/ceres.ok"
    fi

    if [ ! -f "$WORK/colmap.ok" ]; then
        say "COLMAP $COLMAP_TAG with CUDA and Caspar"
        [ -d "$WORK/src/colmap" ] || git clone -q --depth 1 -b "$COLMAP_TAG" \
            https://github.com/colmap/colmap "$WORK/src/colmap"
        cmake -S "$WORK/src/colmap" -B "$WORK/src/colmap-build" -GNinja \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
            -DCMAKE_PREFIX_PATH="$PREFIX;$WORK/$CUDSS" \
            -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
            -DGUI_ENABLED=OFF -DCUDA_ENABLED=ON -DCASPAR_ENABLED=ON
        ninja -C "$WORK/src/colmap-build" -j "$THREADS" install
        python3 -m venv "$WORK/venv"
        "$WORK/venv/bin/pip" install -q numpy pillow
        CMAKE_PREFIX_PATH="$PREFIX:$WORK/$CUDSS" CMAKE_BUILD_PARALLEL_LEVEL="$THREADS" \
            "$WORK/venv/bin/pip" install -v "$WORK/src/colmap" \
            -C cmake.define.CMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" >"$WORK/pycolmap_build.log" 2>&1 ||
            { tail -40 "$WORK/pycolmap_build.log" >&2; die "pycolmap did not build"; }
        "$PY" - <<'EOF'
import pycolmap
assert pycolmap.has_cuda, "pycolmap has no CUDA"
pycolmap.BundleAdjustmentBackend.CASPAR
print("pycolmap", pycolmap.__version__, "with CUDA and Caspar")
EOF
        touch "$WORK/colmap.ok"
    fi

    say "visloc-rs"
    command -v cargo >/dev/null || [ -x "$HOME/.cargo/bin/cargo" ] ||
        curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
    export PATH="$HOME/.cargo/bin:$PATH"
    (cd "$REPO" &&
        cargo build --release --example colmap_incremental_mapper &&
        cargo build --release -p visloc-gsplat-train --features gpu,euroc --example gsplat_photos)
}

data() {
    mkdir -p "$WORK"
    if [ ! -d "$WORK/photos" ]; then
        say "photos"
        fetch "$PHOTOS_URL" "$WORK/small_city.zip"
        unzip -q -o "$WORK/small_city.zip" 'small_city/camera_calibration/rectified/images/*' -d "$WORK/unzipped"
        mv "$WORK/unzipped/small_city/camera_calibration/rectified/images" "$WORK/photos"
    fi
    [ -f "$WORK/ref_images.txt" ] || {
        "$PY" "$REPO/scripts/score_smallcity_reference.py" fetch "$WORK/ref.part"
        mv "$WORK/ref.part" "$WORK/ref_images.txt"
    }
    if [ ! -f "$WORK/front.ok" ]; then
        say "front end (gsplat_photos: features and matches for every mapper)"
        vulkaninfo --summary 2>/dev/null | grep deviceName | grep -vq llvmpipe ||
            die "Vulkan sees no GPU: start the container with NVIDIA_DRIVER_CAPABILITIES=all"
        # The flags of the earlier SmallCity runs (docs/eth3d_auc_benchmark.md).
        "$REPO/target/release/examples/gsplat_photos" --images "$WORK/photos" \
            --out "$WORK/front" --max-size 1024 --steps 0 --no-mesh --exhaustive-max 600 \
            --window 20 --retrieval 30 --focal 486.97 --no-refine-intrinsics --cpu-sift \
            --no-complete-model >"$WORK/front.log" 2>&1 ||
            { tail -20 "$WORK/front.log" >&2; die "the front end failed"; }
        touch "$WORK/front.ok"
    fi
    if [ ! -f "$WORK/db/verified" ]; then
        say "COLMAP database and match verification (shared by its mappers)"
        "$PY" "$REPO/scripts/benchmark_smallcity_glomap.py" "$WORK/front/port" "$WORK/db" \
            "$THREADS" database >"$WORK/db_stages.jsonl" 2>"$WORK/db.log"
    fi
}

# one NAME DIR: a single mapper run, its log and GNU time in DIR.
one() {
    local name="$1" dir="$2" rc=0 backend
    rm -rf "$dir"
    mkdir -p "$dir"
    local timed=(/usr/bin/time -v -o "$dir/time.txt" timeout "$CAP")
    if [ "$name" = visloc ]; then
        RAYON_NUM_THREADS="$THREADS" "${timed[@]}" \
            "$REPO/target/release/examples/colmap_incremental_mapper" \
            --manifest "$WORK/front/port/manifest.txt" --features-dir "$WORK/front/port/features" \
            --pairs-export "$WORK/front/port/pairs.bin" --out-colmap "$dir/model" --random-seed 0 \
            >"$dir/out.txt" 2>"$dir/log.txt" || rc=$?
    else
        backend=$(echo "${name#*-}" | tr a-z A-Z)
        cp -r "$WORK/db" "$dir/colmap"
        VISLOC_BENCH_BA_BACKEND="$backend" VISLOC_BENCH_BA_GPU=1 "${timed[@]}" \
            "$PY" "$REPO/scripts/benchmark_smallcity_glomap.py" "$WORK/front/port" \
            "$dir/colmap" "$THREADS" "${name%-*}" >"$dir/out.txt" 2>"$dir/log.txt" || rc=$?
        rm -f "$dir/colmap/database.db"
    fi
    echo "$rc" >"$dir/exit"
    echo "$name: exit $rc"
    [ "$rc" = 0 ] || tail -3 "$dir/log.txt"
}

run() {
    local r name dir
    nvidia-smi -L >/dev/null 2>&1 || die "no NVIDIA GPU here"
    {
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
        echo "$THREADS threads, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"
        echo "visloc-rs $(git -C "$REPO" rev-parse --short HEAD), COLMAP $COLMAP_TAG, Ceres ${CERES_COMMIT:0:8}"
    } >"$WORK/machine.txt"
    for r in $(seq 1 "$REPEAT"); do
        for name in $RUNS; do
            dir="$WORK/runs/$name.$r"
            # 124 is the CAP; a run that failed is run again.
            if grep -qsxE '0|124' "$dir/exit"; then echo "$name.$r: already done"; continue; fi
            say "$name (run $r of $REPEAT)"
            one "$name" "$dir"
        done
    done
}

report() {
    "$PY" "$REPO/scripts/report_smallcity_gpu.py" "$WORK" | tee "$WORK/report.md"
}

build_env
case "${1:-all}" in
all) build; data; run; report ;;
build | data | run | report) "$1" ;;
*) sed -n '2,39p' "$0"; exit 2 ;;
esac
