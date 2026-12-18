#!/usr/bin/env sh
# RGB-D SLAM on TUM RGB-D sequences with the Basalt port (no ML runtime):
# dense LK tracking, depth as a virtual right camera, stereo visual-only
# odometry, and the online mapper for loop closure and global BA (multi-scale
# keyframe features, depth residuals in the BA), with tracks checked against
# the rigid motion of their depth points. Prints the
# ATE RMSE (evo_ape, SE(3) alignment) of the odometry and of the SLAM
# trajectory per sequence. The settings are the ones compared against
# RTAB-Map in docs/tum_rgbd_vs_rtabmap.md.
#
#   scripts/run_tum_rgbd_basalt.sh /data/rgbd_dataset_freiburg1_desk [...]
#
# Environment: TUM_OUT_DIR (default target/tum_rgbd_basalt), TUM_EXTRA_ARGS
# (appended to the demo's arguments), EVO_APE (default evo_ape).
# Requires: evo (`pip install evo`).
set -eu

if [ "$#" -eq 0 ]; then
    echo "usage: $0 TUM_SEQUENCE_DIR [...]" >&2
    exit 2
fi
out_dir="${TUM_OUT_DIR:-target/tum_rgbd_basalt}"
evo_ape="${EVO_APE:-evo_ape}"

cargo build --release --example basalt_tum_rgbd_slam_demo
for seq_dir in "$@"; do
    name=$(basename "$seq_dir")
    out="$out_dir/$name"
    mkdir -p "$out"
    # shellcheck disable=SC2086
    target/release/examples/basalt_tum_rgbd_slam_demo \
        --tum-dir "$seq_dir" \
        --config configs/basalt/tum_rgbd/tum_rgbd_config.json \
        --out-dir "$out" \
        --mapper \
        --mapper-relative-pose-weight 0.03 \
        --loop-candidates 5 \
        --mapper-pyramid-levels 8 \
        --mapper-depth-std 0.0015 \
        --rigid-track-check \
        ${TUM_EXTRA_ARGS:-} > "$out/run.log" 2>&1
    vo=$("$evo_ape" tum "$seq_dir/groundtruth.txt" "$out/trajectory.tum" -a | awk '/rmse/{print $2}')
    slam=$("$evo_ape" tum "$seq_dir/groundtruth.txt" "$out/trajectory_online.tum" -a | awk '/rmse/{print $2}')
    echo "$name odometry_ate_m=$vo slam_ate_m=$slam"
done
