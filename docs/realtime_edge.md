# Real-time field VI-SLAM on few cores

Measured 2026-11-30/12-01 on a 4-core x86 cloud container (AVX2). Cores
are limited with `taskset`, as a stand-in for a small edge computer. No
ARM board was available; the aarch64 build was only checked under qemu
(see the end).

All runs use `basalt_euroc_online_slam_demo` (VIO + online mapper + loop
closure), built for real time:

```bash
RUSTFLAGS="-C target-feature=+avx2,+fma" cargo build --profile release-rt \
  --example basalt_euroc_online_slam_demo \
  --features basalt-lm-workspace-reuse,mimalloc-global,basalt-rt-priority
```

`rtf` is the VIO's real-time factor (1.00 under `--realtime` means it kept
pace). "Mapper lag" is how long a keyframe waits in the mapper's queue
before it is in the map.

## What changed

1. **Mapper matching computes each candidate's matches once.** Every
   loop and temporal candidate ran the mutual brute-force descriptor
   matching three times (gate, RANSAC, output). Each run made two passes
   over the N x M Hamming distances. It now runs once, as one fused pass,
   with an identical result (`mutual_descriptor_matches_fused`, tested
   against the original, ties included).
   - On EuRoC MH_03 with 4 cores the mapper had starved the VIO down to
     rtf 0.83. It is now at 0.97.
   - What remains of the matching cost is mostly RANSAC: 8 ms per
     accepted candidate, about 65 s over MH_03.
2. **`--mapper-threads N`.** The mapper's parallel work (detection,
   matching, RANSAC) used the same rayon pool as the VIO, at normal
   priority. It now runs in its own pool at below-normal priority, so a
   busy mapper falls behind instead of slowing the VIO. With 4 cores and
   `--mapper-threads 1`, rtf goes from 0.97 to 1.20 at the same ATE.
3. **`configs/basalt/variants/field/field_edge_config.json`.** This is the
   field SLAM config with a 70 px feature grid instead of 50, and the
   upstream outlier-filter schedule.
   - VIO compute on one core is 1.7-3x lower: 14-34 ms per frame in every
     environment, against 27-65 ms.
   - Accuracy stays about the same. The geometric-mean ATE ratio over nine
     field runs is 0.98, with snow 1.39 -> 1.60 m, night 2.64 -> 1.77 m,
     and garage 0.63 -> 0.50 m.
   - Fewer keyframes (`vio_max_kfs` 5) would be faster still, but it is
     worse in the forest (night 3.4 m).

4. **BoW candidates are scored from the inverted index.**
   - The index already narrowed the candidates to keyframes sharing a
     visual word with the query. Each one was then scored by looking every
     query word up in that keyframe's word list by linear search. With
     1500 points per keyframe and a map of 2000 keyframes, that is about
     10^9 operations per query.
   - On the FoMo trail the per-packet match time grew from 0.2 to 1.3 s
     over the run.
   - The postings now carry the weights, and scores are summed in the
     same order, so they are bit-identical.
   - Mapper match time on FoMo winter drops from 928 s to 168 s.

## Results

`field_edge_config.json`, `--mapper-threads 1 --realtime`, two cores:

| Sequence | `--match-top-k` | Online ATE | rtf | Mapper lag mean / max | Peak RSS | Full config, 4 cores, offline |
|---|---:|---:|---:|---:|---:|---:|
| EuRoC MH_03 | 5 | 0.025 m | 1.00 | 0.5 / 4.5 s | 393 MB | 0.022 m |
| EuRoC MH_03 | 15 | 0.023 m | 0.95 | 2.6 / 14 s | 484 MB | |
| EuRoC V2_03 | 5 | 0.028 m | 1.00 | 0.07 / 0.4 s | 261 MB | 0.027 m |
| EuRoC V2_03 | 15 | 0.026 m | 1.00 | 0.06 / 0.6 s | 283 MB | |
| UZH-FPV indoor_forward_9 | 5 | 0.040 m | 1.00 | 0.4 / 2.0 s | 341 MB | 0.037 m |
| UZH-FPV indoor_forward_9 | 15 | 0.039 m | 0.98 | 1.8 / 8.3 s | 415 MB | |
| FoMo winter (snow) | 15 | **1.20 m** | 1.00 | 0.2 / 4.0 s | 1.1 GB | 0.99 m |
| FoMo winter (snow) | 5 | 1.68 m | 1.00 | 0.1 / 1.2 s | 966 MB | |
| FoMo night (rain) | 15 | **1.47 m** | 1.00 | 0.2 / 0.7 s | 633 MB | 1.62 m |
| AQUALOC harbor_02 (mono) | 15 | 0.132 m | 1.00 | 0.09 / 0.5 s | 322 MB | 0.045 m |
| AQUALOC harbor_02 (mono) | 5 | 0.218 m | 1.00 | 0.08 / 0.4 s | 291 MB | |

The VIO alone with `field_edge_config.json` gives 1.60 m on the snow run
and 1.77 m on the night run.

- **All five environments run the whole VI-SLAM in real time on two
  cores**, close to the full config's accuracy. The harbor is the
  exception: 0.13 m against 0.045 m.
- **`--match-top-k`:**
  - **Slow vehicles** (forest robot, ROV) need 15 loop candidates to find
    their loops. With 5, the forest falls back to about the VIO's error.
  - **Drones at 20 Hz** make keyframes fast, so on two cores 15 candidates
    leave the VIO just under real time (rtf 0.95-0.98). Use 5 there; it
    costs nothing in accuracy.
- **One core:** the VIO keeps pace (MH_03 rtf 1.12), but the mapper falls
  a minute behind. On one core, run the VIO only (`basalt_euroc_vio_demo`
  with the same config).
- **Before the BoW fix**, the forest was not real time even on 3 cores
  (rtf 0.89, mapper 2 minutes behind). If the mapper's queue (256
  packets) ever fills, the VIO still waits for it. A mapper that drops
  work instead of blocking is still to do, for longer runs or slower
  cores.

## Edge build (aarch64)

```bash
rustup target add aarch64-unknown-linux-gnu
sudo apt-get install gcc-aarch64-linux-gnu
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc \
cargo build --profile release-rt --target aarch64-unknown-linux-gnu \
  --example basalt_euroc_online_slam_demo --example basalt_euroc_vio_demo \
  --features basalt-lm-workspace-reuse,mimalloc-global,basalt-rt-priority
```

- **Build:** it cross-compiles with no code changes (4 MB binary for the
  SLAM demo).
- **Check under qemu:** 300 frames of V2_03 through the VIO match the x86
  run to within 0.7 mm. A 600-frame SLAM run completes with its mapper and
  loop closure.
- **Not checked:** speed on real ARM hardware. A board core (for example
  Cortex-A76 or A78AE) is likely slower than the x86 core used here, so
  measure on the device before relying on the two-core numbers above.
  `--realtime` and the summary line (`rtf`, `lag_mean`, `peak_rss`) give
  the same figures.

## Recommended settings

| Cores | What to run |
|---|---|
| 1 | `basalt_euroc_vio_demo --config field_edge_config.json --static-hold` (VIO only) |
| 2+ | `basalt_euroc_online_slam_demo --config field_edge_config.json --static-hold --mapper-threads 1 --realtime`, with `--match-top-k 15` for slow vehicles (ground robots, ROVs; add the underwater flags) and `--match-top-k 5` for drones |
| 4+ | `field_slam_config.json` (50 px grid) for the last bit of accuracy |
