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
5. **`--mapper-catch-up N`: a mapper that is behind catches up instead of
   blocking the VIO.**
   - Every packet must still reach the mapper: its poses and
     marginalization prior keep the pose graph connected. Before, a mapper
     that fell 256 packets behind filled the channel, and the VIO then
     waited on it.
   - With this flag, the mapper thread moves waiting packets into its own
     queue between packets
     (`visloc_basalt::mapper_online::run_mapper_thread_with_catch_up`).
     While more than N wait, it ingests them with `--match-top-k` lowered
     to `--mapper-catch-up-top-k` (default 2). Matching is the mapper's
     main per-packet cost, so it catches up. Off by default.

6. **`--frame-stride N`** processes every Nth camera frame. A skipped
   frame's images are never decoded, and its IMU samples go to the next
   processed frame. A frame's IMU interval is now found by binary search
   instead of a scan of the whole IMU file (`EurocSensorDataset::frame_imu`,
   same samples).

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
| AQUALOC harbor_02 (mono), `field_slam_config.json` | 15 | **0.045 m** | 1.00 | 0.03 / 0.4 s | 381 MB | 0.045 m |
| AQUALOC harbor_02 (mono) | 15 | 0.132 m | 1.00 | 0.09 / 0.5 s | 322 MB | |
| AQUALOC harbor_02 (mono) | 5 | 0.218 m | 1.00 | 0.08 / 0.4 s | 291 MB | |
| AQUALOC harbor_06 (mono), `field_slam_config.json` | 15 | **0.074 m** | 1.00 | 0.08 / 0.5 s | 281 MB | 0.074 m |
| AQUALOC harbor_06 (mono) | 15 | 0.453 m | 1.00 | 0.08 / 0.4 s | 225 MB | |

The VIO alone with `field_edge_config.json` gives 1.60 m on the snow run
and 1.77 m on the night run.

- **All five environments run the whole VI-SLAM in real time on two
  cores**, at about the full config's accuracy.
- **Under water, keep the 50 px grid (`field_slam_config.json`).**
  - The murky mono images have few good corners, and the coarser edge
    grid costs most of the loop-closure gain: harbor_02 0.13 m and
    harbor_06 0.45 m, against 0.045 m and 0.074 m.
  - Mono VIO is light enough that the 50 px grid still runs in real time
    on two cores.
- **`--match-top-k`:**
  - **Slow vehicles** (forest robot, ROV) need 15 loop candidates to find
    their loops. With 5, the forest falls back to about the VIO's error.
  - **Drones at 20 Hz** make keyframes fast, so on two cores 15 candidates
    leave the VIO just under real time (rtf 0.95-0.98). Use 5 there; it
    costs nothing in accuracy.

### The real-time mapper flags on two cores

Re-measured 2026-12-07 with the three mapper flags from
`docs/field_vio_cross_environment.md` (`--mapper-cooldown-factor 0
--num-opt-iter 50 --mapper-propagate-correction`), same setup as above
(two cores, `--mapper-threads 1 --realtime`, plus
`--loop-min-travelled-m 1`). Each pair ran side by side, on cores 0-1 and
2-3:

| Sequence | `--match-top-k` | ATE without / with | rtf | Mapper lag mean / max, without / with | Peak RSS without / with |
|---|---:|---:|---:|---:|---:|
| EuRoC MH_03 | 5 | 0.025 / 0.025 m | 1.00 / 1.00 | 0.15 / 1.0 s, 0.14 / 1.0 s | 400 / 384 MB |
| AQUALOC harbor_02, `field_slam_config.json` | 15 | 0.045 / 0.045 m | 1.00 / 1.00 | 0.04 / 0.5 s, 0.03 / 0.4 s | 382 / 378 MB |
| FoMo night | 15 | 1.47 / 1.48 m | 1.00 / 1.00 | 0.20 / 0.7 s, 0.20 / 0.7 s | 639 / 624 MB |
| FoMo winter | 15 | 1.52 / **1.15 m** | 1.00 / 1.00 | 0.27 / 5.6 s, 0.25 / 2.7 s | 1.9 / 1.3 GB |

- **They cost nothing on two cores.** The VIO keeps pace everywhere, and
  the mapper lag does not grow: the optimization runs in the mapper's own
  low-priority thread.
- **The snow run gains 0.37 m.** The night run, which loses 0.5 m with the
  full config (`field_slam_config.json`, 4 cores), is unchanged with
  `field_edge_config.json` here.

### One core

Since the BoW fix, the whole VI-SLAM also keeps pace on one core.
`field_edge_config.json`, `--mapper-threads 1 --realtime`:

| Sequence | `--match-top-k` | `--mapper-catch-up` | Online ATE | rtf | Mapper lag mean / max | Catch-up packets |
|---|---:|---|---:|---:|---:|---:|
| EuRoC MH_03 | 5 | - | 0.025 m | 1.00 | 2.0 / 11.7 s | |
| EuRoC MH_03 | 5 | 8 | 0.025 m | 1.00 | 0.9 / 4.3 s | 21 / 368 |
| FoMo winter | 15 | - | 1.66 m | 1.00 | 1.0 / 7.1 s | |
| FoMo winter | 15 | 8 | 1.19 m | 1.00 | 0.9 / 7.7 s | 25 / 1077 |

- Loop verification uses a wall-clock-seeded RANSAC, as upstream, so
  online ATE varies between runs. The two forest numbers (1.19 / 1.66 m)
  are within that spread, not an effect of catch-up.

### Slower cores (simulated)

No ARM board was available. A small board's core (for example a Cortex-A76
in a Raspberry Pi 5) is roughly half as fast as the x86 core used here. To
approximate that, the runs below hold the process to half of each core
with a cgroup CFS quota (`scripts/run_with_cpu_quota.sh`):

- pinned to two cores with `taskset`;
- one core's worth of CPU time in total (`cpu.cfs_quota_us` 10000 per
  10000 us period).

This scales compute only. Memory bandwidth and cache, which differ on a
real board, are not modelled.

| Sequence | Settings | rtf | Online ATE | Mapper lag mean / max |
|---|---|---:|---:|---:|
| FoMo winter | edge config, top-k 15 | 0.99 | 1.17 m | 0.4 / 7.0 s |
| AQUALOC harbor_02 | `field_slam_config.json`, top-k 15, mono | 0.98 | 0.045 m | 0.05 / 1.2 s |
| EuRoC MH_03 | edge config, top-k 5 | **0.77** | 0.025 m | 0.4 / 2.6 s |
| EuRoC MH_03 | same, `--frame-stride 2` (10 Hz) | **1.00** | 0.024 m | 0.09 / 1.1 s |
| UZH-FPV indoor_forward_9 | edge config, top-k 5 | **0.79** | 0.040 m | 0.2 / 2.0 s |
| UZH-FPV indoor_forward_9 | same, `--frame-stride 2` | **1.00** | 0.033 m | 0.07 / 0.9 s |
| EuRoC MH_03, one half-speed core | edge config, top-k 5 | 0.52 | 0.025 m | 40 / 84 s |

All runs use `--mapper-threads 1 --mapper-catch-up 8 --realtime`.

- **Slow vehicles stay about real time** on two half-speed cores: the
  forest robot at 9 Hz and the ROV.
- **Drones at 20-30 Hz** need half the frames there: the VIO alone does
  not keep up at 20 Hz.
  - `--frame-stride 2` processes every second frame. It decodes no images
    for skipped frames and carries their IMU over to the next processed
    frame.
  - On MH_03 and the racing drone it costs nothing in accuracy.
- **Exception: violent, blurred motion.** On V2_03 at full core speed,
  `--frame-stride 2` raises the error from 0.028 to 0.085 m: KLT loses
  more tracks over the longer gap.
- **One half-speed core is not enough** for the whole VI-SLAM on a drone.

### Catch-up under overload

To check catch-up as a safety net, the mapper queue was cut to 16 packets
(`--mapper-queue-capacity 16`). The run is EuRoC MH_03 on one core with
`--match-top-k 15`.

| `--mapper-catch-up` | rtf | Online ATE | Mapper lag mean / max | Catch-up packets |
|---|---:|---:|---:|---:|
| - | **0.81** (VIO blocked on the full queue) | 0.023 m | 6.9 / 14.5 s | |
| 4 | **1.00** | 0.023 m | 1.9 / 10.1 s | 184 / 368 |

Without it, the VIO falls behind real time as soon as the queue is full.
With it, the mapper sheds matching work instead and the run keeps pace at
the same accuracy.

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
| 1+ | `basalt_euroc_online_slam_demo --config field_edge_config.json --static-hold --mapper-threads 1 --mapper-catch-up 8 --realtime`, with `--match-top-k 15` for slow ground robots and `--match-top-k 5` for drones |
| 2+, under water (mono + depth) | the same with `--config field_slam_config.json --match-top-k 15 --mono --depth-csv depth.csv --velocity-prior-sigma 0.5` |
| 4+ | `field_slam_config.json` (50 px grid) everywhere, for the last bit of accuracy |

On slower cores (an ARM board), add `--frame-stride 2` for drones whose
camera runs at 20 Hz or more, unless they fly violent, blurred manoeuvres.

On a slower core than the x86 core measured here, check `rtf` and
`lag_mean` in the summary line. If the mapper still lags, lower
`--match-top-k` or `--mapper-catch-up`. If the VIO itself is below real
time, run `basalt_euroc_vio_demo` alone.
