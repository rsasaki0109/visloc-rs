# Decisions

## Start with Visual Localization

The first implementation uses an existing visual map and estimates query camera pose through 2D-3D matching and PnP RANSAC.

Full SLAM is deliberately out of scope because it would add keyframe policy, loop closure, local mapping, global optimization, and failure recovery before the map-based localization core has been validated.

Online Visual SLAM remains a planned direction. The project keeps the localization core, map types, frame/keyframe types, and tracking pipeline boundaries available so that online mapping can be added incrementally after the map-based localization path is reliable.

## Stateless Core

Geometry, matching, PnP, and RANSAC are implemented as reusable components. Pipeline crates compose these pieces but do not own global state.

## Trait Boundaries

Feature extraction, matching, and pose estimation are trait-oriented so future implementations can replace the initial brute-force matcher and DLT PnP solver without changing map types.

## Public Demo Direction

The near-term public demo should emphasize automotive / robotics sequence localization. That demo shape is easy to understand: a camera moves through a mapped environment, frames are localized against a reusable sparse map, and the estimated pose trajectory is visible.

UAV localization remains an important target, but it benefits more from GNSS, altitude, timestamps, and sensor-fusion hooks. Those should be added as optional priors after the visual localization and tracking demos are strong.

The core library should remain domain-neutral. Automotive and UAV demos should exercise the same map, feature, matching, PnP, tracking, mapping, and fusion interfaces instead of creating domain-specific forks.

## Visual-Inertial Initialisation Direction

VI initialisation lands in stages, not in one large drop. The first stage is the **stationary-window flavour** (`VisualInertialInitializer`): detect a quiet leading IMU segment, then read out `(R_w←b, b_g, b_a)` in closed form, leaving yaw at zero because gravity alone cannot observe it. The first stage ships as a standalone module so callers can validate it against ground truth before the `OnlineSlamPipeline` integration lands. Pipeline integration is a separate, smaller change tracked in [vi_initialization_integration.md](vi_initialization_integration.md).

The second stage — **motion-based initialisation** (ORB-SLAM3's "wait for translation, then run a motion-only optimisation") — recovers yaw and, on monocular pipelines, scale. It is intentionally scheduled after the stationary flavour because it depends on a hot visual frontend and on the keyframe / pose-graph plumbing already in place. Splitting the two stages keeps the first usable on every IMU-carrying dataset, even when no visual frontend is wired up yet, and lets the second be added without churning the public API around the first.

## Deep VO and Loop Closure Direction

Visual odometry should be able to use deep frontends, but the core crates should not depend on one model runtime or ship large weights. Learned keypoints, descriptors, and matchers should enter through the existing feature-extractor and matcher traits, or through a future VO frontend trait that returns frame-to-frame pose priors.

Loop closure is a roadmap goal, but the first milestone should be candidate detection and geometric verification rather than full pose-graph optimization. This keeps the demo honest: the system can show that it recognizes a previously visited place before claiming globally optimized SLAM.

## GPL-Licensed Reference Projects

visloc-rs is MIT OR Apache-2.0. Several projects it learns from are GPL-3.0,
among them the splat studios LichtFeld-Studio and spirula-studio. Code,
shaders and documentation text from a GPL project would bring the GPL with
them, so they are never copied into this repository, not even translated
line by line into Rust. What visloc-rs takes from them is limited to:

- **Ideas and workflows**: which edits a splat editor offers (crop boxes,
  floater selection by opacity and scale, transforms, merges), how a
  single binary chains photos to splat to mesh, watching training
  from a browser over a forwarded port, and taking a video in with
  sampling presets and a blur filter (FeedForward for LichtFeld Studio).
- **Published maths**: what the papers and the file-format specifications
  describe. An implementation is written from the paper or the spec, not
  from the GPL source.
- **Behaviour seen from outside**: what a tool's output looks like, so that
  results can be compared.

Each page that implements such an idea names the project it came from and
its license; see [splat_editing.md](splat_editing.md) and
[photos_to_splat.md](photos_to_splat.md#watching-training-live) and
[photos_to_splat.md](photos_to_splat.md#from-a-video). Dependencies are
checked as before by `cargo deny` (`deny.toml`), which allows only
permissive licenses.
