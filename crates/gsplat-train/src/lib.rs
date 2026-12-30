//! 3D Gaussian Splatting training and evaluation for visloc-rs.
//!
//! Stage 3 of `docs/rust_3dgs_plan.md`. This crate holds what the trainer and
//! the benchmark harness share:
//!
//! - [`dataset`]: a COLMAP model plus its images, split into train / eval views
//!   the same way brush and the Inria code do (sort by image name, every Nth
//!   view is held out).
//! - [`metrics`]: image-quality metrics (PSNR) computed on display-space RGB in
//!   `[0, 1]`, the space 3DGS trainers optimise in.
//! - [`init`]: initial gaussians from coloured SfM points.
//! - [`densify`]: Inria-style clone / split / prune on the host.
//! - [`equirect`]: 360° panorama detection and cube faces cut from them.
//! - [`dual_fisheye`]: pinhole faces cut from an Insta360's two lenses.
//! - `masks` (feature `euroc`): per-image masks that keep SIFT keypoints off an
//!   operator or a monopod.
//! - `people` (feature `people`): those masks for the people in the images.
//! - `trainer` (feature `trainer`, part of `gpu`): the on-device training loop.
//! - `mesh` (feature `gpu`): TSDF fusion of rendered depth + surface nets.
//!
//! Scoring every method's splat with the same renderer, split and metric keeps
//! comparisons (e.g. against brush) apples to apples.

pub mod config;
pub mod dataset;
pub mod densify;
pub mod dual_fisheye;
pub mod equirect;
#[cfg(feature = "euroc")]
pub mod euroc;
pub mod init;
pub mod live_view;
#[cfg(any(feature = "trainer", feature = "host-loss"))]
pub mod loss;
#[cfg(feature = "euroc")]
pub mod masks;
#[cfg(feature = "mesh")]
pub mod mesh;
pub mod metrics;
#[cfg(feature = "people")]
pub mod people;
#[cfg(feature = "euroc")]
pub mod photos;
pub mod pose_opt;
pub mod reference;
#[cfg(feature = "trainer")]
pub mod trainer;
#[cfg(any(feature = "euroc", feature = "trainer"))]
pub mod undistort;
pub mod video_frames;
