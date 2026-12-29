//! [`ColmapLocalizeTask`]: single images localized in a COLMAP map, as
//! `visloc_localize_node` does it ([`visloc_map_localize::colmap_localize`]).

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;

use cu29::prelude::*;
use serde::Deserialize;
use visloc_map_localize::colmap_localize::{LocalizeCore, LocalizeOptions, LocalizeOutcome};
use visloc_vision::features::sift::SiftNormalization;

use super::{bool_or_int, config_error, task_config};
use crate::msgs::{se3_arrays, CameraFrame, CameraLocalization, GrayImage16};
use crate::worker::LatestWorker;

/// [`ColmapLocalizeTask`]'s keys, named as `visloc_localize_node`'s
/// parameters.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ColmapLocalizeConfig {
    /// COLMAP model directory (`cameras/images/points3D`, `.bin`, or `.txt`
    /// without `cameras.bin`). Required.
    pub map: Option<PathBuf>,
    /// Landmark descriptor store (`<landmark_id> <floats...>` per line);
    /// unset: descriptors embedded in the map.
    pub descriptors: Option<PathBuf>,
    /// Map camera the images are localized with (unset: the smallest id).
    pub camera_id: Option<u64>,
    /// Which image of the frame: 0 the left, 1 the right (as
    /// `MapLocalizeTask`'s `camera`).
    pub camera: u16,
    /// Localize every N-th frame (SIFT on a full image takes a while).
    pub localize_every: usize,
    pub min_inliers: usize,
    pub ransac_iterations: usize,
    /// PnP inlier threshold (px).
    pub reprojection_threshold: f64,
    /// Descriptor ratio test (<= 0 disables).
    pub ratio: f32,
    pub sift_max_keypoints: usize,
    /// RootSIFT (L1-root) descriptor normalization. Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub sift_root: bool,
    /// Localize on its own thread, so that the graph's cycle does not wait
    /// for it. Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub threaded: bool,
}

impl Default for ColmapLocalizeConfig {
    fn default() -> Self {
        let options = LocalizeOptions::default();
        Self {
            map: None,
            descriptors: None,
            camera_id: None,
            camera: 0,
            localize_every: 1,
            min_inliers: options.config.min_inliers,
            ransac_iterations: options.config.ransac_iterations,
            reprojection_threshold: options.config.reprojection_threshold,
            ratio: options.config.ratio.unwrap_or(0.0),
            sift_max_keypoints: options.sift.max_keypoints,
            sift_root: false,
            threaded: false,
        }
    }
}

impl ColmapLocalizeConfig {
    /// The localization options with these keys applied.
    pub fn options(&self) -> Result<LocalizeOptions, String> {
        if !(self.reprojection_threshold > 0.0 && self.reprojection_threshold.is_finite()) {
            return Err("`reprojection_threshold` must be a positive number".into());
        }
        if self.localize_every == 0 {
            return Err("`localize_every` must be at least 1".into());
        }
        if self.camera > 1 {
            return Err(format!(
                "`camera` is 0 (left) or 1 (right), got {}",
                self.camera
            ));
        }
        let mut options = LocalizeOptions::default();
        options.config.min_inliers = self.min_inliers;
        options.config.ransac_iterations = self.ransac_iterations;
        options.config.reprojection_threshold = self.reprojection_threshold;
        options.config.ratio = (self.ratio > 0.0).then_some(self.ratio);
        options.sift.max_keypoints = self.sift_max_keypoints;
        if self.sift_root {
            options.sift.normalization = SiftNormalization::L1Root;
        }
        Ok(options)
    }
}

/// Diagnostics of a [`ColmapLocalizeTask`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColmapLocalizeCounters {
    /// Frames in, images picked (by `localize_every`), localizations
    /// reported, and those that gave a pose.
    pub frames: u64,
    pub attempts: u64,
    pub reported: u64,
    pub localized: u64,
    /// With `threaded`: picked images replaced by a newer pick while the
    /// worker was busy (never localized).
    pub superseded: u64,
}

/// An image for the worker.
struct LocalizeJob {
    stamp_ns: i64,
    image: GrayImage16,
}

/// `visloc_localize_node` as a Copper task: each picked camera image is
/// localized in a COLMAP map, with no odometry: SIFT on the image (the
/// repository's pure-Rust SIFT), brute-force matching against the map's
/// landmark descriptors, PnP RANSAC. The map's descriptors must come from a
/// compatible extractor (128-D SIFT, L2 or RootSIFT as `sift_root` says).
///
/// Input: [`CameraFrame`]. Output: [`CameraLocalization`] for each image
/// localized (pose or failure), none for frames skipped by
/// `localize_every`. Images are taken as 8-bit intensities shifted left by
/// 8 ([`GrayImage16`]); an image whose size differs from the map camera's
/// is reported as a failure, not rescaled.
///
/// Localization runs inline, or with `threaded` on its own thread: an
/// image picked while the worker is busy waits, replaced by any newer
/// pick, and each localization is output in a later cycle (one per cycle,
/// as they finish). Threaded output depends on timing, so it is not replayed
/// identically from a log.
///
/// Configuration: [`ColmapLocalizeConfig`].
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct ColmapLocalizeTask {
    #[reflect(ignore)]
    core: Arc<LocalizeCore>,
    #[reflect(ignore)]
    worker: Option<LatestWorker<LocalizeJob, CameraLocalization>>,
    /// Localizations not output yet.
    #[reflect(ignore)]
    ready: VecDeque<CameraLocalization>,
    camera: u16,
    localize_every: usize,
    #[reflect(ignore)]
    counters: ColmapLocalizeCounters,
}

impl Freezable for ColmapLocalizeTask {}

impl ColmapLocalizeTask {
    /// Builds the task outside a Copper runtime: loads the map.
    pub fn open(config: &ColmapLocalizeConfig) -> Result<Self, String> {
        let map = config.map.as_ref().ok_or("`map` is required")?;
        let core = LocalizeCore::load(
            map,
            config.descriptors.as_deref(),
            config.camera_id,
            config.options()?,
        )?;
        let core = Arc::new(core);
        let worker = if config.threaded {
            let core = Arc::clone(&core);
            let worker = LatestWorker::spawn("visloc-colmap-localize", move |job: LocalizeJob| {
                from_outcome(job.stamp_ns, &localize(&core, &job.image))
            })
            .map_err(|error| format!("localization thread: {error}"))?;
            Some(worker)
        } else {
            None
        };
        Ok(Self {
            core,
            worker,
            ready: VecDeque::new(),
            camera: config.camera,
            localize_every: config.localize_every,
            counters: ColmapLocalizeCounters::default(),
        })
    }

    pub const fn counters(&self) -> ColmapLocalizeCounters {
        self.counters
    }

    pub fn core(&self) -> &LocalizeCore {
        &self.core
    }

    /// One cycle: localizes the frame if it is picked (inline, or offered
    /// to the worker), and returns the oldest localization not output yet.
    pub fn feed(&mut self, frame: Option<&CameraFrame>) -> Option<CameraLocalization> {
        if let Some(frame) = frame {
            self.take_frame(frame);
        }
        if let Some(worker) = &mut self.worker {
            let finished = worker.poll();
            self.counters.superseded = worker.superseded();
            self.push_ready(finished);
        }
        self.ready.pop_front()
    }

    /// Waits for the worker's images (the one in flight and the one
    /// waiting) and returns every localization not output yet, in order
    /// (end of a recording; tests).
    pub fn finish(&mut self) -> Vec<CameraLocalization> {
        if let Some(mut worker) = self.worker.take() {
            let finished = worker.finish();
            self.counters.superseded = worker.superseded();
            self.push_ready(finished);
        }
        self.ready.drain(..).collect()
    }

    fn take_frame(&mut self, frame: &CameraFrame) {
        let index = self.counters.frames;
        self.counters.frames += 1;
        if !index.is_multiple_of(self.localize_every as u64) {
            return;
        }
        self.counters.attempts += 1;
        let image = match self.camera {
            0 => Some(&frame.left),
            _ => frame.right.as_ref(),
        };
        let localization = match (image, &mut self.worker) {
            (Some(image), Some(worker)) => {
                worker.offer(LocalizeJob {
                    stamp_ns: frame.stamp_ns,
                    image: image.clone(),
                });
                return;
            }
            (Some(image), None) => from_outcome(frame.stamp_ns, &localize(&self.core, image)),
            (None, _) => CameraLocalization {
                stamp_ns: frame.stamp_ns,
                reprojection_error_px: f64::NAN,
                failure: "the frame has no right image".into(),
                rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                ..CameraLocalization::default()
            },
        };
        self.push_ready([localization]);
    }

    fn push_ready(&mut self, localizations: impl IntoIterator<Item = CameraLocalization>) {
        for localization in localizations {
            self.counters.reported += 1;
            self.counters.localized += u64::from(localization.localized);
            self.ready.push_back(localization);
        }
    }
}

/// Basalt's 16-bit convention back to intensities in `[0, 1]`, as 8 bits.
fn localize(core: &LocalizeCore, image: &GrayImage16) -> LocalizeOutcome {
    let pixels: Vec<f32> = image
        .pixels
        .iter()
        .map(|&value| (f32::from(value) / 65280.0).min(1.0))
        .collect();
    core.localize_unit(image.width as usize, image.height as usize, &pixels, None)
}

fn from_outcome(stamp_ns: i64, outcome: &LocalizeOutcome) -> CameraLocalization {
    let (translation, rotation_xyzw) = match &outcome.camera_to_map {
        Some(pose) => se3_arrays(pose),
        None => ([0.0; 3], [0.0, 0.0, 0.0, 1.0]),
    };
    let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
    CameraLocalization {
        stamp_ns,
        localized: outcome.success,
        translation,
        rotation_xyzw,
        feature_count: count(outcome.feature_count),
        match_count: count(outcome.match_count),
        inlier_count: count(outcome.inlier_count),
        reprojection_error_px: outcome.reprojection_error.unwrap_or(f64::NAN),
        failure: outcome.failure.clone().unwrap_or_default(),
    }
}

impl CuTask for ColmapLocalizeTask {
    type Resources<'r> = ();
    type Input<'m> = input_msg!(CameraFrame);
    type Output<'m> = output_msg!(CameraLocalization);

    fn new(config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        let config: ColmapLocalizeConfig = task_config("ColmapLocalizeTask", config)?;
        Self::open(&config).map_err(|error| config_error("ColmapLocalizeTask", error))
    }

    fn process(
        &mut self,
        _ctx: &CuContext,
        input: &Self::Input<'_>,
        output: &mut Self::Output<'_>,
    ) -> CuResult<()> {
        match self.feed(input.payload()) {
            Some(localization) => output.set_payload(localization),
            None => output.clear_payload(),
        }
        Ok(())
    }
}
