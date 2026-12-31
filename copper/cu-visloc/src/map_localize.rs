//! Copper-independent core of [`crate::tasks::MapLocalizeTask`]: map
//! localization correcting the VIO into the map frame.
//!
//! The same path as the ROS 2 node `visloc_map_localize_node` (the shared
//! `visloc-map-localize` crate): images are localized in a map saved by
//! `basalt_euroc_online_slam_demo --save-map` (the Basalt mapper's ORB
//! features, Hamming matching, P3P RANSAC), searched around the corrected
//! odometry's prediction once there is one; each fix is paired with the VIO
//! pose at its stamp by [`OdomCorrector`], which keeps the `map -> odom`
//! correction, and every VIO pose is reported in the map frame.
//!
//! Like the node, it localizes every `localize_every`-th image (every image
//! until the first map pose) and only one image at a time: with
//! [`MapLocalizeSession::spawn_worker`] localization runs on its own thread,
//! and an image picked while the worker is busy waits there, replaced by any
//! newer pick.

use std::path::Path;
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use visloc_basalt::RawU16Image;
use visloc_core::geometry::SE3;
use visloc_map_localize::{
    load_basalt_map, Fix, ImageCadence, MapLocalizeOptions, MapLocalizer, Matching, OdomCorrector,
    OdomLookup,
};

use crate::msgs::{se3_arrays, MapFix, MapPose, OdomFix, VioFeedback, VioPose, WheelOdometry};

/// Settings beyond [`MapLocalizeOptions`].
#[derive(Clone, Debug)]
pub struct SessionOptions {
    /// Map camera the images come from (0: the left image of a
    /// [`crate::msgs::CameraFrame`], 1: the right one).
    pub camera: u16,
    /// Localize every N-th image once there is a map pose...
    pub localize_every: u64,
    /// ... and every N-th until then, or within `initial_window_s` of the
    /// first image or the latest localization.
    pub initial_localize_every: u64,
    pub initial_window_s: f64,
    /// How long (camera time) a picked image waits for the VIO pose at its
    /// stamp, the projection search's prior, before it is localized
    /// map-wide without one.
    pub prior_wait_s: f64,
}

impl Default for SessionOptions {
    fn default() -> Self {
        // The ROS 2 node's defaults.
        Self {
            camera: 0,
            localize_every: 5,
            initial_localize_every: 1,
            initial_window_s: 30.0,
            prior_wait_s: 0.3,
        }
    }
}

/// Diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MapLocalizeCounters {
    /// Images localized (attempts).
    pub attempts: u64,
    /// Attempts that gave a full fix (at least `min_inliers`).
    pub fixes: u64,
    pub weak_fixes: u64,
    /// Attempts matched by the projection search around the prior.
    pub projected: u64,
    /// Picked images replaced by a newer pick before they were localized.
    pub superseded: u64,
    /// VIO resets seen (each restarts the correction).
    pub odometry_resets: u64,
}

struct Job {
    stamp_ns: i64,
    image: RawU16Image,
    prior: Option<SE3>,
}

struct Worker {
    tx: Option<SyncSender<Job>>,
    /// In a `Mutex` only to make the task `Sync` (cu29's `reflect` feature
    /// needs it); reached through `get_mut`, never locked.
    rx: Mutex<Receiver<(i64, Fix)>>,
    handle: Option<JoinHandle<()>>,
}

impl Worker {
    /// The fixes finished so far.
    fn finished(&mut self) -> Vec<(i64, Fix)> {
        let rx = self.rx.get_mut().unwrap_or_else(|e| e.into_inner());
        rx.try_iter().collect()
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// The correction, the image cadence and the localizer.
pub struct MapLocalizeSession {
    localizer: Arc<MapLocalizer>,
    corrector: OdomCorrector,
    cadence: ImageCadence,
    options: SessionOptions,
    worker: Option<Worker>,
    waiting: Option<(i64, RawU16Image)>,
    last_reset_count: Option<u32>,
    latest_camera_ns: Option<i64>,
    counters: MapLocalizeCounters,
    /// Recovery requests last reported by [`Self::take_feedback`].
    recover_reported: u32,
    /// Localizations since the last [`Self::take_feedback`].
    map_fixes: Vec<MapFix>,
}

impl MapLocalizeSession {
    /// Loads the map (`<dir>/{map.json, sparse/, landmark_descriptors.txt}`).
    pub fn open(
        map_dir: &Path,
        localize: &MapLocalizeOptions,
        options: SessionOptions,
    ) -> Result<Self, String> {
        let map = load_basalt_map(map_dir)?;
        if let Some(problem) = map.problem() {
            eprintln!("cu-visloc: WARNING: {}: {problem}", map_dir.display());
        }
        let localizer = MapLocalizer::new(map, options.camera, localize)?;
        Ok(Self {
            localizer: Arc::new(localizer),
            corrector: OdomCorrector::new(localize),
            cadence: ImageCadence::new(
                options.localize_every,
                options.initial_localize_every,
                options.initial_window_s,
            ),
            options,
            worker: None,
            waiting: None,
            last_reset_count: None,
            latest_camera_ns: None,
            counters: MapLocalizeCounters::default(),
            recover_reported: 0,
            map_fixes: Vec::new(),
        })
    }

    /// Moves localization to its own thread.
    pub fn spawn_worker(&mut self) -> std::io::Result<()> {
        // A rendezvous channel: a job is handed over only while the worker
        // waits for one, so at most one image is in flight.
        let (tx, jobs) = mpsc::sync_channel::<Job>(0);
        let (fix_tx, rx) = mpsc::channel();
        let localizer = Arc::clone(&self.localizer);
        let handle = std::thread::Builder::new()
            .name("visloc-map-localize".into())
            .spawn(move || {
                for job in jobs {
                    let fix = localizer.localize(&job.image, job.prior.as_ref());
                    if fix_tx.send((job.stamp_ns, fix)).is_err() {
                        return;
                    }
                }
            })?;
        self.worker = Some(Worker {
            tx: Some(tx),
            rx: Mutex::new(rx),
            handle: Some(handle),
        });
        Ok(())
    }

    pub const fn counters(&self) -> MapLocalizeCounters {
        self.counters
    }

    pub const fn camera(&self) -> u16 {
        self.options.camera
    }

    /// Adds a VIO pose (at its camera stamp, so it pairs with the images'
    /// fixes); returns it in the map frame once the correction is set.
    pub fn add_odometry(&mut self, pose: &VioPose) -> Option<MapPose> {
        if self
            .last_reset_count
            .is_some_and(|count| count != pose.reset_count)
        {
            // The VIO restarted in a new world frame: so does the correction.
            self.corrector.reset();
            self.counters.odometry_resets += 1;
        }
        self.last_reset_count = Some(pose.reset_count);
        let (_events, map_pose) = self.corrector.add_odom(pose.camera_stamp_ns, pose.se3());
        map_pose.map(|pose| {
            let (translation, rotation_xyzw) = se3_arrays(&pose.map_from_body);
            let (odom_t, odom_q) = se3_arrays(&pose.map_from_odom);
            MapPose {
                stamp_ns: pose.stamp_ns,
                translation,
                rotation_xyzw,
                map_from_odom_translation: odom_t,
                map_from_odom_rotation_xyzw: odom_q,
                seconds_since_fix: pose.seconds_since_fix,
                metres_since_fix: pose.metres_since_fix,
            }
        })
    }

    /// Adds a reading of the second odometry (wheels), fused with the VIO
    /// and the fixes when [`MapLocalizeOptions::fusion`] is set (ignored
    /// otherwise).
    pub fn add_second_odometry(&mut self, wheel: &WheelOdometry) {
        self.corrector.add_second_odom(wheel.stamp_ns, wheel.se3());
    }

    /// Since the last call, the fixes the correction used (in the VIO's
    /// output frame, at the VIO poses' camera stamps) and every localization
    /// (in the map frame), and the recoveries asked for so far
    /// ([`MapLocalizeOptions::recover_after`]); `None` when none of these
    /// changed.
    pub fn take_feedback(&mut self) -> Option<VioFeedback> {
        let fixes: Vec<OdomFix> = self
            .corrector
            .take_odom_fixes()
            .into_iter()
            .map(|(stamp_ns, odom_from_body)| {
                let (translation, rotation_xyzw) = se3_arrays(&odom_from_body);
                OdomFix {
                    stamp_ns,
                    translation,
                    rotation_xyzw,
                }
            })
            .collect();
        let map_fixes = std::mem::take(&mut self.map_fixes);
        let requests = self.corrector.recovery_requests();
        if fixes.is_empty() && map_fixes.is_empty() && requests == self.recover_reported {
            return None;
        }
        self.recover_reported = requests;
        Some(VioFeedback {
            fixes,
            map_fixes,
            recover_requests: u64::from(requests),
        })
    }

    /// Offers a camera image (camera stamp); localized if the cadence picks
    /// it, now or in a later [`Self::step`].
    pub fn add_image(&mut self, stamp_ns: i64, image: RawU16Image) {
        self.latest_camera_ns = Some(stamp_ns);
        let has_map_pose = self.corrector.latest_map_pose().is_some();
        if self
            .cadence
            .take(stamp_ns, has_map_pose, self.corrector.latest_fix_ns())
            && self.waiting.replace((stamp_ns, image)).is_some()
        {
            self.counters.superseded += 1;
        }
    }

    /// Applies the fixes the worker finished and localizes the waiting image
    /// once its prior is known (or no longer worth waiting for).
    pub fn step(&mut self) {
        let finished: Vec<_> = self
            .worker
            .as_mut()
            .map(|worker| worker.finished())
            .unwrap_or_default();
        for (stamp_ns, fix) in finished {
            self.apply(stamp_ns, &fix);
        }
        let Some((stamp_ns, _)) = &self.waiting else {
            return;
        };
        let stamp_ns = *stamp_ns;
        let prior = match self.corrector.prior(stamp_ns) {
            OdomLookup::Pose(prior) => Some(prior),
            OdomLookup::Unavailable => None,
            OdomLookup::NotYet => {
                let waited_ns = self.latest_camera_ns.unwrap_or(stamp_ns) - stamp_ns;
                if (waited_ns as f64) * 1e-9 < self.options.prior_wait_s {
                    return;
                }
                None
            }
        };
        let (stamp_ns, image) = self.waiting.take().expect("checked above");
        match &self.worker {
            Some(worker) => {
                let job = Job {
                    stamp_ns,
                    image,
                    prior,
                };
                match worker.tx.as_ref().map(|tx| tx.try_send(job)) {
                    Some(Ok(())) => {}
                    // Busy: keep waiting (its prior is looked up again).
                    Some(Err(TrySendError::Full(job))) => {
                        self.waiting = Some((job.stamp_ns, job.image));
                    }
                    // The worker is gone (it panicked): localization stops.
                    Some(Err(TrySendError::Disconnected(_))) | None => {}
                }
            }
            None => {
                let fix = self.localizer.localize(&image, prior.as_ref());
                self.apply(stamp_ns, &fix);
            }
        }
    }

    /// Waits for an image in flight on the worker and applies its fix (end
    /// of a recording; tests).
    pub fn finish(&mut self) {
        if let Some(mut worker) = self.worker.take() {
            worker.tx.take();
            if let Some(handle) = worker.handle.take() {
                let _ = handle.join();
            }
            let finished = worker.finished();
            for (stamp_ns, fix) in finished {
                self.apply(stamp_ns, &fix);
            }
        }
    }

    fn apply(&mut self, stamp_ns: i64, fix: &Fix) {
        self.counters.attempts += 1;
        if fix.matching == Some(Matching::Projection) {
            self.counters.projected += 1;
        }
        if let Some(map_from_body) = &fix.map_from_body {
            self.counters.fixes += 1;
            let (translation, rotation_xyzw) = se3_arrays(map_from_body);
            self.map_fixes.push(MapFix {
                stamp_ns,
                translation,
                rotation_xyzw,
                inliers: fix.inliers as u32,
            });
            self.corrector
                .add_scored_fix(stamp_ns, map_from_body.clone(), fix.inliers);
        } else if let Some(map_from_body) = &fix.weak_map_from_body {
            self.counters.weak_fixes += 1;
            self.corrector
                .add_scored_weak_fix(stamp_ns, map_from_body.clone(), fix.inliers);
        }
    }
}
