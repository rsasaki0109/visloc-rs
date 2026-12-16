//! [`PeopleTask`]: people tracked from the camera and placed in the map, as
//! `visloc_people_node` does it ([`visloc_map_localize::people`]).

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::Mutex;

use cu29::prelude::*;
use cu29::reflect::TypePath;
use serde::Deserialize;
use visloc_basalt::BasaltCalibration;
use visloc_core::geometry::SE3;
use visloc_map_localize::load_basalt_map;
use visloc_map_localize::people::{ground_from_map, PeopleConfig, PeoplePerception, Person};
use visloc_objects::yolox::YoloxConfig;
use visloc_objects::{Detection, ObjectDetector, RgbImage, TrackedObject, YoloxOnnxDetector};

use super::{bool_or_int, config_error, task_config};
use crate::msgs::{CameraFrame, GrayImage16, MapPose, PeopleInMap, PersonInMap};
use crate::worker::LatestWorker;

/// [`PeopleTask`]'s keys, named as `visloc_people_node`'s parameters.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PeopleTaskConfig {
    /// Detector model ([`YoloxPeopleTask`]: a YOLOX ONNX model;
    /// `ORT_DYLIB_PATH` names the ONNX Runtime library).
    pub model: Option<PathBuf>,
    /// The model's input size: 416 (YOLOX nano, tiny) or 640 (s, m, l, x).
    pub input_size: usize,
    /// Basalt calibration JSON (camera 0 and `T_imu_cam`). Required.
    pub calibration: Option<PathBuf>,
    /// Saved map directory: the floor from its points.
    pub map: Option<PathBuf>,
    /// Without `map`: the camera's height above the floor (m).
    pub camera_height_m: Option<f64>,
    pub min_score: f64,
    /// Keep boxes cut only by the top of the image. Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub keep_head_cut: bool,
    pub body_radius_m: f64,
    pub reid_forget_s: f64,
    pub reid_gate_m: f64,
    /// People placed shorter than this are dropped, unless the box is cut at
    /// the top (0: none).
    pub min_height_m: f64,
    /// People placed taller than this are dropped (0: none).
    pub max_height_m: f64,
    /// Detect in every N-th frame (the detector takes a while).
    pub detect_every: usize,
    /// The map pose used is within this of the image's stamp (ms).
    pub max_pose_gap_ms: f64,
    /// An image waits for its map pose (a map pose at or after its stamp)
    /// until frames this much later (sensor time, ms) have come.
    pub pose_wait_ms: f64,
    /// Detect on its own thread, so that the graph's cycle does not wait
    /// for the detector. Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub threaded: bool,
}

impl Default for PeopleTaskConfig {
    fn default() -> Self {
        let people = PeopleConfig::default();
        Self {
            model: None,
            input_size: 416,
            calibration: None,
            map: None,
            camera_height_m: None,
            min_score: people.min_score,
            keep_head_cut: people.keep_head_cut,
            body_radius_m: people.body_radius_m,
            reid_forget_s: people.reid_forget_s,
            reid_gate_m: people.reid_gate_m,
            min_height_m: people.min_height_m,
            max_height_m: people.max_height_m,
            detect_every: 1,
            max_pose_gap_ms: 60.0,
            pose_wait_ms: 300.0,
            threaded: false,
        }
    }
}

impl PeopleTaskConfig {
    pub fn people_config(&self) -> PeopleConfig {
        PeopleConfig {
            min_score: self.min_score,
            keep_head_cut: self.keep_head_cut,
            camera_height_m: self.camera_height_m,
            body_radius_m: self.body_radius_m,
            reid_forget_s: self.reid_forget_s,
            reid_gate_m: self.reid_gate_m,
            min_height_m: self.min_height_m,
            max_height_m: self.max_height_m,
            ..PeopleConfig::default()
        }
    }
}

/// A person detector a [`PeopleTask`] builds from its configuration.
///
/// Copper names its tasks' types (`cu29::reflect::TypePath`), so the
/// detector does too; implement `type_path` and `short_type_path`, as
/// [`YoloxPeople`] does.
pub trait PeopleDetector: ObjectDetector + TypePath + Send + Sized + 'static {
    fn from_config(config: &PeopleTaskConfig) -> Result<Self, String>;
}

/// YOLOX through ONNX Runtime (`visloc_objects::YoloxOnnxDetector`), the
/// detector of `visloc_people_node`. Without this crate's `people` feature,
/// it fails to load (`visloc_objects`' `onnx-inference` is off).
pub struct YoloxPeople(pub YoloxOnnxDetector);

impl ObjectDetector for YoloxPeople {
    type Error = <YoloxOnnxDetector as ObjectDetector>::Error;

    fn detect(&mut self, image: &RgbImage) -> Result<Vec<Detection>, Self::Error> {
        self.0.detect(image)
    }
}

impl TypePath for YoloxPeople {
    fn type_path() -> &'static str {
        "visloc_copper::tasks::YoloxPeople"
    }

    fn short_type_path() -> &'static str {
        "YoloxPeople"
    }
}

impl PeopleDetector for YoloxPeople {
    fn from_config(config: &PeopleTaskConfig) -> Result<Self, String> {
        let model = config
            .model
            .as_ref()
            .ok_or("`model` is required (a YOLOX ONNX model)")?;
        YoloxOnnxDetector::load_from_path(
            model,
            YoloxConfig {
                input_width: config.input_size,
                input_height: config.input_size,
                ..YoloxConfig::default()
            },
        )
        .map(Self)
        .map_err(|error| format!("{}: {error}", model.display()))
    }
}

/// Diagnostics of a [`PeopleTask`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PeopleCounters {
    /// Frames in, frames run through the detector, those placed with a map
    /// pose, those dropped without one, and people placed.
    pub frames: u64,
    pub detected: u64,
    pub placed_images: u64,
    pub without_pose: u64,
    pub people: u64,
    /// With `threaded`: picked frames replaced by a newer pick while the
    /// detector was busy (never detected).
    pub superseded: u64,
}

/// Tracking and placement without a detector: the detections come from
/// the task's detector, inline or on the worker.
struct Detached;

impl ObjectDetector for Detached {
    type Error = std::convert::Infallible;

    fn detect(&mut self, _image: &RgbImage) -> Result<Vec<Detection>, Self::Error> {
        Ok(Vec::new())
    }
}

/// A detector's result for the image at a stamp.
type Detected = (i64, Result<Vec<Detection>, String>);

/// Where detection runs.
enum Detecting<D> {
    Inline(D),
    Worker(LatestWorker<(i64, RgbImage), Detected>),
}

fn run_detector<D: ObjectDetector>(
    detector: &mut D,
    image: &RgbImage,
) -> Result<Vec<Detection>, String> {
    detector
        .detect(image)
        .map_err(|error| format!("detector: {error}"))
}

struct PeopleState<D> {
    perception: PeoplePerception<Detached>,
    detecting: Detecting<D>,
    /// Map poses of the last 5 s, by stamp.
    poses: BTreeMap<i64, SE3>,
    /// Tracked images waiting for their map pose, oldest first.
    pending: VecDeque<(i64, Vec<TrackedObject>)>,
    newest_frame_ns: i64,
    counters: PeopleCounters,
}

/// `visloc_people_node` as a Copper task: camera-0 images go through a
/// person detector and ByteTrack, and each tracked person is placed on the
/// floor with the body's pose in the map (`MapPose`, from
/// [`super::MapLocalizeTask`] or [`super::MapLocalizeFusionTask`]) at the
/// image's stamp. The floor is found in the saved map (`map`) or set by the
/// camera's height (`camera_height_m`). People keep their IDs in the map
/// over image track changes.
///
/// Inputs: [`CameraFrame`], [`MapPose`]. Output: [`PeopleInMap`], one image
/// per cycle, once the map pose at its stamp has come (the map pose usually
/// comes after the image); an image with no map pose within
/// `max_pose_gap_ms` once `pose_wait_ms` have passed is dropped. Detection
/// runs inline, or with `threaded` on its own thread: a frame picked while
/// the detector is busy waits, replaced by any newer pick, and tracking and
/// placement follow when its detections come back (threaded output depends
/// on timing, so it is not replayed identically from a log). The detector is the type parameter: [`YoloxPeopleTask`]
/// for YOLOX (the crate's `people` feature), or any [`PeopleDetector`].
///
/// Configuration: [`PeopleTaskConfig`].
#[derive(Reflect)]
#[reflect(from_reflect = false, no_field_bounds)]
pub struct PeopleTask<D: PeopleDetector> {
    #[reflect(ignore)]
    state: Mutex<PeopleState<D>>,
    detect_every: usize,
    max_gap_ns: i64,
    wait_ns: i64,
}

/// [`PeopleTask`] with YOLOX (ONNX Runtime): `visloc_people_node`.
pub type YoloxPeopleTask = PeopleTask<YoloxPeople>;

impl<D: PeopleDetector> Freezable for PeopleTask<D> {}

impl<D: PeopleDetector> PeopleTask<D> {
    /// Builds the task outside a Copper runtime: the calibration, the floor
    /// and the detector.
    pub fn open(config: &PeopleTaskConfig) -> Result<Self, String> {
        let detector = D::from_config(config)?;
        Self::with_detector(detector, config)
    }

    /// As [`Self::open`], with a detector built elsewhere.
    pub fn with_detector(detector: D, config: &PeopleTaskConfig) -> Result<Self, String> {
        if config.detect_every == 0 {
            return Err("`detect_every` must be at least 1".into());
        }
        if !(config.max_pose_gap_ms >= 0.0 && config.pose_wait_ms >= 0.0) {
            return Err("`max_pose_gap_ms` and `pose_wait_ms` must not be negative".into());
        }
        let path = config
            .calibration
            .as_ref()
            .ok_or("`calibration` is required (Basalt calibration JSON)")?;
        let calibration = std::fs::read_to_string(path)
            .map_err(|error| error.to_string())
            .and_then(|json| BasaltCalibration::from_json_str(&json).map_err(|e| e.to_string()))
            .map_err(|error| format!("{}: {error}", path.display()))?;
        let ground = match &config.map {
            Some(dir) => {
                Some(ground_from_map(&load_basalt_map(dir)?.map).ok_or_else(|| {
                    format!("{}: no floor found in the map's points", dir.display())
                })?)
            }
            None if config.camera_height_m.is_some() => None,
            None => return Err("`map` or `camera_height_m` is required (the floor)".into()),
        };
        let detecting = if config.threaded {
            let mut detector = detector;
            let worker =
                LatestWorker::spawn("visloc-people", move |(stamp, image): (i64, RgbImage)| {
                    (stamp, run_detector(&mut detector, &image))
                })
                .map_err(|error| format!("detector thread: {error}"))?;
            Detecting::Worker(worker)
        } else {
            Detecting::Inline(detector)
        };
        Ok(Self {
            state: Mutex::new(PeopleState {
                detecting,
                perception: PeoplePerception::new(
                    Detached,
                    calibration,
                    ground,
                    config.people_config(),
                ),
                poses: BTreeMap::new(),
                pending: VecDeque::new(),
                newest_frame_ns: i64::MIN,
                counters: PeopleCounters::default(),
            }),
            detect_every: config.detect_every,
            max_gap_ns: (config.max_pose_gap_ms * 1e6) as i64,
            wait_ns: (config.pose_wait_ms * 1e6) as i64,
        })
    }

    pub fn counters(&self) -> PeopleCounters {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .counters
    }

    /// One cycle: the frame is detected and tracked (if picked), the map
    /// pose kept, and the oldest waiting image placed once it can be.
    pub fn feed(
        &mut self,
        frame: Option<&CameraFrame>,
        map_pose: Option<&MapPose>,
    ) -> Result<Option<PeopleInMap>, String> {
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some(pose) = map_pose {
            state.poses.insert(pose.stamp_ns, pose.se3());
            while state
                .poses
                .first_key_value()
                .is_some_and(|(&t, _)| t < pose.stamp_ns - 5_000_000_000)
            {
                state.poses.pop_first();
            }
        }
        let mut detected = Vec::new();
        if let Some(frame) = frame {
            let index = state.counters.frames;
            state.counters.frames += 1;
            state.newest_frame_ns = state.newest_frame_ns.max(frame.stamp_ns);
            if index.is_multiple_of(self.detect_every as u64) {
                let image = rgb_image(&frame.left)?;
                match &mut state.detecting {
                    Detecting::Inline(detector) => {
                        detected.push((frame.stamp_ns, run_detector(detector, &image)));
                    }
                    Detecting::Worker(worker) => worker.offer((frame.stamp_ns, image)),
                }
            }
        }
        if let Detecting::Worker(worker) = &mut state.detecting {
            detected.extend(worker.poll());
            state.counters.superseded = worker.superseded();
        }
        state.track(detected)?;
        Ok(self.place_next(false))
    }

    /// Waits for the detector (the frame in flight and the one waiting),
    /// then places every image still waiting for its map pose with the
    /// poses that came (end of a recording; tests).
    pub fn finish(&mut self) -> Result<Vec<PeopleInMap>, String> {
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Detecting::Worker(worker) = &mut state.detecting {
            let detected = worker.finish();
            state.counters.superseded = worker.superseded();
            state.track(detected)?;
        }
        Ok(std::iter::from_fn(|| self.place_next(true)).collect())
    }

    /// The oldest image waiting for its map pose, once the pose has come
    /// (the newest pose is at or after its stamp) or it has waited long
    /// enough (or `flush`).
    fn place_next(&mut self, flush: bool) -> Option<PeopleInMap> {
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        while let Some(&(stamp, _)) = state.pending.front() {
            let newest = state.poses.last_key_value().map(|(&t, _)| t);
            let waited = flush || state.newest_frame_ns.saturating_sub(stamp) > self.wait_ns;
            if newest.is_none_or(|t| t < stamp) && !waited {
                return None;
            }
            let Some((stamp, tracked)) = state.pending.pop_front() else {
                break;
            };
            let before = state.poses.range(..=stamp).next_back();
            let after = state.poses.range(stamp..).next();
            let pose = [before, after]
                .into_iter()
                .flatten()
                .min_by_key(|(&t, _)| (t - stamp).abs())
                .filter(|(&t, _)| (t - stamp).abs() <= self.max_gap_ns)
                .map(|(_, pose)| pose.clone());
            let Some(pose) = pose else {
                state.counters.without_pose += 1;
                continue;
            };
            let placed = state.perception.place(stamp, &tracked, &pose);
            state.counters.placed_images += 1;
            state.counters.people += placed.len() as u64;
            return Some(PeopleInMap {
                stamp_ns: stamp,
                people: placed.iter().map(person_msg).collect(),
            });
        }
        None
    }
}

impl<D> PeopleState<D> {
    /// Tracks detected images (in time order) and queues them for placement.
    fn track(&mut self, detected: Vec<Detected>) -> Result<(), String> {
        for (stamp, detections) in detected {
            let tracked = self.perception.track(&detections?);
            self.counters.detected += 1;
            self.pending.push_back((stamp, tracked));
        }
        Ok(())
    }
}

/// Basalt's 16-bit gray (8 bits shifted left by 8) as the detector's RGB.
fn rgb_image(image: &GrayImage16) -> Result<RgbImage, String> {
    let gray: Vec<u8> = image.pixels.iter().map(|v| (v >> 8) as u8).collect();
    RgbImage::from_gray(image.width as usize, image.height as usize, &gray)
        .map_err(|error| format!("image: {error:?}"))
}

fn person_msg(person: &Person) -> PersonInMap {
    PersonInMap {
        id: person.id,
        track_id: person.track_id,
        position: person.foot.coords.into(),
        height: person.height,
        distance: person.distance,
        score: person.score,
    }
}

impl<D: PeopleDetector> CuTask for PeopleTask<D> {
    type Resources<'r> = ();
    type Input<'m> = input_msg!('m, CameraFrame, MapPose);
    type Output<'m> = output_msg!(PeopleInMap);

    fn new(config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        let config: PeopleTaskConfig = task_config("PeopleTask", config)?;
        Self::open(&config).map_err(|error| config_error("PeopleTask", error))
    }

    fn process(
        &mut self,
        _ctx: &CuContext,
        input: &Self::Input<'_>,
        output: &mut Self::Output<'_>,
    ) -> CuResult<()> {
        let (frame, map_pose) = *input;
        match self
            .feed(frame.payload(), map_pose.payload())
            .map_err(|error| config_error("PeopleTask", error))?
        {
            Some(people) => output.set_payload(people),
            None => output.clear_payload(),
        }
        Ok(())
    }
}

/// [`PeopleCsvSink`]'s key.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PeopleCsvSinkConfig {
    /// Output file. Required.
    pub path: Option<PathBuf>,
}

/// Writes every person placed as a CSV line, the columns of
/// `visloc_people_node --record` (`object_id,class_id,timestamp_ns,x,y,z,
/// height,distance`, for `scripts/evaluate_people_tracking.py`).
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct PeopleCsvSink {
    #[reflect(ignore)]
    writer: std::io::BufWriter<std::fs::File>,
    images: u64,
    people: u64,
}

impl Freezable for PeopleCsvSink {}

impl PeopleCsvSink {
    /// Images with people placed, and people written.
    pub const fn counts(&self) -> (u64, u64) {
        (self.images, self.people)
    }
}

impl CuSinkTask for PeopleCsvSink {
    type Resources<'r> = ();
    type Input<'m> = input_msg!(PeopleInMap);

    fn new(config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        use std::io::Write as _;
        let config: PeopleCsvSinkConfig = task_config("PeopleCsvSink", config)?;
        let path = config
            .path
            .ok_or_else(|| config_error("PeopleCsvSink", "`path` is required"))?;
        let error = |error: std::io::Error| {
            config_error("PeopleCsvSink", format!("{}: {error}", path.display()))
        };
        let mut writer = std::io::BufWriter::new(std::fs::File::create(&path).map_err(error)?);
        writeln!(
            writer,
            "object_id,class_id,timestamp_ns,x,y,z,height,distance"
        )
        .map_err(error)?;
        Ok(Self {
            writer,
            images: 0,
            people: 0,
        })
    }

    fn process(&mut self, _ctx: &CuContext, input: &Self::Input<'_>) -> CuResult<()> {
        use std::io::Write as _;
        let Some(people) = input.payload() else {
            return Ok(());
        };
        if !people.people.is_empty() {
            self.images += 1;
        }
        for p in &people.people {
            let [x, y, z] = p.position;
            writeln!(
                self.writer,
                "{},0,{},{x:.4},{y:.4},{z:.4},{:.3},{:.3}",
                p.id, people.stamp_ns, p.height, p.distance
            )
            .map_err(|error| config_error("PeopleCsvSink", error))?;
            self.people += 1;
        }
        Ok(())
    }

    fn stop(&mut self, _ctx: &CuContext) -> CuResult<()> {
        use std::io::Write as _;
        self.writer
            .flush()
            .map_err(|error| config_error("PeopleCsvSink", error))
    }
}
