//! Recordings: rosbag2 files, or the EuRoC directory layout.
//!
//! Unlike `visloc_io::euroc::read_euroc_dataset_dir`, one camera is enough and
//! neither the IMU nor the `sensor.yaml` files have to be there: a recording
//! somebody asks about is often incomplete.

use std::path::{Path, PathBuf};

use crate::bag::{self, BagImage, TopicSelection};
use crate::calibration::CameraCalibration;
use nalgebra::Vector3;
use visloc_io::euroc::{read_euroc_image_manifest, read_euroc_imu_csv, EurocError};

#[derive(Debug, thiserror::Error)]
pub enum RecordingError {
    #[error(
        "{0} is no recording: expected a rosbag2 (.mcap or .db3 files), or cam0/data.csv in it or \
         in its mav0 directory"
    )]
    NotARecording(PathBuf),
    #[error("{path}: {message}")]
    Bag { path: PathBuf, message: String },
    #[error(transparent)]
    Read(#[from] EurocError),
}

/// Where to read an image.
#[derive(Debug, Clone, PartialEq)]
pub enum ImageSource {
    File(PathBuf),
    Bag(BagImage),
}

/// One camera's images, in file order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CameraStream {
    /// `cam0`, `cam1`, ...
    pub name: String,
    /// Its topic in a bag, else empty.
    pub topic: String,
    /// Nanoseconds, as recorded.
    pub timestamps: Vec<i64>,
    /// One per timestamp.
    pub images: Vec<ImageSource>,
    /// From a bag's `CameraInfo` messages.
    pub info: Option<CameraCalibration>,
}

/// One IMU sample as recorded: nominally rad/s and m/s².
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuSample {
    /// Nanoseconds, as recorded.
    pub timestamp: i64,
    pub gyro: Vector3<f64>,
    pub accel: Vector3<f64>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Recording {
    /// The bag, or the directory holding `cam0`, `imu0`, ...
    pub root: PathBuf,
    pub cameras: Vec<CameraStream>,
    /// Empty without an IMU.
    pub imu: Vec<ImuSample>,
    /// The IMU's topic in a bag, or its gyroscope's and its accelerometer's.
    pub imu_topics: Vec<String>,
    /// The accelerometer's own times when it has a topic of its own; `imu`
    /// then holds it interpolated at the gyroscope's.
    pub accel_timestamps: Vec<i64>,
    /// Topics whose messages carry no capture time.
    pub unstamped: Vec<String>,
    /// The bag ends early or is damaged.
    pub truncated: bool,
}

impl Recording {
    /// Reads a rosbag2 (its directory or one of its files), choosing the
    /// topics itself, or a EuRoC-layout directory: the one holding `mav0` or
    /// `mav0` itself.
    pub fn open(path: &Path) -> Result<Self, RecordingError> {
        Self::open_topics(path, &TopicSelection::default())
    }

    /// [`Self::open`] with a say in a bag's topics.
    pub fn open_topics(dir: &Path, topics: &TopicSelection) -> Result<Self, RecordingError> {
        if let Some(files) = bag::files(dir) {
            return bag::open(dir, &files, topics);
        }
        let root = [dir.join("mav0"), dir.to_path_buf()]
            .into_iter()
            .find(|root| root.join("cam0/data.csv").is_file())
            .ok_or_else(|| RecordingError::NotARecording(dir.to_path_buf()))?;
        let mut cameras = Vec::new();
        for index in 0.. {
            let name = format!("cam{index}");
            let manifest = root.join(&name).join("data.csv");
            if !manifest.is_file() {
                break;
            }
            let entries = read_euroc_image_manifest(&manifest)?;
            let images = root.join(&name).join("data");
            cameras.push(CameraStream {
                name,
                topic: String::new(),
                info: None,
                timestamps: entries
                    .iter()
                    .map(|e| e.timestamp_nanoseconds as i64)
                    .collect(),
                images: entries
                    .iter()
                    .map(|e| ImageSource::File(images.join(&e.filename)))
                    .collect(),
            });
        }
        let imu_csv = root.join("imu0/data.csv");
        let imu = if imu_csv.is_file() {
            read_euroc_imu_csv(&imu_csv)?
                .into_iter()
                .map(|s| ImuSample {
                    timestamp: s.timestamp_nanoseconds as i64,
                    gyro: s.gyro,
                    accel: s.accel,
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            root,
            cameras,
            imu,
            ..Default::default()
        })
    }
}

/// Seconds between two nanosecond timestamps.
pub(crate) fn seconds(from: i64, to: i64) -> f64 {
    to.saturating_sub(from) as f64 * 1e-9
}

pub(crate) fn median(values: &mut [f64]) -> f64 {
    quantile(values, 0.5)
}

/// The `q` quantile, `NaN` without values.
pub(crate) fn quantile(values: &mut [f64], q: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let index = ((values.len() - 1) as f64 * q).round() as usize;
    *values.select_nth_unstable_by(index, f64::total_cmp).1
}
