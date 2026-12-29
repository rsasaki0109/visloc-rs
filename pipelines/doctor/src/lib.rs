//! Finds out why a camera + IMU recording does not work with SLAM.
//!
//! Visual-inertial SLAM fails the same way for many reasons: it drifts off,
//! or resets over and over. Most of those reasons are in the recording or its
//! calibration, and can be measured without running any SLAM:
//!
//! 1. [`Recording::open`] reads a rosbag2 or a EuRoC-layout recording and
//!    [`Calibration`] its `sensor.yaml` files, its
//!    `CameraInfo` messages or a Kalibr result.
//! 2. [`data_checks`] looks at timestamps, rates, gaps and units.
//! 3. [`Observations::measure`] tracks points through a sample of the images.
//! 4. [`calibration_checks`] compares the rotation the images show with the
//!    gyroscope's. That comparison needs no scale, no gravity and no SLAM, and
//!    it exposes an inverted or permuted camera-IMU rotation, a time offset,
//!    wrong gyroscope units and a wrong focal length.
//!
//! [`diagnose`] runs all of them. The `visloc doctor` command prints the
//! [`Report`].
//!
//! [`PhotoProject::open`] and [`diagnose_photos`] do the same for a COLMAP
//! project, to find out why photos were left out.

mod bag;
mod calibration;
mod checks;
mod observations;
mod photos;
mod recording;
mod report;
mod rotation;
mod sqlite;

pub use bag::{BagImage, TopicSelection};
pub use calibration::{Calibration, CalibrationError, CameraCalibration, ImuNoise};
pub use checks::{calibration_checks, data_checks};
pub use observations::{CameraObservations, MeasureOptions, Observations, PointPairs};
pub use photos::{diagnose_photos, PhotoError, PhotoProject};
pub use recording::{CameraStream, ImageSource, ImuSample, Recording, RecordingError};
pub use report::{Finding, Report, Severity};
pub use rotation::{
    camera_rotations, RotationComparison, RotationFit, RotationPair, MIN_ROTATION_PAIRS,
};

/// Runs every check on a recording.
///
/// The images are read only when the timestamps make sense and there is a
/// calibration to check, or when `calibration` is `None`, to judge the images
/// themselves.
pub fn diagnose(
    recording: &Recording,
    calibration: Option<&Calibration>,
    options: &MeasureOptions,
) -> Report {
    let observations = Observations::measure(recording, options);
    diagnose_with(recording, calibration, &observations)
}

/// [`diagnose`] with the images already measured.
pub fn diagnose_with(
    recording: &Recording,
    calibration: Option<&Calibration>,
    observations: &Observations,
) -> Report {
    let mut report = Report::default();
    data_checks(recording, calibration, &mut report);
    observations.checks(calibration, &mut report);
    match calibration {
        Some(calibration) => {
            calibration_checks(recording, calibration, observations, &mut report);
        }
        None => report.skipped(
            "calibration",
            "No calibration to check",
            "the recording has no camera_info or sensor.yaml; give one with --calib",
        ),
    }
    // Values in the wrong unit cannot be compared with the noise's.
    if report.has("gyro-unit") || report.has("accel-unit") {
        report
            .findings
            .retain(|f| !matches!(f.id, "noise" | "noise-too-low" | "noise-too-high"));
    }
    report.sort();
    report
}
