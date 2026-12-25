//! The checks on the sensor data and on the calibration.

use nalgebra::{Matrix3, Matrix4, Point2, Rotation3, Vector3};
use visloc_core::types::Camera;
use visloc_vision::two_view::spherical::epipolar_angle;

use crate::calibration::{rotation_of, Calibration, ImuNoise};
use crate::observations::{Observations, PointPairs};
use crate::recording::{median, quantile, seconds, ImuSample, Recording};
use crate::report::Report;
use crate::rotation::{camera_rotations, RotationComparison, RotationFit, MIN_ROTATION_PAIRS};

const GRAVITY: f64 = 9.81;

/// Timestamps, rates, gaps, units and noise; reads no images.
pub fn data_checks(recording: &Recording, calibration: Option<&Calibration>, report: &mut Report) {
    source(recording, report);
    for camera in &recording.cameras {
        camera_time(&camera.name, &camera.timestamps, report);
    }
    if let [first, second, ..] = &recording.cameras[..] {
        stereo_time(&first.timestamps, &second.timestamps, report);
    }
    if recording.imu.is_empty() {
        report.skipped("imu", "No IMU samples", "the recording has none");
        return;
    }
    let times: Vec<i64> = recording.imu.iter().map(|s| s.timestamp).collect();
    let usable = if recording.accel_timestamps.is_empty() {
        imu_time("IMU", &times, report)
    } else {
        // Both have to be looked at, whatever the first gives.
        let accel = imu_time("Accelerometer", &recording.accel_timestamps, report);
        imu_time("Gyroscope", &times, report) && accel
    };
    overlap(recording, report);
    imu_values(&recording.imu, report);
    if usable {
        gravity(&recording.imu, report);
        if let Some(noise) = calibration.and_then(|c| c.noise) {
            imu_noise(&recording.imu, &noise, report);
        }
    }
}

/// What was read from a bag, and what is wrong with the bag itself.
fn source(recording: &Recording, report: &mut Report) {
    if recording.truncated {
        report.warning(
            "bag-truncated",
            "The bag is cut short or damaged",
            "some of its messages cannot be read; the rest is checked",
            "Stop the recorder with Ctrl-C and let it finish, check the free disk space, and copy \
             the file again if it was copied.",
        );
    }
    if !recording.unstamped.is_empty() {
        report.error(
            "stamps-missing",
            "Messages carry no capture time",
            format!(
                "header.stamp is zero on {}; checked with the recorder's times instead",
                recording.unstamped.join(", ")
            ),
            "Set header.stamp in the driver to the time of capture. Arrival times jitter by \
             milliseconds.",
        );
    }
    let mut topics: Vec<String> = recording
        .cameras
        .iter()
        .filter(|c| !c.topic.is_empty())
        .map(|c| format!("{} is {}", c.name, c.topic))
        .collect();
    if topics.is_empty() {
        return;
    }
    if !recording.imu_topics.is_empty() {
        topics.push(format!("IMU is {}", recording.imu_topics.join(" + ")));
    }
    report.ok("topics", "Topics", topics.join(", "));
}

struct Intervals {
    typical: f64,
    longest: f64,
    backwards: usize,
    repeated: usize,
    /// Intervals longer than 1.5 typical ones.
    gaps: usize,
    /// Samples that would fill those gaps.
    missing: usize,
}

fn intervals(timestamps: &[i64]) -> Option<Intervals> {
    let steps: Vec<f64> = timestamps.windows(2).map(|t| seconds(t[0], t[1])).collect();
    let mut forward: Vec<f64> = steps.iter().copied().filter(|&s| s > 0.0).collect();
    if forward.is_empty() {
        return None;
    }
    // With every other image lost, the median is already a gap.
    let (middle, short) = (median(&mut forward), quantile(&mut forward, 0.1));
    let typical = if short < 0.6 * middle && short > 0.2 * middle {
        short
    } else {
        middle
    };
    let gaps = || steps.iter().filter(|&&s| s > 1.5 * typical);
    Some(Intervals {
        typical,
        longest: forward.iter().copied().fold(0.0, f64::max),
        backwards: steps.iter().filter(|&&s| s < 0.0).count(),
        repeated: steps.iter().filter(|&&s| s == 0.0).count(),
        gaps: gaps().count(),
        missing: gaps()
            .map(|s| (s / typical).round() as usize - 1)
            .sum::<usize>(),
    })
}

/// The unit timestamps are really in when `rate`, read as nanoseconds, is
/// impossible.
fn real_unit(rate: f64, highest: f64) -> Option<(&'static str, &'static str)> {
    if rate <= highest {
        None
    } else if rate / 1e3 <= highest {
        Some(("microseconds", "1000"))
    } else if rate / 1e6 <= highest {
        Some(("milliseconds", "1000000"))
    } else {
        Some(("seconds", "1000000000"))
    }
}

fn order(name: &str, count: usize, t: &Intervals, report: &mut Report) -> bool {
    if t.backwards + t.repeated == 0 {
        return true;
    }
    report.error(
        "timestamps-order",
        format!("{name}: timestamps do not always increase"),
        format!(
            "{} of {count} go back in time, {} repeat the one before",
            t.backwards, t.repeated
        ),
        "Record the sensor's own capture time rather than the arrival time, and sort and \
         deduplicate the samples.",
    );
    false
}

fn camera_time(name: &str, timestamps: &[i64], report: &mut Report) {
    let Some(t) = intervals(timestamps) else {
        report.error(
            "camera-empty",
            format!("{name}: no image sequence"),
            format!("{} images with usable timestamps", timestamps.len()),
            "Check that data.csv lists every image with its capture time.",
        );
        return;
    };
    let rate = 1.0 / t.typical;
    if let Some((unit, factor)) = real_unit(rate, 2000.0) {
        report.error(
            "timestamps-unit",
            format!("{name}: timestamps are not nanoseconds"),
            format!("read as nanoseconds they mean {rate:.0} images per second"),
            format!("They look like {unit}: multiply them by {factor}."),
        );
        return;
    }
    let mut good = order(name, timestamps.len(), &t, report);
    if t.missing * 100 > timestamps.len() || t.longest > (8.0 * t.typical).max(0.3) {
        good = false;
        report.warning(
            "camera-gaps",
            format!("{name}: images are missing"),
            format!(
                "about {} missing in {} gaps, the longest {:.0} ms (normally {:.0} ms)",
                t.missing,
                t.gaps,
                t.longest * 1e3,
                t.typical * 1e3
            ),
            "Look for a full queue or a slow disk while recording: raise the driver's and the \
             recorder's queue sizes, or lower the resolution.",
        );
    }
    if rate < 9.0 {
        good = false;
        report.warning(
            "camera-rate",
            format!("{name}: low frame rate"),
            format!("{rate:.1} images per second"),
            "Record at 15 Hz or more; points are lost between images in fast turns.",
        );
    }
    if good {
        report.ok(
            "camera-time",
            format!("{name} timestamps"),
            format!(
                "{} images at {rate:.1} Hz, {} missing",
                timestamps.len(),
                t.missing
            ),
        );
    }
}

fn stereo_time(first: &[i64], second: &[i64], report: &mut Report) {
    if first.is_empty() || second.is_empty() {
        return;
    }
    let mut sorted = second.to_vec();
    sorted.sort_unstable();
    let mut offsets: Vec<f64> = first
        .iter()
        .map(|&t| {
            let i = sorted.partition_point(|&x| x < t);
            [i.checked_sub(1), Some(i)]
                .into_iter()
                .flatten()
                .filter_map(|i| sorted.get(i))
                .map(|&x| seconds(t, x))
                .min_by(|a, b| a.abs().total_cmp(&b.abs()))
                .unwrap_or(f64::NAN)
        })
        .collect();
    // An image whose partner was lost says nothing about the timing. Two
    // cameras that are half an image apart have no pairs either way.
    let near = 0.4 * intervals(first).map_or(f64::INFINITY, |t| t.typical);
    let paired: Vec<f64> = offsets.iter().copied().filter(|o| o.abs() < near).collect();
    let alone = 1.0 - paired.len() as f64 / offsets.len() as f64;
    if alone < 0.6 {
        offsets = paired;
        if alone > 0.05 {
            report.warning(
                "stereo-unpaired",
                "Many cam0 images have no cam1 image",
                format!("{:.0}% of them", alone * 100.0),
                "Images were lost while recording, or the cameras run at different rates. Many \
                 stereo estimators drop such images, and some stop.",
            );
        }
    }
    let typical = median(&mut offsets);
    let mut sizes: Vec<f64> = offsets.iter().map(|o| o.abs()).collect();
    let worst = quantile(&mut sizes, 0.95);
    if worst > 2e-3 {
        report.warning(
            "stereo-sync",
            "cam0 and cam1 are not taken at the same time",
            format!(
                "cam1 is {:+.1} ms from cam0 (median), 5% of the images by more than {:.1} ms",
                typical * 1e3,
                worst * 1e3
            ),
            "Trigger both cameras together. If they are, give both images of a pair the same \
             timestamp.",
        );
    } else {
        report.ok(
            "stereo-sync",
            "Stereo pairs",
            format!("within {:.2} ms of each other", worst * 1e3),
        );
    }
}

/// Whether the times are good enough to look at the values.
fn imu_time(name: &str, timestamps: &[i64], report: &mut Report) -> bool {
    let Some(t) = intervals(timestamps) else {
        report.error(
            "imu-empty",
            format!("{name}: no sample sequence"),
            format!("{} samples with usable timestamps", timestamps.len()),
            "Check that every sample is recorded with its own time.",
        );
        return false;
    };
    let rate = 1.0 / t.typical;
    if let Some((unit, factor)) = real_unit(rate, 20_000.0) {
        report.error(
            "timestamps-unit",
            format!("{name}: timestamps are not nanoseconds"),
            format!("read as nanoseconds they mean {rate:.0} samples per second"),
            format!("They look like {unit}: multiply them by {factor}."),
        );
        return false;
    }
    let mut good = order(name, timestamps.len(), &t, report);
    let lost = t.missing as f64 / (timestamps.len() + t.missing) as f64;
    if t.longest > (5.0 * t.typical).max(0.02) || lost > 0.01 {
        good = false;
        let evidence = format!(
            "about {} samples missing ({:.1}%) in {} gaps, the longest {:.0} ms (normally {:.1} ms)",
            t.missing,
            lost * 100.0,
            t.gaps,
            t.longest * 1e3,
            t.typical * 1e3
        );
        let title = format!("{name} samples are missing");
        let fix = "Look for a full queue while recording: raise the driver's and the recorder's \
                   queue sizes, and in ROS 2 check that the QoS of both ends fits. The motion \
                   inside a gap is lost.";
        if t.longest > 0.05 || lost > 0.05 {
            report.error("imu-gaps", title, evidence, fix);
        } else {
            report.warning("imu-gaps", title, evidence, fix);
        }
    }
    if rate < 90.0 {
        good = false;
        report.warning(
            "imu-rate",
            format!("{name}: low rate"),
            format!("{rate:.0} samples per second"),
            "Set the IMU to 200 Hz or more if it can.",
        );
    }
    if good {
        report.ok(
            "imu-time",
            format!("{name} timestamps"),
            format!(
                "{} samples at {rate:.0} Hz, {} missing",
                timestamps.len(),
                t.missing
            ),
        );
    }
    true
}

fn overlap(recording: &Recording, report: &mut Report) {
    let span = |times: &mut dyn Iterator<Item = i64>| {
        times.fold(None, |span: Option<(i64, i64)>, t| {
            Some(span.map_or((t, t), |(a, b)| (a.min(t), b.max(t))))
        })
    };
    let Some(imu) = span(&mut recording.imu.iter().map(|s| s.timestamp)) else {
        return;
    };
    for camera in &recording.cameras {
        let times = &camera.timestamps;
        let Some(images) = span(&mut times.iter().copied()) else {
            continue;
        };
        let inside = times.iter().filter(|t| (imu.0..=imu.1).contains(t)).count();
        let share = inside as f64 / times.len() as f64;
        if inside == 0 {
            report.error(
                "clocks-disjoint",
                format!("{} and the IMU never record at the same time", camera.name),
                format!(
                    "the first image is {:+.3} s from the first IMU sample",
                    seconds(imu.0, images.0)
                ),
                "The two use different clocks (for example time since boot and time of day) or \
                 units. Stamp both with one clock.",
            );
        } else if share < 0.95 {
            report.warning(
                "clocks-overlap",
                format!("Part of {} has no IMU data", camera.name),
                format!("only {:.0}% of the images are inside it", share * 100.0),
                "Start the IMU before the camera and stop it after, or cut the images to the \
                 IMU's time.",
            );
        }
    }
}

fn imu_values(imu: &[ImuSample], report: &mut Report) {
    let broken = imu
        .iter()
        .filter(|s| !s.gyro.iter().chain(s.accel.iter()).all(|v| v.is_finite()))
        .count();
    if broken > 0 {
        report.error(
            "imu-not-finite",
            "IMU values are not numbers",
            format!("{broken} of {} samples hold NaN or infinity", imu.len()),
            "Drop those samples; one of them is enough to break an estimator.",
        );
    }
    for (name, limit, values) in [
        (
            "gyroscope",
            3.0,
            imu.iter().map(|s| s.gyro).collect::<Vec<_>>(),
        ),
        ("accelerometer", 15.0, imu.iter().map(|s| s.accel).collect()),
    ] {
        let repeated = values.windows(2).filter(|w| w[0] == w[1]).count();
        let share = repeated as f64 / values.len() as f64;
        if share > 0.2 {
            report.warning(
                "imu-repeated",
                format!("The {name} repeats its values"),
                format!("{:.0}% of the samples equal the one before", share * 100.0),
                "It measures more slowly than it is recorded: raise its own rate, or record \
                 each measurement once and interpolate between them.",
            );
        }
        // A saturated axis sits at exactly its largest value.
        let mut clipped = 0;
        for axis in 0..3 {
            let top = values.iter().map(|v| v[axis].abs()).fold(0.0, f64::max);
            if top < limit {
                continue;
            }
            clipped += values
                .windows(3)
                .filter(|w| w.iter().all(|v| v[axis].abs() == top))
                .count();
        }
        if clipped > 2 {
            report.warning(
                "imu-saturated",
                format!("The {name} hits the end of its range"),
                format!("{clipped} times three or more samples in a row at the largest value"),
                "Set a larger range (for example 2000 deg/s, 16 g), or move less violently.",
            );
        }
    }
}

/// The size of the acceleration over the quietest tenth of the recording.
/// Turning quickly pulls the accelerometer the same way however long it is
/// averaged, so moving parts would read too much.
fn gravity(imu: &[ImuSample], report: &mut Report) {
    // Spread and mean of half a second each.
    let mut windows = Vec::new();
    let mut start = 0;
    while start < imu.len() {
        let end = start
            + imu[start..]
                .iter()
                .take_while(|s| seconds(imu[start].timestamp, s.timestamp) < 0.5)
                .count()
                .max(1);
        let count = (end - start) as f64;
        let mean = imu[start..end]
            .iter()
            .map(|s| s.accel)
            .sum::<Vector3<f64>>()
            / count;
        let spread = imu[start..end]
            .iter()
            .map(|s| (s.accel - mean).norm_squared())
            .sum::<f64>()
            / count;
        // A single sample after a gap has no spread to judge.
        if end - start > 2 && spread.is_finite() {
            windows.push((spread, mean.norm()));
        }
        start = end;
    }
    windows.sort_by(|a, b| a.0.total_cmp(&b.0));
    windows.truncate((windows.len() / 10).max(3));
    let mut quiet: Vec<f64> = windows.iter().map(|w| w.1).collect();
    let size = median(&mut quiet);
    let evidence =
        format!("{size:.3} in the recording's quietest moments, gravity is {GRAVITY} m/s²");
    let near = |value: f64| (size / value - 1.0).abs() < 0.1;
    if (size / GRAVITY - 1.0).abs() < 0.05 {
        report.ok("gravity", "Accelerometer units", evidence);
    } else if near(1.0) {
        report.error(
            "accel-unit",
            "The accelerometer is in g, not m/s²",
            evidence,
            "Multiply the accelerometer by 9.80665.",
        );
    } else if near(1000.0) {
        report.error(
            "accel-unit",
            "The accelerometer is in mg, not m/s²",
            evidence,
            "Multiply the accelerometer by 0.00980665.",
        );
    } else if size < 3.0 {
        report.error(
            "accel-no-gravity",
            "The accelerometer does not measure gravity",
            evidence,
            "Record the raw acceleration. Phones and some drivers offer a \"linear\" or \"user\" \
             acceleration with gravity taken out, which SLAM cannot use.",
        );
    } else if (size / GRAVITY - 1.0).abs() < 0.15 {
        report.warning(
            "accel-calibration",
            format!(
                "The accelerometer reads gravity {:.0}% too {}",
                (size / GRAVITY - 1.0).abs() * 100.0,
                if size < GRAVITY { "small" } else { "large" }
            ),
            evidence,
            "Calibrate the IMU at rest in six orientations (RealSense cameras leave the factory \
             without this: librealsense's rs-imu-calibration.py). Until then the estimator needs \
             room for a large accelerometer bias.",
        );
    } else {
        report.error(
            "accel-scale",
            "The accelerometer's scale is wrong",
            evidence,
            format!(
                "Check the range set in the driver against the one used to convert its counts; \
                 the values are off by a factor of {:.3}.",
                size / GRAVITY
            ),
        );
    }
}

fn imu_noise(imu: &[ImuSample], noise: &ImuNoise, report: &mut Report) {
    let values = [
        noise.gyro_density,
        noise.gyro_walk,
        noise.accel_density,
        noise.accel_walk,
    ];
    if values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        report.error(
            "noise-invalid",
            "IMU noise values must be positive",
            format!("{values:?}"),
            "Use the data sheet's noise density, or measure it with an Allan variance tool.",
        );
        return;
    }
    let timestamps: Vec<i64> = imu.iter().map(|s| s.timestamp).collect();
    let Some(t) = intervals(&timestamps) else {
        return;
    };
    let rate = 1.0 / t.typical;
    if (noise.rate / rate - 1.0).abs() > 0.1 {
        report.warning(
            "noise-rate",
            "The calibration names another IMU rate",
            format!("{:.0} Hz in the file, {rate:.0} Hz recorded", noise.rate),
            "Correct the rate: estimators turn noise densities into weights with it.",
        );
    }
    let gyro = quiet_density(imu.iter().map(|s| s.gyro).collect(), rate);
    let accel = quiet_density(imu.iter().map(|s| s.accel).collect(), rate);
    let mut good = true;
    for (name, given, measured, unit) in [
        ("gyroscope", noise.gyro_density, gyro, "rad/s/√Hz"),
        ("accelerometer", noise.accel_density, accel, "m/s²/√Hz"),
    ] {
        let ratio = given / measured;
        if !ratio.is_finite() || (0.05..=100.0).contains(&ratio) {
            continue;
        }
        good = false;
        let evidence = format!(
            "{given:.2e} {unit} in the file, {measured:.2e} in the recording's quietest second"
        );
        if ratio < 1.0 {
            report.warning(
                "noise-too-low",
                format!("The {name} is noisier than its calibration says"),
                evidence,
                "Raise the noise density to at least the measured value: an estimator that \
                 trusts the IMU too much diverges. Check its unit too.",
            );
        } else {
            report.warning(
                "noise-too-high",
                format!("The {name}'s noise in the calibration is implausibly high"),
                evidence,
                "Check its unit (rad/s, not deg/s; per √Hz, not per sample).",
            );
        }
    }
    if good {
        report.ok(
            "noise",
            "IMU noise values",
            format!("plausible: {gyro:.1e} rad/s/√Hz and {accel:.1e} m/s²/√Hz measured at rest or nearly"),
        );
    }
}

/// White noise density of the quietest second. Differences between
/// neighbouring samples hold twice the noise's variance and little motion.
fn quiet_density(values: Vec<Vector3<f64>>, rate: f64) -> f64 {
    let window = (rate.round() as usize).max(10);
    values
        .chunks_exact(window)
        .map(|w| {
            let sum: f64 = w.windows(2).map(|v| (v[1] - v[0]).norm_squared()).sum();
            (sum / (6.0 * (window - 1) as f64)).sqrt()
        })
        .filter(|s| *s > 0.0)
        .fold(f64::INFINITY, f64::min)
        / rate.sqrt()
}

/// The calibration against what the images and the gyroscope show.
pub fn calibration_checks(
    recording: &Recording,
    calibration: &Calibration,
    observations: &Observations,
    report: &mut Report,
) {
    if calibration.cameras.len() < recording.cameras.len() {
        report.warning(
            "calibration-cameras",
            "Not every camera is calibrated",
            format!(
                "{} cameras recorded, {} in the calibration",
                recording.cameras.len(),
                calibration.cameras.len()
            ),
            "Calibrate all cameras in one Kalibr run.",
        );
    }
    // The findings below would only be consequences of these.
    if report.has("timestamps-unit") || report.has("clocks-disjoint") {
        report.skipped(
            "camera-imu",
            "Calibration not checked",
            "the timestamps have to be right first",
        );
        return;
    }
    let resized = |index: usize| {
        let camera = calibration.cameras.get(index)?.camera.as_ref()?;
        let size = observations.cameras.get(index)?.size?;
        Some(size != (camera.width as usize, camera.height as usize))
    };
    let mut gyro_reported = false;
    for (index, stream) in recording.cameras.iter().enumerate() {
        let (Some(calibrated), Some(measured)) = (
            calibration.cameras.get(index),
            observations.cameras.get(index),
        ) else {
            continue;
        };
        let name = &stream.name;
        let Some(camera) = &calibrated.camera else {
            report.skipped(
                "camera-model",
                format!("{name}: calibration not checked"),
                format!("camera model {} is not supported", calibrated.model_name),
            );
            continue;
        };
        if resized(index) == Some(true) {
            report.skipped(
                "camera-imu",
                format!("{name}: calibration not checked"),
                "it is for another image size",
            );
            continue;
        }
        if !intrinsics(name, camera, report) {
            continue;
        }
        if calibrated.t_cam_imu.is_some() && calibrated.r_cam_imu().is_none() {
            report.error(
                "extrinsics-invalid",
                format!("{name}: the camera-IMU transform is not a rigid motion"),
                "its rotation part is not a rotation matrix",
                "Copy the 4x4 matrix again, row by row; check for a missing sign or a \
                 left-handed frame.",
            );
        }
        if recording.imu.is_empty() {
            continue;
        }
        let rotations = camera_rotations(&measured.pairs, &stream.timestamps, camera);
        let Some(comparison) = RotationComparison::new(&recording.imu, &rotations) else {
            report.skipped(
                "camera-imu",
                format!("{name}: camera and IMU not compared"),
                format!(
                    "{} usable turns between images, {MIN_ROTATION_PAIRS} needed",
                    rotations.len()
                ),
            );
            continue;
        };
        // `every` thins the turns out where a rough answer is enough.
        let turns = |factor: f64, every: usize| {
            let mut camera = camera.clone();
            let (fx, fy, cx, cy) = camera.intrinsics()?;
            camera.set_intrinsics(fx * factor, fy * factor, cx, cy);
            let pairs: Vec<_> = measured.pairs.iter().step_by(every).cloned().collect();
            let rotations = camera_rotations(&pairs, &stream.timestamps, &camera);
            RotationComparison::new(&recording.imu, &rotations)
        };
        camera_imu(
            name,
            comparison,
            &turns,
            calibrated.r_cam_imu(),
            calibrated.timeshift,
            &mut gyro_reported,
            report,
        );
    }
    if let [first, second, ..] = &calibration.cameras[..] {
        if let (Some(a), Some(b), Some(ta), Some(tb)) = (
            &first.camera,
            &second.camera,
            first.t_cam_imu,
            second.t_cam_imu,
        ) {
            if resized(0) == Some(false) && resized(1) == Some(false) {
                stereo([a, b], [&ta, &tb], &observations.stereo, report);
            }
        }
    }
}

fn intrinsics(name: &str, camera: &Camera, report: &mut Report) -> bool {
    let Some((fx, fy, cx, cy)) = camera.intrinsics() else {
        return false;
    };
    let (w, h) = (f64::from(camera.width), f64::from(camera.height));
    if fx <= 0.0 || fy <= 0.0 || !(0.0..w).contains(&cx) || !(0.0..h).contains(&cy) {
        report.error(
            "intrinsics-invalid",
            format!("{name}: impossible intrinsics"),
            format!("fx {fx}, fy {fy}, cx {cx}, cy {cy} for a {w}x{h} image"),
            "Check the order (fx, fy, cx, cy) and the image size they were calibrated at.",
        );
        return false;
    }
    true
}

fn degrees(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
    let cosine = ((a.transpose() * b).trace() - 1.0) / 2.0;
    cosine.clamp(-1.0, 1.0).acos().to_degrees()
}

/// The rotation about the axes (a signed permutation) within 10 degrees of
/// `m`, as `x→-y`-style text.
fn axis_swap(m: &Matrix3<f64>) -> Option<String> {
    let mut snapped = Matrix3::zeros();
    let mut text = Vec::new();
    for row in 0..3 {
        let column = (0..3).max_by(|&a, &b| m[(row, a)].abs().total_cmp(&m[(row, b)].abs()))?;
        let sign = m[(row, column)].signum();
        snapped[(row, column)] = sign;
        text.push(format!(
            "{} = {}{}",
            ["x", "y", "z"][row],
            if sign < 0.0 { "-" } else { "" },
            ["x", "y", "z"][column]
        ));
    }
    let proper = snapped.determinant().abs() == 1.0;
    (proper && (m - snapped).norm() < 0.25 && snapped != Matrix3::identity())
        .then(|| text.join(", "))
}

fn rows(m: &Matrix3<f64>) -> String {
    (0..3)
        .map(|r| format!("[{:.4}, {:.4}, {:.4}]", m[(r, 0)], m[(r, 1)], m[(r, 2)]))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Follows the focal length, as a factor of the calibrated one, to where the
/// two rotations agree best.
fn best_focal(
    fit: &RotationFit,
    turns: &impl Fn(f64, usize) -> Option<RotationComparison>,
) -> Option<(f64, RotationComparison, RotationFit)> {
    const STEP: f64 = 1.08;
    let cost = |power: f64| -> Option<f64> {
        Some(turns(STEP.powf(power), 2)?.best_near(fit.offset)?.cost)
    };
    let (up, start, down) = (cost(1.0), cost(0.0)?, cost(-1.0));
    let or_worst = |c: Option<f64>| c.unwrap_or(1.0);
    let direction = if or_worst(up) < or_worst(down) {
        1.0
    } else {
        -1.0
    };
    let (mut before, mut here, mut after) = if direction > 0.0 {
        (or_worst(down), start, or_worst(up))
    } else {
        (or_worst(up), start, or_worst(down))
    };
    let mut power = 0.0;
    while after < here && power < 10.0 {
        power += 1.0;
        (before, here) = (here, after);
        after = or_worst(cost(direction * (power + 1.0)));
    }
    let curvature = before - 2.0 * here + after;
    let vertex = if curvature > 0.0 {
        (0.5 * (before - after) / curvature).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let factor = STEP.powf(direction * (power + vertex));
    if (factor - 1.0).abs() < 0.04 {
        return None;
    }
    let comparison = turns(factor, 1)?;
    let found = comparison.best_near(fit.offset)?;
    (found.cost < 0.85 * fit.cost).then_some((factor, comparison, found))
}

fn camera_imu(
    name: &str,
    mut comparison: RotationComparison,
    turns: &impl Fn(f64, usize) -> Option<RotationComparison>,
    given: Option<Rotation3<f64>>,
    given_offset: f64,
    gyro_reported: &mut bool,
    report: &mut Report,
) {
    let Some(mut fit) = comparison.best(false) else {
        report.skipped(
            "camera-imu",
            format!("{name}: camera and IMU not compared"),
            "too few images fall inside the IMU's record",
        );
        return;
    };
    let mut turn = comparison.median_turn();
    if turn.to_degrees() < 0.3 {
        report.skipped(
            "camera-imu",
            format!("{name}: camera and IMU not compared"),
            format!(
                "the camera hardly turns ({:.2}° between images); turn it about all three axes",
                turn.to_degrees()
            ),
        );
        return;
    }

    // Reflections are told from rotations only by turns about three axes.
    if let Some(mirrored) = comparison.best(true) {
        if mirrored.axes[1] > 0.02 && mirrored.cost < 0.5 * fit.cost {
            if !std::mem::replace(gyro_reported, true) {
                mirror(&mirrored, given, report);
            }
            return;
        }
    }

    if let Some((factor, better, found)) = best_focal(&fit, turns) {
        let better_turn = better.median_turn();
        if found.residual < 0.2 * better_turn {
            report.error(
                "focal-length",
                format!("{name}: the focal length is wrong"),
                format!(
                    "the images' rotations match the gyroscope's best with {factor:.2} times the \
                     calibrated one ({:.2}° apart instead of {:.2}°)",
                    found.residual.to_degrees(),
                    fit.residual.to_degrees()
                ),
                "Calibrate the camera again with the lens, focus, zoom and resolution you record \
                 with. A wrong lens distortion can look the same.",
            );
            (comparison, fit, turn) = (better, found, better_turn);
        }
    }

    if fit.residual > 0.4 * turn {
        report.error(
            "camera-imu-mismatch",
            format!("{name} and the gyroscope do not see the same motion"),
            format!(
                "no rotation and no time offset within 1 s matches them: {:.1}° apart over turns \
                 of {:.1}°",
                fit.residual.to_degrees(),
                turn.to_degrees()
            ),
            "Check that both come from the same recording and the same clock, that the gyroscope \
             columns are x, y, z, and that the intrinsics and the lens model belong to this \
             camera.",
        );
        return;
    }

    let scale = fit.scale;
    if (scale.recip().to_radians() - 1.0).abs() < 0.2 {
        if !std::mem::replace(gyro_reported, true) {
            report.error(
                "gyro-unit",
                "The gyroscope is in deg/s, not rad/s",
                format!(
                    "it turns {:.1} times as far as the images show (180/π = 57.3)",
                    scale.recip()
                ),
                "Multiply the gyroscope by 0.0174533.",
            );
        }
    } else if (scale - 1.0).abs() > 0.05 && !std::mem::replace(gyro_reported, true) {
        report.error(
            "gyro-scale",
            "The gyroscope's scale is wrong",
            format!(
                "it turns {:.3} times as far as the images show, and no other focal length \
                 explains it",
                scale.recip()
            ),
            "Check the range set in the driver against the one used to convert its counts.",
        );
    }

    offset(name, &comparison, &fit, given_offset, report);
    match given {
        Some(given) => rotation(name, &fit, given.matrix(), report),
        None => report.skipped(
            "extrinsics",
            format!("{name}: no camera-IMU rotation to check"),
            format!(
                "the calibration has none; the recording gives R_cam_imu = [{}]",
                rows(&fit.rotation)
            ),
        ),
    }
}

fn mirror(fit: &RotationFit, given: Option<Rotation3<f64>>, report: &mut Report) {
    // Without a calibrated rotation the images cannot tell which axis it is.
    let axis = given.and_then(|given| {
        let m = given.matrix().transpose() * fit.rotation;
        axis_swap(&m)
    });
    report.error(
        "gyro-mirrored",
        "The gyroscope's axes are left-handed",
        "only a mirror image of its rotation matches the images'",
        match axis {
            Some(axis) => format!("Convert the IMU's axes: {axis} (new = recorded)."),
            None => "One axis has the wrong sign, or two are swapped: check the axis drawing in \
                     the IMU's data sheet against the driver."
                .to_string(),
        },
    );
}

fn offset(
    name: &str,
    comparison: &RotationComparison,
    fit: &RotationFit,
    given: f64,
    report: &mut Report,
) {
    let error = fit.offset - given;
    let spread = comparison.offset_spread(fit.offset);
    let evidence = format!(
        "images match the gyroscope best {:+.1} ms from their timestamps{}",
        fit.offset * 1e3,
        if given == 0.0 {
            String::new()
        } else {
            format!(", the calibration says {:+.1} ms", given * 1e3)
        }
    );
    if spread.is_none_or(|s| s > (0.3 * error.abs()).max(2e-3)) {
        report.skipped(
            "time-offset",
            format!("{name}: time offset not settled"),
            format!("{evidence}, but not the same in every part of the recording"),
        );
    } else if error.abs() > 5e-3 {
        let fix = format!(
            "Set the time offset to {:.4} s (t_imu = t_cam + offset, Kalibr's \
             timeshift_cam_imu), or add it to the image timestamps.",
            fit.offset
        );
        let title = format!("{name}: the image timestamps are off");
        if error.abs() > 0.02 {
            report.error("time-offset", title, evidence, fix);
        } else {
            report.warning("time-offset", title, evidence, fix);
        }
    } else {
        report.ok("time-offset", format!("{name} time offset"), evidence);
    }
}

fn rotation(name: &str, fit: &RotationFit, given: &Matrix3<f64>, report: &mut Report) {
    if fit.axes[0] < 0.02 {
        report.skipped(
            "extrinsics",
            format!("{name}: camera-IMU rotation not checked"),
            "the camera only turns about one axis; turn it about all three",
        );
        return;
    }
    let error = degrees(given, &fit.rotation);
    if error < 3.0 {
        // A half turn is its own inverse.
        let ambiguous = degrees(given, &given.transpose()) < 5.0;
        report.ok(
            "extrinsics",
            format!("{name} camera-IMU rotation"),
            format!(
                "{error:.1}° from what the recording shows{}",
                if ambiguous {
                    "; an inverted matrix would look the same here, so check by hand that it \
                     takes IMU points to the camera"
                } else {
                    ""
                }
            ),
        );
        return;
    }
    let inverted = degrees(&given.transpose(), &fit.rotation);
    // The recorded IMU axes in terms of the calibrated ones.
    let swap = axis_swap(&(given.transpose() * fit.rotation));
    let evidence = format!("{error:.1}° from what the recording shows");
    // Near a half turn the inverse is as close as the matrix itself and proves
    // nothing.
    if inverted < 5.0 && inverted < 0.3 * error {
        let also = swap
            .map(|axes| {
                format!(
                    " If it is already Kalibr's T_cam_imu, the IMU's axes changed instead: {axes} \
                     (calibrated = recorded)."
                )
            })
            .unwrap_or_default();
        report.error(
            "extrinsics-inverted",
            format!("{name}: the camera-IMU transform is the wrong way round"),
            format!("{evidence}, {inverted:.1}° when inverted"),
            format!(
                "Invert the 4x4 matrix. EuRoC's T_BS takes camera points to the body, Kalibr's \
                 T_cam_imu takes IMU points to the camera.{also}"
            ),
        );
    } else if let Some(axes) = swap {
        report.error(
            "extrinsics-axes",
            format!("{name}: the IMU's axes are not the calibrated ones"),
            evidence,
            format!(
                "Convert the IMU's axes: {axes} (calibrated = recorded), or calibrate again with \
                 this driver."
            ),
        );
    } else {
        let (title, fix) = (
            format!("{name}: the camera-IMU rotation is off"),
            format!(
                "Calibrate again, or start from R_cam_imu = [{}].",
                rows(&fit.rotation)
            ),
        );
        if error > 8.0 {
            report.error("extrinsics-rotation", title, evidence, fix);
        } else {
            report.warning("extrinsics-rotation", title, evidence, fix);
        }
    }
}

/// Median distance of the points from their epipolar lines, pixels, and the
/// share of points in front of both cameras.
fn epipolar(
    pairs: &[(Vector3<f64>, Vector3<f64>)],
    r: &Matrix3<f64>,
    t: &Vector3<f64>,
    focal: f64,
) -> (f64, f64) {
    let essential = t.cross_matrix() * r;
    let mut errors: Vec<f64> = pairs
        .iter()
        .map(|(a, b)| epipolar_angle(&essential, a, b).min(1.0) * focal)
        .collect();
    // b * z1 = R a * z0 + t
    let in_front = pairs
        .iter()
        .filter(|(a, b)| {
            let ra = r * a;
            let (aa, ab, bb) = (ra.norm_squared(), ra.dot(b), b.norm_squared());
            let (at, bt) = (ra.dot(t), b.dot(t));
            let determinant = aa * bb - ab * ab;
            let z0 = (ab * bt - bb * at) / determinant;
            let z1 = (aa * bt - ab * at) / determinant;
            z0 > 0.0 && z1 > 0.0
        })
        .count();
    (
        median(&mut errors),
        in_front as f64 / pairs.len().max(1) as f64,
    )
}

fn stereo(
    cameras: [&Camera; 2],
    t_cam_imu: [&Matrix4<f64>; 2],
    observed: &[PointPairs],
    report: &mut Report,
) {
    let [first, second] = cameras;
    let relative = |a: &Matrix4<f64>, b: &Matrix4<f64>| Some(b * a.try_inverse()?);
    let (Some(given), Some(inverses)) = (
        relative(t_cam_imu[0], t_cam_imu[1]),
        t_cam_imu[1]
            .try_inverse()
            .map(|inverse| inverse * t_cam_imu[0]),
    ) else {
        return;
    };
    let score = |a: &Camera, b: &Camera, t: &Matrix4<f64>| {
        let rotation = rotation_of(t)?;
        let translation: Vector3<f64> = t.fixed_view::<3, 1>(0, 3).into_owned();
        let ray = |camera: &Camera, p: &Point2<f64>| camera.unit_ray_from_pixel(p);
        let pairs: Vec<_> = observed
            .iter()
            .flat_map(|pair| &pair.points)
            .filter_map(|[p, q]| Some((ray(a, p)?, ray(b, q)?)))
            .collect();
        (pairs.len() >= 200 && translation.norm() > 1e-4).then(|| {
            epipolar(
                &pairs,
                rotation.matrix(),
                &translation,
                a.pixels_per_radian().unwrap_or(1.0),
            )
        })
    };
    let Some((error, in_front)) = score(first, second, &given) else {
        report.skipped(
            "stereo",
            "cam0-cam1 calibration not checked",
            "too few points found in both images",
        );
        return;
    };
    let limit = (f64::from(first.width) / 640.0).max(1.0);
    let fits = |s: Option<(f64, f64)>| s.is_some_and(|(e, front)| e < limit && front > 0.5);
    let evidence = format!(
        "points lie {error:.2} px from their epipolar lines (median), {:.0}% in front of both \
         cameras",
        in_front * 100.0
    );
    if fits(Some((error, in_front))) {
        report.ok("stereo", "cam0-cam1 calibration", evidence);
        return;
    }
    let backwards = given.try_inverse();
    if fits(score(first, second, &inverses)) {
        // Both matrices inverted; the gyroscope mostly says so already.
        if !report.has("extrinsics-inverted") {
            report.error(
                "extrinsics-inverted",
                "The camera-IMU transforms are the wrong way round",
                format!("{evidence}; they fit when both are inverted"),
                "Invert both 4x4 matrices.",
            );
        }
    } else if fits(backwards.and_then(|t| score(second, first, &t))) {
        report.error(
            "stereo-swapped",
            "The images of cam0 and cam1 are swapped",
            format!("{evidence}; they fit when exchanged"),
            "Exchange the two image topics or folders, or the two calibrations.",
        );
    } else if fits(backwards.and_then(|t| score(first, second, &t))) {
        report.error(
            "stereo-inverted",
            "The transform from cam0 to cam1 is the wrong way round",
            format!("{evidence}; they fit when it is inverted"),
            "Invert it: Kalibr's T_cn_cnm1 takes cam0 points to cam1.",
        );
    } else {
        report.error(
            "stereo-mismatch",
            "The cam0-cam1 calibration does not fit the images",
            evidence,
            "Calibrate the stereo pair again; check that each camera has its own intrinsics and \
             that both images were taken at the same time.",
        );
    }
}
