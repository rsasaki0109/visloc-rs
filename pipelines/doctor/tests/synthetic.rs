//! A simulated camera and IMU, broken in known ways. No images: the tracked
//! points come straight from the simulation.

use nalgebra::{Matrix4, Point2, Rotation3, Vector3};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use visloc_core::types::Camera;
use visloc_doctor::{
    data_checks, diagnose_with, Calibration, CameraCalibration, CameraObservations, CameraStream,
    ImageSource, ImuNoise, ImuSample, Observations, PointPairs, Recording, Report,
};

const IMU_RATE: f64 = 200.0;
const CAMERA_RATE: f64 = 20.0;
const SECONDS: f64 = 24.0;
const START: i64 = 1_700_000_000_000_000_000;

/// Body to world.
fn attitude(t: f64) -> Rotation3<f64> {
    Rotation3::from_euler_angles(
        0.5 * (0.9 * t).sin(),
        0.4 * (1.3 * t + 0.4).sin(),
        0.7 * (0.7 * t + 1.0).sin(),
    )
}

fn position(t: f64) -> Vector3<f64> {
    Vector3::new((0.8 * t).sin(), (0.6 * t).cos(), 0.3 * (1.1 * t).sin())
}

fn r_cam_imu() -> Rotation3<f64> {
    // Not its own inverse, and not aligned with the axes.
    Rotation3::from_euler_angles(1.4, 0.3, 1.2)
}

/// The finding expected, and what breaks it.
type Fault<T> = (&'static str, fn(&mut T));

struct Simulation {
    recording: Recording,
    calibration: Calibration,
    observations: Observations,
}

impl Simulation {
    /// A scene so far away that the images only show rotation, which is fast
    /// to solve.
    fn new() -> Self {
        Self::at_depth(500.0)
    }

    /// Points at `depth` to four times as far, metres.
    fn at_depth(depth: f64) -> Self {
        let mut rng = SmallRng::seed_from_u64(3);
        let mut noise =
            |size: f64| Vector3::from_fn(|_, _| size * (rng.gen::<f64>() + rng.gen::<f64>() - 1.0));
        let imu = (0..(SECONDS * IMU_RATE) as usize)
            .map(|i| {
                let t = i as f64 / IMU_RATE;
                let h = 1e-4;
                let turn = attitude(t - h).inverse() * attitude(t + h);
                let acceleration =
                    (position(t + 0.01) - 2.0 * position(t) + position(t - 0.01)) / 1e-4;
                ImuSample {
                    timestamp: START + (t * 1e9).round() as i64,
                    gyro: turn.scaled_axis() / (2.0 * h)
                        + Vector3::new(0.01, -0.02, 0.015)
                        + noise(3e-3),
                    accel: attitude(t).inverse() * (acceleration + Vector3::z() * 9.81)
                        + noise(3e-2),
                }
            })
            .collect();

        let camera = Camera::pinhole(0, 640, 480, 400.0, 400.0, 320.0, 240.0);
        let times: Vec<f64> = (0..(SECONDS * CAMERA_RATE) as usize - 2)
            .map(|i| (i + 1) as f64 / CAMERA_RATE)
            .collect();
        let mut pairs = Vec::new();
        let mut rng = SmallRng::seed_from_u64(4);
        for from in (0..times.len() - 3).step_by(3) {
            let to = from + 3;
            // World to camera.
            let pose = |t: f64| {
                let r = r_cam_imu() * attitude(t).inverse();
                (r, -(r * position(t)))
            };
            let ((r0, t0), (r1, t1)) = (pose(times[from]), pose(times[to]));
            let mut points = Vec::new();
            for _ in 0..50 {
                let pixel = Point2::new(rng.gen_range(20.0..620.0), rng.gen_range(20.0..460.0));
                let depth = rng.gen_range(depth..4.0 * depth);
                let ray = Vector3::new((pixel.x - 320.0) / 400.0, (pixel.y - 240.0) / 400.0, 1.0);
                let world = r0.inverse() * (ray * depth - t0);
                let Some(seen) = camera.project(&(r1 * world + t1).into()) else {
                    continue;
                };
                if (0.0..640.0).contains(&seen.x) && (0.0..480.0).contains(&seen.y) {
                    let jitter = Vector3::from_fn(|_, _| rng.gen_range(-0.2..0.2));
                    points.push([pixel, seen + jitter.xy()]);
                }
            }
            pairs.push(PointPairs {
                chunk: from / 24,
                from,
                to,
                points,
            });
        }
        let mut t_cam_imu: Matrix4<f64> = r_cam_imu().to_homogeneous();
        t_cam_imu[(0, 3)] = 0.05;
        Self {
            recording: Recording {
                root: Default::default(),
                cameras: vec![CameraStream {
                    name: "cam0".into(),
                    timestamps: times
                        .iter()
                        .map(|t| START + (t * 1e9).round() as i64)
                        .collect(),
                    images: vec![ImageSource::File(Default::default()); times.len()],
                    ..Default::default()
                }],
                imu,
                ..Default::default()
            },
            calibration: Calibration {
                cameras: vec![CameraCalibration {
                    camera: Some(camera),
                    model_name: "pinhole + none".into(),
                    t_cam_imu: Some(t_cam_imu),
                    timeshift: 0.0,
                    topic: None,
                }],
                noise: Some(ImuNoise {
                    gyro_density: 1e-4,
                    gyro_walk: 1e-5,
                    accel_density: 1e-3,
                    accel_walk: 1e-4,
                    rate: IMU_RATE,
                }),
            },
            observations: Observations {
                cameras: vec![CameraObservations {
                    pairs,
                    size: Some((640, 480)),
                    images: times.len(),
                    brightness: vec![0.5],
                    tracked: vec![80.0],
                    ..Default::default()
                }],
                stereo: Vec::new(),
            },
        }
    }

    fn report(&self) -> Report {
        diagnose_with(&self.recording, Some(&self.calibration), &self.observations)
    }
}

fn fix_of(report: &Report, id: &str) -> String {
    let finding = report.findings.iter().find(|f| f.id == id);
    finding
        .unwrap_or_else(|| panic!("no {id} in\n{report}"))
        .fix
        .clone()
}

#[test]
fn a_good_recording_has_no_problems() {
    // Once with parallax as in a room.
    for depth in [500.0, 2.0] {
        let report = Simulation::at_depth(depth).report();
        assert!(report.problems().is_empty(), "{depth} m\n{report}");
        for id in ["extrinsics", "time-offset", "gravity", "noise"] {
            assert!(report.findings.iter().any(|f| f.id == id), "{id}\n{report}");
        }
    }
}

#[test]
fn violent_motion_is_not_a_wrong_accelerometer() {
    // Swinging pulls outwards for four of every five seconds.
    let mut s = Simulation::new();
    let start = s.recording.imu[0].timestamp;
    for sample in &mut s.recording.imu {
        let t = (sample.timestamp - start) as f64 * 1e-9;
        if t % 5.0 < 4.0 {
            sample.accel *= 1.3 + 0.2 * (20.0 * t).sin();
        }
    }
    let report = s.report();
    let gravity = report.findings.iter().find(|f| f.id == "gravity");
    assert!(gravity.is_some(), "{report}");
}

#[test]
fn an_inverted_extrinsic_is_named() {
    let mut s = Simulation::new();
    let t = &mut s.calibration.cameras[0].t_cam_imu;
    *t = t.unwrap().try_inverse();
    assert_eq!(s.report().problems(), ["extrinsics-inverted"]);
}

#[test]
fn a_half_turn_is_not_called_inverted() {
    let mut s = Simulation::new();
    // Turn the recorded IMU so that the right rotation is a half turn, then
    // calibrate it 4 degrees off.
    let half = Rotation3::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI);
    let turn = half.inverse() * r_cam_imu();
    for sample in &mut s.recording.imu {
        sample.gyro = turn * sample.gyro;
        sample.accel = turn * sample.accel;
    }
    let off = Rotation3::from_axis_angle(&Vector3::y_axis(), 4f64.to_radians());
    s.calibration.cameras[0].t_cam_imu = Some((off * half).to_homogeneous());
    assert_eq!(s.report().problems(), ["extrinsics-rotation"]);
    s.calibration.cameras[0].t_cam_imu = Some(half.to_homogeneous());
    let report = s.report();
    assert!(report.problems().is_empty(), "{report}");
    let finding = report.findings.iter().find(|f| f.id == "extrinsics");
    assert!(finding.unwrap().evidence.contains("inverted matrix"));
}

#[test]
fn a_time_offset_is_measured() {
    let mut s = Simulation::new();
    for t in &mut s.recording.cameras[0].timestamps {
        *t -= 25_000_000;
    }
    let report = s.report();
    assert_eq!(report.problems(), ["time-offset"]);
    let fix = fix_of(&report, "time-offset");
    let value: f64 = fix
        .split("offset to ")
        .nth(1)
        .and_then(|rest| rest.split(' ').next())
        .and_then(|v| v.parse().ok())
        .unwrap();
    assert!((value - 0.025).abs() < 1e-3, "{fix}");
    // The same offset in the calibration makes it right.
    s.calibration.cameras[0].timeshift = 0.025;
    assert!(s.report().problems().is_empty());
}

#[test]
fn gyroscope_faults_are_told_apart() {
    let cases: [Fault<ImuSample>; 4] = [
        ("gyro-unit", |s| s.gyro *= 57.29578),
        ("gyro-scale", |s| s.gyro *= 1.15),
        ("gyro-mirrored", |s| s.gyro.y *= -1.0),
        ("extrinsics-axes", |s| {
            s.gyro = Vector3::new(-s.gyro.y, s.gyro.x, s.gyro.z);
            s.accel = Vector3::new(-s.accel.y, s.accel.x, s.accel.z);
        }),
    ];
    for (id, change) in cases {
        let mut s = Simulation::new();
        s.recording.imu.iter_mut().for_each(change);
        let report = s.report();
        assert_eq!(report.problems(), [id], "{report}");
    }
}

#[test]
fn the_advice_for_turned_axes_undoes_the_turn() {
    let mut s = Simulation::new();
    for sample in &mut s.recording.imu {
        // recorded = (-y, x, z), so calibrated x = recorded y, y = -recorded x
        sample.gyro = Vector3::new(-sample.gyro.y, sample.gyro.x, sample.gyro.z);
    }
    let fix = fix_of(&s.report(), "extrinsics-axes");
    assert!(fix.contains("x = y, y = -x, z = z"), "{fix}");
    s = Simulation::new();
    s.recording.imu.iter_mut().for_each(|s| s.gyro.y *= -1.0);
    let fix = fix_of(&s.report(), "gyro-mirrored");
    assert!(fix.contains("x = x, y = -y, z = z"), "{fix}");
}

#[test]
fn a_wrong_focal_length_is_estimated() {
    let mut s = Simulation::new();
    let camera = s.calibration.cameras[0].camera.as_mut().unwrap();
    camera.set_intrinsics(500.0, 500.0, 320.0, 240.0);
    let report = s.report();
    assert_eq!(report.problems(), ["focal-length"], "{report}");
    let evidence = &report
        .findings
        .iter()
        .find(|f| f.id == "focal-length")
        .unwrap()
        .evidence;
    // 400 / 500
    assert!(
        ["0.79 ", "0.80 ", "0.81 "]
            .iter()
            .any(|f| evidence.contains(f)),
        "{evidence}"
    );
}

#[test]
fn a_camera_that_turns_about_one_axis_is_not_judged() {
    let mut s = Simulation::new();
    // Turns about a single axis: rebuild both sensors from one angle.
    let axis = Vector3::z();
    for (i, sample) in s.recording.imu.iter_mut().enumerate() {
        sample.gyro = axis * 0.8 * (i as f64 / IMU_RATE).cos();
    }
    let times = s.recording.cameras[0].timestamps.clone();
    let camera = s.calibration.cameras[0].camera.clone().unwrap();
    for pair in &mut s.observations.cameras[0].pairs {
        let t = |i: usize| (times[i] - START) as f64 * 1e-9;
        let angle = 0.8 * (t(pair.to).sin() - t(pair.from).sin());
        let turn = Rotation3::new(-(r_cam_imu() * axis) * angle);
        for [p, q] in &mut pair.points {
            let ray = camera.unit_ray_from_pixel(p).unwrap();
            if let Some(seen) = camera.project(&(turn * ray).into()) {
                *q = seen;
            }
        }
    }
    let t = &mut s.calibration.cameras[0].t_cam_imu;
    *t = t.unwrap().try_inverse();
    let report = s.report();
    assert!(report.problems().is_empty(), "{report}");
    assert!(report
        .findings
        .iter()
        .any(|f| f.id == "extrinsics" && f.evidence.contains("one axis")));
}

#[test]
fn sensor_faults_are_named() {
    let cases: [Fault<Recording>; 13] = [
        ("stereo-unpaired", |r| {
            r.cameras.truncate(1);
            r.cameras.push(r.cameras[0].clone());
            let mut i = 0;
            r.cameras[1].timestamps.retain(|_| {
                i += 1;
                i % 7 != 0
            });
        }),
        ("accel-calibration", |r| {
            r.imu.iter_mut().for_each(|s| s.accel *= 0.92)
        }),
        ("accel-unit", |r| {
            r.imu.iter_mut().for_each(|s| s.accel /= 9.80665)
        }),
        ("accel-scale", |r| {
            r.imu.iter_mut().for_each(|s| s.accel *= 2.0)
        }),
        ("imu-not-finite", |r| r.imu[500].gyro.x = f64::NAN),
        ("imu-saturated", |r| {
            for s in &mut r.imu {
                s.accel.z = s.accel.z.clamp(-9.7, 9.7) * 2.0;
                s.accel.x *= 0.01;
                s.accel.y *= 0.01;
            }
        }),
        ("imu-gaps", |r| drop(r.imu.drain(1000..1040))),
        ("imu-rate", |r| {
            r.imu = r.imu.iter().step_by(4).copied().collect()
        }),
        ("imu-repeated", |r| {
            for i in 0..r.imu.len() {
                r.imu[i].accel = r.imu[i - i % 2].accel;
            }
        }),
        ("timestamps-order", |r| r.imu.swap(700, 701)),
        ("timestamps-unit", |r| {
            r.imu.iter_mut().for_each(|s| s.timestamp /= 1_000_000)
        }),
        ("clocks-disjoint", |r| {
            r.imu.iter_mut().for_each(|s| s.timestamp -= START)
        }),
        ("clocks-overlap", |r| r.imu.truncate(2400)),
    ];
    for (id, change) in cases {
        let mut s = Simulation::new();
        change(&mut s.recording);
        let mut report = Report::default();
        data_checks(&s.recording, Some(&s.calibration), &mut report);
        assert!(report.problems().contains(&id), "{id}\n{report}");
    }
}

#[test]
fn an_empty_recording_does_not_panic() {
    let recording = Recording {
        cameras: vec![CameraStream {
            name: "cam0".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    let report = diagnose_with(&recording, None, &Observations::default());
    assert_eq!(report.problems(), ["camera-empty"]);
}
