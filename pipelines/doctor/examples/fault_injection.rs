//! Breaks a good recording in known ways and prints what the doctor says.
//!
//! ```text
//! cargo run --release -p visloc-doctor --example fault_injection -- \
//!   RECORDING [--calib camchain.yaml --imu imu.yaml]
//! ```
//!
//! One Markdown table row per fault: the finding that names the fault, whether
//! it was reported, and every other error or warning reported with it.

use std::path::Path;

use nalgebra::{Matrix4, Rotation3, Vector3};
use visloc_doctor::{
    diagnose, diagnose_with, Calibration, MeasureOptions, Observations, Recording,
};

type Break = fn(&mut Recording, &mut Calibration);

struct Fault {
    name: &'static str,
    /// The finding that names it; empty for the untouched recording.
    expected: &'static str,
    /// The images have to be read again.
    images: bool,
    apply: Break,
}

const fn fault(name: &'static str, expected: &'static str, apply: Break) -> Fault {
    Fault {
        name,
        expected,
        images: false,
        apply,
    }
}

const fn image_fault(name: &'static str, expected: &'static str, apply: Break) -> Fault {
    Fault {
        name,
        expected,
        images: true,
        apply,
    }
}

const FAULTS: &[Fault] = &[
    fault("none", "", |_, _| {}),
    fault("gyroscope in deg/s", "gyro-unit", |r, _| {
        r.imu.iter_mut().for_each(|s| s.gyro *= 57.29578);
    }),
    fault("gyroscope 10% too large", "gyro-scale", |r, _| {
        r.imu.iter_mut().for_each(|s| s.gyro *= 1.1);
    }),
    fault("gyroscope x axis negated", "gyro-mirrored", |r, _| {
        r.imu.iter_mut().for_each(|s| s.gyro.x *= -1.0);
    }),
    fault("gyroscope x and y swapped", "gyro-mirrored", |r, _| {
        r.imu.iter_mut().for_each(|s| s.gyro.swap_rows(0, 1));
    }),
    fault("IMU axes turned 90° about z", "extrinsics-axes", |r, _| {
        let turn = Rotation3::from_axis_angle(&Vector3::z_axis(), std::f64::consts::FRAC_PI_2);
        for s in &mut r.imu {
            s.gyro = turn * s.gyro;
            s.accel = turn * s.accel;
        }
    }),
    fault("accelerometer in g", "accel-unit", |r, _| {
        r.imu.iter_mut().for_each(|s| s.accel /= 9.80665);
    }),
    fault("gravity removed", "accel-no-gravity", remove_gravity),
    fault("T_cam_imu inverted", "extrinsics-inverted", |_, c| {
        each_extrinsic(c, |t| t.try_inverse().unwrap());
    }),
    fault("T_cam_imu 5° off", "extrinsics-rotation", |_, c| {
        let axis = Vector3::new(1.0, 2.0, 2.0) / 3.0;
        let turn = Rotation3::new(axis * 5f64.to_radians()).to_homogeneous();
        each_extrinsic(c, |t| turn * t);
    }),
    fault("images 8 ms late", "time-offset", |r, _| shift(r, 8)),
    fault("images 30 ms late", "time-offset", |r, _| shift(r, 30)),
    fault("images 400 ms early", "time-offset", |r, _| shift(r, -400)),
    fault("images 1 h off", "clocks-disjoint", |r, _| {
        shift(r, 3_600_000)
    }),
    fault("focal length 20% too long", "focal-length", |_, c| {
        focal(c, 1.2)
    }),
    fault("focal length 10% too short", "focal-length", |_, c| {
        focal(c, 0.9)
    }),
    fault("lens distortion left out", "camera-imu-mismatch", |_, c| {
        for camera in c.cameras.iter_mut().filter_map(|c| c.camera.as_mut()) {
            camera.params[4..].fill(0.0);
        }
    }),
    fault(
        "calibrated at half the image size",
        "image-size-mismatch",
        |_, c| {
            focal(c, 0.5);
            for camera in c.cameras.iter_mut().filter_map(|c| c.camera.as_mut()) {
                camera.width /= 2;
                camera.height /= 2;
                camera.params[2] /= 2.0;
                camera.params[3] /= 2.0;
            }
        },
    ),
    fault("12 IMU gaps of 60 ms", "imu-gaps", |r, _| {
        let every = r.imu.len() / 12;
        keep(&mut r.imu, |i| i % every >= 12);
    }),
    fault("10% of IMU samples lost", "imu-gaps", |r, _| {
        // A fixed pseudo-random pattern.
        keep(&mut r.imu, |i| (i * 7919 + i * i * 31) % 101 >= 10);
    }),
    fault("IMU at 50 Hz", "imu-rate", |r, _| {
        keep(&mut r.imu, |i| i % 4 == 0)
    }),
    fault(
        "accelerometer updates every 4th sample",
        "imu-repeated",
        |r, _| {
            for i in 0..r.imu.len() {
                r.imu[i].accel = r.imu[i - i % 4].accel;
            }
        },
    ),
    fault(
        "some IMU samples out of order",
        "timestamps-order",
        |r, _| {
            for i in (100..r.imu.len() - 1).step_by(500) {
                r.imu.swap(i, i + 1);
            }
        },
    ),
    fault("timestamps in µs", "timestamps-unit", |r, _| {
        r.imu.iter_mut().for_each(|s| s.timestamp /= 1000);
        for camera in &mut r.cameras {
            camera.timestamps.iter_mut().for_each(|t| *t /= 1000);
        }
    }),
    fault("IMU noise 100 times too low", "noise-too-low", |_, c| {
        if let Some(noise) = &mut c.noise {
            noise.gyro_density /= 100.0;
            noise.accel_density /= 100.0;
        }
    }),
    image_fault("every 5th image lost", "camera-gaps", |r, _| {
        for camera in &mut r.cameras {
            keep(&mut camera.timestamps, |i| i % 5 != 0);
            keep(&mut camera.images, |i| i % 5 != 0);
        }
    }),
    image_fault("cam0 and cam1 swapped", "stereo-swapped", |r, _| {
        if r.cameras.len() > 1 {
            r.cameras.swap(0, 1);
        }
    }),
    image_fault("cam1 one image late", "time-offset", |r, _| {
        if let Some(camera) = r.cameras.get_mut(1) {
            camera.images.rotate_right(1);
        }
    }),
    fault(
        "T_cam_imu inverted and images 30 ms late",
        "extrinsics-inverted",
        |r, c| {
            each_extrinsic(c, |t| t.try_inverse().unwrap());
            shift(r, 30);
        },
    ),
];

fn each_extrinsic(calibration: &mut Calibration, f: impl Fn(Matrix4<f64>) -> Matrix4<f64>) {
    for camera in &mut calibration.cameras {
        camera.t_cam_imu = camera.t_cam_imu.map(&f);
    }
}

fn focal(calibration: &mut Calibration, factor: f64) {
    for camera in calibration
        .cameras
        .iter_mut()
        .filter_map(|c| c.camera.as_mut())
    {
        camera.params[0] *= factor;
        camera.params[1] *= factor;
    }
}

fn shift(recording: &mut Recording, milliseconds: i64) {
    for camera in &mut recording.cameras {
        camera
            .timestamps
            .iter_mut()
            .for_each(|t| *t += milliseconds * 1_000_000);
    }
}

fn keep<T>(items: &mut Vec<T>, wanted: impl Fn(usize) -> bool) {
    let mut index = 0;
    items.retain(|_| {
        index += 1;
        wanted(index - 1)
    });
}

/// Subtracts the mean over a second, as a phone's "linear acceleration" does
/// in effect.
fn remove_gravity(recording: &mut Recording, _: &mut Calibration) {
    let accel: Vec<Vector3<f64>> = recording.imu.iter().map(|s| s.accel).collect();
    for (i, sample) in recording.imu.iter_mut().enumerate() {
        let window = &accel[i.saturating_sub(100)..(i + 100).min(accel.len())];
        sample.accel -= window.iter().sum::<Vector3<f64>>() / window.len() as f64;
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let path = args
        .first()
        .ok_or("usage: fault_injection RECORDING [--calib FILE] [--imu FILE]")?;
    let recording = Recording::open(Path::new(path))?;
    let mut calibration = match option("--calib") {
        Some(path) => Calibration::from_kalibr(Path::new(path))?,
        None => Calibration::from_recording(&recording)?.ok_or("no sensor.yaml; give --calib")?,
    };
    if let Some(path) = option("--imu") {
        calibration = calibration.with_kalibr_imu(Path::new(path))?;
    }
    let options = MeasureOptions::default();
    let observations = Observations::measure(&recording, &options);

    println!("| Fault | Expected finding | Found | Also reported |");
    println!("| --- | --- | --- | --- |");
    let (mut found, mut total) = (0, 0);
    for fault in FAULTS {
        let (mut recording, mut calibration) = (recording.clone(), calibration.clone());
        (fault.apply)(&mut recording, &mut calibration);
        let report = if fault.images {
            diagnose(&recording, Some(&calibration), &options)
        } else {
            diagnose_with(&recording, Some(&calibration), &observations)
        };
        let mut problems = report.problems();
        problems.dedup();
        let hit = problems.contains(&fault.expected);
        if !fault.expected.is_empty() {
            total += 1;
            found += usize::from(hit);
        }
        problems.retain(|p| *p != fault.expected);
        println!(
            "| {} | {} | {} | {} |",
            fault.name,
            fault.expected,
            match (fault.expected.is_empty(), hit) {
                (true, _) => "",
                (_, true) => "yes",
                (_, false) => "**no**",
            },
            problems.join(", ")
        );
        if args.iter().any(|a| a == "--verbose") {
            eprintln!("=== {}\n{report}\n", fault.name);
        }
    }
    println!("\n{found} of {total} faults named");
    Ok(())
}
