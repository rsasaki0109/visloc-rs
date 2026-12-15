//! `YoloxPeopleTask` on one photo: the people YOLOX finds in it and where
//! the task places them on the floor, for a camera held level at a given
//! height.
//!
//! ```text
//! ORT_DYLIB_PATH=/path/to/libonnxruntime.so \
//! cargo run --release --features people --example copper_people_photo -- \
//!     --model yolox_nano.onnx --image photo.png [--input-size 416] \
//!     [--focal-px 870] [--camera-height-m 1.5] [--threaded]
//! ```
//!
//! Copper's `CameraFrame` is grayscale, so the task sees the photo in gray;
//! the example also runs the same model on the colour photo, to show what
//! the gray input costs. The camera model is a pinhole with `--focal-px`
//! and the principal point in the middle, looking level; the placements
//! are only as good as those guesses.

use std::path::PathBuf;
use std::time::Instant;

use visloc_copper::msgs::{CameraFrame, GrayImage16, MapPose};
use visloc_copper::tasks::{PeopleTaskConfig, YoloxPeopleTask};
use visloc_objects::yolox::YoloxConfig;
use visloc_objects::{Detection, ObjectDetector, RgbImage, YoloxOnnxDetector};

const PERSON: u32 = 0;

struct Args {
    model: PathBuf,
    image: PathBuf,
    input_size: usize,
    focal_px: f64,
    camera_height_m: f64,
    threaded: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let mut model = None;
    let mut image = None;
    let mut input_size = 416;
    let mut focal_px = 870.0;
    let mut camera_height_m = 1.5;
    let mut threaded = false;
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(value()?)),
            "--image" => image = Some(PathBuf::from(value()?)),
            "--input-size" => input_size = value()?.parse().map_err(|e| format!("{e}"))?,
            "--focal-px" => focal_px = value()?.parse().map_err(|e| format!("{e}"))?,
            "--camera-height-m" => {
                camera_height_m = value()?.parse().map_err(|e| format!("{e}"))?;
            }
            "--threaded" => threaded = true,
            _ => return Err(format!("unknown argument {arg}")),
        }
    }
    Ok(Args {
        model: model.ok_or("--model is required")?,
        image: image.ok_or("--image is required")?,
        input_size,
        focal_px,
        camera_height_m,
        threaded,
    })
}

/// A Basalt calibration for a level pinhole camera looking along the IMU's
/// +x (camera z forward, x right, y down; the IMU x forward, z up).
fn calibration_json(width: u32, height: u32, focal_px: f64) -> String {
    let (cx, cy) = (f64::from(width) / 2.0, f64::from(height) / 2.0);
    let camera = format!(
        r#"{{"camera_type": "ds", "intrinsics": {{"fx": {focal_px}, "fy": {focal_px}, "cx": {cx}, "cy": {cy}, "xi": 0.0, "alpha": 0.0}}}}"#
    );
    let t_imu_cam =
        r#"{"px": 0.0, "py": 0.0, "pz": 0.0, "qx": -0.5, "qy": 0.5, "qz": -0.5, "qw": 0.5}"#;
    format!(
        r#"{{"value0": {{
        "T_imu_cam": [{t_imu_cam}, {t_imu_cam}],
        "intrinsics": [{camera}, {camera}],
        "resolution": [[{width}, {height}], [{width}, {height}]],
        "calib_accel_bias": [0,0,0,0,0,0,0,0,0], "calib_gyro_bias": [0,0,0,0,0,0,0,0,0,0,0,0],
        "imu_update_rate": 200.0, "accel_noise_std": [0.01,0.01,0.01], "gyro_noise_std": [0.001,0.001,0.001],
        "accel_bias_std": [0.001,0.001,0.001], "gyro_bias_std": [0.0001,0.0001,0.0001],
        "T_mocap_world": {{"px": 0, "py": 0, "pz": 0, "qx": 0, "qy": 0, "qz": 0, "qw": 1}},
        "T_imu_marker": {{"px": 0, "py": 0, "pz": 0, "qx": 0, "qy": 0, "qz": 0, "qw": 1}},
        "mocap_time_offset_ns": 0, "mocap_to_imu_offset_ns": 0, "cam_time_offset_ns": 0
    }}}}"#
    )
}

fn print_people(label: &str, detections: &[Detection], seconds: f64) {
    let people: Vec<_> = detections.iter().filter(|d| d.class_id == PERSON).collect();
    println!(
        "{label}: {} people of {} detections ({:.0} ms)",
        people.len(),
        detections.len(),
        seconds * 1e3
    );
    for d in people {
        let b = &d.bbox;
        println!(
            "  person {:.2}  box x {:.0}..{:.0}  y {:.0}..{:.0}",
            d.score, b.x_min, b.x_max, b.y_min, b.y_max
        );
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let photo = image::open(&args.image)
        .map_err(|e| format!("{}: {e}", args.image.display()))?
        .to_rgb8();
    let (width, height) = photo.dimensions();
    let luma = image::DynamicImage::ImageRgb8(photo.clone()).to_luma8();
    println!("{}: {width}x{height}", args.image.display());

    // The model alone, on the colour photo and on the gray one the task sees.
    let config = YoloxConfig {
        input_width: args.input_size,
        input_height: args.input_size,
        ..YoloxConfig::default()
    };
    let mut detector = YoloxOnnxDetector::load_from_path(&args.model, config)
        .map_err(|e| format!("{}: {e}", args.model.display()))?;
    let rgb = RgbImage::new(width as usize, height as usize, photo.into_raw())
        .map_err(|e| format!("{e:?}"))?;
    let gray = RgbImage::from_gray(width as usize, height as usize, luma.as_raw())
        .map_err(|e| format!("{e:?}"))?;
    for (label, image) in [("colour", &rgb), ("gray", &gray)] {
        // The first run includes ONNX Runtime's warm-up.
        let _ = detector.detect(image);
        let start = Instant::now();
        let detections = detector.detect(image).map_err(|e| format!("{e}"))?;
        print_people(label, &detections, start.elapsed().as_secs_f64());
    }

    // The Copper task: detection, tracking and placement on the floor.
    let dir = std::env::temp_dir().join(format!("copper_people_photo_{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let calibration = dir.join("calibration.json");
    std::fs::write(&calibration, calibration_json(width, height, args.focal_px))
        .map_err(|e| e.to_string())?;
    let mut task = YoloxPeopleTask::open(&PeopleTaskConfig {
        model: Some(args.model.clone()),
        input_size: args.input_size,
        calibration: Some(calibration),
        camera_height_m: Some(args.camera_height_m),
        threaded: args.threaded,
        ..PeopleTaskConfig::default()
    })?;
    let frame = CameraFrame {
        stamp_ns: 0,
        left: GrayImage16::from_mono8(width, height, luma.as_raw()),
        right: None,
    };
    // The IMU at the camera's height, level, at the map origin.
    let pose = MapPose {
        stamp_ns: 0,
        translation: [0.0, 0.0, args.camera_height_m],
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        ..MapPose::default()
    };
    let start = Instant::now();
    let mut placed: Vec<_> = task.feed(Some(&frame), Some(&pose))?.into_iter().collect();
    let cycle = start.elapsed();
    placed.extend(task.finish()?);
    println!(
        "YoloxPeopleTask ({}): cycle {:.1} ms",
        if args.threaded { "threaded" } else { "inline" },
        cycle.as_secs_f64() * 1e3
    );
    for people in &placed {
        println!(
            "  {} placed (boxes cut by the sides or bottom are not)",
            people.people.len()
        );
        for p in &people.people {
            println!(
                "  person {}: {:.2} m ahead, {:+.2} m left, {:.2} m tall (score {:.2})",
                p.id, p.position[0], p.position[1], p.height, p.score
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("copper_people_photo: {error}");
        std::process::exit(1);
    }
}
