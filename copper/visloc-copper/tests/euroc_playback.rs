//! The example graph (`examples/copperconfig.ron`: `EurocSource` ->
//! `BasaltVioTask` -> `TumTrajectorySink`) on a synthetic sequence in EuRoC
//! layout, checked against the repository's direct path: the Basalt adapter
//! fed `EurocSensorDataset::frame` as `basalt_euroc_vio_demo` does.

mod common;

use std::path::{Path, PathBuf};

use common::*;
use cu29::prelude::*;
use visloc_basalt::{BasaltCalibration, BasaltVioEstimatorAdapter, EurocSensorDataset};
use visloc_copper::vio::{VioOptions, VioSetup};

#[copper_runtime(config = "examples/copperconfig.ron")]
struct PlaybackApp {}

const FRAMES: i64 = 25;

/// Writes `FRAMES` stereo frames of the static synthetic rig and its IMU as
/// a EuRoC (ASL) sequence under `root`.
fn write_sequence(root: &Path) {
    let mut rig = SyntheticStereo::new();
    let mut imu_csv = String::from("#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z\n");
    let mut manifests = [String::new(), String::new()];
    for (camera, manifest) in manifests.iter_mut().enumerate() {
        std::fs::create_dir_all(root.join(format!("mav0/cam{camera}/data"))).unwrap();
        *manifest = String::from("#timestamp [ns],filename\n");
    }
    for index in 0..FRAMES {
        let (batch, frame) = rig.frame(index);
        for s in &batch.samples {
            let [gx, gy, gz] = s.gyro_rad_s;
            let [ax, ay, az] = s.accel_m_s2;
            imu_csv.push_str(&format!("{},{gx},{gy},{gz},{ax},{ay},{az}\n", s.stamp_ns));
        }
        let images = [frame.left, frame.right.unwrap()];
        for (camera, image) in images.iter().enumerate() {
            let name = format!("{}.png", frame.stamp_ns);
            manifests[camera].push_str(&format!("{},{name}\n", frame.stamp_ns));
            let luma: Vec<u8> = image.pixels.iter().map(|&p| (p >> 8) as u8).collect();
            image::GrayImage::from_raw(image.width, image.height, luma)
                .unwrap()
                .save(root.join(format!("mav0/cam{camera}/data/{name}")))
                .unwrap();
        }
    }
    // IMU past the last frame, so the last frame's interval is complete.
    let last_ns = START_NS + (FRAMES - 1) * CAMERA_PERIOD_NS;
    for step in 1..=3 {
        imu_csv.push_str(&format!(
            "{},0,0,0,9.81,0,0\n",
            last_ns + step * IMU_PERIOD_NS
        ));
    }
    std::fs::create_dir_all(root.join("mav0/imu0")).unwrap();
    std::fs::write(root.join("mav0/imu0/data.csv"), imu_csv).unwrap();
    for (camera, manifest) in manifests.iter().enumerate() {
        std::fs::write(root.join(format!("mav0/cam{camera}/data.csv")), manifest).unwrap();
    }
}

fn node<'g>(graph: &'g mut CuGraph, name: &str) -> &'g mut Node {
    let id = graph.get_node_id_by_name(name).unwrap();
    graph.get_node_mut(id).unwrap()
}

fn graph_config(dataset: &Path, output: &Path) -> CuConfig {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/copperconfig.ron");
    let mut config = read_configuration(path).unwrap();
    let graph = config.get_graph_mut(None).unwrap();
    let calibration = euroc_calibration_path().display().to_string();
    let basalt_config = euroc_config_path().display().to_string();
    let euroc = node(graph, "euroc");
    euroc.set_param("dataset", dataset.display().to_string());
    euroc.set_param("calibration", calibration.clone());
    euroc.set_param("config", basalt_config.clone());
    let vio = node(graph, "vio");
    vio.set_param("calibration", calibration);
    vio.set_param("config", basalt_config);
    node(graph, "trajectory").set_param("path", output.display().to_string());
    config
}

/// The direct path's trajectory as TUM lines.
fn direct_trajectory(dataset: &Path) -> Vec<String> {
    let calibration_path: PathBuf = euroc_calibration_path();
    let config_path: PathBuf = euroc_config_path();
    let reader = EurocSensorDataset::open(dataset, &calibration_path, &config_path).unwrap();
    // The same config overrides as the VIO task (urgent-keyframe defaults).
    let setup =
        VioSetup::from_files(&calibration_path, &config_path, &VioOptions::default()).unwrap();
    let calibration: &BasaltCalibration = &setup.calibration;
    let mut adapter = BasaltVioEstimatorAdapter::from_config(calibration, &setup.config).unwrap();
    (0..reader.frame_count())
        .map(|index| {
            let frame = reader.frame(index).unwrap();
            let stamp_ns = frame.timestamp_ns;
            let output = adapter.process_without_marg_data_no_trace(frame).unwrap();
            let pose = &output.estimator.state.imu_to_world;
            let q = pose.rotation.quaternion();
            let t = pose.translation;
            format!(
                "{:.9} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9}",
                stamp_ns as f64 * 1e-9,
                t.x,
                t.y,
                t.z,
                q.i,
                q.j,
                q.k,
                q.w
            )
        })
        .collect()
}

#[test]
fn example_graph_reproduces_the_direct_euroc_trajectory() {
    let dir = tempfile::tempdir().unwrap();
    let dataset = dir.path().join("sequence");
    write_sequence(&dataset);
    let output = dir.path().join("trajectory.txt");
    let mut app = PlaybackApp::builder()
        .with_config(graph_config(&dataset, &output))
        .with_log_path(dir.path().join("playback.copper"), Some(64 * 1024 * 1024))
        .unwrap()
        .build()
        .unwrap()
        .start()
        .unwrap();
    // Two cycles past the end: the source then outputs nothing.
    for _ in 0..FRAMES + 2 {
        app.run_one_iteration().unwrap();
    }
    drop(app.stop().unwrap());
    let copper: Vec<String> = std::fs::read_to_string(&output)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    let direct = direct_trajectory(&dataset);
    assert_eq!(direct.len(), FRAMES as usize);
    assert_eq!(copper, direct);
}
