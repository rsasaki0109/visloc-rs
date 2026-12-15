//! Synthetic sensor data shared by the integration tests (the same static
//! textured stereo rig as `ros2/visloc-ros2`'s tests).
#![allow(dead_code)]

pub mod colmap_map;
pub mod fusion_rig;

use std::path::PathBuf;

use visloc_copper::msgs::{CameraFrame, GrayImage16, ImuBatch, ImuMeasurement};

pub const CAMERA_PERIOD_NS: i64 = 50_000_000; // 20 Hz
pub const IMU_PERIOD_NS: i64 = 5_000_000; // 200 Hz
pub const START_NS: i64 = 1_700_000_000_000_000_000;
pub const WIDTH: u32 = 752;
pub const HEIGHT: u32 = 480;

pub fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The Basalt EuRoC calibration/config pair the online demo documents.
pub fn euroc_calibration_path() -> PathBuf {
    repo_root().join("configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json")
}

pub fn euroc_config_path() -> PathBuf {
    repo_root().join("configs/basalt/variants/official_euroc_ds/euroc_config.json")
}

/// Deterministic multi-octave value noise in `[0, 255]`.
pub fn texture(width: usize, height: usize, seed: u64) -> Vec<u8> {
    let hash = |x: i64, y: i64, octave: u64| -> f64 {
        let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ seed.wrapping_mul(0x1656_67B1_9E37_79F9)
            ^ octave.wrapping_mul(0x27D4_EB2F_1656_67C5);
        h ^= h >> 33;
        h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 33;
        (h >> 11) as f64 / (1u64 << 53) as f64
    };
    let smooth = |t: f64| t * t * (3.0 - 2.0 * t);
    let mut raw = vec![0.0f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut value = 0.0;
            let mut weight_sum = 0.0;
            for (octave, cell) in [(0u64, 48.0), (1, 23.0), (2, 11.0), (3, 5.0)] {
                let fx = x as f64 / cell;
                let fy = y as f64 / cell;
                let (x0, y0) = (fx.floor() as i64, fy.floor() as i64);
                let (tx, ty) = (smooth(fx - x0 as f64), smooth(fy - y0 as f64));
                let a = hash(x0, y0, octave);
                let b = hash(x0 + 1, y0, octave);
                let c = hash(x0, y0 + 1, octave);
                let d = hash(x0 + 1, y0 + 1, octave);
                let v = (a * (1.0 - tx) + b * tx) * (1.0 - ty) + (c * (1.0 - tx) + d * tx) * ty;
                let weight = 1.0 / (octave as f64 + 1.0);
                value += v * weight;
                weight_sum += weight;
            }
            raw[y * width + x] = value / weight_sum;
        }
    }
    let min = raw.iter().copied().fold(f64::INFINITY, f64::min);
    let max = raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    raw.iter()
        .map(|v| ((v - min) / (max - min) * 255.0).round().clamp(0.0, 255.0) as u8)
        .collect()
}

/// `out(x, y) = src(x + shift, y)` with edge clamping.
pub fn shift_horizontally(src: &[u8], width: usize, height: usize, shift: i64) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let sx = (x as i64 + shift).clamp(0, width as i64 - 1) as usize;
            out[y * width + x] = src[y * width + sx];
        }
    }
    out
}

/// A static textured stereo rig (right = left shifted by a constant
/// disparity) with a stationary IMU (specific force along +x, EuRoC's IMU
/// mounting), emitting what a camera and an IMU driver would.
pub struct SyntheticStereo {
    left: GrayImage16,
    right: GrayImage16,
    next_imu_ns: i64,
}

impl SyntheticStereo {
    pub fn new() -> Self {
        let (width, height) = (WIDTH as usize, HEIGHT as usize);
        let left = texture(width, height, 7);
        let right = shift_horizontally(&left, width, height, 12);
        Self {
            left: GrayImage16::from_mono8(WIDTH, HEIGHT, &left),
            right: GrayImage16::from_mono8(WIDTH, HEIGHT, &right),
            next_imu_ns: START_NS - 100 * IMU_PERIOD_NS,
        }
    }

    /// Frame `index` and the IMU readings up to its stamp.
    pub fn frame(&mut self, index: i64) -> (ImuBatch, CameraFrame) {
        let stamp_ns = START_NS + index * CAMERA_PERIOD_NS;
        let mut samples = Vec::new();
        while self.next_imu_ns <= stamp_ns {
            samples.push(ImuMeasurement::new(
                self.next_imu_ns,
                [0.0; 3],
                [9.81, 0.0, 0.0],
            ));
            self.next_imu_ns += IMU_PERIOD_NS;
        }
        let frame = CameraFrame {
            stamp_ns,
            left: self.left.clone(),
            right: Some(self.right.clone()),
        };
        (ImuBatch { samples }, frame)
    }
}

/// Image size of the synthetic saved Basalt map.
pub const MAP_WIDTH: usize = 752;
pub const MAP_HEIGHT: usize = 480;

/// The image the synthetic Basalt map was built from; localizing it gives
/// the identity camera pose.
pub fn map_image() -> Vec<u8> {
    texture(MAP_WIDTH, MAP_HEIGHT, 11)
}

/// Writes a map in the `basalt_euroc_online_slam_demo --save-map` layout
/// (as `ros2/visloc-ros2`'s tests do): one pinhole camera at the map origin
/// with `T_imu_cam = I`, and one landmark per ORB corner of [`map_image`]
/// back-projected to one of several depths.
pub fn write_basalt_map(dir: &std::path::Path) {
    use nalgebra::Point3;
    use visloc_basalt::mapper::{
        compute_angles, compute_descriptors, detect_keypoints_mapping, orb_descriptor_to_f32,
    };
    use visloc_core::geometry::{Pose, SE3};
    use visloc_core::types::{
        Camera, CameraModel, Frame, Keyframe, Landmark, LandmarkDescriptorStore, Observation,
        VisualMap,
    };

    let pixels = map_image().iter().map(|&v| u16::from(v) << 8).collect();
    let image = visloc_basalt::RawU16Image::new(MAP_WIDTH, MAP_HEIGHT, pixels).unwrap();
    let corners = detect_keypoints_mapping(&image, 800);
    let angles = compute_angles(&image, &corners, true);
    let descriptors = compute_descriptors(&image, &corners, &angles).unwrap();
    assert!(corners.len() > 200, "{} ORB corners", corners.len());

    let camera = Camera {
        id: 1,
        model: CameraModel::Pinhole,
        width: MAP_WIDTH as u32,
        height: MAP_HEIGHT as u32,
        params: vec![420.0, 420.0, 376.0, 240.0],
    };
    let mut map = VisualMap::new();
    map.cameras.insert(1, camera);
    let mut frame = Frame::new(1, 1);
    frame.pose = Some(Pose {
        world_to_camera: SE3::identity(),
    });
    let mut keyframe = Keyframe {
        frame,
        observations: Vec::new(),
    };
    let mut store = LandmarkDescriptorStore::new();
    for (index, (corner, descriptor)) in corners.iter().zip(&descriptors).enumerate() {
        let depth = 3.0 + 0.5 * ((index * 7) % 5) as f64;
        let point = Point3::new(
            (corner.x - 376.0) / 420.0 * depth,
            (corner.y - 240.0) / 420.0 * depth,
            depth,
        );
        let observation = Observation {
            frame_id: 1,
            landmark_id: index as u64,
            keypoint_index: index,
            xy: *corner,
        };
        keyframe.frame.keypoints.push(*corner);
        keyframe.observations.push(observation.clone());
        let mut landmark = Landmark::new(index as u64, point);
        landmark.observations.push(observation);
        map.landmarks.insert(index as u64, landmark);
        store.insert(index as u64, orb_descriptor_to_f32(descriptor));
    }
    map.keyframes.insert(1, keyframe);
    std::fs::create_dir_all(dir).unwrap();
    visloc_io::colmap::write_colmap_text_model(&map, dir.join("sparse")).unwrap();
    visloc_io::descriptors::write_landmark_descriptors_txt(
        &store,
        dir.join("landmark_descriptors.txt"),
    )
    .unwrap();
    let summary = serde_json::json!({
        "schema": visloc_map_localize::MAP_SCHEMA,
        "feature_max_points": 800,
        "cameras": [{"camera_id": 1, "t_imu_cam": {
            "translation": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}],
    });
    std::fs::write(dir.join("map.json"), summary.to_string()).unwrap();
}

/// [`euroc_config_path`]'s config with a keyframe on every frame, so a short
/// synthetic run marginalizes keyframes into mapper packets (as
/// `ros2/visloc-ros2`'s mapper tests do).
pub fn keyframe_every_frame_config_json() -> String {
    let config = std::fs::read_to_string(euroc_config_path()).unwrap();
    let mut config: serde_json::Value = serde_json::from_str(&config).unwrap();
    let values = config["value0"].as_object_mut().unwrap();
    values.insert(
        "config.vio_new_kf_keypoints_thresh".into(),
        serde_json::json!(1.1),
    );
    values.insert(
        "config.vio_min_frames_after_kf".into(),
        serde_json::json!(0),
    );
    serde_json::to_string_pretty(&config).unwrap()
}
