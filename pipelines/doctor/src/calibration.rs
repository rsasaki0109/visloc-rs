//! Camera-IMU calibrations: EuRoC `sensor.yaml` files and Kalibr results.

use std::path::{Path, PathBuf};

use nalgebra::{Matrix4, Rotation3};
use visloc_core::types::{Camera, CameraModel};
use yaml_rust2::{Yaml, YamlLoader};

use crate::recording::Recording;

#[derive(Debug, thiserror::Error)]
pub enum CalibrationError {
    #[error("cannot read {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{path}: {message}")]
    Invalid { path: PathBuf, message: String },
}

/// One camera's calibration.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraCalibration {
    /// `None` for a camera model that visloc does not have.
    pub camera: Option<Camera>,
    /// The model as the file names it, e.g. `pinhole + equidistant`.
    pub model_name: String,
    /// Takes a point from the IMU frame to the camera frame, as Kalibr's
    /// `T_cam_imu`.
    pub t_cam_imu: Option<Matrix4<f64>>,
    /// Kalibr's `timeshift_cam_imu`: `t_imu = t_cam + shift`, seconds.
    pub timeshift: f64,
    /// The image topic that the file names.
    pub topic: Option<String>,
}

/// Continuous-time IMU noise, in SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuNoise {
    pub gyro_density: f64,
    pub gyro_walk: f64,
    pub accel_density: f64,
    pub accel_walk: f64,
    pub rate: f64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Calibration {
    pub cameras: Vec<CameraCalibration>,
    pub noise: Option<ImuNoise>,
}

impl Calibration {
    /// The `sensor.yaml` files inside a recording, or the intrinsics of a
    /// bag's `CameraInfo` messages; `None` when `cam0` has neither.
    pub fn from_recording(recording: &Recording) -> Result<Option<Self>, CalibrationError> {
        if recording.cameras.iter().any(|c| c.info.is_some()) {
            let cameras = recording.cameras.iter().map_while(|c| c.info.clone());
            let cameras: Vec<_> = cameras.collect();
            return Ok((!cameras.is_empty()).then_some(Self {
                cameras,
                noise: None,
            }));
        }
        let imu_path = recording.root.join("imu0/sensor.yaml");
        let (mut noise, mut t_body_imu) = (None, Matrix4::identity());
        if imu_path.is_file() {
            let doc = load(&imu_path)?;
            noise = read_noise(&doc);
            if let Some(t) = matrix(&doc["T_BS"]) {
                t_body_imu = t;
            }
        }
        let mut cameras = Vec::new();
        for stream in &recording.cameras {
            let path = recording.root.join(&stream.name).join("sensor.yaml");
            if !path.is_file() {
                break;
            }
            let doc = load(&path)?;
            let mut calibration = read_camera(&path, &doc, cameras.len())?;
            if let Some(t_body_cam) = matrix(&doc["T_BS"]) {
                let inverse = t_body_cam
                    .try_inverse()
                    .ok_or_else(|| invalid(&path, "T_BS is not invertible"))?;
                calibration.t_cam_imu = Some(inverse * t_body_imu);
            }
            cameras.push(calibration);
        }
        Ok((!cameras.is_empty()).then_some(Self { cameras, noise }))
    }

    /// Kalibr's `camchain.yaml` or `camchain-imucam.yaml`.
    pub fn from_kalibr(path: &Path) -> Result<Self, CalibrationError> {
        let doc = load(path)?;
        let mut cameras: Vec<CameraCalibration> = Vec::new();
        for index in 0.. {
            let node = &doc[format!("cam{index}").as_str()];
            if node.is_badvalue() {
                break;
            }
            let mut calibration = read_camera(path, node, index)?;
            calibration.t_cam_imu = matrix(&node["T_cam_imu"]);
            // A chain gives a later camera relative to the one before it.
            if calibration.t_cam_imu.is_none() {
                if let (Some(previous), Some(chain)) = (
                    cameras.last().and_then(|c| c.t_cam_imu),
                    matrix(&node["T_cn_cnm1"]),
                ) {
                    calibration.t_cam_imu = Some(chain * previous);
                }
            }
            calibration.timeshift = number(&node["timeshift_cam_imu"]).unwrap_or(0.0);
            cameras.push(calibration);
        }
        if cameras.is_empty() {
            return Err(invalid(
                path,
                "no cam0: expected Kalibr's camchain.yaml or camchain-imucam.yaml",
            ));
        }
        Ok(Self {
            cameras,
            noise: None,
        })
    }

    /// Adds the noise of Kalibr's `imu.yaml` (or of its `imu0` entry).
    pub fn with_kalibr_imu(mut self, path: &Path) -> Result<Self, CalibrationError> {
        let doc = load(path)?;
        let noise = read_noise(&doc).or_else(|| read_noise(&doc["imu0"]));
        self.noise = Some(noise.ok_or_else(|| {
            invalid(
                path,
                "expected gyroscope_noise_density, gyroscope_random_walk, \
                 accelerometer_noise_density, accelerometer_random_walk and update_rate",
            )
        })?);
        Ok(self)
    }
}

impl CameraCalibration {
    /// The rotation part of [`Self::t_cam_imu`], when it is a rotation.
    pub fn r_cam_imu(&self) -> Option<Rotation3<f64>> {
        rotation_of(self.t_cam_imu.as_ref()?)
    }
}

/// The upper left block of `t` if it is a rotation to within a file's
/// rounding.
pub(crate) fn rotation_of(t: &Matrix4<f64>) -> Option<Rotation3<f64>> {
    let r = t.fixed_view::<3, 3>(0, 0).into_owned();
    let error = (r.transpose() * r - nalgebra::Matrix3::identity()).amax();
    (error < 1e-2 && r.determinant() > 0.0).then(|| Rotation3::from_matrix(&r))
}

fn invalid(path: &Path, message: impl Into<String>) -> CalibrationError {
    CalibrationError::Invalid {
        path: path.to_path_buf(),
        message: message.into(),
    }
}

fn load(path: &Path) -> Result<Yaml, CalibrationError> {
    let text = std::fs::read_to_string(path).map_err(|source| CalibrationError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    // OpenCV writes `%YAML:1.0`, which is not a YAML directive.
    let text: String = text
        .lines()
        .filter(|line| !line.starts_with("%YAML"))
        .flat_map(|line| [line, "\n"])
        .collect();
    YamlLoader::load_from_str(&text)
        .map_err(|error| invalid(path, format!("not YAML: {error}")))?
        .into_iter()
        .next()
        .ok_or_else(|| invalid(path, "empty file"))
}

fn number(node: &Yaml) -> Option<f64> {
    match node {
        Yaml::Integer(value) => Some(*value as f64),
        Yaml::Real(value) => value.parse().ok(),
        _ => None,
    }
}

fn numbers(node: &Yaml) -> Option<Vec<f64>> {
    node.as_vec()?.iter().map(number).collect()
}

/// Four rows of four (Kalibr), sixteen numbers, or a `data:` block of them
/// (EuRoC).
fn matrix(node: &Yaml) -> Option<Matrix4<f64>> {
    let node = if node["data"].is_badvalue() {
        node
    } else {
        &node["data"]
    };
    let values = match numbers(node) {
        Some(values) => values,
        None => node
            .as_vec()?
            .iter()
            .map(numbers)
            .collect::<Option<Vec<_>>>()?
            .concat(),
    };
    (values.len() == 16).then(|| Matrix4::from_row_slice(&values))
}

fn read_noise(node: &Yaml) -> Option<ImuNoise> {
    Some(ImuNoise {
        gyro_density: number(&node["gyroscope_noise_density"])?,
        gyro_walk: number(&node["gyroscope_random_walk"])?,
        accel_density: number(&node["accelerometer_noise_density"])?,
        accel_walk: number(&node["accelerometer_random_walk"])?,
        rate: number(&node["rate_hz"]).or_else(|| number(&node["update_rate"]))?,
    })
}

fn read_camera(
    path: &Path,
    node: &Yaml,
    index: usize,
) -> Result<CameraCalibration, CalibrationError> {
    let missing = |field: &str| invalid(path, format!("cam{index}: missing or malformed {field}"));
    let model = node["camera_model"]
        .as_str()
        .ok_or_else(|| missing("camera_model"))?;
    let distortion = node["distortion_model"].as_str().unwrap_or("none");
    let intrinsics = numbers(&node["intrinsics"]).ok_or_else(|| missing("intrinsics"))?;
    let coefficients = numbers(&node["distortion_coeffs"])
        .or_else(|| numbers(&node["distortion_coefficients"]))
        .unwrap_or_default();
    let resolution = numbers(&node["resolution"])
        .filter(|r| r.len() == 2)
        .ok_or_else(|| missing("resolution"))?;

    let pinhole = |model: CameraModel, extra: usize| {
        let mut params = intrinsics.get(..4)?.to_vec();
        params.extend(coefficients.get(..extra)?);
        Some((model, params))
    };
    let parsed = match (model, distortion) {
        ("pinhole", "radtan" | "radial-tangential" | "plumb_bob") => {
            pinhole(CameraModel::OpenCv, 4)
        }
        ("pinhole", "equi" | "equidistant") => pinhole(CameraModel::OpenCvFisheye, 4),
        ("pinhole", "fov") => pinhole(CameraModel::Fov, 1),
        ("pinhole", "none") => pinhole(CameraModel::Pinhole, 0),
        // Kalibr's order is xi, alpha, fu, fv, pu, pv.
        ("ds", _) => intrinsics.get(..6).map(|k| {
            (
                CameraModel::DoubleSphere,
                vec![k[2], k[3], k[4], k[5], k[0], k[1]],
            )
        }),
        _ => None,
    };
    let known = matches!(
        (model, distortion),
        (
            "pinhole",
            "radtan" | "radial-tangential" | "plumb_bob" | "equi" | "equidistant" | "fov" | "none"
        ) | ("ds", _)
    );
    if known && parsed.is_none() {
        return Err(missing("intrinsics or distortion coefficients"));
    }
    Ok(CameraCalibration {
        camera: parsed.map(|(model, params)| Camera {
            id: index as u64,
            model,
            width: resolution[0] as u32,
            height: resolution[1] as u32,
            params,
        }),
        model_name: format!("{model} + {distortion}"),
        t_cam_imu: None,
        timeshift: 0.0,
        topic: node["rostopic"].as_str().map(str::to_string),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(name: &str, text: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("visloc-doctor-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, text).unwrap();
        path
    }

    #[test]
    fn reads_kalibr_camchain_and_imu() {
        let path = write(
            "camchain-imucam.yaml",
            "cam0:
  T_cam_imu:
  - [0.0, -1.0, 0.0, 0.1]
  - [1.0, 0.0, 0.0, 0.2]
  - [0.0, 0.0, 1.0, 0.3]
  - [0.0, 0.0, 0.0, 1.0]
  camera_model: pinhole
  distortion_coeffs: [0.1, 0.2, 0.3, 0.4]
  distortion_model: equidistant
  intrinsics: [190, 191.5, 254.0, 256.0]
  resolution: [512, 512]
  timeshift_cam_imu: -0.0125
cam1:
  T_cn_cnm1:
  - [1.0, 0.0, 0.0, -0.1]
  - [0.0, 1.0, 0.0, 0.0]
  - [0.0, 0.0, 1.0, 0.0]
  - [0.0, 0.0, 0.0, 1.0]
  camera_model: eucm
  distortion_coeffs: []
  distortion_model: none
  intrinsics: [0.6, 1.0, 190, 190, 254, 256]
  resolution: [512, 512]
",
        );
        let imu = write(
            "imu.yaml",
            "accelerometer_noise_density: 1.0e-03
accelerometer_random_walk: 2e-4
gyroscope_noise_density: 0.0003
gyroscope_random_walk: 4.0e-06
update_rate: 200
",
        );
        let calibration = Calibration::from_kalibr(&path)
            .unwrap()
            .with_kalibr_imu(&imu)
            .unwrap();
        let cam0 = &calibration.cameras[0];
        let camera = cam0.camera.as_ref().unwrap();
        assert_eq!(camera.model, CameraModel::OpenCvFisheye);
        assert_eq!(
            camera.params,
            [190.0, 191.5, 254.0, 256.0, 0.1, 0.2, 0.3, 0.4]
        );
        assert_eq!(cam0.timeshift, -0.0125);
        assert_eq!(cam0.t_cam_imu.unwrap()[(0, 1)], -1.0);
        let cam1 = &calibration.cameras[1];
        assert!(cam1.camera.is_none());
        assert!(cam1.t_cam_imu.unwrap()[(0, 3)].abs() < 1e-12);
        let noise = calibration.noise.unwrap();
        assert_eq!((noise.accel_density, noise.rate), (1e-3, 200.0));
    }

    #[test]
    fn a_missing_field_is_named() {
        let path = write("broken.yaml", "cam0:\n  camera_model: pinhole\n");
        let error = Calibration::from_kalibr(&path).unwrap_err().to_string();
        assert!(error.contains("intrinsics"), "{error}");
    }

    #[test]
    fn a_reflection_is_not_a_rotation() {
        let mut t = Matrix4::identity();
        assert!(rotation_of(&t).is_some());
        t[(0, 0)] = -1.0;
        assert!(rotation_of(&t).is_none());
    }
}
