//! COLMAP text sparse models (`cameras.txt`, `images.txt`, `points3D.txt`)
//! as multi-view stereo reads them: each image's name and pose, and which
//! 3D points it observes.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3};
use thiserror::Error;

/// Why a sparse model could not be read.
#[derive(Debug, Error)]
pub enum ModelError {
    #[error("reading {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{file}: {message}: {line:?}")]
    Parse {
        file: &'static str,
        line: String,
        message: &'static str,
    },
}

/// One camera of `cameras.txt`.
#[derive(Debug, Clone, PartialEq)]
pub struct Camera {
    pub id: u32,
    pub model: String,
    pub width: u32,
    pub height: u32,
    pub params: Vec<f64>,
}

impl Camera {
    /// `(fx, fy, cx, cy)` of a `PINHOLE` or `SIMPLE_PINHOLE` camera (COLMAP's
    /// convention: the upper-left pixel's centre is at `(0.5, 0.5)`).
    pub fn pinhole(&self) -> Option<(f64, f64, f64, f64)> {
        match (self.model.as_str(), self.params.as_slice()) {
            ("PINHOLE", &[fx, fy, cx, cy]) => Some((fx, fy, cx, cy)),
            ("SIMPLE_PINHOLE", &[f, cx, cy]) => Some((f, f, cx, cy)),
            _ => None,
        }
    }

    /// Projects a point in camera coordinates to pixels (COLMAP's
    /// convention) for the `SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`,
    /// `RADIAL`, `OPENCV` and `FULL_OPENCV` models; `None` behind the camera
    /// or for another model.
    pub fn project(&self, p: &Vector3<f64>) -> Option<[f64; 2]> {
        if p.z <= 0.0 {
            return None;
        }
        let (x, y) = (p.x / p.z, p.y / p.z);
        let radial = |k1: f64, k2: f64, k3: f64, x: f64, y: f64| {
            let r2 = x * x + y * y;
            1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        };
        let (fx, fy, cx, cy, u, v) = match (self.model.as_str(), self.params.as_slice()) {
            ("SIMPLE_PINHOLE", &[f, cx, cy]) => (f, f, cx, cy, x, y),
            ("PINHOLE", &[fx, fy, cx, cy]) => (fx, fy, cx, cy, x, y),
            ("SIMPLE_RADIAL", &[f, cx, cy, k]) => {
                let d = radial(k, 0.0, 0.0, x, y);
                (f, f, cx, cy, x * d, y * d)
            }
            ("RADIAL", &[f, cx, cy, k1, k2]) => {
                let d = radial(k1, k2, 0.0, x, y);
                (f, f, cx, cy, x * d, y * d)
            }
            ("OPENCV", &[fx, fy, cx, cy, k1, k2, p1, p2]) => {
                let d = radial(k1, k2, 0.0, x, y);
                let r2 = x * x + y * y;
                (
                    fx,
                    fy,
                    cx,
                    cy,
                    x * d + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
                    y * d + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
                )
            }
            ("FULL_OPENCV", &[fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6]) => {
                let r2 = x * x + y * y;
                let d = radial(k1, k2, k3, x, y) / radial(k4, k5, k6, x, y);
                (
                    fx,
                    fy,
                    cx,
                    cy,
                    x * d + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
                    y * d + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
                )
            }
            _ => return None,
        };
        Some([fx * u + cx, fy * v + cy])
    }
}

/// One image of `images.txt`.
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    pub id: u32,
    pub camera_id: u32,
    pub name: String,
    /// World-to-camera rotation as `(w, x, y, z)`.
    pub qvec: [f64; 4],
    /// World-to-camera translation.
    pub tvec: [f64; 3],
    /// The 3D point each keypoint observes, if any.
    pub point3d_ids: Vec<Option<u64>>,
    /// Each keypoint's pixel position (parallel to `point3d_ids`).
    pub keypoints: Vec<[f64; 2]>,
}

impl Image {
    /// World-to-camera rotation matrix.
    pub fn rotation(&self) -> Matrix3<f64> {
        let [w, x, y, z] = self.qvec;
        UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z))
            .to_rotation_matrix()
            .into_inner()
    }

    /// World-to-camera translation.
    pub fn translation(&self) -> Vector3<f64> {
        Vector3::from(self.tvec)
    }

    /// The camera centre in world coordinates.
    pub fn center(&self) -> Vector3<f64> {
        -(self.rotation().transpose() * self.translation())
    }
}

/// One point of `points3D.txt`.
#[derive(Debug, Clone, PartialEq)]
pub struct Point3D {
    pub id: u64,
    pub xyz: Vector3<f64>,
    /// Colour (black when the file has none).
    pub rgb: [u8; 3],
    /// Mean reprojection error the file states (pixels; `NaN` if absent).
    pub error: f64,
    /// Number of observations in the track.
    pub track_len: usize,
}

/// A COLMAP sparse model; images in file order.
#[derive(Debug, Clone, Default)]
pub struct SparseModel {
    pub cameras: HashMap<u32, Camera>,
    pub images: Vec<Image>,
    pub points: HashMap<u64, Point3D>,
}

/// A model directory's `crs.txt` (written by `geo_export` and
/// `georeference --crs`; `visloc_io::geo_frame::ModelFrame`), as the raster
/// and point-cloud writers need it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CrsInfo {
    /// `CRS` line, e.g. `EPSG:6677`.
    pub crs: String,
    /// The EPSG code, when `crs` is one.
    pub epsg: Option<u32>,
    pub name: Option<String>,
    /// `ellipsoidal` or `orthometric`.
    pub heights: Option<String>,
    pub geoid: Option<String>,
    /// Model coordinates = CRS coordinates − offset.
    pub offset: [f64; 3],
}

/// Reads `dir/crs.txt`, if there is one.
pub fn read_crs_info(dir: &Path) -> Result<Option<CrsInfo>, ModelError> {
    const FILE: &str = "crs.txt";
    let path = dir.join(FILE);
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Ok(None);
    };
    let mut info = CrsInfo::default();
    for line in data_lines(&text) {
        let (key, value) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let value = value.trim();
        match key {
            "CRS" => {
                info.crs = value.to_string();
                info.epsg = value.strip_prefix("EPSG:").and_then(|c| c.parse().ok());
            }
            "NAME" => info.name = Some(value.to_string()),
            "HEIGHTS" => info.heights = Some(value.to_string()),
            "GEOID" => info.geoid = Some(value.to_string()),
            "OFFSET" => {
                let tokens: Vec<&str> = value.split_whitespace().collect();
                if tokens.len() != 3 {
                    return Err(ModelError::Parse {
                        file: FILE,
                        line: line.to_owned(),
                        message: "OFFSET needs three values",
                    });
                }
                for k in 0..3 {
                    info.offset[k] = field(&tokens, k, FILE, line)?;
                }
            }
            _ => {}
        }
    }
    Ok(Some(info))
}

/// Reads a `cameras.txt` on its own.
pub fn read_cameras_txt(path: &Path) -> Result<HashMap<u32, Camera>, ModelError> {
    let text = std::fs::read_to_string(path).map_err(|source| ModelError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    parse_cameras(&text)
}

/// Reads `cameras.txt`, `images.txt` and `points3D.txt` from `dir`.
pub fn read_text_model(dir: &Path) -> Result<SparseModel, ModelError> {
    let read = |name: &str| {
        let path = dir.join(name);
        std::fs::read_to_string(&path).map_err(|source| ModelError::Io { path, source })
    };
    Ok(SparseModel {
        cameras: parse_cameras(&read("cameras.txt")?)?,
        images: parse_images(&read("images.txt")?)?,
        points: parse_points(&read("points3D.txt")?)?,
    })
}

fn data_lines(contents: &str) -> impl Iterator<Item = &str> {
    contents
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
}

fn field<T: std::str::FromStr>(
    tokens: &[&str],
    index: usize,
    file: &'static str,
    line: &str,
) -> Result<T, ModelError> {
    tokens
        .get(index)
        .and_then(|token| token.parse().ok())
        .ok_or_else(|| ModelError::Parse {
            file,
            line: line.to_owned(),
            message: "missing or malformed field",
        })
}

fn parse_cameras(contents: &str) -> Result<HashMap<u32, Camera>, ModelError> {
    const FILE: &str = "cameras.txt";
    let mut cameras = HashMap::new();
    for line in data_lines(contents) {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let camera = Camera {
            id: field(&tokens, 0, FILE, line)?,
            model: field(&tokens, 1, FILE, line)?,
            width: field(&tokens, 2, FILE, line)?,
            height: field(&tokens, 3, FILE, line)?,
            params: (4..tokens.len())
                .map(|i| field(&tokens, i, FILE, line))
                .collect::<Result<_, _>>()?,
        };
        cameras.insert(camera.id, camera);
    }
    Ok(cameras)
}

fn parse_images(contents: &str) -> Result<Vec<Image>, ModelError> {
    const FILE: &str = "images.txt";
    let mut images = Vec::new();
    // Each image is a header line and a (possibly empty) keypoint line, so
    // empty lines are kept here.
    let mut lines = contents
        .lines()
        .map(str::trim)
        .filter(|line| !line.starts_with('#'));
    while let Some(header) = lines.next() {
        if header.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = header.split_whitespace().collect();
        if tokens.len() < 10 {
            return Err(ModelError::Parse {
                file: FILE,
                line: header.to_owned(),
                message: "expected IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME",
            });
        }
        let points_line = lines.next().unwrap_or("");
        let point_tokens: Vec<&str> = points_line.split_whitespace().collect();
        if !point_tokens.len().is_multiple_of(3) {
            return Err(ModelError::Parse {
                file: FILE,
                line: points_line.to_owned(),
                message: "expected (X, Y, POINT3D_ID) triples",
            });
        }
        let malformed = || ModelError::Parse {
            file: FILE,
            line: points_line.to_owned(),
            message: "malformed keypoint triple",
        };
        let mut point3d_ids = Vec::with_capacity(point_tokens.len() / 3);
        let mut keypoints = Vec::with_capacity(point_tokens.len() / 3);
        for chunk in point_tokens.chunks_exact(3) {
            let id: i64 = chunk[2].parse().map_err(|_| malformed())?;
            let x: f64 = chunk[0].parse().map_err(|_| malformed())?;
            let y: f64 = chunk[1].parse().map_err(|_| malformed())?;
            point3d_ids.push(u64::try_from(id).ok());
            keypoints.push([x, y]);
        }
        images.push(Image {
            id: field(&tokens, 0, FILE, header)?,
            qvec: [
                field(&tokens, 1, FILE, header)?,
                field(&tokens, 2, FILE, header)?,
                field(&tokens, 3, FILE, header)?,
                field(&tokens, 4, FILE, header)?,
            ],
            tvec: [
                field(&tokens, 5, FILE, header)?,
                field(&tokens, 6, FILE, header)?,
                field(&tokens, 7, FILE, header)?,
            ],
            camera_id: field(&tokens, 8, FILE, header)?,
            // Names may contain spaces: everything after the camera id.
            name: tokens[9..].join(" "),
            point3d_ids,
            keypoints,
        });
    }
    Ok(images)
}

fn parse_points(contents: &str) -> Result<HashMap<u64, Point3D>, ModelError> {
    const FILE: &str = "points3D.txt";
    let mut points = HashMap::new();
    for line in data_lines(contents) {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let point = Point3D {
            id: field(&tokens, 0, FILE, line)?,
            xyz: Vector3::new(
                field(&tokens, 1, FILE, line)?,
                field(&tokens, 2, FILE, line)?,
                field(&tokens, 3, FILE, line)?,
            ),
            rgb: [4, 5, 6].map(|i| tokens.get(i).and_then(|t| t.parse().ok()).unwrap_or(0)),
            error: tokens
                .get(7)
                .and_then(|t| t.parse().ok())
                .unwrap_or(f64::NAN),
            track_len: tokens.len().saturating_sub(8) / 2,
        };
        points.insert(point.id, point);
    }
    Ok(points)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_small_model() {
        let cameras = parse_cameras(
            "# comment\n1 PINHOLE 640 480 500 501 320 240\n2 SIMPLE_PINHOLE 100 80 90 50 40\n",
        )
        .unwrap();
        assert_eq!(cameras[&1].pinhole(), Some((500.0, 501.0, 320.0, 240.0)));
        assert_eq!(cameras[&2].pinhole(), Some((90.0, 90.0, 50.0, 40.0)));

        let images = parse_images(
            "# header\n3 1 0 0 0 0.5 0 0 1 dir/a b.jpg\n10 20 7 30 40 -1\n4 1 0 0 0 0 0 0 2 c.png\n\n",
        )
        .unwrap();
        assert_eq!(images.len(), 2);
        assert_eq!(images[0].name, "dir/a b.jpg");
        assert_eq!(images[0].point3d_ids, vec![Some(7), None]);
        assert_eq!(images[0].center(), Vector3::new(-0.5, 0.0, 0.0));
        assert!(images[1].point3d_ids.is_empty());

        let points = parse_points("7 1 2 3 255 0 0 0.5 3 0\n").unwrap();
        assert_eq!(points[&7].xyz, Vector3::new(1.0, 2.0, 3.0));
        assert_eq!(points[&7].rgb, [255, 0, 0]);
        assert_eq!(points[&7].track_len, 1);
        assert_eq!(images[0].keypoints, vec![[10.0, 20.0], [30.0, 40.0]]);
    }

    #[test]
    fn projects_with_distortion() {
        let cam = |model: &str, params: Vec<f64>| Camera {
            id: 1,
            model: model.into(),
            width: 100,
            height: 100,
            params,
        };
        let p = Vector3::new(0.2, -0.1, 2.0);
        let pin = cam("PINHOLE", vec![100.0, 100.0, 50.0, 50.0])
            .project(&p)
            .unwrap();
        assert_eq!(pin, [60.0, 45.0]);
        // r^2 = 0.0125; k = 0.1 scales by 1.00125.
        let sr = cam("SIMPLE_RADIAL", vec![100.0, 50.0, 50.0, 0.1])
            .project(&p)
            .unwrap();
        assert!((sr[0] - (50.0 + 10.0 * 1.00125)).abs() < 1e-12);
        let cv = cam("OPENCV", vec![100.0, 100.0, 50.0, 50.0, 0.1, 0.0, 0.0, 0.0])
            .project(&p)
            .unwrap();
        assert!((cv[0] - sr[0]).abs() < 1e-12);
        assert!(cam("PINHOLE", vec![1.0, 1.0, 0.0, 0.0])
            .project(&-p)
            .is_none());
    }
}
