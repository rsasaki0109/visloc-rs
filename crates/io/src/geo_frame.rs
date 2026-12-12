//! The coordinate frame of a georeferenced model, and the move of a model
//! from the SfM's local East-North-Up frame into a map CRS.
//!
//! A model "in" a CRS stores `CRS coordinate − offset`: projected
//! coordinates are millions of metres and dense points are `float32`, so
//! the offset keeps them near the origin. [`ModelFrame`] is written as
//! `crs.txt` next to a COLMAP model and read back by the tools that
//! produce GeoTIFFs.
//!
//! A local ENU frame is a tangent plane; a map CRS has a conformal grid
//! (scale `k` ≠ 1 away from the central meridian) and heights along the
//! curved ellipsoid or geoid. [`fit_enu_to_crs`] fits the one similarity
//! that best maps the first onto the second over a box, and reports how far
//! the two disagree inside it: mostly Earth curvature, `d² / 2R` (2 cm at
//! 500 m from the box centre, 8 cm at 1 km), plus `(k − 1)·Δh`.

use std::fmt::Write as _;
use std::path::Path;

use nalgebra::{Matrix3, Point3, Vector3};

use crate::crs::{Crs, CrsError};
use crate::geoid::GeoidGrid;
use crate::kitti_raw_gnss::LocalEnuFrame;

/// What heights are measured from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeightReference {
    /// Above the ellipsoid (GNSS's native height).
    Ellipsoidal,
    /// Above the geoid ("above sea level"; EXIF `GPSAltitude`, survey
    /// levelling).
    Orthometric,
}

impl std::str::FromStr for HeightReference {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "ellipsoidal" | "ellipsoid" => Ok(Self::Ellipsoidal),
            "orthometric" | "geoid" | "msl" => Ok(Self::Orthometric),
            other => Err(format!(
                "unknown height reference {other:?} (expected ellipsoidal|orthometric)"
            )),
        }
    }
}

impl HeightReference {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ellipsoidal => "ellipsoidal",
            Self::Orthometric => "orthometric",
        }
    }
}

/// Converts heights between references; `None` when a geoid is needed
/// and missing, or the point is outside it.
pub fn convert_height(
    h: f64,
    lat_deg: f64,
    lon_deg: f64,
    from: HeightReference,
    to: HeightReference,
    geoid: Option<&GeoidGrid>,
) -> Option<f64> {
    if from == to {
        return Some(h);
    }
    let n = geoid?.undulation(lat_deg, lon_deg)?;
    Some(match from {
        HeightReference::Ellipsoidal => h - n,
        HeightReference::Orthometric => h + n,
    })
}

/// A model's frame: `model = (crs_x, crs_y, height) − offset`.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelFrame {
    pub crs: Crs,
    pub heights: HeightReference,
    /// Free text naming the geoid used for orthometric heights.
    pub geoid: Option<String>,
    pub offset: Vector3<f64>,
}

#[derive(Debug, thiserror::Error)]
pub enum ModelFrameError {
    #[error("read {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("{path}: {message}")]
    Parse { path: String, message: String },
    #[error(transparent)]
    Crs(#[from] CrsError),
}

impl ModelFrame {
    /// The file name the frame is stored under in a model directory.
    pub const FILE_NAME: &'static str = "crs.txt";

    pub fn to_text(&self) -> String {
        let mut s = String::new();
        s.push_str(
            "# Frame of this model: model coordinates = CRS coordinates - OFFSET\n\
             # (easting, northing, height in metres).\n",
        );
        let _ = writeln!(s, "CRS {}", self.crs.spec());
        let _ = writeln!(s, "NAME {}", self.crs.name);
        let _ = writeln!(s, "HEIGHTS {}", self.heights.as_str());
        if let Some(g) = &self.geoid {
            let _ = writeln!(s, "GEOID {g}");
        }
        let _ = writeln!(
            s,
            "OFFSET {} {} {}",
            self.offset.x, self.offset.y, self.offset.z
        );
        s
    }

    pub fn parse(text: &str, path: &str) -> Result<Self, ModelFrameError> {
        let err = |message: String| ModelFrameError::Parse {
            path: path.to_string(),
            message,
        };
        let mut crs = None;
        let mut heights = HeightReference::Ellipsoidal;
        let mut geoid = None;
        let mut offset = Vector3::zeros();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (key, value) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
            let value = value.trim();
            match key.to_ascii_uppercase().as_str() {
                "CRS" => crs = Some(Crs::parse(value)?),
                "HEIGHTS" => heights = value.parse().map_err(err)?,
                "GEOID" => geoid = Some(value.to_string()),
                "OFFSET" => {
                    let v: Vec<f64> = value
                        .split_whitespace()
                        .map(str::parse)
                        .collect::<Result<_, _>>()
                        .map_err(|_| err(format!("bad OFFSET {value:?}")))?;
                    if v.len() != 3 {
                        return Err(err(format!("OFFSET needs 3 values, got {value:?}")));
                    }
                    offset = Vector3::new(v[0], v[1], v[2]);
                }
                "NAME" => {}
                other => return Err(err(format!("unknown key {other:?}"))),
            }
        }
        Ok(Self {
            crs: crs.ok_or_else(|| err("no CRS line".into()))?,
            heights,
            geoid,
            offset,
        })
    }

    pub fn write(&self, path: &Path) -> Result<(), ModelFrameError> {
        std::fs::write(path, self.to_text()).map_err(|source| ModelFrameError::Io {
            path: path.display().to_string(),
            source,
        })
    }

    pub fn read(path: &Path) -> Result<Self, ModelFrameError> {
        let text = std::fs::read_to_string(path).map_err(|source| ModelFrameError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::parse(&text, &path.display().to_string())
    }

    /// `crs.txt` of a model directory, if it has one.
    pub fn read_in_dir(dir: &Path) -> Result<Option<Self>, ModelFrameError> {
        let path = dir.join(Self::FILE_NAME);
        if path.exists() {
            Self::read(&path).map(Some)
        } else {
            Ok(None)
        }
    }
}

/// `x ↦ s·R·x + t`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Similarity3 {
    pub scale: f64,
    pub rotation: Matrix3<f64>,
    pub translation: Vector3<f64>,
}

impl Similarity3 {
    pub fn apply(&self, p: &Point3<f64>) -> Point3<f64> {
        Point3::from(self.scale * (self.rotation * p.coords) + self.translation)
    }

    /// Least-squares similarity from `src` to `dst` (Umeyama 1991).
    pub fn fit(src: &[Point3<f64>], dst: &[Point3<f64>]) -> Option<Self> {
        let n = src.len();
        if n < 3 || dst.len() != n {
            return None;
        }
        let mean = |p: &[Point3<f64>]| p.iter().map(|q| q.coords).sum::<Vector3<f64>>() / n as f64;
        let (ms, md) = (mean(src), mean(dst));
        let mut cov = Matrix3::zeros();
        let mut var = 0.0;
        for (s, d) in src.iter().zip(dst) {
            let (a, b) = (s.coords - ms, d.coords - md);
            cov += b * a.transpose();
            var += a.norm_squared();
        }
        cov /= n as f64;
        var /= n as f64;
        if var <= 0.0 {
            return None;
        }
        let svd = cov.svd(true, true);
        let (u, vt) = (svd.u?, svd.v_t?);
        let mut d = Matrix3::identity();
        if (u * vt).determinant() < 0.0 {
            d[(2, 2)] = -1.0;
        }
        let rotation = u * d * vt;
        let scale = (svd.singular_values.component_mul(&d.diagonal())).sum() / var;
        Some(Self {
            scale,
            rotation,
            translation: md - scale * rotation * ms,
        })
    }
}

/// How well the fitted similarity reproduces the exact conversion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitResidual {
    pub rms_m: f64,
    pub max_m: f64,
    pub max_horizontal_m: f64,
    pub max_vertical_m: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FitError {
    #[error("the box is outside the geoid grid; a geoid is needed to convert heights")]
    NoGeoid,
    #[error("degenerate box")]
    Degenerate,
}

/// The exact conversion of one ENU point to the model frame.
pub fn enu_to_model(
    enu: &LocalEnuFrame,
    input_heights: HeightReference,
    p: &Point3<f64>,
    target: &ModelFrame,
    geoid: Option<&GeoidGrid>,
) -> Option<Point3<f64>> {
    let [lat, lon, h] = enu.enu_to_geodetic(p.coords);
    let h = convert_height(h, lat, lon, input_heights, target.heights, geoid)?;
    let [x, y] = target.crs.from_geodetic(lat, lon);
    Some(Point3::new(x, y, h) - target.offset)
}

/// Fits the similarity from `enu` (whose altitudes were `input_heights`)
/// into `target`, sampling a 7×7×3 lattice over the box `min..max`, and
/// its residual over the lattice.
pub fn fit_enu_to_crs(
    enu: &LocalEnuFrame,
    input_heights: HeightReference,
    target: &ModelFrame,
    geoid: Option<&GeoidGrid>,
    min: Point3<f64>,
    max: Point3<f64>,
) -> Result<(Similarity3, FitResidual), FitError> {
    let mut src = Vec::new();
    let mut dst = Vec::new();
    let steps = [7usize, 7, 3];
    for i in 0..steps[0] {
        for j in 0..steps[1] {
            for k in 0..steps[2] {
                let t = |s: usize, n: usize| s as f64 / (n - 1) as f64;
                let p = Point3::new(
                    min.x + (max.x - min.x) * t(i, steps[0]),
                    min.y + (max.y - min.y) * t(j, steps[1]),
                    min.z + (max.z - min.z) * t(k, steps[2]),
                );
                let q =
                    enu_to_model(enu, input_heights, &p, target, geoid).ok_or(FitError::NoGeoid)?;
                src.push(p);
                dst.push(q);
            }
        }
    }
    let sim = Similarity3::fit(&src, &dst).ok_or(FitError::Degenerate)?;
    let mut sum = 0.0;
    let mut res = FitResidual {
        rms_m: 0.0,
        max_m: 0.0,
        max_horizontal_m: 0.0,
        max_vertical_m: 0.0,
    };
    for (s, d) in src.iter().zip(&dst) {
        let e = sim.apply(s) - d;
        sum += e.norm_squared();
        res.max_m = res.max_m.max(e.norm());
        res.max_horizontal_m = res.max_horizontal_m.max(e.xy().norm());
        res.max_vertical_m = res.max_vertical_m.max(e.z.abs());
    }
    res.rms_m = (sum / src.len() as f64).sqrt();
    Ok((sim, res))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geoid::GeoidGrid;

    #[test]
    fn frame_text_round_trip() {
        let f = ModelFrame {
            crs: Crs::from_epsg(6677).unwrap(),
            heights: HeightReference::Orthometric,
            geoid: Some("jp_gsi_gsigeo2011.tif".into()),
            offset: Vector3::new(-6000.0, -35000.0, 0.0),
        };
        let back = ModelFrame::parse(&f.to_text(), "crs.txt").unwrap();
        assert_eq!(back, f);
    }

    #[test]
    fn similarity_fit_recovers_a_transform() {
        let r = nalgebra::Rotation3::from_euler_angles(0.1, -0.2, 0.7).into_inner();
        let truth = Similarity3 {
            scale: 1.0004,
            rotation: r,
            translation: Vector3::new(5.0, -3.0, 100.0),
        };
        let src: Vec<_> = (0..10)
            .map(|i| Point3::new(i as f64, (i * i) as f64 * 0.3, (i % 3) as f64))
            .collect();
        let dst: Vec<_> = src.iter().map(|p| truth.apply(p)).collect();
        let fit = Similarity3::fit(&src, &dst).unwrap();
        assert!((fit.scale - truth.scale).abs() < 1e-12);
        assert!((fit.rotation - r).norm() < 1e-12);
    }

    #[test]
    fn enu_box_fits_utm_to_curvature_level() {
        // A 1 km box at 35.68 N 139.77 E in UTM 54N, ellipsoidal heights.
        let enu = LocalEnuFrame::new(35.6812, 139.7671, 40.0);
        let target = ModelFrame {
            crs: Crs::from_epsg(32654).unwrap(),
            heights: HeightReference::Ellipsoidal,
            geoid: None,
            offset: Vector3::new(388_000.0, 3_949_000.0, 0.0),
        };
        let (sim, res) = fit_enu_to_crs(
            &enu,
            HeightReference::Ellipsoidal,
            &target,
            None,
            Point3::new(-500.0, -500.0, -20.0),
            Point3::new(500.0, 500.0, 80.0),
        )
        .unwrap();
        // The grid scale there (1.2 deg west of the central meridian).
        let crate::crs::Projection::TransverseMercator(tm) = &target.crs.projection else {
            unreachable!()
        };
        let k = tm.factors(35.6812, 139.7671).scale;
        assert!((sim.scale - k).abs() < 2e-5, "{} vs {k}", sim.scale);
        // Curvature: 707^2 / 2R = 3.9 cm at the corners, split by the fit.
        assert!(res.max_m < 0.04 && res.max_m > 0.005, "{res:?}");
        // The origin lands on the projected point.
        let o = sim.apply(&Point3::new(0.0, 0.0, 0.0));
        let [e, n] = target.crs.from_geodetic(35.6812, 139.7671);
        assert!((o.x + 388_000.0 - e).abs() < 0.03 && (o.y + 3_949_000.0 - n).abs() < 0.03);
        assert!((o.z - 40.0).abs() < 0.03);
    }

    #[test]
    fn orthometric_heights_need_a_geoid() {
        let enu = LocalEnuFrame::new(35.0, 139.0, 0.0);
        let mut target = ModelFrame {
            crs: Crs::from_epsg(6677).unwrap(),
            heights: HeightReference::Orthometric,
            geoid: None,
            offset: Vector3::zeros(),
        };
        let (lo, hi) = (Point3::new(-10.0, -10.0, 0.0), Point3::new(10.0, 10.0, 5.0));
        assert_eq!(
            fit_enu_to_crs(&enu, HeightReference::Ellipsoidal, &target, None, lo, hi).unwrap_err(),
            FitError::NoGeoid
        );
        let geoid = GeoidGrid {
            north_deg: 36.0,
            west_deg: 138.0,
            dlat_deg: 1.0,
            dlon_deg: 1.0,
            rows: 3,
            cols: 3,
            values: vec![37.0; 9],
            description: String::new(),
        };
        target.geoid = Some("const".into());
        let (sim, _) = fit_enu_to_crs(
            &enu,
            HeightReference::Ellipsoidal,
            &target,
            Some(&geoid),
            lo,
            hi,
        )
        .unwrap();
        assert!((sim.apply(&Point3::origin()).z + 37.0).abs() < 1e-3);
    }
}
