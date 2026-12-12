//! Ground control points (GCPs) and their image marks.
//!
//! Two plain-text files, `#` comments, fields split by whitespace or commas:
//!
//! - **GCP coordinates**, one surveyed point per line:
//!
//!   ```text
//!   # ID   X            Y             Z        [STD_H STD_V] [control|check]
//!   gcp1   193153.307   5025156.675   299.630  0.01  0.02    control
//!   gcp2   193126.758   5025163.661   304.067                check
//!   ```
//!
//!   `X Y Z` are in the survey's metric Cartesian frame (a projected CRS
//!   such as UTM, a national grid, or a local ENU frame), the frame the
//!   georeferenced model ends up in. The kind defaults to `control`: control
//!   points constrain the model, check points only measure its accuracy.
//!   The standard deviations are optional and are carried for reports.
//!
//! - **Marks**, one image observation of a GCP per line:
//!
//!   ```text
//!   # IMAGE        GCP_ID  U         V
//!   img_036.jpg    gcp1    754.221   135.824
//!   ```
//!
//!   `U V` are pixels in the image as the model's camera sees it (undistorted
//!   when the camera is a pinhole), in COLMAP's convention: the image's
//!   top-left corner is `(0, 0)` and the first pixel's centre `(0.5, 0.5)`.
//!   `IMAGE` matches an image's name, a path ending in it, or its stem.

use std::fmt;
use std::path::Path;

use nalgebra::{Point2, Point3, Vector2};

/// Role of a ground control point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GcpKind {
    /// Constrains the reconstruction (georeferencing and bundle adjustment).
    Control,
    /// Held out: only measures the georeferenced model's accuracy.
    Check,
}

impl GcpKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Control => "control",
            Self::Check => "check",
        }
    }
}

/// One surveyed point.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundControlPoint {
    pub id: String,
    /// Surveyed position in the target metric frame.
    pub position: Point3<f64>,
    /// Optional horizontal / vertical 1-σ accuracy of the survey.
    pub std_dev: Option<Vector2<f64>>,
    pub kind: GcpKind,
}

/// One image observation of a ground control point.
#[derive(Debug, Clone, PartialEq)]
pub struct GcpMark {
    pub image: String,
    pub gcp_id: String,
    /// Pixel position (COLMAP convention).
    pub xy: Point2<f64>,
}

#[derive(Debug)]
pub enum GcpError {
    Io(std::io::Error),
    Parse { line: usize, message: String },
}

impl fmt::Display for GcpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::Parse { line, message } => write!(f, "line {line}: {message}"),
        }
    }
}

impl std::error::Error for GcpError {}

impl From<std::io::Error> for GcpError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

fn fields(line: &str) -> Vec<&str> {
    let line = line.split('#').next().unwrap_or("");
    line.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .collect()
}

fn number(token: &str, line: usize, what: &str) -> Result<f64, GcpError> {
    token
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| GcpError::Parse {
            line,
            message: format!("{what} `{token}` is not a finite number"),
        })
}

fn kind(token: &str) -> Option<GcpKind> {
    match token.to_ascii_lowercase().as_str() {
        "control" | "gcp" | "c" => Some(GcpKind::Control),
        "check" | "checkpoint" | "cp" => Some(GcpKind::Check),
        _ => None,
    }
}

/// Parse a GCP coordinate file (see the module docs). Duplicate ids are an
/// error.
pub fn parse_gcps(text: &str) -> Result<Vec<GroundControlPoint>, GcpError> {
    let mut out: Vec<GroundControlPoint> = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let mut t = fields(raw);
        if t.is_empty() {
            continue;
        }
        if t.len() < 4 {
            return Err(GcpError::Parse {
                line,
                message: "expected `ID X Y Z [STD_H STD_V] [control|check]`".into(),
            });
        }
        let gcp_kind = match t.last().and_then(|last| kind(last)) {
            Some(k) if t.len() > 4 => {
                t.pop();
                k
            }
            _ => GcpKind::Control,
        };
        let std_dev = match t.len() {
            4 => None,
            6 => Some(Vector2::new(
                number(t[4], line, "STD_H")?,
                number(t[5], line, "STD_V")?,
            )),
            _ => {
                return Err(GcpError::Parse {
                    line,
                    message: "expected `ID X Y Z [STD_H STD_V] [control|check]`".into(),
                })
            }
        };
        let id = t[0].to_string();
        if out.iter().any(|g| g.id == id) {
            return Err(GcpError::Parse {
                line,
                message: format!("duplicate GCP id `{id}`"),
            });
        }
        out.push(GroundControlPoint {
            id,
            position: Point3::new(
                number(t[1], line, "X")?,
                number(t[2], line, "Y")?,
                number(t[3], line, "Z")?,
            ),
            std_dev,
            kind: gcp_kind,
        });
    }
    Ok(out)
}

/// Parse a GCP mark file (see the module docs).
pub fn parse_gcp_marks(text: &str) -> Result<Vec<GcpMark>, GcpError> {
    let mut out = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let t = fields(raw);
        if t.is_empty() {
            continue;
        }
        if t.len() != 4 {
            return Err(GcpError::Parse {
                line,
                message: "expected `IMAGE GCP_ID U V`".into(),
            });
        }
        out.push(GcpMark {
            image: t[0].to_string(),
            gcp_id: t[1].to_string(),
            xy: Point2::new(number(t[2], line, "U")?, number(t[3], line, "V")?),
        });
    }
    Ok(out)
}

pub fn read_gcps(path: &Path) -> Result<Vec<GroundControlPoint>, GcpError> {
    parse_gcps(&std::fs::read_to_string(path)?)
}

pub fn read_gcp_marks(path: &Path) -> Result<Vec<GcpMark>, GcpError> {
    parse_gcp_marks(&std::fs::read_to_string(path)?)
}

/// Whether a mark's image reference names `image_name`: the same string,
/// one path ending in the other, or the same file stem.
pub fn mark_image_matches(mark_image: &str, image_name: &str) -> bool {
    if mark_image == image_name {
        return true;
    }
    let a = Path::new(mark_image);
    let b = Path::new(image_name);
    if a.ends_with(b) || b.ends_with(a) {
        return true;
    }
    let stem = |p: &Path| p.file_stem().and_then(|s| s.to_str()).map(str::to_owned);
    // A bare stem on either side ("img_036" for "img_036.jpg").
    (a.extension().is_none() && stem(b).as_deref() == Some(mark_image))
        || (b.extension().is_none() && stem(a).as_deref() == Some(image_name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gcps_with_optional_fields() {
        let gcps = parse_gcps(
            "# header\n\
             a 1 2 3\n\
             b, 4, 5, 6, 0.01, 0.02, check\n\
             c 7 8 9 control # trailing comment\n",
        )
        .unwrap();
        assert_eq!(gcps.len(), 3);
        assert_eq!(gcps[0].kind, GcpKind::Control);
        assert_eq!(gcps[0].std_dev, None);
        assert_eq!(gcps[1].kind, GcpKind::Check);
        assert_eq!(gcps[1].std_dev, Some(Vector2::new(0.01, 0.02)));
        assert_eq!(gcps[2].position, Point3::new(7.0, 8.0, 9.0));
        assert_eq!(gcps[2].kind, GcpKind::Control);
    }

    #[test]
    fn rejects_bad_gcp_lines() {
        assert!(parse_gcps("a 1 2\n").is_err());
        assert!(parse_gcps("a 1 2 x\n").is_err());
        assert!(parse_gcps("a 1 2 3 0.1\n").is_err());
        assert!(parse_gcps("a 1 2 3\na 4 5 6\n").is_err());
    }

    #[test]
    fn parses_marks() {
        let marks = parse_gcp_marks("img.jpg g1 10.5 20.25\n\n# c\n").unwrap();
        assert_eq!(marks.len(), 1);
        assert_eq!(marks[0].xy, Point2::new(10.5, 20.25));
        assert!(parse_gcp_marks("img.jpg g1 10.5\n").is_err());
    }

    #[test]
    fn matches_image_names() {
        assert!(mark_image_matches("img_1.jpg", "img_1.jpg"));
        assert!(mark_image_matches("img_1.jpg", "flight/img_1.jpg"));
        assert!(mark_image_matches("img_1", "img_1.jpg"));
        assert!(!mark_image_matches("img_1.jpg", "img_10.jpg"));
        assert!(!mark_image_matches("img_1.png", "img_1.jpg"));
    }
}
