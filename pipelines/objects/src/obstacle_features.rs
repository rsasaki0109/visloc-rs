//! The verifier's features for an obstacle candidate, from the columns of
//! `obstacles_offline`'s CSV, and a trained verifier with what it needs to
//! run: [`ObstacleVerifier`].
//!
//! `objects_verifier_eval --obstacles` trains and scores with these
//! features; `obstacles_offline --verifier` computes the same ones from the
//! rows it writes, so a verifier trained on one runs on the other. Features
//! are read from the CSV's text, rounding included, as the training read
//! them.

use std::fmt;

use crate::verifier::Verifier;

/// Which of the CSV's columns make the features, and in what order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObstacleFeatures {
    detector: bool,
    canopy: bool,
    trunk: bool,
    look: bool,
    source: bool,
    widths: bool,
    track: bool,
    crop: Vec<String>,
    hog: Vec<String>,
}

/// What a candidate adds to its track's features ([`track_features`]).
#[derive(Debug, Clone, PartialEq)]
pub struct TrackSample {
    /// Seconds.
    pub time: f64,
    x: f64,
    y: f64,
    /// ln length, ln width, ln height.
    size: [f64; 3],
    /// ln(1 + canopy points), 0 without the column.
    canopy: f64,
    /// The trunk's width (m), when one was found.
    trunk: Option<f64>,
    iou: f64,
    score: f64,
    /// The crop classifier's class probabilities (`crop_*`), empty without.
    crop: Vec<f64>,
}

impl ObstacleFeatures {
    /// The features a CSV with `header` gives. With `gradients`, the `hog_*`
    /// columns are features too; `crop_skip` names `crop_*` classes to leave
    /// out (e.g. `other`).
    pub fn new(header: &[&str], gradients: bool, crop_skip: &[String]) -> Self {
        let has = |k: &str| header.contains(&k);
        Self {
            detector: has("detector_iou"),
            canopy: has("canopy_points"),
            trunk: has("trunk_width"),
            look: has("look_vertical"),
            source: has("source"),
            widths: has("width_low"),
            track: has("track_id"),
            crop: header
                .iter()
                .filter(|h| {
                    h.strip_prefix("crop_")
                        .is_some_and(|class| !crop_skip.iter().any(|s| s == class))
                })
                .map(|h| h.to_string())
                .collect(),
            hog: header
                .iter()
                .filter(|h| gradients && h.starts_with("hog_"))
                .map(|h| h.to_string())
                .collect(),
        }
    }

    /// The columns read, in an order [`ObstacleFeatures::new`] (with
    /// `gradients` and no `crop_skip`) turns back into these features.
    pub fn columns(&self) -> Vec<String> {
        let mut out: Vec<String> = [
            "timestamp_ns",
            "x",
            "y",
            "length",
            "width",
            "height",
            "points",
            "camera_x",
            "camera_y",
        ]
        .map(String::from)
        .to_vec();
        let mut add = |on: bool, names: &[&str]| {
            if on {
                out.extend(names.iter().map(|n| n.to_string()));
            }
        };
        add(
            self.detector,
            &["detector_iou", "detector_score", "detector_class"],
        );
        add(
            self.canopy,
            &["canopy_points", "canopy_top", "canopy_radius"],
        );
        add(self.trunk, &["trunk_width"]);
        add(
            self.look,
            &[
                "look_gradient_x",
                "look_gradient_y",
                "look_vertical",
                "look_columns",
                "look_mean",
                "look_std",
            ],
        );
        add(self.source, &["source", "rises"]);
        add(self.widths, &["width_low", "width_upper", "width_top"]);
        add(self.track, &["track_id"]);
        out.extend(self.crop.iter().cloned());
        out.extend(self.hog.iter().cloned());
        out
    }

    /// Whether the track features follow the row's.
    pub fn tracked(&self) -> bool {
        self.track
    }

    /// One row's features, and its share of its track's: `cell` gives a
    /// column's text, `None` when the row lacks it.
    pub fn row<'a>(&self, cell: impl Fn(&str) -> Option<&'a str>) -> (Vec<f64>, TrackSample) {
        let get = |k: &str| -> f64 { cell(k).and_then(|v| v.parse().ok()).unwrap_or(0.0) };
        let parsed = |k: &str| cell(k).and_then(|v| v.parse::<f64>().ok());
        let (l, w, h) = (
            get("length").max(0.05),
            get("width").max(0.05),
            get("height").max(0.05),
        );
        let points = get("points").max(1.0);
        let distance = (get("x") - get("camera_x"))
            .hypot(get("y") - get("camera_y"))
            .max(1.0);
        let mut f = vec![
            l.ln(),
            w.ln(),
            h.ln(),
            points.ln(),
            distance.ln(),
            // Points per square metre of footprint, scaled by distance
            // squared (a far object gets fewer grid points).
            (points / (l * w) * distance * distance).ln(),
            h / l.max(w),
            l / w,
            l * w,
        ];
        // The detector's box that overlaps this one in the image
        // (`obstacles_offline --boxes`): its IoU, score and class (COCO:
        // person; bicycle or motorcycle; car, bus or truck).
        if self.detector {
            let class = get("detector_class") as i64;
            let flag = |hit: bool| if hit { 1.0 } else { 0.0 };
            f.extend([
                get("detector_iou"),
                get("detector_score"),
                flag(class == 0),
                flag(class == 1 || class == 3),
                flag(matches!(class, 2 | 5 | 7)),
            ]);
        }
        // What stands over the box: a tree's crown.
        if self.canopy {
            f.extend([
                get("canopy_points").ln_1p(),
                get("canopy_top"),
                get("canopy_radius"),
            ]);
        }
        // The trunk's width at breast height, empty when none was found:
        // whether there is one, and how wide.
        let trunk = parsed("trunk_width");
        if self.trunk {
            f.extend([
                if trunk.is_some() { 1.0 } else { 0.0 },
                trunk.unwrap_or(0.0),
            ]);
        }
        // What the box looks like in the image: a trunk or a pole is a band
        // of vertical edges, a bush a tangle.
        if self.look {
            f.extend([
                get("look_gradient_x").ln_1p(),
                get("look_gradient_y").ln_1p(),
                get("look_vertical"),
                get("look_columns"),
                get("look_mean") / 255.0,
                get("look_std") / 255.0,
            ]);
        }
        // Whether the box comes from the breast-height scan, and how much
        // of it goes on up.
        if self.source {
            f.extend([get("source"), get("rises")]);
        }
        // The width low on the box and above breast height: a pole stays as
        // thin all the way.
        if self.widths {
            for k in ["width_low", "width_upper", "width_top"] {
                let w = parsed(k);
                f.extend([if w.is_some() { 1.0 } else { 0.0 }, w.unwrap_or(0.0)]);
            }
        }
        let crop: Vec<f64> = self.crop.iter().map(|k| get(k)).collect();
        f.extend(&crop);
        // The box's histogram of oriented gradients: it helps trees, not
        // poles or signs.
        f.extend(self.hog.iter().map(|k| get(k)));
        let sample = TrackSample {
            time: get("timestamp_ns") * 1e-9,
            x: get("x"),
            y: get("y"),
            size: [l.ln(), w.ln(), h.ln()],
            canopy: get("canopy_points").ln_1p(),
            trunk,
            iou: get("detector_iou"),
            score: get("detector_score"),
            crop,
        };
        (f, sample)
    }
}

/// Features of the whole track a candidate belongs to: how long it lasts,
/// how much its size wavers, how fast it moves, how often the detector saw
/// it, its crown, its trunk widths and its crop classes on average. Given
/// the whole track, as an offline verifier; given the frames up to the
/// candidate's, as one that runs while the track grows.
///
/// # Panics
///
/// When `track` is empty.
pub fn track_features(track: &[&TrackSample]) -> Vec<f64> {
    let n = track.len() as f64;
    let spread = |k: usize| {
        let mean = track.iter().map(|s| s.size[k]).sum::<f64>() / n;
        (track
            .iter()
            .map(|s| (s.size[k] - mean).powi(2))
            .sum::<f64>()
            / n)
            .sqrt()
    };
    let by_time = |a: &&&TrackSample, b: &&&TrackSample| a.time.total_cmp(&b.time);
    let first = track.iter().min_by(by_time).expect("a track");
    let last = track.iter().max_by(by_time).expect("a track");
    let duration = last.time - first.time;
    let speed = if duration > 1e-6 {
        (last.x - first.x).hypot(last.y - first.y) / duration
    } else {
        0.0
    };
    // The trunk widths found along the track, sorted: their share and
    // median.
    let mut widths: Vec<f64> = track.iter().filter_map(|s| s.trunk).collect();
    widths.sort_by(f64::total_cmp);
    // The crop classifier's probabilities, averaged over the track: one
    // frame's crop can be cut by an occluder or the image's edge.
    let classes = track[0].crop.len();
    let crop_mean = (0..classes).map(|k| track.iter().map(|s| s.crop[k]).sum::<f64>() / n);
    vec![
        n.ln(),
        duration,
        spread(0),
        spread(1),
        spread(2),
        speed.ln_1p(),
        track.iter().filter(|s| s.iou > 0.1).count() as f64 / n,
        track.iter().map(|s| s.iou).sum::<f64>() / n,
        track.iter().map(|s| s.score).fold(0.0, f64::max),
        track.iter().map(|s| s.canopy).sum::<f64>() / n,
        track.iter().map(|s| s.canopy).fold(0.0, f64::max),
        widths.len() as f64 / n,
        widths.get(widths.len() / 2).copied().unwrap_or(0.0),
    ]
    .into_iter()
    .chain(crop_mean)
    .collect()
}

/// A verifier trained on obstacle candidates, ready to run: the features it
/// takes, whether its track features see only the frames so far
/// (`causal`), and the threshold that accepts a candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct ObstacleVerifier {
    /// The kind of object it accepts (e.g. `tree`).
    pub real_type: String,
    /// Track features from the frames up to the candidate's only.
    pub causal: bool,
    /// Accept at this probability or above.
    pub threshold: f64,
    /// The features, from the CSV's columns.
    pub features: ObstacleFeatures,
    /// The network.
    pub verifier: Verifier,
}

/// Why an [`ObstacleVerifier`] file could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObstacleVerifierError(pub String);

impl fmt::Display for ObstacleVerifierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "obstacle verifier: {}", self.0)
    }
}

impl std::error::Error for ObstacleVerifierError {}

impl ObstacleVerifier {
    /// The verifier as text (`objects_verifier_eval --save`).
    pub fn to_text(&self) -> String {
        format!(
            "visloc-obstacle-verifier 1\ntype {}\ncausal {}\nthreshold {:?}\ncolumns {}\n{}",
            self.real_type,
            u8::from(self.causal),
            self.threshold,
            self.features.columns().join(","),
            self.verifier.to_text()
        )
    }

    /// Reads what [`ObstacleVerifier::to_text`] writes.
    pub fn from_text(text: &str) -> Result<Self, ObstacleVerifierError> {
        let error = |m: &str| ObstacleVerifierError(m.to_string());
        let mut lines = text.splitn(6, '\n');
        if lines.next() != Some("visloc-obstacle-verifier 1") {
            return Err(error("not a visloc-obstacle-verifier 1 file"));
        }
        let mut field = |name: &str| {
            lines
                .next()
                .and_then(|l| l.strip_prefix(name))
                .and_then(|l| l.strip_prefix(' '))
                .ok_or_else(|| error(&format!("no {name} line")))
        };
        let real_type = field("type")?.to_string();
        let causal = match field("causal")? {
            "0" => false,
            "1" => true,
            _ => return Err(error("causal is not 0 or 1")),
        };
        let threshold = field("threshold")?
            .parse()
            .map_err(|_| error("threshold is not a number"))?;
        let columns: Vec<&str> = field("columns")?.split(',').collect();
        let features = ObstacleFeatures::new(&columns, true, &[]);
        let verifier = lines
            .next()
            .and_then(Verifier::from_text)
            .ok_or_else(|| error("malformed network"))?;
        let this = Self {
            real_type,
            causal,
            threshold,
            features,
            verifier,
        };
        // One sample row tells the number of features.
        let (row, sample) = this.features.row(|_| None);
        let inputs = row.len()
            + if this.features.tracked() {
                track_features(&[&sample]).len()
            } else {
                0
            };
        if inputs != this.verifier.inputs() {
            return Err(error(&format!(
                "the columns give {inputs} features, the network takes {}",
                this.verifier.inputs()
            )));
        }
        Ok(this)
    }

    /// Columns the verifier reads that `header` lacks.
    pub fn missing_columns(&self, header: &[&str]) -> Vec<String> {
        self.features
            .columns()
            .into_iter()
            .filter(|c| !header.contains(&c.as_str()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verifier::VerifierParams;

    const HEADER: [&str; 15] = [
        "timestamp_ns",
        "x",
        "y",
        "length",
        "width",
        "height",
        "points",
        "camera_x",
        "camera_y",
        "trunk_width",
        "track_id",
        "crop_pole",
        "crop_other",
        "hog_0",
        "hog_1",
    ];

    fn row(values: [&'static str; 15]) -> impl Fn(&str) -> Option<&'static str> {
        move |k: &str| HEADER.iter().position(|h| *h == k).map(|i| values[i])
    }

    #[test]
    fn features_follow_the_columns_present() {
        let skip = vec!["other".to_string()];
        let f = ObstacleFeatures::new(&HEADER, false, &skip);
        let (x, sample) = f.row(row([
            "1000000000",
            "3",
            "4",
            "0.5",
            "0.5",
            "2",
            "100",
            "0",
            "0",
            "0.3",
            "7",
            "0.8",
            "0.1",
            "0.2",
            "0.3",
        ]));
        // Nine geometric features, two for the trunk, one crop class.
        assert_eq!(x.len(), 12);
        assert!((x[4] - 5f64.ln()).abs() < 1e-12);
        assert_eq!(&x[9..], &[1.0, 0.3, 0.8]);
        assert_eq!(sample.trunk, Some(0.3));
        // With gradients the hog columns follow; without the trunk's width
        // only its absence is a feature.
        let g = ObstacleFeatures::new(&HEADER, true, &skip);
        let (y, _) = g.row(row([
            "1000000000",
            "3",
            "4",
            "0.5",
            "0.5",
            "2",
            "100",
            "0",
            "0",
            "",
            "7",
            "0.8",
            "0.1",
            "0.2",
            "0.3",
        ]));
        assert_eq!(&y[9..], &[0.0, 0.0, 0.8, 0.2, 0.3]);
        // The columns read rebuild the same features.
        let columns = g.columns();
        let names: Vec<&str> = columns.iter().map(String::as_str).collect();
        assert_eq!(ObstacleFeatures::new(&names, true, &[]), g);
        assert!(!names.contains(&"crop_other"));
    }

    #[test]
    fn track_features_see_the_track_given() {
        let f = ObstacleFeatures::new(&HEADER, false, &[]);
        let a = f.row(row([
            "0", "0", "0", "0.5", "0.5", "2", "100", "0", "0", "0.3", "7", "0.8", "0.1", "0", "0",
        ]));
        let b = f.row(row([
            "2000000000",
            "2",
            "0",
            "0.5",
            "0.5",
            "2",
            "100",
            "0",
            "0",
            "",
            "7",
            "0.4",
            "0.3",
            "0",
            "0",
        ]));
        let one = track_features(&[&a.1]);
        let both = track_features(&[&a.1, &b.1]);
        assert_eq!(one[1], 0.0);
        assert_eq!(both[1], 2.0);
        // 1 m/s, the share of frames with a trunk, the crop classes' means.
        assert!((both[5] - 2f64.ln()).abs() < 1e-12);
        assert_eq!(both[11], 0.5);
        assert!((both[13] - 0.6).abs() < 1e-12 && (both[14] - 0.2).abs() < 1e-12);
    }

    #[test]
    fn verifier_files_round_trip_and_check_the_columns() {
        let f = ObstacleFeatures::new(&HEADER, false, &[]);
        let rows: Vec<Vec<f64>> = (0..40)
            .map(|k| {
                let (mut x, s) = f.row(|c| match c {
                    "points" | "length" => Some(if k % 2 == 0 { "50" } else { "2" }),
                    _ => None,
                });
                x.extend(track_features(&[&s]));
                x
            })
            .collect();
        let real: Vec<bool> = (0..40).map(|k| k % 2 == 0).collect();
        let params = VerifierParams {
            epochs: 20,
            ..VerifierParams::default()
        };
        let v = ObstacleVerifier {
            real_type: "tree".into(),
            causal: true,
            threshold: 0.4,
            features: f,
            verifier: Verifier::fit(&rows, &real, &params).expect("trained"),
        };
        let text = v.to_text();
        assert_eq!(ObstacleVerifier::from_text(&text), Ok(v.clone()));
        assert!(v.missing_columns(&HEADER).is_empty());
        assert_eq!(
            v.missing_columns(&HEADER[..10]),
            ["track_id", "crop_pole", "crop_other"]
        );
        // A network for other columns is refused.
        let fewer = text.replace(",crop_other", "");
        assert!(ObstacleVerifier::from_text(&fewer).is_err());
        assert!(ObstacleVerifier::from_text("something else").is_err());
    }
}
