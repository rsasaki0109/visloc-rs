//! Drop the observations of moving objects before the VIO uses them (Phase 2
//! of `docs/object_metric_slam_plan.md`).
//!
//! An object detector and tracker (for example `visloc-objects`) supplies boxes
//! in camera-0 pixels per frame, each with a stable object id. A box is only a
//! candidate: a parked car is static structure and keeps helping the VIO.
//!
//! The estimator scores each camera-0 observation against the pose the IMU
//! predicts for the frame:
//! - the reprojection error if the track has a landmark;
//! - otherwise the epipolar error, in pixels, against the track's previous
//!   observation.
//!
//! An object is **moving** when the median error of the observations inside
//! its box is both above `min_residual_px` and `background_ratio` times the
//! median of the observations outside every box. Its tracks are then left out
//! of the frame, in both cameras. It stays moving for `hold_ns`, so a brief
//! stop or a frame with too few points does not let it back in.
//!
//! The estimator runs this only once boxes are supplied (`set_object_boxes`).
//! Without boxes, it does exactly what it did before.
//!
//! Masks (`set_object_masks`) are the blunt alternative: every track observed
//! in camera 0 on a masked pixel (a person's silhouette, say, from a
//! segmentation) is left out of that frame, moving or not.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use nalgebra::Point2;

use crate::TrackId;

/// An object's box in camera-0 pixels at one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectBox {
    /// Stable across frames for the same object (a tracker's ID).
    pub object_id: u64,
    pub x_min: f64,
    pub y_min: f64,
    pub x_max: f64,
    pub y_max: f64,
}

impl ObjectBox {
    pub fn contains(&self, pixel: &Point2<f64>) -> bool {
        pixel.x >= self.x_min
            && pixel.x <= self.x_max
            && pixel.y >= self.y_min
            && pixel.y <= self.y_max
    }
}

/// Thresholds of the moving-object test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicObjectParams {
    /// Scored observations a box needs for a decision (5).
    pub min_points: usize,
    /// Scored observations outside the boxes needed for a reference (10).
    pub min_background_points: usize,
    /// A moving box's median error is above this (2 px)...
    pub min_residual_px: f64,
    /// ...and above this multiple of the background median (3).
    pub background_ratio: f64,
    /// An object stays moving this long after its last moving decision (0.5 s).
    pub hold_ns: i64,
}

impl Default for DynamicObjectParams {
    fn default() -> Self {
        Self {
            min_points: 5,
            min_background_points: 10,
            min_residual_px: 2.0,
            background_ratio: 3.0,
            hold_ns: 500_000_000,
        }
    }
}

/// Counts since the boxes were set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DynamicObjectStats {
    /// Frames that had boxes.
    pub frames_with_boxes: u64,
    pub boxes: u64,
    /// Boxes judged moving in their frame (including the hold).
    pub moving_boxes: u64,
    /// Boxes with too few scored observations, or frames without a background
    /// reference; such a box is moving only if its hold is still on.
    pub undecided_boxes: u64,
    /// Observations left out (all cameras).
    pub dropped_observations: u64,
}

/// A camera-0 observation and its error against the predicted pose; `None`
/// when it cannot be scored (a new track, or a projection failure).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ScoredObservation {
    pub track_id: TrackId,
    pub pixel: Point2<f64>,
    pub residual_px: Option<f64>,
}

/// Per-sequence state: the boxes, each object's last moving time, statistics.
#[derive(Debug, Clone, Default)]
pub(crate) struct DynamicObjectFilter {
    pub params: DynamicObjectParams,
    boxes: BTreeMap<i64, Vec<ObjectBox>>,
    last_moving_ns: HashMap<u64, i64>,
    pub stats: DynamicObjectStats,
}

impl DynamicObjectFilter {
    pub fn new(boxes: BTreeMap<i64, Vec<ObjectBox>>, params: DynamicObjectParams) -> Self {
        Self {
            params,
            boxes,
            ..Self::default()
        }
    }

    /// The boxes of the frame at `timestamp_ns`, if any.
    pub fn boxes_at(&self, timestamp_ns: i64) -> Option<&[ObjectBox]> {
        self.boxes
            .get(&timestamp_ns)
            .map(Vec::as_slice)
            .filter(|boxes| !boxes.is_empty())
    }

    /// The tracks to drop at `timestamp_ns`: those observed in camera 0 inside
    /// the box of a moving object.
    pub fn moving_tracks(
        &mut self,
        timestamp_ns: i64,
        boxes: &[ObjectBox],
        observations: &[ScoredObservation],
    ) -> BTreeSet<TrackId> {
        let params = self.params;
        let background = median(
            observations
                .iter()
                .filter(|o| !boxes.iter().any(|b| b.contains(&o.pixel)))
                .filter_map(|o| o.residual_px)
                .collect(),
            params.min_background_points,
        );
        self.stats.frames_with_boxes += 1;
        let mut dropped = BTreeSet::new();
        for b in boxes {
            self.stats.boxes += 1;
            let inside = || observations.iter().filter(|o| b.contains(&o.pixel));
            let own = median(
                inside().filter_map(|o| o.residual_px).collect(),
                params.min_points,
            );
            match (own, background) {
                (Some(own), Some(background)) => {
                    if own > params.min_residual_px && own > params.background_ratio * background {
                        self.last_moving_ns.insert(b.object_id, timestamp_ns);
                    }
                }
                _ => self.stats.undecided_boxes += 1,
            }
            let moving = self
                .last_moving_ns
                .get(&b.object_id)
                .is_some_and(|&last| timestamp_ns - last <= params.hold_ns);
            if moving {
                self.stats.moving_boxes += 1;
                dropped.extend(inside().map(|o| o.track_id));
            }
        }
        dropped
    }
}

/// Thresholds of the box-free moving-track test (`MovingTrackFilter`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MovingTrackParams {
    /// Scored observations a frame needs for its reference (20).
    pub min_points: usize,
    /// The reference is this quantile of the frame's scored errors (0.3): low
    /// enough to come from the static scene when people fill much of the view.
    pub reference_quantile: f64,
    /// A track's error must be above this (3 px)...
    pub min_residual_px: f64,
    /// ...and above this multiple of the reference (4).
    pub reference_ratio: f64,
    /// Consecutive frames over both bars before a track is moving (2).
    pub strikes: u32,
    /// A moving track stays out this long after its last strike (1 s).
    pub hold_ns: i64,
}

impl Default for MovingTrackParams {
    fn default() -> Self {
        Self {
            min_points: 20,
            reference_quantile: 0.3,
            min_residual_px: 3.0,
            reference_ratio: 4.0,
            strikes: 2,
            hold_ns: 1_000_000_000,
        }
    }
}

/// Counts of the box-free moving-track filter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MovingTrackStats {
    /// Frames with a reference.
    pub frames: u64,
    /// Frames with too few scored observations for a reference.
    pub frames_without_reference: u64,
    /// Track-frames judged moving (including the hold).
    pub moving_track_frames: u64,
    /// Observations left out (all cameras).
    pub dropped_observations: u64,
}

/// Box-free: each camera-0 track is scored against the pose the IMU predicts
/// (as for the boxes), and a track whose error stays far above the frame's
/// low-quantile reference for `strikes` frames is left out, in both cameras,
/// for `hold_ns` after its last strike. No detector is needed; a person is
/// caught track by track, once their motion shows against the IMU.
#[derive(Debug, Clone, Default)]
pub(crate) struct MovingTrackFilter {
    pub params: MovingTrackParams,
    strikes: HashMap<TrackId, u32>,
    last_moving_ns: HashMap<TrackId, i64>,
    pub stats: MovingTrackStats,
}

impl MovingTrackFilter {
    pub fn new(params: MovingTrackParams) -> Self {
        Self {
            params,
            ..Self::default()
        }
    }

    /// The tracks to drop at `timestamp_ns`.
    pub fn moving_tracks(
        &mut self,
        timestamp_ns: i64,
        observations: &[ScoredObservation],
    ) -> BTreeSet<TrackId> {
        let params = self.params;
        let mut errors: Vec<f64> = observations.iter().filter_map(|o| o.residual_px).collect();
        let reference = if errors.len() >= params.min_points.max(1) {
            errors.sort_by(f64::total_cmp);
            let index = ((errors.len() - 1) as f64 * params.reference_quantile.clamp(0.0, 1.0))
                .round() as usize;
            self.stats.frames += 1;
            Some(errors[index])
        } else {
            self.stats.frames_without_reference += 1;
            None
        };
        let mut dropped = BTreeSet::new();
        let mut seen = HashMap::with_capacity(observations.len());
        for o in observations {
            let strikes = self.strikes.get(&o.track_id).copied().unwrap_or(0);
            let over = match (o.residual_px, reference) {
                (Some(error), Some(reference)) => {
                    error > params.min_residual_px && error > params.reference_ratio * reference
                }
                _ => false,
            };
            let strikes = if over {
                strikes + 1
            } else if reference.is_some() {
                0
            } else {
                strikes
            };
            if strikes >= params.strikes.max(1) {
                self.last_moving_ns.insert(o.track_id, timestamp_ns);
            }
            seen.insert(o.track_id, strikes);
            if self
                .last_moving_ns
                .get(&o.track_id)
                .is_some_and(|&last| timestamp_ns - last <= params.hold_ns)
            {
                dropped.insert(o.track_id);
            }
        }
        // Forget tracks that ended.
        self.strikes = seen;
        self.last_moving_ns
            .retain(|_, &mut last| timestamp_ns - last <= params.hold_ns);
        self.stats.moving_track_frames += dropped.len() as u64;
        dropped
    }
}

/// Parse `PX,RATIO,STRIKES,QUANTILE,HOLD_S` into [`MovingTrackParams`]
/// (`min_points` keeps its default).
pub fn parse_moving_track_params(text: &str) -> Result<MovingTrackParams, String> {
    let fields: Vec<&str> = text.split(',').map(str::trim).collect();
    if fields.len() != 5 {
        return Err(format!(
            "moving-track params `{text}`: expected PX,RATIO,STRIKES,QUANTILE,HOLD_S"
        ));
    }
    let number = |index: usize| {
        fields[index]
            .parse::<f64>()
            .map_err(|error| format!("moving-track params `{text}`: {error}"))
    };
    let (px, ratio, strikes, quantile, hold_s) =
        (number(0)?, number(1)?, number(2)?, number(3)?, number(4)?);
    if px < 0.0 || ratio < 0.0 || strikes < 1.0 || !(0.0..=1.0).contains(&quantile) || hold_s < 0.0
    {
        return Err(format!("moving-track params `{text}`: out of range"));
    }
    Ok(MovingTrackParams {
        min_residual_px: px,
        reference_ratio: ratio,
        strikes: strikes as u32,
        reference_quantile: quantile,
        hold_ns: (hold_s * 1e9) as i64,
        ..MovingTrackParams::default()
    })
}

/// The median of `values`, if there are at least `min_count` of them.
fn median(mut values: Vec<f64>, min_count: usize) -> Option<f64> {
    if values.is_empty() || values.len() < min_count {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    Some(if values.len().is_multiple_of(2) {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    })
}

/// The pixels of objects (people, say) in one camera-0 image, packed as bits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PixelMask {
    width: usize,
    height: usize,
    bits: Vec<u64>,
}

impl PixelMask {
    /// `masked(x, y)` for every pixel of a `width` x `height` image.
    pub fn from_fn(width: usize, height: usize, masked: impl Fn(usize, usize) -> bool) -> Self {
        let mut bits = vec![0_u64; (width * height).div_ceil(64)];
        for y in 0..height {
            for x in 0..width {
                if masked(x, y) {
                    let i = y * width + x;
                    bits[i / 64] |= 1 << (i % 64);
                }
            }
        }
        Self {
            width,
            height,
            bits,
        }
    }

    fn get(&self, x: usize, y: usize) -> bool {
        let i = y * self.width + x;
        self.bits[i / 64] >> (i % 64) & 1 == 1
    }

    /// Whether the pixel holding `pixel` is masked (outside the image: no).
    pub fn contains(&self, pixel: &Point2<f64>) -> bool {
        if !(pixel.x >= 0.0 && pixel.y >= 0.0) {
            return false;
        }
        let (x, y) = (pixel.x.round() as usize, pixel.y.round() as usize);
        x < self.width && y < self.height && self.get(x, y)
    }

    /// The share of masked pixels.
    pub fn coverage(&self) -> f64 {
        let set: u32 = self.bits.iter().map(|word| word.count_ones()).sum();
        f64::from(set) / (self.width * self.height).max(1) as f64
    }

    /// Grown by `radius_px` in every direction (a square), which also closes
    /// small holes in a silhouette.
    pub fn dilated(&self, radius_px: usize) -> Self {
        if radius_px == 0 {
            return self.clone();
        }
        let r = radius_px;
        // Rows first, then columns: a square of side 2r+1.
        let rows = Self::from_fn(self.width, self.height, |x, y| {
            (x.saturating_sub(r)..=(x + r).min(self.width - 1)).any(|u| self.get(u, y))
        });
        Self::from_fn(self.width, self.height, |x, y| {
            (y.saturating_sub(r)..=(y + r).min(self.height - 1)).any(|v| rows.get(x, v))
        })
    }
}

/// Counts since the masks were set.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ObjectMaskStats {
    /// Frames that had a mask.
    pub frames_with_mask: u64,
    /// Sum of the masks' coverage, for the mean.
    pub coverage_sum: f64,
    /// Observations left out (all cameras).
    pub dropped_observations: u64,
}

/// Per-sequence masks and statistics (`set_object_masks`).
#[derive(Debug, Clone, Default)]
pub(crate) struct ObjectMaskFilter {
    masks: BTreeMap<i64, PixelMask>,
    pub stats: ObjectMaskStats,
}

impl ObjectMaskFilter {
    pub fn new(masks: BTreeMap<i64, PixelMask>) -> Self {
        Self {
            masks,
            stats: ObjectMaskStats::default(),
        }
    }

    pub fn mask_at(&self, timestamp_ns: i64) -> Option<&PixelMask> {
        self.masks.get(&timestamp_ns)
    }

    /// The tracks observed in camera 0 on a masked pixel at `timestamp_ns`.
    pub fn masked_tracks(
        &mut self,
        timestamp_ns: i64,
        observations: &[ScoredObservation],
    ) -> BTreeSet<TrackId> {
        let Some(mask) = self.masks.get(&timestamp_ns) else {
            return BTreeSet::new();
        };
        self.stats.frames_with_mask += 1;
        self.stats.coverage_sum += mask.coverage();
        observations
            .iter()
            .filter(|o| mask.contains(&o.pixel))
            .map(|o| o.track_id)
            .collect()
    }
}

/// Read camera-0 masks from a directory of `<timestamp_ns>.png` images (any
/// non-zero pixel is masked), each grown by `dilate_px`.
pub fn read_object_masks_dir(
    dir: &Path,
    dilate_px: usize,
) -> Result<BTreeMap<i64, PixelMask>, String> {
    let entries = std::fs::read_dir(dir).map_err(|error| format!("{}: {error}", dir.display()))?;
    let mut masks = BTreeMap::new();
    for entry in entries {
        let path = entry.map_err(|error| error.to_string())?.path();
        let Some(timestamp_ns) = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .and_then(|stem| stem.parse::<i64>().ok())
        else {
            continue;
        };
        let image = image::open(&path)
            .map_err(|error| format!("{}: {error}", path.display()))?
            .into_luma8();
        let (width, height) = (image.width() as usize, image.height() as usize);
        let mask = PixelMask::from_fn(width, height, |x, y| {
            image.get_pixel(x as u32, y as u32).0[0] > 0
        });
        masks.insert(timestamp_ns, mask.dilated(dilate_px));
    }
    Ok(masks)
}

/// Read boxes from CSV with the header
/// `timestamp_ns,object_id,class_id,score,x_min,y_min,x_max,y_max`, one box
/// per line (as `yolox_track_demo --boxes-csv` writes). The class and score
/// are informational: choose which classes to write when producing the file.
pub fn read_object_boxes_csv(path: &Path) -> Result<BTreeMap<i64, Vec<ObjectBox>>, String> {
    let text =
        std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    parse_object_boxes_csv(&text).map_err(|error| format!("{}: {error}", path.display()))
}

/// See [`read_object_boxes_csv`].
pub fn parse_object_boxes_csv(text: &str) -> Result<BTreeMap<i64, Vec<ObjectBox>>, String> {
    let mut boxes: BTreeMap<i64, Vec<ObjectBox>> = BTreeMap::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("timestamp_ns") {
            continue;
        }
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        let bad = || {
            format!(
                "line {}: expected timestamp_ns,object_id,class_id,score,x_min,y_min,x_max,y_max",
                index + 1
            )
        };
        if fields.len() != 8 {
            return Err(bad());
        }
        let timestamp_ns: i64 = fields[0].parse().map_err(|_| bad())?;
        let object_id: u64 = fields[1].parse().map_err(|_| bad())?;
        let corner = |i: usize| fields[i].parse::<f64>().map_err(|_| bad());
        let b = ObjectBox {
            object_id,
            x_min: corner(4)?,
            y_min: corner(5)?,
            x_max: corner(6)?,
            y_max: corner(7)?,
        };
        if !(b.x_max > b.x_min && b.y_max > b.y_min) {
            return Err(bad());
        }
        boxes.entry(timestamp_ns).or_default().push(b);
    }
    Ok(boxes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object(x: f64) -> ObjectBox {
        ObjectBox {
            object_id: 7,
            x_min: x,
            y_min: 100.0,
            x_max: x + 100.0,
            y_max: 300.0,
        }
    }

    /// 20 background observations with `background` px error, and `inside`
    /// observations in `object(200)` with `own` px error.
    fn frame(background: f64, inside: usize, own: f64) -> Vec<ScoredObservation> {
        let mut observations: Vec<ScoredObservation> = (0..20)
            .map(|i| ScoredObservation {
                track_id: i,
                pixel: Point2::new(20.0 + 25.0 * i as f64, 400.0),
                residual_px: Some(background),
            })
            .collect();
        for i in 0..inside {
            observations.push(ScoredObservation {
                track_id: 100 + i as u64,
                pixel: Point2::new(210.0 + 10.0 * i as f64, 200.0),
                residual_px: Some(own),
            });
        }
        // A new track inside the box: unscored, but dropped with the object.
        observations.push(ScoredObservation {
            track_id: 999,
            pixel: Point2::new(250.0, 150.0),
            residual_px: None,
        });
        observations
    }

    #[test]
    fn a_mask_drops_the_tracks_on_its_pixels_and_dilation_closes_holes() {
        // A 2-pixel-wide person at x = 4..=5 with a hole at (4, 3).
        let mask = PixelMask::from_fn(10, 8, |x, y| (4..=5).contains(&x) && (x, y) != (4, 3));
        assert!(mask.contains(&Point2::new(5.2, 3.0)));
        assert!(!mask.contains(&Point2::new(4.0, 3.0)));
        assert!(!mask.contains(&Point2::new(-1.0, 3.0)));
        assert!(!mask.contains(&Point2::new(20.0, 3.0)));
        let grown = mask.dilated(1);
        assert!(grown.contains(&Point2::new(4.0, 3.0)));
        assert!(grown.contains(&Point2::new(3.0, 0.0)));
        assert!(!grown.contains(&Point2::new(2.0, 0.0)));
        assert!((mask.coverage() - 15.0 / 80.0).abs() < 1e-12);

        let mut filter = ObjectMaskFilter::new(BTreeMap::from([(7, mask)]));
        let observation = |track_id, x| ScoredObservation {
            track_id,
            pixel: Point2::new(x, 2.0),
            residual_px: None,
        };
        let observations = [observation(1, 4.0), observation(2, 8.0)];
        assert_eq!(filter.masked_tracks(7, &observations), BTreeSet::from([1]));
        assert!(filter.masked_tracks(8, &observations).is_empty());
        assert_eq!(filter.stats.frames_with_mask, 1);
    }

    #[test]
    fn a_moving_object_is_dropped_and_a_parked_one_kept() {
        let mut filter = DynamicObjectFilter::default();
        let dropped = filter.moving_tracks(0, &[object(200.0)], &frame(0.5, 8, 6.0));
        assert_eq!(dropped.len(), 9);
        assert!(dropped.contains(&999) && dropped.contains(&100));
        let mut filter = DynamicObjectFilter::default();
        assert!(filter
            .moving_tracks(0, &[object(200.0)], &frame(0.5, 8, 0.6))
            .is_empty());
        assert_eq!(filter.stats.moving_boxes, 0);
    }

    #[test]
    fn the_background_sets_the_bar() {
        // Inside 3 px: moving against a 0.5 px background, not against 1.5 px
        // (the prediction itself is off by that much).
        let mut filter = DynamicObjectFilter::default();
        assert!(!filter
            .moving_tracks(0, &[object(200.0)], &frame(0.5, 8, 3.0))
            .is_empty());
        let mut filter = DynamicObjectFilter::default();
        assert!(filter
            .moving_tracks(0, &[object(200.0)], &frame(1.5, 8, 3.0))
            .is_empty());
    }

    #[test]
    fn a_moving_object_stays_dropped_for_the_hold_time() {
        let mut filter = DynamicObjectFilter::default();
        assert!(!filter
            .moving_tracks(0, &[object(200.0)], &frame(0.5, 8, 6.0))
            .is_empty());
        // Too few points to decide, 0.3 s later: still moving.
        let dropped = filter.moving_tracks(300_000_000, &[object(200.0)], &frame(0.5, 2, 6.0));
        assert_eq!(dropped.len(), 3);
        assert_eq!(filter.stats.undecided_boxes, 1);
        // Stopped, 0.4 s after the last moving decision: held.
        assert!(!filter
            .moving_tracks(400_000_000, &[object(200.0)], &frame(0.5, 8, 0.5))
            .is_empty());
        // 0.6 s after: let back in.
        assert!(filter
            .moving_tracks(600_000_000, &[object(200.0)], &frame(0.5, 8, 0.5))
            .is_empty());
        assert_eq!(filter.stats.frames_with_boxes, 4);
        assert_eq!(filter.stats.moving_boxes, 3);
    }

    #[test]
    fn without_a_background_reference_nothing_new_is_decided() {
        let mut filter = DynamicObjectFilter::default();
        let few: Vec<ScoredObservation> = frame(0.5, 8, 6.0).into_iter().skip(15).collect();
        assert!(filter.moving_tracks(0, &[object(200.0)], &few).is_empty());
        assert_eq!(filter.stats.undecided_boxes, 1);
    }

    fn scored(track: u64, residual: f64) -> ScoredObservation {
        ScoredObservation {
            track_id: track,
            pixel: Point2::new(0.0, 0.0),
            residual_px: Some(residual),
        }
    }

    /// 30 static tracks at 0.5 px and tracks 100.. at `moving` px.
    fn tracks(moving: f64, count: u64) -> Vec<ScoredObservation> {
        (0..30)
            .map(|t| scored(t, 0.5))
            .chain((100..100 + count).map(|t| scored(t, moving)))
            .collect()
    }

    #[test]
    fn a_track_moving_against_the_imu_is_dropped_after_its_strikes() {
        let mut filter = MovingTrackFilter::new(MovingTrackParams::default());
        assert!(filter.moving_tracks(0, &tracks(8.0, 3)).is_empty());
        let dropped = filter.moving_tracks(50_000_000, &tracks(8.0, 3));
        assert_eq!(dropped, BTreeSet::from([100, 101, 102]));
        // Static tracks are never dropped.
        assert!(!dropped.contains(&0));
    }

    #[test]
    fn people_filling_half_the_view_are_still_caught() {
        let mut filter = MovingTrackFilter::new(MovingTrackParams::default());
        filter.moving_tracks(0, &tracks(8.0, 25));
        assert_eq!(filter.moving_tracks(50_000_000, &tracks(8.0, 25)).len(), 25);
    }

    #[test]
    fn a_poor_prediction_raising_every_error_drops_nothing() {
        let mut filter = MovingTrackFilter::new(MovingTrackParams::default());
        let all: Vec<_> = (0..40).map(|t| scored(t, 6.0 + (t % 5) as f64)).collect();
        filter.moving_tracks(0, &all);
        assert!(filter.moving_tracks(50_000_000, &all).is_empty());
    }

    #[test]
    fn a_single_spike_is_not_enough_and_the_hold_expires() {
        let mut filter = MovingTrackFilter::new(MovingTrackParams::default());
        filter.moving_tracks(0, &tracks(8.0, 1));
        assert!(filter.moving_tracks(50_000_000, &tracks(0.5, 1)).is_empty());
        filter.moving_tracks(100_000_000, &tracks(8.0, 1));
        assert_eq!(filter.moving_tracks(150_000_000, &tracks(8.0, 1)).len(), 1);
        // Still within the hold while it looks static again...
        assert_eq!(
            filter.moving_tracks(1_100_000_000, &tracks(0.5, 1)).len(),
            1
        );
        // ...and back once the hold has passed.
        assert!(filter
            .moving_tracks(1_200_000_000, &tracks(0.5, 1))
            .is_empty());
    }

    #[test]
    fn parses_the_box_csv() {
        let text = "timestamp_ns,object_id,class_id,score,x_min,y_min,x_max,y_max\n\
                    1000,3,0,0.91,10,20,50,120\n\
                    1000,4,2,0.80,200,20,300,90\n\
                    2000,3,0,0.88,12,20,52,121\n";
        let boxes = parse_object_boxes_csv(text).unwrap();
        assert_eq!(boxes.len(), 2);
        assert_eq!(boxes[&1000].len(), 2);
        assert_eq!(boxes[&2000][0].object_id, 3);
        assert!(boxes[&1000][1].contains(&Point2::new(250.0, 50.0)));
        assert!(parse_object_boxes_csv("1000,3,0,0.9,10,20,5,120\n").is_err());
        assert!(parse_object_boxes_csv("1000,3,0\n").is_err());
        let filter = DynamicObjectFilter::new(boxes, DynamicObjectParams::default());
        assert!(filter.boxes_at(1000).is_some() && filter.boxes_at(1500).is_none());
    }
}
