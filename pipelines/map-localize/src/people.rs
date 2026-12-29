//! People in the map, from the camera, while the robot localizes: the
//! transport-agnostic core of the ROS 2 `visloc_people_node` (which
//! re-exports it as `visloc_ros2::people`) and of the Copper `PeopleTask`.
//!
//! Each camera-0 image goes through a person detector (YOLOX through
//! `visloc_objects`, or any [`ObjectDetector`]) and ByteTrack, which gives
//! each person a track ID. With the body's pose in the map at that time
//! (`visloc_map_localize_node`'s `map_pose`), each tracked box is placed on
//! the ground where the ray through the middle of its bottom edge meets it
//! (`visloc_objects::ground::place_on_ground`): the person's foot, in the map
//! frame. The box's bottom is the front of the feet, so the person is put
//! `body_radius_m` further along the ray, where the middle of the body stands.
//! ByteTrack's IDs are image tracks: in a crowd they jump to a neighbour or
//! end when a person is hidden, and a person seen again on the next lap gets
//! a new one. [`PeopleIds`] gives each person an ID in the map instead: most
//! people stand or walk slowly, so a placed person close to where one was seen
//! in the last `reid_forget_s` keeps that person's ID.
//!
//! The ground comes from the saved map ([`ground_from_map`]: the
//! densest layer of the map's points below the path its keyframes were taken
//! along), or from a fixed camera height.
//!
//! Boxes cut by the left, right or bottom of the image are skipped (the foot
//! is not in view); with `keep_head_cut`, those cut only at the top are kept,
//! as people standing close to a low camera lose their heads first. Their
//! height is then only a lower bound.
//!
//! With `min_height_m` or `max_height_m` set, a person placed shorter or
//! taller is dropped (only the second for a box cut at the top). Both are
//! off by default: a person standing above or below the floor's height
//! (on a platform) is placed with a wrong height too, and would be dropped.
//! On EuRoC MH_02, an operator on a platform was placed 0.3-2.9 m tall,
//! and 1.0-2.3 m kept 14 of their 191 placements but 21 of 23 false ones.

use std::collections::HashMap;

use nalgebra::{Point2, Point3, Vector2};
use visloc_basalt::BasaltCalibration;
use visloc_core::geometry::SE3;
use visloc_core::types::VisualMap;
use visloc_objects::ground::{place_on_ground, BoxRays, GroundParams, PathGround};
use visloc_objects::{ByteTrackConfig, ByteTracker, ObjectDetector, RgbImage};

/// COCO's `person`.
pub const PERSON_CLASS: u32 = 0;

/// Settings of [`PeoplePerception`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeopleConfig {
    /// Tracked boxes scored below this are not placed (0.5).
    pub min_score: f64,
    /// A box this close to an image edge is cut by it (2 px).
    pub border_px: f64,
    /// Keep boxes cut only by the top of the image (true).
    pub keep_head_cut: bool,
    /// Without a ground from the map: the camera's height above the floor (m).
    pub camera_height_m: Option<f64>,
    /// The box's bottom edge sees the front of the feet: the person's middle
    /// is this much further from the camera (0.15 m).
    pub body_radius_m: f64,
    /// A placed person this close to a person seen before (not placed in this
    /// image) takes that person's ID (0.4 m).
    pub reid_gate_m: f64,
    /// An image track keeps its person while placed this close to them
    /// (0.6 m); further, it has jumped to someone else.
    pub reid_keep_m: f64,
    /// People not seen for this long are forgotten (60 s; 0: IDs are the
    /// image tracks').
    pub reid_forget_s: f64,
    /// People placed shorter than this are dropped, unless the box is cut at
    /// the top (0: none, the default).
    pub min_height_m: f64,
    /// People placed taller than this are dropped (0: none, the default).
    pub max_height_m: f64,
}

impl Default for PeopleConfig {
    fn default() -> Self {
        Self {
            min_score: 0.5,
            border_px: 2.0,
            keep_head_cut: true,
            camera_height_m: None,
            body_radius_m: 0.15,
            reid_gate_m: 0.4,
            reid_keep_m: 0.6,
            reid_forget_s: 60.0,
            min_height_m: 0.0,
            max_height_m: 0.0,
        }
    }
}

/// A person placed in the map at one image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Person {
    /// The person's ID in the map ([`PeopleIds`]).
    pub id: u64,
    /// The image track's (ByteTrack's) ID.
    pub track_id: u64,
    /// Where the person stands (the middle of the body on the ground), map
    /// frame, z up.
    pub foot: Point3<f64>,
    /// Height above the ground (a lower bound if the head is cut off).
    pub height: f64,
    /// Horizontal distance from the camera.
    pub distance: f64,
    pub score: f64,
}

/// The ground under the map's keyframes: the densest layer of the map's
/// points below the path they were taken along. `None` without enough.
pub fn ground_from_map(map: &VisualMap) -> Option<PathGround> {
    let mut keyframes: Vec<_> = map
        .keyframes
        .values()
        .filter_map(|k| Some((k.frame.id, k.frame.pose.as_ref()?.camera_center_world())))
        .collect();
    keyframes.sort_by_key(|(id, _)| *id);
    let path: Vec<Point3<f64>> = keyframes.into_iter().map(|(_, c)| c).collect();
    let points: Vec<Point3<f64>> = map.landmarks.values().map(|l| l.position).collect();
    PathGround::estimate(&path, &points, &GroundParams::default())
}

/// People's IDs in the map, over the image tracks (see the module's docs).
#[derive(Debug, Clone, Default)]
pub struct PeopleIds {
    /// Person ID -> (where they were last placed, smoothed; when, ns).
    people: HashMap<u64, (Vector2<f64>, i64)>,
    /// Image track ID -> person ID.
    links: HashMap<u64, u64>,
    next: u64,
}

impl PeopleIds {
    /// The map IDs of the people placed in one image (`(image track ID,
    /// position on the ground)`), in the same order.
    pub fn assign(
        &mut self,
        timestamp_ns: i64,
        placed: &[(u64, Vector2<f64>)],
        config: &PeopleConfig,
    ) -> Vec<u64> {
        if config.reid_forget_s <= 0.0 {
            return placed.iter().map(|(track, _)| *track).collect();
        }
        let forget_ns = (config.reid_forget_s * 1e9) as i64;
        self.people
            .retain(|_, (_, seen)| timestamp_ns - *seen <= forget_ns);
        let mut ids: Vec<Option<u64>> = vec![None; placed.len()];
        let mut used = Vec::new();
        // Image tracks that stay with their person.
        for (k, (track, at)) in placed.iter().enumerate() {
            if let Some(&id) = self.links.get(track) {
                if let Some((last, _)) = self.people.get(&id) {
                    if !used.contains(&id) && (at - last).norm() < config.reid_keep_m {
                        ids[k] = Some(id);
                        used.push(id);
                    }
                }
            }
        }
        // The others: the nearest person seen before, closest pairs first.
        let mut candidates = Vec::new();
        for (k, (_, at)) in placed.iter().enumerate() {
            if ids[k].is_some() {
                continue;
            }
            for (&id, (last, _)) in &self.people {
                let distance = (at - last).norm();
                if !used.contains(&id) && distance < config.reid_gate_m {
                    candidates.push((distance, k, id));
                }
            }
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
        for (_, k, id) in candidates {
            if ids[k].is_none() && !used.contains(&id) {
                ids[k] = Some(id);
                used.push(id);
            }
        }
        placed
            .iter()
            .zip(ids)
            .map(|((track, at), id)| {
                let id = id.unwrap_or_else(|| {
                    self.next += 1;
                    self.people.insert(self.next, (*at, timestamp_ns));
                    self.next
                });
                self.links.insert(*track, id);
                let entry = self.people.entry(id).or_insert((*at, timestamp_ns));
                if entry.1 != timestamp_ns {
                    entry.0 = entry.0 * 0.7 + at * 0.3;
                }
                entry.1 = timestamp_ns;
                id
            })
            .collect()
    }
}

/// Detection, tracking and placement in the map, image by image.
pub struct PeoplePerception<D> {
    detector: D,
    tracker: ByteTracker,
    calibration: BasaltCalibration,
    ground: Option<PathGround>,
    config: PeopleConfig,
    ids: PeopleIds,
}

impl<D: ObjectDetector> PeoplePerception<D> {
    pub fn new(
        detector: D,
        calibration: BasaltCalibration,
        ground: Option<PathGround>,
        config: PeopleConfig,
    ) -> Self {
        Self {
            detector,
            tracker: ByteTracker::new(ByteTrackConfig::default()),
            calibration,
            ground,
            config,
            ids: PeopleIds::default(),
        }
    }

    /// The floor's height under the camera at `camera` (map frame).
    pub fn ground_z(&self, camera: &Point3<f64>) -> Option<f64> {
        match (&self.ground, self.config.camera_height_m) {
            (Some(ground), _) => Some(ground.height_at(&Vector2::new(camera.x, camera.y))),
            (None, Some(height)) => Some(camera.z - height),
            (None, None) => None,
        }
    }

    /// Detect and track the people in `image` (camera 0) and place them with
    /// the IMU's pose in the map `imu_in_map` at the image's time.
    pub fn process(
        &mut self,
        timestamp_ns: i64,
        image: &RgbImage,
        imu_in_map: &SE3,
    ) -> Result<Vec<Person>, D::Error> {
        let detections = self.detector.detect(image)?;
        let tracked = self.tracker.update(&detections);
        Ok(self.place(timestamp_ns, &tracked, imu_in_map))
    }

    /// Detect and track only (the map pose may come later): see [`Self::place`].
    pub fn detect_and_track(
        &mut self,
        image: &RgbImage,
    ) -> Result<Vec<visloc_objects::TrackedObject>, D::Error> {
        let detections = self.detector.detect(image)?;
        Ok(self.tracker.update(&detections))
    }

    /// Track detections made elsewhere (by a detector on another thread),
    /// images in time order: see [`Self::place`].
    pub fn track(
        &mut self,
        detections: &[visloc_objects::Detection],
    ) -> Vec<visloc_objects::TrackedObject> {
        self.tracker.update(detections)
    }

    /// Place tracked people with the IMU's pose in the map at the image's
    /// time, and give them their IDs in the map. Images in time order.
    pub fn place(
        &mut self,
        timestamp_ns: i64,
        tracked: &[visloc_objects::TrackedObject],
        imu_in_map: &SE3,
    ) -> Vec<Person> {
        let (Some(camera), Some(t_imu_cam)) = (
            self.calibration.camera(0),
            self.calibration.t_imu_cam.first(),
        ) else {
            return Vec::new();
        };
        let (width, height) = self.calibration.resolutions[0];
        let (width, height) = (f64::from(width), f64::from(height));
        let camera_in_map = imu_in_map.compose(t_imu_cam);
        let center = Point3::from(camera_in_map.translation);
        let Some(ground_z) = self.ground_z(&center) else {
            return Vec::new();
        };
        let border = self.config.border_px;
        let mut people: Vec<Person> = tracked
            .iter()
            .filter(|t| t.class_id == PERSON_CLASS && t.score >= self.config.min_score)
            .filter(|t| {
                t.bbox.x_min > border
                    && t.bbox.x_max < width - border
                    && t.bbox.y_max < height - border
                    && (self.config.keep_head_cut || t.bbox.y_min > border)
            })
            .filter_map(|t| {
                let rays = BoxRays::from_box(&t.bbox, &camera_in_map.rotation, |x, y| {
                    camera.unproject(&Point2::new(x, y))
                })?;
                let placed = place_on_ground(&center, &rays, ground_z, timestamp_ns)?;
                let head_cut = t.bbox.y_min <= border;
                let (min, max) = (self.config.min_height_m, self.config.max_height_m);
                if (max > 0.0 && placed.height > max) || (!head_cut && placed.height < min) {
                    return None;
                }
                let away = Vector2::new(placed.contact.x - center.x, placed.contact.y - center.y);
                let shift = away / away.norm().max(1e-9) * self.config.body_radius_m;
                Some(Person {
                    id: t.id.0,
                    track_id: t.id.0,
                    foot: Point3::new(
                        placed.contact.x + shift.x,
                        placed.contact.y + shift.y,
                        placed.contact.z,
                    ),
                    height: placed.height,
                    distance: placed.distance + self.config.body_radius_m,
                    score: t.score,
                })
            })
            .collect();
        let on_ground: Vec<(u64, Vector2<f64>)> = people
            .iter()
            .map(|p| (p.track_id, Vector2::new(p.foot.x, p.foot.y)))
            .collect();
        let ids = self.ids.assign(timestamp_ns, &on_ground, &self.config);
        for (person, id) in people.iter_mut().zip(ids) {
            person.id = id;
        }
        people
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{UnitQuaternion, Vector3};
    use visloc_objects::{BBox, Detection, ReplayDetector};

    const CALIBRATION: &str = r#"{"value0": {
        "T_imu_cam": [
            {"px": 0.0, "py": 0.0, "pz": 0.0, "qx": -0.5, "qy": 0.5, "qz": -0.5, "qw": 0.5},
            {"px": 0.1, "py": 0.0, "pz": 0.0, "qx": -0.5, "qy": 0.5, "qz": -0.5, "qw": 0.5}
        ],
        "intrinsics": [
            {"camera_type": "ds", "intrinsics": {"fx": 300.0, "fy": 300.0, "cx": 320.0, "cy": 240.0, "xi": 0.0, "alpha": 0.0}},
            {"camera_type": "ds", "intrinsics": {"fx": 300.0, "fy": 300.0, "cx": 320.0, "cy": 240.0, "xi": 0.0, "alpha": 0.0}}
        ],
        "resolution": [[640, 480], [640, 480]],
        "calib_accel_bias": [0,0,0,0,0,0,0,0,0], "calib_gyro_bias": [0,0,0,0,0,0,0,0,0,0,0,0],
        "imu_update_rate": 200.0, "accel_noise_std": [0.01,0.01,0.01], "gyro_noise_std": [0.001,0.001,0.001],
        "accel_bias_std": [0.001,0.001,0.001], "gyro_bias_std": [0.0001,0.0001,0.0001],
        "T_mocap_world": {"px": 0, "py": 0, "pz": 0, "qx": 0, "qy": 0, "qz": 0, "qw": 1},
        "T_imu_marker": {"px": 0, "py": 0, "pz": 0, "qx": 0, "qy": 0, "qz": 0, "qw": 1},
        "mocap_time_offset_ns": 0, "mocap_to_imu_offset_ns": 0, "cam_time_offset_ns": 0
    }}"#;

    fn image() -> RgbImage {
        RgbImage::new(640, 480, vec![0; 640 * 480 * 3]).unwrap()
    }

    fn person_box(x_min: f64, y_min: f64, x_max: f64, y_max: f64) -> Detection {
        Detection::new(BBox::new(x_min, y_min, x_max, y_max), 0.9, PERSON_CLASS)
    }

    #[test]
    fn a_person_ahead_is_placed_where_they_stand_and_keeps_its_id() {
        let calibration = BasaltCalibration::from_json_str(CALIBRATION).unwrap();
        // Camera 1 m above the floor (z = 0), looking along +x (the IMU at the
        // origin with x forward, camera z forward via T_imu_cam).
        let imu = SE3::new(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 1.0));
        // A person whose feet's front is 3 m ahead, 1.7 m tall: foot 1 m below
        // the optical axis, head 0.7 m above: rows 240 + 300/3 = 340 and
        // 240 - 70 = 170. Their middle is 0.15 m further.
        let frames = vec![vec![person_box(300.0, 170.0, 340.0, 340.0)]; 3];
        let mut people = PeoplePerception::new(
            ReplayDetector::new(frames),
            calibration,
            None,
            PeopleConfig {
                camera_height_m: Some(1.0),
                ..PeopleConfig::default()
            },
        );
        let mut ids = Vec::new();
        for k in 0..3 {
            let placed = people.process(k, &image(), &imu).unwrap();
            assert_eq!(placed.len(), 1, "frame {k}");
            let p = placed[0];
            assert!((p.foot.x - 3.15).abs() < 0.05, "x {}", p.foot.x);
            assert!(p.foot.y.abs() < 0.05, "y {}", p.foot.y);
            assert!(p.foot.z.abs() < 1e-6);
            assert!((p.height - 1.7).abs() < 0.05, "height {}", p.height);
            ids.push(p.id);
        }
        assert!(ids.windows(2).all(|w| w[0] == w[1]), "one ID: {ids:?}");
    }

    fn at(x: f64, y: f64) -> Vector2<f64> {
        Vector2::new(x, y)
    }

    #[test]
    fn a_person_keeps_their_id_when_the_image_track_changes_or_returns_later() {
        let config = PeopleConfig::default();
        let mut ids = PeopleIds::default();
        let s = 1_000_000_000;
        let first = ids.assign(0, &[(1, at(2.0, 0.0)), (2, at(2.0, 1.0))], &config);
        assert_ne!(first[0], first[1]);
        // Track 1 is lost; a new track 7 starts where that person stands.
        let next = ids.assign(s, &[(7, at(2.1, 0.05)), (2, at(2.0, 1.0))], &config);
        assert_eq!(next, first);
        // Both hidden for 30 s, then seen again on the next lap.
        let later = ids.assign(31 * s, &[(9, at(2.05, 1.1)), (8, at(1.95, 0.0))], &config);
        assert_eq!(later, vec![first[1], first[0]]);
        // Someone new, away from both.
        let new = ids.assign(32 * s, &[(10, at(5.0, 5.0))], &config);
        assert!(!first.contains(&new[0]));
    }

    #[test]
    fn an_image_track_that_jumps_to_a_neighbour_does_not_take_its_id_along() {
        let config = PeopleConfig::default();
        let mut ids = PeopleIds::default();
        let s = 100_000_000;
        let a = ids.assign(0, &[(1, at(3.0, 0.0)), (2, at(3.0, 0.8))], &config);
        // Track 1 jumps onto person 2's place (track 2 lost): person 2's ID.
        let b = ids.assign(s, &[(1, at(3.0, 0.8))], &config);
        assert_eq!(b, vec![a[1]]);
        // A person forgotten after reid_forget_s gets a new ID.
        let c = ids.assign(70 * 10 * s, &[(3, at(3.0, 0.0))], &config);
        assert!(!a.contains(&c[0]));
    }

    #[test]
    fn boxes_cut_at_the_sides_or_bottom_are_skipped_but_not_at_the_top() {
        let calibration = BasaltCalibration::from_json_str(CALIBRATION).unwrap();
        let imu = SE3::new(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 1.0));
        let frames = vec![vec![
            person_box(300.0, 0.0, 340.0, 440.0),   // head cut: kept
            person_box(0.0, 170.0, 40.0, 340.0),    // left edge: skipped
            person_box(500.0, 100.0, 560.0, 479.5), // bottom: skipped
        ]];
        let mut people = PeoplePerception::new(
            ReplayDetector::new(frames),
            calibration,
            None,
            PeopleConfig {
                camera_height_m: Some(1.0),
                ..PeopleConfig::default()
            },
        );
        let placed = people.process(0, &image(), &imu).unwrap();
        // The feet's front 1.5 m ahead (row 240 + 300/1.5), 2.2 m at least.
        assert_eq!(placed.len(), 1);
        assert!((placed[0].foot.x - 1.65).abs() < 0.05, "{placed:?}");
        assert!((placed[0].height - 2.2).abs() < 0.05, "{placed:?}");
    }

    #[test]
    fn people_too_short_or_too_tall_are_dropped() {
        let calibration = BasaltCalibration::from_json_str(CALIBRATION).unwrap();
        let imu = SE3::new(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 1.0));
        // All with the feet's front 3 m ahead (row 340): 1.7 m (row 170),
        // 0.5 m (row 290) and 2.6 m (row 80).
        let frames = vec![vec![
            person_box(100.0, 170.0, 140.0, 340.0),
            person_box(200.0, 290.0, 240.0, 340.0),
            person_box(300.0, 80.0, 340.0, 340.0),
        ]];
        let config = PeopleConfig {
            camera_height_m: Some(1.0),
            min_height_m: 1.0,
            max_height_m: 2.3,
            ..PeopleConfig::default()
        };
        let mut people = PeoplePerception::new(
            ReplayDetector::new(frames.clone()),
            calibration.clone(),
            None,
            config,
        );
        let placed = people.process(0, &image(), &imu).unwrap();
        assert_eq!(placed.len(), 1, "{placed:?}");
        assert!((placed[0].height - 1.7).abs() < 0.05, "{placed:?}");
        // Without the bounds (the default), all three.
        let config = PeopleConfig {
            min_height_m: 0.0,
            max_height_m: 0.0,
            ..config
        };
        let mut people = PeoplePerception::new(
            ReplayDetector::new(frames),
            calibration.clone(),
            None,
            config,
        );
        assert_eq!(people.process(0, &image(), &imu).unwrap().len(), 3);
        // A box cut at the top is kept however short its visible part: a
        // camera 0.3 m above the floor, the feet's front 1 m ahead (row 330).
        let low = SE3::new(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 0.3));
        let frames = vec![vec![person_box(300.0, 0.0, 340.0, 330.0)]];
        let mut people = PeoplePerception::new(
            ReplayDetector::new(frames),
            calibration,
            None,
            PeopleConfig {
                camera_height_m: Some(0.3),
                min_height_m: 2.0,
                ..PeopleConfig::default()
            },
        );
        let placed = people.process(0, &image(), &low).unwrap();
        assert_eq!(placed.len(), 1, "{placed:?}");
    }
}
