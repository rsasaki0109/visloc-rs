//! People in the map, from the camera, while the robot localizes
//! (`visloc_people_node`).
//!
//! Each camera-0 image goes through a person detector (YOLOX through
//! `visloc_objects`, or any [`ObjectDetector`]) and ByteTrack, which gives
//! each person a track ID. With the body's pose in the map at that time
//! (`visloc_map_localize_node`'s `map_pose`), each tracked box is placed on
//! the ground where the ray through the middle of its bottom edge meets it
//! (`visloc_objects::ground::place_on_ground`): the person's foot, in the map
//! frame. The box's bottom is the front of the feet, so the person is put
//! `body_radius_m` further along the ray, where the middle of the body stands.
//! The ground comes from the saved map ([`ground_from_map`]: the
//! densest layer of the map's points below the path its keyframes were taken
//! along), or from a fixed camera height.
//!
//! Boxes cut by the left, right or bottom of the image are skipped (the foot
//! is not in view); with `keep_head_cut`, those cut only at the top are kept,
//! as people standing close to a low camera lose their heads first. Their
//! height is then only a lower bound.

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
}

impl Default for PeopleConfig {
    fn default() -> Self {
        Self {
            min_score: 0.5,
            border_px: 2.0,
            keep_head_cut: true,
            camera_height_m: None,
            body_radius_m: 0.15,
        }
    }
}

/// A person placed in the map at one image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Person {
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

/// Detection, tracking and placement in the map, image by image.
pub struct PeoplePerception<D> {
    detector: D,
    tracker: ByteTracker,
    calibration: BasaltCalibration,
    ground: Option<PathGround>,
    config: PeopleConfig,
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

    /// Place tracked people with the IMU's pose in the map at the image's time.
    pub fn place(
        &self,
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
        tracked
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
                let away = Vector2::new(placed.contact.x - center.x, placed.contact.y - center.y);
                let shift = away / away.norm().max(1e-9) * self.config.body_radius_m;
                Some(Person {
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
            .collect()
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
            ids.push(p.track_id);
        }
        assert!(ids.windows(2).all(|w| w[0] == w[1]), "one ID: {ids:?}");
    }

    #[test]
    fn boxes_cut_at_the_sides_or_bottom_are_skipped_but_not_at_the_top() {
        let calibration = BasaltCalibration::from_json_str(CALIBRATION).unwrap();
        let imu = SE3::new(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 1.0));
        let frames = vec![vec![
            person_box(300.0, 0.0, 340.0, 340.0),   // head cut: kept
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
        assert_eq!(placed.len(), 1);
        assert!((placed[0].foot.x - 3.15).abs() < 0.05);
    }
}
