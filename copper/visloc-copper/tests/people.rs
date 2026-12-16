//! `PeopleTask` with a detector that sees one person standing 3 m in
//! front of the camera: placed in the map with the body's map pose at the
//! image's stamp (also when that pose comes later), dropped without one,
//! and inside a Copper graph (with `PeopleCsvSink`).

use std::sync::Mutex;

use cu29::prelude::*;
use nalgebra::{UnitQuaternion, Vector3};
use visloc_copper::msgs::{CameraFrame, GrayImage16, MapPose, PeopleInMap};
use visloc_copper::tasks::{PeopleDetector, PeopleTask, PeopleTaskConfig, YoloxPeopleTask};
use visloc_objects::{BBox, Detection, ObjectDetector, RgbImage};

/// The Basalt calibration of `visloc_map_localize::people`'s tests: 640x480,
/// f = 300, the camera looking along the IMU's +x.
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

/// One person whose feet's front is 3 m ahead of a camera 1 m above the
/// floor, 1.7 m tall: rows 340 (feet) and 170 (head). Their middle stands
/// at 3.15 m.
#[derive(Default)]
pub struct OnePerson;

impl ObjectDetector for OnePerson {
    type Error = std::convert::Infallible;

    fn detect(&mut self, _image: &RgbImage) -> Result<Vec<Detection>, Self::Error> {
        Ok(vec![Detection::new(
            BBox::new(300.0, 170.0, 340.0, 340.0),
            0.9,
            0,
        )])
    }
}

impl cu29::reflect::TypePath for OnePerson {
    fn type_path() -> &'static str {
        "people::OnePerson"
    }

    fn short_type_path() -> &'static str {
        "OnePerson"
    }
}

impl PeopleDetector for OnePerson {
    fn from_config(_config: &PeopleTaskConfig) -> Result<Self, String> {
        Ok(Self)
    }
}

pub type OnePersonTask = PeopleTask<OnePerson>;

const PERIOD_NS: i64 = 100_000_000;

fn frame(index: i64) -> CameraFrame {
    CameraFrame {
        stamp_ns: index * PERIOD_NS,
        left: GrayImage16::from_mono8(640, 480, &vec![0; 640 * 480]),
        right: None,
    }
}

/// The body (IMU) 1 m above the floor at (1, 2), facing +y: the person
/// stands at (1, 2 + 3.15, 0).
fn map_pose(index: i64) -> MapPose {
    let q = UnitQuaternion::from_euler_angles(0.0, 0.0, std::f64::consts::FRAC_PI_2);
    MapPose {
        stamp_ns: index * PERIOD_NS,
        translation: [1.0, 2.0, 1.0],
        rotation_xyzw: [q.i, q.j, q.k, q.w],
        ..MapPose::default()
    }
}

fn config(dir: &std::path::Path) -> PeopleTaskConfig {
    let calibration = dir.join("calibration.json");
    std::fs::write(&calibration, CALIBRATION).unwrap();
    PeopleTaskConfig {
        calibration: Some(calibration),
        camera_height_m: Some(1.0),
        ..PeopleTaskConfig::default()
    }
}

fn assert_person_ahead(people: &PeopleInMap, stamp_ns: i64) {
    assert_eq!(people.stamp_ns, stamp_ns);
    assert_eq!(people.people.len(), 1, "{people:?}");
    let person = &people.people[0];
    let at = Vector3::from(person.position);
    assert!(
        (at - Vector3::new(1.0, 5.15, 0.0)).norm() < 0.05,
        "at {at:?}"
    );
    assert!((person.height - 1.7).abs() < 0.05, "{person:?}");
    assert!((person.distance - 3.15).abs() < 0.05, "{person:?}");
}

#[test]
fn places_people_with_the_map_pose_at_the_image_stamp() {
    let dir = tempfile::tempdir().unwrap();
    let mut task = OnePersonTask::open(&config(dir.path())).unwrap();
    let mut ids = Vec::new();
    for index in 0..3 {
        let people = task
            .feed(Some(&frame(index)), Some(&map_pose(index)))
            .unwrap()
            .unwrap();
        assert_person_ahead(&people, index * PERIOD_NS);
        ids.push(people.people[0].id);
    }
    assert!(ids.windows(2).all(|w| w[0] == w[1]), "one ID: {ids:?}");
    let counters = task.counters();
    assert_eq!(
        (counters.frames, counters.placed_images, counters.people),
        (3, 3, 3)
    );
}

#[test]
fn waits_for_a_late_map_pose_and_drops_images_without_one() {
    let dir = tempfile::tempdir().unwrap();
    let mut task = OnePersonTask::open(&PeopleTaskConfig {
        pose_wait_ms: 250.0,
        ..config(dir.path())
    })
    .unwrap();
    // The map pose of image 0 comes a cycle later (localization takes its
    // time): image 0 waits for it.
    assert!(task.feed(Some(&frame(0)), None).unwrap().is_none());
    let people = task
        .feed(Some(&frame(1)), Some(&map_pose(0)))
        .unwrap()
        .unwrap();
    assert_person_ahead(&people, 0);
    // Images 1 to 3 get no pose of their own: once image 4's comes, their
    // nearest poses are 100 ms or more away (over `max_pose_gap_ms`, 60), so
    // they are dropped, and image 4 is placed.
    assert!(task.feed(Some(&frame(2)), None).unwrap().is_none());
    assert!(task.feed(Some(&frame(3)), None).unwrap().is_none());
    let people = task.feed(Some(&frame(4)), Some(&map_pose(4))).unwrap();
    assert_person_ahead(&people.unwrap(), 4 * PERIOD_NS);
    // No map pose at all any more: image 5 waits until a frame 250 ms (more
    // than `pose_wait_ms`) after it comes, then is dropped.
    for index in 5..8 {
        assert!(task.feed(Some(&frame(index)), None).unwrap().is_none());
    }
    assert_eq!(task.counters().without_pose, 3);
    assert!(task.feed(Some(&frame(8)), None).unwrap().is_none());
    assert_eq!(task.counters().without_pose, 4);
    let counters = task.counters();
    assert_eq!((counters.placed_images, counters.without_pose), (2, 4));
}

#[test]
fn detects_every_nth_frame_and_checks_its_configuration() {
    let dir = tempfile::tempdir().unwrap();
    let mut task = OnePersonTask::open(&PeopleTaskConfig {
        detect_every: 2,
        ..config(dir.path())
    })
    .unwrap();
    let placed: Vec<i64> = (0..4)
        .filter_map(|index| {
            task.feed(Some(&frame(index)), Some(&map_pose(index)))
                .unwrap()
        })
        .map(|people| people.stamp_ns)
        .collect();
    assert_eq!(placed, [0, 2 * PERIOD_NS]);
    assert_eq!(task.counters().detected, 2);

    let error = |config: PeopleTaskConfig| OnePersonTask::open(&config).err().unwrap();
    let good = config(dir.path());
    assert!(error(PeopleTaskConfig {
        calibration: None,
        ..good.clone()
    })
    .contains("calibration"));
    assert!(error(PeopleTaskConfig {
        camera_height_m: None,
        ..good.clone()
    })
    .contains("floor"));
    assert!(error(PeopleTaskConfig {
        detect_every: 0,
        ..good.clone()
    })
    .contains("detect_every"));
    // YOLOX needs its model.
    assert!(YoloxPeopleTask::open(&good)
        .err()
        .unwrap()
        .contains("`model`"));
}

/// [`OnePerson`], taking 200 ms per image.
pub struct SlowPerson;

impl ObjectDetector for SlowPerson {
    type Error = std::convert::Infallible;

    fn detect(&mut self, image: &RgbImage) -> Result<Vec<Detection>, Self::Error> {
        std::thread::sleep(std::time::Duration::from_millis(200));
        OnePerson.detect(image)
    }
}

impl cu29::reflect::TypePath for SlowPerson {
    fn type_path() -> &'static str {
        "people::SlowPerson"
    }

    fn short_type_path() -> &'static str {
        "SlowPerson"
    }
}

impl PeopleDetector for SlowPerson {
    fn from_config(_config: &PeopleTaskConfig) -> Result<Self, String> {
        Ok(Self)
    }
}

#[test]
fn threaded_detection_does_not_hold_up_the_cycle() {
    let dir = tempfile::tempdir().unwrap();
    let mut task = PeopleTask::<SlowPerson>::open(&PeopleTaskConfig {
        threaded: true,
        ..config(dir.path())
    })
    .unwrap();
    let mut placed = Vec::new();
    let frames = 12;
    for index in 0..frames {
        let start = std::time::Instant::now();
        placed.extend(
            task.feed(Some(&frame(index)), Some(&map_pose(index)))
                .unwrap(),
        );
        // The cycle takes far less than the detector's 200 ms.
        assert!(
            start.elapsed().as_millis() < 100,
            "cycle {index}: {:?}",
            start.elapsed()
        );
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    placed.extend(task.finish().unwrap());
    let counters = task.counters();
    // While the detector is busy, newer frames replace the waiting one.
    assert!(counters.superseded > 0, "{counters:?}");
    assert_eq!(
        counters.detected + counters.superseded,
        frames as u64,
        "{counters:?}"
    );
    assert_eq!(placed.len() as u64, counters.detected, "{counters:?}");
    for people in &placed {
        let index = people.stamp_ns / PERIOD_NS;
        assert_person_ahead(people, index * PERIOD_NS);
    }
    // The images come out in time order, the first and the last included.
    let stamps: Vec<i64> = placed.iter().map(|people| people.stamp_ns).collect();
    assert!(stamps.windows(2).all(|w| w[0] < w[1]), "{stamps:?}");
    assert_eq!(stamps.first(), Some(&0));
    assert_eq!(stamps.last(), Some(&((frames - 1) * PERIOD_NS)));
}

#[derive(Reflect)]
pub struct Camera {
    next: i64,
}

impl Freezable for Camera {}

impl CuSrcTask for Camera {
    type Resources<'r> = ();
    type Output<'m> = output_msg!(CameraFrame, MapPose);

    fn new(_config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        Ok(Self { next: 0 })
    }

    fn process(&mut self, _ctx: &CuContext, output: &mut Self::Output<'_>) -> CuResult<()> {
        let (camera, pose) = output;
        camera.set_payload(frame(self.next));
        // The map pose comes a frame late.
        if self.next > 0 {
            pose.set_payload(map_pose(self.next - 1));
        } else {
            pose.clear_payload();
        }
        self.next += 1;
        Ok(())
    }
}

static PEOPLE: Mutex<Vec<PeopleInMap>> = Mutex::new(Vec::new());

#[derive(Reflect)]
pub struct PeopleCollector;

impl Freezable for PeopleCollector {}

impl CuSinkTask for PeopleCollector {
    type Resources<'r> = ();
    type Input<'m> = input_msg!(PeopleInMap);

    fn new(_config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        Ok(Self)
    }

    fn process(&mut self, _ctx: &CuContext, input: &Self::Input<'_>) -> CuResult<()> {
        if let Some(people) = input.payload() {
            PEOPLE.lock().unwrap().push(people.clone());
        }
        Ok(())
    }
}

#[copper_runtime(config = "tests/people_graph.ron")]
struct PeopleApp {}

#[test]
fn copper_graph_places_people_in_the_map() {
    let dir = tempfile::tempdir().unwrap();
    let task_config = config(dir.path());
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/people_graph.ron");
    let mut config = read_configuration(path).unwrap();
    let graph = config.get_graph_mut(None).unwrap();
    let id = graph.get_node_id_by_name("people").unwrap();
    let node = graph.get_node_mut(id).unwrap();
    node.set_param(
        "calibration",
        task_config.calibration.unwrap().display().to_string(),
    );
    node.set_param("camera_height_m", 1.0);
    let csv = dir.path().join("people.csv");
    let id = graph.get_node_id_by_name("csv").unwrap();
    let node = graph.get_node_mut(id).unwrap();
    node.set_param("path", csv.display().to_string());
    let mut app = PeopleApp::builder()
        .with_config(config)
        .with_log_path(dir.path().join("people.copper"), Some(32 * 1024 * 1024))
        .unwrap()
        .build()
        .unwrap()
        .start()
        .unwrap();
    for _ in 0..5 {
        app.run_one_iteration().unwrap();
    }
    drop(app.stop().unwrap());
    let people = PEOPLE.lock().unwrap().clone();
    // Each image comes out the cycle after it, with its pose.
    assert_eq!(people.len(), 4);
    for (index, people) in people.iter().enumerate() {
        assert_person_ahead(people, index as i64 * PERIOD_NS);
    }
    // The CSV sink writes a line per person, as `visloc_people_node --record`.
    let csv = std::fs::read_to_string(csv).unwrap();
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(
        lines[0],
        "object_id,class_id,timestamp_ns,x,y,z,height,distance"
    );
    assert_eq!(lines.len(), 5);
    let fields: Vec<&str> = lines[2].split(',').collect();
    assert_eq!(fields[..3], ["1", "0", &PERIOD_NS.to_string()]);
    let number = |i: usize| fields[i].parse::<f64>().unwrap();
    assert!((number(3) - 1.0).abs() < 0.05, "{csv}");
    assert!((number(7) - 3.15).abs() < 0.05, "{csv}");
}
