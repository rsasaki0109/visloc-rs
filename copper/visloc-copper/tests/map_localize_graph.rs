//! Map localization inside a real Copper runtime: a camera standing at the
//! origin of a synthetic saved map, whose VIO odometry runs in its own frame
//! (offset from the map), -> `MapLocalizeTask` -> a collecting sink. Once
//! the fixes set the correction, every VIO pose comes out at the map origin.

mod common;

use std::sync::Mutex;

use common::*;
use cu29::prelude::*;
use nalgebra::{UnitQuaternion, Vector3};
use visloc_copper::msgs::{CameraFrame, GrayImage16, MapPose, VioPose};
use visloc_copper::tasks::{feed_session, MapLocalizeConfig};
use visloc_core::geometry::SE3;

static POSES: Mutex<Vec<MapPose>> = Mutex::new(Vec::new());

/// The body's pose in the VIO's world frame: the map origin seen from an
/// odometry frame that started elsewhere.
fn odom_from_body() -> SE3 {
    SE3::new(
        UnitQuaternion::from_euler_angles(0.0, 0.0, 0.7),
        Vector3::new(2.0, -1.0, 0.3),
    )
}

/// Frame `index`: the map image and the VIO pose at its stamp.
fn rig_frame(index: i64) -> (CameraFrame, VioPose) {
    let stamp_ns = START_NS + index * CAMERA_PERIOD_NS;
    let image = GrayImage16::from_mono8(MAP_WIDTH as u32, MAP_HEIGHT as u32, &map_image());
    let pose = odom_from_body();
    let q = pose.rotation.quaternion();
    let vio = VioPose {
        frame_id: index as u64,
        stamp_ns,
        camera_stamp_ns: stamp_ns,
        translation: pose.translation.into(),
        rotation_xyzw: [q.i, q.j, q.k, q.w],
        ..VioPose::default()
    };
    let frame = CameraFrame {
        stamp_ns,
        left: image,
        right: None,
    };
    (frame, vio)
}

#[derive(Reflect)]
pub struct MapRig {
    next: i64,
}

impl Freezable for MapRig {}

impl CuSrcTask for MapRig {
    type Resources<'r> = ();
    type Output<'m> = output_msg!(CameraFrame, VioPose);

    fn new(_config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        Ok(Self { next: 0 })
    }

    fn process(&mut self, _ctx: &CuContext, output: &mut Self::Output<'_>) -> CuResult<()> {
        let (camera, vio) = output;
        let (frame, pose) = rig_frame(self.next);
        self.next += 1;
        camera.set_payload(frame);
        vio.set_payload(pose);
        Ok(())
    }
}

#[derive(Reflect)]
pub struct MapPoseCollector;

impl Freezable for MapPoseCollector {}

impl CuSinkTask for MapPoseCollector {
    type Resources<'r> = ();
    type Input<'m> = input_msg!(MapPose);

    fn new(_config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        Ok(Self)
    }

    fn process(&mut self, _ctx: &CuContext, input: &Self::Input<'_>) -> CuResult<()> {
        if let Some(pose) = input.payload() {
            POSES.lock().unwrap().push(pose.clone());
        }
        Ok(())
    }
}

#[copper_runtime(config = "tests/map_localize_graph.ron")]
struct MapLocalizeApp {}

fn assert_at_map_origin(pose: &MapPose) {
    let t = Vector3::from(pose.translation);
    assert!(t.norm() < 0.02, "map pose {t:?}");
    let [x, y, z, w] = pose.rotation_xyzw;
    let q = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(w, x, y, z));
    assert!(q.angle() < 0.01, "map rotation {} rad", q.angle());
    // The correction undoes the odometry frame's offset.
    let expected = odom_from_body().inverse();
    let odom_t = Vector3::from(pose.map_from_odom_translation);
    assert!((odom_t - expected.translation).norm() < 0.02);
}

#[test]
fn copper_graph_corrects_vio_into_the_map_frame() {
    let dir = tempfile::tempdir().unwrap();
    let map_dir = dir.path().join("map");
    write_basalt_map(&map_dir);
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/map_localize_graph.ron");
    let mut config = read_configuration(path).unwrap();
    let graph = config.get_graph_mut(None).unwrap();
    let id = graph.get_node_id_by_name("localize").unwrap();
    graph
        .get_node_mut(id)
        .unwrap()
        .set_param("map", map_dir.display().to_string());
    let mut app = MapLocalizeApp::builder()
        .with_config(config)
        .with_log_path(dir.path().join("localize.copper"), Some(32 * 1024 * 1024))
        .unwrap()
        .build()
        .unwrap()
        .start()
        .unwrap();
    let cycles = 12;
    for _ in 0..cycles {
        app.run_one_iteration().unwrap();
    }
    drop(app.stop().unwrap());
    let poses = POSES.lock().unwrap().clone();
    // A few fixes set the correction; every VIO pose after that is reported.
    assert!(poses.len() >= cycles - 5, "{} map poses", poses.len());
    for pose in &poses {
        assert_at_map_origin(pose);
    }
}

#[test]
fn threaded_localization_corrects_the_odometry_too() {
    let dir = tempfile::tempdir().unwrap();
    let map_dir = dir.path().join("map");
    write_basalt_map(&map_dir);
    let config = MapLocalizeConfig {
        map: Some(map_dir),
        threaded: true,
        ..MapLocalizeConfig::default()
    };
    let mut session = config.open_session().unwrap();
    let mut poses = Vec::new();
    for index in 0..40 {
        let (frame, vio) = rig_frame(index);
        poses.extend(feed_session(&mut session, Some(&frame), Some(&vio)));
        // Give the worker time for an attempt now and then.
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    session.finish();
    let counters = session.counters();
    assert!(counters.fixes >= 3, "{counters:?}");
    assert!(!poses.is_empty(), "{counters:?}");
    for pose in &poses {
        assert_at_map_origin(pose);
    }
}
