//! `ColmapLocalizeTask`: single images localized in a COLMAP map written to
//! disk (a text model plus a landmark descriptor store), directly and inside
//! a Copper runtime. The query camera stands `QUERY_TX` along x from the
//! map camera.

mod common;

use std::sync::Mutex;

use common::colmap_map::*;
use cu29::prelude::*;
use nalgebra::Vector3;
use visloc_copper::msgs::{CameraFrame, CameraLocalization, GrayImage16};
use visloc_copper::tasks::{ColmapLocalizeConfig, ColmapLocalizeTask};

static FIXES: Mutex<Vec<CameraLocalization>> = Mutex::new(Vec::new());

fn query_frame(index: i64) -> CameraFrame {
    CameraFrame {
        stamp_ns: 1_000 + index,
        left: GrayImage16::from_mono8(LOC_WIDTH as u32, LOC_HEIGHT as u32, &loc_query_image()),
        right: None,
    }
}

fn config(dir: &std::path::Path) -> ColmapLocalizeConfig {
    let descriptors = write_synthetic_map(dir);
    ColmapLocalizeConfig {
        map: Some(dir.to_path_buf()),
        descriptors: Some(descriptors),
        ..ColmapLocalizeConfig::default()
    }
}

fn assert_at_query(fix: &CameraLocalization) {
    assert!(fix.localized, "{fix:?}");
    let t = Vector3::from(fix.translation);
    assert!(
        (t - Vector3::new(expected_query_center_x(), 0.0, 0.0)).norm() < 0.02,
        "camera at {t:?}"
    );
    assert!(fix.se3().rotation.angle() < 0.01, "{fix:?}");
    assert!(fix.inlier_count >= 12, "{fix:?}");
    assert!(fix.reprojection_error_px < 2.0, "{fix:?}");
    assert!(fix.failure.is_empty(), "{fix:?}");
}

#[test]
fn localizes_a_query_image_in_a_colmap_map_on_disk() {
    let dir = tempfile::tempdir().unwrap();
    let mut task = ColmapLocalizeTask::open(&config(dir.path())).unwrap();
    assert!(task.core().descriptor_count() > 50);
    let fix = task.feed(Some(&query_frame(0))).unwrap();
    assert_eq!(fix.stamp_ns, 1_000);
    assert_at_query(&fix);
    assert!(task.feed(None).is_none());
    let counters = task.counters();
    assert_eq!(
        (counters.frames, counters.attempts, counters.localized),
        (1, 1, 1)
    );
}

#[test]
fn reports_failures_and_skips_frames() {
    let dir = tempfile::tempdir().unwrap();
    let mut task = ColmapLocalizeTask::open(&ColmapLocalizeConfig {
        localize_every: 2,
        camera: 1,
        ..config(dir.path())
    })
    .unwrap();
    // No right image on a monocular frame.
    let fix = task.feed(Some(&query_frame(0))).unwrap();
    assert!(!fix.localized && fix.failure.contains("right"), "{fix:?}");
    assert!(fix.reprojection_error_px.is_nan());
    // Skipped by `localize_every`.
    assert!(task.feed(Some(&query_frame(1))).is_none());
    // An image of the wrong size is a failure, not rescaled.
    let mut frame = query_frame(2);
    frame.right = Some(GrayImage16::from_mono8(16, 16, &[128; 256]));
    let fix = task.feed(Some(&frame)).unwrap();
    assert!(!fix.localized && !fix.failure.is_empty(), "{fix:?}");
    assert_eq!(fix.rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);
    assert!(task.feed(Some(&query_frame(3))).is_none());
    // The right image, when there is one.
    let mut frame = query_frame(4);
    frame.right = Some(frame.left.clone());
    assert_at_query(&task.feed(Some(&frame)).unwrap());
    let counters = task.counters();
    assert_eq!(
        (counters.frames, counters.attempts, counters.localized),
        (5, 3, 1)
    );
}

#[test]
fn threaded_localization_outputs_each_taken_image_in_a_later_cycle() {
    let dir = tempfile::tempdir().unwrap();
    let mut task = ColmapLocalizeTask::open(&ColmapLocalizeConfig {
        threaded: true,
        ..config(dir.path())
    })
    .unwrap();
    let mut fixes = Vec::new();
    let frames = 6;
    for index in 0..frames {
        fixes.extend(task.feed(Some(&query_frame(index))));
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    // Cycles without a frame still output what the worker finished.
    for _ in 0..200 {
        fixes.extend(task.feed(None));
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    fixes.extend(task.finish());
    let counters = task.counters();
    assert_eq!(counters.attempts, frames as u64);
    assert_eq!(
        counters.reported + counters.superseded,
        counters.attempts,
        "{counters:?}"
    );
    assert_eq!(fixes.len() as u64, counters.reported);
    // The first image goes to the idle worker and the last is never
    // replaced, so both are localized.
    assert_eq!(fixes.first().map(|fix| fix.stamp_ns), Some(1_000));
    assert_eq!(
        fixes.last().map(|fix| fix.stamp_ns),
        Some(1_000 + frames - 1)
    );
    assert!(fixes.windows(2).all(|w| w[0].stamp_ns < w[1].stamp_ns));
    fixes.iter().for_each(assert_at_query);
}

#[test]
fn rejects_bad_configurations() {
    let dir = tempfile::tempdir().unwrap();
    let error = |config: ColmapLocalizeConfig| ColmapLocalizeTask::open(&config).err().unwrap();
    assert!(error(ColmapLocalizeConfig::default()).contains("`map`"));
    let good = config(dir.path());
    assert!(error(ColmapLocalizeConfig {
        camera: 2,
        ..good.clone()
    })
    .contains("`camera`"));
    assert!(error(ColmapLocalizeConfig {
        localize_every: 0,
        ..good.clone()
    })
    .contains("localize_every"));
    assert!(error(ColmapLocalizeConfig {
        reprojection_threshold: 0.0,
        ..good.clone()
    })
    .contains("reprojection_threshold"));
    // A COLMAP model alone carries no descriptors.
    assert!(error(ColmapLocalizeConfig {
        descriptors: None,
        ..good
    })
    .contains("descriptor"));
}

#[derive(Reflect)]
pub struct QueryCamera {
    next: i64,
}

impl Freezable for QueryCamera {}

impl CuSrcTask for QueryCamera {
    type Resources<'r> = ();
    type Output<'m> = output_msg!(CameraFrame);

    fn new(_config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        Ok(Self { next: 0 })
    }

    fn process(&mut self, _ctx: &CuContext, output: &mut Self::Output<'_>) -> CuResult<()> {
        output.set_payload(query_frame(self.next));
        self.next += 1;
        Ok(())
    }
}

#[derive(Reflect)]
pub struct LocalizationCollector;

impl Freezable for LocalizationCollector {}

impl CuSinkTask for LocalizationCollector {
    type Resources<'r> = ();
    type Input<'m> = input_msg!(CameraLocalization);

    fn new(_config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        Ok(Self)
    }

    fn process(&mut self, _ctx: &CuContext, input: &Self::Input<'_>) -> CuResult<()> {
        if let Some(fix) = input.payload() {
            FIXES.lock().unwrap().push(fix.clone());
        }
        Ok(())
    }
}

#[copper_runtime(config = "tests/colmap_localize_graph.ron")]
struct ColmapLocalizeApp {}

#[test]
fn copper_graph_localizes_every_other_frame() {
    let dir = tempfile::tempdir().unwrap();
    let map_dir = dir.path().join("map");
    let descriptors = write_synthetic_map(&map_dir);
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/colmap_localize_graph.ron"
    );
    let mut config = read_configuration(path).unwrap();
    let graph = config.get_graph_mut(None).unwrap();
    let id = graph.get_node_id_by_name("localize").unwrap();
    let node = graph.get_node_mut(id).unwrap();
    node.set_param("map", map_dir.display().to_string());
    node.set_param("descriptors", descriptors.display().to_string());
    node.set_param("localize_every", 2);
    let mut app = ColmapLocalizeApp::builder()
        .with_config(config)
        .with_log_path(dir.path().join("localize.copper"), Some(32 * 1024 * 1024))
        .unwrap()
        .build()
        .unwrap()
        .start()
        .unwrap();
    for _ in 0..4 {
        app.run_one_iteration().unwrap();
    }
    drop(app.stop().unwrap());
    let fixes = FIXES.lock().unwrap().clone();
    assert_eq!(
        fixes.iter().map(|fix| fix.stamp_ns).collect::<Vec<_>>(),
        [1_000, 1_002]
    );
    fixes.iter().for_each(assert_at_query);
}
