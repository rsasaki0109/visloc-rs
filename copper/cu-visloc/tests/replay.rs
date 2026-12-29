//! Copper log replay of the map feedback loop (`tests/fusion_graph.ron`).
//!
//! The graph runs as usual and is recorded. A simulation build of the same
//! graph then re-runs it from its log. In the re-run the
//! sources come from the recording, so the feedback that came out of the
//! loop channel is replayed as well. The sinks are suppressed, so the loop
//! channel is not written. The VIO and map localization run again for real.
//! The re-run must reproduce the recorded copperlists byte for byte, as must
//! a second recording.

mod common;

use std::path::Path;

use bincode::config::standard;
use common::fusion_rig::*;
use common::*;
use cu29::bincode;
use cu29::prelude::*;
use cu29::simulation::recorded_copperlist_timestamp;
use cu29_export::copperlists_reader;

const CYCLES: u64 = 40;
/// Mock-clock step between two copperlists: the camera period.
const DT_NANOS: u64 = CAMERA_PERIOD_NS as u64;
const LOG_SLAB_SIZE: Option<usize> = Some(64 * 1024 * 1024);

/// The test graph with its copperlists logged: the graphs here leave task
/// logging off (a frame's stereo pair is about 1.5 MB). Keyframes stay off,
/// as compiled (the tasks have no frozen state).
fn logged_graph_config(map_dir: &Path) -> CuConfig {
    let mut config = fusion_graph_config(map_dir);
    let logging = config
        .logging
        .as_mut()
        .expect("the test graph has a logging section");
    logging.enable_task_logging = true;
    logging.enable_keyframe_logging = false;
    // A copperlist holds a stereo pair: sections well above that.
    logging.section_size_mib = Some(16);
    config
}

/// The graph as it runs.
mod live {
    use super::*;

    #[copper_runtime(config = "tests/fusion_graph.ron")]
    struct FusionApp {}

    pub fn record(map_dir: &Path, log: &Path) {
        let (clock, clock_mock) = RobotClock::mock();
        let mut app = FusionApp::builder()
            .with_clock(clock)
            .with_config(logged_graph_config(map_dir))
            .with_log_path(log, LOG_SLAB_SIZE)
            .unwrap()
            .build()
            .unwrap()
            .start()
            .unwrap();
        for cycle in 0..CYCLES {
            clock_mock.set_value(cycle * DT_NANOS);
            app.run_one_iteration().unwrap();
        }
        drop(app.stop().unwrap());
    }
}

/// The same graph built for simulation, to re-run a recording.
mod sim {
    use super::*;

    #[copper_runtime(config = "tests/fusion_graph.ron", sim_mode = true)]
    struct FusionReplayApp {}

    pub type RecordedCl = CopperList<default::CuStampedDataSet>;

    /// Re-runs a recording on a fresh application: recorded sources,
    /// suppressed sinks, every other task executed.
    // The raw lifecycle lets the harness flush each copperlist to the log.
    #[allow(deprecated)]
    pub fn resim(map_dir: &Path, recorded: &[RecordedCl], log: &Path) {
        let (clock, clock_mock) = RobotClock::mock();
        let mut noop = |_step: default::SimStep<'_>| SimOverride::ExecuteByRuntime;
        let mut app = FusionReplayApp::builder()
            .with_clock(clock)
            .with_config(logged_graph_config(map_dir))
            .with_log_path(log, LOG_SLAB_SIZE)
            .unwrap()
            .with_sim_callback(&mut noop)
            .build()
            .unwrap();
        app.start_all_tasks(&mut noop).unwrap();
        for copperlist in recorded {
            let timestamp = recorded_copperlist_timestamp(copperlist).unwrap();
            clock_mock.set_value(timestamp.as_nanos());
            let mut replay =
                |step: default::SimStep<'_>| default::recorded_debug_replay_step(step, copperlist);
            app.run_one_iteration(&mut replay).unwrap();
            app.copper_runtime_mut()
                .copperlists_manager
                .finish_pending()
                .unwrap();
        }
        app.stop_all_tasks(&mut noop).unwrap();
    }

    pub fn read_copperlists(path: &Path) -> Vec<RecordedCl> {
        let UnifiedLogger::Read(read_logger) = UnifiedLoggerBuilder::new()
            .file_base_name(path)
            .build()
            .unwrap()
        else {
            panic!("the logger builder did not return a reader");
        };
        let mut reader = UnifiedLoggerIOReader::new(read_logger, UnifiedLogType::CopperList);
        copperlists_reader::<default::CuStampedDataSet>(&mut reader).collect()
    }
}

use sim::{read_copperlists, RecordedCl};

fn encode<T: bincode::Encode>(value: &T) -> Vec<u8> {
    bincode::encode_to_vec(value, standard()).unwrap()
}

fn assert_copperlists_eq(actual: &[RecordedCl], expected: &[RecordedCl], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: copperlist count");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            encode(actual) == encode(expected),
            "{what}: copperlist {index} differs\n  got:      vio {:?}\n  recorded: vio {:?}",
            actual.msgs.get_vio_output().payload(),
            expected.msgs.get_vio_output().payload(),
        );
    }
}

/// One test on purpose: Copper's log runtime is process-wide, so two tests
/// building applications in one binary would race on it.
#[test]
fn the_map_feedback_loop_replays_from_its_log() {
    let dir = tempfile::tempdir().unwrap();
    let map_dir = dir.path().join("map");
    write_basalt_map(&map_dir);
    let (record_a, record_b, resim_a) = (
        dir.path().join("record_a.copper"),
        dir.path().join("record_b.copper"),
        dir.path().join("resim_a.copper"),
    );

    live::record(&map_dir, &record_a);
    live::record(&map_dir, &record_b);
    let recorded = read_copperlists(&record_a);
    assert_eq!(
        recorded.len(),
        CYCLES as usize,
        "the recording lost copperlists"
    );

    // The recording has to go round the loop, or it would replay equal for
    // the wrong reason: fixes came out of the channel into the VIO.
    let fed_back: usize = recorded
        .iter()
        .filter_map(|cl| cl.msgs.get_feedback_in_output().payload())
        .map(|feedback| feedback.fixes.len())
        .sum();
    assert!(fed_back >= 3, "{fed_back} fixes fed back");
    let vio_poses = recorded
        .iter()
        .filter(|cl| cl.msgs.get_vio_output().payload().is_some())
        .count();
    assert_eq!(vio_poses, CYCLES as usize);

    // Two recordings of the same graph are identical.
    assert_copperlists_eq(&read_copperlists(&record_b), &recorded, "second recording");

    // The re-run, with the VIO and map localization executed again from the
    // recorded inputs and feedback, reproduces the log.
    sim::resim(&map_dir, &recorded, &resim_a);
    assert_copperlists_eq(&read_copperlists(&resim_a), &recorded, "resim");
}
