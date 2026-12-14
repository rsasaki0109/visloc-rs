//! Runs the Basalt stereo-inertial VIO with the online mapper (loop closure
//! and global BA) as a Copper graph on a EuRoC sequence, as
//! `basalt_euroc_online_slam_demo` does without Copper, and writes three
//! TUM trajectories: the VIO odometry (`--output`), the live map-frame
//! poses (`--map-output`), and, after the mapper's final global
//! optimization when the graph stops, the loop-closed trajectory
//! (`--final-output`, the counterpart of the demo's `trajectory_online.tum`).
//!
//! ```sh
//! cd copper/visloc-copper
//! cargo run --release --example copper_euroc_slam -- \
//!     --dataset /data/euroc/MH_01_easy --final-output mh01_slam.txt
//! ```
//!
//! Options: `--calibration <json>`, `--config <json>` (default: the
//! repository's `configs/basalt/variants/official_euroc_ds/` pair),
//! `--max-frames <n>`, `--threaded`, `--rate <hz>`, `--mapper-queue <n>`,
//! `--optimize-every-k <n>`, `--log <file.copper>` (the Copper log, default
//! `copper_euroc_slam.copper`) and `--no-urgent-keyframes`.
//!
//! The mapper always runs on its own thread and never stalls the VIO: when
//! its queue is full, mapper packets are dropped (and counted). Without
//! `--rate` the sequence plays as fast as the VIO runs, which can outpace
//! the mapper; `--rate 20` plays EuRoC at its camera rate.

use std::path::PathBuf;
use std::time::Instant;

use cu29::prelude::*;

#[copper_runtime(config = "examples/slam.ron")]
struct CopperEurocSlam {}

struct Args {
    dataset: PathBuf,
    output: PathBuf,
    map_output: PathBuf,
    final_output: PathBuf,
    mapper_queue: Option<u64>,
    optimize_every_k: Option<u64>,
    calibration: PathBuf,
    config: PathBuf,
    max_frames: Option<usize>,
    threaded: bool,
    rate_hz: Option<f64>,
    urgent_keyframes: bool,
    log: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let configs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../configs/basalt/variants/official_euroc_ds");
    let mut dataset = None;
    let mut output = PathBuf::from("copper_vio_trajectory.txt");
    let mut map_output = PathBuf::from("copper_map_poses.txt");
    let mut final_output = PathBuf::from("copper_slam_trajectory.txt");
    let mut mapper_queue = None;
    let mut optimize_every_k = None;
    let mut calibration = configs.join("euroc_ds_calib.json");
    let mut config = configs.join("euroc_config.json");
    let mut max_frames = None;
    let mut threaded = false;
    let mut rate_hz = None;
    let mut urgent_keyframes = true;
    let mut log = PathBuf::from("copper_euroc_slam.copper");
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--dataset" => dataset = Some(PathBuf::from(value()?)),
            "--output" => output = PathBuf::from(value()?),
            "--map-output" => map_output = PathBuf::from(value()?),
            "--final-output" => final_output = PathBuf::from(value()?),
            "--mapper-queue" => {
                mapper_queue = Some(
                    value()?
                        .parse()
                        .map_err(|e| format!("--mapper-queue: {e}"))?,
                )
            }
            "--optimize-every-k" => {
                optimize_every_k = Some(
                    value()?
                        .parse()
                        .map_err(|e| format!("--optimize-every-k: {e}"))?,
                )
            }
            "--calibration" => calibration = PathBuf::from(value()?),
            "--config" => config = PathBuf::from(value()?),
            "--max-frames" => {
                max_frames = Some(value()?.parse().map_err(|e| format!("--max-frames: {e}"))?)
            }
            "--threaded" => threaded = true,
            "--no-urgent-keyframes" => urgent_keyframes = false,
            "--rate" => rate_hz = Some(value()?.parse().map_err(|e| format!("--rate: {e}"))?),
            "--log" => log = PathBuf::from(value()?),
            "-h" | "--help" => {
                return Err("usage: copper_euroc_slam --dataset <euroc seq dir> \
                     [--output vio.txt] [--map-output map_poses.txt] \
                     [--final-output slam.txt] [--mapper-queue n] [--optimize-every-k n] \
                     [--calibration json] [--config json] \
                     [--max-frames n] [--threaded] [--rate hz] [--no-urgent-keyframes] \
                     [--log file.copper]"
                    .into())
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Args {
        dataset: dataset.ok_or("--dataset is required")?,
        output,
        map_output,
        final_output,
        mapper_queue,
        optimize_every_k,
        calibration,
        config,
        max_frames,
        threaded,
        rate_hz,
        urgent_keyframes,
        log,
    })
}

fn node<'g>(graph: &'g mut CuGraph, name: &str) -> CuResult<&'g mut Node> {
    let id = graph
        .get_node_id_by_name(name)
        .ok_or_else(|| CuError::from(format!("graph has no task {name}")))?;
    Ok(graph.get_node_mut(id).expect("id from the graph"))
}

/// The compiled-in graph with the command line's paths and options.
fn graph_config(args: &Args) -> CuResult<CuConfig> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/slam.ron");
    let mut config = read_configuration(path)?;
    let graph = config.get_graph_mut(None)?;
    let path_string = |path: &PathBuf| path.display().to_string();
    let euroc = node(graph, "euroc")?;
    euroc.set_param("dataset", path_string(&args.dataset));
    euroc.set_param("calibration", path_string(&args.calibration));
    euroc.set_param("config", path_string(&args.config));
    if let Some(max_frames) = args.max_frames {
        euroc.set_param("max_frames", max_frames as u64);
    }
    let slam = node(graph, "slam")?;
    slam.set_param("calibration", path_string(&args.calibration));
    slam.set_param("config", path_string(&args.config));
    slam.set_param("threaded", u8::from(args.threaded));
    slam.set_param("urgent_keyframes", u8::from(args.urgent_keyframes));
    slam.set_param("mapper_trajectory_out", path_string(&args.final_output));
    if let Some(queue) = args.mapper_queue {
        slam.set_param("mapper_queue", queue);
    }
    if let Some(k) = args.optimize_every_k {
        slam.set_param("mapper_optimize_every_k", k);
    }
    node(graph, "odometry")?.set_param("path", path_string(&args.output));
    node(graph, "map_poses")?.set_param("path", path_string(&args.map_output));
    Ok(config)
}

fn frame_count(args: &Args) -> Result<usize, String> {
    let source =
        visloc_copper::tasks::EurocSource::open(&visloc_copper::tasks::EurocSourceConfig {
            dataset: Some(args.dataset.clone()),
            calibration: Some(args.calibration.clone()),
            config: Some(args.config.clone()),
            mono: false,
            max_frames: args.max_frames,
        })?;
    Ok(source.frame_count())
}

fn main() {
    let args = parse_args().unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(2);
    });
    let frames = frame_count(&args).unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(1);
    });
    let run = || -> CuResult<()> {
        let mut app = CopperEurocSlam::builder()
            .with_config(graph_config(&args)?)
            .with_log_path(&args.log, Some(256 * 1024 * 1024))?
            .build()?
            .start()?;
        let started = Instant::now();
        // One camera frame per Copper cycle, paced to `--rate` if given.
        let period = args
            .rate_hz
            .map(|hz| std::time::Duration::from_secs_f64(1.0 / hz));
        for cycle in 0..frames {
            if let Some(period) = period {
                let due = started + period * cycle as u32;
                std::thread::sleep(due.saturating_duration_since(Instant::now()));
            }
            app.run_one_iteration()?;
        }
        let elapsed = started.elapsed().as_secs_f64();
        // In threaded mode the estimator may still be working on the last
        // frames; give it a few idle cycles to hand them over.
        if args.threaded {
            for _ in 0..200 {
                std::thread::sleep(std::time::Duration::from_millis(10));
                app.run_one_iteration()?;
            }
        }
        // Stopping runs the mapper's final global optimization.
        let stopping = Instant::now();
        drop(app.stop().map_err(|failure| failure.error)?);
        println!(
            "{frames} frames in {elapsed:.1} s ({:.1} fps), final optimization {:.1} s; \
             odometry: {}, map poses: {}, loop-closed: {}",
            frames as f64 / elapsed,
            stopping.elapsed().as_secs_f64(),
            args.output.display(),
            args.map_output.display(),
            args.final_output.display()
        );
        Ok(())
    };
    if let Err(error) = run() {
        eprintln!("copper_euroc_slam: {error}");
        std::process::exit(1);
    }
}
