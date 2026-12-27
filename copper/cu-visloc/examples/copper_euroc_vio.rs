//! Runs the Basalt stereo-inertial VIO as a Copper graph on a EuRoC
//! sequence and writes the trajectory in TUM format.
//!
//! ```sh
//! cd copper/cu-visloc
//! cargo run --release --example copper_euroc_vio -- \
//!     --dataset /data/euroc/MH_01_easy --output mh01_copper.txt
//! ```
//!
//! Options: `--calibration <json>`, `--config <json>` (default: the
//! repository's `configs/basalt/variants/official_euroc_ds/` pair),
//! `--max-frames <n>`, `--threaded`, `--rate <hz>`, `--log <file.copper>`
//! (the Copper log, default `copper_euroc_vio.copper`), `--lossless` and
//! `--no-urgent-keyframes` (the plain Basalt config, as
//! `basalt_euroc_vio_demo` runs it, instead of the online demo's
//! urgent-keyframe defaults).
//!
//! Without `--rate` the sequence plays as fast as the estimator runs, one
//! frame per Copper cycle. `--threaded` runs the estimator on its own thread
//! as on a live robot: it skips to the newest frame when it falls behind, so
//! play the sequence at its camera rate (`--rate 20` for EuRoC; the default
//! with `--threaded`). `--lossless` estimates every frame instead: the
//! playback waits for the estimator.

use std::path::PathBuf;
use std::time::Instant;

use cu29::prelude::*;

#[copper_runtime(config = "examples/copperconfig.ron")]
struct CopperEurocVio {}

struct Args {
    dataset: PathBuf,
    output: PathBuf,
    calibration: PathBuf,
    config: PathBuf,
    max_frames: Option<usize>,
    threaded: bool,
    lossless: bool,
    rate_hz: Option<f64>,
    urgent_keyframes: bool,
    log: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let configs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../configs/basalt/variants/official_euroc_ds");
    let mut dataset = None;
    let mut output = PathBuf::from("copper_vio_trajectory.txt");
    let mut calibration = configs.join("euroc_ds_calib.json");
    let mut config = configs.join("euroc_config.json");
    let mut max_frames = None;
    let mut threaded = false;
    let mut lossless = false;
    let mut rate_hz = None;
    let mut urgent_keyframes = true;
    let mut log = PathBuf::from("copper_euroc_vio.copper");
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--dataset" => dataset = Some(PathBuf::from(value()?)),
            "--output" => output = PathBuf::from(value()?),
            "--calibration" => calibration = PathBuf::from(value()?),
            "--config" => config = PathBuf::from(value()?),
            "--max-frames" => {
                max_frames = Some(value()?.parse().map_err(|e| format!("--max-frames: {e}"))?)
            }
            "--threaded" => threaded = true,
            "--lossless" => lossless = true,
            "--no-urgent-keyframes" => urgent_keyframes = false,
            "--rate" => rate_hz = Some(value()?.parse().map_err(|e| format!("--rate: {e}"))?),
            "--log" => log = PathBuf::from(value()?),
            "-h" | "--help" => {
                return Err("usage: copper_euroc_vio --dataset <euroc seq dir> \
                     [--output traj.txt] [--calibration json] [--config json] \
                     [--max-frames n] [--threaded] [--lossless] [--rate hz] [--no-urgent-keyframes] \
                     [--log file.copper]"
                    .into())
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Args {
        dataset: dataset.ok_or("--dataset is required")?,
        output,
        calibration,
        config,
        max_frames,
        threaded,
        lossless,
        rate_hz: rate_hz.or(threaded.then_some(20.0)),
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
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/copperconfig.ron");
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
    let vio = node(graph, "vio")?;
    vio.set_param("calibration", path_string(&args.calibration));
    vio.set_param("config", path_string(&args.config));
    vio.set_param("threaded", u8::from(args.threaded));
    vio.set_param("lossless", u8::from(args.lossless));
    vio.set_param("urgent_keyframes", u8::from(args.urgent_keyframes));
    node(graph, "trajectory")?.set_param("path", path_string(&args.output));
    Ok(config)
}

fn frame_count(args: &Args) -> Result<usize, String> {
    let source = cu_visloc::tasks::EurocSource::open(&cu_visloc::tasks::EurocSourceConfig {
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
        let mut app = CopperEurocVio::builder()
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
        drop(app.stop().map_err(|failure| failure.error)?);
        println!(
            "{frames} frames in {elapsed:.1} s ({:.1} fps); trajectory: {}",
            frames as f64 / elapsed,
            args.output.display()
        );
        Ok(())
    };
    if let Err(error) = run() {
        eprintln!("copper_euroc_vio: {error}");
        std::process::exit(1);
    }
}
