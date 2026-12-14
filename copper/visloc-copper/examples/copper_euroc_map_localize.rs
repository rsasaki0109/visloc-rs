//! VIO corrected into a saved map, as a Copper graph on a EuRoC sequence:
//! EuRoC playback -> Basalt VIO -> map localization, writing the VIO and the
//! map-frame trajectories in TUM format.
//!
//! ```sh
//! # A map of MH_01, once (from the repository root):
//! cargo run --release --features basalt-lm-workspace-reuse \
//!     --example basalt_euroc_online_slam_demo -- --euroc-dir $D/MH_01_easy \
//!     --calibration configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
//!     --config configs/basalt/variants/official_euroc_ds/euroc_config.json \
//!     --out-dir runs/mh01_slam --save-map runs/mh01_map
//! # MH_02 localized in it:
//! cd copper/visloc-copper
//! cargo run --release --example copper_euroc_map_localize -- \
//!     --dataset $D/MH_02_easy --map ../../runs/mh01_map --output mh02_map.txt
//! ```
//!
//! Options: `--vio-output <file>` (default `copper_vio_trajectory.txt`),
//! `--calibration <json>`, `--config <json>`, `--max-frames <n>`,
//! `--localize-every <n>` (5), `--initial-localize-every <n>` (1),
//! `--projection-radius-px <px>` (20), `--threaded` (VIO and localization on
//! their own threads; plays at `--rate`, default 20 Hz), `--rate <hz>`,
//! `--no-urgent-keyframes`, `--log <file.copper>`.
//!
//! `--map-prior` runs `examples/map_localize_feedback.ron` instead: the
//! localization's fixes go back into the VIO as pose priors
//! (`BasaltVioFusionTask`'s `map_prior`), through a feedback loop.
//! `--recover-after <n>` (with it) also lets the localization ask the VIO
//! to reset after `n` full fixes in a row are rejected.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use cu29::prelude::*;

/// Runs one Copper app over the sequence; each app lives in its own module.
macro_rules! run_app {
    ($app:ident, $args:expr, $frames:expr) => {{
        let args: &Args = $args;
        let frames: usize = $frames;
        let mut app = $app::builder()
            .with_config(graph_config(args)?)
            .with_log_path(&args.log, Some(256 * 1024 * 1024))?
            .build()?
            .start()?;
        let started = Instant::now();
        let period = args.rate_hz.map(|hz| Duration::from_secs_f64(1.0 / hz));
        for cycle in 0..frames {
            if let Some(period) = period {
                let due = started + period * cycle as u32;
                std::thread::sleep(due.saturating_duration_since(Instant::now()));
            }
            app.run_one_iteration()?;
        }
        let elapsed = started.elapsed().as_secs_f64();
        if args.threaded {
            for _ in 0..200 {
                std::thread::sleep(Duration::from_millis(10));
                app.run_one_iteration()?;
            }
        }
        drop(app.stop().map_err(|failure| failure.error)?);
        println!(
            "{frames} frames in {elapsed:.1} s ({:.1} fps); map trajectory: {}, VIO: {}",
            frames as f64 / elapsed,
            args.output.display(),
            args.vio_output.display()
        );
        Ok(())
    }};
}

// Each Copper app defines module-level items, so each gets a module.
mod plain {
    use super::*;

    #[copper_runtime(config = "examples/map_localize.ron")]
    struct CopperEurocMapLocalize {}

    pub(super) fn run(args: &Args, frames: usize) -> CuResult<()> {
        run_app!(CopperEurocMapLocalize, args, frames)
    }
}

mod feedback {
    use super::*;

    #[copper_runtime(config = "examples/map_localize_feedback.ron")]
    struct CopperEurocMapLocalizeFeedback {}

    pub(super) fn run(args: &Args, frames: usize) -> CuResult<()> {
        run_app!(CopperEurocMapLocalizeFeedback, args, frames)
    }
}

struct Args {
    dataset: PathBuf,
    map: PathBuf,
    output: PathBuf,
    vio_output: PathBuf,
    calibration: PathBuf,
    config: PathBuf,
    max_frames: Option<usize>,
    localize_every: u64,
    initial_localize_every: u64,
    projection_radius_px: f64,
    threaded: bool,
    rate_hz: Option<f64>,
    urgent_keyframes: bool,
    map_prior: bool,
    recover_after: u64,
    log: PathBuf,
}

const USAGE: &str =
    "usage: copper_euroc_map_localize --dataset <euroc seq dir> --map <saved map dir> \
    [--output map.txt] [--vio-output vio.txt] [--calibration json] [--config json] \
    [--max-frames n] [--localize-every n] [--initial-localize-every n] \
    [--projection-radius-px px] [--threaded] [--rate hz] [--no-urgent-keyframes] \
    [--map-prior [--recover-after n]] [--log file.copper]";

fn parse_args() -> Result<Args, String> {
    let configs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../configs/basalt/variants/official_euroc_ds");
    let mut args = Args {
        dataset: PathBuf::new(),
        map: PathBuf::new(),
        output: PathBuf::from("copper_map_trajectory.txt"),
        vio_output: PathBuf::from("copper_vio_trajectory.txt"),
        calibration: configs.join("euroc_ds_calib.json"),
        config: configs.join("euroc_config.json"),
        max_frames: None,
        localize_every: 5,
        initial_localize_every: 1,
        projection_radius_px: 20.0,
        threaded: false,
        rate_hz: None,
        urgent_keyframes: true,
        map_prior: false,
        recover_after: 0,
        log: PathBuf::from("copper_euroc_map_localize.copper"),
    };
    let (mut dataset, mut map) = (false, false);
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or(format!("{flag} needs a value"));
        let number = |text: String| text.parse::<f64>().map_err(|e| format!("{flag}: {e}"));
        match flag.as_str() {
            "--dataset" => {
                args.dataset = PathBuf::from(value()?);
                dataset = true;
            }
            "--map" => {
                args.map = PathBuf::from(value()?);
                map = true;
            }
            "--output" => args.output = PathBuf::from(value()?),
            "--vio-output" => args.vio_output = PathBuf::from(value()?),
            "--calibration" => args.calibration = PathBuf::from(value()?),
            "--config" => args.config = PathBuf::from(value()?),
            "--max-frames" => args.max_frames = Some(number(value()?)? as usize),
            "--localize-every" => args.localize_every = number(value()?)? as u64,
            "--initial-localize-every" => args.initial_localize_every = number(value()?)? as u64,
            "--projection-radius-px" => args.projection_radius_px = number(value()?)?,
            "--threaded" => args.threaded = true,
            "--rate" => args.rate_hz = Some(number(value()?)?),
            "--no-urgent-keyframes" => args.urgent_keyframes = false,
            "--map-prior" => args.map_prior = true,
            "--recover-after" => args.recover_after = number(value()?)? as u64,
            "--log" => args.log = PathBuf::from(value()?),
            "-h" | "--help" => return Err(USAGE.into()),
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    if !dataset || !map {
        return Err(USAGE.into());
    }
    if args.recover_after > 0 && !args.map_prior {
        return Err("--recover-after needs --map-prior".into());
    }
    if args.threaded && args.rate_hz.is_none() {
        args.rate_hz = Some(20.0);
    }
    Ok(args)
}

fn node<'g>(graph: &'g mut CuGraph, name: &str) -> CuResult<&'g mut Node> {
    let id = graph
        .get_node_id_by_name(name)
        .ok_or_else(|| CuError::from(format!("graph has no task {name}")))?;
    Ok(graph.get_node_mut(id).expect("id from the graph"))
}

fn graph_config(args: &Args) -> CuResult<CuConfig> {
    let path = if args.map_prior {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/examples/map_localize_feedback.ron"
        )
    } else {
        concat!(env!("CARGO_MANIFEST_DIR"), "/examples/map_localize.ron")
    };
    let mut config = read_configuration(path)?;
    let graph = config.get_graph_mut(None)?;
    let text = |path: &PathBuf| path.display().to_string();
    let euroc = node(graph, "euroc")?;
    euroc.set_param("dataset", text(&args.dataset));
    euroc.set_param("calibration", text(&args.calibration));
    euroc.set_param("config", text(&args.config));
    if let Some(max_frames) = args.max_frames {
        euroc.set_param("max_frames", max_frames as u64);
    }
    let vio = node(graph, "vio")?;
    vio.set_param("calibration", text(&args.calibration));
    vio.set_param("config", text(&args.config));
    vio.set_param("threaded", u8::from(args.threaded));
    vio.set_param("urgent_keyframes", u8::from(args.urgent_keyframes));
    if args.recover_after > 0 {
        vio.set_param("map_recover", 1u8);
    }
    let localize = node(graph, "localize")?;
    localize.set_param("map", text(&args.map));
    localize.set_param("localize_every", args.localize_every);
    localize.set_param("initial_localize_every", args.initial_localize_every);
    localize.set_param("projection_radius_px", args.projection_radius_px);
    localize.set_param("threaded", u8::from(args.threaded));
    if args.recover_after > 0 {
        localize.set_param("recover_after", args.recover_after);
    }
    node(graph, "vio_trajectory")?.set_param("path", text(&args.vio_output));
    node(graph, "map_trajectory")?.set_param("path", text(&args.output));
    Ok(config)
}

fn main() {
    let args = parse_args().unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(2);
    });
    let frames =
        visloc_copper::tasks::EurocSource::open(&visloc_copper::tasks::EurocSourceConfig {
            dataset: Some(args.dataset.clone()),
            calibration: Some(args.calibration.clone()),
            config: Some(args.config.clone()),
            mono: false,
            max_frames: args.max_frames,
        })
        .map(|source| source.frame_count())
        .unwrap_or_else(|error| {
            eprintln!("{error}");
            std::process::exit(1);
        });
    let result = if args.map_prior {
        feedback::run(&args, frames)
    } else {
        plain::run(&args, frames)
    };
    if let Err(error) = result {
        eprintln!("copper_euroc_map_localize: {error}");
        std::process::exit(1);
    }
}
