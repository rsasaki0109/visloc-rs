//! The whole graph, as a Copper app on a EuRoC sequence (what the ROS 2
//! launch file starts as nodes): EuRoC playback -> Basalt VIO -> map
//! localization in a saved map -> people detected by YOLOX and placed in the
//! map. Writes the map-frame trajectory (TUM) and the people placed (CSV with
//! `visloc_people_node --record`'s columns).
//!
//! ```sh
//! # A map of MH_01 as in `copper_euroc_map_localize`, a YOLOX model
//! # (`yolox_nano.onnx`), and ONNX Runtime (loaded at run time):
//! export ORT_DYLIB_PATH=/path/to/libonnxruntime.so
//! cd copper/visloc-copper
//! cargo run --release --features people --example copper_euroc_people -- \
//!     --dataset $D/MH_02_easy --map ../../runs/mh01_map \
//!     --model yolox_nano.onnx --output mh02_map.txt --people-output people.csv
//! ```
//!
//! Options: `--calibration <json>`, `--config <json>`, `--max-frames <n>`,
//! `--localize-every <n>` (5), `--input-size <px>` (416; 640 for YOLOX s and
//! up), `--detect-every <n>` (1), `--min-score <s>`, `--min-height <m>`
//! and `--max-height <m>` (1.0 and 2.3; 0: no bound), `--threaded` (VIO
//! and localization on their own threads too), `--inline-detection` (YOLOX
//! in the cycle instead of on its own thread), `--rate <hz>` (20 by default:
//! the detector and, with `--threaded`, the VIO and the localization keep up
//! with a camera's pace, not with the playback's), `--log <file.copper>`.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use cu29::prelude::*;

#[copper_runtime(config = "examples/map_localize_people.ron")]
struct CopperEurocPeople {}

struct Args {
    dataset: PathBuf,
    map: PathBuf,
    model: PathBuf,
    output: PathBuf,
    people_output: PathBuf,
    calibration: PathBuf,
    config: PathBuf,
    max_frames: Option<usize>,
    localize_every: u64,
    input_size: u64,
    detect_every: u64,
    min_score: Option<f64>,
    min_height_m: Option<f64>,
    max_height_m: Option<f64>,
    threaded: bool,
    inline_detection: bool,
    rate_hz: f64,
    log: PathBuf,
}

const USAGE: &str = "usage: copper_euroc_people --dataset <euroc seq dir> --map <saved map dir> \
    --model <yolox.onnx> [--output map.txt] [--people-output people.csv] [--calibration json] \
    [--config json] [--max-frames n] [--localize-every n] [--input-size px] [--detect-every n] \
    [--min-score s] [--min-height m] [--max-height m] [--threaded] [--inline-detection] [--rate hz] [--log file.copper]";

fn parse_args() -> Result<Args, String> {
    let configs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../configs/basalt/variants/official_euroc_ds");
    let mut args = Args {
        dataset: PathBuf::new(),
        map: PathBuf::new(),
        model: PathBuf::new(),
        output: PathBuf::from("copper_map_trajectory.txt"),
        people_output: PathBuf::from("copper_people.csv"),
        calibration: configs.join("euroc_ds_calib.json"),
        config: configs.join("euroc_config.json"),
        max_frames: None,
        localize_every: 5,
        input_size: 416,
        detect_every: 1,
        min_score: None,
        min_height_m: None,
        max_height_m: None,
        threaded: false,
        inline_detection: false,
        rate_hz: 20.0,
        log: PathBuf::from("copper_euroc_people.copper"),
    };
    let (mut dataset, mut map, mut model) = (false, false, false);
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
            "--model" => {
                args.model = PathBuf::from(value()?);
                model = true;
            }
            "--output" => args.output = PathBuf::from(value()?),
            "--people-output" => args.people_output = PathBuf::from(value()?),
            "--calibration" => args.calibration = PathBuf::from(value()?),
            "--config" => args.config = PathBuf::from(value()?),
            "--max-frames" => args.max_frames = Some(number(value()?)? as usize),
            "--localize-every" => args.localize_every = number(value()?)? as u64,
            "--input-size" => args.input_size = number(value()?)? as u64,
            "--detect-every" => args.detect_every = number(value()?)? as u64,
            "--min-score" => args.min_score = Some(number(value()?)?),
            "--min-height" => args.min_height_m = Some(number(value()?)?),
            "--max-height" => args.max_height_m = Some(number(value()?)?),
            "--threaded" => args.threaded = true,
            "--inline-detection" => args.inline_detection = true,
            "--rate" => args.rate_hz = number(value()?)?,
            "--log" => args.log = PathBuf::from(value()?),
            "-h" | "--help" => return Err(USAGE.into()),
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    if !dataset || !map || !model {
        return Err(USAGE.into());
    }
    if args.rate_hz <= 0.0 {
        return Err("--rate must be positive".into());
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
    let mut config = read_configuration(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/map_localize_people.ron"
    ))?;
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
    let localize = node(graph, "localize")?;
    localize.set_param("map", text(&args.map));
    localize.set_param("localize_every", args.localize_every);
    localize.set_param("threaded", u8::from(args.threaded));
    let people = node(graph, "people")?;
    people.set_param("model", text(&args.model));
    people.set_param("input_size", args.input_size);
    people.set_param("calibration", text(&args.calibration));
    people.set_param("map", text(&args.map));
    people.set_param("detect_every", args.detect_every);
    people.set_param("threaded", u8::from(!args.inline_detection));
    if let Some(min_score) = args.min_score {
        people.set_param("min_score", min_score);
    }
    if let Some(min_height_m) = args.min_height_m {
        people.set_param("min_height_m", min_height_m);
    }
    if let Some(max_height_m) = args.max_height_m {
        people.set_param("max_height_m", max_height_m);
    }
    node(graph, "map_trajectory")?.set_param("path", text(&args.output));
    node(graph, "people_csv")?.set_param("path", text(&args.people_output));
    Ok(config)
}

fn run(args: &Args, frames: usize) -> CuResult<()> {
    let mut app = CopperEurocPeople::builder()
        .with_config(graph_config(args)?)
        .with_log_path(&args.log, Some(256 * 1024 * 1024))?
        .build()?
        .start()?;
    let started = Instant::now();
    let period = Duration::from_secs_f64(1.0 / args.rate_hz);
    let mut cycles = Vec::with_capacity(frames);
    for cycle in 0..frames {
        let due = started + period * cycle as u32;
        std::thread::sleep(due.saturating_duration_since(Instant::now()));
        let cycle_started = Instant::now();
        app.run_one_iteration()?;
        cycles.push(cycle_started.elapsed().as_secs_f64() * 1e3);
    }
    let elapsed = started.elapsed().as_secs_f64();
    // Let the threads finish their last jobs; the source has no more frames.
    for _ in 0..200 {
        std::thread::sleep(Duration::from_millis(10));
        app.run_one_iteration()?;
    }
    drop(app.stop().map_err(|failure| failure.error)?);
    cycles.sort_by(f64::total_cmp);
    let at = |q: f64| cycles.get(((cycles.len() as f64 - 1.0) * q) as usize);
    let ms = |value: Option<&f64>| value.map_or(0.0, |v| *v);
    println!(
        "{frames} frames in {elapsed:.1} s ({:.1} fps); cycle median {:.1} ms, \
         p99 {:.1} ms, max {:.1} ms; map trajectory: {}, people: {}",
        frames as f64 / elapsed,
        ms(at(0.5)),
        ms(at(0.99)),
        ms(cycles.last()),
        args.output.display(),
        args.people_output.display()
    );
    Ok(())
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
    if let Err(error) = run(&args, frames) {
        eprintln!("copper_euroc_people: {error}");
        std::process::exit(1);
    }
}
