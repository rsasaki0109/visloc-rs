//! The `visloc` command.

use std::path::PathBuf;
use std::process::ExitCode;

use visloc_doctor::{
    diagnose, diagnose_photos, Calibration, MeasureOptions, PhotoError, PhotoProject, Recording,
    RecordingError, Report, Severity, TopicSelection,
};

const USAGE: &str = "\
visloc doctor: finds out why a camera + IMU recording does not work with SLAM,
or why COLMAP left photos out

Usage: visloc doctor RECORDING [options]
       visloc doctor COLMAP_PROJECT [--json]

RECORDING is one of
  - a rosbag2: its directory, or a .mcap or .db3 file. No ROS is needed.
  - a directory in the EuRoC layout: cam0/data.csv, cam0/data/, imu0/data.csv
    and so on, in it or in its mav0/ directory.
A second camera and the IMU are optional.

COLMAP_PROJECT is a database.db, or a directory with one and with sparse/, as
COLMAP, nerfstudio (colmap/) and the 3DGS code (distorted/) lay it out. COLMAP
is not needed.

Options for recordings, but for --json:
  --calib FILE    Kalibr's camchain-imucam.yaml
                  (default: the bag's camera_info topics, or the sensor.yaml
                  files in the recording)
  --imu FILE      Kalibr's imu.yaml, for the IMU noise
  --image-topic T an image topic of the bag; twice for stereo, cam0 first
  --imu-topic T   its IMU topic; twice for a gyroscope and an accelerometer
                  with topics of their own, in this order
                  (default: chosen by type and name)
  --chunks N      pieces of the recording to read images from (default 40)
  --json          print the findings as JSON
  -h, --help      print this help
  -V, --version   print the version

Exit status: 0 without errors (there may be warnings), 1 with errors in the
recording, calibration or project, 2 when they cannot be read.";

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(code) => code,
        Err(message) => {
            eprintln!("visloc: {message}");
            ExitCode::from(2)
        }
    }
}

fn run(args: Vec<String>) -> Result<ExitCode, String> {
    let has = |names: [&str; 2]| args.iter().any(|a| names.contains(&a.as_str()));
    if args.is_empty() || has(["-h", "--help"]) {
        println!("{USAGE}");
        return Ok(ExitCode::from(if args.is_empty() { 2 } else { 0 }));
    }
    if has(["-V", "--version"]) {
        println!("visloc {}", env!("CARGO_PKG_VERSION"));
        return Ok(ExitCode::SUCCESS);
    }
    if args[0] != "doctor" {
        return Err(format!("unknown command '{}'; see visloc --help", args[0]));
    }
    let (mut recording, mut calib, mut imu, mut json) = (None, None, None, false);
    let mut options = MeasureOptions::default();
    let mut topics = TopicSelection::default();
    let mut only_recordings = None;
    let mut rest = args.into_iter().skip(1);
    while let Some(arg) = rest.next() {
        if arg.starts_with("--") && arg != "--json" {
            only_recordings.get_or_insert(arg.clone());
        }
        let mut value = || rest.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--calib" => calib = Some(PathBuf::from(value()?)),
            "--imu" => imu = Some(PathBuf::from(value()?)),
            "--image-topic" => topics.images.push(value()?),
            "--imu-topic" => topics.imu.push(value()?),
            "--chunks" => {
                options.chunks = value()?
                    .parse()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or("--chunks needs a positive number")?;
            }
            "--json" => json = true,
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}")),
            _ if recording.is_none() => recording = Some(PathBuf::from(arg)),
            _ => return Err(format!("unexpected argument {arg}")),
        }
    }
    let path = recording.ok_or("no recording given; see visloc --help")?;
    if PhotoProject::is_one(&path) {
        if let Some(option) = only_recordings {
            return Err(format!(
                "{option} is for recordings, not for COLMAP projects"
            ));
        }
        let project = PhotoProject::open(&path).map_err(|e| e.to_string())?;
        return print(&diagnose_photos(&project), json);
    }
    let kalibr = calib.as_deref().map(Calibration::from_kalibr);
    let kalibr = kalibr.transpose().map_err(|e| e.to_string())?;
    if let Some(kalibr) = &kalibr {
        let names = kalibr.cameras.iter().filter_map(|c| c.topic.clone());
        topics.preferred_images = names.collect();
    }
    let recording = Recording::open_topics(&path, &topics).map_err(|e| {
        match (&e, PhotoProject::open(&path)) {
            (RecordingError::NotARecording(_), Err(photos @ PhotoError::OnlyPhotos { .. })) => {
                format!("{photos}. {e}")
            }
            _ => e.to_string(),
        }
    })?;
    let mut calibration = match kalibr {
        Some(kalibr) => Some(kalibr),
        None => Calibration::from_recording(&recording).map_err(|e| e.to_string())?,
    };
    if let Some(path) = &imu {
        let with = calibration.unwrap_or_default().with_kalibr_imu(path);
        calibration = Some(with.map_err(|e| e.to_string())?);
    }
    print(&diagnose(&recording, calibration.as_ref(), &options), json)
}

fn print(report: &Report, json: bool) -> Result<ExitCode, String> {
    if json {
        let text = serde_json::to_string_pretty(report).map_err(|e| e.to_string())?;
        println!("{text}");
    } else {
        println!("{report}");
    }
    Ok(if report.count(Severity::Error) > 0 {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    })
}
