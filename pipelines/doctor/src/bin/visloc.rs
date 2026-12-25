//! The `visloc` command.

use std::path::PathBuf;
use std::process::ExitCode;

use visloc_doctor::{diagnose, Calibration, MeasureOptions, Recording, Severity};

const USAGE: &str = "\
visloc doctor: finds out why a camera + IMU recording does not work with SLAM

Usage: visloc doctor RECORDING [options]

RECORDING is a directory in the EuRoC layout: cam0/data.csv, cam0/data/,
imu0/data.csv and so on, in it or in its mav0/ directory. cam1 and imu0 are
optional.

Options:
  --calib FILE    Kalibr's camchain-imucam.yaml
                  (default: the sensor.yaml files in the recording)
  --imu FILE      Kalibr's imu.yaml, for the IMU noise
  --chunks N      pieces of the recording to read images from (default 40)
  --json          print the findings as JSON
  -h, --help      print this help
  -V, --version   print the version

Exit status: 0 without errors (there may be warnings), 1 with errors in the
recording or calibration, 2 when they cannot be read.";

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
    let mut rest = args.into_iter().skip(1);
    while let Some(arg) = rest.next() {
        let mut value = || rest.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--calib" => calib = Some(PathBuf::from(value()?)),
            "--imu" => imu = Some(PathBuf::from(value()?)),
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
    let recording = Recording::open(&path).map_err(|e| e.to_string())?;
    let mut calibration = match &calib {
        Some(path) => Some(Calibration::from_kalibr(path).map_err(|e| e.to_string())?),
        None => Calibration::from_recording(&recording).map_err(|e| e.to_string())?,
    };
    if let Some(path) = &imu {
        let with = calibration.unwrap_or_default().with_kalibr_imu(path);
        calibration = Some(with.map_err(|e| e.to_string())?);
    }
    let report = diagnose(&recording, calibration.as_ref(), &options);
    if json {
        let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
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
