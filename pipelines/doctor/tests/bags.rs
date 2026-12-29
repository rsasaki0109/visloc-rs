//! Reads bags written by other software (`fixtures/make_bags.py`).

use std::path::{Path, PathBuf};

use visloc_core::types::CameraModel;
use visloc_doctor::{Calibration, MeasureOptions, Observations, Recording, TopicSelection};

const START: i64 = 1_700_000_000_000_000_000;
const BAGS: [&str; 4] = [
    "small.db3",
    "small_none.mcap",
    "small_lz4.mcap",
    "small_zstd.mcap",
];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

#[test]
fn every_storage_gives_the_same_recording() {
    for name in BAGS {
        let recording = Recording::open(&fixture(name)).unwrap();
        assert!(!recording.truncated, "{name}");
        assert_eq!(recording.cameras.len(), 2, "{name}");
        let [left, right] = &recording.cameras[..] else {
            unreachable!()
        };
        assert_eq!(left.topic, "/left/image_raw");
        assert_eq!(right.topic, "/right/image_raw/compressed");
        for camera in [left, right] {
            let expected: Vec<i64> = (0..8)
                .map(|i| START + 20_000_000 + i * 33_000_000)
                .collect();
            assert_eq!(camera.timestamps, expected, "{name}");
        }
        assert_eq!(
            recording.imu_topics,
            ["/imu/gyro/sample", "/imu/accel/sample"]
        );
        assert_eq!(recording.accel_timestamps.len(), 60);
        // The first gyroscope sample has no accelerometer sample before it.
        assert_eq!(recording.imu.len(), 59);
        let sample = &recording.imu[9];
        assert_eq!(sample.timestamp, START + 50_000_000);
        assert!((sample.gyro.x - 0.1).abs() < 1e-12);
        // Halfway between samples 9 and 10.
        assert!((sample.accel.x - 0.95).abs() < 1e-12);

        let calibration = Calibration::from_recording(&recording).unwrap().unwrap();
        let camera = calibration.cameras[1].camera.as_ref().unwrap();
        assert_eq!((camera.width, camera.height), (64, 48));
        assert_eq!(camera.model, CameraModel::FullOpenCv);
        assert_eq!(camera.params[..6], [50.0, 51.0, 32.0, 24.0, 0.1, 0.01]);

        let seen = Observations::measure(&recording, &MeasureOptions::default());
        for camera in &seen.cameras {
            assert_eq!(camera.unreadable, 0, "{name}: {:?}", camera.first_error);
            assert_eq!(camera.size, Some((64, 48)));
            // x + 2y + i over the image, without the padding.
            for (i, brightness) in camera.brightness.iter().enumerate() {
                let mean = 31.5 + 47.0 + i as f64;
                assert!((brightness * 255.0 - mean).abs() < 1e-6, "{name}");
            }
        }
    }
}

#[test]
fn topics_can_be_chosen() {
    let open = |images: &[&str], imu: &[&str]| {
        let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect();
        Recording::open_topics(
            &fixture("small.db3"),
            &TopicSelection {
                images: names(images),
                imu: names(imu),
                ..Default::default()
            },
        )
    };
    let recording = open(&["/right/image_raw/compressed"], &["/imu/gyro/sample"]).unwrap();
    assert_eq!(recording.cameras.len(), 1);
    assert_eq!(recording.imu.len(), 60);
    let error = open(&["/nope"], &[]).unwrap_err().to_string();
    assert!(
        error.contains("/nope") && error.contains("/left/image_raw (Image, 8"),
        "{error}"
    );
}

#[test]
fn a_bag_cut_short_gives_what_is_left() {
    let directory = std::env::temp_dir().join(format!("visloc-doctor-bags-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    for name in BAGS {
        let whole = std::fs::read(fixture(name)).unwrap();
        // Never a panic, wherever it ends.
        for part in 0..40 {
            let path = directory.join(name);
            std::fs::write(&path, &whole[..whole.len() * part / 40]).unwrap();
            if let Ok(recording) = Recording::open(&path) {
                // Only MCAP's closing index may go missing unnoticed.
                let whole = recording.imu.len() == 59
                    && recording.cameras.iter().all(|c| c.timestamps.len() == 8);
                assert!(recording.truncated || whole, "{name} {part}/40");
                Observations::measure(&recording, &MeasureOptions::default());
            }
        }
        let path = directory.join(name);
        std::fs::write(&path, &whole[..whole.len() * 3 / 4]).unwrap();
        let recording = Recording::open(&path).unwrap();
        assert!(recording.imu.len() > 10, "{name}: {}", recording.imu.len());
    }
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn damaged_bags_do_not_panic() {
    let directory = std::env::temp_dir().join(format!("visloc-doctor-bad-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    for name in BAGS {
        let whole = std::fs::read(fixture(name)).unwrap();
        let path = directory.join(name);
        for round in 0..150usize {
            let mut bytes = whole.clone();
            for i in 0..8 {
                let at = (round * 7919 + i * 104_729 + round * i * 31) % bytes.len();
                bytes[at] = bytes[at].wrapping_add(((round * 37 + i) % 255 + 1) as u8);
            }
            std::fs::write(&path, bytes).unwrap();
            if let Ok(recording) = Recording::open(&path) {
                Observations::measure(&recording, &MeasureOptions::default());
            }
        }
    }
    std::fs::remove_dir_all(directory).unwrap();
}
