//! Reads a COLMAP project written by COLMAP (`fixtures/make_colmap.py`).

use std::path::{Path, PathBuf};
use std::process::Command;

use visloc_doctor::{diagnose_photos, Finding, PhotoProject, Report, Severity};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/colmap")
}

fn finding<'a>(report: &'a Report, id: &str) -> &'a Finding {
    let found = report.findings.iter().find(|f| f.id == id);
    found.unwrap_or_else(|| panic!("no {id} in\n{report}"))
}

#[test]
fn each_photo_left_out_has_its_reason() {
    let report = diagnose_photos(&PhotoProject::open(&fixture()).unwrap());

    let model = finding(&report, "model-choice");
    assert_eq!(model.severity, Severity::Error);
    assert_eq!(
        model.evidence,
        "sparse/1 has 5 photos, sparse/0 has 3 photos"
    );

    // 60 matches, but the 3D points of the model begin at IMG_5's feature 53:
    // features 48 to 59 of IMG_6.
    let weak = finding(&report, "photos-weak-overlap");
    assert_eq!(weak.images, ["IMG_6.jpg"]);
    assert!(weak.evidence.contains("at most 12 features"), "{weak:?}");
    assert!(weak.fix.contains("between IMG_5.jpg and IMG_6.jpg"));

    let apart = finding(&report, "photos-not-compared");
    assert_eq!(apart.images, ["IMG_7.jpg", "IMG_8.jpg", "IMG_9.jpg"]);
    // 1 of 15 pairs.
    assert!(apart.evidence.contains("compared 6%"), "{apart:?}");
    assert!(apart.evidence.contains("are in sparse/0 instead"));

    let poor = finding(&report, "photos-few-features");
    assert_eq!(poor.images, ["IMG_10.jpg"]);

    assert_eq!(report.problems().len(), 4, "{report}");
}

#[test]
fn the_usual_paths_lead_to_the_project() {
    let root = fixture();
    let from_root = diagnose_photos(&PhotoProject::open(&root).unwrap());
    let from_file = diagnose_photos(&PhotoProject::open(&root.join("database.db")).unwrap());
    assert_eq!(from_root, from_file);
    // nerfstudio's layout: the project is in colmap/.
    let from_above = PhotoProject::open(root.parent().unwrap()).unwrap();
    assert_eq!(from_root, diagnose_photos(&from_above));
    // Only a model.
    let report = diagnose_photos(&PhotoProject::open(&root.join("sparse")).unwrap());
    assert_eq!(report.problems(), ["model-choice"]);
    assert_eq!(finding(&report, "database").severity, Severity::Skipped);

    let elsewhere = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    assert!(!PhotoProject::is_one(&elsewhere));
    assert!(PhotoProject::open(&elsewhere).is_err());
    assert!(!PhotoProject::is_one(
        &root.parent().unwrap().join("small.db3")
    ));
}

#[test]
fn the_other_models_are_seen_from_a_database_in_one_of_them() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("inside");
    for model in ["sparse/0", "sparse/1"] {
        std::fs::create_dir_all(root.join(model)).unwrap();
        for file in std::fs::read_dir(fixture().join(model)).unwrap() {
            let file = file.unwrap();
            std::fs::copy(file.path(), root.join(model).join(file.file_name())).unwrap();
        }
    }
    let first = root.join("sparse/0");
    std::fs::copy(fixture().join("database.db"), first.join("database.db")).unwrap();
    let expected = diagnose_photos(&PhotoProject::open(&fixture()).unwrap());
    for path in [
        &root,
        &root.join("sparse"),
        &first,
        &first.join("database.db"),
    ] {
        let report = diagnose_photos(&PhotoProject::open(path).unwrap());
        assert_eq!(report.problems(), expected.problems(), "{path:?}");
    }
}

#[test]
fn photos_alone_are_sent_to_colmap() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("photos-only");
    std::fs::create_dir_all(root.join("images")).unwrap();
    std::fs::write(root.join("images/IMG_1.jpg"), b"").unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_visloc"));
    let output = command.arg("doctor").arg(&root).output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    let error = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        error.contains("holds photos (1), but neither a COLMAP"),
        "{error}"
    );
}

#[test]
fn a_broken_database_is_an_error_not_a_diagnosis() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("broken");
    std::fs::create_dir_all(&dir).unwrap();
    let bytes = std::fs::read(fixture().join("database.db")).unwrap();
    let path = dir.join("database.db");

    std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
    let error = PhotoProject::open(&dir).unwrap_err().to_string();
    assert!(error.contains("database.db"), "{error}");
    std::fs::write(&path, b"not a database").unwrap();
    assert!(PhotoProject::open(&dir).is_err());

    // COLMAP was killed.
    std::fs::write(&path, &bytes).unwrap();
    let wal = dir.join("database.db-wal");
    std::fs::write(&wal, b"newer pages").unwrap();
    let report = diagnose_photos(&PhotoProject::open(&dir).unwrap());
    assert_eq!(report.problems(), ["database-unfinished"]);
    std::fs::remove_file(wal).unwrap();
}

#[test]
fn the_command_takes_a_project() {
    let run = |args: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_visloc"));
        command.arg("doctor").arg(fixture()).args(args);
        command.output().unwrap()
    };
    let output = run(&["--json"]);
    assert_eq!(output.status.code(), Some(1));
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let findings = json["findings"].as_array().unwrap();
    let weak = findings.iter().find(|f| f["id"] == "photos-weak-overlap");
    assert_eq!(weak.unwrap()["images"][0], "IMG_6.jpg");

    let output = run(&["--imu", "imu.yaml"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("--imu is for recordings"));
}
