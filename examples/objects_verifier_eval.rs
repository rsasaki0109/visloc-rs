//! Phase 2 of `docs/object_pipeline_plan.md`: does a small MLP over each
//! track's 3D features tell real objects from false ones better than a
//! threshold on the detector's score?
//!
//! ```text
//! cargo run --release --example objects_verifier_eval -- candidates.csv
//! ```
//!
//! `candidates.csv` is what `evaluate_kitti_objects.py --candidates` appends
//! for each drive: the columns of `objects_metric_offline`'s
//! `ground_objects.csv` (run with a low `--min-ground-score` so there are
//! false tracks to reject), the drive, and `real` (matched to a tracklet).
//!
//! Leave one drive out: for each drive, the verifier and the baseline are
//! trained on the others (the baseline's training is choosing its score
//! threshold, the MLP's the network and then its threshold, each for the
//! best F1), then both are scored on the drive left out. The counts are
//! summed over the drives.
//!
//! With `--obstacles --save DIR`, each drive's verifier, with its threshold,
//! goes to `DIR/held_<drive>.txt`, and one more trained on every drive to
//! `DIR/all.txt`, for `obstacles_offline --verifier`
//! (`visloc_objects::ObstacleVerifier`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;

use visloc_rs::objects::{
    size_prior, track_features, ObstacleFeatures, ObstacleVerifier, TrackSample, Verifier,
    VerifierParams,
};

/// One candidate track.
struct Candidate {
    drive: String,
    group: &'static str,
    real: bool,
    score_max: f64,
    features: Vec<f64>,
}

/// KITTI's class for a COCO class, as `evaluate_kitti_objects.py` scores it.
fn group(class: &str) -> Option<&'static str> {
    Some(match class {
        "car" => "car",
        "person" => "pedestrian",
        "bicycle" | "motorcycle" => "cyclist",
        "truck" | "bus" => "truck",
        _ => return None,
    })
}

/// The features of a row: what the detector said, how long and how far it
/// was seen, how its 2D boxes sit on the ground, and how its size compares
/// with its class's.
fn features(get: &dyn Fn(&str) -> Option<f64>, class_id: u32) -> Vec<f64> {
    let or = |k: &str, d: f64| get(k).filter(|v| v.is_finite()).unwrap_or(d);
    let prior = size_prior(class_id).map_or([1.0; 3], |p| p.size);
    let frames = or("frames", 1.0).max(1.0);
    let has_box = get("box_length").is_some_and(f64::is_finite);
    let ratio = |k: &str, p: f64| {
        if has_box {
            (or(k, p).max(0.05) / p).ln()
        } else {
            0.0
        }
    };
    let mut f = vec![
        or("score_mean", 0.0),
        or("score_max", 0.0),
        frames.ln(),
        or("seconds", 0.0),
        or("distance", 30.0).max(1.0).ln(),
        (or("height", prior[2]).max(0.05) / prior[2]).ln(),
        (or("width", prior[1]).max(0.05) / prior[1]).ln(),
        or("camera_height", 1.65),
        or("ground_shift", 0.0),
        or("speed", 0.0),
        or("speed_sigma", 0.0),
        if get("moving") == Some(1.0) { 1.0 } else { 0.0 },
        if get("plausible") == Some(1.0) {
            1.0
        } else {
            0.0
        },
        if has_box { 1.0 } else { 0.0 },
        ratio("box_length", prior[0]),
        ratio("box_width", prior[1]),
        ratio("box_height", prior[2]),
        (or("box_rms", 0.02) * 1000.0).min(50.0),
        or("box_ranges", 0.0) / frames,
        or("box_range_rms", 10.0).min(10.0),
    ];
    // The class, one-hot over the classes that stand on the ground.
    for c in [0, 1, 2, 3, 5, 7] {
        f.push(if class_id == c { 1.0 } else { 0.0 });
    }
    f
}

/// Candidates from `evaluate_kitti_obstacles.py --candidates`: boxes of
/// stereo points standing on the ground, with no detector behind them. Real
/// when they lie on a tracklet (`type`); the baseline thresholds their
/// number of points. The features are [`ObstacleFeatures`]'.
/// With `real_type`, only candidates of that type are real (e.g. `tree`
/// from `evaluate_kitti_landmarks.py`); otherwise any type is. With
/// `gradients`, the `hog_*` columns are features too. With `causal`, the
/// track features see only the track up to each candidate (online).
/// `crop_skip` names `crop_*` classes to leave out (e.g. `other`).
fn read_obstacles(
    path: &str,
    real_type: Option<&str>,
    gradients: bool,
    causal: bool,
    crop_skip: &[String],
) -> Result<(Vec<Candidate>, ObstacleFeatures), Box<dyn std::error::Error>> {
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().ok_or("empty file")?.split(',').collect();
    let col: HashMap<&str, usize> = header.iter().enumerate().map(|(i, h)| (*h, i)).collect();
    let layout = ObstacleFeatures::new(&header, gradients, crop_skip);
    let mut out = Vec::new();
    // Per candidate: (drive, track), and what the track features need.
    let mut tracked: Vec<((String, String), TrackSample)> = Vec::new();
    for line in lines {
        let cells: Vec<&str> = line.split(',').collect();
        if cells.len() != header.len() || cells[col["drive"]] == "drive" {
            continue;
        }
        let cell = |k: &str| col.get(k).map(|&i| cells[i]);
        let (features, sample) = layout.row(cell);
        let points = cell("points")
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.0)
            .max(1.0);
        out.push(Candidate {
            drive: cells[col["drive"]].to_string(),
            group: "obstacle",
            real: match real_type {
                Some(t) => cells[col["type"]] == t,
                None => !cells[col["type"]].is_empty(),
            },
            score_max: points.ln(),
            features,
        });
        if let Some(&i) = col.get("track_id") {
            tracked.push((
                (cells[col["drive"]].to_string(), cells[i].to_string()),
                sample,
            ));
        }
    }
    if layout.tracked() {
        let mut tracks: HashMap<&(String, String), Vec<&TrackSample>> = HashMap::new();
        for (key, sample) in &tracked {
            tracks.entry(key).or_default().push(sample);
        }
        for (candidate, (key, sample)) in out.iter_mut().zip(&tracked) {
            let track = &tracks[key];
            candidate.features.extend(if causal {
                // Online: only what the track has seen up to this frame.
                let seen: Vec<&TrackSample> = track
                    .iter()
                    .filter(|s| s.time <= sample.time)
                    .copied()
                    .collect();
                track_features(&seen)
            } else {
                track_features(track)
            });
        }
    }
    Ok((out, layout))
}

fn read(path: &str) -> Result<Vec<Candidate>, Box<dyn std::error::Error>> {
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().ok_or("empty file")?.split(',').collect();
    let col: HashMap<&str, usize> = header.iter().enumerate().map(|(i, h)| (*h, i)).collect();
    let mut out = Vec::new();
    for line in lines {
        let cells: Vec<&str> = line.split(',').collect();
        if cells.len() != header.len() || cells[col["drive"]] == "drive" {
            continue;
        }
        let cell = |k: &str| col.get(k).map(|&i| cells[i]);
        let get = |k: &str| -> Option<f64> {
            match cell(k)? {
                "true" | "yes" => Some(1.0),
                "false" | "NO" | "-" => Some(0.0),
                v => v.parse().ok(),
            }
        };
        let Some(g) = cell("class").and_then(group) else {
            continue;
        };
        let class_id = get("class_id").unwrap_or(-1.0) as u32;
        out.push(Candidate {
            drive: cell("drive").unwrap_or("").to_string(),
            group: g,
            real: get("real") == Some(1.0),
            score_max: get("score_max").unwrap_or(0.0),
            features: features(&get, class_id),
        });
    }
    Ok(out)
}

/// The threshold on `value` with the best F1 over `items` (real or not).
fn best_threshold(items: &[(f64, bool)]) -> f64 {
    let mut values: Vec<f64> = items.iter().map(|(v, _)| *v).collect();
    values.sort_by(f64::total_cmp);
    values.dedup();
    let mut best = (f64::NEG_INFINITY, 0.5);
    for &t in &values {
        let c = Counts::of(items.iter().map(|&(v, r)| (v >= t, r)));
        if c.f1() > best.0 {
            best = (c.f1(), t);
        }
    }
    best.1
}

#[derive(Default, Clone, Copy)]
struct Counts {
    tp: usize,
    fp: usize,
    fn_: usize,
}

impl Counts {
    fn of(items: impl Iterator<Item = (bool, bool)>) -> Self {
        let mut c = Self::default();
        for (kept, real) in items {
            match (kept, real) {
                (true, true) => c.tp += 1,
                (true, false) => c.fp += 1,
                (false, true) => c.fn_ += 1,
                _ => {}
            }
        }
        c
    }

    fn add(&mut self, o: Self) {
        self.tp += o.tp;
        self.fp += o.fp;
        self.fn_ += o.fn_;
    }

    fn precision(&self) -> f64 {
        self.tp as f64 / (self.tp + self.fp).max(1) as f64
    }

    fn recall(&self) -> f64 {
        self.tp as f64 / (self.tp + self.fn_).max(1) as f64
    }

    fn f1(&self) -> f64 {
        2.0 * self.tp as f64 / (2 * self.tp + self.fp + self.fn_).max(1) as f64
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let usage =
        "usage: objects_verifier_eval [--hidden N] [--epochs N] [--weight-decay W] [--seed S] [--obstacles [--real-type T] [--gradients] [--causal] [--crop-skip C1,C2]] \
                 [--predictions OUT.csv] [--save DIR] CANDIDATES.csv...";
    let mut params = VerifierParams::default();
    let mut paths = Vec::new();
    let mut predictions: Option<String> = None;
    let mut save: Option<std::path::PathBuf> = None;
    let mut obstacles = false;
    let mut real_type: Option<String> = None;
    let mut gradients = false;
    let mut causal = false;
    let mut crop_skip: Vec<String> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut number = || -> Result<f64, String> {
            args.next()
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| format!("{arg} needs a number\n{usage}"))
        };
        match arg.as_str() {
            "--hidden" => params.hidden = number()? as usize,
            "--epochs" => params.epochs = number()? as usize,
            "--weight-decay" => params.weight_decay = number()?,
            "--seed" => params.seed = number()? as u64,
            "--obstacles" => obstacles = true,
            "--gradients" => gradients = true,
            "--causal" => causal = true,
            "--real-type" => real_type = Some(args.next().ok_or(usage)?),
            "--crop-skip" => {
                crop_skip = args
                    .next()
                    .ok_or(usage)?
                    .split(',')
                    .map(str::to_string)
                    .collect()
            }
            "--predictions" => predictions = Some(args.next().ok_or(usage)?),
            "--save" => save = Some(args.next().ok_or(usage)?.into()),
            _ => paths.push(arg),
        }
    }
    if paths.is_empty() {
        return Err(usage.into());
    }
    if save.is_some() && !obstacles {
        return Err(format!("--save needs --obstacles\n{usage}").into());
    }
    let mut all = Vec::new();
    let mut layout: Option<ObstacleFeatures> = None;
    for p in &paths {
        all.extend(if obstacles {
            let (candidates, features) =
                read_obstacles(p, real_type.as_deref(), gradients, causal, &crop_skip)?;
            if layout.as_ref().is_some_and(|l| *l != features) {
                return Err(format!("{p}: other columns than the first file's").into());
            }
            layout = Some(features);
            candidates
        } else {
            read(p)?
        });
    }
    // With --save, a verifier as obstacles_offline --verifier reads it.
    let write_verifier = |name: &str, verifier: &Verifier, threshold: f64| {
        let (Some(dir), Some(features)) = (&save, &layout) else {
            return Ok::<(), std::io::Error>(());
        };
        fs::create_dir_all(dir)?;
        let file = ObstacleVerifier {
            real_type: real_type.clone().unwrap_or_else(|| "any".to_string()),
            causal,
            threshold,
            features: features.clone(),
            verifier: verifier.clone(),
        };
        fs::write(dir.join(format!("{name}.txt")), file.to_text())
    };
    let drives: BTreeSet<String> = all.iter().map(|c| c.drive.clone()).collect();
    let real = all.iter().filter(|c| c.real).count();
    println!(
        "{} candidates on {} drives: {real} real, {} not",
        all.len(),
        drives.len(),
        all.len() - real
    );

    let mut base: BTreeMap<&str, Counts> = BTreeMap::new();
    let mut mlp: BTreeMap<&str, Counts> = BTreeMap::new();
    // Held-out verdicts, by the candidate's index in the input.
    let mut verdicts: Vec<Option<(f64, bool)>> = vec![None; all.len()];
    let index: HashMap<*const Candidate, usize> = all
        .iter()
        .enumerate()
        .map(|(i, c)| (c as *const Candidate, i))
        .collect();
    for held in &drives {
        let (train, test): (Vec<&Candidate>, Vec<&Candidate>) =
            all.iter().partition(|c| &c.drive != held);
        if test.is_empty() {
            continue;
        }
        let groups: BTreeSet<&str> = test.iter().map(|c| c.group).collect();
        // One network for all classes (the class is a feature), and a
        // threshold per class for both.
        let x: Vec<Vec<f64>> = train.iter().map(|c| c.features.clone()).collect();
        let y: Vec<bool> = train.iter().map(|c| c.real).collect();
        let verifier = Verifier::fit(&x, &y, &params);
        for g in groups {
            let tr: Vec<&&Candidate> = train.iter().filter(|c| c.group == g).collect();
            let te: Vec<&&Candidate> = test.iter().filter(|c| c.group == g).collect();
            let t = best_threshold(&tr.iter().map(|c| (c.score_max, c.real)).collect::<Vec<_>>());
            base.entry(g)
                .or_default()
                .add(Counts::of(te.iter().map(|c| (c.score_max >= t, c.real))));
            let counts = match &verifier {
                Some(v) => {
                    let t = best_threshold(
                        &tr.iter()
                            .map(|c| (v.predict(&c.features), c.real))
                            .collect::<Vec<_>>(),
                    );
                    for c in &te {
                        let p = v.predict(&c.features);
                        verdicts[index[&(**c as *const Candidate)]] = Some((p, p >= t));
                    }
                    write_verifier(&format!("held_{held}"), v, t)?;
                    Counts::of(te.iter().map(|c| (v.predict(&c.features) >= t, c.real)))
                }
                None => Counts::of(te.iter().map(|c| (true, c.real))),
            };
            mlp.entry(g).or_default().add(counts);
        }
    }

    println!("\nleave one drive out, summed over the drives\n");
    println!("| Class | Candidates | Real | Score threshold: P / R / F1 | Verifier: P / R / F1 |");
    println!("| --- | ---: | ---: | ---: | ---: |");
    let (mut tb, mut tm) = (Counts::default(), Counts::default());
    for (g, b) in &base {
        let m = mlp[g];
        let n = all.iter().filter(|c| c.group == *g).count();
        let r = all.iter().filter(|c| c.group == *g && c.real).count();
        println!(
            "| {g} | {n} | {r} | {:.0} % / {:.0} % / {:.2} | {:.0} % / {:.0} % / {:.2} |",
            100.0 * b.precision(),
            100.0 * b.recall(),
            b.f1(),
            100.0 * m.precision(),
            100.0 * m.recall(),
            m.f1()
        );
        tb.add(*b);
        tm.add(m);
    }
    println!(
        "| all | {} | {real} | {:.0} % / {:.0} % / {:.2} | {:.0} % / {:.0} % / {:.2} |",
        all.len(),
        100.0 * tb.precision(),
        100.0 * tb.recall(),
        tb.f1(),
        100.0 * tm.precision(),
        100.0 * tm.recall(),
        tm.f1()
    );
    if save.is_some() {
        // One more, trained on every drive, with its threshold from them.
        let x: Vec<Vec<f64>> = all.iter().map(|c| c.features.clone()).collect();
        let y: Vec<bool> = all.iter().map(|c| c.real).collect();
        if let Some(v) = Verifier::fit(&x, &y, &params) {
            let t = best_threshold(
                &all.iter()
                    .map(|c| (v.predict(&c.features), c.real))
                    .collect::<Vec<_>>(),
            );
            write_verifier("all", &v, t)?;
        }
    }
    if let Some(path) = predictions {
        let mut out = String::from("drive,real,probability,accepted\n");
        for (c, v) in all.iter().zip(&verdicts) {
            let (p, accepted) = v.unwrap_or((f64::NAN, false));
            out.push_str(&format!(
                "{},{},{p:.4},{}\n",
                c.drive,
                u8::from(c.real),
                u8::from(accepted)
            ));
        }
        fs::write(path, out)?;
    }
    Ok(())
}
