//! Rolling-shutter vs global-shutter bundle adjustment on a georeferenced
//! model with ground control points.
//!
//! ```text
//! cargo run --release --example rolling_shutter -- \
//!     --sparse georef/ [--gcps gcps.txt --marks gcp_marks.txt] \
//!     [--camera-priors priors.txt --camera-prior-std H V] [--out DIR] \
//!     [--mode both|rs|gs] [--motion shared|per-image] [--refine-intrinsics] \
//!     [--displacement-sigma 2] [--rotation-sigma 0.1] \
//!     [--simulate-readout METRES --noise PX]
//! ```
//!
//! Inputs:
//! - a COLMAP text model with one camera, already in the GCPs' frame
//!   (`georeference`'s output);
//! - the GCP and mark files of `visloc_io::gcp`.
//!
//! The control points are held at their survey, as in `georeference`. The
//! check points are triangulated after the solve with the same model and
//! compared with their survey.
//!
//! Without GCPs, `--camera-priors` (`NAME X Y Z` per image, in the model's
//! frame, e.g. the GNSS) with σ `H` horizontal and `V` vertical fix the
//! gauge instead; no check points are scored then.
//!
//! `--mode both` (the default) runs both solvers from the same start and
//! prints one table:
//! - the global-shutter BA (motion held at zero);
//! - the rolling-shutter BA of `visloc_slam::rolling_shutter` (per image,
//!   the displacement and rotation during readout).
//!
//! `--motion shared` (the default) models each image's readout displacement
//! as `k` times its spacing to the neighbouring images in name order (half
//! the vector from the previous to the next image; at a strip end, the
//! shorter of the two). A single `k`, the readout time over the frame
//! interval, is estimated for the whole block. `--motion per-image` frees
//! the displacement and rotation of every image. That fits more but is
//! weakly determined: see the notes.
//!
//! `--simulate-readout D` is for testing a block flown with a global
//! shutter. It treats the model as the truth, gives every image a
//! displacement along its spacing vector (the one `--motion shared` uses),
//! scaled so that the median displacement is D metres: a constant readout
//! time and frame interval. It then regenerates every tie and GCP
//! observation at the time its row was read, with `--noise` px of Gaussian
//! noise (default 0.3).
//!
//! `--out` writes `motion_<mode>.csv` (per image: name, displacement XYZ,
//! rotation XYZ) and `report.md`.
//! See `docs/rolling_shutter.md`.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use nalgebra::{Point2, Point3, Quaternion, UnitQuaternion, Vector3};
use visloc_rs::io::colmap::parse_cameras_txt;
use visloc_rs::io::gcp::{mark_image_matches, read_gcp_marks, read_gcps, GcpKind};
use visloc_rs::slam::rolling_shutter::{
    adjust, triangulate, CenterPrior, RsConfig, RsImage, RsObservation,
};
use visloc_rs::types::Camera;
use visloc_rs::Pose;

type Error = Box<dyn std::error::Error>;
/// Camera, images, tie points and their observations.
type Model = (Camera, Vec<Image>, Vec<Point3<f64>>, Vec<RsObservation>);
/// A check point: id, survey position, marks `(image, pixel)`.
type CheckPoint = (String, Point3<f64>, Vec<(usize, Point2<f64>)>);

const USAGE: &str = "usage: rolling_shutter --sparse DIR [--gcps FILE --marks FILE] \
[--camera-priors FILE --camera-prior-std H V] [--out DIR] \
[--mode both|rs|gs] [--motion shared|per-image] [--refine-intrinsics] [--displacement-sigma M] [--rotation-sigma RAD] \
[--simulate-readout M [--noise PX]]";

struct Args {
    sparse: PathBuf,
    gcps: Option<PathBuf>,
    marks: Option<PathBuf>,
    camera_priors: Option<PathBuf>,
    prior_std: [f64; 2],
    out: Option<PathBuf>,
    modes: Vec<bool>,
    shared: bool,
    refine_intrinsics: bool,
    displacement_sigma: f64,
    rotation_sigma: f64,
    simulate: Option<f64>,
    noise: f64,
}

fn parse_args() -> Result<Args, Error> {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let (mut sparse, mut gcps, mut marks, mut out) = (None, None, None, None);
    let mut camera_priors = None;
    let mut prior_std = [1.0, 2.0];
    let mut modes = vec![false, true];
    let mut refine_intrinsics = false;
    let mut shared = true;
    let defaults = RsConfig::default();
    let (mut displacement_sigma, mut rotation_sigma) =
        (defaults.displacement_sigma, defaults.rotation_sigma);
    let mut simulate = None;
    let mut noise = 0.3;
    while !a.is_empty() {
        let flag = a.remove(0);
        let mut value = || -> Result<String, Error> {
            if a.is_empty() {
                Err(format!("{flag} needs a value\n{USAGE}").into())
            } else {
                Ok(a.remove(0))
            }
        };
        match flag.as_str() {
            "--sparse" => sparse = Some(PathBuf::from(value()?)),
            "--gcps" => gcps = Some(PathBuf::from(value()?)),
            "--marks" => marks = Some(PathBuf::from(value()?)),
            "--camera-priors" => camera_priors = Some(PathBuf::from(value()?)),
            "--camera-prior-std" => {
                prior_std = [value()?.parse()?, value()?.parse()?];
            }
            "--out" => out = Some(PathBuf::from(value()?)),
            "--mode" => {
                modes = match value()?.as_str() {
                    "both" => vec![false, true],
                    "rs" => vec![true],
                    "gs" => vec![false],
                    other => return Err(format!("unknown mode `{other}`").into()),
                }
            }
            "--motion" => {
                shared = match value()?.as_str() {
                    "shared" => true,
                    "per-image" => false,
                    other => return Err(format!("unknown motion model `{other}`").into()),
                }
            }
            "--refine-intrinsics" => refine_intrinsics = true,
            "--displacement-sigma" => displacement_sigma = value()?.parse()?,
            "--rotation-sigma" => rotation_sigma = value()?.parse()?,
            "--simulate-readout" => simulate = Some(value()?.parse()?),
            "--noise" => noise = value()?.parse()?,
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag `{other}`\n{USAGE}").into()),
        }
    }
    Ok(Args {
        sparse: sparse.ok_or_else(|| format!("--sparse is required\n{USAGE}"))?,
        gcps,
        marks,
        camera_priors,
        prior_std,
        out,
        modes,
        shared,
        refine_intrinsics,
        displacement_sigma,
        rotation_sigma,
        simulate,
        noise,
    })
}

struct Image {
    id: u64,
    name: String,
    pose: Pose,
    keypoints: Vec<Point2<f64>>,
}

fn read_model(args: &Args) -> Result<Model, Error> {
    let cameras = parse_cameras_txt(&std::fs::read_to_string(args.sparse.join("cameras.txt"))?)?;
    let [camera] = cameras.as_slice() else {
        return Err("the model must have exactly one camera".into());
    };
    let text = std::fs::read_to_string(args.sparse.join("images.txt"))?;
    let mut lines = text.lines().filter(|l| !l.trim_start().starts_with('#'));
    let mut images = Vec::new();
    while let Some(header) = lines.next() {
        if header.trim().is_empty() {
            continue;
        }
        let t: Vec<&str> = header.split_whitespace().collect();
        if t.len() < 10 {
            return Err(format!("images.txt: bad line `{header}`").into());
        }
        let f = |i: usize| -> Result<f64, Error> { Ok(t[i].parse::<f64>()?) };
        let q = UnitQuaternion::from_quaternion(Quaternion::new(f(1)?, f(2)?, f(3)?, f(4)?));
        let pose = Pose::from_world_to_camera(q, Vector3::new(f(5)?, f(6)?, f(7)?));
        let p: Vec<&str> = lines.next().unwrap_or("").split_whitespace().collect();
        let mut keypoints = Vec::with_capacity(p.len() / 3);
        for c in p.chunks(3) {
            if c.len() == 3 {
                keypoints.push(Point2::new(c[0].parse()?, c[1].parse()?));
            }
        }
        images.push(Image {
            id: t[0].parse()?,
            name: t[9..].join(" "),
            pose,
            keypoints,
        });
    }
    let index: HashMap<u64, usize> = images.iter().enumerate().map(|(i, r)| (r.id, i)).collect();
    let mut points = Vec::new();
    let mut obs = Vec::new();
    for line in std::fs::read_to_string(args.sparse.join("points3D.txt"))?.lines() {
        if line.trim_start().starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() < 8 {
            return Err(format!("points3D.txt: bad line `{line}`").into());
        }
        let point = points.len();
        points.push(Point3::new(t[1].parse()?, t[2].parse()?, t[3].parse()?));
        for c in t[8..].chunks(2) {
            if c.len() != 2 {
                continue;
            }
            let (Some(&image), Ok(k)) = (index.get(&c[0].parse::<u64>()?), c[1].parse::<usize>())
            else {
                continue;
            };
            if let Some(&xy) = images[image].keypoints.get(k) {
                obs.push(RsObservation { image, point, xy });
            }
        }
    }
    Ok((camera.clone(), images, points, obs))
}

/// Deterministic Gaussian noise (LCG + Box–Muller).
struct Noise(u64);

impl Noise {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn gauss(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// Where `point` appears in an image read out with `truth`'s motion: the
/// row and the readout time agree (fixed-point iteration).
fn observe(camera: &Camera, truth: &RsImage, point: &Point3<f64>) -> Option<Point2<f64>> {
    let h = f64::from(camera.height);
    let mut v = 0.5 * h;
    let mut px = None;
    for _ in 0..20 {
        let pc = truth.transform(point, (v - 0.5 * h) / h);
        if pc.z <= 0.0 {
            return None;
        }
        let q = camera.project(&pc)?;
        let done = (q.y - v).abs() < 1e-9;
        v = q.y;
        px = Some(q);
        if done {
            break;
        }
    }
    let q = px?;
    ((0.0..f64::from(camera.width)).contains(&q.x) && (0.0..h).contains(&q.y)).then_some(q)
}

struct Outcome {
    label: &'static str,
    check_xy: f64,
    check_z: f64,
    check_3d: f64,
    check_n: usize,
    rms_px: f64,
    iterations: usize,
    seconds: f64,
    mean_displacement: f64,
    mean_rotation_deg: f64,
    readout_scale: Option<f64>,
    images: Vec<RsImage>,
}

fn run() -> Result<(), Error> {
    let args = parse_args()?;
    let (camera0, images, model_points, mut tie_obs) = read_model(&args)?;
    let (survey, marks) = match (&args.gcps, &args.marks) {
        (Some(g), Some(m)) => (read_gcps(g)?, read_gcp_marks(m)?),
        (None, None) => (Vec::new(), Vec::new()),
        _ => return Err("--gcps and --marks go together".into()),
    };
    let priors: Option<Vec<Option<CenterPrior>>> = match &args.camera_priors {
        Some(path) => {
            let mut by_name = HashMap::new();
            for line in std::fs::read_to_string(path)?.lines() {
                let t: Vec<&str> = line.split_whitespace().collect();
                if line.starts_with('#') || t.len() < 4 {
                    continue;
                }
                let v: Vec<f64> = t[1..4]
                    .iter()
                    .map(|x| x.parse())
                    .collect::<Result<_, _>>()?;
                by_name.insert(t[0].to_string(), Point3::new(v[0], v[1], v[2]));
            }
            let [h, v] = args.prior_std;
            Some(
                images
                    .iter()
                    .map(|im| {
                        by_name.get(&im.name).map(|c| CenterPrior {
                            center: *c,
                            std_dev: Vector3::new(h, h, v),
                        })
                    })
                    .collect(),
            )
        }
        None => None,
    };
    let start: Vec<RsImage> = images.iter().map(|r| RsImage::from_pose(&r.pose)).collect();
    let mut order: Vec<usize> = (0..images.len()).collect();
    order.sort_by(|a, b| images[*a].name.cmp(&images[*b].name));
    // Spacing to the neighbours along the strip (shared readout model).
    let mut spacing = vec![Vector3::zeros(); images.len()];
    for (k, &i) in order.iter().enumerate() {
        let c = start[i].center;
        let a = (k > 0).then(|| c - start[order[k - 1]].center);
        let b = (k + 1 < order.len()).then(|| start[order[k + 1]].center - c);
        spacing[i] = match (a, b) {
            (Some(a), Some(b)) if a.dot(&b) > 0.7 * a.norm() * b.norm() => (a + b) / 2.0,
            (Some(a), Some(b)) => {
                if a.norm() < b.norm() {
                    a
                } else {
                    b
                }
            }
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => Vector3::zeros(),
        };
    }

    // GCPs: control points become fixed landmarks after the tie points.
    let mut points = model_points.clone();
    let mut fixed = BTreeSet::new();
    let mut checks: Vec<CheckPoint> = Vec::new();
    let mut gcp_obs = Vec::new();
    for g in &survey {
        let mut m: Vec<(usize, Point2<f64>)> = marks
            .iter()
            .filter(|k| k.gcp_id == g.id)
            .filter_map(|k| {
                images
                    .iter()
                    .position(|r| mark_image_matches(&k.image, &r.name))
                    .map(|i| (i, k.xy))
            })
            .collect();
        if m.len() < 2 {
            continue;
        }
        m.sort_by_key(|x| x.0);
        if g.kind == GcpKind::Control {
            let id = points.len();
            points.push(g.position);
            fixed.insert(id);
            gcp_obs.extend(m.into_iter().map(|(image, xy)| RsObservation {
                image,
                point: id,
                xy,
            }));
        } else {
            checks.push((g.id.clone(), g.position, m));
        }
    }

    // Optional simulation of a rolling-shutter readout on this geometry.
    if let Some(d) = args.simulate {
        // A constant readout time and frame interval: the displacement is
        // proportional to the spacing, scaled so that its median is D.
        let mut lengths: Vec<f64> = spacing
            .iter()
            .map(|u| u.norm())
            .filter(|l| *l > 0.0)
            .collect();
        lengths.sort_by(f64::total_cmp);
        let median = lengths.get(lengths.len() / 2).copied().unwrap_or(1.0);
        let mut truth = start.clone();
        for (im, u) in truth.iter_mut().zip(&spacing) {
            im.displacement = u * (d / median);
        }
        let mut noise = Noise(42);
        let mut resim = |o: &RsObservation, p: &Point3<f64>| {
            observe(&camera0, &truth[o.image], p).map(|q| RsObservation {
                xy: Point2::new(
                    q.x + args.noise * noise.gauss(),
                    q.y + args.noise * noise.gauss(),
                ),
                ..*o
            })
        };
        tie_obs = tie_obs
            .iter()
            .filter_map(|o| resim(o, &model_points[o.point]))
            .collect();
        gcp_obs = gcp_obs
            .iter()
            .filter_map(|o| resim(o, &points[o.point]))
            .collect();
        for (_, p, m) in &mut checks {
            *m = m
                .iter()
                .filter_map(|&(i, _)| {
                    resim(
                        &RsObservation {
                            image: i,
                            point: 0,
                            xy: Point2::origin(),
                        },
                        p,
                    )
                    .map(|o| (i, o.xy))
                })
                .collect();
        }
        eprintln!(
            "rolling_shutter: simulated a median readout displacement of {d} m along the flight, \
             noise {} px: {} tie and {} control observations",
            args.noise,
            tie_obs.len(),
            gcp_obs.len()
        );
    }
    let mut obs = tie_obs;
    obs.extend(gcp_obs.iter().copied());
    eprintln!(
        "rolling_shutter: {} images, {} points, {} observations; {} control points ({} marks), {} check points",
        images.len(),
        points.len(),
        obs.len(),
        fixed.len(),
        gcp_obs.len(),
        checks.len()
    );

    let mut outcomes = Vec::new();
    for &rolling in &args.modes {
        let mut camera = camera0.clone();
        let mut ims = start.clone();
        let mut pts = points.clone();
        let refine = if args.refine_intrinsics {
            let p = camera.params.len();
            (0..p).collect()
        } else {
            Vec::new()
        };
        let config = RsConfig {
            rolling_shutter: rolling,
            displacement_sigma: args.displacement_sigma,
            rotation_sigma: args.rotation_sigma,
            refine_intrinsics: refine,
            shared_directions: args.shared.then(|| spacing.clone()),
            ..RsConfig::default()
        };
        let t = Instant::now();
        let report = adjust(
            &mut camera,
            &mut ims,
            &mut pts,
            &obs,
            &fixed,
            priors.as_deref(),
            &config,
        )?;
        let seconds = t.elapsed().as_secs_f64();
        let (mut sxy, mut sz, mut n) = (0.0, 0.0, 0usize);
        for (_, p, m) in &checks {
            if let Some(x) = triangulate(&camera, &ims, m) {
                let e = x - p;
                sxy += e.x * e.x + e.y * e.y;
                sz += e.z * e.z;
                n += 1;
            }
        }
        let nn = n.max(1) as f64;
        let k = ims.len().max(1) as f64;
        outcomes.push(Outcome {
            label: match (rolling, args.shared) {
                (false, _) => "global shutter",
                (true, true) => "rolling shutter (shared k)",
                (true, false) => "rolling shutter (per image)",
            },
            check_xy: (sxy / nn).sqrt(),
            check_z: (sz / nn).sqrt(),
            check_3d: ((sxy + sz) / nn).sqrt(),
            check_n: n,
            rms_px: report.rms_px,
            iterations: report.iterations,
            seconds,
            mean_displacement: ims.iter().map(|i| i.displacement.norm()).sum::<f64>() / k,
            mean_rotation_deg: ims
                .iter()
                .map(|i| i.rotation_rate.norm().to_degrees())
                .sum::<f64>()
                / k,
            readout_scale: report.readout_scale,
            images: ims,
        });
    }

    let mut table = String::from(
        "| Model | Check points | Check RMSE XY (m) | Z (m) | 3D (m) | Reprojection RMS (px) | Mean \\|d\\| (m) | Mean \\|ω\\| (°) | Iterations | Time (s) |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    );
    for o in &outcomes {
        let _ = writeln!(
            table,
            "| {} | {} | {:.4} | {:.4} | {:.4} | {:.3} | {:.3} | {:.3} | {} | {:.1} |",
            o.label,
            o.check_n,
            o.check_xy,
            o.check_z,
            o.check_3d,
            o.rms_px,
            o.mean_displacement,
            o.mean_rotation_deg,
            o.iterations,
            o.seconds
        );
    }
    for o in &outcomes {
        if let Some(k) = o.readout_scale {
            let _ = writeln!(
                table,
                "\nShared readout: k = {k:.5} (readout time / frame interval)"
            );
        }
    }
    print!("{table}");
    if let Some(out) = &args.out {
        std::fs::create_dir_all(out)?;
        std::fs::write(out.join("report.md"), &table)?;
        for o in &outcomes {
            let mut csv = String::from("image,dx,dy,dz,wx,wy,wz\n");
            for (r, im) in images.iter().zip(&o.images) {
                let _ = writeln!(
                    csv,
                    "{},{:.5},{:.5},{:.5},{:.6},{:.6},{:.6}",
                    r.name,
                    im.displacement.x,
                    im.displacement.y,
                    im.displacement.z,
                    im.rotation_rate.x,
                    im.rotation_rate.y,
                    im.rotation_rate.z
                );
            }
            let tag = if o.label.starts_with("rolling") {
                "rs"
            } else {
                "gs"
            };
            std::fs::write(out.join(format!("motion_{tag}.csv")), csv)?;
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("rolling_shutter: {e}");
        std::process::exit(1);
    }
}
