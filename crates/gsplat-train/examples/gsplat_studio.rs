//! Open a trained splat in a browser, clean it up and save it.
//!
//! ```text
//! cargo run --release -p visloc-gsplat-train --features studio --example gsplat_studio -- \
//!     --in scene.ply [--out-dir edits] [--port 8090] [--cameras sparse/0/images.txt] [--cpu]
//! cargo run --release -p visloc-gsplat-train --features studio --example gsplat_studio -- \
//!     --images <photo folder> --out-dir <work dir> [--steps 30000] [--max-size 1600] [--focal PX] [--port 8090]
//! ```
//!
//! then open `http://127.0.0.1:8090`. With `--images` the studio starts from
//! photos: the page shows the SfM's progress (`gsplat_photos`'s
//! reconstruction, written to `--out-dir` as `sparse/0`), then the splat as it
//! trains, with a "Finish now" button that ends training at the current step.
//! The trained splat is written to `<out-dir>/scene.ply` and opened for
//! editing on the same page, its orbit starting from the photos' poses. The page is the live view of
//! `gsplat_photos --viewer` (orbit, pan, zoom, step through cameras) with
//! an editing panel:
//!
//! - a crop box (centre, size, turn; keep inside or outside), drawn over the
//!   image as a wireframe;
//! - floater thresholds: minimum opacity, largest scale, largest aspect
//!   ratio, with the scene's histograms to place them;
//! - "show removed": what the pending edit would remove is drawn in red
//!   instead of hidden;
//! - Apply commits the pending edit, Undo takes the last one back, Save
//!   writes the edited scene as `.ply`, `.splat`, `.spz` or `.sog` into
//!   `--out-dir` (default: the input's folder). The page can only name a
//!   file there, nothing else.
//!
//! Input is any format `gsplat_edit` reads. The edits are those of
//! `visloc_gsplat_core::edit`, so a pipeline can repeat them with
//! `gsplat_edit`; the page lists each applied edit as `gsplat_edit` flags.
//!
//! Frames are rendered with the wgpu renderer (at the first photo's
//! intrinsics with `--images`). Without a GPU (or with `--cpu`, only with
//! `--in`) the CPU reference renderer draws the 200,000 most important
//! gaussians instead, slowly. The orbit starts from eight cameras around
//! the scene (the y axis down, as COLMAP), or from a COLMAP `images.txt`'s
//! poses with `--cameras`.

use std::path::{Path, PathBuf};
use std::time::Duration;

use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use serde_json::{json, Value};
use visloc_gsplat_core::camera::{CameraView, PinholeCamera};
use visloc_gsplat_core::edit::{self, FloaterFilter, Region};
use visloc_gsplat_core::gaussian::{Gaussian, Scene};
use visloc_gsplat_core::sh::SH_C0;
use visloc_gsplat_core::splat::importance_order;
use visloc_gsplat_core::Image;
use visloc_gsplat_render::packing::PackedScene;
use visloc_gsplat_render::{GpuContext, Renderer};
use visloc_gsplat_train::dataset::{load_view_rgb_mask, Dataset};
use visloc_gsplat_train::init::seed_scene;
use visloc_gsplat_train::live_view::{viewer_addr, LiveStatus, LiveView, LiveViewConfig};
use visloc_gsplat_train::metrics::psnr_masked;
use visloc_gsplat_train::photos::{build_photo_dataset, PhotoSfmConfig};
use visloc_gsplat_train::trainer::{TrainConfig, Trainer};

type Error = Box<dyn std::error::Error>;

const WIDTH: u32 = 960;
const HEIGHT: u32 = 600;
const BACKGROUND: [f32; 3] = [0.0, 0.0, 0.0];
/// Gaussians the CPU fallback draws at most.
const CPU_MAX: usize = 200_000;

fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

fn load(path: &Path) -> Result<Scene, Error> {
    use visloc_gsplat_core::{sog, splat, spz};
    Ok(match extension(path).as_str() {
        "ply" => visloc_gsplat_core::load_ply(path)?,
        "splat" => splat::load_splat(path)?,
        "spz" => spz::load_spz(path)?,
        "sog" => sog::load_sog(path)?,
        e => return Err(format!("{}: unknown extension {e:?}", path.display()).into()),
    })
}

fn save(scene: &Scene, path: &Path) -> Result<(), Error> {
    use visloc_gsplat_core::{sog, splat, spz};
    match extension(path).as_str() {
        "ply" => visloc_gsplat_core::save_ply(scene, path)?,
        "splat" => splat::save_splat(scene, path)?,
        "spz" => spz::save_spz(scene, path)?,
        "sog" => sog::save_sog(scene, path)?,
        e => return Err(format!("unknown extension {e:?}").into()),
    }
    Ok(())
}

/// World-to-camera pose looking from `eye` at `target`, image y along
/// `down` (COLMAP: x right, y down, z forward).
fn look_at(
    eye: Vector3<f32>,
    target: Vector3<f32>,
    down: Vector3<f32>,
) -> (Matrix3<f32>, Vector3<f32>) {
    let f = (target - eye).normalize();
    let mut right = f.cross(&-down);
    if right.norm() < 1e-6 {
        right = f.cross(&Vector3::x());
    }
    let right = right.normalize();
    let d = f.cross(&right);
    let r = Matrix3::from_rows(&[right.transpose(), d.transpose(), f.transpose()]);
    (r, -(r * eye))
}

fn camera() -> PinholeCamera {
    PinholeCamera::new(
        WIDTH,
        HEIGHT,
        0.75 * WIDTH as f32,
        0.75 * WIDTH as f32,
        WIDTH as f32 / 2.0,
        HEIGHT as f32 / 2.0,
    )
}

/// Eight cameras on a ring above the scene's 1-99 % bounds, looking in.
fn ring_cameras(scene: &Scene) -> Vec<(String, CameraView)> {
    let (lo, hi) = edit::stats(scene)
        .robust_bounds
        .unwrap_or((Vector3::repeat(-1.0), Vector3::repeat(1.0)));
    let c = (lo + hi) * 0.5;
    let r = ((hi - lo).norm() * 0.75).max(1e-3);
    (0..8)
        .map(|i| {
            let a = i as f32 * std::f32::consts::TAU / 8.0;
            let eye = c + Vector3::new(r * a.cos(), -0.35 * r, r * a.sin());
            let (rot, t) = look_at(eye, c, Vector3::y());
            (format!("ring {}", i + 1), CameraView::new(rot, t, camera()))
        })
        .collect()
}

/// Poses from a COLMAP `images.txt` (every other line after the comments).
fn colmap_cameras(path: &Path) -> Result<Vec<(String, CameraView)>, Error> {
    let text = std::fs::read_to_string(path)?;
    let lines: Vec<&str> = text.lines().filter(|l| !l.starts_with('#')).collect();
    let mut out = Vec::new();
    for line in lines.iter().step_by(2) {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 10 {
            continue;
        }
        let v: Vec<f32> = f[1..8]
            .iter()
            .map(|x| x.parse())
            .collect::<Result<_, _>>()?;
        let q = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(v[0], v[1], v[2], v[3]));
        out.push((
            f[9].to_string(),
            CameraView::new(
                q.to_rotation_matrix().into_inner(),
                Vector3::new(v[4], v[5], v[6]),
                camera(),
            ),
        ));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    if out.is_empty() {
        return Err(format!("{}: no poses", path.display()).into());
    }
    Ok(out)
}

fn vec3(v: &Value, key: &str) -> Result<Vector3<f32>, String> {
    let a = v[key]
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or(format!("{key}: 3 numbers"))?;
    let mut out = Vector3::zeros();
    for (i, x) in a.iter().enumerate() {
        out[i] = x
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or(format!("{key}: numbers"))? as f32;
    }
    Ok(out)
}

/// A number for a command line: at most 6 decimals, no trailing zeros,
/// no `-0`.
fn num(v: f32) -> String {
    let s = format!("{v:.6}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" {
        "0".into()
    } else {
        s.to_string()
    }
}

fn opt_f32(v: &Value, key: &str) -> Result<Option<f32>, String> {
    match &v[key] {
        Value::Null => Ok(None),
        x => x
            .as_f64()
            .filter(|x| x.is_finite())
            .map(|x| Some(x as f32))
            .ok_or(format!("{key}: a number or null")),
    }
}

/// One edit from the page, checked.
#[derive(Debug, Clone)]
enum Op {
    Region {
        region: Region,
        keep_inside: bool,
        json: Value,
    },
    Floaters {
        filter: FloaterFilter,
        json: Value,
    },
}

impl Op {
    fn parse(v: &Value) -> Result<Op, String> {
        match v["op"].as_str() {
            Some("crop_box") => {
                let center = vec3(v, "center")?;
                let half = vec3(v, "half")?;
                if half.iter().any(|h| *h < 0.0) {
                    return Err("half: not negative".into());
                }
                let deg = vec3(v, "rot_deg")?;
                let rotation = UnitQuaternion::from_euler_angles(
                    deg.x.to_radians(),
                    deg.y.to_radians(),
                    deg.z.to_radians(),
                );
                Ok(Op::Region {
                    region: Region::Box {
                        center,
                        half_extents: half,
                        rotation,
                    },
                    keep_inside: v["keep"].as_str() != Some("outside"),
                    json: v.clone(),
                })
            }
            Some("floaters") => Ok(Op::Floaters {
                filter: FloaterFilter {
                    min_opacity: opt_f32(v, "min_opacity")?,
                    max_scale: opt_f32(v, "max_scale")?,
                    max_aspect: opt_f32(v, "max_aspect")?,
                },
                json: v.clone(),
            }),
            other => Err(format!("unknown op {other:?}")),
        }
    }

    fn keeps(&self, g: &Gaussian) -> bool {
        match self {
            Op::Region {
                region,
                keep_inside,
                ..
            } => region.contains(&g.mean) == *keep_inside,
            Op::Floaters { filter, .. } => filter.keeps(g),
        }
    }

    fn json(&self) -> &Value {
        match self {
            Op::Region { json, .. } | Op::Floaters { json, .. } => json,
        }
    }

    /// The same edit as `gsplat_edit` flags.
    fn flags(&self) -> String {
        let f = |v: Vector3<f32>| format!("{},{},{}", num(v.x), num(v.y), num(v.z));
        match self {
            Op::Region {
                region:
                    Region::Box {
                        center,
                        half_extents,
                        ..
                    },
                keep_inside,
                json,
            } => {
                let mut s = format!(
                    "--{}-box {},{}",
                    if *keep_inside { "crop" } else { "cut" },
                    f(center - half_extents),
                    f(center + half_extents)
                );
                // The turn as the page gave it (the same extrinsic x, y, z
                // degrees gsplat_edit takes), not read back from the
                // quaternion.
                if let Ok(deg) = vec3(json, "rot_deg") {
                    if deg != Vector3::zeros() {
                        s += &format!(",{}", f(deg));
                    }
                }
                s
            }
            Op::Region { .. } => String::new(),
            Op::Floaters { filter, .. } => {
                let mut s = Vec::new();
                if let Some(x) = filter.min_opacity {
                    s.push(format!("--min-opacity {}", num(x)));
                }
                if let Some(x) = filter.max_scale {
                    s.push(format!("--max-scale {}", num(x)));
                }
                if let Some(x) = filter.max_aspect {
                    s.push(format!("--max-aspect {}", num(x)));
                }
                s.join(" ")
            }
        }
    }
}

/// The edited scene: the input, the applied edits, and the result.
struct Session {
    base: Scene,
    ops: Vec<Op>,
    current: Scene,
}

impl Session {
    fn recompute(&mut self) {
        let mut s = self.base.clone();
        for op in &self.ops {
            s.gaussians.retain(|g| op.keeps(g));
        }
        self.current = s;
    }

    /// The scene to draw with `pending` previewed: removed gaussians hidden,
    /// or drawn in flat red.
    fn preview(&self, pending: Option<&Op>, show_removed: bool) -> (Scene, usize) {
        let Some(op) = pending else {
            return (self.current.clone(), 0);
        };
        let mut kept = Vec::with_capacity(self.current.len());
        let mut removed = Vec::new();
        for g in &self.current.gaussians {
            if op.keeps(g) {
                kept.push(g.clone());
            } else {
                removed.push(g);
            }
        }
        let n_removed = removed.len();
        if show_removed {
            let red = [
                (1.0 - 0.5) / SH_C0,
                (0.1 - 0.5) / SH_C0,
                (0.1 - 0.5) / SH_C0,
            ];
            for g in removed {
                let mut r = g.clone();
                r.sh_dc = red;
                r.sh_rest.iter_mut().for_each(|v| *v = 0.0);
                kept.push(r);
            }
        }
        (Scene::new(kept, self.current.sh_degree), n_removed)
    }
}

enum Draw {
    Gpu(Box<Renderer>),
    Cpu(Scene),
}

impl Draw {
    /// `size`: the live view's camera (the renderer's fixed size).
    fn new(gpu: Option<GpuContext>, scene: &Scene, size: (u32, u32)) -> Result<Draw, Error> {
        match gpu {
            Some(ctx) => {
                let mut r =
                    Renderer::from_packed(ctx, PackedScene::from_scene(scene), size.0, size.1)?;
                r.set_near_plane(0.01);
                Ok(Draw::Gpu(Box::new(r)))
            }
            None => {
                let mut order = importance_order(scene, CPU_MAX);
                order.sort_unstable();
                Ok(Draw::Cpu(Scene::new(
                    order.iter().map(|&i| scene.gaussians[i].clone()).collect(),
                    scene.sh_degree,
                )))
            }
        }
    }

    /// Show another scene, reusing the GPU context.
    fn replace(self, scene: &Scene, size: (u32, u32)) -> Result<Draw, Error> {
        match self {
            Draw::Gpu(r) => {
                let ctx = r.ctx;
                Draw::new(Some(ctx), scene, size)
            }
            Draw::Cpu(_) => Draw::new(None, scene, size),
        }
    }

    fn render(&mut self, view: &CameraView) -> Image {
        match self {
            Draw::Gpu(r) if r.num_gaussians() > 0 => r.render(view, BACKGROUND),
            Draw::Cpu(s) if !s.is_empty() => visloc_gsplat_core::render(s, view, BACKGROUND),
            _ => Image {
                width: view.camera.width,
                height: view.camera.height,
                rgb: vec![BACKGROUND; (view.camera.width * view.camera.height) as usize],
            },
        }
    }
}

fn stats_json(scene: &Scene) -> Value {
    let s = edit::stats(scene);
    let v = |p: Vector3<f32>| json!([p.x, p.y, p.z]);
    json!({
        "count": s.count,
        "sh_degree": s.sh_degree,
        "bounds": s.bounds.map(|(a, b)| json!([v(a), v(b)])),
        "robust_bounds": s.robust_bounds.map(|(a, b)| json!([v(a), v(b)])),
        "opacity": { "lo": s.opacity.lo, "hi": s.opacity.hi, "counts": s.opacity.counts },
        "log10_max_scale": { "lo": s.log10_max_scale.lo, "hi": s.log10_max_scale.hi, "counts": s.log10_max_scale.counts },
        "opacity_percentiles": s.opacity_percentiles,
        "max_scale_percentiles": s.max_scale_percentiles,
    })
}

/// A file name the page may save to: letters, digits, `._-`, a known
/// extension, no path.
fn safe_name(name: &str) -> Option<&str> {
    let ok = !name.is_empty()
        && name.len() <= 128
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
    let ext = extension(Path::new(name));
    (ok && ["ply", "splat", "spz", "sog"].contains(&ext.as_str())).then_some(name)
}

/// A one-line progress message for the page's status bar.
fn short(m: &str) -> String {
    let line = m.lines().next().unwrap_or("").trim();
    match line.char_indices().nth(90) {
        Some((i, _)) => format!("{}...", &line[..i]),
        None => line.to_string(),
    }
}

/// Mean held-out PSNR of the trainer's renders.
/// The held-out views' images (and masks), read once.
type HeldOut = Vec<(Vec<[f32; 3]>, Option<Vec<bool>>)>;

/// Mean PSNR over the held-out views; `None` without any.
fn held_out_psnr(trainer: &mut Trainer, dataset: &Dataset, gt: &HeldOut) -> Option<f64> {
    if gt.is_empty() {
        return None;
    }
    let sum: f64 = dataset
        .eval
        .iter()
        .zip(gt)
        .map(|(v, (rgb, valid))| psnr_masked(&trainer.render(&v.camera).rgb, rgb, valid.as_deref()))
        .sum();
    Some(sum / gt.len() as f64)
}

/// Photos -> SfM -> training, shown on the live view as it goes. Ends early
/// when the page sends `finish`. Writes `<out_dir>/scene.ply`; returns the
/// trained scene and the dataset (for its cameras).
fn train_from_photos(
    lv: &mut LiveView,
    images: &Path,
    out_dir: &Path,
    sfm: &PhotoSfmConfig,
    steps: usize,
) -> Result<(Scene, Dataset), Error> {
    lv.set_stage("sfm");
    let t0 = std::time::Instant::now();
    let (dataset, points, report) = build_photo_dataset(images, out_dir, sfm, &mut |m: &str| {
        println!("{m}");
        lv.set_stage(&format!("sfm: {}", short(m)));
    })?;
    println!(
        "sfm done in {:.1}s: {}/{} registered, {} points",
        t0.elapsed().as_secs_f64(),
        report.registered,
        report.images,
        report.points
    );
    if dataset.train.is_empty() {
        return Err("SfM registered no photos".into());
    }
    // Commands sent while the SfM ran (nothing to act on yet).
    while let Some(cmd) = lv.take_command() {
        lv.reply(
            cmd.id,
            409,
            json!({ "error": "not trained yet" }).to_string(),
        );
    }

    let cfg = TrainConfig {
        steps,
        alpha_mask: sfm.mask_black.is_some()
            || sfm.max_angle.is_some()
            || sfm.mask_dir.is_some()
            || sfm.camera_mask.is_some(),
        ..TrainConfig::brush_preset()
    };
    let t_train = std::time::Instant::now();
    let mut trainer = Trainer::new(GpuContext::new()?, &dataset, &seed_scene(&points, 3), cfg)?;
    lv.set_cameras(dataset.train.iter().map(|v| (v.name.as_str(), &v.camera)));
    let held_out: HeldOut = dataset
        .eval
        .iter()
        .map(load_view_rgb_mask)
        .collect::<Result<_, _>>()?;
    let mut last_loss = None;
    let mut log_loss = 0.0f32;
    let mut done = 0;
    for step in 1..=steps {
        trainer.step()?;
        done = step;
        // The page's loss chart gets a point per 100 steps; the log a line
        // per 1000, the mean of its ten windows.
        if step % 100 == 0 {
            let loss = trainer.take_mean_loss();
            last_loss = Some(loss);
            log_loss += loss;
        }
        if step % 1000 == 0 {
            // The held-out PSNR for the page's chart: a render per held-out
            // view, every 1000 steps.
            let psnr = held_out_psnr(&mut trainer, &dataset, &held_out);
            if let Some(p) = psnr {
                lv.add_eval(step, p);
            }
            println!(
                "step {step:6}  l1 {:.4}  {}gaussians {}  ({:.0}s)",
                log_loss / 10.0,
                psnr.map_or(String::new(), |p| format!("held-out psnr {p:.2}  ")),
                trainer.num_gaussians(),
                t_train.elapsed().as_secs_f64()
            );
            log_loss = 0.0;
        }
        let mut finish = false;
        while let Some(cmd) = lv.take_command() {
            if cmd.name == "finish" {
                finish = true;
                lv.reply(cmd.id, 200, json!({ "step": step }).to_string());
            } else {
                lv.reply(
                    cmd.id,
                    409,
                    json!({ "error": "still training" }).to_string(),
                );
            }
        }
        if step % 50 == 0 || step == steps || finish {
            lv.set_status(LiveStatus {
                stage: "training".into(),
                step,
                total_steps: steps,
                loss: last_loss,
                gaussians: trainer.num_gaussians(),
                elapsed_s: t_train.elapsed().as_secs_f64(),
                editable: false,
            });
        }
        lv.poll(|v| trainer.render(v));
        if finish {
            println!("finished at step {step} from the page");
            break;
        }
    }
    lv.set_stage("saving the trained splat");
    let psnr = held_out_psnr(&mut trainer, &dataset, &held_out);
    if let Some(p) = psnr {
        lv.add_eval(done, p);
    }
    println!(
        "trained {done} steps in {:.1}s; held-out psnr {} over {} views",
        t_train.elapsed().as_secs_f64(),
        psnr.map_or("-".into(), |p| format!("{p:.2}")),
        dataset.eval.len()
    );
    let scene = trainer.scene();
    let ply = out_dir.join("scene.ply");
    visloc_gsplat_core::save_ply(&scene, &ply)?;
    println!("wrote {}", ply.display());
    Ok((scene, dataset))
}

fn main() -> Result<(), Error> {
    let mut args = std::env::args().skip(1);
    let mut input: Option<PathBuf> = None;
    let mut images: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut port = "8090".to_string();
    let mut cameras: Option<PathBuf> = None;
    let mut cpu = false;
    let mut steps = 30_000usize;
    let mut sfm = PhotoSfmConfig::default();
    while let Some(a) = args.next() {
        let mut next = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "-h" | "--help" => {
                for line in include_str!("gsplat_studio.rs").lines() {
                    let Some(doc) = line.strip_prefix("//!") else {
                        break;
                    };
                    println!("{}", doc.strip_prefix(' ').unwrap_or(doc));
                }
                return Ok(());
            }
            "--in" => input = Some(PathBuf::from(next()?)),
            "--images" => images = Some(PathBuf::from(next()?)),
            "--steps" => steps = next()?.parse()?,
            "--max-size" => sfm.max_size = next()?.parse()?,
            "--focal" => sfm.focal_px = Some(next()?.parse()?),
            "--out-dir" => out_dir = Some(PathBuf::from(next()?)),
            "--port" | "--viewer" => port = next()?,
            "--cameras" => cameras = Some(PathBuf::from(next()?)),
            "--cpu" => cpu = true,
            other => return Err(format!("unknown argument {other} (--help)").into()),
        }
    }
    let photos = match (&input, &images) {
        (Some(_), None) => false,
        (None, Some(_)) => true,
        _ => return Err("give --in <scene> or --images <photo folder> (--help)".into()),
    };
    if photos && (cpu || cameras.is_some()) {
        return Err("--cpu and --cameras go with --in, not --images".into());
    }
    if photos && steps == 0 {
        return Err("--steps must be at least 1".into());
    }
    let out_dir = match (&out_dir, &input) {
        (Some(d), _) => d.clone(),
        (None, Some(i)) => i.parent().map(Path::to_path_buf).unwrap_or_default(),
        (None, None) => return Err("--images needs --out-dir <work dir>".into()),
    };
    std::fs::create_dir_all(&out_dir)?;

    let mut lv = LiveView::start(
        &viewer_addr(&port),
        LiveViewConfig {
            // Editing renders a frame per request; training keeps the
            // default interval so the page costs it a bounded share.
            min_interval: if photos {
                LiveViewConfig::default().min_interval
            } else {
                Duration::ZERO
            },
            ..LiveViewConfig::default()
        },
    )?;
    lv.enable_commands();
    println!(
        "studio: http://{}  (saving into {})",
        lv.addr(),
        out_dir.display()
    );

    let (base, name, size, gpu) = if let Some(images) = &images {
        let (scene, dataset) = train_from_photos(&mut lv, images, &out_dir, &sfm, steps)?;
        // The live view keeps the photos' cameras; render at the first one's size.
        let cam = dataset.train[0].camera.camera;
        lv.set_cameras(dataset.train.iter().map(|v| (v.name.as_str(), &v.camera)));
        (
            scene,
            "scene.ply".to_string(),
            (cam.width, cam.height),
            Some(GpuContext::new()?),
        )
    } else {
        let input = input.as_ref().expect("checked above");
        let base = load(input)?;
        println!(
            "{}: {} gaussians, SH degree {}",
            input.display(),
            base.len(),
            base.sh_degree
        );
        let views = match &cameras {
            Some(p) => colmap_cameras(p)?,
            None => ring_cameras(&base),
        };
        lv.set_cameras(views.iter().map(|(n, v)| (n.as_str(), v)));
        let gpu = if cpu {
            None
        } else {
            match GpuContext::new() {
                Ok(ctx) => Some(ctx),
                Err(e) => {
                    println!(
                        "no GPU ({e}); drawing the {CPU_MAX} most important gaussians on the CPU"
                    );
                    None
                }
            }
        };
        let name = input
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        (base, name, (WIDTH, HEIGHT), gpu)
    };
    if let Some(ctx) = &gpu {
        println!("GPU: {}", ctx.adapter_info.name);
    }
    let mut session = Session {
        current: base.clone(),
        base,
        ops: Vec::new(),
    };
    let mut draw = Some(Draw::new(gpu, &session.current, size)?);
    let status = |s: &Session| LiveStatus {
        stage: format!("editing {name}"),
        gaussians: s.current.len(),
        editable: true,
        ..LiveStatus::default()
    };
    lv.set_status(status(&session));

    let state_json = |s: &Session, removed: usize| {
        json!({
            "count": s.current.len(),
            "input": s.base.len(),
            "removed_by_pending": removed,
            "ops": s.ops.iter().map(|o| json!({ "op": o.json(), "flags": o.flags() })).collect::<Vec<_>>(),
        })
    };
    loop {
        let mut busy = false;
        while let Some(cmd) = lv.take_command() {
            busy = true;
            let body: Value = serde_json::from_str(&cmd.body).unwrap_or(Value::Null);
            let result: Result<Value, String> = (|| match cmd.name.as_str() {
                "stats" => Ok(
                    json!({ "stats": stats_json(&session.current), "state": state_json(&session, 0) }),
                ),
                "edit" => {
                    let pending = match &body["pending"] {
                        Value::Null => None,
                        v => Some(Op::parse(v)?),
                    };
                    let mut changed = false;
                    if body["undo"].as_bool() == Some(true) && session.ops.pop().is_some() {
                        session.recompute();
                        changed = true;
                    }
                    let mut removed = 0;
                    if body["commit"].as_bool() == Some(true) {
                        if let Some(op) = pending {
                            session.current.gaussians.retain(|g| op.keeps(g));
                            session.ops.push(op);
                            changed = true;
                        }
                        let d = draw.take().expect("renderer");
                        draw = Some(
                            d.replace(&session.current, size)
                                .map_err(|e| e.to_string())?,
                        );
                    } else {
                        let (scene, n) = session.preview(
                            pending.as_ref(),
                            body["show_removed"].as_bool() == Some(true),
                        );
                        removed = n;
                        let d = draw.take().expect("renderer");
                        draw = Some(d.replace(&scene, size).map_err(|e| e.to_string())?);
                    }
                    lv.set_status(status(&session));
                    let mut out = json!({ "state": state_json(&session, removed) });
                    if changed {
                        out["stats"] = stats_json(&session.current);
                    }
                    Ok(out)
                }
                "save" => {
                    let name = body["name"]
                        .as_str()
                        .and_then(safe_name)
                        .ok_or("name: a file name ending in .ply, .splat, .spz or .sog")?;
                    if session.current.is_empty() {
                        return Err("nothing to save: every gaussian was removed".into());
                    }
                    let path = out_dir.join(name);
                    save(&session.current, &path).map_err(|e| e.to_string())?;
                    let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                    println!(
                        "saved {} gaussians to {} ({bytes} bytes)",
                        session.current.len(),
                        path.display()
                    );
                    Ok(
                        json!({ "path": path.display().to_string(), "bytes": bytes, "count": session.current.len() }),
                    )
                }
                other => Err(format!("unknown command {other}")),
            })();
            match result {
                Ok(v) => lv.reply(cmd.id, 200, v.to_string()),
                Err(e) => lv.reply(cmd.id, 400, json!({ "error": e }).to_string()),
            }
        }
        let d = draw.as_mut().expect("renderer");
        if lv.poll(|v| d.render(v)) {
            busy = true;
        }
        if !busy {
            std::thread::sleep(Duration::from_millis(3));
        }
    }
}
