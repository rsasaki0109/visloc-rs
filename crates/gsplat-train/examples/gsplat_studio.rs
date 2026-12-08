//! Open a trained splat in a browser, clean it up and save it.
//!
//! ```text
//! cargo run --release -p visloc-gsplat-train --features studio --example gsplat_studio -- \
//!     --in scene.ply [--out-dir edits] [--port 8090] [--cameras sparse/0/images.txt] [--cpu]
//! ```
//!
//! then open `http://127.0.0.1:8090`. The page is the live view of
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
//! Frames are rendered with the wgpu renderer. Without a GPU (or with
//! `--cpu`) the CPU reference renderer draws the 200,000 most important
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
use visloc_gsplat_train::live_view::{viewer_addr, LiveStatus, LiveView, LiveViewConfig};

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
    fn new(gpu: Option<GpuContext>, scene: &Scene) -> Result<Draw, Error> {
        match gpu {
            Some(ctx) => {
                let mut r =
                    Renderer::from_packed(ctx, PackedScene::from_scene(scene), WIDTH, HEIGHT)?;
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
    fn replace(self, scene: &Scene) -> Result<Draw, Error> {
        match self {
            Draw::Gpu(r) => {
                let ctx = r.ctx;
                Draw::new(Some(ctx), scene)
            }
            Draw::Cpu(_) => Draw::new(None, scene),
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

fn main() -> Result<(), Error> {
    let mut args = std::env::args().skip(1);
    let mut input: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut port = "8090".to_string();
    let mut cameras: Option<PathBuf> = None;
    let mut cpu = false;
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
            "--out-dir" => out_dir = Some(PathBuf::from(next()?)),
            "--port" | "--viewer" => port = next()?,
            "--cameras" => cameras = Some(PathBuf::from(next()?)),
            "--cpu" => cpu = true,
            other => return Err(format!("unknown argument {other} (--help)").into()),
        }
    }
    let input = input.ok_or("--in <scene> is required")?;
    let out_dir =
        out_dir.unwrap_or_else(|| input.parent().map(Path::to_path_buf).unwrap_or_default());
    std::fs::create_dir_all(&out_dir)?;
    let base = load(&input)?;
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

    let gpu = if cpu {
        None
    } else {
        match GpuContext::new() {
            Ok(ctx) => {
                println!("GPU: {}", ctx.adapter_info.name);
                Some(ctx)
            }
            Err(e) => {
                println!("no GPU ({e}); drawing the {CPU_MAX} most important gaussians on the CPU");
                None
            }
        }
    };
    let mut session = Session {
        current: base.clone(),
        base,
        ops: Vec::new(),
    };
    let mut draw = Some(Draw::new(gpu, &session.current)?);

    let mut lv = LiveView::start(
        &viewer_addr(&port),
        LiveViewConfig {
            min_interval: Duration::ZERO,
            ..LiveViewConfig::default()
        },
    )?;
    lv.set_cameras(views.iter().map(|(n, v)| (n.as_str(), v)));
    lv.enable_commands();
    let status = |s: &Session| LiveStatus {
        stage: format!(
            "editing {}",
            input
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        ),
        gaussians: s.current.len(),
        editable: true,
        ..LiveStatus::default()
    };
    lv.set_status(status(&session));
    println!(
        "studio: http://{}  (saving into {})",
        lv.addr(),
        out_dir.display()
    );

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
                        draw = Some(d.replace(&session.current).map_err(|e| e.to_string())?);
                    } else {
                        let (scene, n) = session.preview(
                            pending.as_ref(),
                            body["show_removed"].as_bool() == Some(true),
                        );
                        removed = n;
                        let d = draw.take().expect("renderer");
                        draw = Some(d.replace(&scene).map_err(|e| e.to_string())?);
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
