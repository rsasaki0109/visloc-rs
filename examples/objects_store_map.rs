//! A walk through a store -> its shelves and products in 3D, over time.
//!
//! Rebuilds the store map (`visloc_objects::store_map`) as the video goes on,
//! each time from what was seen up to then, from the product boxes of its
//! frames (`scripts/store_map/detect_products.py`) and one of:
//!
//! - **a VIO run** (`--poses`, `--tracks`): the per-frame poses and feature
//!   tracks that `replay` (bindings/wasm) writes for a phone recording with
//!   its IMU. The VIO is causal and metric, and so is the map: every point is
//!   triangulated from the poses as they were when their frame came in.
//! - **a COLMAP text model** (`--model`) of a video without an IMU, from
//!   `photos_sfm` for instance. SfM looks at the whole video first, and has
//!   no scale: the map is scaled so that the cameras are `--camera-height`
//!   metres above the floor, taken at the lowest products.
//!
//! ```text
//! cargo run --release --features image-io --example objects_store_map -- \
//!     --poses traj.csv --tracks tracks.csv --camera 465.5,465.5,179.5,319.5 \
//!     --frames frames --boxes boxes.csv --box-scale 0.5 --out store_map.json \
//!     [--every 10] [--delay 10] [--min-views 2]
//! cargo run --release --features image-io --example objects_store_map -- \
//!     --model runs/store/sparse/0 --boxes boxes.csv --out store_map.json \
//!     [--box-scale 0.5] [--camera-height 1.45]
//! ```
//!
//! With a VIO run `--camera-height` only says how far below the phone's start
//! the floor is drawn. `--box-scale` takes the boxes' pixels to those of the
//! poses' camera.
//! `--every` is how often the detector looks: tracks it saw on a product stay
//! on it in between. `--delay` is how many frames later its boxes come in, so
//! that a recording gives the map that a live run would. `--min-views` is how
//! many detections make a product (3).
//! `scripts/store_map/render_store_map.py` turns the JSON into a video.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use nalgebra::{Isometry3, Point3, Quaternion, Translation3, UnitQuaternion, Vector3};
use serde_json::json;
use visloc_rs::io::colmap::read_colmap_text_model;
use visloc_rs::objects::{
    build_store_map, estimate_up, triangulate, BBox, BearingObservation, StoreMap, StoreMapParams,
    StorePoint, StoreView, TriangulationParams,
};

type Error = Box<dyn std::error::Error>;

enum Source {
    Model(PathBuf),
    Vio {
        poses: PathBuf,
        tracks: PathBuf,
        /// The video's frames, for their names; the poses are in their order.
        frames: PathBuf,
        /// fx, fy, cx, cy of the tracks' pixels.
        camera: [f64; 4],
    },
}

struct Args {
    source: Source,
    boxes: PathBuf,
    out: PathBuf,
    box_scale: f64,
    camera_height: f64,
    /// The detector looks at every so many frames,
    every: usize,
    /// and its boxes come in this many frames later.
    delay: usize,
    /// Detections that make a product.
    min_views: usize,
}

fn parse_args() -> Result<Args, Error> {
    let (mut model, mut boxes, mut out) = (None, None, None);
    let (mut poses, mut tracks, mut frames, mut camera) = (None, None, None, None);
    let (mut box_scale, mut camera_height, mut every) = (1.0, 1.45, 1usize);
    let (mut delay, mut min_views) = (0, 3);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let v = args.next().ok_or(format!("{a} needs a value"))?;
        match a.as_str() {
            "--model" => model = Some(PathBuf::from(v)),
            "--poses" => poses = Some(PathBuf::from(v)),
            "--tracks" => tracks = Some(PathBuf::from(v)),
            "--frames" => frames = Some(PathBuf::from(v)),
            "--camera" => {
                let k: Vec<f64> = v.split(',').map(str::parse).collect::<Result<_, _>>()?;
                camera = Some(<[f64; 4]>::try_from(k).map_err(|_| "--camera fx,fy,cx,cy")?);
            }
            "--boxes" => boxes = Some(PathBuf::from(v)),
            "--out" => out = Some(PathBuf::from(v)),
            "--box-scale" => box_scale = v.parse()?,
            "--camera-height" => camera_height = v.parse()?,
            "--every" => every = v.parse::<usize>()?.max(1),
            "--delay" => delay = v.parse()?,
            "--min-views" => min_views = v.parse()?,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let source = match (model, poses, tracks, frames, camera) {
        (Some(model), None, None, None, None) => Source::Model(model),
        (None, Some(poses), Some(tracks), Some(frames), Some(camera)) => Source::Vio {
            poses,
            tracks,
            frames,
            camera,
        },
        _ => return Err("give --model, or --poses --tracks --frames --camera".into()),
    };
    Ok(Args {
        source,
        boxes: boxes.ok_or("--boxes is required")?,
        out: out.ok_or("--out is required")?,
        box_scale,
        camera_height,
        every,
        delay,
        min_views,
    })
}

/// Image names by id, from `images.txt` (every other line lists keypoints).
fn image_names(text: &str) -> BTreeMap<u64, String> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .step_by(2)
        .filter_map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            Some((f.first()?.parse().ok()?, (*f.get(9)?).to_string()))
        })
        .collect()
}

fn read_boxes(path: &PathBuf, scale: f64) -> Result<HashMap<String, Vec<BBox>>, Error> {
    let mut boxes: HashMap<String, Vec<BBox>> = HashMap::new();
    for line in std::fs::read_to_string(path)?.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let [name, _score, x0, y0, x1, y1] = f[..] else {
            return Err(format!("bad box row: {line}").into());
        };
        let v = |s: &str| s.parse::<f64>().map(|v| v * scale);
        boxes
            .entry(name.to_string())
            .or_default()
            .push(BBox::new(v(x0)?, v(y0)?, v(x1)?, v(y1)?));
    }
    Ok(boxes)
}

struct Frame {
    name: String,
    view: StoreView,
    /// Points known, by the time of this frame, to lie on a product.
    points: Vec<StorePoint>,
}

fn on_product(products: &[BBox], x: f64, y: f64) -> bool {
    products
        .iter()
        .any(|b| x > b.x_min && x < b.x_max && y > b.y_min && y < b.y_max)
}

/// Frames of a VIO run. A track that lay on a product when the detector looked
/// stays on it in the frames between, so they need no detection. A track is triangulated once its rays diverge enough,
/// from its observations so far, and is not moved afterwards. The VIO's origin is
/// where the phone started; the floor is taken `camera_height` below it.
fn read_vio(
    poses: &Path,
    tracks: &Path,
    frames_dir: &Path,
    camera: [f64; 4],
    camera_height: f64,
    boxes: &HashMap<String, Vec<BBox>>,
    (every, delay): (usize, usize),
) -> Result<Vec<Frame>, Error> {
    let mut names: Vec<String> = std::fs::read_dir(frames_dir)?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| [".jpg", ".jpeg", ".png"].iter().any(|e| n.ends_with(e)))
        .collect();
    names.sort();
    let [fx, fy, cx, cy] = camera;
    let mut seen: BTreeMap<usize, Vec<(u64, f64, f64)>> = BTreeMap::new();
    for line in std::fs::read_to_string(tracks)?.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let [frame, _t, id, x, y] = f[..] else {
            return Err(format!("bad track row: {line}").into());
        };
        seen.entry(frame.parse()?)
            .or_default()
            .push((id.parse()?, x.parse()?, y.parse()?));
    }
    let text = std::fs::read_to_string(poses)?;
    let mut rows = text.lines();
    let header: Vec<&str> = rows.next().ok_or("empty poses")?.split(',').collect();
    let column = |name: &str| {
        header
            .iter()
            .position(|h| *h == name)
            .ok_or(format!("{} has no column {name}", poses.display()))
    };
    let columns = ["x", "y", "z", "qw", "qx", "qy", "qz"]
        .iter()
        .map(|n| column(n))
        .collect::<Result<Vec<_>, _>>()?;
    let status = column("status")?;
    let params = TriangulationParams {
        max_ray_error_rad: 0.4f64.to_radians(),
        ..Default::default()
    };
    let mut history: HashMap<u64, Vec<BearingObservation>> = HashMap::new();
    let mut placed = HashSet::new();
    let mut labelled = HashSet::new();
    let mut frames: Vec<Frame> = Vec::new();
    let mut rows_used = Vec::new();
    for (i, row) in rows.enumerate() {
        let f: Vec<&str> = row.split(',').collect();
        // Before the VIO has started there is no pose to use.
        if matches!(f[status], "wait" | "init") {
            continue;
        }
        let name = names.get(i).ok_or("more poses than frames")?.clone();
        let v = columns
            .iter()
            .map(|&c| f[c].parse::<f64>())
            .collect::<Result<Vec<_>, _>>()?;
        let camera_to_world = Isometry3::from_parts(
            Translation3::new(v[0], v[1], v[2] + camera_height),
            UnitQuaternion::from_quaternion(Quaternion::new(v[3], v[4], v[5], v[6])),
        );
        let products = boxes.get(&name).cloned().unwrap_or_default();
        rows_used.push(i);
        let index = frames.len();
        for &(id, x, y) in seen.get(&i).map_or(&[][..], Vec::as_slice) {
            if !placed.contains(&id) {
                history.entry(id).or_default().push(BearingObservation {
                    camera_to_world,
                    bearing: Vector3::new((x - cx) / fx, (y - cy) / fy, 1.0).normalize(),
                });
            }
        }
        // The tracks that may be placed now: those seen, and those of the
        // frame whose boxes have just come in.
        let mut candidates: Vec<u64> = seen
            .get(&i)
            .map_or(Vec::new(), |s| s.iter().map(|o| o.0).collect());
        if index >= delay && (index - delay).is_multiple_of(every) {
            let looked = index - delay;
            let found = frames.get(looked).map_or(&products, |f| &f.view.products);
            for &(id, x, y) in seen.get(&rows_used[looked]).map_or(&[][..], Vec::as_slice) {
                if on_product(found, x, y) {
                    labelled.insert(id);
                    candidates.push(id);
                }
            }
        }
        let mut points = Vec::new();
        for id in candidates {
            if placed.contains(&id) || !labelled.contains(&id) {
                continue;
            }
            let Some(position) = history.get(&id).and_then(|o| triangulate(o, &params)) else {
                continue;
            };
            let seen_from = history[&id][history[&id].len() - 1].camera_to_world;
            placed.insert(id);
            history.remove(&id);
            points.push(StorePoint {
                position,
                seen_from: Point3::from(seen_from.translation.vector),
            });
        }
        frames.push(Frame {
            name,
            view: StoreView {
                camera_to_world,
                focal: (fx, fy),
                principal_point: (cx, cy),
                products,
            },
            points,
        });
    }
    Ok(frames)
}

/// Frames of a COLMAP model, in time order (their names sort so), turned
/// upright and scaled by the cameras' height.
fn read_model(
    path: &Path,
    camera_height: f64,
    boxes: &HashMap<String, Vec<BBox>>,
) -> Result<Vec<Frame>, Error> {
    let names = image_names(&std::fs::read_to_string(path.join("images.txt"))?);
    let model = read_colmap_text_model(path)?;
    let mut order: Vec<(&String, u64)> = names.iter().map(|(id, n)| (n, *id)).collect();
    order.sort();
    let mut frames = Vec::new();
    let mut taken = HashSet::new();
    for (name, id) in order {
        let Some(keyframe) = model.keyframes.get(&id) else {
            continue;
        };
        let (Some(pose), Some(camera)) = (
            &keyframe.frame.pose,
            model.cameras.get(&keyframe.frame.camera_id),
        ) else {
            continue;
        };
        let (fx, fy, cx, cy) = camera.intrinsics().ok_or("camera without intrinsics")?;
        let c2w = pose.world_to_camera.inverse();
        let camera_to_world =
            Isometry3::from_parts(Translation3::from(c2w.translation), c2w.rotation);
        let products = boxes.get(name).cloned().unwrap_or_default();
        let mut points = Vec::new();
        for o in &keyframe.observations {
            let Some(l) = model.landmarks.get(&o.landmark_id) else {
                continue;
            };
            let p = camera_to_world.inverse_transform_point(&l.position);
            if p.z > 0.0
                && on_product(&products, fx * p.x / p.z + cx, fy * p.y / p.z + cy)
                && taken.insert(o.landmark_id)
            {
                points.push(StorePoint {
                    position: l.position,
                    seen_from: Point3::from(c2w.translation),
                });
            }
        }
        frames.push(Frame {
            name: name.clone(),
            view: StoreView {
                camera_to_world,
                focal: (fx, fy),
                principal_point: (cx, cy),
                products,
            },
            points,
        });
    }

    let positions: Vec<Point3<f64>> = frames
        .iter()
        .flat_map(|f| f.points.iter().map(|p| p.position))
        .collect();
    if positions.is_empty() {
        return Err("no landmark lies on a product box; check --box-scale".into());
    }
    let rotations: Vec<UnitQuaternion<f64>> = frames
        .iter()
        .map(|f| f.view.camera_to_world.rotation)
        .collect();
    let floor_and_height = |up: &Vector3<f64>| {
        let mut low: Vec<f64> = positions.iter().map(|p| p.coords.dot(up)).collect();
        low.sort_by(f64::total_cmp);
        let floor = low[low.len() / 100];
        let mut cameras: Vec<f64> = frames
            .iter()
            .map(|f| f.view.camera_to_world.translation.vector.dot(up))
            .collect();
        cameras.sort_by(f64::total_cmp);
        (floor, cameras[cameras.len() / 2] - floor)
    };
    let mean_up = rotations
        .iter()
        .map(|q| q * -Vector3::y())
        .sum::<Vector3<f64>>()
        .normalize();
    let unit = floor_and_height(&mean_up).1 / camera_height;
    let up = estimate_up(&positions, &rotations, 0.06 * unit).ok_or("no up direction")?;
    let (floor, height) = floor_and_height(&up);
    if height <= 0.0 {
        return Err("the cameras are below the products".into());
    }
    let scale = camera_height / height;
    println!("scale {scale:.3} m per unit, from a camera height of {camera_height} m");
    let to_z = UnitQuaternion::rotation_between(&up, &Vector3::z()).unwrap_or_else(|| {
        UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI)
    });
    let world = |p: &Vector3<f64>| (to_z * p - Vector3::z() * floor) * scale;
    for f in &mut frames {
        let pose = f.view.camera_to_world;
        f.view.camera_to_world = Isometry3::from_parts(
            Translation3::from(world(&pose.translation.vector)),
            to_z * pose.rotation,
        );
        for p in &mut f.points {
            p.position = world(&p.position.coords).into();
            p.seen_from = world(&p.seen_from.coords).into();
        }
    }
    Ok(frames)
}

fn main() -> Result<(), Error> {
    let args = parse_args()?;
    let boxes = read_boxes(&args.boxes, args.box_scale)?;
    let frames = match &args.source {
        Source::Model(path) => read_model(path, args.camera_height, &boxes)?,
        Source::Vio {
            poses,
            tracks,
            frames,
            camera,
        } => read_vio(
            poses,
            tracks,
            frames,
            *camera,
            args.camera_height,
            &boxes,
            (args.every, args.delay),
        )?,
    };
    if frames.is_empty() {
        return Err("no frame has a pose".into());
    }

    // The map is rebuilt when a frame's boxes come in, `delay` frames after it.
    let params = StoreMapParams {
        min_product_views: args.min_views,
        ..Default::default()
    };
    let (mut points, mut views) = (Vec::new(), Vec::new());
    let (mut out, mut times) = (Vec::new(), Vec::new());
    let mut map = StoreMap::default();
    for (i, f) in frames.iter().enumerate() {
        points.extend_from_slice(&f.points);
        if i < args.delay || !(i - args.delay).is_multiple_of(args.every) {
            continue;
        }
        let looked = &frames[i - args.delay];
        views.push(looked.view.clone());
        let started = Instant::now();
        map = build_store_map(&points, &views, &params);
        times.push(started.elapsed().as_secs_f64() * 1e3);
        out.push(frame_json(looked, &f.name, &map));
    }
    if times.is_empty() {
        return Err("no detection came in before the last frame".into());
    }
    println!(
        "{} frames, {} map updates, {} points on products; map: {} shelf faces, {} products",
        frames.len(),
        out.len(),
        points.len(),
        map.faces.len(),
        map.products.len()
    );
    for (i, face) in map.faces.iter().enumerate() {
        println!(
            "  face {i}: {:.2} m long, {:.2} to {:.2} m high, {} points, {} products",
            face.length(),
            face.v_range.0,
            face.v_range.1,
            face.points,
            map.products.iter().filter(|p| p.face == i).count()
        );
    }
    times.sort_by(f64::total_cmp);
    println!(
        "map update: median {:.1} ms, longest {:.1} ms",
        times[times.len() / 2],
        times[times.len() - 1]
    );
    let v = &frames[0].view;
    let doc = json!({
        "focal": [v.focal.0, v.focal.1],
        "principalPoint": [v.principal_point.0, v.principal_point.1],
        "boxScale": args.box_scale,
        "path": frames.iter().map(pose_json).collect::<Vec<_>>(),
        "frames": out,
    });
    std::fs::write(&args.out, serde_json::to_string(&doc)?)?;
    Ok(())
}

fn round(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}

fn xyz(v: &Vector3<f64>) -> [f64; 3] {
    [round(v.x), round(v.y), round(v.z)]
}

fn pose_json(f: &Frame) -> serde_json::Value {
    let pose = &f.view.camera_to_world;
    let q = pose.rotation.quaternion();
    json!({
        "name": f.name,
        "position": xyz(&pose.translation.vector),
        "rotation": [q.w, q.i, q.j, q.k],
    })
}

/// The map made with the boxes of `f`, which came in at the frame `ready`.
fn frame_json(f: &Frame, ready: &str, map: &StoreMap) -> serde_json::Value {
    let pose = pose_json(f);
    json!({
        "name": pose["name"],
        "position": pose["position"],
        "rotation": pose["rotation"],
        "ready": ready,
        "boxes": f.view.products.iter()
            .map(|b| [b.x_min, b.y_min, b.x_max, b.y_max].map(round)).collect::<Vec<_>>(),
        "faces": map.faces.iter().map(|s| json!({
            "origin": xyz(&s.origin.coords),
            "normal": xyz(&s.normal),
            "along": xyz(&s.along),
            "u": [round(s.u_range.0), round(s.u_range.1)],
            "v": [round(s.v_range.0), round(s.v_range.1)],
        })).collect::<Vec<_>>(),
        // face, u0, u1, v0, v1, views, best view (frame, box)
        "products": map.products.iter().map(|p| json!([
            p.face, round(p.u_range.0), round(p.u_range.1), round(p.v_range.0),
            round(p.v_range.1), p.views, p.best_view.0, p.best_view.1,
        ])).collect::<Vec<_>>(),
    })
}
