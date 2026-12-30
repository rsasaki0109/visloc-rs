//! visloc-rs's photo SfM in the browser: photos to camera poses and a sparse
//! point cloud with the pieces `gsplat_photos --cpu` runs, on data in memory:
//! VLFeat-compatible SIFT, ratio-tested mutual nearest-neighbour matching,
//! two-view geometric verification, and the COLMAP-port incremental mapper
//! ([`DatabaseCache::from_memory`], then `pipeline::run`).
//!
//! A page drives a `Session` from a Web Worker: `add_photo` per photo,
//! `plan_pairs` and `match_some` in steps (so it can report progress), then
//! `reconstruct`. With WebGPU (`init_gpu`), SIFT and matching run on the GPU
//! (`visloc-sift-gpu`, the ports `gsplat_photos` runs); verification and the
//! mapper stay on the CPU. The same functions build natively, where the tests
//! run them on a synthetic scene.

pub mod capture;
mod dense;
mod gps;
pub mod live;
mod splat;

#[cfg(target_arch = "wasm32")]
pub use dense::densify_gpu;
pub use dense::{densify, rasters, split_points, Dense, DenseOptions, Rasters};
pub use gps::{exif_fix, photo_pairs, position_priors};
#[cfg(target_arch = "wasm32")]
pub use splat::SplatRun;
pub use splat::{splat_input, SplatInput, SplatOptions};

use image::RgbImage;
use nalgebra::{Point2, Vector3};
use visloc_core::types::{Camera, CameraModel};
use visloc_gsplat_train::undistort::Undistort;
use visloc_slam::colmap_incremental::{
    pipeline, DatabaseCache, MemoryPair, PipelineOptions, SensorT,
};
use visloc_vision::features::sift::{
    extract_sift, GrayImage, SiftConfig, SiftKeypoint, SiftNormalization,
};
use visloc_vision::features::FeatureSet;
use visloc_vision::matching::{BruteForceMatcher, DescriptorMatch};
use visloc_vision::two_view::{
    ConfigurationType, TwoViewCorrespondence, TwoViewGeometryOptions, TwoViewGeometryVerifier,
};

/// One photo's features: keypoints and their SIFT descriptors (the VLFeat
/// bytes over 512, as `gsplat_photos` matches them), and each keypoint's
/// colour in the photo.
pub struct Photo {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub features: FeatureSet,
    pub colours: Vec<[u8; 3]>,
}

/// Decode a JPEG or PNG and shrink it so that its long side is at most
/// `max_size` pixels.
pub fn decode(bytes: &[u8], max_size: u32) -> Result<RgbImage, String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| e.to_string())?
        .to_rgb8();
    let (w, h) = img.dimensions();
    let long = w.max(h);
    if long <= max_size {
        return Ok(img);
    }
    let s = max_size as f64 / long as f64;
    let nw = ((w as f64 * s).round() as u32).max(1);
    let nh = ((h as f64 * s).round() as u32).max(1);
    Ok(image::imageops::resize(
        &img,
        nw,
        nh,
        image::imageops::FilterType::Triangle,
    ))
}

/// `gsplat_photos`' SIFT: VLFeat-compatible detector and descriptor, RootSIFT
/// normalisation, up to `max_keypoints`.
pub fn sift_config(max_keypoints: usize) -> SiftConfig {
    SiftConfig {
        max_keypoints,
        normalization: SiftNormalization::L1Root,
        descriptor_magnification: 3.0,
        max_orientations: 2,
        prefer_larger_scale: true,
        vlfeat_compatible_detector: true,
        vlfeat_compatible_descriptor: true,
        vlfeat_bilinear_orientations: true,
        ..SiftConfig::default()
    }
}

/// The photo in grey, in [0, 1] as the detector's thresholds assume.
pub fn gray(img: &RgbImage) -> Vec<f32> {
    img.pixels()
        .map(|p| (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0)
        .collect()
}

/// SIFT on a photo, on the CPU.
pub fn extract(name: &str, img: &RgbImage, cfg: &SiftConfig) -> Result<Photo, String> {
    let (w, h) = img.dimensions();
    let pixels = gray(img);
    let (kps, desc) = extract_sift(
        &GrayImage {
            width: w as usize,
            height: h as usize,
            pixels: &pixels,
        },
        cfg,
    )
    .map_err(|e| e.to_string())?;
    Ok(photo(name, img, &kps, &desc))
}

/// A photo from its SIFT keypoints and VLFeat byte descriptors (0..=255, as
/// both the CPU and the GPU extractor give them).
pub fn photo(name: &str, img: &RgbImage, kps: &[SiftKeypoint], desc: &[Vec<f32>]) -> Photo {
    let (w, h) = img.dimensions();
    let keypoints: Vec<Point2<f64>> = kps.iter().map(|k| Point2::new(k.x, k.y)).collect();
    let colours = keypoints
        .iter()
        .map(|p| {
            let x = (p.x.round().max(0.0) as u32).min(w - 1);
            let y = (p.y.round().max(0.0) as u32).min(h - 1);
            img.get_pixel(x, y).0
        })
        .collect();
    let descriptors = desc
        .iter()
        .map(|d| d.iter().map(|&v| (v as u8) as f32 / 512.0).collect())
        .collect();
    Photo {
        name: name.to_string(),
        width: w,
        height: h,
        features: FeatureSet {
            keypoints,
            descriptors,
        },
        colours,
    }
}

/// The image pairs to match: all of them up to `exhaustive_max` photos, else
/// each photo with the next `window` (photos in capture order).
pub fn candidate_pairs(n: usize, window: usize, exhaustive_max: usize) -> Vec<(usize, usize)> {
    let reach = if n <= exhaustive_max {
        n
    } else {
        window.max(1)
    };
    (0..n)
        .flat_map(|i| (i + 1..(i + 1 + reach).min(n)).map(move |j| (i, j)))
        .collect()
}

/// The image pairs to match in a video's frames (in time order): each frame
/// with the next `window`, and every pair of keyframes (every `stride`-th
/// frame), so that a path coming back past an earlier view is linked to it.
pub fn sequential_pairs(n: usize, window: usize, stride: usize) -> Vec<(usize, usize)> {
    let mut pairs = candidate_pairs(n, window, 0);
    if stride > 0 {
        let keys: Vec<usize> = (0..n).step_by(stride).collect();
        for (k, &i) in keys.iter().enumerate() {
            for &j in &keys[k + 1..] {
                if j - i > window.max(1) {
                    pairs.push((i, j));
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs
}

/// Match two photos (ratio 0.8, mutual) and keep the matches a two-view
/// geometry explains (`gsplat_photos`' `verify_pair`, 4 px), as point2D
/// index pairs; `None` below `min_matches`.
pub fn verify_pair(
    camera: &Camera,
    a: &FeatureSet,
    b: &FeatureSet,
    min_matches: usize,
) -> Option<Vec<(u32, u32)>> {
    let dm = BruteForceMatcher { ratio: Some(0.8) }
        .match_descriptors_cross_checked(&a.descriptors, &b.descriptors);
    verify_matches(camera, a, b, &dm, min_matches)
}

/// The matches `dm` (from `a` to `b`) that a two-view geometry explains
/// (`gsplat_photos`' `verify_pair`, 4 px), as point2D index pairs; `None`
/// below `min_matches`.
pub fn verify_matches(
    camera: &Camera,
    a: &FeatureSet,
    b: &FeatureSet,
    dm: &[DescriptorMatch],
    min_matches: usize,
) -> Option<Vec<(u32, u32)>> {
    if dm.len() < min_matches {
        return None;
    }
    let corrs: Vec<TwoViewCorrespondence> = dm
        .iter()
        .map(|m| TwoViewCorrespondence::new(a.keypoints[m.query_index], b.keypoints[m.train_index]))
        .collect();
    let report = TwoViewGeometryVerifier::new(TwoViewGeometryOptions::for_camera(camera, 4.0))
        .classify(&corrs, camera);
    let keep = matches!(
        report.config,
        ConfigurationType::Calibrated
            | ConfigurationType::Uncalibrated
            | ConfigurationType::Planar
            | ConfigurationType::Multiple
            | ConfigurationType::Panoramic
            | ConfigurationType::PlanarOrPanoramic
    );
    if !keep || report.inliers.len() < min_matches {
        return None;
    }
    Some(
        report
            .inliers
            .iter()
            .map(|&i| (dm[i].query_index as u32, dm[i].train_index as u32))
            .collect(),
    )
}

/// A registered photo: its camera centre and world-to-camera rotation (rows),
/// and the same pose as COLMAP writes it (`QW QX QY QZ`, `TX TY TZ`).
pub struct Placed {
    pub index: usize,
    pub centre: [f64; 3],
    pub rotation: [[f64; 3]; 3],
    pub quaternion: [f64; 4],
    pub translation: [f64; 3],
}

/// A triangulated point: its position, the mean colour of its keypoints, its
/// mean reprojection error (px) and its track as (photo, keypoint) indices.
pub struct Point {
    pub xyz: [f64; 3],
    pub colour: [u8; 3],
    pub error: f64,
    pub track: Vec<(usize, usize)>,
}

/// The largest model the mapper built.
pub struct Model {
    pub cameras: Vec<Placed>,
    pub points: Vec<Point>,
    /// The lens the mapper solved, at the photos' working size.
    pub lens: Camera,
    /// The pinhole intrinsics (fx, fy, cx, cy) of the photos undistorted
    /// ([`Undistort`] on `lens`), which the splat and the dense points use.
    pub intrinsics: (f64, f64, f64, f64),
}

/// The COLMAP-port mapper on the photos and their verified pairs, with
/// `gsplat_photos`' options (`run_colmap_port`): COLMAP's absolute-pose
/// thresholds for single cameras, the structure-less registration fallback,
/// and a converged final global bundle adjustment.
///
/// It runs twice, once with the lens's distortion and once without (the focal
/// length and the principal point alone), and the model that explains the
/// photos better is kept ([`explained`]). At the page's 2,000 keypoints
/// neither does alone: without distortion ETH3D's photos as the camera wrote
/// them score a mean AUC@1° of 1 (with it 34), and with it photos that have
/// none can end on an absurd lens (18, without 23; the better of the two 25).
///
/// `fixes[i]` is photo `i`'s GPS fix, if known. When they say enough
/// ([`position_priors`]) every global bundle adjustment holds the cameras to
/// them, and the model is in metres, east-north-up around their mean.
///
/// A lens too distorted to undistort the photos is not believed.
pub fn reconstruct(
    camera: &Camera,
    photos: &[Photo],
    pairs: &[MemoryPair],
    fixes: &[Option<visloc_mvs::Fix>],
) -> Result<Model, String> {
    let plain = solve(camera, photos, pairs, fixes, false);
    let bent =
        solve(camera, photos, pairs, fixes, true).and_then(|m| Undistort::new(&m.lens).map(|_| m));
    // 1 px at the page's 800 px photos.
    let limit = camera.width.max(camera.height) as f64 / 800.0;
    match (plain, bent) {
        // The distortion's parameters explain a little of any noise.
        (Ok(p), Ok(b)) if explained(&b, limit) > 1.03 * explained(&p, limit) => Ok(b),
        (Err(_), Ok(b)) => Ok(b),
        (plain, _) => plain,
    }
}

/// How much of the photos a model explains: over its observations, by how
/// much each falls short of `limit` pixels off, a point's at their mean. More
/// photos and points count for it, as well as closer ones.
fn explained(model: &Model, limit: f64) -> f64 {
    model
        .points
        .iter()
        .map(|p| p.track.len() as f64 * (limit - p.error))
        .sum()
}

/// [`reconstruct`] with the lens's distortion, or with the focal length and
/// the principal point alone.
fn solve(
    camera: &Camera,
    photos: &[Photo],
    pairs: &[MemoryPair],
    fixes: &[Option<visloc_mvs::Fix>],
    distortion: bool,
) -> Result<Model, String> {
    // Only photos in a verified pair (the correspondence graph has no node
    // for an isolated one), renumbered.
    let mut used = vec![false; photos.len()];
    for (i, j, _) in pairs {
        used[*i] = true;
        used[*j] = true;
    }
    let order: Vec<usize> = (0..photos.len()).filter(|&i| used[i]).collect();
    if order.len() < 2 {
        return Err("no two photos share enough verified matches".into());
    }
    let mut local = vec![usize::MAX; photos.len()];
    for (k, &i) in order.iter().enumerate() {
        local[i] = k;
    }
    let mut port_camera = camera.clone();
    port_camera.id = 1;
    let (fx, _, cx, cy) = camera
        .intrinsics()
        .ok_or("the photos' camera needs intrinsics")?;
    if distortion {
        port_camera.model = CameraModel::SimpleRadial;
        port_camera.params = vec![fx, cx, cy, 0.0];
    }
    let images = order
        .iter()
        .map(|&i| (photos[i].name.clone(), photos[i].features.keypoints.clone()))
        .collect();
    let local_pairs: Vec<MemoryPair> = pairs
        .iter()
        .map(|(i, j, m)| (local[*i], local[*j], m.clone()))
        .collect();
    let db =
        DatabaseCache::from_memory(port_camera, images, &local_pairs).map_err(|e| e.to_string())?;
    let (w, h) = (camera.width, camera.height);
    let mut options = PipelineOptions::default();
    for kv in [
        format!(
            "abs_pose_max_error={}",
            (12.0 * w.max(h) as f64 / 1600.0).clamp(4.0, 12.0)
        ),
        "abs_pose_min_num_inliers=30".into(),
        "structure_less_registration_fallback=1".into(),
        "structure_less_min_verified=10".into(),
        "ba_refine_focal_length=1".into(),
        format!("ba_refine_extra_params={}", u8::from(distortion)),
        format!("ba_final_refine_lens={}", u8::from(distortion)),
        format!("ba_refine_principal_point={}", u8::from(!distortion)),
        "ba_global_final_converge_min_frames=0".into(),
    ] {
        options
            .apply_override(&kv)
            .map_err(|e| format!("mapper option {kv}: {e}"))?;
    }
    let order_fixes: Vec<_> = order
        .iter()
        .map(|&i| fixes.get(i).copied().flatten())
        .collect();
    options.position_priors = position_priors(&order_fixes);
    let run = pipeline::run(&options, &db);
    let best = run
        .models
        .iter()
        .max_by_key(|m| m.reconstruction.num_reg_images())
        .ok_or("the mapper built no model")?;
    let rec = &best.reconstruction;
    let mut cameras = Vec::new();
    for (k, &i) in order.iter().enumerate() {
        let id = k as u64;
        if !rec.exists_image(id) || !rec.is_image_registered(id) {
            continue;
        }
        let image = rec.image(id);
        let frame = rec.frame(image.frame_id);
        let rig = rec.rig(frame.rig_id());
        let pose = frame.sensor_from_world(rig, SensorT::camera(image.camera_id));
        let r = pose.rotation.to_rotation_matrix();
        let c: Vector3<f64> = -(r.transpose() * pose.translation);
        let m = r.matrix();
        let q = pose.rotation.quaternion();
        let t = pose.translation;
        cameras.push(Placed {
            index: i,
            centre: [c.x, c.y, c.z],
            rotation: [
                [m[(0, 0)], m[(0, 1)], m[(0, 2)]],
                [m[(1, 0)], m[(1, 1)], m[(1, 2)]],
                [m[(2, 0)], m[(2, 1)], m[(2, 2)]],
            ],
            quaternion: [q.w, q.i, q.j, q.k],
            translation: [t.x, t.y, t.z],
        });
    }
    let points = rec
        .point3d_ids()
        .into_iter()
        .map(|id| {
            let p = rec.point3d(id);
            let track: Vec<(usize, usize)> = p
                .track
                .iter()
                .map(|t| (order[t.image_id as usize], t.point2d_idx))
                .collect();
            // the mean colour of the point's keypoints
            let mut sum = [0u32; 3];
            for &(i, k) in &track {
                for (s, v) in sum.iter_mut().zip(photos[i].colours[k]) {
                    *s += v as u32;
                }
            }
            let n = track.len().max(1) as u32;
            Point {
                xyz: [p.xyz.x, p.xyz.y, p.xyz.z],
                colour: [(sum[0] / n) as u8, (sum[1] / n) as u8, (sum[2] / n) as u8],
                error: if p.error.is_finite() && p.error >= 0.0 {
                    p.error
                } else {
                    0.0
                },
                track,
            }
        })
        .collect();
    let lens = rec.camera(1).clone();
    let intrinsics = match Undistort::new(&lens) {
        Ok(u) => u.camera().intrinsics(),
        Err(_) => lens.intrinsics(),
    }
    .ok_or("the solved camera has no intrinsics")?;
    Ok(Model {
        cameras,
        points,
        lens,
        intrinsics,
    })
}

/// The model as JSON for the page: `{intrinsics: [fx, fy, cx, cy], width,
/// height, cameras: [{index, name, file, centre, rotation}], points: [x, y,
/// z, ...], colours: [r, g, b, ...]}`; `file` is the photo's name in the
/// COLMAP export ([`colmap_name`]).
pub fn model_json(model: &Model, photos: &[Photo]) -> String {
    let (fx, fy, cx, cy) = model.intrinsics;
    let cameras: Vec<serde_json::Value> = model
        .cameras
        .iter()
        .map(|c| {
            serde_json::json!({
                "index": c.index,
                "name": photos[c.index].name,
                "file": colmap_name(&photos[c.index].name),
                "centre": c.centre,
                "rotation": c.rotation,
            })
        })
        .collect();
    let points: Vec<f32> = model
        .points
        .iter()
        .flat_map(|p| p.xyz.map(|v| v as f32))
        .collect();
    let colours: Vec<u8> = model.points.iter().flat_map(|p| p.colour).collect();
    serde_json::json!({
        "intrinsics": [fx, fy, cx, cy],
        "width": photos.first().map_or(0, |p| p.width),
        "height": photos.first().map_or(0, |p| p.height),
        "cameras": cameras,
        "points": points,
        "colours": colours,
    })
    .to_string()
}

/// A photo's name as the COLMAP export writes it: COLMAP's text format
/// splits on whitespace, so whitespace becomes `_`.
pub fn colmap_name(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .collect()
}

/// The model as a COLMAP text model, `[cameras.txt, images.txt,
/// points3D.txt]`, for the photos at `width` x `height` pixels: the working
/// size's intrinsics and keypoints scaled to it per axis, so the export can
/// go with the photos at their own size. One camera (id 1), as the photos are
/// before undistortion: OPENCV with the lens's distortion, or PINHOLE if it
/// has none to speak of; images
/// numbered from 1 in registration order with every keypoint
/// (`POINT3D_ID` -1 when it has no point); each point with its colour, its
/// reprojection error at the working size and its track.
pub fn colmap_text(model: &Model, photos: &[Photo], width: u32, height: u32) -> [String; 3] {
    text_model(model, photos, width, height, None)
}

/// [`colmap_text`]; with `undistort`, the model of the undistorted photos.
fn text_model(
    model: &Model,
    photos: &[Photo],
    width: u32,
    height: u32,
    undistort: Option<&Undistort>,
) -> [String; 3] {
    use std::fmt::Write;
    let (w0, h0) = photos.first().map_or((1, 1), |p| (p.width, p.height));
    let (sx, sy) = (width as f64 / w0 as f64, height as f64 / h0 as f64);
    let k = &model.lens.params[model.lens.model.extra_param_indices()];
    let bent = undistort.is_none() && Undistort::new(&model.lens).is_ok_and(|u| !u.is_identity());
    let (fx, fy, cx, cy) = match model.lens.intrinsics() {
        Some(lens) if undistort.is_none() => lens,
        _ => model.intrinsics,
    };
    let mut cameras = format!(
        "# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n1 {} {width} {height} {} {} {} {}",
        if bent { "OPENCV" } else { "PINHOLE" },
        fx * sx,
        fy * sy,
        cx * sx,
        cy * sy
    );
    if bent {
        let (k1, k2) = (k.first().unwrap_or(&0.0), k.get(1).unwrap_or(&0.0));
        let _ = write!(cameras, " {k1} {k2} 0 0");
    }
    cameras.push('\n');
    // image id of each photo, point id (from 1) of each keypoint
    let mut image_id = vec![0usize; photos.len()];
    for (k, c) in model.cameras.iter().enumerate() {
        image_id[c.index] = k + 1;
    }
    let mut point_of: Vec<Vec<i64>> = photos
        .iter()
        .map(|p| vec![-1; p.features.keypoints.len()])
        .collect();
    for (n, p) in model.points.iter().enumerate() {
        for &(i, k) in &p.track {
            point_of[i][k] = n as i64 + 1;
        }
    }
    let mut images = String::from(
        "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] as X Y POINT3D_ID\n",
    );
    for (k, c) in model.cameras.iter().enumerate() {
        let [qw, qx, qy, qz] = c.quaternion;
        let [tx, ty, tz] = c.translation;
        let name = colmap_name(&photos[c.index].name);
        let _ = writeln!(
            images,
            "{} {qw} {qx} {qy} {qz} {tx} {ty} {tz} 1 {name}",
            k + 1
        );
        let keypoints = &photos[c.index].features.keypoints;
        for (j, (p, id)) in keypoints.iter().zip(&point_of[c.index]).enumerate() {
            let sep = if j == 0 { "" } else { " " };
            let p = undistort.and_then(|u| u.point(p)).unwrap_or(*p);
            let _ = write!(images, "{sep}{} {} {id}", p.x * sx, p.y * sy);
        }
        images.push('\n');
    }
    let mut points =
        String::from("# POINT3D_ID X Y Z R G B ERROR TRACK[] as IMAGE_ID POINT2D_IDX\n");
    for (n, p) in model.points.iter().enumerate() {
        let [x, y, z] = p.xyz;
        let [r, g, b] = p.colour;
        let _ = write!(points, "{} {x} {y} {z} {r} {g} {b} {}", n + 1, p.error);
        for &(i, k) in &p.track {
            let _ = write!(points, " {} {k}", image_id[i]);
        }
        points.push('\n');
    }
    [cameras, images, points]
}

/// What a photo's EXIF says about its camera: the 35 mm equivalent focal
/// length (tag 0xA405) and the orientation (0x0112; 1 is upright).
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Exif {
    pub focal_35mm: Option<f64>,
    pub orientation: Option<u16>,
}

/// The EXIF of a JPEG (its APP1 segment); empty for anything else.
pub fn read_exif(bytes: &[u8]) -> Exif {
    if bytes.get(..2) != Some(&[0xFF, 0xD8]) {
        return Exif::default();
    }
    let mut at = 2;
    while at + 4 <= bytes.len() && bytes[at] == 0xFF {
        let marker = bytes[at + 1];
        if marker == 0xFF || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            // fill byte or a marker without a segment
            at += if marker == 0xFF { 1 } else { 2 };
            continue;
        }
        if marker == 0xDA || marker == 0xD9 {
            break; // the image data: no EXIF after it
        }
        let len = u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]) as usize;
        let Some(segment) = bytes.get(at + 4..at + 2 + len) else {
            break;
        };
        if marker == 0xE1 && segment.starts_with(b"Exif\0\0") {
            return read_tiff(&segment[6..]).unwrap_or_default();
        }
        at += 2 + len;
    }
    Exif::default()
}

/// The two tags from EXIF's TIFF structure: IFD0's orientation and, in the
/// EXIF IFD it points to, the 35 mm focal length.
fn read_tiff(data: &[u8]) -> Option<Exif> {
    let le = match data.get(..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |o: usize| {
        let b = data.get(o..o + 2)?;
        Some(if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    };
    let u32_at = |o: usize| {
        let b = data.get(o..o + 4)?;
        let b = [b[0], b[1], b[2], b[3]];
        Some(if le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    };
    // (tag, offset of its value field) of each entry
    let entries = |ifd: usize| -> Vec<(u16, usize)> {
        let n = u16_at(ifd).unwrap_or(0) as usize;
        (0..n)
            .filter_map(|k| {
                let e = ifd + 2 + 12 * k;
                Some((u16_at(e)?, e + 8))
            })
            .collect()
    };
    let mut exif = Exif::default();
    let mut exif_ifd = None;
    for (tag, value) in entries(u32_at(4)? as usize) {
        match tag {
            0x0112 => exif.orientation = u16_at(value),
            0x8769 => exif_ifd = u32_at(value).map(|o| o as usize),
            _ => {}
        }
    }
    for (tag, value) in exif_ifd.map(entries).unwrap_or_default() {
        if tag == 0xA405 {
            exif.focal_35mm = u16_at(value).filter(|&f| f > 0).map(f64::from);
        }
    }
    Some(exif)
}

/// A 35 mm equivalent focal length in pixels of a `width` x `height` photo:
/// the equivalent is defined on the diagonal (a 36 x 24 mm frame's, 43.27
/// mm), so it holds for any aspect ratio.
pub fn focal_from_35mm(focal_35mm: f64, width: u32, height: u32) -> f64 {
    focal_35mm * (width as f64).hypot(height as f64) / 36f64.hypot(24.0)
}

#[cfg(target_arch = "wasm32")]
mod web {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::*;
    use visloc_sift_gpu::{FeatureBank, GpuContext, GpuMatcher, VlfeatSiftGpu};
    use wasm_bindgen::prelude::*;
    use wasm_bindgen_futures::future_to_promise;

    #[wasm_bindgen(start)]
    fn start() {
        console_error_panic_hook::set_once();
    }

    fn err(message: impl std::fmt::Display) -> JsValue {
        JsValue::from_str(&message.to_string())
    }

    /// A photo's EXIF (see [`read_exif`]) as `[35 mm focal length,
    /// orientation]`, 0 for what it does not say, then its GPS fix (see
    /// [`exif_fix`]) as latitude, longitude and altitude if it has one.
    #[wasm_bindgen]
    pub fn photo_exif(bytes: &[u8]) -> Vec<f64> {
        let exif = read_exif(bytes);
        let mut out = vec![
            exif.focal_35mm.unwrap_or(0.0),
            exif.orientation.map_or(0.0, f64::from),
        ];
        if let Some(fix) = exif_fix(bytes) {
            out.extend([fix.lat, fix.lon, fix.alt]);
        }
        out
    }

    /// [`focal_from_35mm`] for the page.
    #[wasm_bindgen]
    pub fn focal_px_from_35mm(focal_35mm: f64, width: u32, height: u32) -> f64 {
        focal_from_35mm(focal_35mm, width, height)
    }

    /// SIFT and matching on WebGPU.
    struct Gpu {
        sift: VlfeatSiftGpu,
        matcher: GpuMatcher,
        /// Every photo's descriptors, uploaded by `plan_pairs`.
        bank: Option<FeatureBank>,
    }

    struct State {
        sift: SiftConfig,
        /// The focal length at the working size, or 0 for the prior of 1.2
        /// times the long side.
        focal_px: f64,
        min_matches: usize,
        photos: Vec<Photo>,
        todo: Vec<(usize, usize)>,
        verified: Vec<MemoryPair>,
        /// Taken out of the state while a GPU call is awaited.
        gpu: Option<Gpu>,
        /// The last `reconstruct`'s model.
        model: Option<Model>,
        /// Every photo at its working size, for the dense step.
        images: Vec<RgbImage>,
        /// The last `densify`'s points.
        dense: Option<Dense>,
        /// Each photo's GPS fix, as far as set.
        fixes: Vec<Option<visloc_mvs::Fix>>,
    }

    impl State {
        fn camera(&self) -> Camera {
            let (w, h) = self.photos.first().map_or((1, 1), |p| (p.width, p.height));
            let f = if self.focal_px > 0.0 {
                self.focal_px
            } else {
                1.2 * w.max(h) as f64
            };
            Camera::pinhole(1, w, h, f, f, w as f64 / 2.0, h as f64 / 2.0)
        }
    }

    /// One reconstruction, driven step by step from a Web Worker. The methods
    /// that return promises must be awaited one at a time.
    #[wasm_bindgen]
    pub struct Session {
        state: Rc<RefCell<State>>,
    }

    #[wasm_bindgen]
    impl Session {
        #[wasm_bindgen(constructor)]
        pub fn new(max_keypoints: u32, focal_px: f64) -> Session {
            Session {
                state: Rc::new(RefCell::new(State {
                    sift: sift_config(max_keypoints as usize),
                    focal_px,
                    min_matches: 15,
                    photos: Vec::new(),
                    todo: Vec::new(),
                    verified: Vec::new(),
                    gpu: None,
                    model: None,
                    images: Vec::new(),
                    dense: None,
                    fixes: Vec::new(),
                })),
            }
        }

        /// The focal length at the working size (0: the prior of 1.2 times
        /// the long side), e.g. from the photos' EXIF once they are decoded;
        /// before `match_some`.
        pub fn set_focal(&self, focal_px: f64) {
            self.state.borrow_mut().focal_px = focal_px;
        }

        /// Photo `index`'s GPS fix (WGS84 degrees, metres), for `reconstruct`
        /// and `rasters`.
        pub fn set_fix(&self, index: u32, lat: f64, lon: f64, alt: f64) {
            let fixes = &mut self.state.borrow_mut().fixes;
            let index = index as usize;
            if fixes.len() <= index {
                fixes.resize(index + 1, None);
            }
            fixes[index] = Some(visloc_mvs::Fix { lat, lon, alt });
        }

        /// Run SIFT and matching on WebGPU from now on. Resolves to the
        /// adapter's name (browsers may hide it: empty); rejects (no WebGPU,
        /// no adapter), leaving the CPU.
        pub fn init_gpu(&self) -> js_sys::Promise {
            let state = Rc::clone(&self.state);
            future_to_promise(async move {
                let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                    backends: wgpu::Backends::BROWSER_WEBGPU,
                    ..wgpu::InstanceDescriptor::new_without_display_handle()
                });
                let adapter = instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        force_fallback_adapter: false,
                        compatible_surface: None,
                        apply_limit_buckets: false,
                    })
                    .await
                    .map_err(|e| err(format!("no WebGPU adapter: {e}")))?;
                let ctx = GpuContext::from_adapter(instance, &adapter)
                    .await
                    .map_err(err)?;
                let name = ctx.adapter_info.name.clone();
                let matcher = GpuMatcher::new(&ctx);
                let sift = VlfeatSiftGpu::new(ctx);
                state.borrow_mut().gpu = Some(Gpu {
                    sift,
                    matcher,
                    bank: None,
                });
                Ok(JsValue::from_str(&name))
            })
        }

        /// Extract a photo's features, on the GPU after `init_gpu` (on the
        /// CPU without it, or should the GPU fail); resolves to its keypoint
        /// count. The page decodes and shrinks the photo (the browser's
        /// decoder, which also applies its EXIF orientation) and passes its
        /// RGBA pixels.
        pub fn add_photo(
            &self,
            name: String,
            width: u32,
            height: u32,
            rgba: Vec<u8>,
        ) -> js_sys::Promise {
            let state = Rc::clone(&self.state);
            future_to_promise(async move {
                let (cfg, first) = {
                    let s = state.borrow();
                    let first = s.photos.first().map(|p| (p.width, p.height));
                    (s.sift.clone(), first)
                };
                let rgb: Vec<u8> = rgba
                    .chunks_exact(4)
                    .flat_map(|p| [p[0], p[1], p[2]])
                    .collect();
                let img = RgbImage::from_raw(width, height, rgb)
                    .ok_or_else(|| err(format!("{name}: {width}x{height} needs more pixels")))?;
                if let Some((w, h)) = first {
                    if (w, h) != img.dimensions() {
                        return Err(err(format!(
                            "{name} is {}x{}, the first photo {w}x{h}: one camera, one size",
                            img.width(),
                            img.height(),
                        )));
                    }
                }
                let gpu = state.borrow_mut().gpu.take();
                let (found, gpu) = match gpu {
                    Some(mut gpu) => {
                        let (w, h) = img.dimensions();
                        let pixels = gray(&img);
                        let image = GrayImage {
                            width: w as usize,
                            height: h as usize,
                            pixels: &pixels,
                        };
                        let found = match gpu.sift.extract_async(&image, &cfg).await {
                            Ok((kps, desc)) => Ok(photo(&name, &img, &kps, &desc)),
                            Err(_) => extract(&name, &img, &cfg),
                        };
                        (found, Some(gpu))
                    }
                    None => (extract(&name, &img, &cfg), None),
                };
                let mut s = state.borrow_mut();
                s.gpu = gpu;
                let p = found.map_err(err)?;
                let n = p.features.keypoints.len() as u32;
                s.photos.push(p);
                s.images.push(img);
                Ok(JsValue::from(n))
            })
        }

        /// List the pairs to match (see [`photo_pairs`]) and, on the
        /// GPU, upload every photo's descriptors; returns the pair count.
        pub fn plan_pairs(&self, window: u32, exhaustive_max: u32) -> u32 {
            let pairs = {
                let s = self.state.borrow();
                photo_pairs(
                    s.photos.len(),
                    &s.fixes,
                    window as usize,
                    exhaustive_max as usize,
                )
            };
            self.plan(pairs)
        }

        /// As [`Session::plan_pairs`], for a video's frames in time order
        /// (see [`sequential_pairs`]).
        pub fn plan_sequential(&self, window: u32, stride: u32) -> u32 {
            let n = self.state.borrow().photos.len();
            self.plan(sequential_pairs(n, window as usize, stride as usize))
        }
    }

    impl Session {
        fn plan(&self, pairs: Vec<(usize, usize)>) -> u32 {
            let mut s = self.state.borrow_mut();
            let s = &mut *s;
            s.todo = pairs;
            s.todo.reverse();
            s.verified.clear();
            if let Some(gpu) = s.gpu.as_mut() {
                let sets: Vec<&[Vec<f32>]> = s
                    .photos
                    .iter()
                    .map(|p| p.features.descriptors.as_slice())
                    .collect();
                // f32, not u8: in browsers, `dot4U8Packed` can be slower
                // than f32 dot products (2.4x on an AMD RDNA 2 iGPU)
                gpu.bank = FeatureBank::upload(gpu.sift.context(), &sets).ok();
            }
            s.todo.len() as u32
        }
    }

    #[wasm_bindgen]
    impl Session {
        /// Match up to `count` planned pairs (on the GPU, in one dispatch:
        /// keep it short of the OS's GPU watchdog) and verify them; resolves
        /// to how many remain.
        pub fn match_some(&self, count: u32) -> js_sys::Promise {
            let state = Rc::clone(&self.state);
            future_to_promise(async move {
                let (batch, gpu) = {
                    let mut s = state.borrow_mut();
                    let at = s.todo.len() - (count as usize).min(s.todo.len());
                    let mut batch = s.todo.split_off(at);
                    batch.reverse();
                    (batch, s.gpu.take())
                };
                let gpu_matches = match &gpu {
                    Some(Gpu {
                        sift,
                        matcher,
                        bank: Some(bank),
                    }) => matcher
                        .match_pairs_async(sift.context(), bank, &batch, Some(0.8), true)
                        .await
                        // On a GPU failure, this batch on the CPU.
                        .ok(),
                    _ => None,
                };
                let mut s = state.borrow_mut();
                s.gpu = gpu;
                let camera = s.camera();
                let State {
                    photos,
                    verified,
                    min_matches,
                    todo,
                    ..
                } = &mut *s;
                for (k, &(i, j)) in batch.iter().enumerate() {
                    let (a, b) = (&photos[i].features, &photos[j].features);
                    let cpu;
                    let dm = match &gpu_matches {
                        Some(all) => &all[k],
                        None => {
                            cpu = BruteForceMatcher { ratio: Some(0.8) }
                                .match_descriptors_cross_checked(&a.descriptors, &b.descriptors);
                            &cpu
                        }
                    };
                    if let Some(m) = verify_matches(&camera, a, b, dm, *min_matches) {
                        verified.push((i, j, m));
                    }
                }
                Ok(JsValue::from(todo.len() as u32))
            })
        }

        /// The pairs verified so far.
        pub fn verified_pairs(&self) -> u32 {
            self.state.borrow().verified.len() as u32
        }

        /// Run the mapper; returns the model as JSON (see [`model_json`]).
        pub fn reconstruct(&self) -> Result<String, JsValue> {
            let mut s = self.state.borrow_mut();
            let model = reconstruct(&s.camera(), &s.photos, &s.verified, &s.fixes).map_err(err)?;
            let json = model_json(&model, &s.photos);
            s.model = Some(model);
            Ok(json)
        }

        /// Dense reconstruction of the last model (see [`densify`]): PatchMatch
        /// on images whose long side is `max_size` with `sources` source
        /// views each, on WebGPU when the browser has it (else on the CPU,
        /// far slower), then fusion. `on_log` receives a line per stage.
        /// Resolves to `[positions, colours]`: `x y z` (`Float32Array`) and
        /// `r g b` (`Uint8Array`) per point.
        pub fn densify(
            &self,
            max_size: u32,
            sources: u32,
            on_log: js_sys::Function,
        ) -> js_sys::Promise {
            let state = Rc::clone(&self.state);
            future_to_promise(async move {
                let mut log = |line: &str| {
                    let _ = on_log.call1(&JsValue::NULL, &JsValue::from_str(line));
                };
                let options = DenseOptions {
                    max_image_size: max_size,
                    num_sources: sources as usize,
                    ..DenseOptions::default()
                };
                // Model, photos and images are taken out of the state while
                // the GPU is awaited, and put back after.
                let (model, photos, images) = {
                    let mut s = state.borrow_mut();
                    let model = s.model.take().ok_or_else(|| err("no model yet"))?;
                    (
                        model,
                        std::mem::take(&mut s.photos),
                        std::mem::take(&mut s.images),
                    )
                };
                let gpu = match gpu_patch_match().await {
                    Ok(gpu) => {
                        log("PatchMatch on WebGPU");
                        Some(gpu)
                    }
                    Err(e) => {
                        log(&format!("PatchMatch on the CPU, one thread: {e}"));
                        None
                    }
                };
                let points = match &gpu {
                    Some(gpu) => {
                        densify_gpu(&model, &photos, &images, &options, gpu, &mut log).await
                    }
                    None => {
                        let cpu = DenseOptions {
                            scales: 1,
                            iterations: 2,
                            planar_prior: false,
                            ..options
                        };
                        densify(&model, &photos, &images, &cpu, &mut log)
                    }
                };
                let mut s = state.borrow_mut();
                s.model = Some(model);
                s.photos = photos;
                s.images = images;
                let dense = points.map_err(err)?;
                let (positions, colours) = split_points(&dense.points);
                s.dense = Some(dense);
                let out = js_sys::Array::new();
                out.push(&js_sys::Float32Array::from(&positions[..]));
                out.push(&js_sys::Uint8Array::from(&colours[..]));
                Ok(out.into())
            })
        }

        /// The last `densify`'s points as a binary PLY (positions, normals,
        /// colours), in the model's frame.
        pub fn dense_ply(&self) -> Vec<u8> {
            let s = self.state.borrow();
            visloc_mvs::ply_bytes(s.dense.as_ref().map_or(&[][..], |d| &d.points[..]))
        }

        /// A DEM and an orthophoto of the last `densify`'s points (see
        /// [`rasters`]), the DEM at most `max_size` cells on a side and the
        /// orthophoto `ortho_scale` pixels per cell, georeferenced when the
        /// photos' fixes (`set_fix`) allow it. Returns `[dem.asc (text),
        /// dem.json (text), shaded relief PNG, orthophoto PNG, DEM GeoTIFF,
        /// orthophoto GeoTIFF]`; `on_log` receives a line per step.
        pub fn rasters(
            &self,
            max_size: u32,
            ortho_scale: u32,
            on_log: js_sys::Function,
        ) -> Result<js_sys::Array, JsValue> {
            let s = self.state.borrow();
            let dense = s.dense.as_ref().ok_or_else(|| err("no dense points yet"))?;
            let options = visloc_mvs::RasterOptions {
                max_size: max_size as usize,
                ortho_scale: ortho_scale as usize,
                ..visloc_mvs::RasterOptions::default()
            };
            let Rasters { dem, ortho } = rasters(dense, &s.fixes, &options, &mut |line| {
                let _ = on_log.call1(&JsValue::NULL, &JsValue::from_str(line));
            })
            .map_err(err)?;
            let out = js_sys::Array::new();
            out.push(&JsValue::from_str(&dem.esri_ascii()));
            out.push(&JsValue::from_str(&dem.metadata_json()));
            let relief = visloc_mvs::png_rgba(dem.width, dem.height, &dem.hillshade_rgba());
            out.push(&js_sys::Uint8Array::from(&relief[..]));
            let ortho_png = visloc_mvs::png_rgba(ortho.width, ortho.height, &ortho.rgba);
            out.push(&js_sys::Uint8Array::from(&ortho_png[..]));
            out.push(&js_sys::Uint8Array::from(&dem.geotiff()[..]));
            out.push(&js_sys::Uint8Array::from(&ortho.geotiff(&dem)[..]));
            Ok(out)
        }

        /// Start training a Gaussian splat of the last model on WebGPU,
        /// drawn into `canvas`: the photos at a long side of `max_size`,
        /// `steps` steps, at most `max_gaussians` (see [`SplatOptions`]).
        pub async fn splat_start(
            &self,
            canvas: web_sys::OffscreenCanvas,
            max_size: u32,
            steps: u32,
            max_gaussians: u32,
        ) -> Result<SplatRun, JsValue> {
            let options = SplatOptions {
                max_image_size: max_size,
                steps: steps as usize,
                max_gaussians: max_gaussians as usize,
                ..SplatOptions::default()
            };
            let input = {
                let s = self.state.borrow();
                let model = s.model.as_ref().ok_or_else(|| err("no model yet"))?;
                splat_input(model, &s.images, &options).map_err(err)?
            };
            let cfg = visloc_gsplat_train::config::TrainConfig::quick_preset(
                options.steps,
                options.max_gaussians,
            );
            SplatRun::start(input, cfg, canvas).await
        }

        /// The model as COLMAP text (see [`colmap_text`]) for the photos
        /// at `width` x `height`: `[cameras.txt, images.txt, points3D.txt]`.
        pub fn colmap(&self, width: u32, height: u32) -> Result<Vec<String>, JsValue> {
            let s = self.state.borrow();
            let model = s.model.as_ref().ok_or_else(|| err("no model yet"))?;
            Ok(colmap_text(model, &s.photos, width, height).into())
        }
    }

    /// A WebGPU device for PatchMatch, separate from SIFT's.
    async fn gpu_patch_match() -> Result<visloc_mvs::GpuPatchMatch, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| format!("no WebGPU adapter: {e}"))?;
        let ctx = GpuContext::from_adapter(instance, &adapter)
            .await
            .map_err(|e| e.to_string())?;
        Ok(visloc_mvs::GpuPatchMatch::with_context(ctx))
    }
}

#[cfg(target_arch = "wasm32")]
pub use web::Session;

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Matrix3, Rotation3};

    /// An arc of 8 cameras looking at 400 points in a box, each point's
    /// descriptor the same in every view (a little noise), its keypoints the
    /// exact projections: matching, verification and the mapper must register
    /// every camera, where they were up to a similarity.
    #[test]
    fn synthetic_arc_is_reconstructed() {
        arc_is_reconstructed(8, &[0.0, 0.0]);
    }

    /// The same arc, with more cameras, through a lens that bends the photos'
    /// corners by some 10 px.
    #[test]
    fn synthetic_arc_through_a_lens_is_reconstructed() {
        arc_is_reconstructed(12, &[-0.1, 0.065]);
    }

    fn arc_is_reconstructed(n_cams: usize, k: &[f64; 2]) {
        let (w, h, f) = (640u32, 480u32, 500.0);
        let camera = Camera::pinhole(1, w, h, f, f, 320.0, 240.0);
        let lens = Camera {
            model: CameraModel::Radial,
            params: vec![f, 320.0, 240.0, k[0], k[1]],
            ..camera.clone()
        };
        let bent = k[0] != 0.0;
        let mut seed = 7u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f64 / u32::MAX as f64
        };
        let points: Vec<Vector3<f64>> = (0..400)
            .map(|_| Vector3::new(rnd() * 4.0 - 2.0, rnd() * 3.0 - 1.5, rnd() * 4.0 - 2.0))
            .collect();
        let descriptors: Vec<Vec<f32>> = (0..points.len())
            .map(|_| (0..128).map(|_| rnd() as f32).collect())
            .collect();
        let mut truth = Vec::new();
        let mut photos = Vec::new();
        for c in 0..n_cams {
            let a = c as f64 * 2.45 / (n_cams - 1) as f64; // a 140 degree arc, 8 m out
            let centre = Vector3::new(8.0 * a.sin(), 0.3, -8.0 * a.cos());
            let forward = (-centre).normalize();
            let right = forward.cross(&Vector3::new(0.0, -1.0, 0.0)).normalize();
            let down = forward.cross(&right);
            let r = Rotation3::from_matrix_unchecked(Matrix3::from_rows(&[
                right.transpose(),
                down.transpose(),
                forward.transpose(),
            ]));
            truth.push(centre);
            let mut keypoints = Vec::new();
            let mut desc = Vec::new();
            for (p, d) in points.iter().zip(&descriptors) {
                let q = r * (p - centre);
                let Some(Point2 { coords }) = lens.project(&q.into()) else {
                    continue;
                };
                let (u, v) = (coords.x, coords.y);
                if q.z > 0.1 && (0.0..w as f64).contains(&u) && (0.0..h as f64).contains(&v) {
                    keypoints.push(Point2::new(u, v));
                    desc.push(d.iter().map(|x| x + 0.01 * rnd() as f32).collect());
                }
            }
            let n = keypoints.len();
            photos.push(Photo {
                name: format!("cam{c}.png"),
                width: w,
                height: h,
                features: FeatureSet {
                    keypoints,
                    descriptors: desc,
                },
                colours: vec![[200, 100, 50]; n],
            });
        }
        let pairs: Vec<MemoryPair> = candidate_pairs(n_cams, 3, 0)
            .into_iter()
            .filter_map(|(i, j)| {
                verify_pair(&camera, &photos[i].features, &photos[j].features, 15)
                    .map(|m| (i, j, m))
            })
            .collect();
        assert!(pairs.len() >= n_cams - 1, "{} verified pairs", pairs.len());
        let model = reconstruct(&camera, &photos, &pairs, &[]).expect("a model");
        assert_eq!(model.cameras.len(), n_cams, "every camera registered");
        assert!(model.points.len() > 300, "{} points", model.points.len());
        // the centres match up to a similarity: the distances to the first
        // camera, scaled by the farthest one's
        let got: Vec<Vector3<f64>> = model
            .cameras
            .iter()
            .map(|c| Vector3::from(c.centre))
            .collect();
        let d_true = |k: usize| (truth[k] - truth[0]).norm();
        let d_got = |k: usize| (got[k] - got[0]).norm();
        let s = d_got(n_cams - 1) / d_true(n_cams - 1);
        for k in 1..n_cams {
            let rel = (d_got(k) / s - d_true(k)).abs() / d_true(k);
            assert!(
                rel < 0.01,
                "camera {k}: distance off by {:.2}%",
                100.0 * rel
            );
        }
        let json = model_json(&model, &photos);
        assert!(json.contains("\"cameras\"") && json.contains("cam7.png"));
        assert_eq!(model.lens.model == CameraModel::Radial, bent);
        if bent {
            let got = &model.lens.params;
            for (i, tolerance) in [2.0, 1.0, 1.0, 5e-3, 1e-2].into_iter().enumerate() {
                assert!((got[i] - lens.params[i]).abs() < tolerance, "{got:?}");
            }
        }
        // the dense step's text model: undistorted keypoints that the points
        // fall on through its pinhole camera
        let undistort = Undistort::new(&model.lens).unwrap();
        assert_eq!(undistort.is_identity(), !bent);
        let [flat, ..] = text_model(&model, &photos, w, h, Some(&undistort));
        assert!(flat.contains("\n1 PINHOLE 640 480 "));
        for p in model.points.iter().take(100) {
            for &(i, k) in &p.track {
                let c = model.cameras.iter().find(|c| c.index == i).unwrap();
                let r = Matrix3::from_fn(|a, b| c.rotation[a][b]);
                let q = r * Vector3::from(p.xyz) + Vector3::from(c.translation);
                let seen = undistort.camera().project(&q.into()).unwrap();
                let at = undistort.point(&photos[i].features.keypoints[k]).unwrap();
                assert!((seen - at).norm() < 0.5, "{seen} for {at}");
            }
        }

        // COLMAP text at twice the working size
        let [cams, images, points] = colmap_text(&model, &photos, 2 * w, 2 * h);
        let (fx, fy, cx, cy) = model.lens.intrinsics().unwrap();
        let cam: Vec<f64> = cams
            .lines()
            .nth(1)
            .unwrap()
            .split(' ')
            .skip(4)
            .map(|v| v.parse().unwrap())
            .collect();
        assert!(cams.lines().nth(1).unwrap().starts_with(if bent {
            "1 OPENCV 1280 960 "
        } else {
            "1 PINHOLE 1280 960 "
        }));
        for (got, want) in cam.iter().zip([2.0 * fx, 2.0 * fy, 2.0 * cx, 2.0 * cy]) {
            assert!((got - want).abs() < 1e-9 * want.abs().max(1.0));
        }
        let image_lines: Vec<&str> = images.lines().filter(|l| !l.starts_with('#')).collect();
        assert_eq!(
            image_lines.len(),
            2 * n_cams,
            "a pose line and a points line each"
        );
        let point_lines: Vec<&str> = points.lines().filter(|l| !l.starts_with('#')).collect();
        assert_eq!(point_lines.len(), model.points.len());
        // every track element names a registered image and a keypoint whose
        // POINT3D_ID is this point
        let points2d: Vec<Vec<&str>> = image_lines
            .iter()
            .skip(1)
            .step_by(2)
            .map(|l| l.split(' ').collect())
            .collect();
        for line in point_lines.iter().take(50) {
            let f: Vec<&str> = line.split(' ').collect();
            for t in f[8..].chunks(2) {
                let (image, k): (usize, usize) = (t[0].parse().unwrap(), t[1].parse().unwrap());
                assert_eq!(points2d[image - 1][3 * k + 2], f[0]);
            }
        }
    }

    #[test]
    fn colmap_names_have_no_whitespace() {
        assert_eq!(colmap_name("IMG 0001 (1).jpg"), "IMG_0001_(1).jpg");
    }

    /// A JPEG with only an EXIF segment: IFD0's orientation 6, and an EXIF
    /// IFD with a 26 mm equivalent focal length.
    fn jpeg_with_exif(little_endian: bool) -> Vec<u8> {
        let u16b = |v: u16| {
            if little_endian {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            }
        };
        let u32b = |v: u32| {
            if little_endian {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            }
        };
        let entry = |tag: u16, kind: u16, value: [u8; 4]| {
            let mut e = Vec::new();
            e.extend(u16b(tag));
            e.extend(u16b(kind));
            e.extend(u32b(1));
            e.extend(value);
            e
        };
        let short = |v: u16| {
            let b = u16b(v);
            [b[0], b[1], 0, 0]
        };
        let mut tiff = Vec::new();
        tiff.extend(if little_endian { *b"II" } else { *b"MM" });
        tiff.extend(u16b(42));
        tiff.extend(u32b(8));
        // IFD0 at 8: two entries, then the next-IFD offset; the EXIF IFD after it
        let exif_ifd = 8 + 2 + 2 * 12 + 4;
        tiff.extend(u16b(2));
        tiff.extend(entry(0x0112, 3, short(6)));
        tiff.extend(entry(0x8769, 4, u32b(exif_ifd)));
        tiff.extend(u32b(0));
        tiff.extend(u16b(1));
        tiff.extend(entry(0xA405, 3, short(26)));
        tiff.extend(u32b(0));
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend(tiff);
        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE0, 0, 4, 0, 0]; // an empty APP0 first
        jpeg.extend([0xFF, 0xE1]);
        jpeg.extend(((app1.len() + 2) as u16).to_be_bytes());
        jpeg.extend(app1);
        jpeg.extend([0xFF, 0xD9]);
        jpeg
    }

    #[test]
    fn exif_focal_and_orientation_are_read_in_both_byte_orders() {
        for le in [true, false] {
            let exif = read_exif(&jpeg_with_exif(le));
            assert_eq!(exif.focal_35mm, Some(26.0), "little endian: {le}");
            assert_eq!(exif.orientation, Some(6), "little endian: {le}");
        }
        assert_eq!(read_exif(b"\x89PNG\r\n"), Exif::default());
        assert_eq!(
            read_exif(&[0xFF, 0xD8, 0xFF, 0xE1, 0, 200]),
            Exif::default()
        );
    }

    #[test]
    fn focal_from_35mm_uses_the_diagonal() {
        // a 3:2 frame: the 36 mm width
        assert!((focal_from_35mm(36.0, 3600, 2400) - 3600.0).abs() < 1e-9);
        // a 4:3 frame of the same diagonal gets the same focal length
        let d = 3600f64.hypot(2400.0);
        let (w, h) = ((0.8 * d).round() as u32, (0.6 * d).round() as u32);
        assert!((focal_from_35mm(36.0, w, h) - 3600.0).abs() < 1.0);
    }

    #[test]
    fn sequential_pairs_add_the_keyframes() {
        // window 1, keyframes 0, 2, 4: (0, 2), (0, 4), (2, 4) join the
        // neighbours
        assert_eq!(
            sequential_pairs(5, 1, 2),
            vec![(0, 1), (0, 2), (0, 4), (1, 2), (2, 3), (2, 4), (3, 4)]
        );
        assert_eq!(sequential_pairs(5, 1, 0), candidate_pairs(5, 1, 0));
    }

    #[test]
    fn candidate_pairs_are_exhaustive_then_windowed() {
        assert_eq!(candidate_pairs(4, 1, 10).len(), 6);
        assert_eq!(
            candidate_pairs(5, 2, 3),
            vec![(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4)]
        );
    }
}
