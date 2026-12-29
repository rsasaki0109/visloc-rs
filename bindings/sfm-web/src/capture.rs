//! A splat from a phone's camera as it films: the keyframes the browser VIO
//! posed, their colour images and its map, turned into what the splat trainer
//! takes ([`crate::live`] refines the path under it).
//!
//! While the phone films, [`Capture::add`] hands over each keyframe as a
//! training view and the landmarks new to the map as gaussians, and
//! [`Capture::refine`] now and then improves all cameras. Afterwards
//! [`Capture::input`] starts a fresh, sharper run on the refined path.

use std::collections::HashMap;

use image::imageops::FilterType;
use image::RgbImage;
use nalgebra::{Vector2, Vector3};
use visloc_core::types::Camera;
use visloc_gsplat_core::camera::{CameraView, PinholeCamera};
use visloc_gsplat_core::gaussian::{Gaussian, Scene};
use visloc_gsplat_train::config::TrainConfig;
use visloc_gsplat_train::dataset::View;
use visloc_gsplat_train::init::{seed_scene, ColoredPoint};

use crate::live::{Path, PathOptions, RefinedPath, WorldToCamera};
use crate::{SplatInput, SplatOptions};

/// The camera as the tracker has it: pinhole at the frame's size (the first
/// pixel's centre at 0), with radial-tangential distortion `[k1, k2, p1, p2]`
/// that the tracker undoes and the frames still have.
#[derive(Debug, Clone, Copy)]
pub struct CaptureCamera {
    pub width: u32,
    pub height: u32,
    pub focal: [f64; 2],
    pub centre: [f64; 2],
    pub distortion: [f64; 4],
}

impl CaptureCamera {
    /// Where the frame shows the pinhole camera's pixel `(u, v)`, both with
    /// the first pixel's centre at 0.
    fn distort(&self, u: f64, v: f64) -> (f64, f64) {
        let ([fx, fy], [cx, cy], [k1, k2, p1, p2]) = (self.focal, self.centre, self.distortion);
        let (x, y) = ((u - cx) / fx, (v - cy) / fy);
        let r2 = x * x + y * y;
        let radial = 1.0 + k1 * r2 + k2 * r2 * r2;
        let xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        let yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
        (fx * xd + cx, fy * yd + cy)
    }

    /// Whether the frame shows it at all.
    fn shows(&self, u: f64, v: f64) -> bool {
        let (x, y) = self.distort(u, v);
        let (w, h) = (f64::from(self.width), f64::from(self.height));
        (-0.5..=w - 0.5).contains(&x) && (-0.5..=h - 0.5).contains(&y)
    }

    /// `image` as the pinhole camera sees it, the edge repeated where the
    /// frame ends.
    fn undistort(&self, image: RgbImage) -> RgbImage {
        if self.distortion == [0.0; 4] {
            return image;
        }
        let last = (self.width as f32 - 1.0, self.height as f32 - 1.0);
        RgbImage::from_fn(self.width, self.height, |u, v| {
            let (x, y) = self.distort(f64::from(u), f64::from(v));
            let (x, y) = (x as f32, y as f32);
            image::imageops::interpolate_bilinear(
                &image,
                x.clamp(0.0, last.0),
                y.clamp(0.0, last.1),
            )
            .unwrap_or(image::Rgb([0; 3]))
        })
    }
}

/// A landmark of the tracker's map: where its window last put it, how many
/// keyframes had it, and whether the splat has it.
struct Landmark {
    position: Vector3<f64>,
    keyframes: u32,
    seeded: bool,
}

/// What a keyframe adds to a run.
pub struct Growth {
    pub view: View,
    /// RGBA8 with R in the low byte, at the training size.
    pub image: Vec<u32>,
    /// Gaussians on the landmarks that just joined the map and on the
    /// corners matched to earlier keyframes.
    pub seeds: Scene,
    /// Earlier keyframes matched to this one.
    pub matched: usize,
}

pub struct Capture {
    camera: CaptureCamera,
    sh_degree: u32,
    /// The training camera at the tracker's focal length.
    training: PinholeCamera,
    path: Path,
    images: Vec<Vec<u32>>,
    /// The points handed out as gaussians so far, and those.
    points: Vec<ColoredPoint>,
    sprouted: Scene,
    landmarks: HashMap<u64, Landmark>,
    refined: Option<RefinedPath>,
}

/// The run to watch while filming: at a steady rate from the start, its end
/// far off, growing up to `max_gaussians`.
pub fn preview_config(max_gaussians: usize) -> TrainConfig {
    let mut cfg = TrainConfig::quick_preset(20_000, max_gaussians);
    cfg.sh_degree_interval = 400;
    if let Some(b) = cfg.brush_refine.as_mut() {
        b.refine_every = 80;
    }
    cfg
}

/// While filming, every other step trains one of this many newest views (see
/// `Trainer::set_recent`): the camera is looking there.
pub const PREVIEW_RECENT: usize = 6;

/// The logit of a new gaussian's opacity, 0.5: it has to show at once.
const PREVIEW_OPACITY: f32 = 0.0;

/// [`Capture::fill`]'s cells across the image for the final training.
const FINAL_FILL: f32 = 24.0;

/// Landmarks farther than this from the camera (m) stay out of the map: far
/// monocular points are the least certain.
const MAP_RANGE: f64 = 12.0;

impl Capture {
    pub fn new(camera: CaptureCamera, options: SplatOptions) -> Self {
        let (w, h) = (camera.width, camera.height);
        let ([fx, fy], [cx, cy]) = (camera.focal, camera.centre);
        let s = (f64::from(options.max_image_size) / f64::from(w.max(h))).min(1.0);
        let size = |v: u32| ((f64::from(v) * s).round() as u32).max(1);
        let (tw, th) = (size(w), size(h));
        let (sx, sy) = (f64::from(tw) / f64::from(w), f64::from(th) / f64::from(h));
        let path = Path::new(
            Camera::pinhole(1, w, h, fx, fy, cx + 0.5, cy + 0.5),
            PathOptions::default(),
        );
        Self {
            training: PinholeCamera::new(
                tw,
                th,
                (fx * sx) as f32,
                (fy * sy) as f32,
                ((cx + 0.5) * sx) as f32,
                ((cy + 0.5) * sy) as f32,
            ),
            camera,
            sh_degree: options.sh_degree,
            path,
            images: Vec::new(),
            points: Vec::new(),
            sprouted: Scene::new(Vec::new(), options.sh_degree),
            landmarks: HashMap::new(),
            refined: None,
        }
    }

    /// Keyframes so far.
    pub fn len(&self) -> usize {
        self.path.len()
    }

    pub fn is_empty(&self) -> bool {
        self.path.is_empty()
    }

    /// Landmarks in the map so far.
    pub fn map_size(&self) -> usize {
        self.landmarks.values().filter(|l| l.keyframes >= 2).count()
    }

    fn view(&self, pose: &WorldToCamera, focal_factor: f64) -> CameraView {
        let mut camera = self.training;
        camera.fx *= focal_factor as f32;
        camera.fy *= focal_factor as f32;
        CameraView::new(
            pose.rotation
                .to_rotation_matrix()
                .into_inner()
                .cast::<f32>(),
            pose.translation.cast::<f32>(),
            camera,
        )
    }

    /// The focal factor, and what moves the tracker's world to the refined
    /// one where the path now is: the last refined keyframe's correction.
    fn correction(&self) -> (f64, Option<(WorldToCamera, WorldToCamera)>) {
        match &self.refined {
            Some(r) => {
                let last = r.poses.len() - 1;
                (
                    r.focal_factor,
                    Some((*self.path.tracked(last), r.poses[last])),
                )
            }
            None => (1.0, None),
        }
    }

    /// The training camera where the tracker's camera is at `pose`.
    pub fn look(&self, pose: &WorldToCamera) -> CameraView {
        let (focal_factor, correction) = self.correction();
        let pose = match correction {
            Some((tracked, refined)) => pose.after(&tracked.inverse()).after(&refined),
            None => *pose,
        };
        self.view(&pose, focal_factor)
    }

    /// The colour of a point (in the world the training views are in) in
    /// training image `i` from `view`.
    fn colour(&self, i: usize, view: &CameraView, x: &Vector3<f64>) -> Option<[u8; 3]> {
        let p = view.world_to_camera_point(x.cast::<f32>());
        if p.z < 0.1 {
            return None;
        }
        let c = view.camera;
        let (u, v) = (c.fx * p.x / p.z + c.cx, c.fy * p.y / p.z + c.cy);
        if !(u >= 0.0 && v >= 0.0 && u < c.width as f32 && v < c.height as f32) {
            return None;
        }
        let [r, g, b, shown] =
            self.images[i][v as usize * c.width as usize + u as usize].to_le_bytes();
        (shown > 0).then_some([r, g, b])
    }

    /// Coarse gaussians where image `i` shows none of the points so far: one
    /// per empty cell of a grid, as deep as the nearest points in the image.
    /// Guesses, but a picture without holes to train from; the next
    /// keyframes count them as there.
    /// `across` cells span the image's short side.
    fn fill(
        &self,
        i: usize,
        view: &CameraView,
        points: &[ColoredPoint],
        across: f32,
    ) -> (Vec<Gaussian>, Vec<ColoredPoint>) {
        let c = view.camera;
        let cell = (c.width.min(c.height) as f32 / across).max(1.0);
        let (columns, rows) = (
            (c.width as f32 / cell).ceil() as usize,
            (c.height as f32 / cell).ceil() as usize,
        );
        let mut full = vec![false; columns * rows];
        let mut seen: Vec<[f32; 3]> = Vec::new();
        for q in points {
            let p = view.world_to_camera_point(q.position);
            let (u, v) = (c.fx * p.x / p.z + c.cx, c.fy * p.y / p.z + c.cy);
            if p.z > 0.1 && u >= 0.0 && v >= 0.0 && u < c.width as f32 && v < c.height as f32 {
                full[(v / cell) as usize * columns + (u / cell) as usize] = true;
                seen.push([u, v, p.z]);
            }
        }
        if seen.len() < 12 {
            return Default::default();
        }
        let mut points = Vec::new();
        let mut sizes = Vec::new();
        for k in (0..full.len()).filter(|&k| !full[k]) {
            let u = ((k % columns) as f32 + 0.5) * cell;
            let v = ((k / columns) as f32 + 0.5) * cell;
            let mut near = [(f32::INFINITY, 0.0); 3];
            for s in &seen {
                let d = (s[0] - u).powi(2) + (s[1] - v).powi(2);
                if d < near[2].0 {
                    near[2] = (d, s[2]);
                    near.sort_by(|a, b| a.0.total_cmp(&b.0));
                }
            }
            near.sort_by(|a, b| a.1.total_cmp(&b.1));
            let z = near[1].1;
            let p = Vector3::new((u - c.cx) / c.fx * z, (v - c.cy) / c.fy * z, z);
            let position = view.rotation.transpose() * (p - view.translation);
            if let Some(rgb) = self.colour(i, view, &position.cast::<f64>()) {
                points.push(ColoredPoint { position, rgb });
                sizes.push((0.5 * cell * z / c.fx).max(1e-4).ln());
            }
        }
        let mut gaussians = seed_scene(&points, self.sh_degree).gaussians;
        for (g, size) in gaussians.iter_mut().zip(sizes) {
            g.scale_log = Vector3::repeat(size);
            g.opacity_logit = PREVIEW_OPACITY;
        }
        (gaussians, points)
    }

    /// A keyframe: the tracker's world-to-camera pose, the frame as RGBA at
    /// the camera's size, its tracked points (undistorted, the first pixel's
    /// centre at 0) and the landmarks now in its window (id, world position).
    /// Matches it to the earlier keyframes that see the same place.
    pub fn add(
        &mut self,
        pose: WorldToCamera,
        rgba: &[u8],
        tracks: Vec<(u64, Vector2<f64>)>,
        landmarks: &[(u64, Vector3<f64>)],
    ) -> Result<Growth, String> {
        let (w, h) = (self.camera.width, self.camera.height);
        if rgba.len() != w as usize * h as usize * 4 {
            return Err(format!("{} bytes for {w}x{h} RGBA", rgba.len()));
        }
        let rgb = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]);
        let image = RgbImage::from_raw(w, h, rgb.collect()).ok_or("frame size")?;
        let image = self.camera.undistort(image);
        let gray: Vec<u8> = image
            .pixels()
            .map(|p| {
                ((77 * u32::from(p[0]) + 150 * u32::from(p[1]) + 29 * u32::from(p[2])) >> 8) as u8
            })
            .collect();
        let half = Vector2::new(0.5, 0.5);
        let tracks = tracks.into_iter().map(|(id, p)| (id, p + half)).collect();
        let i = self.path.add(pose, &gray, tracks)?;
        let (tw, th) = (self.training.width, self.training.height);
        let small = if (tw, th) == (w, h) {
            image
        } else {
            image::imageops::resize(&image, tw, th, FilterType::Triangle)
        };
        // Alpha 0 where the frame shows none of the pixel: not trained on.
        let (sx, sy) = (f64::from(w) / f64::from(tw), f64::from(h) / f64::from(th));
        self.images.push(
            small
                .enumerate_pixels()
                .map(|(x, y, p)| {
                    let shown = [(0, 0), (1, 0), (0, 1), (1, 1)].iter().all(|(i, j)| {
                        self.camera
                            .shows(f64::from(x + i) * sx - 0.5, f64::from(y + j) * sy - 0.5)
                    });
                    u32::from_le_bytes([p[0], p[1], p[2], if shown { 255 } else { 0 }])
                })
                .collect(),
        );

        let centre = pose.centre();
        for &(id, position) in landmarks {
            if (position - centre).norm() < MAP_RANGE {
                let l = self.landmarks.entry(id).or_insert(Landmark {
                    position,
                    keyframes: 0,
                    seeded: false,
                });
                l.position = position;
                l.keyframes += 1;
            }
        }
        let map: Vec<Vector3<f64>> = self.map();
        let mut matched = 0;
        for (a, b) in self.path.plan_for(i, &map) {
            matched += usize::from(self.path.match_pair(a, b) > 0);
        }

        // Into the refined world, if there is one.
        let (focal_factor, correction) = self.correction();
        let moved = |x: &Vector3<f64>| match &correction {
            Some((tracked, refined)) => refined.inverse_apply(&tracked.apply(x)),
            None => *x,
        };
        let view = View {
            name: i.to_string(),
            camera: self.look(&pose),
            image_path: Default::default(),
        };
        let mut ready: Vec<(u64, Vector3<f64>)> = landmarks
            .iter()
            .filter(|(id, _)| {
                self.landmarks
                    .get(id)
                    .is_some_and(|l| l.keyframes >= 2 && !l.seeded)
            })
            .map(|&(id, x)| (id, moved(&x)))
            .collect();
        ready.sort_by_key(|r| r.0);
        let mut points: Vec<Vector3<f64>> = Vec::new();
        for (id, x) in ready {
            points.push(x);
            if let Some(l) = self.landmarks.get_mut(&id) {
                l.seeded = true;
            }
        }
        let poses = self.poses();
        points.extend(
            self.path
                .sprout(&poses, focal_factor)
                .iter()
                .map(|p| p.position)
                .filter(|x| (x - centre_of(&view.camera)).norm() < MAP_RANGE),
        );
        let new: Vec<ColoredPoint> = points
            .iter()
            .filter_map(|x| {
                Some(ColoredPoint {
                    position: x.cast::<f32>(),
                    rgb: self.colour(i, &view.camera, x)?,
                })
            })
            .collect();
        // As large as the points around them are apart, the old ones too, but
        // no more than 4% of their distance: one alone would be a fog bank.
        let count = new.len();
        self.points.splice(0..0, new);
        let mut seeds = seed_scene(&self.points, self.sh_degree);
        seeds.gaussians.truncate(count);
        for g in &mut seeds.gaussians {
            let depth = view.camera.world_to_camera_point(g.mean).z;
            let most = (0.04 * depth).max(1e-4).ln();
            g.scale_log = g.scale_log.map(|s| s.min(most));
            g.opacity_logit = PREVIEW_OPACITY;
        }
        let (fill, points) = self.fill(i, &view.camera, &self.points, 18.0);
        seeds.gaussians.extend(fill);
        self.points.extend(points);
        self.sprouted
            .gaussians
            .extend(seeds.gaussians.iter().cloned());
        Ok(Growth {
            image: self.images[i].clone(),
            view,
            seeds,
            matched,
        })
    }

    fn map(&self) -> Vec<Vector3<f64>> {
        let mut map: Vec<_> = self
            .landmarks
            .iter()
            .filter(|(_, l)| l.keyframes >= 2)
            .collect();
        map.sort_by_key(|(id, _)| **id);
        map.into_iter().map(|(_, l)| l.position).collect()
    }

    /// Refines the path on everything so far; `[focal factor, rms px]`.
    pub fn refine(&mut self) -> Result<[f64; 2], String> {
        let refined = self.path.refine()?;
        let report = [refined.focal_factor, refined.rms_px];
        self.refined = Some(refined);
        Ok(report)
    }

    /// All keyframes' poses as refined last; those added since are carried
    /// along.
    fn poses(&self) -> Vec<WorldToCamera> {
        let (_, correction) = self.correction();
        (0..self.path.len())
            .map(|i| match (&self.refined, &correction) {
                (Some(r), _) if i < r.poses.len() => r.poses[i],
                (_, Some((tracked, refined))) => self
                    .path
                    .tracked(i)
                    .after(&tracked.inverse())
                    .after(refined),
                _ => *self.path.tracked(i),
            })
            .collect()
    }

    /// The training cameras of all keyframes, at [`Self::poses`].
    pub fn cameras(&self) -> Vec<CameraView> {
        let (focal_factor, _) = self.correction();
        self.poses()
            .iter()
            .map(|pose| self.view(pose, focal_factor))
            .collect()
    }

    fn start(&self, init: Scene) -> Result<SplatInput, String> {
        if init.gaussians.len() < 8 {
            return Err("too few points mapped yet".into());
        }
        Ok(SplatInput {
            views: self
                .cameras()
                .into_iter()
                .enumerate()
                .map(|(i, camera)| View {
                    name: i.to_string(),
                    camera,
                    image_path: Default::default(),
                })
                .collect(),
            images: self.images.clone(),
            init,
        })
    }

    /// The run to watch while filming, on what [`Self::add`] returned so far.
    pub fn preview(&self) -> Result<SplatInput, String> {
        self.start(self.sprouted.clone())
    }

    /// A fresh run on all keyframes: from the refined path and its points, or
    /// before any refinement as [`Self::preview`].
    pub fn input(&self) -> Result<SplatInput, String> {
        let Some(refined) = &self.refined else {
            return self.preview();
        };
        let cameras = self.cameras();
        let points: Vec<ColoredPoint> = refined
            .points
            .iter()
            .filter_map(|p| {
                Some(ColoredPoint {
                    position: p.position.cast::<f32>(),
                    rgb: self.colour(p.keyframe, &cameras[p.keyframe], &p.position)?,
                })
            })
            .collect();
        if points.len() < 8 {
            return self.preview();
        }
        let mut points = points;
        let mut init = seed_scene(&points, self.sh_degree);
        // Few photos or plain surfaces leave holes that so short a training
        // does not grow into.
        for (i, view) in cameras.iter().enumerate() {
            let (fill, added) = self.fill(i, view, &points, FINAL_FILL);
            init.gaussians.extend(fill);
            points.extend(added);
        }
        self.start(init)
    }
}

/// Where a training camera is.
fn centre_of(view: &CameraView) -> Vector3<f64> {
    view.camera_center().cast::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live::PathPoint;
    use nalgebra::UnitQuaternion;

    fn capture(distortion: [f64; 4]) -> Capture {
        let camera = CaptureCamera {
            width: 60,
            height: 80,
            focal: [50.0, 50.0],
            centre: [29.5, 39.5],
            distortion,
        };
        let options = SplatOptions {
            max_image_size: 40,
            ..Default::default()
        };
        Capture::new(camera, options)
    }

    /// Landmarks join once two keyframes had them, coloured from the frame,
    /// each once, with a filling around them; the views are at the training size.
    #[test]
    fn keyframes_become_views_and_new_landmarks_gaussians() {
        let mut c = capture([0.0; 4]);
        // Left half red, right half blue.
        let rgba: Vec<u8> = (0..80 * 60)
            .flat_map(|i| {
                if i % 60 < 30 {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 255, 255]
                }
            })
            .collect();
        let landmarks: Vec<(u64, Vector3<f64>)> = (0..20)
            .map(|k| {
                (
                    k,
                    Vector3::new(if k < 10 { -0.4 } else { 0.4 }, k as f64 * 0.02, 2.0),
                )
            })
            .collect();
        let pose = WorldToCamera {
            rotation: UnitQuaternion::identity(),
            translation: Vector3::zeros(),
        };
        let first = c.add(pose, &rgba, Vec::new(), &landmarks).unwrap();
        assert!(first.seeds.gaussians.is_empty());
        assert!(c.input().is_err());
        let v = first.view.camera.camera;
        assert_eq!((v.width, v.height), (30, 40));
        assert_eq!((v.fx, v.cx, v.cy), (25.0, 15.0, 20.0));
        assert_eq!(first.image.len(), 30 * 40);
        let second = c.add(pose, &rgba, Vec::new(), &landmarks).unwrap();
        // The landmarks first, then coarse ones where the image shows none.
        let seeds = second.seeds.gaussians.len();
        assert!(seeds > 20, "{seeds}");
        assert_eq!(second.seeds.gaussians[0].opacity_logit, PREVIEW_OPACITY);
        let red = |g: &visloc_gsplat_core::gaussian::Gaussian| g.sh_dc[0] > g.sh_dc[2];
        assert!(red(&second.seeds.gaussians[0]) && !red(&second.seeds.gaussians[19]));
        let third = c.add(pose, &rgba, Vec::new(), &landmarks).unwrap();
        assert!(third.seeds.gaussians.is_empty());
        assert_eq!(c.input().unwrap().init.gaussians.len(), seeds);
        // Once refined: its points, and a finer filling around them.
        c.refined = Some(RefinedPath {
            poses: vec![pose; 3],
            focal_factor: 1.0,
            points: landmarks
                .iter()
                .map(|(_, p)| PathPoint {
                    position: *p,
                    keyframe: 0,
                    pixel: Vector2::zeros(),
                })
                .collect(),
            observations: 60,
            rms_px: 1.0,
        });
        let refined = c.input().unwrap().init.gaussians.len();
        assert!(refined > seeds, "{refined} {seeds}");
        assert!(c.add(pose, &rgba[4..], Vec::new(), &[]).is_err());
    }

    /// The undistorted image puts a point where the pinhole camera does.
    #[test]
    fn undistorts_like_the_tracker() {
        let c = capture([0.2, 0.0, 0.0, 0.0]).camera;
        // A dot at the distorted position of normalised (0.4, 0).
        let xd = 0.4 * (1.0 + 0.2 * 0.16);
        let dot = (50.0 * xd + 29.5_f64).round() as u32;
        let mut image = RgbImage::new(60, 80);
        for (x, y) in [(dot, 39), (dot, 40)] {
            image.put_pixel(x, y, image::Rgb([255; 3]));
        }
        let out = c.undistort(image);
        assert!(c.shows(29.5, 39.5) && !c.shows(-0.5, -0.5));
        let brightest = (0..60).max_by_key(|&x| out.get_pixel(x, 40)[0]).unwrap();
        assert!(
            (f64::from(brightest) - (50.0 * 0.4 + 29.5)).abs() <= 1.0,
            "{brightest}"
        );
    }
}
