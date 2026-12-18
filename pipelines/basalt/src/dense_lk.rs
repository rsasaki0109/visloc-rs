//! Dense pyramidal Lucas-Kanade frontend (not upstream; opt-in).
//!
//! Basalt's KLT tracks a sparse 52-sample patch with a fixed number of SE(2)
//! inverse-compositional steps per level. That is accurate on global-shutter
//! machine-vision cameras (EuRoC, TUM-VI), but on a consumer RGB-D camera
//! (Kinect: rolling shutter, motion blur, 640x480) it loses most tracks within
//! a few frames: on TUM RGB-D fr1_desk a third of the tracks fail the
//! forward-backward check every frame, and all of them on blurred frames.
//! This frontend is the classic dense alternative (Bouguet's pyramidal LK, as
//! OpenCV's `calcOpticalFlowPyrLK`): a square window, translation only,
//! iterated to convergence on every pyramid level, a forward-backward check,
//! and grid Shi-Tomasi corners for replenishment. It emits the same
//! [`TrackFrameOutput`] as [`crate::DirectKltStream`], for cam0 only.

use std::collections::BTreeMap;

use nalgebra::{Point2, Vector2};
use rayon::prelude::*;

use crate::stream::{RejectReasonCounters, TrackFrameOutput};
use crate::types::{BasaltFrame, FrameId, TrackId, TrackObservation};
use crate::RawU16Image;

/// Settings of [`DenseLkTracker`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenseLkConfig {
    /// Pyramid levels above the full-resolution image.
    pub levels: usize,
    /// Half the side of the square tracking window (10: 21x21 pixels).
    pub half_window: usize,
    /// Gauss-Newton steps per level at most.
    pub max_iterations: usize,
    /// A level stops once a step is shorter than this (pixels).
    pub epsilon: f32,
    /// Largest forward-backward distance (pixels) of a kept track.
    pub fb_threshold: f32,
    /// Side of the replenishment grid cells (pixels): one corner per cell.
    pub cell_size: usize,
    /// A corner's Shi-Tomasi score must reach this fraction of the image's
    /// best score (OpenCV's `qualityLevel`).
    pub quality: f32,
    /// A new corner keeps this distance (pixels) from every tracked point.
    pub min_distance: f32,
}

impl Default for DenseLkConfig {
    fn default() -> Self {
        Self {
            levels: 3,
            half_window: 10,
            max_iterations: 30,
            epsilon: 0.01,
            fb_threshold: 1.0,
            cell_size: 30,
            quality: 0.01,
            min_distance: 10.0,
        }
    }
}

/// One pyramid level: intensities and central-difference gradients.
#[derive(Debug, Clone)]
struct Level {
    width: usize,
    height: usize,
    pixels: Vec<f32>,
    gx: Vec<f32>,
    gy: Vec<f32>,
}

impl Level {
    fn new(width: usize, height: usize, pixels: Vec<f32>) -> Self {
        let mut gx = vec![0.0; pixels.len()];
        let mut gy = vec![0.0; pixels.len()];
        for y in 1..height.saturating_sub(1) {
            for x in 1..width.saturating_sub(1) {
                let i = y * width + x;
                gx[i] = 0.5 * (pixels[i + 1] - pixels[i - 1]);
                gy[i] = 0.5 * (pixels[i + width] - pixels[i - width]);
            }
        }
        Self {
            width,
            height,
            pixels,
            gx,
            gy,
        }
    }

    /// Bilinear sample of `values` (one of the level's images), with the
    /// border replicated outside the image (a window may overhang it, as in
    /// OpenCV). `None` only for a non-finite position. Tracking uses the
    /// split form (`axis_x`, `axis_y`, `sample_split`); this one is the
    /// reference the tests hold it to.
    #[cfg(test)]
    fn sample(&self, values: &[f32], x: f32, y: f32) -> Option<f32> {
        if !(x.is_finite() && y.is_finite()) {
            return None;
        }
        let x = x.clamp(0.0, (self.width - 2) as f32 + 0.999);
        let y = y.clamp(0.0, (self.height - 2) as f32 + 0.999);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let i = y0 * self.width + x0;
        let top = values[i] + fx * (values[i + 1] - values[i]);
        let bottom =
            values[i + self.width] + fx * (values[i + self.width + 1] - values[i + self.width]);
        Some(top + fy * (bottom - top))
    }

    /// The integer cell and fraction `sample` uses along x for position
    /// `x`: the same arithmetic, split so that a window computes it once per
    /// column instead of once per pixel. `None` for a non-finite position.
    fn axis_x(&self, x: f32) -> Option<(usize, f32)> {
        if !x.is_finite() {
            return None;
        }
        let x = x.clamp(0.0, (self.width - 2) as f32 + 0.999);
        let x0 = x.floor() as usize;
        Some((x0, x - x0 as f32))
    }

    /// As `axis_x`, along y.
    fn axis_y(&self, y: f32) -> Option<(usize, f32)> {
        if !y.is_finite() {
            return None;
        }
        let y = y.clamp(0.0, (self.height - 2) as f32 + 0.999);
        let y0 = y.floor() as usize;
        Some((y0, y - y0 as f32))
    }

    /// `sample` at a position split by `axis_x` and `axis_y`: the same
    /// value, bit for bit.
    #[inline]
    fn sample_split(&self, values: &[f32], (x0, fx): (usize, f32), (y0, fy): (usize, f32)) -> f32 {
        let i = y0 * self.width + x0;
        let top = values[i] + fx * (values[i + 1] - values[i]);
        let bottom =
            values[i + self.width] + fx * (values[i + self.width + 1] - values[i + self.width]);
        top + fy * (bottom - top)
    }

    /// Half resolution after a 5-tap binomial blur.
    fn down(&self) -> Self {
        const K: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
        let (w, h) = (self.width, self.height);
        let clamp = |v: isize, n: usize| v.clamp(0, n as isize - 1) as usize;
        let mut horizontal = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0;
                for (k, weight) in K.iter().enumerate() {
                    acc += weight * self.pixels[y * w + clamp(x as isize + k as isize - 2, w)];
                }
                horizontal[y * w + x] = acc;
            }
        }
        let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
        let mut out = vec![0.0; nw * nh];
        for y in 0..nh {
            for x in 0..nw {
                let mut acc = 0.0;
                for (k, weight) in K.iter().enumerate() {
                    acc +=
                        weight * horizontal[clamp(2 * y as isize + k as isize - 2, h) * w + 2 * x];
                }
                out[y * nw + x] = acc;
            }
        }
        Self::new(nw, nh, out)
    }
}

#[derive(Debug, Clone)]
struct Pyramid {
    levels: Vec<Level>,
}

impl Pyramid {
    fn new(image: &RawU16Image, levels: usize) -> Self {
        let pixels = (0..image.height())
            .flat_map(|y| (0..image.width()).map(move |x| (x, y)))
            .map(|(x, y)| f32::from(image.pixel(x, y).unwrap_or(0)) / 256.0)
            .collect();
        let mut out = vec![Level::new(image.width(), image.height(), pixels)];
        for _ in 0..levels {
            let next = out.last().expect("level 0").down();
            out.push(next);
        }
        Self { levels: out }
    }
}

/// Tracks `point` of `from` into `to`, starting at `guess`. Returns the
/// tracked position, or `None` when it leaves the image or the window has no
/// texture.
fn track(
    from: &Pyramid,
    to: &Pyramid,
    point: Vector2<f32>,
    guess: Vector2<f32>,
    config: &DenseLkConfig,
) -> Option<Vector2<f32>> {
    let half = config.half_window as isize;
    let mut displacement = Vector2::zeros();
    let top = from.levels.len() - 1;
    let mut template = Vec::new();
    let mut gradients = Vec::new();
    let mut columns = Vec::new();
    let mut rows = Vec::new();
    for level_index in (0..from.levels.len()).rev() {
        let scale = (1_u32 << level_index) as f32;
        let source = &from.levels[level_index];
        let target = &to.levels[level_index];
        let p = point / scale;
        let offset = (guess - point) / scale;
        if level_index == top {
            displacement = offset;
        } else {
            displacement *= 2.0;
        }
        // Template and its gradients (inverse compositional: the Hessian is
        // the template's, fixed over the iterations).
        let side = (2 * half + 1) as usize;
        template.clear();
        gradients.clear();
        // Each window column shares its x interpolation, each row its y.
        columns.clear();
        rows.clear();
        for d in -half..=half {
            columns.push(source.axis_x(p.x + d as f32)?);
            rows.push(source.axis_y(p.y + d as f32)?);
        }
        let (mut h00, mut h01, mut h11) = (0.0_f32, 0.0_f32, 0.0_f32);
        for &row in &rows {
            for &column in &columns {
                let value = source.sample_split(&source.pixels, column, row);
                let gx = source.sample_split(&source.gx, column, row);
                let gy = source.sample_split(&source.gy, column, row);
                template.push(value);
                gradients.push((gx, gy));
                h00 += gx * gx;
                h01 += gx * gy;
                h11 += gy * gy;
            }
        }
        let det = h00 * h11 - h01 * h01;
        let min_eigen = 0.5 * (h00 + h11 - ((h00 - h11).powi(2) + 4.0 * h01 * h01).sqrt());
        if det.abs() < 1e-12 || min_eigen / ((side * side) as f32) < 1e-4 {
            return None;
        }
        for _ in 0..config.max_iterations {
            let q = p + displacement;
            columns.clear();
            rows.clear();
            for d in -half..=half {
                columns.push(target.axis_x(q.x + d as f32)?);
                rows.push(target.axis_y(q.y + d as f32)?);
            }
            let (mut b0, mut b1) = (0.0_f32, 0.0_f32);
            let mut index = 0;
            for &row in &rows {
                for &column in &columns {
                    let value = target.sample_split(&target.pixels, column, row);
                    let error = value - template[index];
                    let (gx, gy) = gradients[index];
                    b0 += gx * error;
                    b1 += gy * error;
                    index += 1;
                }
            }
            let step = Vector2::new(h11 * b0 - h01 * b1, h00 * b1 - h01 * b0) / det;
            displacement -= step;
            if step.norm() < config.epsilon {
                break;
            }
        }
    }
    let result = point + displacement;
    let level0 = &to.levels[0];
    (result.x >= 0.0
        && result.y >= 0.0
        && result.x <= (level0.width - 1) as f32
        && result.y <= (level0.height - 1) as f32)
        .then_some(result)
}

/// Shi-Tomasi corners (minimum eigenvalue of the 3x3 structure tensor), the
/// best per free grid cell.
fn detect(level: &Level, existing: &[Vector2<f32>], config: &DenseLkConfig) -> Vec<Vector2<f32>> {
    let (w, h) = (level.width, level.height);
    let border = config.half_window + 2;
    if w <= 2 * border || h <= 2 * border {
        return Vec::new();
    }
    let mut score = vec![0.0_f32; w * h];
    score
        .par_chunks_mut(w)
        .enumerate()
        .skip(border)
        .take(h - 2 * border)
        .for_each(|(y, row)| {
            for (x, value) in row.iter_mut().enumerate().skip(border).take(w - 2 * border) {
                let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);
                for dy in 0..3 {
                    for dx in 0..3 {
                        let i = (y + dy - 1) * w + x + dx - 1;
                        let (gx, gy) = (level.gx[i], level.gy[i]);
                        a += gx * gx;
                        b += gx * gy;
                        c += gy * gy;
                    }
                }
                *value = 0.5 * (a + c - ((a - c) * (a - c) + 4.0 * b * b).sqrt());
            }
        });
    let best = score.iter().copied().fold(0.0_f32, f32::max);
    if best <= 0.0 {
        return Vec::new();
    }
    let threshold = config.quality * best;
    let cell = config.cell_size.max(1);
    let (cells_x, cells_y) = (w.div_ceil(cell), h.div_ceil(cell));
    let mut occupied = vec![false; cells_x * cells_y];
    for point in existing {
        let (cx, cy) = (
            point.x.max(0.0) as usize / cell,
            point.y.max(0.0) as usize / cell,
        );
        if cx < cells_x && cy < cells_y {
            occupied[cy * cells_x + cx] = true;
        }
    }
    let min_distance2 = config.min_distance * config.min_distance;
    let mut out = Vec::new();
    for cy in 0..cells_y {
        for cx in 0..cells_x {
            if occupied[cy * cells_x + cx] {
                continue;
            }
            let mut candidate: Option<(f32, usize, usize)> = None;
            for y in (cy * cell).max(border)..((cy + 1) * cell).min(h - border) {
                for x in (cx * cell).max(border)..((cx + 1) * cell).min(w - border) {
                    let s = score[y * w + x];
                    if s >= threshold && candidate.is_none_or(|(best, _, _)| s > best) {
                        candidate = Some((s, x, y));
                    }
                }
            }
            if let Some((_, x, y)) = candidate {
                let point = Vector2::new(x as f32, y as f32);
                if existing
                    .iter()
                    .all(|other| (other - point).norm_squared() >= min_distance2)
                {
                    out.push(point);
                }
            }
        }
    }
    out
}

/// Frame-to-frame dense LK tracking of cam0 (see the module docs).
#[derive(Debug, Clone)]
pub struct DenseLkTracker {
    config: DenseLkConfig,
    previous: Option<Pyramid>,
    tracks: BTreeMap<TrackId, Vector2<f32>>,
    next_track_id: TrackId,
    previous_frame_id: Option<FrameId>,
}

impl DenseLkTracker {
    pub fn new(config: DenseLkConfig) -> Self {
        Self {
            config,
            previous: None,
            tracks: BTreeMap::new(),
            next_track_id: 0,
            previous_frame_id: None,
        }
    }

    /// Stops tracking `ids` (e.g. tracks a later geometric check rejected):
    /// they are not tracked into the next image and their cells can take
    /// new corners again.
    pub fn drop_tracks(&mut self, ids: &[TrackId]) {
        for id in ids {
            self.tracks.remove(id);
        }
    }

    /// Tracks one cam0 image. `predict` maps a previous pixel to where the
    /// search starts in this image (e.g. a rotation prediction); identity
    /// when `None`.
    pub fn process(
        &mut self,
        frame_id: FrameId,
        timestamp_ns: i64,
        image: &RawU16Image,
        predict: Option<&(dyn Fn(Vector2<f32>) -> Vector2<f32> + Sync)>,
    ) -> TrackFrameOutput {
        let current = Pyramid::new(image, self.config.levels);
        let mut retained_track_ids = Vec::new();
        let mut rejected_track_ids = Vec::new();
        let mut tracks = BTreeMap::new();
        if let Some(previous) = &self.previous {
            let entries: Vec<(TrackId, Vector2<f32>)> =
                self.tracks.iter().map(|(&id, &p)| (id, p)).collect();
            let config = self.config;
            let results: Vec<(TrackId, Option<Vector2<f32>>)> = entries
                .par_iter()
                .map(|&(id, point)| {
                    let guess = predict.map_or(point, |predict| predict(point));
                    let forward = track(previous, &current, point, guess, &config).or_else(|| {
                        // A bad prediction must not lose a track that
                        // the plain search keeps.
                        (guess != point)
                            .then(|| track(previous, &current, point, point, &config))
                            .flatten()
                    });
                    let kept = forward.filter(|&forward| {
                        track(&current, previous, forward, point, &config)
                            .is_some_and(|back| (back - point).norm() <= config.fb_threshold)
                    });
                    (id, kept)
                })
                .collect();
            for (id, kept) in results {
                match kept {
                    Some(position) => {
                        tracks.insert(id, position);
                        retained_track_ids.push(id);
                    }
                    None => rejected_track_ids.push(id),
                }
            }
        }
        let existing: Vec<Vector2<f32>> = tracks.values().copied().collect();
        let mut created_track_ids = Vec::new();
        for point in detect(&current.levels[0], &existing, &self.config) {
            let id = self.next_track_id;
            self.next_track_id += 1;
            tracks.insert(id, point);
            created_track_ids.push(id);
        }
        let observations = tracks
            .iter()
            .map(|(&track_id, point)| TrackObservation {
                track_id,
                frame_id,
                timestamp_ns,
                camera_id: 0,
                pixel: Point2::new(f64::from(point.x), f64::from(point.y)),
            })
            .collect();
        self.tracks = tracks;
        self.previous = Some(current);
        self.previous_frame_id = Some(frame_id);
        TrackFrameOutput {
            frame: BasaltFrame::new(frame_id, timestamp_ns, 0),
            observations,
            created_track_ids,
            retained_track_ids,
            rejected_track_ids,
            reject_counters: RejectReasonCounters::default(),
            stage_trace: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth textured image shifted by `(sx, sy)` pixels.
    fn textured(width: usize, height: usize, sx: f32, sy: f32) -> RawU16Image {
        let pixels = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x as f32 - sx, y as f32 - sy)))
            .map(|(x, y)| {
                let v = 128.0
                    + 50.0 * (x * 0.21).sin() * (y * 0.17).cos()
                    + 40.0 * (x * 0.07 + y * 0.11).sin();
                (v.clamp(0.0, 255.0) as u16) << 8
            })
            .collect();
        RawU16Image::new(width, height, pixels).expect("image")
    }

    #[test]
    fn split_sampling_is_the_reference_sample_bit_for_bit() {
        let pyramid = Pyramid::new(&textured(64, 48, 0.0, 0.0), 1);
        let level = &pyramid.levels[0];
        for &(x, y) in &[
            (10.3_f32, 7.71_f32),
            (-3.2, 5.5),
            (62.9, 47.6),
            (100.0, -20.0),
            (31.999_9, 0.000_1),
        ] {
            for d in -10..=10 {
                let (px, py) = (x + d as f32 * 0.37, y - d as f32);
                for values in [&level.pixels, &level.gx, &level.gy] {
                    let split = level.sample_split(
                        values,
                        level.axis_x(px).expect("finite"),
                        level.axis_y(py).expect("finite"),
                    );
                    let reference = level.sample(values, px, py).expect("finite");
                    assert_eq!(split.to_bits(), reference.to_bits());
                }
            }
        }
        assert!(level.axis_x(f32::NAN).is_none());
        assert!(level.axis_y(f32::INFINITY).is_none());
    }

    #[test]
    fn tracks_a_translation_across_pyramid_levels() {
        let mut tracker = DenseLkTracker::new(DenseLkConfig::default());
        let first = tracker.process(0, 0, &textured(320, 240, 0.0, 0.0), None);
        assert!(first.observations.len() > 20);
        let second = tracker.process(1, 1, &textured(320, 240, 7.5, -4.25), None);
        assert!(
            second.retained_track_ids.len() * 10 >= first.observations.len() * 8,
            "{} of {}",
            second.retained_track_ids.len(),
            first.observations.len()
        );
        let before: BTreeMap<_, _> = first
            .observations
            .iter()
            .map(|o| (o.track_id, o.pixel))
            .collect();
        for id in &second.retained_track_ids {
            let after = second
                .observations
                .iter()
                .find(|o| o.track_id == *id)
                .expect("retained track is observed");
            let moved = after.pixel - before[id];
            // Near the border the window sees content the shift brought in.
            if before[id].x < 25.0
                || before[id].y < 25.0
                || before[id].x > 295.0
                || before[id].y > 215.0
            {
                continue;
            }
            assert!((moved.x - 7.5).abs() < 0.05, "{moved:?}");
            assert!((moved.y + 4.25).abs() < 0.05, "{moved:?}");
        }
    }
}
