//! Holding a track to the patch it was found with.
//!
//! The frame-to-frame search matches each patch with the image before, so
//! every step adds its small error to the last one's and a long track slides
//! off its point; cam0 and cam1 slide each their own way. [`FirstPatches`]
//! keeps the first patch of every track in every camera and, after the
//! frame-to-frame search, fits it again to the new image, turned and scaled as
//! the view has changed since. What is left is the error of one match,
//! whatever the track's age.
//!
//! Opt-in (`config.optical_flow_hold_to_first_patch`): upstream Basalt does
//! not do this.

use std::collections::HashMap;

use nalgebra::{Matrix2, SMatrix, SVector, Vector2};

use crate::{pattern::Pattern51, pyramid::RawU16Image, types::TrackId};

const SAMPLES: usize = Pattern51::SAMPLE_COUNT;
const MAX_ITERATIONS: usize = 16;
/// A step that moves no part of the patch by more than about this (px) ends
/// the search.
const LAST_STEP_PX: f64 = 1e-3;
/// How far (px) the patch's corners move per unit of turn or scale.
const PATCH_RADIUS_PX: f64 = 3.8;
/// A weak pull on turn and scale, for patches that do not show them.
const WARP_DAMPING: f64 = 1e-2;
/// A step that turns or scales by more than this has lost the patch.
const MAX_WARP_STEP: f64 = 0.5;
/// The fit is refused above this RMS difference (patches have mean 1) ...
const MAX_RMS: f64 = 0.2;
/// ... or this far (px) from where the frame-to-frame search ended.
const MAX_MOVE_PX: f32 = 1.0;
/// A patch seen this many times larger or smaller than at first is renewed.
const MAX_SCALE: f64 = 2.0;
const BORDER_PX: f32 = 2.0;

/// A patch, and how it looked in the last image: its turn and scale.
#[derive(Debug, Clone)]
struct FirstPatch {
    /// Samples divided by their mean.
    data: [f64; SAMPLES],
    warp: Matrix2<f64>,
}

#[derive(Debug, Clone, Copy)]
struct Fit {
    position: Vector2<f32>,
    warp: Matrix2<f64>,
    rms: f64,
}

fn offset(index: usize, scale: f32) -> Vector2<f64> {
    let [x, y] = Pattern51::OFFSETS[index];
    Vector2::new(f64::from(x * scale), f64::from(y * scale))
}

impl FirstPatch {
    fn sample(image: &RawU16Image, position: Vector2<f32>, pattern_scale: f32) -> Option<Self> {
        let mut data = [0.0; SAMPLES];
        for (index, sample) in data.iter_mut().enumerate() {
            let point = position + offset(index, pattern_scale).cast::<f32>();
            if !image.in_bounds(point, BORDER_PX) {
                return None;
            }
            *sample = f64::from(image.interp(point)?);
        }
        let mean = data.iter().sum::<f64>() / SAMPLES as f64;
        if mean < 1.0 {
            return None;
        }
        data.iter_mut().for_each(|sample| *sample /= mean);
        Some(Self {
            data,
            warp: Matrix2::identity(),
        })
    }

    /// Gauss-Newton over position, turn and scale, from `start` and the last
    /// image's warp. `None` when the patch leaves the image or the search
    /// does not settle on anything.
    fn fit(&self, image: &RawU16Image, start: Vector2<f32>, pattern_scale: f32) -> Option<Fit> {
        let mut position = start.cast::<f64>();
        let mut warp = self.warp;
        for iteration in 0..MAX_ITERATIONS {
            let mut values = [0.0; SAMPLES];
            let mut rows = [SVector::<f64, 4>::zeros(); SAMPLES];
            for index in 0..SAMPLES {
                let arm = warp * offset(index, pattern_scale);
                let point = (position + arm).cast::<f32>();
                if !image.in_bounds(point, BORDER_PX) {
                    return None;
                }
                let [value, gx, gy] = image.interp_grad(point)?.map(f64::from);
                values[index] = value;
                rows[index] =
                    SVector::from([gx, gy, gy * arm.x - gx * arm.y, gx * arm.x + gy * arm.y]);
            }
            let sum: f64 = values.iter().sum();
            if sum <= 1.0 {
                return None;
            }
            let to_mean_one = SAMPLES as f64 / sum;
            let mean_row = rows.iter().sum::<SVector<f64, 4>>() / SAMPLES as f64;
            let mut hessian = SMatrix::<f64, 4, 4>::zeros();
            let mut gradient = SVector::<f64, 4>::zeros();
            let mut squares = 0.0;
            for index in 0..SAMPLES {
                let value = values[index] * to_mean_one;
                let residual = value - self.data[index];
                let row = (rows[index] - mean_row * value) * to_mean_one;
                hessian += row * row.transpose();
                gradient += row * residual;
                squares += residual * residual;
            }
            hessian[(2, 2)] += WARP_DAMPING;
            hessian[(3, 3)] += WARP_DAMPING;
            let step = -hessian.cholesky()?.solve(&gradient);
            if !step.iter().all(|value| value.is_finite())
                || step[2].abs() > MAX_WARP_STEP
                || step[3].abs() > MAX_WARP_STEP
            {
                return None;
            }
            let moved = step.fixed_rows::<2>(0).norm()
                + PATCH_RADIUS_PX * f64::from(pattern_scale) * step.fixed_rows::<2>(2).norm();
            if moved < LAST_STEP_PX || iteration + 1 == MAX_ITERATIONS {
                return Some(Fit {
                    position: position.cast::<f32>(),
                    warp,
                    rms: (squares / SAMPLES as f64).sqrt(),
                });
            }
            position += step.fixed_rows::<2>(0);
            let (sin, cos) = step[2].sin_cos();
            warp = Matrix2::new(cos, -sin, sin, cos) * step[3].exp() * warp;
        }
        None
    }
}

/// The first patch of every live track, by camera.
#[derive(Debug, Clone, Default)]
pub(crate) struct FirstPatches {
    patches: HashMap<(u8, TrackId), FirstPatch>,
}

impl FirstPatches {
    /// Fits one track's first patch near `tracked`, where the frame-to-frame
    /// search ended. Returns the corrected position and the patch to keep, or
    /// no patch where it has changed too much and has to be taken anew. A fit
    /// that looks wrong leaves the track where it was.
    fn held(
        mut patch: FirstPatch,
        image: &RawU16Image,
        tracked: Vector2<f32>,
        pattern_scale: f32,
    ) -> (Vector2<f32>, Option<FirstPatch>) {
        let Some(fit) = patch.fit(image, tracked, pattern_scale) else {
            return (tracked, None);
        };
        if fit.rms > MAX_RMS || (fit.position - tracked).norm() > MAX_MOVE_PX {
            return (tracked, None);
        }
        let scale = fit.warp.determinant().abs().sqrt();
        if !(1.0 / MAX_SCALE..=MAX_SCALE).contains(&scale) {
            return (fit.position, None);
        }
        patch.warp = fit.warp;
        (fit.position, Some(patch))
    }

    /// Corrects `tracks` of one frame, each `(camera, id, position)` with its
    /// image. Tracks that are not in the list are forgotten.
    pub(crate) fn hold<'a>(
        &mut self,
        tracks: impl Iterator<Item = (u8, TrackId, &'a mut Vector2<f32>, &'a RawU16Image)>,
        pattern_scale: f32,
    ) {
        let mut last = std::mem::take(&mut self.patches);
        for (camera, id, position, image) in tracks {
            let Some(patch) = last.remove(&(camera, id)) else {
                continue;
            };
            let (at, patch) = Self::held(patch, image, *position, pattern_scale);
            *position = at;
            if let Some(patch) = patch {
                self.patches.insert((camera, id), patch);
            }
        }
    }

    /// Takes the patch of a track that has none.
    pub(crate) fn take(
        &mut self,
        camera: u8,
        id: TrackId,
        position: Vector2<f32>,
        image: &RawU16Image,
        pattern_scale: f32,
    ) {
        if let std::collections::hash_map::Entry::Vacant(entry) = self.patches.entry((camera, id)) {
            if let Some(patch) = FirstPatch::sample(image, position, pattern_scale) {
                entry.insert(patch);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth texture, seen turned by `turn` and `scale` times as large
    /// around the image centre, which shows the texture's origin at `centre`.
    fn view(centre: Vector2<f64>, turn: f64, scale: f64) -> RawU16Image {
        let back = Matrix2::new(turn.cos(), turn.sin(), -turn.sin(), turn.cos()) / scale;
        RawU16Image::from_fn(96, 96, |x, y| {
            let p = back * (Vector2::new(x as f64, y as f64) - centre);
            let wave = (0.9 * p.x + 0.3 * p.y).sin()
                + (p.y - 0.3 * p.x).cos()
                + (0.6 * p.x + 0.7 * p.y).sin();
            (24_000.0 + 7_000.0 * wave) as u16
        })
        .unwrap()
    }

    #[test]
    fn finds_a_turned_and_scaled_patch_again() {
        let first = FirstPatch::sample(
            &view(Vector2::new(48.0, 48.0), 0.0, 1.0),
            Vector2::new(48.0, 48.0),
            1.0,
        )
        .unwrap();
        let now = view(Vector2::new(50.3, 46.6), 0.2, 1.25);
        let fit = first.fit(&now, Vector2::new(50.7, 46.3), 1.0).unwrap();
        assert!(
            (fit.position - Vector2::new(50.3, 46.6)).norm() < 0.03,
            "{fit:?}"
        );
        assert!((fit.warp.determinant().sqrt() - 1.25).abs() < 0.03);
        assert!((fit.warp[(1, 0)].atan2(fit.warp[(0, 0)]) - 0.2).abs() < 0.03);
        assert!(fit.rms < 0.06, "{fit:?}");
    }

    #[test]
    fn a_patch_that_is_no_longer_there_moves_nothing() {
        let first = FirstPatch::sample(
            &view(Vector2::new(48.0, 48.0), 0.0, 1.0),
            Vector2::new(48.0, 48.0),
            1.0,
        )
        .unwrap();
        let other = RawU16Image::from_fn(96, 96, |x, y| {
            if (x / 3 + y / 3) % 2 == 0 {
                50_000
            } else {
                2_000
            }
        })
        .unwrap();
        let tracked = Vector2::new(48.2, 47.9);
        let (at, kept) = FirstPatches::held(first, &other, tracked, 1.0);
        assert_eq!(at, tracked);
        assert!(kept.is_none());
    }

    #[test]
    fn keeps_a_sliding_track_on_its_point_and_forgets_lost_ones() {
        let point = |frame: usize| Vector2::new(48.0 + 0.3 * frame as f32, 48.0);
        let image = |frame: usize| view(point(frame).cast(), 0.01 * frame as f64, 1.0);
        let mut patches = FirstPatches::default();
        patches.take(0, 7, point(0), &image(0), 1.0);
        patches.take(0, 8, point(0), &image(0), 1.0);
        let mut position = point(0);
        for frame in 1..40 {
            // a frame-to-frame search that slides by 0.05 px every time
            position += Vector2::new(0.35, 0.0);
            let image = image(frame);
            patches.hold([(0, 7, &mut position, &image)].into_iter(), 1.0);
            assert!((position - point(frame)).norm() < 0.05, "frame {frame}");
        }
        assert_eq!(patches.patches.len(), 1);
    }
}
