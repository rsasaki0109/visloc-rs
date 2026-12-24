//! Evening out the photos' colours for the orthophoto: a gain per view and
//! channel for its exposure and white balance, from what several views see
//! of the same ground, and each view's coarse colours, which the orthophoto
//! blends across its seams.

use nalgebra::{Cholesky, DMatrix, DVector, Dyn, Vector3};
use rayon::prelude::*;

use crate::workspace::View;

/// One ground point as the views see it: `(view, colour)`.
pub(crate) type Sighting = Vec<(usize, [f32; 3])>;

/// Colours outside this range are clipped or too dark to compare.
const USABLE: std::ops::RangeInclusive<f32> = 8.0..=247.0;
/// Scale of the Cauchy loss on a log colour difference: about 5%. A moving
/// car, a shadow or a misplaced point is well beyond it.
const LOSS_SCALE: f64 = 0.05;
/// Pull of every log gain towards 0, as this many sightings: it fixes the
/// overall brightness, and keeps a view that shares no ground as it is.
const PRIOR: f64 = 1.0;
/// Gains stay within this factor either way.
const MAX_GAIN: f64 = 3.0;

/// The gain per view and channel that best agree the sightings' colours, in
/// the least squares of their logarithms (reweighted against outliers).
pub(crate) fn gains(n_views: usize, sightings: &[Sighting]) -> Vec<[f32; 3]> {
    let mut out = vec![[1.0f32; 3]; n_views];
    for channel in 0..3 {
        let points: Vec<Vec<(usize, f64)>> = sightings
            .iter()
            .map(|s| {
                s.iter()
                    .filter(|(_, c)| c.iter().all(|v| USABLE.contains(v)))
                    .map(|&(v, c)| (v, f64::from(c[channel]).ln()))
                    .collect()
            })
            .filter(|s: &Vec<_>| s.len() >= 2)
            .collect();
        let mut log_gain = DVector::<f64>::zeros(n_views);
        for _ in 0..10 {
            let mut h = DMatrix::<f64>::identity(n_views, n_views) * PRIOR;
            let mut b = DVector::<f64>::zeros(n_views);
            for p in &points {
                // The point's own colour is the median of its balanced
                // sightings for the weights, and eliminated in the solve.
                let mut now: Vec<f64> = p.iter().map(|&(v, c)| c + log_gain[v]).collect();
                now.sort_by(f64::total_cmp);
                let middle = 0.5 * (now[now.len() / 2] + now[(now.len() - 1) / 2]);
                let weight = |&(v, c): &(usize, f64)| {
                    1.0 / (1.0 + ((c + log_gain[v] - middle) / LOSS_SCALE).powi(2))
                };
                let w: Vec<f64> = p.iter().map(weight).collect();
                let total: f64 = w.iter().sum();
                let mean = p.iter().zip(&w).map(|(s, w)| s.1 * w).sum::<f64>() / total;
                for (&(v, c), wv) in p.iter().zip(&w) {
                    h[(v, v)] += wv;
                    b[v] -= wv * (c - mean);
                    for (&(u, _), wu) in p.iter().zip(&w) {
                        h[(v, u)] -= wv * wu / total;
                    }
                }
            }
            let Some(solved) = Cholesky::<f64, Dyn>::new(h).map(|c| c.solve(&b)) else {
                break;
            };
            let change = (&solved - &log_gain).amax();
            log_gain = solved;
            if change < 1e-4 {
                break;
            }
        }
        for (gain, log) in out.iter_mut().zip(log_gain.iter()) {
            gain[channel] = log.exp().clamp(1.0 / MAX_GAIN, MAX_GAIN) as f32;
        }
    }
    out
}

/// A view's colours averaged over blocks, read back bilinearly.
pub(crate) struct Coarse {
    width: usize,
    height: usize,
    block: f64,
    rgb: Vec<Vector3<f32>>,
}

/// Blocks along the longer side of a view.
const BLOCKS: usize = 24;

impl Coarse {
    fn new(view: &View) -> Self {
        let block = view.width.max(view.height).div_ceil(BLOCKS).max(1);
        let (width, height) = (view.width.div_ceil(block), view.height.div_ceil(block));
        let mut sum = vec![Vector3::<f32>::zeros(); width * height];
        let mut count = vec![0f32; width * height];
        for (i, c) in view.rgb.iter().enumerate() {
            let k = (i / view.width / block) * width + (i % view.width) / block;
            sum[k] += Vector3::from(c.map(f32::from));
            count[k] += 1.0;
        }
        for (s, n) in sum.iter_mut().zip(count) {
            *s /= n.max(1.0);
        }
        Self {
            width,
            height,
            block: block as f64,
            rgb: sum,
        }
    }

    /// Every view's.
    pub(crate) fn of(views: &[View]) -> Vec<Self> {
        views.par_iter().map(Self::new).collect()
    }

    /// The coarse colour at pixel coordinates `(x, y)`.
    pub(crate) fn at(&self, x: f64, y: f64) -> Vector3<f32> {
        let clamp = |v: f64, n: usize| (v / self.block - 0.5).clamp(0.0, (n - 1) as f64);
        let (x, y) = (clamp(x, self.width), clamp(y, self.height));
        let (c, r) = (x as usize, y as usize);
        let (fx, fy) = ((x - c as f64) as f32, (y - r as f64) as f32);
        let px = |c: usize, r: usize| {
            self.rgb[r.min(self.height - 1) * self.width + c.min(self.width - 1)]
        };
        let top = px(c, r).lerp(&px(c + 1, r), fx);
        let bottom = px(c, r + 1).lerp(&px(c + 1, r + 1), fx);
        top.lerp(&bottom, fy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gains_undo_exposures_despite_outliers() {
        let exposure = [[1.0, 1.0, 1.0], [1.3, 1.2, 1.1], [0.8, 0.85, 0.9], [1.0; 3]];
        let sightings: Vec<Sighting> = (0..300)
            .map(|k| {
                let ground = 60.0 + 30.0 * (k as f32 * 0.7).sin();
                (0..3)
                    .filter(|v| (k + v) % 4 != 0)
                    .map(|v| {
                        let mut c = exposure[v].map(|e: f32| e * ground);
                        if (k + 7 * v) % 10 == 0 {
                            c = [200.0, 30.0, 90.0];
                        }
                        (v, c)
                    })
                    .collect()
            })
            .collect();
        let g = gains(4, &sightings);
        for v in 1..3 {
            for c in 0..3 {
                let ratio = g[v][c] * exposure[v][c] / g[0][c];
                assert!((ratio - 1.0).abs() < 0.01, "{v} {c}: {ratio}");
            }
        }
        // View 3 shares nothing.
        assert_eq!(g[3], [1.0; 3]);
    }
}
