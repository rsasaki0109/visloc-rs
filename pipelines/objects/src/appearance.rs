//! What a candidate looks like in the image: a few statistics of the
//! grey levels inside its box.
//!
//! The candidates of [`crate::obstacles`] are shapes in a point cloud, and
//! a trunk, a bush and a hedge can have the same shape there. In the image
//! they differ: a trunk or a pole is a band of vertical edges, a bush a
//! tangle of edges in every direction.

use crate::stereo::GrayView;

/// Grey-level statistics of an image box (see [`appearance`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Appearance {
    /// Mean absolute difference between horizontal neighbours: vertical
    /// edges.
    pub gradient_x: f64,
    /// Mean absolute difference between vertical neighbours: horizontal
    /// edges.
    pub gradient_y: f64,
    /// `gradient_x / (gradient_x + gradient_y)`: 0.5 for edges in every
    /// direction, towards 1 for vertical ones.
    pub vertical: f64,
    /// The share of the grey levels' variance that the column means
    /// explain: towards 1 when every column is one shade from top to bottom.
    pub columns: f64,
    /// Mean grey level.
    pub mean: f64,
    /// Standard deviation of the grey levels.
    pub std: f64,
}

/// The statistics of `image` inside `(u_min, v_min, u_max, v_max)` (px),
/// clipped to the image. `None` when less than 3 x 3 pixels remain.
pub fn appearance(image: &GrayView, bounds: (f64, f64, f64, f64)) -> Option<Appearance> {
    let (u_min, v_min, u_max, v_max) = bounds;
    let clip = |lo: f64, hi: f64, size: usize| -> (usize, usize) {
        let a = lo.max(0.0) as usize;
        let b = if hi < 0.0 {
            0
        } else {
            (hi as usize + 1).min(size)
        };
        (a.min(size), b)
    };
    let (x0, x1) = clip(u_min, u_max, image.width);
    let (y0, y1) = clip(v_min, v_max, image.height);
    if x1 < x0 + 3 || y1 < y0 + 3 {
        return None;
    }
    let (w, h) = (x1 - x0, y1 - y0);
    let at = |x: usize, y: usize| f64::from(image.pixels[(y0 + y) * image.width + x0 + x]);
    let (mut gx, mut gy) = (0.0, 0.0);
    let (mut sum, mut sum_sq) = (0.0, 0.0);
    let mut column_sums = vec![0.0; w];
    for y in 0..h {
        for (x, column) in column_sums.iter_mut().enumerate() {
            let p = at(x, y);
            sum += p;
            sum_sq += p * p;
            *column += p;
            if x + 1 < w {
                gx += (at(x + 1, y) - p).abs();
            }
            if y + 1 < h {
                gy += (at(x, y + 1) - p).abs();
            }
        }
    }
    let n = (w * h) as f64;
    let (gx, gy) = (gx / (h * (w - 1)) as f64, gy / ((h - 1) * w) as f64);
    let mean = sum / n;
    let variance = (sum_sq / n - mean * mean).max(0.0);
    let column_variance = column_sums
        .iter()
        .map(|s| (s / h as f64 - mean).powi(2))
        .sum::<f64>()
        / w as f64;
    Some(Appearance {
        gradient_x: gx,
        gradient_y: gy,
        vertical: gx / (gx + gy + 1e-6),
        columns: column_variance / (variance + 1e-6),
        mean,
        std: variance.sqrt(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look(pixel: impl Fn(usize, usize) -> u8) -> Appearance {
        let (w, h) = (40, 30);
        let pixels: Vec<u8> = (0..w * h).map(|i| pixel(i % w, i / w)).collect();
        let view = GrayView {
            width: w,
            height: h,
            pixels: &pixels,
        };
        appearance(&view, (5.0, 5.0, 34.0, 24.0)).expect("a box inside the image")
    }

    #[test]
    fn tells_vertical_from_horizontal_stripes() {
        let vertical = look(|x, _| if x % 4 < 2 { 50 } else { 200 });
        assert!(vertical.vertical > 0.99 && vertical.columns > 0.99);
        assert!((vertical.mean - 125.0).abs() < 5.0);
        let horizontal = look(|_, y| if y % 4 < 2 { 50 } else { 200 });
        assert!(horizontal.vertical < 0.01 && horizontal.columns < 0.01);
        let flat = look(|_, _| 90);
        assert_eq!((flat.gradient_x, flat.std), (0.0, 0.0));
    }

    #[test]
    fn clips_to_the_image() {
        let pixels = vec![7u8; 20 * 10];
        let view = GrayView {
            width: 20,
            height: 10,
            pixels: &pixels,
        };
        assert!(appearance(&view, (-30.0, -5.0, 4.0, 40.0)).is_some());
        assert!(appearance(&view, (-30.0, -5.0, -1.0, 40.0)).is_none());
        assert!(appearance(&view, (18.5, 0.0, 30.0, 9.0)).is_none());
    }
}
