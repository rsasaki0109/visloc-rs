//! An object's distance from a rectified stereo pair: the disparity inside
//! its 2D box (Phase 1 of `docs/object_pipeline_plan.md`).
//!
//! Far away, ground contact places an object badly: a pixel of the box's
//! bottom edge moves the foot by `d² / (f h)` (0.8 m at 30 m for KITTI). A
//! stereo pair measures the distance on the object itself, with an error
//! that also grows as `d² / (f b)` but from the whole box rather than one
//! edge. [`box_disparity`] matches a grid of points in the middle of the box
//! along the epipolar line (sum of absolute differences, with a uniqueness
//! test and sub-pixel refinement) and returns their median disparity.

use crate::BBox;

/// A grayscale image, row-major, one byte per pixel.
#[derive(Debug, Clone, Copy)]
pub struct GrayView<'a> {
    pub width: usize,
    pub height: usize,
    pub pixels: &'a [u8],
}

/// Settings of [`box_disparity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StereoParams {
    /// Half the matching window (4: 9 x 9 px).
    pub half_window: usize,
    /// Largest disparity searched (160 px).
    pub max_disparity: usize,
    /// The part of the box sampled, as fractions of its width (0.25..0.75)
    /// and height (0.4..0.85): the body, away from the outline where the
    /// background shows, and below the windows of a car.
    pub columns: (f64, f64),
    pub rows: (f64, f64),
    /// Spacing of the sampled grid (2 px).
    pub step: usize,
    /// A match is kept when its cost is below this share of the next best
    /// one more than a pixel away (0.85).
    pub uniqueness: f64,
    /// A window needs this mean absolute deviation from its mean (3 grey
    /// levels) to be matched: flat paint matches anywhere.
    pub min_texture: f64,
    /// Matches the median needs (12).
    pub min_matches: usize,
}

impl Default for StereoParams {
    fn default() -> Self {
        Self {
            half_window: 4,
            max_disparity: 160,
            columns: (0.25, 0.75),
            rows: (0.4, 0.85),
            step: 2,
            uniqueness: 0.85,
            min_texture: 3.0,
            min_matches: 12,
        }
    }
}

/// The disparity of one left-image point, or `None` if the window is flat,
/// near the border, or the match is not unique.
pub(crate) fn match_point(
    left: &GrayView,
    right: &GrayView,
    x: usize,
    y: usize,
    p: &StereoParams,
) -> Option<f64> {
    let h = p.half_window;
    if !textured(left, x, y, p) {
        return None;
    }
    let max_d = p.max_disparity.min(x - h);
    if max_d < 2 {
        return None;
    }
    pick_disparity(&sad_costs(left, right, x, y, h, max_d, Direction::Left), p)
}

/// Whether the window around `(x, y)` is inside the image and has the
/// texture [`match_point`] needs.
pub(crate) fn textured(left: &GrayView, x: usize, y: usize, p: &StereoParams) -> bool {
    let h = p.half_window;
    if y < h || y + h >= left.height || x < h || x + h >= left.width {
        return false;
    }
    let w = left.width;
    let rows = (y - h..=y + h).map(|yy| &left.pixels[yy * w + x - h..=yy * w + x + h]);
    let mean = {
        let s: i32 = rows.clone().flatten().map(|&v| i32::from(v)).sum();
        f64::from(s) / ((2 * h + 1) * (2 * h + 1)) as f64
    };
    let mut dev = 0.0;
    for &v in rows.flatten() {
        dev += (f64::from(v) - mean).abs();
    }
    dev / (((2 * h + 1) * (2 * h + 1)) as f64) >= p.min_texture
}

/// The disparity [`match_point`] picks from the window costs of disparities
/// `0..costs.len()` (at least 3): the best if unique, refined to sub-pixel.
pub(crate) fn pick_disparity(costs: &[i32], p: &StereoParams) -> Option<f64> {
    let max_d = costs.len().checked_sub(1)?;
    if max_d < 2 {
        return None;
    }
    let (best, &c0) = costs.iter().enumerate().min_by_key(|(_, c)| **c)?;
    let second = costs
        .iter()
        .enumerate()
        .filter(|(d, _)| d.abs_diff(best) > 1)
        .map(|(_, c)| *c)
        .min()?;
    if f64::from(c0) > p.uniqueness * f64::from(second) {
        return None;
    }
    // Sub-pixel: the vertex of the parabola through the best and its
    // neighbours.
    if best == 0 || best == max_d {
        return Some(best as f64);
    }
    let (a, b, c) = (
        f64::from(costs[best - 1]),
        f64::from(c0),
        f64::from(costs[best + 1]),
    );
    let denom = a - 2.0 * b + c;
    let offset = if denom > 0.0 {
        0.5 * (a - c) / denom
    } else {
        0.0
    };
    Some(best as f64 + offset.clamp(-0.5, 0.5))
}

/// The left-image window costs of a whole row: for each column `u` of
/// `columns.0..columns.1`, the costs [`sad_costs`] gives for disparities
/// `0..=max_disparity.min(u - h)`. The window sums are built once per row
/// (column sums, then sums of shifted column sums) rather than per point.
pub(crate) struct RowCosts {
    columns: (usize, usize),
    half_window: usize,
    max_disparity: usize,
    /// `costs[d * n + (u - columns.0)]`, `n` the number of columns.
    costs: Vec<u32>,
}

impl RowCosts {
    pub(crate) fn new(
        left: &GrayView,
        right: &GrayView,
        y: usize,
        columns: (usize, usize),
        h: usize,
        max_disparity: usize,
    ) -> Self {
        let columns = (columns.0, columns.1.min(left.width).max(columns.0));
        let n = columns.1 - columns.0;
        let mut row = Self {
            columns,
            half_window: h,
            max_disparity,
            costs: vec![0; n * (max_disparity + 1)],
        };
        if y < h || y + h >= left.height || n == 0 {
            return row;
        }
        // 16-bit sums while they cannot overflow (windows up to 15 x 15).
        if (2 * h + 1) * (2 * h + 1) * 255 <= usize::from(u16::MAX) {
            row.fill::<u16>(left, right, y);
        } else {
            row.fill::<u32>(left, right, y);
        }
        row
    }

    fn fill<T>(&mut self, left: &GrayView, right: &GrayView, y: usize)
    where
        T: Copy + Default + From<u8> + std::ops::AddAssign + Into<u32>,
    {
        let (h, columns) = (self.half_window, self.columns);
        let n = columns.1 - columns.0;
        // The columns whose windows are summed: x in x0..x1.
        let x0 = columns.0.saturating_sub(h);
        let x1 = (columns.1 + h).min(left.width);
        let w = left.width;
        let mut sums = vec![T::default(); x1 - x0];
        let mut window = vec![T::default(); x1 - x0];
        for d in 0..=self.max_disparity {
            // Column sums for x >= d (the right pixel x - d exists).
            let start = x0.max(d);
            if start + 2 * h >= x1 {
                break;
            }
            let sums = &mut sums[..x1 - start];
            sums.fill(T::default());
            for yy in y - h..=y + h {
                let a = &left.pixels[yy * w + start..yy * w + x1];
                let b = &right.pixels[yy * w + start - d..yy * w + x1 - d];
                for ((s, &u), &v) in sums.iter_mut().zip(a).zip(b) {
                    *s += T::from(u.abs_diff(v));
                }
            }
            // Window sums: window[i] is centred on u = start + i + h.
            let len = sums.len() - 2 * h;
            let window = &mut window[..len];
            window.copy_from_slice(&sums[..len]);
            for k in 1..=2 * h {
                for (c, &s) in window.iter_mut().zip(&sums[k..k + len]) {
                    *c += s;
                }
            }
            let first = (start + h).max(columns.0);
            let last = (start + h + len).min(columns.1);
            if first < last {
                let out = &mut self.costs[d * n..(d + 1) * n];
                let src = &window[first - start - h..last - start - h];
                for (o, &c) in out[first - columns.0..last - columns.0].iter_mut().zip(src) {
                    *o = c.into();
                }
            }
        }
    }

    /// The costs of column `u` into `out`, as [`sad_costs`] gives them with
    /// `max_d = max_disparity.min(u - h)` (empty outside the columns).
    pub(crate) fn at(&self, u: usize, out: &mut Vec<i32>) {
        out.clear();
        if !(self.columns.0..self.columns.1).contains(&u) || u < self.half_window {
            return;
        }
        let n = self.columns.1 - self.columns.0;
        let max_d = self.max_disparity.min(u - self.half_window);
        let i = u - self.columns.0;
        out.extend((0..=max_d).map(|d| self.costs[d * n + i] as i32));
    }
}

/// The median disparity (px) of the points matched in the middle of `bbox`
/// on a rectified pair, `None` with fewer than `min_matches` matches. The
/// distance along the optical axis is then `focal * baseline / disparity`.
pub fn box_disparity(
    left: &GrayView,
    right: &GrayView,
    bbox: &BBox,
    p: &StereoParams,
) -> Option<f64> {
    let (w, h) = (bbox.x_max - bbox.x_min, bbox.y_max - bbox.y_min);
    let x0 = (bbox.x_min + w * p.columns.0).max(0.0) as usize;
    let x1 = (bbox.x_min + w * p.columns.1).max(0.0) as usize;
    let y0 = (bbox.y_min + h * p.rows.0).max(0.0) as usize;
    let y1 = (bbox.y_min + h * p.rows.1).max(0.0) as usize;
    let mut found: Vec<f64> = Vec::new();
    for y in (y0..=y1).step_by(p.step.max(1)) {
        for x in (x0..=x1).step_by(p.step.max(1)) {
            if let Some(d) = match_point(left, right, x, y, p) {
                if d > 0.5 {
                    found.push(d);
                }
            }
        }
    }
    if found.len() < p.min_matches {
        return None;
    }
    found.sort_by(f64::total_cmp);
    Some(found[found.len() / 2])
}

/// Which way a match is searched.
#[derive(Clone, Copy)]
pub(crate) enum Direction {
    /// A left-image window against the right image, `d` pixels to the left.
    Left,
    /// A right-image window against the left image, `d` pixels to the right.
    Right,
}

/// The sum of absolute differences between the window of half-size `h`
/// around `(x, y)` and the other image's window `d` pixels away, for every
/// `d` in `0..=max_d`. The windows must fit in the images. Each pixel of
/// the window adds its difference to all the disparities at once, over a
/// contiguous run of the other image's row, which the compiler vectorises.
pub(crate) fn sad_costs(
    left: &GrayView,
    right: &GrayView,
    x: usize,
    y: usize,
    h: usize,
    max_d: usize,
    direction: Direction,
) -> Vec<i32> {
    // 16-bit sums while they cannot overflow (windows up to 15 x 15): twice
    // as many lanes per instruction.
    if (2 * h + 1) * (2 * h + 1) * 255 <= usize::from(u16::MAX) {
        accumulate::<u16>(left, right, x, y, h, max_d, direction)
    } else {
        accumulate::<u32>(left, right, x, y, h, max_d, direction)
    }
}

/// [`sad_costs`] with sums of type `T`.
fn accumulate<T>(
    left: &GrayView,
    right: &GrayView,
    x: usize,
    y: usize,
    h: usize,
    max_d: usize,
    direction: Direction,
) -> Vec<i32>
where
    T: Copy + Default + From<u8> + std::ops::AddAssign + Into<u32>,
{
    let (from, to) = match direction {
        Direction::Left => (left, right),
        Direction::Right => (right, left),
    };
    let w = from.width;
    let mut costs = vec![T::default(); max_d + 1];
    for yy in y - h..=y + h {
        let a = &from.pixels[yy * w..(yy + 1) * w];
        let b = &to.pixels[yy * w..(yy + 1) * w];
        for xx in x - h..=x + h {
            let v = a[xx];
            match direction {
                // b[xx - d]: the run b[xx - max_d..=xx] backwards.
                Direction::Left => {
                    let run = &b[xx - max_d..=xx];
                    for (c, &u) in costs.iter_mut().zip(run.iter().rev()) {
                        *c += T::from(v.abs_diff(u));
                    }
                }
                // b[xx + d]: the run b[xx..=xx + max_d].
                Direction::Right => {
                    let run = &b[xx..=xx + max_d];
                    for (c, &u) in costs.iter_mut().zip(run) {
                        *c += T::from(v.abs_diff(u));
                    }
                }
            }
        }
    }
    costs.into_iter().map(|c| c.into() as i32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A textured background at disparity 4 and a textured square in front
    /// of it at disparity 20.
    fn pair() -> (Vec<u8>, Vec<u8>, usize, usize) {
        let (w, h) = (320usize, 160usize);
        let tex = |x: i64, y: i64, seed: i64| -> u8 {
            let v = (x * 7919 + y * 104_729 + seed * 1_299_709).wrapping_mul(2_654_435_761) >> 7;
            (v.rem_euclid(200) + 20) as u8
        };
        let in_square = |x: i64, y: i64| (150..250).contains(&x) && (40..120).contains(&y);
        let mut left = vec![0u8; w * h];
        let mut right = vec![0u8; w * h];
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                left[y as usize * w + x as usize] = if in_square(x, y) {
                    tex(x - 150, y, 1)
                } else {
                    tex(x, y, 2)
                };
                // The right image sees each point `d` px further left.
                let (xs, xb) = (x + 20, x + 4);
                right[y as usize * w + x as usize] = if in_square(xs, y) {
                    tex(xs - 150, y, 1)
                } else {
                    tex(xb, y, 2)
                };
            }
        }
        (left, right, w, h)
    }

    #[test]
    fn row_costs_are_the_point_costs() {
        let (l, r, w, h) = pair();
        let left = GrayView {
            width: w,
            height: h,
            pixels: &l,
        };
        let right = GrayView {
            width: w,
            height: h,
            pixels: &r,
        };
        let mut column = Vec::new();
        for (half, max_d, columns) in [(2, 40, (0, w)), (4, 160, (30, 200)), (8, 20, (250, 400))] {
            for y in [0, half, 60, h - 1 - half, h - 1] {
                let row = RowCosts::new(&left, &right, y, columns, half, max_d);
                for x in columns.0..columns.1.min(w) {
                    row.at(x, &mut column);
                    let inside = y >= half && y + half < h && x >= half && x + half < w;
                    if inside {
                        let max_d = max_d.min(x - half);
                        let point = sad_costs(&left, &right, x, y, half, max_d, Direction::Left);
                        assert_eq!(column, point, "x {x} y {y} h {half}");
                    } else if !column.is_empty() {
                        assert!(column.iter().all(|&c| c == 0));
                    }
                }
            }
        }
    }

    #[test]
    fn finds_the_disparity_of_the_object_not_the_background() {
        let (l, r, w, h) = pair();
        let left = GrayView {
            width: w,
            height: h,
            pixels: &l,
        };
        let right = GrayView {
            width: w,
            height: h,
            pixels: &r,
        };
        let bbox = BBox::new(150.0, 40.0, 250.0, 120.0);
        let d = box_disparity(&left, &right, &bbox, &StereoParams::default()).expect("matches");
        assert!((d - 20.0).abs() < 0.3, "disparity {d}");
    }

    #[test]
    fn a_flat_box_has_no_disparity() {
        let (w, h) = (200, 100);
        let flat = vec![128u8; w * h];
        let v = GrayView {
            width: w,
            height: h,
            pixels: &flat,
        };
        assert_eq!(
            box_disparity(
                &v,
                &v,
                &BBox::new(80.0, 20.0, 160.0, 80.0),
                &StereoParams::default()
            ),
            None
        );
    }
}
