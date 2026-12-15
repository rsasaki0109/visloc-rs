//! The width of a tree trunk (or a pole) from a rectified stereo pair.
//!
//! At breast height, a trunk is a run of pixels nearer than what is behind
//! it. [`trunk_width`] matches the pixels of a few image rows across the
//! columns where the trunk should be and keeps those at about the disparity
//! the trunk should have: the longest run's length in pixels, times the
//! baseline over the disparity, is the width in metres.
//!
//! Next to the trunk, a band of background is seen by the left camera only;
//! its pixels match anywhere, and a window-based match also spreads a near
//! surface over the far one behind it. So a pixel counts only when the right
//! image's pixel it matches matches back to it (a left-right check).

use crate::stereo::{match_point, GrayView, StereoParams};

/// Settings for [`trunk_width`].
#[derive(Clone, Copy, Debug)]
pub struct TrunkParams {
    /// The matcher; a small window keeps the edges sharp.
    pub stereo: StereoParams,
    /// Pixels searched beyond the columns on each side.
    pub max_half_width: usize,
    /// A pixel belongs to the trunk when its disparity is within this share
    /// of the trunk's (or 1 px, whichever is more).
    pub tolerance: f64,
    /// Unmatched or off pixels a run may cross.
    pub max_gap: usize,
    /// Rows whose width is measured, at least.
    pub min_rows: usize,
}

impl Default for TrunkParams {
    fn default() -> Self {
        Self {
            stereo: StereoParams {
                half_window: 2,
                max_disparity: 96,
                min_texture: 2.0,
                ..StereoParams::default()
            },
            max_half_width: 40,
            tolerance: 0.15,
            max_gap: 2,
            min_rows: 3,
        }
    }
}

/// A trunk's width in the image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrunkWidth {
    /// Median over the rows, in pixels.
    pub pixels: f64,
    /// The trunk's disparity (px): the median over the runs.
    pub disparity: f64,
    /// Rows measured.
    pub rows: usize,
}

impl TrunkWidth {
    /// The width in metres for a stereo `baseline` (m).
    pub fn metres(&self, baseline: f64) -> f64 {
        self.pixels * baseline / self.disparity
    }
}

/// The width of the trunk between columns `columns.0` and `columns.1`
/// over `rows` of the left image, at about `disparity` (px): in each row,
/// the pixels within `tolerance` of it that pass the left-right check form
/// runs (crossing up to `max_gap` off pixels), and the longest run that
/// reaches into the columns is the trunk. A run as long as the whole search
/// span is a wall, not a trunk. `None` when fewer than `min_rows` rows give
/// a run.
pub fn trunk_width(
    left: &GrayView,
    right: &GrayView,
    columns: (usize, usize),
    rows: &[usize],
    disparity: f64,
    params: &TrunkParams,
) -> Option<TrunkWidth> {
    let p = &params.stereo;
    if disparity < 1.0 || columns.1 < columns.0 {
        return None;
    }
    let tolerance = (params.tolerance * disparity).max(1.0);
    let from = columns.0.saturating_sub(params.max_half_width);
    let to = (columns.1 + params.max_half_width).min(left.width.saturating_sub(1));
    // The disparity of a pixel on the trunk, after the left-right check:
    // the right image's pixel it matches must match back to it (the
    // background next to the trunk that only the left camera sees matches
    // anywhere).
    let on = |x: usize, v: usize| -> Option<f64> {
        let d = match_point(left, right, x, v, p)?;
        if (d - disparity).abs() > tolerance || (x as f64) < d {
            return None;
        }
        let back = match_back(left, right, (x as f64 - d).round() as usize, v, p)?;
        ((back - d).abs() <= 1.0).then_some(d)
    };
    let (mut widths, mut found) = (Vec::new(), Vec::new());
    for &v in rows {
        let mask: Vec<Option<f64>> = (from..=to).map(|x| on(x, v)).collect();
        // Runs of on pixels, crossing short gaps: (first, last) indices.
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut current: Option<(usize, usize)> = None;
        for (k, m) in mask.iter().enumerate() {
            if m.is_some() {
                current = match current {
                    Some((a, b)) if k - b <= params.max_gap + 1 => Some((a, k)),
                    Some(run) => {
                        runs.push(run);
                        Some((k, k))
                    }
                    None => Some((k, k)),
                };
            }
        }
        runs.extend(current);
        let best = runs
            .into_iter()
            .filter(|&(a, b)| from + b >= columns.0 && from + a <= columns.1)
            .max_by_key(|&(a, b)| b - a);
        let Some((a, b)) = best else { continue };
        if a == 0 || b == mask.len() - 1 {
            continue; // reaches the end of the search: a wall
        }
        widths.push((b - a + 1) as f64);
        found.extend(mask[a..=b].iter().flatten());
    }
    if widths.len() < params.min_rows {
        return None;
    }
    widths.sort_by(f64::total_cmp);
    found.sort_by(f64::total_cmp);
    Some(TrunkWidth {
        pixels: widths[widths.len() / 2],
        disparity: found[found.len() / 2],
        rows: widths.len(),
    })
}

/// The disparity of a right-image pixel, searched in the left image (the
/// match of [`match_point`] the other way round, without the sub-pixel
/// step), or `None` near the border or when not unique.
pub(crate) fn match_back(
    left: &GrayView,
    right: &GrayView,
    x: usize,
    y: usize,
    p: &StereoParams,
) -> Option<f64> {
    let h = p.half_window;
    if y < h || y + h >= right.height || x < h || x + h >= right.width {
        return None;
    }
    let max_d = p.max_disparity.min(right.width - 1 - h - x);
    if max_d < 2 {
        return None;
    }
    let px = |img: &GrayView, xx: usize, yy: usize| i32::from(img.pixels[yy * img.width + xx]);
    let costs: Vec<i32> = (0..=max_d)
        .map(|d| {
            let mut sad = 0;
            for yy in y - h..=y + h {
                for xx in x - h..=x + h {
                    sad += (px(right, xx, yy) - px(left, xx + d, yy)).abs();
                }
            }
            sad
        })
        .collect();
    let (best, &c0) = costs.iter().enumerate().min_by_key(|(_, c)| **c)?;
    let second = costs
        .iter()
        .enumerate()
        .filter(|(d, _)| d.abs_diff(best) > 1)
        .map(|(_, c)| *c)
        .min()?;
    (f64::from(c0) <= p.uniqueness * f64::from(second)).then_some(best as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A textured scene: a far wall (disparity 10) and, in front of it, a
    /// trunk 30 px wide at disparity 30, centred on column 150.
    fn scene() -> (Vec<u8>, Vec<u8>, usize, usize) {
        let (w, h) = (300usize, 60usize);
        // A hash, so that no shifted copy of the texture matches.
        let texture = |x: i64, y: i64, seed: i64| -> u8 {
            let mut z = (x as u64) ^ ((y as u64) << 20) ^ ((seed as u64) << 40);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) & 0xff) as u8
        };
        let mut left = vec![0u8; w * h];
        let mut right = vec![0u8; w * h];
        let (trunk_lo, trunk_hi, d_trunk, d_wall) = (135i64, 165i64, 30i64, 10i64);
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                // Left image: trunk pixels carry the trunk's texture,
                // indexed by their position on the trunk.
                left[(y as usize) * w + x as usize] = if (trunk_lo..trunk_hi).contains(&x) {
                    texture(x, y, 1)
                } else {
                    texture(x, y, 2)
                };
                // Right image: a pixel at x shows the trunk point at
                // x + d_trunk if that is on the trunk, else the wall at
                // x + d_wall.
                let xt = x + d_trunk;
                right[(y as usize) * w + x as usize] = if (trunk_lo..trunk_hi).contains(&xt) {
                    texture(xt, y, 1)
                } else {
                    texture(x + d_wall, y, 2)
                };
            }
        }
        (left, right, w, h)
    }

    #[test]
    fn measures_a_trunk_in_front_of_a_wall() {
        let (l, r, w, h) = scene();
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
        let rows: Vec<usize> = (20..40).step_by(2).collect();
        // Searched around the centre, with a rough disparity (as from a
        // candidate's stereo points).
        let t = trunk_width(
            &left,
            &right,
            (145, 155),
            &rows,
            28.0,
            &TrunkParams::default(),
        )
        .expect("a trunk");
        assert!((t.disparity - 30.0).abs() < 0.6, "{t:?}");
        assert!((t.pixels - 30.0).abs() <= 3.0, "{t:?}");
        // 30 px at disparity 30 with a 0.5 m baseline: 0.5 m.
        assert!((t.metres(0.5) - 0.5).abs() < 0.06);
    }
}
