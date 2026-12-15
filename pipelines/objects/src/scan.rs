//! A horizontal scan at breast height from a stereo pair, and the trunks in
//! it.
//!
//! In a forest the trees stand in a wall: clustering what rises from the
//! ground ([`crate::obstacles`]) joins them into one box. A forestry LiDAR
//! finds stems another way: it takes the points at breast height, 1.3 m
//! above the ground, and looks for the short arcs that stand in front of
//! what is behind them. [`breast_height_scan`] makes that scan from the
//! stereo pair: for each image column, the nearest matched pixel whose
//! point lies 1.0–1.6 m above the ground. [`scan_trunks`] cuts the scan
//! where the depth jumps and keeps the pieces that stand in front of both
//! neighbours and are as wide as a trunk.

use crate::stereo::{pick_disparity, textured, GrayView, RowCosts, StereoParams};
use crate::trunk::match_back;

/// Settings for [`breast_height_scan`].
#[derive(Clone, Copy, Debug)]
pub struct ScanParams {
    /// The matcher; a small window keeps a trunk's edges sharp.
    pub stereo: StereoParams,
    /// The height band above the ground (1.0–1.6 m).
    pub band: (f64, f64),
    /// Rows matched, one in this many (2).
    pub row_step: usize,
    /// Smallest disparity kept (1 px).
    pub min_disparity: f64,
}

impl Default for ScanParams {
    fn default() -> Self {
        Self {
            stereo: StereoParams {
                half_window: 2,
                max_disparity: 96,
                min_texture: 2.0,
                ..StereoParams::default()
            },
            band: (1.0, 1.6),
            row_step: 2,
            min_disparity: 1.0,
        }
    }
}

/// One column of a breast-height scan: the disparity of its nearest point
/// in the band and the row it was found in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScanPoint {
    pub disparity: f64,
    pub row: f64,
}

/// The breast-height scan of the left image over `rows` (first, last).
/// `height(u, v, disparity)` is the height above the ground of the point a
/// pixel sees (or `None`). In each column, the pixels that pass a
/// left-right check and lie in the band are kept, and the second nearest
/// (one stray match is not enough) is the column's point.
pub fn breast_height_scan(
    left: &GrayView,
    right: &GrayView,
    rows: (usize, usize),
    params: &ScanParams,
    height: impl Fn(usize, usize, f64) -> Option<f64>,
) -> Vec<Option<ScanPoint>> {
    band_scan(left, right, (0, left.width), rows, params, height)
}

/// [`breast_height_scan`] over the columns `columns.0..columns.1` only (one
/// entry per column), with `params.band` as the height band: to check
/// what stands above a trunk, say.
pub fn band_scan(
    left: &GrayView,
    right: &GrayView,
    columns: (usize, usize),
    rows: (usize, usize),
    params: &ScanParams,
    height: impl Fn(usize, usize, f64) -> Option<f64>,
) -> Vec<Option<ScanPoint>> {
    let p = &params.stereo;
    let last = rows.1.min(left.height.saturating_sub(1));
    let columns = (columns.0, columns.1.min(left.width).max(columns.0));
    let mut found: Vec<Vec<ScanPoint>> = vec![Vec::new(); columns.1 - columns.0];
    let mut column = Vec::new();
    for v in (rows.0..=last).step_by(params.row_step.max(1)) {
        let costs = RowCosts::new(left, right, v, columns, p.half_window, p.max_disparity);
        for (u, found) in (columns.0..columns.1).zip(found.iter_mut()) {
            if !textured(left, u, v, p) {
                continue;
            }
            costs.at(u, &mut column);
            let Some(d) = pick_disparity(&column, p) else {
                continue;
            };
            if d < params.min_disparity || (u as f64) < d {
                continue;
            }
            if !height(u, v, d).is_some_and(|h| (params.band.0..=params.band.1).contains(&h)) {
                continue;
            }
            let back = match_back(left, right, (u as f64 - d).round() as usize, v, p);
            if back.is_some_and(|b| (b - d).abs() <= 1.0) {
                found.push(ScanPoint {
                    disparity: d,
                    row: v as f64,
                });
            }
        }
    }
    found
        .into_iter()
        .map(|mut found| {
            found.sort_by(|a, b| b.disparity.total_cmp(&a.disparity));
            found.get(1).copied()
        })
        .collect()
}

/// Settings for [`scan_trunks`].
#[derive(Clone, Copy, Debug)]
pub struct SegmentParams {
    /// Neighbouring columns belong together when their depths differ by
    /// less than this (0.3 m) ...
    pub jump: f64,
    /// ... or this share of the depth (5 %), whichever is more.
    pub jump_share: f64,
    /// Empty columns a piece may cross (2).
    pub max_gap: usize,
    /// A trunk stands this much (0.3 m) in front of what is beside it.
    pub step: f64,
    /// Columns searched on each side for what is beside it (60); empty
    /// columns there (sky, or the band seen only by the left camera)
    /// count as far.
    pub side: usize,
    /// Columns a trunk spans, at least (3).
    pub min_columns: usize,
    /// Its width (m), 0.05–1.0.
    pub width: (f64, f64),
}

impl Default for SegmentParams {
    fn default() -> Self {
        Self {
            jump: 0.3,
            jump_share: 0.05,
            max_gap: 2,
            step: 0.3,
            side: 60,
            min_columns: 3,
            width: (0.05, 1.0),
        }
    }
}

/// A trunk in a breast-height scan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScanTrunk {
    /// First and last column.
    pub columns: (usize, usize),
    /// Median disparity (px) and row of its points.
    pub disparity: f64,
    pub row: f64,
    /// Width (m): the columns spanned, times the baseline over the
    /// disparity.
    pub width: f64,
}

/// The trunks in `scan`, for a stereo pair of `baseline` (m) and focal
/// length `focal` (px).
pub fn scan_trunks(
    scan: &[Option<ScanPoint>],
    focal: f64,
    baseline: f64,
    params: &SegmentParams,
) -> Vec<ScanTrunk> {
    let depth = |p: &ScanPoint| focal * baseline / p.disparity;
    // Pieces: runs of columns whose depths join, crossing short gaps.
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    let mut current: Option<(usize, usize)> = None;
    for (u, point) in scan.iter().enumerate() {
        let Some(p) = point else { continue };
        current = match current {
            Some((a, b)) => {
                let (q, z) = (scan[b].expect("a filled column"), depth(p));
                let tolerance = params.jump.max(params.jump_share * z);
                if u - b <= params.max_gap + 1 && (depth(&q) - z).abs() <= tolerance {
                    Some((a, u))
                } else {
                    pieces.push((a, b));
                    Some((u, u))
                }
            }
            None => Some((u, u)),
        };
    }
    pieces.extend(current);

    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    pieces
        .into_iter()
        .filter_map(|(a, b)| {
            if b + 1 - a < params.min_columns {
                return None;
            }
            let points: Vec<&ScanPoint> = scan[a..=b].iter().flatten().collect();
            let disparity = median(&mut points.iter().map(|p| p.disparity).collect());
            let row = median(&mut points.iter().map(|p| p.row).collect());
            let z = focal * baseline / disparity;
            // What is beside the piece must be further away (or nothing).
            let beside = |columns: &mut dyn Iterator<Item = usize>| {
                columns
                    .take(params.side)
                    .find_map(|u| scan[u].as_ref())
                    .is_none_or(|p| depth(p) >= z + params.step)
            };
            if !beside(&mut (0..a).rev()) || !beside(&mut (b + 1..scan.len())) {
                return None;
            }
            let width = (b + 1 - a) as f64 * baseline / disparity;
            (params.width.0..=params.width.1)
                .contains(&width)
                .then_some(ScanTrunk {
                    columns: (a, b),
                    disparity,
                    row,
                    width,
                })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(disparity: f64) -> Option<ScanPoint> {
        Some(ScanPoint {
            disparity,
            row: 100.0,
        })
    }

    #[test]
    fn finds_trunks_in_front_of_a_hedge() {
        // f * b = 100: disparity 10 is 10 m, 20 is 5 m, 25 is 4 m.
        let mut scan: Vec<Option<ScanPoint>> = vec![point(10.0); 200];
        scan[50..60].fill(point(20.0)); // a trunk at 5 m, 10 columns: 0.5 m
        scan[60..64].fill(None); // the band the right camera cannot see
        scan[120..124].fill(point(25.0)); // a pole at 4 m, 4 columns: 0.16 m
        scan[150..200].fill(point(20.0)); // a wall at 5 m, reaching the edge: 2.5 m
        let trunks = scan_trunks(&scan, 100.0, 1.0, &SegmentParams::default());
        assert_eq!(trunks.len(), 2, "{trunks:?}");
        assert_eq!(trunks[0].columns, (50, 59));
        assert!((trunks[0].width - 0.5).abs() < 1e-9);
        assert_eq!(trunks[1].columns, (120, 123));
        assert!((trunks[1].width - 0.16).abs() < 1e-9);
    }

    #[test]
    fn a_piece_behind_another_is_not_a_trunk() {
        let mut scan: Vec<Option<ScanPoint>> = vec![point(10.0); 100];
        scan[40..50].fill(point(15.0));
        scan[50..70].fill(point(30.0)); // nearer, right next to it
        let trunks = scan_trunks(&scan, 100.0, 1.0, &SegmentParams::default());
        assert_eq!(trunks.len(), 1);
        assert_eq!(trunks[0].columns, (50, 69));
    }
}
