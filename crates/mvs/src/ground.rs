//! Ground classification and the digital terrain model (DTM): the bare
//! earth under buildings, machinery and vegetation.
//!
//! [`classify_ground`] follows the Simple Morphological Filter (SMRF,
//! Pingel, Clarke & McBride 2013, as in PDAL's `filters.smrf`):
//!
//! 1. The lowest point per cell (`cell`) makes a minimum surface; empty
//!    cells are filled from their neighbours.
//! 2. Morphological openings (erosion, then dilation) with windows growing
//!    one cell at a time up to `window` metres: a cell whose height drops by
//!    more than `slope × window size` at some step is an object. Square
//!    windows replace SMRF's disks (separable, linear-time min / max).
//! 3. The object cells are removed and the gaps filled: the provisional DTM.
//! 4. A point is ground when it lies within `elevation_threshold +
//!    elevation_scalar × local DTM slope` of the DTM (one-sided: points
//!    below the DTM are ground too).
//!
//! `slope` is the steepest terrain to keep: 0.15 (8.5°) suits built-up
//! areas; open-pit mines and stockpiles with 35° faces need about 0.7–1.

use crate::ortho::{fill_all, Dsm, Grid};

/// SMRF parameters (metres, slopes as rise over run).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundOptions {
    /// Cell size of the minimum surface and of the provisional DTM.
    pub cell: f64,
    /// Steepest terrain slope that is not an object.
    pub slope: f64,
    /// Largest object to remove (window size, metres).
    pub window: f64,
    /// Height above the DTM still counted as ground.
    pub elevation_threshold: f64,
    /// Extra tolerance per unit of DTM slope.
    pub elevation_scalar: f64,
    /// The minimum surface takes this quantile of each cell's heights
    /// instead of its lowest point (0, the default: the lowest point, as
    /// SMRF). A few low outliers in a cell, common in dense matching
    /// clouds, otherwise drag the surface down and make the terrain around
    /// them look like objects.
    pub min_quantile: f64,
    /// Points more than this far below the provisional DTM are not ground
    /// (`None`, the default: every point below it is ground, as SMRF).
    pub max_below: Option<f64>,
}

impl Default for GroundOptions {
    fn default() -> Self {
        // PDAL filters.smrf defaults.
        Self {
            cell: 1.0,
            slope: 0.15,
            window: 18.0,
            elevation_threshold: 0.5,
            elevation_scalar: 1.25,
            min_quantile: 0.0,
            max_below: None,
        }
    }
}

/// Result of [`classify_ground`].
#[derive(Debug, Clone)]
pub struct GroundClassification {
    /// Per input point.
    pub ground: Vec<bool>,
    /// The provisional DTM the points were tested against (filled).
    pub dtm: Dsm,
    /// Cells of the minimum surface flagged as objects.
    pub object_cells: usize,
}

/// Moving minimum or maximum over `2 r + 1` cells along rows, then columns
/// (van Herk / Gil-Werman would be O(1) per cell; a deque is simpler and
/// also linear).
fn square_filter(src: &[f32], w: usize, h: usize, r: usize, max: bool) -> Vec<f32> {
    let better = |a: f32, b: f32| if max { a >= b } else { a <= b };
    let run = |line: &[f32], out: &mut [f32]| {
        let n = line.len();
        let mut dq: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        // Window for output i is [i - r, i + r].
        let mut next = 0usize;
        for (i, o) in out.iter_mut().enumerate() {
            let hi = (i + r).min(n - 1);
            while next <= hi {
                while dq.back().is_some_and(|&j| better(line[next], line[j])) {
                    dq.pop_back();
                }
                dq.push_back(next);
                next += 1;
            }
            while dq.front().is_some_and(|&j| j + r < i) {
                dq.pop_front();
            }
            *o = line[*dq.front().unwrap()];
        }
    };
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        run(&src[y * w..(y + 1) * w], &mut tmp[y * w..(y + 1) * w]);
    }
    let mut out = vec![0f32; w * h];
    let mut col = vec![0f32; h];
    let mut res = vec![0f32; h];
    for x in 0..w {
        for y in 0..h {
            col[y] = tmp[y * w + x];
        }
        run(&col, &mut res);
        for y in 0..h {
            out[y * w + x] = res[y];
        }
    }
    out
}

/// Classifies `points` into ground and non-ground (SMRF, see the module
/// documentation).
pub fn classify_ground(points: &[[f64; 3]], options: &GroundOptions) -> GroundClassification {
    if points.is_empty() {
        let grid = Grid::covering(0.0, 0.0, 0.0, 0.0, options.cell);
        return GroundClassification {
            ground: Vec::new(),
            dtm: Dsm {
                grid,
                heights: vec![f32::NAN; grid.len()],
            },
            object_cells: 0,
        };
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for p in points {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    let grid = Grid::covering(x0, y0, x1, y1, options.cell);
    let (w, h) = (grid.width, grid.height);

    // 1. Minimum surface.
    let mut zmin = vec![f32::INFINITY; w * h];
    if options.min_quantile > 0.0 {
        // Heights grouped by cell, then each cell's quantile.
        let mut keyed: Vec<(u32, f32)> = points
            .iter()
            .filter_map(|p| {
                grid.cell_of(p[0], p[1])
                    .map(|(c, r)| ((r * w + c) as u32, p[2] as f32))
            })
            .collect();
        keyed.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let mut start = 0;
        while start < keyed.len() {
            let cell = keyed[start].0;
            let mut end = start;
            while end < keyed.len() && keyed[end].0 == cell {
                end += 1;
            }
            let k = ((end - start - 1) as f64 * options.min_quantile.min(1.0)).round() as usize;
            zmin[cell as usize] = keyed[start + k].1;
            start = end;
        }
    } else {
        for p in points {
            if let Some((c, r)) = grid.cell_of(p[0], p[1]) {
                let z = &mut zmin[r * w + c];
                *z = z.min(p[2] as f32);
            }
        }
    }
    let empty: Vec<bool> = zmin.iter().map(|z| !z.is_finite()).collect();
    for z in &mut zmin {
        if !z.is_finite() {
            *z = f32::NAN;
        }
    }
    let mut surface = Dsm {
        grid,
        heights: zmin,
    };
    // Fill holes everywhere (the openings need a complete raster).
    fill_all(&mut surface, f64::INFINITY);
    let base = surface.heights.clone();

    // 2. Progressive openings.
    let mut object = vec![false; w * h];
    let steps = ((options.window / options.cell).round() as usize).max(1);
    let mut last = base.clone();
    for radius in 1..=steps {
        let eroded = square_filter(&base, w, h, radius, false);
        let opened = square_filter(&eroded, w, h, radius, true);
        let threshold = (options.slope * radius as f64 * options.cell) as f32;
        for i in 0..w * h {
            if last[i] - opened[i] > threshold {
                object[i] = true;
            }
        }
        last = opened;
    }
    // Empty cells are not objects (and not ground evidence either).
    let object_cells = object
        .iter()
        .zip(&empty)
        .filter(|(o, e)| **o && !**e)
        .count();

    // 3. Provisional DTM: object and empty cells removed, gaps filled.
    let mut dtm = Dsm {
        grid,
        heights: base
            .iter()
            .zip(object.iter().zip(&empty))
            .map(|(z, (o, e))| if *o || *e { f32::NAN } else { *z })
            .collect(),
    };
    fill_all(&mut dtm, f64::INFINITY);

    // 4. Classify points against the DTM and its slope.
    let slope_at = |c: usize, r: usize| -> f64 {
        let at = |cc: isize, rr: isize| {
            let cc = cc.clamp(0, w as isize - 1) as usize;
            let rr = rr.clamp(0, h as isize - 1) as usize;
            f64::from(dtm.heights[rr * w + cc])
        };
        let (c, r) = (c as isize, r as isize);
        let gx = (at(c + 1, r) - at(c - 1, r)) / (2.0 * options.cell);
        let gy = (at(c, r + 1) - at(c, r - 1)) / (2.0 * options.cell);
        gx.hypot(gy)
    };
    let ground = points
        .iter()
        .map(|p| {
            let Some(z) = dtm.sample(p[0], p[1]) else {
                return false;
            };
            let (c, r) = grid.cell_of(p[0], p[1]).unwrap_or((0, 0));
            let tol = options.elevation_threshold + options.elevation_scalar * slope_at(c, r);
            let above = p[2] - z;
            above <= tol && options.max_below.is_none_or(|b| -above <= b)
        })
        .collect();
    GroundClassification {
        ground,
        dtm,
        object_cells,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tilted plane (5 % slope) sampled every 0.25 m, with a 10 m × 8 m
    /// building 6 m tall and a 2 m-wide "tree" 4 m tall on it.
    fn scene() -> (Vec<[f64; 3]>, Vec<bool>) {
        let terrain = |x: f64, y: f64| 100.0 + 0.05 * x + 0.02 * y;
        let mut pts = Vec::new();
        let mut truth = Vec::new();
        let n = 240; // 60 m
        for i in 0..n {
            for j in 0..n {
                let (x, y) = (i as f64 * 0.25, j as f64 * 0.25);
                let g = terrain(x, y);
                let building = (20.0..30.0).contains(&x) && (20.0..28.0).contains(&y);
                let tree = (x - 45.0).hypot(y - 40.0) < 1.0;
                let z = if building {
                    g + 6.0
                } else if tree {
                    g + 4.0
                } else {
                    g + if (i * 7 + j * 13) % 5 == 0 { 0.05 } else { 0.0 }
                };
                pts.push([x, y, z]);
                truth.push(!(building || tree));
            }
        }
        (pts, truth)
    }

    #[test]
    fn separates_buildings_and_trees_from_terrain() {
        let (pts, truth) = scene();
        let r = classify_ground(&pts, &GroundOptions::default());
        let mut type1 = 0; // ground called object
        let mut type2 = 0; // object called ground
        for (g, t) in r.ground.iter().zip(&truth) {
            match (g, t) {
                (false, true) => type1 += 1,
                (true, false) => type2 += 1,
                _ => {}
            }
        }
        let n_obj = truth.iter().filter(|t| !**t).count();
        assert!(
            type2 * 100 < n_obj,
            "{type2} of {n_obj} object points kept as ground"
        );
        assert!(type1 * 1000 < truth.len(), "{type1} ground points lost");
        // The DTM runs under the building.
        let z = r.dtm.sample(25.0, 24.0).unwrap();
        assert!((z - (100.0 + 1.25 + 0.48)).abs() < 0.3, "{z}");
    }

    #[test]
    fn steep_terrain_survives_a_steep_slope_setting() {
        // A 30 m wide ridge with 35-degree flanks (slope 0.7).
        let mut pts = Vec::new();
        for i in 0..200 {
            for j in 0..80 {
                let (x, y) = (i as f64 * 0.3, j as f64 * 0.3);
                let z = 50.0 + (15.0 - (x - 30.0).abs()).max(0.0) * 0.7;
                pts.push([x, y, z]);
            }
        }
        let flat = classify_ground(&pts, &GroundOptions::default());
        let steep = classify_ground(
            &pts,
            &GroundOptions {
                slope: 0.9,
                ..GroundOptions::default()
            },
        );
        let share = |g: &[bool]| g.iter().filter(|x| **x).count() as f64 / g.len() as f64;
        assert!(
            share(&flat.ground) < 0.9,
            "the 8.5-degree default cuts the ridge"
        );
        assert!(share(&steep.ground) > 0.99, "{}", share(&steep.ground));
    }

    #[test]
    fn low_quantile_ignores_low_outliers() {
        // A 5 % slope sampled every 0.25 m; in every third 1 m cell one
        // point lies 1.5 m too low (a dense-matching outlier).
        let mut pts = Vec::new();
        for j in 0..160 {
            for i in 0..160 {
                let (x, y) = (i as f64 * 0.25, j as f64 * 0.25);
                pts.push([x, y, 0.05 * x]);
            }
        }
        let outliers: Vec<[f64; 3]> = (0..40 * 40)
            .filter(|k| k % 3 == 0)
            .map(|k| {
                let (x, y) = ((k % 40) as f64 + 0.4, (k / 40) as f64 + 0.4);
                [x, y, 0.05 * x - 1.5]
            })
            .collect();
        let n = pts.len();
        pts.extend(outliers);
        let share = |o: &GroundOptions| {
            let g = classify_ground(&pts, o).ground;
            g[..n].iter().filter(|x| **x).count() as f64 / n as f64
        };
        let lowest = share(&GroundOptions::default());
        let quantile = share(&GroundOptions {
            min_quantile: 0.05,
            ..GroundOptions::default()
        });
        assert!(quantile > 0.99, "{quantile}");
        assert!(lowest < quantile, "{lowest} {quantile}");
        // With max_below the outliers themselves are not ground.
        let g = classify_ground(
            &pts,
            &GroundOptions {
                min_quantile: 0.05,
                max_below: Some(0.5),
                ..GroundOptions::default()
            },
        )
        .ground;
        assert!(g[n..].iter().all(|x| !*x));
    }

    #[test]
    fn square_filter_min_max() {
        let v = vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0];
        let mn = square_filter(&v, 8, 1, 1, false);
        assert_eq!(mn, vec![1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
        let mx = square_filter(&v, 4, 2, 1, true);
        assert_eq!(mx, vec![9.0, 9.0, 9.0, 6.0, 9.0, 9.0, 9.0, 6.0]);
    }
}
