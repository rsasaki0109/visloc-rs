//! Digital surface models (DSM) and orthomosaics from a georeferenced
//! reconstruction.
//!
//! The world frame is taken as metric with `+Z` up (a projected CRS or a
//! local East-North-Up frame, e.g. a model georeferenced with ground control
//! points). Rasters are north-up: row 0 is the grid's largest `Y`.
//!
//! - [`dsm_from_points`] grids a point cloud (typically the dense
//!   [`crate::fuse`] output): each cell takes the median (or the maximum)
//!   height of its points. [`fill_holes`] then closes small gaps from their
//!   neighbours, leaving larger ones as no-data.
//! - [`Orthomosaic`] drapes the images over the DSM, one image at a time:
//!   every DSM cell is projected into the image and kept only where the
//!   image sees it (a z-buffer of the DSM, its steps drawn as walls,
//!   rendered into that image hides occluded ground: the "true ortho"
//!   test), then the visible images are
//!   blended with a weight that favours the image centre.

use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;

/// A north-up raster grid in world coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid {
    /// World `X` of the left edge of column 0.
    pub min_x: f64,
    /// World `Y` of the top edge of row 0 (the grid's largest `Y`).
    pub max_y: f64,
    /// Cell size in world units.
    pub resolution: f64,
    pub width: usize,
    pub height: usize,
}

impl Grid {
    /// The smallest grid of `resolution` covering `[min_x, max_x] × [min_y,
    /// max_y]`, snapped to multiples of `resolution`.
    pub fn covering(min_x: f64, min_y: f64, max_x: f64, max_y: f64, resolution: f64) -> Self {
        let x0 = (min_x / resolution).floor() * resolution;
        let y1 = (max_y / resolution).ceil() * resolution;
        let width = (((max_x - x0) / resolution).floor() as usize + 1).max(1);
        let height = (((y1 - min_y) / resolution).floor() as usize + 1).max(1);
        Self {
            min_x: x0,
            max_y: y1,
            resolution,
            width,
            height,
        }
    }

    /// World `(X, Y)` of a cell's centre.
    pub fn cell_center(&self, col: usize, row: usize) -> (f64, f64) {
        (
            self.min_x + (col as f64 + 0.5) * self.resolution,
            self.max_y - (row as f64 + 0.5) * self.resolution,
        )
    }

    /// The cell containing world `(x, y)`, if inside the grid.
    pub fn cell_of(&self, x: f64, y: f64) -> Option<(usize, usize)> {
        let c = ((x - self.min_x) / self.resolution).floor();
        let r = ((self.max_y - y) / self.resolution).floor();
        (c >= 0.0 && r >= 0.0 && (c as usize) < self.width && (r as usize) < self.height)
            .then_some((c as usize, r as usize))
    }

    pub fn len(&self) -> usize {
        self.width * self.height
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// How a DSM cell combines the heights of its points.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CellStatistic {
    /// The median: robust to the stray points dense fusion leaves.
    #[default]
    Median,
    /// The maximum: the classic "surface" (rooftops, canopy).
    Max,
}

/// A digital surface model: one height per grid cell, `NaN` for no data.
#[derive(Debug, Clone, PartialEq)]
pub struct Dsm {
    pub grid: Grid,
    /// Row-major, `grid.len()` heights.
    pub heights: Vec<f32>,
}

impl Dsm {
    pub fn height(&self, col: usize, row: usize) -> f32 {
        self.heights[row * self.grid.width + col]
    }

    /// Height at world `(x, y)`, bilinear between cell centres where all
    /// four neighbours have data, the nearest cell's otherwise.
    pub fn sample(&self, x: f64, y: f64) -> Option<f64> {
        let g = &self.grid;
        let fx = (x - g.min_x) / g.resolution - 0.5;
        let fy = (g.max_y - y) / g.resolution - 0.5;
        let c0 = fx.floor();
        let r0 = fy.floor();
        let (tx, ty) = (fx - c0, fy - r0);
        let at = |c: f64, r: f64| -> Option<f64> {
            if c < 0.0 || r < 0.0 || c as usize >= g.width || r as usize >= g.height {
                return None;
            }
            let h = self.height(c as usize, r as usize);
            h.is_finite().then_some(h as f64)
        };
        match (
            at(c0, r0),
            at(c0 + 1.0, r0),
            at(c0, r0 + 1.0),
            at(c0 + 1.0, r0 + 1.0),
        ) {
            (Some(a), Some(b), Some(c), Some(d)) => Some(
                a * (1.0 - tx) * (1.0 - ty)
                    + b * tx * (1.0 - ty)
                    + c * (1.0 - tx) * ty
                    + d * tx * ty,
            ),
            _ => {
                let (c, r) = g.cell_of(x, y)?;
                let h = self.height(c, r);
                h.is_finite().then_some(h as f64)
            }
        }
    }

    /// Cells with data.
    pub fn valid_cells(&self) -> usize {
        self.heights.iter().filter(|h| h.is_finite()).count()
    }

    /// Lowest and highest height with data.
    pub fn height_range(&self) -> Option<(f64, f64)> {
        let mut range: Option<(f64, f64)> = None;
        for h in self.heights.iter().filter(|h| h.is_finite()) {
            let h = *h as f64;
            range = Some(range.map_or((h, h), |(lo, hi)| (lo.min(h), hi.max(h))));
        }
        range
    }

    /// The DSM on another grid (e.g. a finer orthomosaic grid), each cell
    /// [`Self::sample`]d at its centre.
    pub fn resample(&self, grid: Grid) -> Dsm {
        let heights = (0..grid.len())
            .into_par_iter()
            .map(|i| {
                let (x, y) = grid.cell_center(i % grid.width, i / grid.width);
                self.sample(x, y).map_or(f32::NAN, |h| h as f32)
            })
            .collect();
        Dsm { grid, heights }
    }
}

/// Grid `points` (world `X, Y, Z`) into a DSM over `grid`: each cell holds
/// the [`CellStatistic`] of the heights of the points inside it, `NaN`
/// where it has fewer than `min_points`.
pub fn dsm_from_points(
    grid: Grid,
    points: &[[f64; 3]],
    statistic: CellStatistic,
    min_points: usize,
) -> Dsm {
    // Bucket the heights by cell (counting sort: offsets, then fill).
    let cells: Vec<Option<usize>> = points
        .par_iter()
        .map(|p| {
            grid.cell_of(p[0], p[1])
                .filter(|_| p[2].is_finite())
                .map(|(c, r)| r * grid.width + c)
        })
        .collect();
    let mut start = vec![0usize; grid.len() + 1];
    for cell in cells.iter().flatten() {
        start[cell + 1] += 1;
    }
    for i in 0..grid.len() {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut heights = vec![0f32; start[grid.len()]];
    for (p, cell) in points.iter().zip(&cells) {
        if let Some(cell) = *cell {
            heights[fill[cell]] = p[2] as f32;
            fill[cell] += 1;
        }
    }
    let min_points = min_points.max(1);
    let out: Vec<f32> = (0..grid.len())
        .into_par_iter()
        .map(|cell| {
            let mut v = heights[start[cell]..start[cell + 1]].to_vec();
            if v.len() < min_points {
                return f32::NAN;
            }
            match statistic {
                CellStatistic::Max => v.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                CellStatistic::Median => {
                    let mid = v.len() / 2;
                    let (_, m, _) = v.select_nth_unstable_by(mid, f32::total_cmp);
                    let m = *m;
                    if v.len().is_multiple_of(2) {
                        let lower = v[..mid].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        0.5 * (lower + m)
                    } else {
                        m
                    }
                }
            }
        })
        .collect();
    Dsm { grid, heights: out }
}

/// Close no-data gaps up to `max_radius` cells wide: repeated passes in which
/// each empty cell with at least `min_neighbours` of its 8 neighbours filled
/// takes their mean. Wider gaps stay no-data. Returns the cells filled.
pub fn fill_holes(dsm: &mut Dsm, max_radius: usize, min_neighbours: usize) -> usize {
    let (w, h) = (dsm.grid.width, dsm.grid.height);
    let mut filled = 0;
    for _ in 0..max_radius {
        let src = dsm.heights.clone();
        let updates: Vec<(usize, f32)> = (0..h)
            .into_par_iter()
            .flat_map_iter(|r| {
                let src = &src;
                (0..w).filter_map(move |c| {
                    if src[r * w + c].is_finite() {
                        return None;
                    }
                    let mut sum = 0.0f64;
                    let mut n = 0usize;
                    for dr in -1i64..=1 {
                        for dc in -1i64..=1 {
                            let (rr, cc) = (r as i64 + dr, c as i64 + dc);
                            if (dr, dc) == (0, 0)
                                || rr < 0
                                || cc < 0
                                || rr as usize >= h
                                || cc as usize >= w
                            {
                                continue;
                            }
                            let v = src[rr as usize * w + cc as usize];
                            if v.is_finite() {
                                sum += v as f64;
                                n += 1;
                            }
                        }
                    }
                    (n >= min_neighbours).then(|| (r * w + c, (sum / n as f64) as f32))
                })
            })
            .collect();
        if updates.is_empty() {
            break;
        }
        filled += updates.len();
        for (i, v) in updates {
            dsm.heights[i] = v;
        }
    }
    filled
}

/// Drop spikes: cells more than `threshold` (world units) from the median
/// of the cells with data within `radius` cells. Dense fusion leaves a few
/// points floating above or below the surface; a median DSM keeps them where
/// a cell has only those. Returns the cells cleared.
pub fn remove_spikes(dsm: &mut Dsm, radius: usize, threshold: f64) -> usize {
    let (w, h) = (dsm.grid.width, dsm.grid.height);
    let rad = radius as i64;
    let src = &dsm.heights;
    let cleared: Vec<usize> = (0..h)
        .into_par_iter()
        .flat_map_iter(|r| {
            let mut window = Vec::with_capacity((2 * radius + 1).pow(2));
            (0..w)
                .filter_map(move |c| {
                    let v = src[r * w + c];
                    if !v.is_finite() {
                        return None;
                    }
                    window.clear();
                    for dr in -rad..=rad {
                        for dc in -rad..=rad {
                            let (rr, cc) = (r as i64 + dr, c as i64 + dc);
                            if (dr, dc) == (0, 0)
                                || rr < 0
                                || cc < 0
                                || rr as usize >= h
                                || cc as usize >= w
                            {
                                continue;
                            }
                            let n = src[rr as usize * w + cc as usize];
                            if n.is_finite() {
                                window.push(n);
                            }
                        }
                    }
                    if window.len() < 3 {
                        return None;
                    }
                    let mid = window.len() / 2;
                    let median = *window.select_nth_unstable_by(mid, f32::total_cmp).1;
                    ((v - median).abs() as f64 > threshold).then_some(r * w + c)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    for &i in &cleared {
        dsm.heights[i] = f32::NAN;
    }
    cleared.len()
}

/// Fill the no-data cells of `dsm` from `other` (the same grid), e.g. a DSM
/// gridded from a looser fusion of the same depth maps: the strict cloud
/// keeps every cell it measured, and the looser one only adds surface where
/// the strict one has none. Returns the cells filled.
///
/// # Panics
/// If the grids differ in size.
pub fn fill_from(dsm: &mut Dsm, other: &Dsm) -> usize {
    assert_eq!(
        (dsm.grid.width, dsm.grid.height),
        (other.grid.width, other.grid.height),
        "fill_from needs the same grid"
    );
    let mut filled = 0;
    for (h, &o) in dsm.heights.iter_mut().zip(&other.heights) {
        if !h.is_finite() && o.is_finite() {
            *h = o;
            filled += 1;
        }
    }
    filled
}

/// Close cliff edges: every cell more than `threshold` (world units) below
/// the highest cell within `radius` cells (a disc) takes that height. Dense
/// matching often loses the top rim of a near-vertical face, so the gap
/// fills from the foot of the face and a crest reads metres low; a DSM is
/// the top surface, so the rim height wins. Gentle slopes (less than
/// `threshold` of rise over `radius` cells) are untouched. Returns the cells
/// raised.
pub fn close_cliffs(dsm: &mut Dsm, radius: usize, threshold: f64) -> usize {
    let (w, h) = (dsm.grid.width, dsm.grid.height);
    let rad = radius as i64;
    let src = &dsm.heights;
    let raised: Vec<(usize, f32)> = (0..h)
        .into_par_iter()
        .flat_map_iter(|r| {
            (0..w).filter_map(move |c| {
                let v = src[r * w + c];
                if !v.is_finite() {
                    return None;
                }
                let mut top = v;
                for dr in -rad..=rad {
                    for dc in -rad..=rad {
                        let (rr, cc) = (r as i64 + dr, c as i64 + dc);
                        if dr * dr + dc * dc > rad * rad
                            || rr < 0
                            || cc < 0
                            || rr as usize >= h
                            || cc as usize >= w
                        {
                            continue;
                        }
                        let n = src[rr as usize * w + cc as usize];
                        if n > top {
                            top = n;
                        }
                    }
                }
                ((top - v) as f64 > threshold).then_some((r * w + c, top))
            })
        })
        .collect();
    for &(i, v) in &raised {
        dsm.heights[i] = v;
    }
    raised.len()
}

/// Fill every no-data cell within `max_distance` (world units) of a cell
/// with data, by pull-push interpolation: the grid is averaged down a
/// pyramid until no hole is left, then each level's holes take the coarser
/// level's (bilinearly upsampled) heights. Smooth across wide gaps, exact
/// where there is data. Cells farther from data stay no-data. Returns the
/// cells filled.
pub fn fill_all(dsm: &mut Dsm, max_distance: f64) -> usize {
    let (w, h) = (dsm.grid.width, dsm.grid.height);
    if dsm.valid_cells() == 0 {
        return 0;
    }
    // Distance (in cells) to the nearest data cell: two-pass chamfer.
    let inf = f32::INFINITY;
    let mut dist: Vec<f32> = dsm
        .heights
        .iter()
        .map(|v| if v.is_finite() { 0.0 } else { inf })
        .collect();
    let (a, b) = (1.0f32, std::f32::consts::SQRT_2);
    for r in 0..h {
        for c in 0..w {
            let mut d = dist[r * w + c];
            if c > 0 {
                d = d.min(dist[r * w + c - 1] + a);
            }
            if r > 0 {
                d = d.min(dist[(r - 1) * w + c] + a);
                if c > 0 {
                    d = d.min(dist[(r - 1) * w + c - 1] + b);
                }
                if c + 1 < w {
                    d = d.min(dist[(r - 1) * w + c + 1] + b);
                }
            }
            dist[r * w + c] = d;
        }
    }
    for r in (0..h).rev() {
        for c in (0..w).rev() {
            let mut d = dist[r * w + c];
            if c + 1 < w {
                d = d.min(dist[r * w + c + 1] + a);
            }
            if r + 1 < h {
                d = d.min(dist[(r + 1) * w + c] + a);
                if c + 1 < w {
                    d = d.min(dist[(r + 1) * w + c + 1] + b);
                }
                if c > 0 {
                    d = d.min(dist[(r + 1) * w + c - 1] + b);
                }
            }
            dist[r * w + c] = d;
        }
    }

    // Pull: average valid cells 2x2 down the pyramid.
    let mut levels: Vec<(usize, usize, Vec<f32>)> = vec![(w, h, dsm.heights.clone())];
    loop {
        let (lw, lh, data) = levels.last().unwrap();
        if data.iter().all(|v| v.is_finite()) || (*lw == 1 && *lh == 1) {
            break;
        }
        let (nw, nh) = (lw.div_ceil(2), lh.div_ceil(2));
        let mut next = vec![f32::NAN; nw * nh];
        for r in 0..nh {
            for c in 0..nw {
                let (mut sum, mut n) = (0.0f64, 0);
                for (rr, cc) in [
                    (2 * r, 2 * c),
                    (2 * r, 2 * c + 1),
                    (2 * r + 1, 2 * c),
                    (2 * r + 1, 2 * c + 1),
                ] {
                    if rr < *lh && cc < *lw {
                        let v = data[rr * lw + cc];
                        if v.is_finite() {
                            sum += v as f64;
                            n += 1;
                        }
                    }
                }
                if n > 0 {
                    next[r * nw + c] = (sum / n as f64) as f32;
                }
            }
        }
        levels.push((nw, nh, next));
    }
    // Push: fill each level's holes from the coarser level.
    for level in (0..levels.len() - 1).rev() {
        let (cw, ch, coarse) = {
            let (cw, ch, d) = &levels[level + 1];
            (*cw, *ch, d.clone())
        };
        let (lw, lh, data) = &mut levels[level];
        let sample = |x: f64, y: f64| -> f32 {
            // Bilinear over the coarse cell centres, ignoring NaNs.
            let fx = (x - 0.5).clamp(0.0, (cw - 1) as f64);
            let fy = (y - 0.5).clamp(0.0, (ch - 1) as f64);
            let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
            let (x1, y1) = ((x0 + 1).min(cw - 1), (y0 + 1).min(ch - 1));
            let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
            let mut sum = 0.0;
            let mut wsum = 0.0;
            for (xx, yy, wt) in [
                (x0, y0, (1.0 - tx) * (1.0 - ty)),
                (x1, y0, tx * (1.0 - ty)),
                (x0, y1, (1.0 - tx) * ty),
                (x1, y1, tx * ty),
            ] {
                let v = coarse[yy * cw + xx];
                if v.is_finite() && wt > 0.0 {
                    sum += v as f64 * wt;
                    wsum += wt;
                }
            }
            if wsum > 0.0 {
                (sum / wsum) as f32
            } else {
                f32::NAN
            }
        };
        for r in 0..*lh {
            for c in 0..*lw {
                if !data[r * *lw + c].is_finite() {
                    data[r * *lw + c] = sample((c as f64 + 0.5) / 2.0, (r as f64 + 0.5) / 2.0);
                }
            }
        }
    }
    let max_cells = (max_distance / dsm.grid.resolution) as f32;
    let mut filled = 0;
    let interpolated = &levels[0].2;
    for ((height, d), value) in dsm.heights.iter_mut().zip(&dist).zip(interpolated) {
        if !height.is_finite() && *d <= max_cells && value.is_finite() {
            *height = *value;
            filled += 1;
        }
    }
    filled
}

/// A pinhole view for [`Orthomosaic::add_image`]: COLMAP conventions
/// (world-to-camera `R`, `t`; the upper-left pixel's centre at `(0.5, 0.5)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrthoView {
    pub rotation: Matrix3<f64>,
    pub translation: Vector3<f64>,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub width: usize,
    pub height: usize,
}

impl OrthoView {
    /// Pixel and depth of a world point, `None` behind the camera.
    pub fn project(&self, p: &Vector3<f64>) -> Option<(f64, f64, f64)> {
        let pc = self.rotation * p + self.translation;
        (pc.z > 1e-9).then(|| {
            (
                self.fx * pc.x / pc.z + self.cx,
                self.fy * pc.y / pc.z + self.cy,
                pc.z,
            )
        })
    }

    /// The grid cells `(col0..col1, row0..row1)` the image can see when the
    /// ground lies between heights `low` and `high`: its border rays cut
    /// with both planes. `None` when a border ray does not point down to
    /// them (an oblique view reaching the horizon): then the whole grid.
    pub fn footprint(&self, grid: &Grid, low: f64, high: f64) -> Option<[usize; 4]> {
        let rt = self.rotation.transpose();
        let center = -(rt * self.translation);
        let (w, h) = (self.width as f64, self.height as f64);
        let mut xs = (f64::INFINITY, f64::NEG_INFINITY);
        let mut ys = (f64::INFINITY, f64::NEG_INFINITY);
        let steps = 8;
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            for (u, v) in [(t * w, 0.0), (t * w, h), (0.0, t * h), (w, t * h)] {
                let d = rt * Vector3::new((u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0);
                for z in [low, high] {
                    let s = (z - center.z) / d.z;
                    if !(s.is_finite() && s > 0.0) {
                        return None;
                    }
                    let p = center + d * s;
                    xs = (xs.0.min(p.x), xs.1.max(p.x));
                    ys = (ys.0.min(p.y), ys.1.max(p.y));
                }
            }
        }
        let margin = 2.0 * grid.resolution;
        let c0 = ((xs.0 - margin - grid.min_x) / grid.resolution)
            .floor()
            .max(0.0) as usize;
        let c1 = (((xs.1 + margin - grid.min_x) / grid.resolution)
            .ceil()
            .max(0.0) as usize)
            .min(grid.width);
        let r0 = ((grid.max_y - ys.1 - margin) / grid.resolution)
            .floor()
            .max(0.0) as usize;
        let r1 = (((grid.max_y - ys.0 + margin) / grid.resolution)
            .ceil()
            .max(0.0) as usize)
            .min(grid.height);
        Some([c0, c1.max(c0), r0, r1.max(r0)])
    }

    /// Camera centre in world coordinates.
    pub fn center(&self) -> Vector3<f64> {
        -(self.rotation.transpose() * self.translation)
    }

    /// Angle between the optical axis and straight down, in degrees.
    pub fn tilt_deg(&self) -> f64 {
        let axis = self.rotation.transpose() * Vector3::z();
        (-axis.z).clamp(-1.0, 1.0).acos().to_degrees()
    }

    /// Pixels per cell area of the DSM at cell `(c, r)` (surface point `p`,
    /// at `depth`): `fx fy cos θ / depth² × resolution²`, `θ` between the
    /// ray and the DSM's normal there. 1 is one pixel per cell.
    fn surface_density(&self, dsm: &Dsm, c: usize, r: usize, depth: f64, p: &Vector3<f64>) -> f64 {
        let g = &dsm.grid;
        let at = |cc: i64, rr: i64| -> Option<f64> {
            if cc < 0 || rr < 0 || cc as usize >= g.width || rr as usize >= g.height {
                return None;
            }
            let h = dsm.height(cc as usize, rr as usize);
            h.is_finite().then_some(f64::from(h))
        };
        let (ci, ri) = (c as i64, r as i64);
        let h0 = f64::from(dsm.height(c, r));
        let slope = |a: Option<f64>, b: Option<f64>, step: f64| match (a, b) {
            (Some(a), Some(b)) => (b - a) / (2.0 * step),
            (Some(a), None) => (h0 - a) / step,
            (None, Some(b)) => (b - h0) / step,
            (None, None) => 0.0,
        };
        // Columns grow with X, rows grow towards -Y.
        let gx = slope(at(ci - 1, ri), at(ci + 1, ri), g.resolution);
        let gy = -slope(at(ci, ri - 1), at(ci, ri + 1), g.resolution);
        let normal = Vector3::new(-gx, -gy, 1.0).normalize();
        let ray = (self.center() - p).normalize();
        let cos = normal.dot(&ray).max(0.0);
        self.fx * self.fy * cos / (depth * depth) * g.resolution * g.resolution
    }

    /// Image-centre weight in `[0, 1]`: 1 at the principal point, 0 at the
    /// corners, falling as `(1 - r²)^power` with `r` the normalised radius.
    fn weight(&self, u: f64, v: f64, power: f64) -> f64 {
        let dx = (u - self.cx) / (self.width as f64 * 0.5);
        let dy = (v - self.cy) / (self.height as f64 * 0.5);
        let r2 = (dx * dx + dy * dy) / 2.0;
        (1.0 - r2).max(0.0).powf(power)
    }
}

/// How the visible images of a cell are combined.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OrthoBlend {
    /// The weighted mean of every image that sees the cell, with the
    /// image-centre weight raised to this power (higher: sharper, closer
    /// to [`OrthoBlend::Best`]).
    Weighted { power: f64 },
    /// The single image with the highest image-centre weight (sharp, with
    /// seams).
    Best,
}

impl Default for OrthoBlend {
    fn default() -> Self {
        Self::Weighted { power: 4.0 }
    }
}

/// Options of [`Orthomosaic`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrthoOptions {
    pub blend: OrthoBlend,
    /// A cell is visible in an image when its depth is within this relative
    /// tolerance of the DSM's z-buffer there (plus two cells' size).
    pub occlusion_tolerance: f64,
    /// Skip the occlusion test (a plain, not "true", ortho).
    pub no_occlusion: bool,
    /// Weight each sample also by the image's resolution on the surface,
    /// raised to this power: pixels per cell area, `fx fy cos θ / depth²`
    /// with `θ` the angle between the viewing ray and the DSM's normal.
    /// Oblique views and the far side of a block then give way to the
    /// views that see the cell sharpest. 0 (the default) leaves the
    /// image-centre weight alone.
    pub resolution_weight: f64,
}

impl Default for OrthoOptions {
    fn default() -> Self {
        Self {
            blend: OrthoBlend::default(),
            occlusion_tolerance: 0.01,
            no_occlusion: false,
            resolution_weight: 0.0,
        }
    }
}

/// An orthomosaic being accumulated over a DSM, one image at a time.
pub struct Orthomosaic<'a> {
    dsm: &'a Dsm,
    height_range: Option<(f64, f64)>,
    options: OrthoOptions,
    channels: usize,
    sum: Vec<f32>,
    weight: Vec<f32>,
    /// For cells no image sees unoccluded: the most central image's sample
    /// regardless of occlusion, and its weight.
    fallback: Vec<f32>,
    fallback_weight: Vec<f32>,
}

impl<'a> Orthomosaic<'a> {
    /// `channels` is 1 (grey) or 3 (RGB): the images added must match.
    pub fn new(dsm: &'a Dsm, channels: usize, options: OrthoOptions) -> Self {
        let n = dsm.grid.len();
        Self {
            dsm,
            height_range: dsm.height_range(),
            options,
            channels,
            sum: vec![0.0; n * channels],
            weight: vec![0.0; n],
            fallback: vec![0.0; n * channels],
            fallback_weight: vec![0.0; n],
        }
    }

    /// The DSM rendered into `view`: the nearest depth per pixel. Each
    /// cell is splatted over the pixels its footprint covers.
    fn z_buffer(&self, view: &OrthoView, cells: [usize; 4]) -> Vec<f32> {
        let g = &self.dsm.grid;
        let mut z = vec![f32::INFINITY; view.width * view.height];
        let half = g.resolution * 0.5;
        for r in cells[2]..cells[3] {
            for c in cells[0]..cells[1] {
                let h = self.dsm.height(c, r);
                if !h.is_finite() {
                    continue;
                }
                let (x, y) = g.cell_center(c, r);
                // The cell's top and its sides down to the lowest 4-neighbour:
                // a step in the DSM is a wall that hides what is behind it.
                let mut low = h;
                for (dc, dr) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
                    let (cc, rr) = (c as i64 + dc, r as i64 + dr);
                    if cc >= 0 && rr >= 0 && (cc as usize) < g.width && (rr as usize) < g.height {
                        let n = self.dsm.height(cc as usize, rr as usize);
                        if n.is_finite() {
                            low = low.min(n);
                        }
                    }
                }
                let mut umin = f64::INFINITY;
                let mut umax = f64::NEG_INFINITY;
                let mut vmin = f64::INFINITY;
                let mut vmax = f64::NEG_INFINITY;
                let mut depth = f64::INFINITY;
                let mut ok = true;
                for (dx, dy, z) in [
                    (-half, -half, h),
                    (half, -half, h),
                    (-half, half, h),
                    (half, half, h),
                    (-half, -half, low),
                    (half, -half, low),
                    (-half, half, low),
                    (half, half, low),
                ] {
                    match view.project(&Vector3::new(x + dx, y + dy, z as f64)) {
                        Some((u, v, d)) => {
                            umin = umin.min(u);
                            umax = umax.max(u);
                            vmin = vmin.min(v);
                            vmax = vmax.max(v);
                            depth = depth.min(d);
                        }
                        None => ok = false,
                    }
                }
                if !ok || umax < 0.0 || vmax < 0.0 {
                    continue;
                }
                let (u0, u1) = (umin.floor().max(0.0) as usize, umax.ceil() as usize);
                let (v0, v1) = (vmin.floor().max(0.0) as usize, vmax.ceil() as usize);
                if u0 >= view.width || v0 >= view.height || u1 - u0 > 256 || v1 - v0 > 256 {
                    continue;
                }
                for v in v0..v1.min(view.height) {
                    for u in u0..u1.min(view.width) {
                        let slot = &mut z[v * view.width + u];
                        *slot = slot.min(depth as f32);
                    }
                }
            }
        }
        z
    }

    /// Drape one image (`pixels`: row-major, `channels` bytes per pixel,
    /// `view.width × view.height`) over the DSM.
    pub fn add_image(&mut self, view: &OrthoView, pixels: &[u8]) {
        assert_eq!(pixels.len(), view.width * view.height * self.channels);
        let g = self.dsm.grid;
        let Some((low, high)) = self.height_range else {
            return;
        };
        let cells = view
            .footprint(&g, low, high)
            .unwrap_or([0, g.width, 0, g.height]);
        if cells[0] >= cells[1] || cells[2] >= cells[3] {
            return;
        }
        let zbuf = (!self.options.no_occlusion).then(|| self.z_buffer(view, cells));
        let channels = self.channels;
        let options = self.options;
        let dsm = self.dsm;
        let tol_abs = 2.0 * g.resolution;
        self.sum
            .par_chunks_mut(g.width * channels)
            .zip(self.weight.par_chunks_mut(g.width))
            .zip(
                self.fallback
                    .par_chunks_mut(g.width * channels)
                    .zip(self.fallback_weight.par_chunks_mut(g.width)),
            )
            .enumerate()
            .skip(cells[2])
            .take(cells[3] - cells[2])
            .for_each(
                |(r, ((sum_row, weight_row), (fallback_row, fallback_weight_row)))| {
                    for c in cells[0]..cells[1] {
                        let h = dsm.height(c, r);
                        if !h.is_finite() {
                            continue;
                        }
                        let (x, y) = g.cell_center(c, r);
                        let Some((u, v, depth)) = view.project(&Vector3::new(x, y, h as f64))
                        else {
                            continue;
                        };
                        // Bilinear sampling needs the four pixel centres around (u, v).
                        let (fu, fv) = (u - 0.5, v - 0.5);
                        if fu < 0.0
                            || fv < 0.0
                            || fu >= (view.width - 1) as f64
                            || fv >= (view.height - 1) as f64
                        {
                            continue;
                        }
                        let (u0, v0) = (fu.floor() as usize, fv.floor() as usize);
                        let (tu, tv) = ((fu - u0 as f64) as f32, (fv - v0 as f64) as f32);
                        let px = |uu: usize, vv: usize, k: usize| {
                            pixels[(vv * view.width + uu) * channels + k] as f32
                        };
                        let sample = |k: usize| {
                            px(u0, v0, k) * (1.0 - tu) * (1.0 - tv)
                                + px(u0 + 1, v0, k) * tu * (1.0 - tv)
                                + px(u0, v0 + 1, k) * (1.0 - tu) * tv
                                + px(u0 + 1, v0 + 1, k) * tu * tv
                        };
                        if let Some(z) = zbuf.as_ref() {
                            let near = z[(v as usize) * view.width + u as usize] as f64;
                            if depth > near * (1.0 + options.occlusion_tolerance) + tol_abs {
                                let w = view.weight(u, v, 1.0) as f32;
                                if w > fallback_weight_row[c] {
                                    fallback_weight_row[c] = w;
                                    for k in 0..channels {
                                        fallback_row[c * channels + k] = sample(k);
                                    }
                                }
                                continue;
                            }
                        }
                        let (power, best) = match options.blend {
                            OrthoBlend::Weighted { power } => (power, false),
                            OrthoBlend::Best => (1.0, true),
                        };
                        let mut w = view.weight(u, v, power);
                        if options.resolution_weight > 0.0 && w > 0.0 {
                            w *= view
                                .surface_density(dsm, c, r, depth, &Vector3::new(x, y, h as f64))
                                .powf(options.resolution_weight);
                        }
                        let w = w as f32;
                        if w <= 0.0 || (best && w <= weight_row[c]) {
                            continue;
                        }
                        for k in 0..channels {
                            let value = sample(k);
                            let slot = &mut sum_row[c * channels + k];
                            if best {
                                *slot = value * w;
                            } else {
                                *slot += value * w;
                            }
                        }
                        if best {
                            weight_row[c] = w;
                        } else {
                            weight_row[c] += w;
                        }
                    }
                },
            );
    }

    /// The mosaic as 8-bit pixels with an alpha channel (`channels + 1`
    /// bytes per cell, alpha 0 where no image covers the cell). A cell that
    /// every covering image sees occluded (a DSM error, or ground truly
    /// hidden from all) takes its most central image's sample.
    pub fn finish(&self) -> Vec<u8> {
        let ch = self.channels;
        let mut out = vec![0u8; self.weight.len() * (ch + 1)];
        out.par_chunks_mut(ch + 1).enumerate().for_each(|(i, px)| {
            let w = self.weight[i];
            if w > 0.0 {
                for (k, out) in px[..ch].iter_mut().enumerate() {
                    *out = (self.sum[i * ch + k] / w).round().clamp(0.0, 255.0) as u8;
                }
                px[ch] = 255;
            } else if self.fallback_weight[i] > 0.0 {
                for (k, out) in px[..ch].iter_mut().enumerate() {
                    *out = self.fallback[i * ch + k].round().clamp(0.0, 255.0) as u8;
                }
                px[ch] = 255;
            }
        });
        out
    }

    /// Cells seen unoccluded by at least one image.
    pub fn covered_cells(&self) -> usize {
        self.weight.iter().filter(|w| **w > 0.0).count()
    }

    /// Cells only covered through the occlusion fallback of [`Self::finish`].
    pub fn fallback_cells(&self) -> usize {
        self.weight
            .iter()
            .zip(&self.fallback_weight)
            .filter(|(w, f)| **w <= 0.0 && **f > 0.0)
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_maps_cells_both_ways() {
        let g = Grid::covering(10.2, 20.1, 13.9, 22.0, 0.5);
        assert_eq!((g.min_x, g.max_y), (10.0, 22.0));
        assert_eq!(g.cell_of(10.2, 21.9), Some((0, 0)));
        let (x, y) = g.cell_center(3, 2);
        assert_eq!(g.cell_of(x, y), Some((3, 2)));
        assert!(g.cell_of(13.9, 20.1).is_some());
        assert_eq!(g.cell_of(9.9, 21.0), None);
    }

    #[test]
    fn dsm_takes_the_median_and_max() {
        let g = Grid::covering(0.0, 0.0, 1.9, 0.9, 1.0);
        let pts = [
            [0.5, 0.5, 1.0],
            [0.5, 0.5, 5.0],
            [0.5, 0.5, 2.0],
            [1.5, 0.5, 7.0],
            [1.5, 0.5, 9.0],
        ];
        let med = dsm_from_points(g, &pts, CellStatistic::Median, 1);
        let max = dsm_from_points(g, &pts, CellStatistic::Max, 1);
        let (c0, r0) = g.cell_of(0.5, 0.5).unwrap();
        let (c1, _) = g.cell_of(1.5, 0.5).unwrap();
        assert_eq!(med.height(c0, r0), 2.0);
        assert_eq!(med.height(c1, r0), 8.0);
        assert_eq!(max.height(c0, r0), 5.0);
        let three = dsm_from_points(g, &pts, CellStatistic::Median, 3);
        assert!(three.height(c1, r0).is_nan());
    }

    #[test]
    fn fills_small_holes_only() {
        let g = Grid::covering(0.0, 0.0, 9.5, 9.5, 1.0);
        let mut dsm = Dsm {
            grid: g,
            heights: vec![1.0; g.len()],
        };
        dsm.heights[5 * g.width + 5] = f32::NAN;
        for r in 0..g.height {
            dsm.heights[r * g.width] = f32::NAN; // a whole empty column
        }
        let filled = fill_holes(&mut dsm, 1, 5);
        assert_eq!(filled, 1);
        assert_eq!(dsm.height(5, 5), 1.0);
        assert!(dsm.height(0, 4).is_nan());
    }

    #[test]
    fn removes_a_spike() {
        let g = Grid::covering(0.0, 0.0, 9.5, 9.5, 1.0);
        let mut dsm = Dsm {
            grid: g,
            heights: vec![10.0; g.len()],
        };
        dsm.heights[4 * g.width + 4] = 30.0;
        dsm.heights[2 * g.width + 2] = 10.4;
        assert_eq!(remove_spikes(&mut dsm, 2, 1.0), 1);
        assert!(dsm.height(4, 4).is_nan());
        assert_eq!(dsm.height(2, 2), 10.4);
    }

    #[test]
    fn fills_only_empty_cells_from_another_dsm() {
        let g = Grid::covering(0.0, 0.0, 3.5, 0.5, 1.0);
        let mut dsm = Dsm {
            grid: g,
            heights: vec![1.0, f32::NAN, f32::NAN, 4.0],
        };
        let other = Dsm {
            grid: g,
            heights: vec![9.0, 2.0, f32::NAN, 9.0],
        };
        assert_eq!(fill_from(&mut dsm, &other), 1);
        assert_eq!(dsm.heights[..2], [1.0, 2.0]);
        assert!(dsm.heights[2].is_nan());
        assert_eq!(dsm.heights[3], 4.0);
    }

    #[test]
    fn closes_a_cliff_but_not_a_slope() {
        // A 3 m step at column 10, a gentle ramp elsewhere.
        let g = Grid::covering(0.0, 0.0, 19.5, 9.5, 1.0);
        let mut heights = vec![0.0f32; g.len()];
        for r in 0..g.height {
            for c in 0..g.width {
                heights[r * g.width + c] = if c >= 10 { 3.0 } else { 0.1 * c as f32 };
            }
        }
        let mut dsm = Dsm { grid: g, heights };
        let raised = close_cliffs(&mut dsm, 2, 1.0);
        assert_eq!(raised, 2 * g.height);
        assert_eq!(dsm.height(8, 5), 3.0);
        assert_eq!(dsm.height(9, 5), 3.0);
        assert!((dsm.height(7, 5) - 0.7).abs() < 1e-6);
        assert_eq!(dsm.height(15, 5), 3.0);
    }

    #[test]
    fn fills_wide_gaps_near_data_only() {
        // A plane z = x with a 6-cell gap, and a far empty margin.
        let g = Grid::covering(0.0, 0.0, 39.5, 9.5, 1.0);
        let mut heights = vec![f32::NAN; g.len()];
        for r in 0..g.height {
            for c in 0..20 {
                if !(8..14).contains(&c) {
                    let (x, _) = g.cell_center(c, r);
                    heights[r * g.width + c] = x as f32;
                }
            }
        }
        let mut dsm = Dsm { grid: g, heights };
        let filled = fill_all(&mut dsm, 5.0);
        assert!(filled > 0);
        for c in 8..14 {
            let (x, _) = g.cell_center(c, 5);
            let v = dsm.height(c, 5);
            assert!(v.is_finite() && (v as f64 - x).abs() < 3.0, "{c}: {v}");
        }
        assert!(dsm.height(22, 5).is_finite(), "3 cells from data");
        assert!(dsm.height(30, 5).is_nan(), "11 cells from data");
    }

    fn nadir_view(cx_world: f64, cy_world: f64, altitude: f64) -> OrthoView {
        // Camera looking straight down: x east, y south, z down.
        let rotation = Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
        let center = Vector3::new(cx_world, cy_world, altitude);
        OrthoView {
            rotation,
            translation: -(rotation * center),
            fx: 100.0,
            fy: 100.0,
            cx: 50.0,
            cy: 50.0,
            width: 100,
            height: 100,
        }
    }

    #[test]
    fn drapes_an_image_onto_flat_ground() {
        let g = Grid::covering(-2.0, -2.0, 2.0, 2.0, 0.1);
        let dsm = Dsm {
            grid: g,
            heights: vec![0.0; g.len()],
        };
        let view = nadir_view(0.0, 0.0, 10.0);
        // A horizontal ramp: pixel value = u.
        let pixels: Vec<u8> = (0..100 * 100).map(|i| (i % 100) as u8).collect();
        let mut ortho = Orthomosaic::new(&dsm, 1, OrthoOptions::default());
        ortho.add_image(&view, &pixels);
        let out = ortho.finish();
        // World x maps to u = 10 x + 50 (pixel centre convention): the
        // ramp's value at pixel centre u is u - 0.5.
        let (c, r) = g.cell_of(0.55, 1.05).unwrap();
        let (x, _) = g.cell_center(c, r);
        let expected = 10.0 * x + 50.0 - 0.5;
        assert!((out[(r * g.width + c) * 2] as f64 - expected).abs() <= 1.0);
        assert_eq!(out[(r * g.width + c) * 2 + 1], 255);
        assert_eq!(ortho.covered_cells(), g.len());
    }

    #[test]
    fn hides_ground_behind_a_wall() {
        // A 5 m wall at x in [0.5, 0.7]. A camera west of it cannot see the
        // ground just east of the wall; a camera east of it can.
        let g = Grid::covering(-2.0, -2.0, 2.0, 2.0, 0.1);
        let mut heights = vec![0.0f32; g.len()];
        for r in 0..g.height {
            for c in 0..g.width {
                let (x, _) = g.cell_center(c, r);
                if (0.5..0.7).contains(&x) {
                    heights[r * g.width + c] = 5.0;
                }
            }
        }
        let dsm = Dsm { grid: g, heights };
        let west = nadir_view(-1.5, 0.0, 10.0);
        let east = nadir_view(2.5, 0.0, 10.0);
        let (c_hidden, r) = g.cell_of(0.85, 0.0).unwrap();
        let at = |out: &[u8]| out[(r * g.width + c_hidden) * 2];

        // West alone: occluded, filled by the fallback (its own sample).
        let mut ortho = Orthomosaic::new(&dsm, 1, OrthoOptions::default());
        ortho.add_image(&west, &vec![200u8; 100 * 100]);
        assert!(ortho.fallback_cells() > 0);
        assert_eq!(at(&ortho.finish()), 200);

        // With the east image: the cell takes only the image that sees it.
        ortho.add_image(&east, &vec![100u8; 100 * 100]);
        assert_eq!(at(&ortho.finish()), 100, "occluded image left out");
        let mut plain = Orthomosaic::new(
            &dsm,
            1,
            OrthoOptions {
                no_occlusion: true,
                ..OrthoOptions::default()
            },
        );
        plain.add_image(&west, &vec![200u8; 100 * 100]);
        plain.add_image(&east, &vec![100u8; 100 * 100]);
        let blended = at(&plain.finish());
        assert!(
            blended > 100 && blended < 200,
            "without the test both blend: {blended}"
        );
    }

    #[test]
    fn footprint_bounds_what_the_image_sees() {
        let g = Grid::covering(-20.0, -20.0, 20.0, 20.0, 0.1);
        let view = nadir_view(0.0, 0.0, 10.0);
        // Half-width 5 m on the ground at 10 m with f = 100 px, 100 px wide.
        let [c0, c1, r0, r1] = view.footprint(&g, 0.0, 0.0).unwrap();
        let (x0, _) = g.cell_center(c0, 0);
        let (x1, _) = g.cell_center(c1 - 1, 0);
        assert!(
            (x0 + 5.2).abs() < 0.2 && (x1 - 5.2).abs() < 0.2,
            "{x0} {x1}"
        );
        assert!(r1 - r0 == c1 - c0);
        // Higher ground is seen over a smaller area.
        let high = view.footprint(&g, 5.0, 5.0).unwrap();
        assert!(high[1] - high[0] < c1 - c0);
    }

    #[test]
    fn samples_the_dsm_bilinearly() {
        let g = Grid::covering(0.0, 0.0, 1.9, 1.9, 1.0);
        let mut dsm = Dsm {
            grid: g,
            heights: vec![0.0; g.len()],
        };
        let (c, r) = g.cell_of(1.5, 1.5).unwrap();
        dsm.heights[r * g.width + c] = 4.0;
        assert!((dsm.sample(1.0, 1.0).unwrap() - 1.0).abs() < 1e-9);
        assert!((dsm.sample(1.5, 1.5).unwrap() - 4.0).abs() < 1e-9);
    }
}
