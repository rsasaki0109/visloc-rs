//! Rasters from a fused point cloud: a digital elevation model (the top
//! surface over a ground plane, [`dem`]) and an orthophoto (the photos
//! sampled at that surface, seen straight down, [`orthophoto`]), as
//! photogrammetry tools make for aerial and drone sets.
//!
//! [`GroundFrame`] says how the raster sits in the model. Guessed from the
//! photos it keeps the model's units (an SfM model's scale is arbitrary);
//! fitted to their GNSS fixes ([`crate::georeference`]) it is the UTM grid
//! in metres, and the rasters are georeferenced.

use nalgebra::Vector3;

use crate::balance::{self, Coarse};
use crate::fusion::FusedPoint;
use crate::geotiff::{geotiff, Samples};
use crate::workspace::View;

/// A ground plane: `east` and `north` span it, `up` is its normal
/// (right-handed: `east x north = up`), all unit vectors in the model's
/// frame; raster coordinates are offsets from `origin` along them, times
/// `scale` (ground units per model unit).
#[derive(Debug, Clone, PartialEq)]
pub struct GroundFrame {
    pub origin: Vector3<f64>,
    pub east: Vector3<f64>,
    pub north: Vector3<f64>,
    pub up: Vector3<f64>,
    pub scale: f64,
    /// Where the ground coordinates lie on the map, when that is known.
    pub crs: Option<Crs>,
}

/// A projected coordinate system in metres, and the coordinates in it of a
/// [`GroundFrame`]'s origin (`up` is the fixes' altitude).
#[derive(Debug, Clone, PartialEq)]
pub struct Crs {
    pub epsg: u32,
    pub east: f64,
    pub north: f64,
    pub up: f64,
}

impl GroundFrame {
    /// The frame the photos suggest. When they mostly look the same way
    /// (a drone's nadir or oblique set: the mean viewing direction at least
    /// 0.7 long), up is against it; otherwise (photos taken upright, around
    /// a scene) up is against the photos' mean image-down direction. East is
    /// the photos' mean image-right direction in the plane. The origin is
    /// the mean camera centre, dropped along up to the lowest centre.
    pub fn from_views(views: &[View]) -> Option<Self> {
        if views.is_empty() {
            return None;
        }
        let n = views.len() as f64;
        let mean_row = |row: usize| -> Vector3<f64> {
            views
                .iter()
                .map(|v| v.rotation.row(row).transpose())
                .sum::<Vector3<f64>>()
                / n
        };
        let forward = mean_row(2);
        let up = if forward.norm() >= 0.7 {
            -forward
        } else {
            -mean_row(1)
        };
        let up = up.try_normalize(1e-9)?;
        Some(Self::with_up(views, up))
    }

    /// The frame with a given `up` (e.g. from GNSS), east as in
    /// [`GroundFrame::from_views`].
    pub fn with_up(views: &[View], up: Vector3<f64>) -> Self {
        let up = up.normalize();
        let right: Vector3<f64> = views.iter().map(|v| v.rotation.row(0).transpose()).sum();
        let east = (right - up * up.dot(&right))
            .try_normalize(1e-9)
            .unwrap_or_else(|| {
                // Any direction in the plane.
                let axis = if up.x.abs() < 0.9 {
                    Vector3::x()
                } else {
                    Vector3::y()
                };
                (axis - up * up.dot(&axis)).normalize()
            });
        let north = up.cross(&east);
        let centres: Vec<Vector3<f64>> = views.iter().map(View::center).collect();
        let mean = centres.iter().sum::<Vector3<f64>>() / centres.len().max(1) as f64;
        let lowest = centres
            .iter()
            .map(|c| c.dot(&up))
            .fold(f64::INFINITY, f64::min);
        let origin = if lowest.is_finite() {
            mean - up * (mean.dot(&up) - lowest)
        } else {
            Vector3::zeros()
        };
        Self {
            origin,
            east,
            north,
            up,
            scale: 1.0,
            crs: None,
        }
    }

    /// `(east, north, up)` coordinates of a model point.
    pub fn to_ground(&self, p: &Vector3<f64>) -> Vector3<f64> {
        let d = (p - self.origin) * self.scale;
        Vector3::new(d.dot(&self.east), d.dot(&self.north), d.dot(&self.up))
    }

    /// The model point at ground coordinates `(east, north, up)`.
    pub fn to_model(&self, g: &Vector3<f64>) -> Vector3<f64> {
        self.origin + (self.east * g.x + self.north * g.y + self.up * g.z) / self.scale
    }
}

/// How the rasters are made.
#[derive(Debug, Clone)]
pub struct RasterOptions {
    /// The DEM's cell size in ground units; `None` picks one from the point
    /// density (about two points per cell), then grows it to keep within
    /// `max_size`.
    pub cell_size: Option<f64>,
    /// The most cells along either side of the DEM.
    pub max_size: usize,
    /// The extent: these quantiles of the points' ground coordinates on
    /// either side (so stray points do not stretch it).
    pub bounds_quantile: f64,
    /// A cell's height: this quantile of its points' heights (the top
    /// surface, a few stray points above it aside).
    pub top_quantile: f64,
    /// A cell more than this many cell sizes off the median of its
    /// neighbours takes that median.
    pub spike_cells: f64,
    /// Holes up to this many cells from data are filled from their
    /// neighbours.
    pub fill_cells: usize,
    /// Orthophoto pixels per DEM cell along each side.
    pub ortho_scale: usize,
    /// A view sees a surface point when its fused depth there is within
    /// this fraction of the point's depth.
    pub max_relative_depth_diff: f64,
    /// Even out the photos' exposures in the orthophoto and blend their
    /// coarse colours across its seams.
    pub balance_colours: bool,
}

impl Default for RasterOptions {
    fn default() -> Self {
        Self {
            cell_size: None,
            max_size: 2048,
            bounds_quantile: 0.005,
            top_quantile: 0.9,
            spike_cells: 3.0,
            fill_cells: 4,
            ortho_scale: 2,
            max_relative_depth_diff: 0.02,
            balance_colours: true,
        }
    }
}

/// A digital elevation model: heights along `frame.up` on a grid in the
/// ground plane, row-major from the north-west corner (rows go south,
/// columns east). Cell `(col, row)` covers east `[west + col * cell_size,
/// west + (col + 1) * cell_size)` and north `[north - (row + 1) *
/// cell_size, north - row * cell_size)`. `NaN` is no data.
#[derive(Debug, Clone)]
pub struct Dem {
    pub frame: GroundFrame,
    pub cell_size: f64,
    pub width: usize,
    pub height: usize,
    /// East coordinate of the west edge.
    pub west: f64,
    /// North coordinate of the north edge.
    pub north: f64,
    pub heights: Vec<f32>,
}

/// The value at quantile `q` of `values` (sorted in place).
fn quantile(values: &mut [f64], q: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    values[((q.clamp(0.0, 1.0) * (values.len() - 1) as f64).round()) as usize]
}

/// The DEM of `points` over `frame`'s ground plane; `None` without points.
pub fn dem(points: &[FusedPoint], frame: &GroundFrame, options: &RasterOptions) -> Option<Dem> {
    if points.is_empty() {
        return None;
    }
    let ground: Vec<Vector3<f64>> = points
        .iter()
        .map(|p| frame.to_ground(&Vector3::from(p.position).cast()))
        .collect();
    let q = options.bounds_quantile;
    let (mut xs, mut ys): (Vec<f64>, Vec<f64>) = ground.iter().map(|g| (g.x, g.y)).unzip();
    let (x0, x1) = (quantile(&mut xs, q), quantile(&mut xs, 1.0 - q));
    let (y0, y1) = (quantile(&mut ys, q), quantile(&mut ys, 1.0 - q));
    let (span_x, span_y) = ((x1 - x0).max(1e-9), (y1 - y0).max(1e-9));
    let max_size = options.max_size.max(1) as f64;
    let cell_size = options
        .cell_size
        .unwrap_or_else(|| (2.0 * span_x * span_y / points.len() as f64).sqrt())
        .max(span_x.max(span_y) / max_size);
    let width = ((span_x / cell_size).ceil() as usize).max(1);
    let height = ((span_y / cell_size).ceil() as usize).max(1);

    // (cell, height) of the points inside, grouped by cell.
    let mut cells: Vec<(usize, f64)> = ground
        .iter()
        .filter_map(|g| {
            let col = ((g.x - x0) / cell_size).floor();
            let row = ((y1 - g.y) / cell_size).floor();
            (col >= 0.0 && row >= 0.0 && (col as usize) < width && (row as usize) < height)
                .then(|| (row as usize * width + col as usize, g.z))
        })
        .collect();
    cells.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut heights = vec![f32::NAN; width * height];
    let mut start = 0;
    while start < cells.len() {
        let cell = cells[start].0;
        let end = start + cells[start..].iter().take_while(|c| c.0 == cell).count();
        let k =
            ((options.top_quantile.clamp(0.0, 1.0) * (end - start - 1) as f64).round()) as usize;
        heights[cell] = cells[start + k].1 as f32;
        start = end;
    }
    let mut dem = Dem {
        frame: frame.clone(),
        cell_size,
        width,
        height,
        west: x0,
        north: y1,
        heights,
    };
    dem.despike(options.spike_cells * cell_size);
    dem.fill(options.fill_cells);
    Some(dem)
}

impl Dem {
    /// The valid heights among the 8 neighbours of `(col, row)` and itself.
    fn neighbourhood(&self, col: usize, row: usize, out: &mut Vec<f32>) {
        out.clear();
        for r in row.saturating_sub(1)..=(row + 1).min(self.height - 1) {
            for c in col.saturating_sub(1)..=(col + 1).min(self.width - 1) {
                let h = self.heights[r * self.width + c];
                if !h.is_nan() {
                    out.push(h);
                }
            }
        }
    }

    /// Cells further than `threshold` from the median of their 3 x 3
    /// neighbourhood (at least 5 valid cells) take that median.
    fn despike(&mut self, threshold: f64) {
        let mut out = self.heights.clone();
        let mut near = Vec::with_capacity(9);
        for row in 0..self.height {
            for col in 0..self.width {
                let i = row * self.width + col;
                if self.heights[i].is_nan() {
                    continue;
                }
                self.neighbourhood(col, row, &mut near);
                if near.len() < 5 {
                    continue;
                }
                near.sort_by(f32::total_cmp);
                let median = near[near.len() / 2];
                if f64::from((self.heights[i] - median).abs()) > threshold {
                    out[i] = median;
                }
            }
        }
        self.heights = out;
    }

    /// `rounds` times, each empty cell with at least 3 valid neighbours
    /// takes their mean, so holes up to `rounds` cells from data close and
    /// the area outside the data stays empty.
    fn fill(&mut self, rounds: usize) {
        let mut near = Vec::with_capacity(9);
        for _ in 0..rounds {
            let mut out = self.heights.clone();
            let mut changed = false;
            for row in 0..self.height {
                for col in 0..self.width {
                    let i = row * self.width + col;
                    if !self.heights[i].is_nan() {
                        continue;
                    }
                    self.neighbourhood(col, row, &mut near);
                    if near.len() >= 3 {
                        out[i] = near.iter().sum::<f32>() / near.len() as f32;
                        changed = true;
                    }
                }
            }
            self.heights = out;
            if !changed {
                break;
            }
        }
    }

    /// The ground coordinates `(east, north)` of the centre of `(col, row)`.
    pub fn cell_centre(&self, col: usize, row: usize) -> (f64, f64) {
        (
            self.west + (col as f64 + 0.5) * self.cell_size,
            self.north - (row as f64 + 0.5) * self.cell_size,
        )
    }

    /// The height at ground coordinates `(east, north)`, bilinear between
    /// cell centres over the valid cells; `None` off the data.
    pub fn height_at(&self, east: f64, north: f64) -> Option<f64> {
        let x = (east - self.west) / self.cell_size - 0.5;
        let y = (self.north - north) / self.cell_size - 0.5;
        let (c0, r0) = (x.floor(), y.floor());
        let (fx, fy) = (x - c0, y - r0);
        let (mut sum, mut weight) = (0.0, 0.0);
        for (dc, dr, w) in [
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ] {
            let (c, r) = (c0 as i64 + dc, r0 as i64 + dr);
            if c < 0 || r < 0 || c as usize >= self.width || r as usize >= self.height {
                continue;
            }
            let h = self.heights[r as usize * self.width + c as usize];
            if !h.is_nan() && w > 0.0 {
                sum += w * f64::from(h);
                weight += w;
            }
        }
        (weight > 1e-6).then(|| sum / weight)
    }

    /// The share of cells with a height.
    pub fn coverage(&self) -> f64 {
        self.heights.iter().filter(|h| !h.is_nan()).count() as f64 / self.heights.len() as f64
    }

    /// The lowest and highest heights, if any.
    pub fn range(&self) -> Option<(f32, f32)> {
        self.heights
            .iter()
            .filter(|h| !h.is_nan())
            .fold(None, |r, &h| match r {
                None => Some((h, h)),
                Some((lo, hi)) => Some((lo.min(h), hi.max(h))),
            })
    }

    /// The map coordinates of ground coordinate 0: the coordinate system's
    /// (east, north, up) where there is one, else 0.
    fn offset(&self) -> (f64, f64, f64) {
        self.frame
            .crs
            .as_ref()
            .map_or((0.0, 0.0, 0.0), |c| (c.east, c.north, c.up))
    }

    /// The DEM as a GeoTIFF (32-bit floats, `NaN` for no data), in the
    /// frame's coordinate system if it has one.
    pub fn geotiff(&self) -> Vec<u8> {
        let (east, north, up) = self.offset();
        let heights: Vec<f32> = self
            .heights
            .iter()
            .map(|&h| (f64::from(h) + up) as f32)
            .collect();
        geotiff(
            self.width,
            self.height,
            &Samples::Float(&heights),
            (east + self.west, north + self.north),
            self.cell_size,
            self.frame.crs.as_ref().map(|c| c.epsg),
        )
    }

    /// The DEM as an ESRI ASCII grid (`.asc`, which GDAL and QGIS read),
    /// `-9999` for no data, in the frame's coordinate system if it has one,
    /// else in ground coordinates (`xllcorner`, `yllcorner`: the south-west
    /// corner's east and north).
    pub fn esri_ascii(&self) -> String {
        use std::fmt::Write;
        let (east, north, up) = self.offset();
        let mut out = format!(
            "ncols {}\nnrows {}\nxllcorner {}\nyllcorner {}\ncellsize {}\nNODATA_value -9999\n",
            self.width,
            self.height,
            east + self.west,
            north + self.north - self.height as f64 * self.cell_size,
            self.cell_size
        );
        for row in self.heights.chunks(self.width) {
            for (k, h) in row.iter().enumerate() {
                if k > 0 {
                    out.push(' ');
                }
                if h.is_nan() {
                    out.push_str("-9999");
                } else {
                    let _ = write!(out, "{:.4}", f64::from(*h) + up);
                }
            }
            out.push('\n');
        }
        out
    }

    /// A shaded relief for viewing: heights as a colour ramp (low blue to
    /// high white), lit from the north-west 45 degrees up, as RGBA (no data
    /// transparent), row-major like the heights.
    pub fn hillshade_rgba(&self) -> Vec<[u8; 4]> {
        let Some((lo, hi)) = self.range() else {
            return vec![[0; 4]; self.heights.len()];
        };
        let span = (hi - lo).max(1e-9);
        let at = |c: i64, r: i64, fallback: f32| -> f32 {
            if c < 0 || r < 0 || c as usize >= self.width || r as usize >= self.height {
                return fallback;
            }
            let h = self.heights[r as usize * self.width + c as usize];
            if h.is_nan() {
                fallback
            } else {
                h
            }
        };
        // Sun from azimuth 315 degrees (north-west), 45 degrees up; x east,
        // y north.
        let (az, alt) = (315f32.to_radians(), 45f32.to_radians());
        let sun = [alt.cos() * az.sin(), alt.cos() * az.cos(), alt.sin()];
        let ramp = [
            (0.0, [40.0, 70.0, 140.0]),
            (0.25, [60.0, 140.0, 120.0]),
            (0.5, [170.0, 190.0, 100.0]),
            (0.75, [190.0, 140.0, 90.0]),
            (1.0, [245.0, 245.0, 245.0]),
        ];
        let colour = |t: f32| -> [f32; 3] {
            let t = t.clamp(0.0, 1.0);
            let k = ramp.iter().position(|&(s, _)| s >= t).unwrap_or(4).max(1);
            let ((s0, c0), (s1, c1)) = (ramp[k - 1], ramp[k]);
            let f = (t - s0) / (s1 - s0);
            [0, 1, 2].map(|i| c0[i] + f * (c1[i] - c0[i]))
        };
        let cell = self.cell_size as f32;
        let mut out = Vec::with_capacity(self.heights.len());
        for r in 0..self.height as i64 {
            for c in 0..self.width as i64 {
                let h = self.heights[r as usize * self.width + c as usize];
                if h.is_nan() {
                    out.push([0, 0, 0, 0]);
                    continue;
                }
                let dzdx = (at(c + 1, r, h) - at(c - 1, r, h)) / (2.0 * cell);
                // Rows go south, so north is row - 1.
                let dzdy = (at(c, r - 1, h) - at(c, r + 1, h)) / (2.0 * cell);
                let n = [-dzdx, -dzdy, 1.0];
                let len = (n[0] * n[0] + n[1] * n[1] + 1.0).sqrt();
                let shade = ((n[0] * sun[0] + n[1] * sun[1] + n[2] * sun[2]) / len).max(0.0);
                let base = colour((h - lo) / span);
                let light = 0.35 + 0.65 * shade;
                let [r8, g8, b8] = base.map(|v| (v * light).round().clamp(0.0, 255.0) as u8);
                out.push([r8, g8, b8, 255]);
            }
        }
        out
    }

    /// How the raster sits in the model, as JSON: the frame's origin and
    /// axes in the model, its scale and coordinate system (`null` when it
    /// is not georeferenced), and in ground coordinates the cell size, the
    /// extent and the height range.
    pub fn metadata_json(&self) -> String {
        let v = |v: &Vector3<f64>| format!("[{}, {}, {}]", v.x, v.y, v.z);
        let (lo, hi) = self.range().unwrap_or((f32::NAN, f32::NAN));
        format!(
            "{{\"origin\": {}, \"east\": {}, \"north\": {}, \"up\": {}, \"scale\": {}, \
             \"crs\": {}, \"cell_size\": {}, \
             \"width\": {}, \"height\": {}, \"west\": {}, \"north_edge\": {}, \
             \"min_height\": {}, \"max_height\": {}, \"coverage\": {:.4}}}",
            v(&self.frame.origin),
            v(&self.frame.east),
            v(&self.frame.north),
            v(&self.frame.up),
            self.frame.scale,
            self.frame.crs.as_ref().map_or_else(
                || "null".to_owned(),
                |c| format!(
                    "{{\"epsg\": {}, \"east\": {}, \"north\": {}, \"up\": {}}}",
                    c.epsg, c.east, c.north, c.up
                )
            ),
            self.cell_size,
            self.width,
            self.height,
            self.west,
            self.north,
            if lo.is_nan() {
                "null".into()
            } else {
                lo.to_string()
            },
            if hi.is_nan() {
                "null".into()
            } else {
                hi.to_string()
            },
            self.coverage()
        )
    }
}

/// An orthophoto: the surface seen straight down, `ortho_scale` pixels per
/// DEM cell along each side, over the DEM's extent, RGBA (no data
/// transparent), row-major from the north-west corner.
#[derive(Debug, Clone)]
pub struct Orthophoto {
    pub width: usize,
    pub height: usize,
    /// Ground units per pixel.
    pub pixel_size: f64,
    pub rgba: Vec<[u8; 4]>,
    /// The view each pixel shows ([`NO_VIEW`] without one).
    pub source: Vec<u32>,
}

/// [`Orthophoto::source`] of a pixel no view shows.
pub const NO_VIEW: u32 = u32::MAX;

impl Orthophoto {
    /// How visible the seams are: the step in brightness (0 to 255) across
    /// each border between two views' areas, averaged along the border (so
    /// the ground's own texture cancels), then its RMS over the borders by
    /// length. Even ground under perfect balancing gives a little over 0,
    /// from the texture. `None` without a border of 30 pixels.
    pub fn seam_step(&self) -> Option<f64> {
        // A pixel either side of the border is left out: resampling mixes.
        const OFF: usize = 2;
        let luma = |i: usize| {
            let [r, g, b, _] = self.rgba[i].map(f64::from);
            0.299 * r + 0.587 * g + 0.114 * b
        };
        let mut borders = std::collections::BTreeMap::<(u32, u32), (f64, f64)>::new();
        let mut add = |i: usize, step: usize| {
            // i - OFF | i || i + 1 | i + 1 + OFF, along either axis.
            let (a, b) = (self.source[i], self.source[i + step]);
            let (near, far) = (i - OFF * step, i + (1 + OFF) * step);
            if a == b || a == NO_VIEW || b == NO_VIEW {
                return;
            }
            if self.source[near] != a || self.source[far] != b {
                return;
            }
            let d = luma(far) - luma(near);
            let e = borders.entry((a.min(b), a.max(b))).or_default();
            e.0 += if a < b { d } else { -d };
            e.1 += 1.0;
        };
        let (w, h) = (self.width, self.height);
        for y in 0..h {
            for x in 0..w {
                if (OFF..w.saturating_sub(1 + OFF)).contains(&x) {
                    add(y * w + x, 1);
                }
                if (OFF..h.saturating_sub(1 + OFF)).contains(&y) {
                    add(y * w + x, w);
                }
            }
        }
        let long = borders.values().filter(|(_, n)| *n >= 30.0);
        let (sum, n) = long.fold((0.0, 0.0), |(s, m), (d, n)| (s + d * d / n, m + n));
        (n > 0.0).then(|| (sum / n).sqrt())
    }

    /// The orthophoto as a GeoTIFF (RGBA), over the extent of `dem`, which
    /// it was made from, in its coordinate system.
    pub fn geotiff(&self, dem: &Dem) -> Vec<u8> {
        let (east, north, _) = dem.offset();
        geotiff(
            self.width,
            self.height,
            &Samples::Rgba(&self.rgba),
            (east + dem.west, north + dem.north),
            self.pixel_size,
            dem.frame.crs.as_ref().map(|c| c.epsg),
        )
    }
}

/// A view that sees a ground point, and how.
struct Sight {
    view: usize,
    x: f64,
    y: f64,
    /// The view's fused depth there agrees (else it has none).
    known: bool,
    /// Cosine between up and the way to the camera.
    cos: f64,
}

/// What [`orthophoto`] looks ground points up in.
struct Sights<'a> {
    dem: &'a Dem,
    views: &'a [View],
    depths: &'a [Vec<f32>],
    centres: Vec<Vector3<f64>>,
    tolerance: f64,
}

impl Sights<'_> {
    /// The views that see the surface at `(east, north)`, into `out`.
    fn at(&self, east: f64, north: f64, out: &mut Vec<Sight>) {
        out.clear();
        let Some(h) = self.dem.height_at(east, north) else {
            return;
        };
        let point = self.dem.frame.to_model(&Vector3::new(east, north, h));
        for (v, view) in self.views.iter().enumerate() {
            let (x, y, z) = view.project(&point);
            if z <= 0.0 || x < 0.0 || y < 0.0 {
                continue;
            }
            let (px, py) = (x as usize, y as usize);
            if px >= view.width || py >= view.height {
                continue;
            }
            let d = self
                .depths
                .get(v)
                .and_then(|d| d.get(py * view.width + px))
                .map_or(0.0, |&d| f64::from(d));
            let known = d > 0.0;
            if known && ((z - d) / d).abs() > self.tolerance {
                continue;
            }
            let to_camera = self.centres[v] - point;
            out.push(Sight {
                view: v,
                x,
                y,
                known,
                cos: to_camera.dot(&self.dem.frame.up) / to_camera.norm().max(1e-12),
            });
        }
    }

    /// Each view's colour gains, from about `BALANCE_POINTS` ground points.
    fn gains(&self) -> Vec<[f32; 3]> {
        const BALANCE_POINTS: usize = 20_000;
        let cells = self.dem.width * self.dem.height;
        let step = ((cells as f64 / BALANCE_POINTS as f64).sqrt() as usize).max(1);
        let mut sights = Vec::new();
        let mut sightings = Vec::new();
        for row in (step / 2..self.dem.height).step_by(step) {
            for col in (step / 2..self.dem.width).step_by(step) {
                let (east, north) = self.dem.cell_centre(col, row);
                self.at(east, north, &mut sights);
                sightings.push(
                    sights
                        .iter()
                        .filter(|s| s.known || self.depths.is_empty())
                        .map(|s| (s.view, patch(&self.views[s.view], s.x, s.y)))
                        .collect(),
                );
            }
        }
        balance::gains(self.views.len(), &sightings)
    }
}

/// How much a view counts in the blend of coarse colours at `(x, y)`: less
/// the more obliquely it looks, and fading to nothing at its image's edge,
/// so that it enters and leaves the blend smoothly.
fn blend_weight(view: &View, s: &Sight) -> f32 {
    let (w, h) = (view.width as f64, view.height as f64);
    let edge = (s.x / w).min(1.0 - s.x / w).min(s.y / h).min(1.0 - s.y / h);
    let inside = (edge / 0.25).clamp(0.0, 1.0);
    (inside * inside * s.cos.max(0.0).powi(4)) as f32
}

/// The orthophoto over `dem`: each pixel's surface point (the DEM's
/// bilinear height) takes its colour from the view that sees it most
/// directly from above. A view can see the point when it projects inside
/// the image in front of the camera; where `depths[v]` (the view's fused
/// depths, as [`crate::fuse_with`] hands them over) has a depth there that
/// disagrees, the point is occluded. Views whose depth agrees come before
/// those without a depth there (or without `depths`), which may show an
/// occluder.
///
/// With [`RasterOptions::balance_colours`] each view's colours are scaled by
/// gains that make the views agree on the ground they share, and the coarse
/// part of a pixel's colour (averages over a 24th of a photo) is blended
/// from all the views that see it, so what is left of an exposure step or a
/// photo's darker corners fades over the overlap. The detail stays one
/// view's, so nothing doubles or blurs. What a photo
/// clipped is lost, and may keep a tint.
pub fn orthophoto(
    dem: &Dem,
    views: &[View],
    depths: &[Vec<f32>],
    options: &RasterOptions,
) -> Orthophoto {
    let scale = options.ortho_scale.max(1);
    let (width, height) = (dem.width * scale, dem.height * scale);
    let pixel_size = dem.cell_size / scale as f64;
    let sights = Sights {
        dem,
        views,
        depths,
        centres: views.iter().map(View::center).collect(),
        tolerance: options.max_relative_depth_diff,
    };
    let balance = options
        .balance_colours
        .then(|| (sights.gains(), Coarse::of(views)));
    let mut rgba = vec![[0u8; 4]; width * height];
    let mut source = vec![NO_VIEW; width * height];
    let mut seen: Vec<Sight> = Vec::new();
    for row in 0..height {
        for col in 0..width {
            let east = dem.west + (col as f64 + 0.5) * pixel_size;
            let north = dem.north - (row as f64 + 0.5) * pixel_size;
            sights.at(east, north, &mut seen);
            // The first of the best.
            let Some(best) = seen.iter().reduce(|a, b| {
                if (b.known, b.cos) > (a.known, a.cos) {
                    b
                } else {
                    a
                }
            }) else {
                continue;
            };
            let mut colour = sample(&views[best.view], best.x, best.y);
            if let Some((gains, coarse)) = &balance {
                let gained = |v: usize, c: Vector3<f32>| c.component_mul(&Vector3::from(gains[v]));
                let (mut sum, mut total) = (Vector3::zeros(), 0.0);
                for s in seen.iter().filter(|s| s.known == best.known) {
                    let w = blend_weight(&views[s.view], s);
                    sum += gained(s.view, coarse[s.view].at(s.x, s.y)) * w;
                    total += w;
                }
                let own = coarse[best.view].at(best.x, best.y);
                colour = gained(best.view, colour);
                if total > 1e-6 {
                    colour += sum / total - gained(best.view, own);
                }
            }
            let [r, g, b] = <[f32; 3]>::from(colour).map(|c| c.round().clamp(0.0, 255.0) as u8);
            rgba[row * width + col] = [r, g, b, 255];
            source[row * width + col] = best.view as u32;
        }
    }
    Orthophoto {
        width,
        height,
        pixel_size,
        rgba,
        source,
    }
}

/// The mean colour of `view` around `(x, y)`, over 3 x 3 pixels.
fn patch(view: &View, x: f64, y: f64) -> [f32; 3] {
    let mut sum = Vector3::zeros();
    for dy in -1..=1 {
        for dx in -1..=1 {
            sum += sample(view, x + f64::from(dx), y + f64::from(dy));
        }
    }
    (sum / 9.0).into()
}

/// The colour of `view` at pixel coordinates `(x, y)`, bilinear between
/// pixel centres (at `+0.5`).
fn sample(view: &View, x: f64, y: f64) -> Vector3<f32> {
    let (w, h) = (view.width as i64, view.height as i64);
    let (x, y) = (x - 0.5, y - 0.5);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = ((x - x0) as f32, (y - y0) as f32);
    let px = |c: i64, r: i64| -> [f32; 3] {
        let (c, r) = (c.clamp(0, w - 1), r.clamp(0, h - 1));
        view.rgb[(r * w + c) as usize].map(f32::from)
    };
    let (c, r) = (x0 as i64, y0 as i64);
    let (a, b, cc, d) = (px(c, r), px(c + 1, r), px(c, r + 1), px(c + 1, r + 1));
    Vector3::from([0, 1, 2].map(|i| {
        let top = a[i] + fx * (b[i] - a[i]);
        let bottom = cc[i] + fx * (d[i] - cc[i]);
        top + fy * (bottom - top)
    }))
}

/// `pixels` (`width` x `height`, row-major RGBA) as PNG bytes.
pub fn png_rgba(width: usize, height: usize, pixels: &[[u8; 4]]) -> Vec<u8> {
    let raw: Vec<u8> = pixels.iter().flatten().copied().collect();
    let image = image::RgbaImage::from_raw(width as u32, height as u32, raw)
        .expect("one RGBA pixel per cell");
    let mut out = std::io::Cursor::new(Vec::new());
    image
        .write_to(&mut out, image::ImageFormat::Png)
        .expect("encoding a PNG in memory");
    out.into_inner()
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Matrix3;

    /// A camera at `centre` looking straight down (-z), image right +x,
    /// image down -y (so north, +y, is up in the image).
    fn nadir(centre: Vector3<f64>, size: usize, f: f64, rgb: Vec<[u8; 3]>) -> View {
        let rotation = Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
        View {
            name: String::new(),
            width: size,
            height: size,
            fx: f,
            fy: f,
            cx: size as f64 / 2.0,
            cy: size as f64 / 2.0,
            rotation,
            translation: -(rotation * centre),
            gray: Vec::new(),
            rgb,
            depth_range: (0.1, 100.0),
            median_depth: 10.0,
            sources: Vec::new(),
        }
    }

    /// Terrain `z = 0.2 x + 0.1 y` sampled on a jittered grid, with a few
    /// stray points far above.
    fn terrain() -> Vec<FusedPoint> {
        let mut points = Vec::new();
        let mut s = 1u32;
        let mut rand = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(s >> 8) / f64::from(1u32 << 24)
        };
        for i in 0..200 {
            for j in 0..200 {
                let x = -5.0 + 0.05 * (f64::from(i) + rand());
                let y = -5.0 + 0.05 * (f64::from(j) + rand());
                let z = 0.2 * x + 0.1 * y;
                points.push(FusedPoint {
                    position: [x as f32, y as f32, z as f32],
                    normal: [0.0, 0.0, 1.0],
                    color: [128; 3],
                });
            }
        }
        for k in 0..20 {
            let x = -4.0 + 0.4 * f64::from(k);
            points.push(FusedPoint {
                position: [x as f32, 0.0, 30.0],
                normal: [0.0, 0.0, 1.0],
                color: [255; 3],
            });
        }
        points
    }

    #[test]
    fn nadir_views_give_an_upward_frame() {
        let views: Vec<View> = (0..4)
            .map(|k| {
                nadir(
                    Vector3::new(f64::from(k), 0.0, 10.0),
                    8,
                    8.0,
                    vec![[0; 3]; 64],
                )
            })
            .collect();
        let frame = GroundFrame::from_views(&views).unwrap();
        assert!((frame.up - Vector3::z()).norm() < 1e-9, "{:?}", frame.up);
        assert!(
            (frame.east - Vector3::x()).norm() < 1e-9,
            "{:?}",
            frame.east
        );
        assert!(
            (frame.north - Vector3::y()).norm() < 1e-9,
            "{:?}",
            frame.north
        );
        assert!((frame.origin.z - 10.0).abs() < 1e-9);
    }

    #[test]
    fn dem_recovers_a_sloped_plane_and_drops_spikes() {
        let frame = GroundFrame {
            origin: Vector3::zeros(),
            east: Vector3::x(),
            north: Vector3::y(),
            up: Vector3::z(),
            scale: 1.0,
            crs: None,
        };
        let dem = dem(&terrain(), &frame, &RasterOptions::default()).unwrap();
        assert!(dem.coverage() > 0.99, "coverage {}", dem.coverage());
        let mut worst = 0.0f64;
        for row in 0..dem.height {
            for col in 0..dem.width {
                let (x, y) = dem.cell_centre(col, row);
                let h = f64::from(dem.heights[row * dem.width + col]);
                worst = worst.max((h - (0.2 * x + 0.1 * y)).abs());
            }
        }
        // A cell's top quantile sits within its own slope of the centre.
        assert!(
            worst < 3.0 * dem.cell_size,
            "worst {worst}, cell {}",
            dem.cell_size
        );
        let (_, hi) = dem.range().unwrap();
        assert!(hi < 2.0, "a spike survived: {hi}");
        let asc = dem.esri_ascii();
        assert!(asc.starts_with(&format!("ncols {}\nnrows {}\n", dem.width, dem.height)));
        assert_eq!(asc.lines().count(), 6 + dem.height);
    }

    #[test]
    fn holes_fill_but_the_outside_stays_empty() {
        let frame = GroundFrame {
            origin: Vector3::zeros(),
            east: Vector3::x(),
            north: Vector3::y(),
            up: Vector3::z(),
            scale: 1.0,
            crs: None,
        };
        // A flat square with a hole in the middle.
        let points: Vec<FusedPoint> = (0..100)
            .flat_map(|i| (0..100).map(move |j| (i, j)))
            .filter(|&(i, j)| !((45..55).contains(&i) && (45..55).contains(&j)))
            .map(|(i, j)| FusedPoint {
                position: [0.1 * i as f32, 0.1 * j as f32, 1.0],
                normal: [0.0, 0.0, 1.0],
                color: [0; 3],
            })
            .collect();
        let options = RasterOptions {
            cell_size: Some(0.1),
            bounds_quantile: 0.0,
            fill_cells: 6,
            ..RasterOptions::default()
        };
        let dem = dem(&points, &frame, &options).unwrap();
        assert!(
            dem.heights.iter().all(|h| (h - 1.0).abs() < 1e-6),
            "a hole stayed open"
        );
        assert_eq!(dem.height_at(100.0, 100.0), None);
    }

    #[test]
    fn orthophoto_takes_the_colours_under_the_cameras() {
        // Ground z = 0, x in [-2, 2]: red west of x = 0, blue east. Two
        // nadir cameras 4 up see it (an 8 x 8 image each, f = 4 px: a
        // pixel covers 1 m at the ground, the image 8 m).
        let colour_at = |x: f64| if x < 0.0 { [255, 0, 0] } else { [0, 0, 255] };
        let views: Vec<View> = [-1.0, 1.0]
            .iter()
            .map(|&cx| {
                let mut rgb = vec![[0u8; 3]; 64];
                for py in 0..8 {
                    for px in 0..8 {
                        let x = cx + (px as f64 + 0.5 - 4.0);
                        rgb[py * 8 + px] = colour_at(x);
                    }
                }
                nadir(Vector3::new(cx, 0.0, 4.0), 8, 4.0, rgb)
            })
            .collect();
        let points: Vec<FusedPoint> = (0..40)
            .flat_map(|i| (0..40).map(move |j| (i, j)))
            .map(|(i, j)| FusedPoint {
                position: [
                    -2.0 + 0.1 * i as f32 + 0.05,
                    -2.0 + 0.1 * j as f32 + 0.05,
                    0.0,
                ],
                normal: [0.0, 0.0, 1.0],
                color: [0; 3],
            })
            .collect();
        let frame = GroundFrame::from_views(&views).unwrap();
        let options = RasterOptions {
            cell_size: Some(0.5),
            bounds_quantile: 0.0,
            ortho_scale: 1,
            ..RasterOptions::default()
        };
        let dem = dem(&points, &frame, &options).unwrap();
        let ortho = orthophoto(&dem, &views, &[], &options);
        assert_eq!((ortho.width, ortho.height), (dem.width, dem.height));
        for row in 0..ortho.height {
            for col in 0..ortho.width {
                let (east, _) = dem.cell_centre(col, row);
                let x = frame.to_model(&Vector3::new(east, 0.0, 0.0)).x;
                // Away from the boundary, where bilinear sampling blends.
                if x.abs() > 0.6 {
                    let [r, g, b, a] = ortho.rgba[row * ortho.width + col];
                    assert_eq!(a, 255);
                    assert_eq!([r, g, b], colour_at(x), "at x {x}");
                }
            }
        }
        let png = png_rgba(ortho.width, ortho.height, &ortho.rgba);
        assert_eq!(&png[1..4], b"PNG");
    }

    #[test]
    fn orthophoto_skips_occluded_views_and_prefers_known_depths() {
        let red = nadir(Vector3::new(0.0, 0.0, 4.0), 8, 4.0, vec![[255, 0, 0]; 64]);
        let blue = nadir(Vector3::new(1.0, 0.0, 4.0), 8, 4.0, vec![[0, 0, 255]; 64]);
        let dem = Dem {
            frame: GroundFrame {
                origin: Vector3::zeros(),
                east: Vector3::x(),
                north: Vector3::y(),
                up: Vector3::z(),
                scale: 1.0,
                crs: None,
            },
            cell_size: 0.2,
            width: 1,
            height: 1,
            west: -0.1,
            north: 0.1,
            heights: vec![0.0],
        };
        let options = RasterOptions {
            ortho_scale: 1,
            balance_colours: false,
            ..RasterOptions::default()
        };
        let views = [red, blue];
        let colour = |red: f32, blue: f32| {
            orthophoto(&dem, &views, &[vec![red; 64], vec![blue; 64]], &options).rgba[0]
        };
        // Red is straight above; blue is one to the side.
        assert_eq!(colour(4.0, 4.0), [255, 0, 0, 255]);
        assert_eq!(colour(0.0, 0.0), [255, 0, 0, 255]);
        // Red's depth unknown, then red occluded.
        assert_eq!(colour(0.0, 4.0), [0, 0, 255, 255]);
        assert_eq!(colour(2.0, 0.0), [0, 0, 255, 255]);
        // Both occluded.
        assert_eq!(colour(2.0, 2.0), [0, 0, 0, 0]);
    }

    /// Three overlapping photos of one textured ground, exposed differently
    /// and darker towards their corners.
    #[test]
    fn balancing_removes_the_seams_and_keeps_the_detail() {
        let ground = |x: f64, y: f64| 110.0 + 25.0 * (9.0 * x).sin() * (8.0 * y).cos();
        let size = 200;
        let views: Vec<View> = [(-1.5, 1.0), (0.0, 1.35), (1.5, 0.8)]
            .iter()
            .map(|&(x, gain)| {
                let rgb = (0..size * size)
                    .map(|i| {
                        let u = ((i % size) as f64 + 0.5) / size as f64 - 0.5;
                        let v = ((i / size) as f64 + 0.5) / size as f64 - 0.5;
                        let falloff = 1.0 - 0.3 * (u * u + v * v);
                        let c = ground(x + 4.0 * u, -4.0 * v) * gain * falloff;
                        [c.round().clamp(0.0, 255.0) as u8; 3]
                    })
                    .collect();
                nadir(Vector3::new(x, 0.0, 4.0), size, size as f64, rgb)
            })
            .collect();
        let dem = Dem {
            frame: GroundFrame {
                origin: Vector3::zeros(),
                east: Vector3::x(),
                north: Vector3::y(),
                up: Vector3::z(),
                scale: 1.0,
                crs: None,
            },
            cell_size: 0.04,
            width: 150,
            height: 80,
            west: -3.0,
            north: 1.6,
            heights: vec![0.0; 150 * 80],
        };
        let make = |balance_colours| {
            let options = RasterOptions {
                ortho_scale: 1,
                balance_colours,
                ..RasterOptions::default()
            };
            orthophoto(&dem, &views, &[], &options)
        };
        let (raw, even) = (make(false), make(true));
        assert_eq!(raw.source, even.source);
        let (before, after) = (raw.seam_step().unwrap(), even.seam_step().unwrap());
        assert!(before > 25.0, "before {before}");
        assert!(after < 3.0, "after {after}");
        // What is left differs from the ground by one smooth factor.
        let ratio: Vec<f64> = (0..dem.width * dem.height)
            .map(|i| {
                let (x, y) = dem.cell_centre(i % dem.width, i / dem.width);
                f64::from(even.rgba[i][0]) / ground(x, y)
            })
            .collect();
        let mean = ratio.iter().sum::<f64>() / ratio.len() as f64;
        let var = ratio.iter().map(|r| (r / mean - 1.0).powi(2)).sum::<f64>();
        let spread = (var / ratio.len() as f64).sqrt();
        assert!(spread < 0.05, "spread {spread}");
    }
}
