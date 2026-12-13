//! A textured mesh: each triangle takes its colours from one view, the
//! views' pixels are copied into texture atlases, and the mesh is written
//! as Wavefront OBJ with an MTL file and PNG atlases.
//!
//! The steps follow the usual pipeline (Waechter et al., "Let There Be
//! Color!", ECCV 2014, which ODM's texturing uses), simplified:
//!
//! - **Visibility.** Every view rasterises the mesh into a depth buffer
//!   (at [`TextureOptions::visibility_scale`] of its resolution). A
//!   triangle counts as seen when it faces the camera, all three corners
//!   project inside the image, and it owns at least
//!   [`TextureOptions::min_visible_fraction`] of the buffer pixels it
//!   covers (triangles under two buffer pixels: when the buffer depth at
//!   their centroid is not in front of them).
//! - **View selection.** A view's score for a triangle is its projected
//!   area in pixels (which favours close, head-on views); each triangle
//!   keeps its best few. The labels are then smoothed by iterated
//!   conditional modes: a label costs `1 - score / best score` and every
//!   neighbour (sharing an edge) with another label adds
//!   [`TextureOptions::smoothing`].
//! - **Charts and atlas.** Edge-connected triangles with the same view form
//!   a chart; its bounding box in that view, padded, is copied (bilinear)
//!   into an atlas page by shelf packing. Copying the whole box, image
//!   content around the chart included, keeps the colours at the chart's
//!   border right under texture filtering, without dilation.
//!
//! There is no global or local colour adjustment between views (Waechter
//! et al.'s seam levelling), so exposure differences show at chart
//! borders. Triangles no view sees get a single grey texel.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use nalgebra::Vector3;
use rayon::prelude::*;

use crate::mesh::Mesh;
use crate::workspace::{View, Workspace};

/// Candidate views kept per triangle.
const MAX_CANDIDATES: usize = 12;
/// No view.
const NONE: u32 = u32::MAX;

/// Texturing settings.
#[derive(Debug, Clone)]
pub struct TextureOptions {
    /// The visibility buffers' resolution, as a fraction of each view's.
    pub visibility_scale: f64,
    /// A triangle covering at least two buffer pixels counts as seen when
    /// it owns this fraction of them.
    pub min_visible_fraction: f64,
    /// Triangles seen at more than this angle from the viewing ray
    /// (degrees) are not textured from that view.
    pub max_angle_deg: f64,
    /// Corners within this many pixels of the image border count as
    /// outside.
    pub border: f64,
    /// The smoothing term per neighbour with another label; 0 keeps every
    /// triangle's best view.
    pub smoothing: f64,
    /// Iterated-conditional-modes sweeps.
    pub smoothing_iterations: usize,
    /// Atlas pixels per view pixel.
    pub texture_scale: f64,
    /// Padding around each chart, in view pixels.
    pub padding: f64,
    /// Atlas pages are at most this many pixels on a side.
    pub max_atlas_size: usize,
    /// Levels the views' colours before copying: a gain per view and
    /// colour channel and a vignetting polynomial shared by all views,
    /// fitted to the triangles that several views see.
    pub color_correction: bool,
    /// Local seam levelling: corrections at seam vertices fade to zero
    /// over this many edge rings into each chart; 0 turns it off.
    pub seam_rings: usize,
    /// Feathering: within this many edge rings of a seam, pixels blend
    /// with the other side's view (half and half at the seam); 0 turns it
    /// off.
    pub blend_rings: usize,
}

impl Default for TextureOptions {
    fn default() -> Self {
        Self {
            visibility_scale: 1.0,
            min_visible_fraction: 0.5,
            max_angle_deg: 75.0,
            border: 2.0,
            smoothing: 1.0,
            smoothing_iterations: 10,
            texture_scale: 1.0,
            padding: 2.0,
            max_atlas_size: 8192,
            color_correction: true,
            seam_rings: 20,
            blend_rings: 4,
        }
    }
}

/// One chart's place: its view, its bounding box in that view (continuous
/// pixel coordinates), its scale and its corner in an atlas page.
#[derive(Debug, Clone)]
struct Chart {
    view: u32,
    faces: Vec<u32>,
    x0: f64,
    y0: f64,
    width: usize,
    height: usize,
    scale: f64,
    page: usize,
    ax: usize,
    ay: usize,
}

/// A textured mesh: the mesh, per corner texture coordinates (in atlas
/// pixels) and atlas page, and the pages.
#[derive(Debug, Clone)]
pub struct TexturedMesh {
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// Texture coordinates, in pixels of the triangle's page (`x` right,
    /// `y` down).
    pub uvs: Vec<[f32; 2]>,
    /// Per triangle, indices into [`TexturedMesh::uvs`].
    pub triangle_uvs: Vec<[u32; 3]>,
    /// Per triangle, its atlas page.
    pub triangle_page: Vec<u32>,
    pub pages: Vec<image::RgbImage>,
}

/// What [`texture_mesh`] did.
#[derive(Debug, Clone, Default)]
pub struct TextureStats {
    pub triangles: usize,
    /// Triangles that no view sees.
    pub unseen: usize,
    pub charts: usize,
    /// Triangles whose label smoothing changed.
    pub relabelled: usize,
    /// Neighbouring triangle pairs with different views, before and after
    /// smoothing.
    pub seams_before: usize,
    pub seams_after: usize,
    pub pages: usize,
    /// Atlas pixels in use over pixels in the pages.
    pub fill: f64,
    /// The fitted vignetting's factor at the image corners (green), and
    /// the spread of the fitted gains (green, largest over smallest);
    /// both 1 without colour correction.
    pub corner_vignetting: f64,
    pub gain_spread: f64,
    /// Luma steps across seams (0 to 255): per pair of neighbouring charts,
    /// the mean over their shared edges of the difference between the two
    /// sides' atlas colours at the edge's midpoint; the absolute values
    /// averaged, weighted by edge count. Texture noise averages out along
    /// a seam, exposure steps do not.
    pub seam_difference: f64,
}

/// A view's projection of a world point: pixel coordinates (continuous,
/// the upper-left pixel's centre at `(0.5, 0.5)`) and depth.
fn project(view: &View, p: &[f32; 3]) -> (f64, f64, f64) {
    let x = view.rotation * Vector3::new(p[0] as f64, p[1] as f64, p[2] as f64) + view.translation;
    let z = x.z;
    (view.fx * x.x / z + view.cx, view.fy * x.y / z + view.cy, z)
}

fn camera_centre(view: &View) -> Vector3<f64> {
    -(view.rotation.transpose() * view.translation)
}

/// The triangles' unit normals (right-handed corner order) and centroids.
fn face_geometry(mesh: &Mesh) -> (Vec<Vector3<f64>>, Vec<Vector3<f64>>) {
    mesh.triangles
        .iter()
        .map(|t| {
            let v = |i: u32| {
                let p = mesh.vertices[i as usize];
                Vector3::new(p[0] as f64, p[1] as f64, p[2] as f64)
            };
            let (a, b, c) = (v(t[0]), v(t[1]), v(t[2]));
            let n = (b - a).cross(&(c - a));
            let len = n.norm();
            let n = if len > 0.0 { n / len } else { n };
            (n, (a + b + c) / 3.0)
        })
        .unzip()
}

/// One view's scores: the triangles it sees and their projected areas in
/// pixels.
fn view_scores(
    mesh: &Mesh,
    normals: &[Vector3<f64>],
    centroids: &[Vector3<f64>],
    view: &View,
    options: &TextureOptions,
) -> Vec<(u32, f32)> {
    let s = options.visibility_scale;
    let bw = ((view.width as f64 * s).round() as usize).max(1);
    let bh = ((view.height as f64 * s).round() as usize).max(1);
    let (sx, sy) = (
        bw as f64 / view.width as f64,
        bh as f64 / view.height as f64,
    );
    let centre = camera_centre(view);
    let min_cos = options.max_angle_deg.to_radians().cos();
    let (w, h) = (view.width as f64, view.height as f64);
    let border = options.border;

    // Candidates: facing the camera, in front of it, inside the image.
    // Projections are in buffer pixels.
    let mut candidates: Vec<(u32, [[f64; 3]; 3], f64)> = Vec::new();
    for (f, t) in mesh.triangles.iter().enumerate() {
        let ray = centre - centroids[f];
        let dist = ray.norm();
        if dist <= 0.0 || normals[f].dot(&ray) < min_cos * dist {
            continue;
        }
        let mut q = [[0.0; 3]; 3];
        let mut ok = true;
        for (k, &i) in t.iter().enumerate() {
            let (u, v, z) = project(view, &mesh.vertices[i as usize]);
            if z <= 0.0 || u < border || v < border || u > w - border || v > h - border {
                ok = false;
                break;
            }
            q[k] = [u * sx, v * sy, z];
        }
        if !ok {
            continue;
        }
        let area = 0.5
            * ((q[1][0] - q[0][0]) * (q[2][1] - q[0][1])
                - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]))
                .abs();
        candidates.push((f as u32, q, area));
    }

    // Depth buffer: the nearest candidate per pixel (depth interpolated as
    // 1/z, which is linear on the image).
    let mut depth = vec![f32::INFINITY; bw * bh];
    let mut owner = vec![NONE; bw * bh];
    let raster = |q: &[[f64; 3]; 3], visit: &mut dyn FnMut(usize, f64)| {
        let xmin = q.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
        let xmax = q.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        let ymin = q.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        let ymax = q.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
        let x0 = (xmin - 0.5).ceil().max(0.0) as usize;
        let x1 = ((xmax - 0.5).floor() as i64).min(bw as i64 - 1);
        let y0 = (ymin - 0.5).ceil().max(0.0) as usize;
        let y1 = ((ymax - 0.5).floor() as i64).min(bh as i64 - 1);
        if x1 < x0 as i64 || y1 < y0 as i64 {
            return;
        }
        let edge = |a: &[f64; 3], b: &[f64; 3], x: f64, y: f64| {
            (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
        };
        let area = edge(&q[0], &q[1], q[2][0], q[2][1]);
        if area.abs() < 1e-12 {
            return;
        }
        let inv = [1.0 / q[0][2], 1.0 / q[1][2], 1.0 / q[2][2]];
        for y in y0..=y1 as usize {
            let py = y as f64 + 0.5;
            for x in x0..=x1 as usize {
                let px = x as f64 + 0.5;
                let w0 = edge(&q[1], &q[2], px, py) / area;
                let w1 = edge(&q[2], &q[0], px, py) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let z = 1.0 / (w0 * inv[0] + w1 * inv[1] + w2 * inv[2]);
                visit(y * bw + x, z);
            }
        }
    };
    for (f, q, _) in &candidates {
        let f = *f;
        raster(q, &mut |i, z| {
            if (z as f32) < depth[i] {
                depth[i] = z as f32;
                owner[i] = f;
            }
        });
    }
    // Owned pixels per candidate.
    let mut slot: HashMap<u32, usize> = HashMap::with_capacity(candidates.len());
    for (k, (f, _, _)) in candidates.iter().enumerate() {
        slot.insert(*f, k);
    }
    let mut owned = vec![0u32; candidates.len()];
    for &o in &owner {
        if o != NONE {
            owned[slot[&o]] += 1;
        }
    }

    let px_area = 1.0 / (sx * sy);
    candidates
        .iter()
        .zip(&owned)
        .filter_map(|((f, q, area), &own)| {
            let seen = if *area >= 2.0 {
                own as f64 >= options.min_visible_fraction * area
            } else {
                // Too small to count pixels: the buffer at the centroid.
                let cx = (q[0][0] + q[1][0] + q[2][0]) / 3.0;
                let cy = (q[0][1] + q[1][1] + q[2][1]) / 3.0;
                let x = (cx.floor() as usize).min(bw - 1);
                let y = (cy.floor() as usize).min(bh - 1);
                let zc = 3.0 / (1.0 / q[0][2] + 1.0 / q[1][2] + 1.0 / q[2][2]);
                own > 0 || zc <= depth[y * bw + x] as f64 * 1.01
            };
            seen.then_some((*f, (area * px_area) as f32))
        })
        .collect()
}

/// Edge neighbours per triangle (up to three, `NONE` padded; edges shared
/// by more than two triangles connect none of them).
fn face_neighbours(mesh: &Mesh) -> Vec<[u32; 3]> {
    let mut edges: HashMap<(u32, u32), (u32, u32, u8)> = HashMap::new();
    for (f, t) in mesh.triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let key = (a.min(b), a.max(b));
            let e = edges.entry(key).or_insert((f as u32, NONE, 0));
            if e.2 == 1 {
                e.1 = f as u32;
            }
            e.2 = e.2.saturating_add(1);
        }
    }
    let mut out = vec![[NONE; 3]; mesh.triangles.len()];
    let mut add = |f: u32, g: u32| {
        let slots = &mut out[f as usize];
        if let Some(s) = slots.iter_mut().find(|s| **s == NONE) {
            *s = g;
        }
    };
    for &(f, g, n) in edges.values() {
        if n == 2 {
            add(f, g);
            add(g, f);
        }
    }
    out
}

fn count_seams(labels: &[u32], neighbours: &[[u32; 3]]) -> usize {
    labels
        .iter()
        .zip(neighbours)
        .enumerate()
        .map(|(f, (&l, ns))| {
            ns.iter()
                .filter(|&&g| g != NONE && (g as usize) > f && labels[g as usize] != l)
                .count()
        })
        .sum()
}

/// Colour levelling: per view and channel a log gain, per channel the
/// coefficients of `r^2, r^4, r^6` in the log vignetting (`r` the distance
/// from the principal point over the half diagonal). A pixel's corrected
/// colour is its colour over `exp(gain + vignetting)`.
#[derive(Debug, Clone)]
pub struct ColorModel {
    pub gains: Vec<[f64; 3]>,
    pub vignetting: [[f64; 3]; 3],
}

impl ColorModel {
    fn identity(views: usize) -> Self {
        Self {
            gains: vec![[0.0; 3]; views],
            vignetting: [[0.0; 3]; 3],
        }
    }

    fn radius2(view: &View, u: f64, v: f64) -> f64 {
        let half_diag2 = 0.25 * ((view.width * view.width + view.height * view.height) as f64);
        ((u - view.cx).powi(2) + (v - view.cy).powi(2)) / half_diag2
    }

    /// The log factor removed from channel `c` at a pixel.
    fn log_factor(&self, view: usize, r2: f64, c: usize) -> f64 {
        let v = &self.vignetting;
        self.gains[view][c] + r2 * (v[0][c] + r2 * (v[1][c] + r2 * v[2][c]))
    }
}

/// Fits a [`ColorModel`] to the triangles seen by several views: each
/// candidate view's colour at the triangle's centroid (a 3x3 mean) is
/// `albedo * exp(gain + vignetting)`, solved in logs by alternating the
/// albedos and the gains and vignetting (least squares; the mean gain is
/// zero, the albedos absorb it).
fn fit_color_model(
    ws: &Workspace,
    centroids: &[Vector3<f64>],
    cands: &[[(f32, u32); MAX_CANDIDATES]],
) -> ColorModel {
    let nv = ws.views.len();
    // Observations: (face slot, view, r^2, log colour).
    let step = (cands.len() / 200_000).max(1);
    let mut obs: Vec<(u32, u32, f64, [f64; 3])> = Vec::new();
    let mut faces = 0u32;
    for (f, c) in cands.iter().enumerate().step_by(step) {
        let seen: Vec<u32> = c.iter().take_while(|s| s.1 != NONE).map(|s| s.1).collect();
        if seen.len() < 2 {
            continue;
        }
        let p = centroids[f];
        let p = [p.x as f32, p.y as f32, p.z as f32];
        let start = obs.len();
        for &v in &seen {
            let view = &ws.views[v as usize];
            let (u, y, _) = project(view, &p);
            let mut sum = [0.0; 3];
            let mut ok = true;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let col = sample(view, u + dx as f64, y + dy as f64, None);
                    for k in 0..3 {
                        ok &= (4..=250).contains(&col[k]);
                        sum[k] += col[k] as f64;
                    }
                }
            }
            if ok {
                let log = [
                    (sum[0] / 9.0).ln(),
                    (sum[1] / 9.0).ln(),
                    (sum[2] / 9.0).ln(),
                ];
                obs.push((faces, v, ColorModel::radius2(view, u, y), log));
            }
        }
        if obs.len() - start >= 2 {
            faces += 1;
        } else {
            obs.truncate(start);
        }
    }
    let mut model = ColorModel::identity(nv);
    if faces < 100 {
        return model;
    }
    let nf = faces as usize;
    let n = nv + 3;
    for c in 0..3 {
        let mut albedo = vec![0.0; nf];
        for _ in 0..15 {
            let mut sum = vec![0.0; nf];
            let mut count = vec![0.0; nf];
            for &(f, v, r2, log) in &obs {
                sum[f as usize] += log[c] - model.log_factor(v as usize, r2, c);
                count[f as usize] += 1.0;
            }
            for f in 0..nf {
                albedo[f] = sum[f] / count[f];
            }
            // Normal equations for [gains..., v1, v2, v3], with a weak
            // prior pulling the gains to zero (fixes views with few
            // observations).
            let mut a = nalgebra::DMatrix::<f64>::zeros(n, n);
            let mut b = nalgebra::DVector::<f64>::zeros(n);
            for &(f, v, r2, log) in &obs {
                let y = log[c] - albedo[f as usize];
                let idx = [v as usize, nv, nv + 1, nv + 2];
                let x = [1.0, r2, r2 * r2, r2 * r2 * r2];
                for i in 0..4 {
                    b[idx[i]] += x[i] * y;
                    for j in 0..4 {
                        a[(idx[i], idx[j])] += x[i] * x[j];
                    }
                }
            }
            for i in 0..n {
                a[(i, i)] += 1e-3;
            }
            let Some(sol) = a.cholesky().map(|ch| ch.solve(&b)) else {
                return ColorModel::identity(nv);
            };
            let mean = sol.rows(0, nv).mean();
            for v in 0..nv {
                model.gains[v][c] = sol[v] - mean;
            }
            for k in 0..3 {
                model.vignetting[k][c] = sol[nv + k];
            }
        }
    }
    model
}

/// Bilinear sample of a view's colours at continuous pixel coordinates,
/// levelled by `color` (the view's index and the model) when given.
fn sample(view: &View, u: f64, v: f64, color: Option<(usize, &ColorModel)>) -> [u8; 3] {
    let x = (u - 0.5).clamp(0.0, (view.width - 1) as f64);
    let y = (v - 0.5).clamp(0.0, (view.height - 1) as f64);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(view.width - 1), (y0 + 1).min(view.height - 1));
    let (fx, fy) = (x - x0 as f64, y - y0 as f64);
    let px = |x: usize, y: usize| view.rgb[y * view.width + x];
    let (a, b, c, d) = (px(x0, y0), px(x1, y0), px(x0, y1), px(x1, y1));
    let r2 = color.map(|_| ColorModel::radius2(view, u, v));
    let mut out = [0u8; 3];
    for k in 0..3 {
        let top = a[k] as f64 * (1.0 - fx) + b[k] as f64 * fx;
        let bottom = c[k] as f64 * (1.0 - fx) + d[k] as f64 * fx;
        let mut value = top * (1.0 - fy) + bottom * fy;
        if let (Some((index, model)), Some(r2)) = (color, r2) {
            value *= (-model.log_factor(index, r2, k)).exp();
        }
        out[k] = value.round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Per texture coordinate (chart vertex): the additive seam correction,
/// and the blend towards the other side of the nearest seam (its weight,
/// the other side's view and that view's correction there).
struct SeamField {
    correction: Vec<[f32; 3]>,
    blend: Vec<f32>,
    partner_view: Vec<u32>,
    partner_correction: Vec<[f32; 3]>,
}

/// Local seam levelling: per texture coordinate (chart vertex) an additive
/// colour correction. At a vertex several charts share, each chart's
/// correction moves its colour there (a 5x5 mean in its view, levelled) to
/// the charts' mean; the corrections are smoothed along the seam and fade
/// linearly to zero over `rings` edge rings into each chart. Within
/// `blend_rings` of a seam the pixels are also blended with the other
/// side's view at the same surface point, half and half at the seam,
/// fading to none (feathering: both sides agree pixel by pixel at the
/// seam, which the per-vertex corrections cannot do where the views'
/// textures are slightly misregistered).
#[allow(clippy::too_many_arguments)]
fn seam_corrections(
    ws: &Workspace,
    mesh: &Mesh,
    charts: &[Chart],
    uvs: &[[f32; 2]],
    uv_chart: &[u32],
    uv_vertex: &[u32],
    triangle_uvs: &[[u32; 3]],
    color: &ColorModel,
    rings: usize,
    blend_rings: usize,
) -> SeamField {
    let n = uvs.len();
    // Texture coordinates per mesh vertex.
    let mut by_vertex: HashMap<u32, Vec<u32>> = HashMap::new();
    for (i, &v) in uv_vertex.iter().enumerate().skip(1) {
        by_vertex.entry(v).or_default().push(i as u32);
    }
    // Edges between texture coordinates of one chart.
    let mut adjacency: Vec<Vec<u32>> = vec![Vec::new(); n];
    for c in charts {
        for &f in &c.faces {
            let t = triangle_uvs[f as usize];
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if !adjacency[a as usize].contains(&b) {
                    adjacency[a as usize].push(b);
                    adjacency[b as usize].push(a);
                }
            }
        }
    }
    // Colours at seam vertices.
    let colour = |i: usize| -> [f64; 3] {
        let c = &charts[uv_chart[i] as usize];
        let view = &ws.views[c.view as usize];
        let (u, v, _) = project(view, &mesh.vertices[uv_vertex[i] as usize]);
        let mut sum = [0.0; 3];
        for dy in -2..=2 {
            for dx in -2..=2 {
                let s = sample(
                    view,
                    u + dx as f64,
                    v + dy as f64,
                    Some((c.view as usize, color)),
                );
                for k in 0..3 {
                    sum[k] += s[k] as f64 / 25.0;
                }
            }
        }
        sum
    };
    let mut delta = vec![[0f32; 3]; n];
    let mut seam = vec![false; n];
    let mut partner = vec![NONE; n];
    for ids in by_vertex.values() {
        if ids.len() < 2 {
            continue;
        }
        let cols: Vec<[f64; 3]> = ids.iter().map(|&i| colour(i as usize)).collect();
        let mut mean = [0.0; 3];
        for c in &cols {
            for k in 0..3 {
                mean[k] += c[k] / cols.len() as f64;
            }
        }
        for (&i, c) in ids.iter().zip(&cols) {
            seam[i as usize] = true;
            partner[i as usize] = ids
                .iter()
                .copied()
                .find(|&j| uv_chart[j as usize] != uv_chart[i as usize])
                .unwrap_or(NONE);
            for k in 0..3 {
                delta[i as usize][k] = (mean[k] - c[k]) as f32;
            }
        }
    }
    // Smooth along the seam (neighbours on the seam in the same chart).
    for _ in 0..3 {
        let prev = delta.clone();
        for i in 0..n {
            if !seam[i] {
                continue;
            }
            let mut sum = prev[i];
            let mut count = 1.0;
            for &j in &adjacency[i] {
                if seam[j as usize] {
                    for k in 0..3 {
                        sum[k] += prev[j as usize][k];
                    }
                    count += 1.0;
                }
            }
            for k in 0..3 {
                delta[i][k] = sum[k] / count;
            }
        }
    }
    // Fade into the charts: breadth first from the seam, each vertex
    // taking its nearest seam vertex's correction.
    let mut ring = vec![usize::MAX; n];
    let mut queue = std::collections::VecDeque::new();
    for i in 0..n {
        if seam[i] {
            ring[i] = 0;
            queue.push_back(i as u32);
        }
    }
    let mut source = (0..n as u32).collect::<Vec<_>>();
    while let Some(i) = queue.pop_front() {
        let r = ring[i as usize];
        if r + 1 >= rings.max(blend_rings) {
            continue;
        }
        for &j in &adjacency[i as usize] {
            if ring[j as usize] == usize::MAX {
                ring[j as usize] = r + 1;
                source[j as usize] = source[i as usize];
                queue.push_back(j);
            }
        }
    }
    let fade = |i: usize, over: usize| {
        if ring[i] >= over {
            0.0
        } else {
            1.0 - ring[i] as f32 / over as f32
        }
    };
    let scaled = |d: [f32; 3], w: f32| [d[0] * w, d[1] * w, d[2] * w];
    let mut field = SeamField {
        correction: vec![[0.0; 3]; n],
        blend: vec![0.0; n],
        partner_view: vec![NONE; n],
        partner_correction: vec![[0.0; 3]; n],
    };
    for i in 0..n {
        if ring[i] == usize::MAX {
            continue;
        }
        let s = source[i] as usize;
        field.correction[i] = scaled(delta[s], fade(i, rings));
        let p = partner[s];
        if p != NONE && blend_rings > 0 {
            field.blend[i] = 0.5 * fade(i, blend_rings);
            field.partner_view[i] = charts[uv_chart[p as usize] as usize].view;
            field.partner_correction[i] = scaled(delta[p as usize], fade(i, rings));
        }
    }
    field
}

/// A box pixel's blend with another view: weight, view, surface point and
/// that view's correction.
#[derive(Clone, Copy)]
struct PixelBlend {
    weight: f32,
    view: u32,
    point: [f32; 3],
    correction: [f32; 3],
}

/// A chart's seam correction and blend per box pixel: interpolated over
/// its triangles in atlas space, then over pixels up to two pixels outside
/// them (extrapolated, so the padding that texture filtering reads at a
/// seam matches), then the corrections spread to the rest by dilation.
/// `sees(face, view)` says whether a view sees a triangle (no blend where
/// the other side's view does not).
fn chart_correction_field(
    chart: &Chart,
    mesh: &Mesh,
    uvs: &[[f32; 2]],
    triangle_uvs: &[[u32; 3]],
    seams: &SeamField,
    sees: &dyn Fn(u32, u32) -> bool,
) -> (Vec<[f32; 3]>, Vec<Option<PixelBlend>>) {
    let (w, h) = (chart.width, chart.height);
    let corrections = &seams.correction;
    let mut field = vec![[0f32; 3]; w * h];
    let mut blends: Vec<Option<PixelBlend>> = vec![None; w * h];
    let mut known = vec![false; w * h];
    for (pass, reach) in [(0, 1e-6), (1, 2.0)] {
        for &f in &chart.faces {
            let t = triangle_uvs[f as usize];
            let q: Vec<[f64; 2]> = t
                .iter()
                .map(|&i| {
                    let uv = uvs[i as usize];
                    [
                        uv[0] as f64 - chart.ax as f64,
                        uv[1] as f64 - chart.ay as f64,
                    ]
                })
                .collect();
            let edge = |a: [f64; 2], b: [f64; 2], x: f64, y: f64| {
                (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
            };
            let area = edge(q[0], q[1], q[2][0], q[2][1]);
            if area.abs() < 1e-12 {
                continue;
            }
            let x0 = (q.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min) - reach)
                .floor()
                .max(0.0) as usize;
            let y0 = (q.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min) - reach)
                .floor()
                .max(0.0) as usize;
            let x1 = ((q.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max) + reach).ceil()
                as usize)
                .min(w);
            let y1 = ((q.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max) + reach).ceil()
                as usize)
                .min(h);
            // Distance from barycentric weight: weight times the altitude.
            let len =
                |a: [f64; 2], b: [f64; 2]| ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
            let alt = [
                area.abs() / len(q[1], q[2]).max(1e-12),
                area.abs() / len(q[2], q[0]).max(1e-12),
                area.abs() / len(q[0], q[1]).max(1e-12),
            ];
            // The other side: the partner of the corner blending most;
            // corners with another partner do not blend.
            let lead = (0..3)
                .max_by(|&a, &b| seams.blend[t[a] as usize].total_cmp(&seams.blend[t[b] as usize]))
                .expect("three corners");
            let pv = seams.partner_view[t[lead] as usize];
            let blending = pv != NONE && sees(f, pv);
            let corner_blend = |k: usize| {
                if seams.partner_view[t[k] as usize] == pv {
                    seams.blend[t[k] as usize] as f64
                } else {
                    0.0
                }
            };

            let d = [
                corrections[t[0] as usize],
                corrections[t[1] as usize],
                corrections[t[2] as usize],
            ];
            for y in y0..y1 {
                for x in x0..x1 {
                    let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                    let w0 = edge(q[1], q[2], px, py) / area;
                    let w1 = edge(q[2], q[0], px, py) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 * alt[0] < -reach || w1 * alt[1] < -reach || w2 * alt[2] < -reach {
                        continue;
                    }
                    let i = y * w + x;
                    if pass == 1 && known[i] {
                        continue;
                    }
                    let bw = [w0, w1, w2];
                    let mix = |v: [[f32; 3]; 3]| {
                        let mut o = [0f32; 3];
                        for k in 0..3 {
                            o[k] = (bw[0] * v[0][k] as f64
                                + bw[1] * v[1][k] as f64
                                + bw[2] * v[2][k] as f64) as f32;
                        }
                        o
                    };
                    field[i] = mix(d);
                    if blending {
                        let weight = (bw[0] * corner_blend(0)
                            + bw[1] * corner_blend(1)
                            + bw[2] * corner_blend(2))
                        .clamp(0.0, 0.5) as f32;
                        if weight > 0.0 {
                            let tri = mesh.triangles[f as usize];
                            blends[i] = Some(PixelBlend {
                                weight,
                                view: pv,
                                point: mix([
                                    mesh.vertices[tri[0] as usize],
                                    mesh.vertices[tri[1] as usize],
                                    mesh.vertices[tri[2] as usize],
                                ]),
                                correction: mix([
                                    seams.partner_correction[t[0] as usize],
                                    seams.partner_correction[t[1] as usize],
                                    seams.partner_correction[t[2] as usize],
                                ]),
                            });
                        }
                    }
                    known[i] = true;
                }
            }
        }
    }
    // Dilate a few pixels into the padding.
    for _ in 0..4 {
        let prev = known.clone();
        let prev_field = field.clone();
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if prev[i] {
                    continue;
                }
                let mut sum = [0f32; 3];
                let mut count = 0.0;
                for (dx, dy) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if prev[j] {
                        for k in 0..3 {
                            sum[k] += prev_field[j][k];
                        }
                        count += 1.0;
                    }
                }
                if count > 0.0 {
                    field[i] = [sum[0] / count, sum[1] / count, sum[2] / count];
                    known[i] = true;
                }
            }
        }
    }
    (field, blends)
}

/// The data cost of view `v` for a triangle (`1 - score / best score`),
/// `None` when it is not among the triangle's candidates.
fn data_cost(c: &[(f32, u32); MAX_CANDIDATES], v: u32) -> Option<f64> {
    c.iter()
        .take_while(|s| s.1 != NONE)
        .find(|s| s.1 == v)
        .map(|s| 1.0 - s.0 as f64 / c[0].0 as f64)
}

/// Chart merging, after the per-triangle sweeps (which stop in local
/// minima of many small charts): a whole chart takes a neighbouring
/// chart's view when every triangle of it has that view as a candidate and
/// the energy (data costs plus `smoothing` per differing neighbour pair)
/// drops. Smallest charts first, a few rounds.
fn merge_charts(
    labels: &mut [u32],
    cands: &[[(f32, u32); MAX_CANDIDATES]],
    neighbours: &[[u32; 3]],
    smoothing: f64,
) {
    let nf = labels.len();
    for _ in 0..8 {
        // Charts under the current labels.
        let mut chart_of = vec![NONE; nf];
        let mut charts: Vec<Vec<u32>> = Vec::new();
        let mut stack = Vec::new();
        for start in 0..nf {
            if chart_of[start] != NONE || labels[start] == NONE {
                continue;
            }
            let id = charts.len() as u32;
            let label = labels[start];
            let mut faces = Vec::new();
            chart_of[start] = id;
            stack.push(start as u32);
            while let Some(f) = stack.pop() {
                faces.push(f);
                for &g in &neighbours[f as usize] {
                    if g != NONE && chart_of[g as usize] == NONE && labels[g as usize] == label {
                        chart_of[g as usize] = id;
                        stack.push(g);
                    }
                }
            }
            charts.push(faces);
        }
        let mut order: Vec<usize> = (0..charts.len()).collect();
        order.sort_by_key(|&c| charts[c].len());
        let mut merged = 0usize;
        let mut options: Vec<u32> = Vec::new();
        for chart in order {
            let faces = &charts[chart];
            let current = labels[faces[0] as usize];
            // Neighbouring labels, and the smoothing change per label.
            options.clear();
            for &f in faces {
                for &g in &neighbours[f as usize] {
                    if g == NONE {
                        continue;
                    }
                    let l = labels[g as usize];
                    if l != NONE && l != current && !options.contains(&l) {
                        options.push(l);
                    }
                }
            }
            let mut best: Option<(f64, u32)> = None;
            for &l in &options {
                let mut delta = 0.0;
                let mut feasible = true;
                for &f in faces {
                    let fc = &cands[f as usize];
                    match (data_cost(fc, l), data_cost(fc, current)) {
                        (Some(new), Some(old)) => delta += new - old,
                        _ => {
                            feasible = false;
                            break;
                        }
                    }
                    for &g in &neighbours[f as usize] {
                        if g == NONE || chart_of[g as usize] == chart as u32 {
                            continue;
                        }
                        let lg = labels[g as usize];
                        if lg == NONE {
                            continue;
                        }
                        let before = (lg != current) as u32 as f64;
                        let after = (lg != l) as u32 as f64;
                        delta += smoothing * (after - before);
                    }
                }
                if feasible && delta < -1e-9 && best.is_none_or(|b| delta < b.0) {
                    best = Some((delta, l));
                }
            }
            if let Some((_, l)) = best {
                for &f in faces {
                    labels[f as usize] = l;
                }
                merged += 1;
            }
        }
        if merged == 0 {
            break;
        }
    }
}

/// Textures `mesh` from the workspace's views.
pub fn texture_mesh(
    ws: &Workspace,
    mesh: &Mesh,
    options: &TextureOptions,
) -> (TexturedMesh, TextureStats) {
    let nf = mesh.triangles.len();
    let (normals, centroids) = face_geometry(mesh);

    // Best candidates per triangle, highest score first.
    let mut cands: Vec<[(f32, u32); MAX_CANDIDATES]> = vec![[(0.0, NONE); MAX_CANDIDATES]; nf];
    let per_view: Vec<Vec<(u32, f32)>> = ws
        .views
        .par_iter()
        .map(|view| view_scores(mesh, &normals, &centroids, view, options))
        .collect();
    for (v, scores) in per_view.into_iter().enumerate() {
        for (f, score) in scores {
            let slots = &mut cands[f as usize];
            if score > slots[MAX_CANDIDATES - 1].0 {
                let mut k = MAX_CANDIDATES - 1;
                while k > 0 && slots[k - 1].0 < score {
                    slots[k] = slots[k - 1];
                    k -= 1;
                }
                slots[k] = (score, v as u32);
            }
        }
    }
    let color = if options.color_correction {
        fit_color_model(ws, &centroids, &cands)
    } else {
        ColorModel::identity(ws.views.len())
    };
    let initial: Vec<u32> = cands.iter().map(|c| c[0].1).collect();
    let neighbours = face_neighbours(mesh);
    let mut labels = initial.clone();
    let seams_before = count_seams(&labels, &neighbours);
    if options.smoothing > 0.0 {
        // Sequential sweeps (each triangle sees its neighbours' latest
        // labels), so neighbours do not swap labels back and forth.
        for _ in 0..options.smoothing_iterations {
            let mut changed = 0usize;
            for f in 0..nf {
                let c = &cands[f];
                if c[0].1 == NONE {
                    continue;
                }
                let best = c[0].0 as f64;
                let mut choice = labels[f];
                let mut lowest = f64::INFINITY;
                for &(score, v) in c.iter().take_while(|s| s.1 != NONE) {
                    let differing = neighbours[f]
                        .iter()
                        .filter(|&&g| {
                            g != NONE && labels[g as usize] != NONE && labels[g as usize] != v
                        })
                        .count();
                    let cost = 1.0 - score as f64 / best + options.smoothing * differing as f64;
                    if cost < lowest - 1e-12 {
                        lowest = cost;
                        choice = v;
                    }
                }
                if choice != labels[f] {
                    labels[f] = choice;
                    changed += 1;
                }
            }
            if changed == 0 {
                break;
            }
        }
    }
    if options.smoothing > 0.0 {
        merge_charts(&mut labels, &cands, &neighbours, options.smoothing);
    }
    let relabelled = labels.iter().zip(&initial).filter(|(a, b)| a != b).count();
    let seams_after = count_seams(&labels, &neighbours);

    // Charts: edge-connected triangles with the same label.
    let mut chart_of = vec![NONE; nf];
    let mut charts: Vec<Chart> = Vec::new();
    let mut stack = Vec::new();
    for start in 0..nf {
        if chart_of[start] != NONE || labels[start] == NONE {
            continue;
        }
        let id = charts.len() as u32;
        let label = labels[start];
        let mut faces = Vec::new();
        chart_of[start] = id;
        stack.push(start as u32);
        while let Some(f) = stack.pop() {
            faces.push(f);
            for &g in &neighbours[f as usize] {
                if g != NONE && chart_of[g as usize] == NONE && labels[g as usize] == label {
                    chart_of[g as usize] = id;
                    stack.push(g);
                }
            }
        }
        let view = &ws.views[label as usize];
        let (mut x0, mut y0, mut x1, mut y1) = (
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        );
        for &f in &faces {
            for &i in &mesh.triangles[f as usize] {
                let (u, v, _) = project(view, &mesh.vertices[i as usize]);
                x0 = x0.min(u);
                y0 = y0.min(v);
                x1 = x1.max(u);
                y1 = y1.max(v);
            }
        }
        let pad = options.padding;
        let (x0, y0) = ((x0 - pad).floor(), (y0 - pad).floor());
        let (x1, y1) = ((x1 + pad).ceil(), (y1 + pad).ceil());
        let max = options.max_atlas_size as f64;
        let scale = options
            .texture_scale
            .min(max / (x1 - x0))
            .min(max / (y1 - y0));
        charts.push(Chart {
            view: label,
            faces,
            x0,
            y0,
            width: (((x1 - x0) * scale).ceil() as usize).clamp(1, options.max_atlas_size),
            height: (((y1 - y0) * scale).ceil() as usize).clamp(1, options.max_atlas_size),
            scale,
            page: 0,
            ax: 0,
            ay: 0,
        });
    }

    // Shelf packing, tallest first, into pages of a common width.
    let used: usize = charts.iter().map(|c| c.width * c.height).sum::<usize>() + 16;
    let side = ((used as f64 * 1.15).sqrt().ceil() as usize)
        .max(charts.iter().map(|c| c.width).max().unwrap_or(4))
        .clamp(4, options.max_atlas_size);
    let mut order: Vec<usize> = (0..charts.len()).collect();
    order.sort_by_key(|&c| std::cmp::Reverse((charts[c].height, charts[c].width)));
    // A 4x4 grey block at the first page's corner for unseen triangles.
    let (mut page, mut x, mut y, mut shelf) = (0usize, 4usize, 0usize, 4usize);
    let mut heights = vec![0usize];
    for &c in &order {
        let (cw, ch) = (charts[c].width, charts[c].height);
        if x + cw > side {
            x = 0;
            y += shelf;
            shelf = 0;
        }
        if y + ch > options.max_atlas_size {
            page += 1;
            heights.push(0);
            x = 0;
            y = 0;
            shelf = 0;
        }
        charts[c].page = page;
        charts[c].ax = x;
        charts[c].ay = y;
        x += cw;
        shelf = shelf.max(ch);
        heights[page] = heights[page].max(y + ch);
    }
    let mut pages: Vec<image::RgbImage> = heights
        .iter()
        .map(|&h| {
            image::RgbImage::from_pixel(side as u32, h.max(4) as u32, image::Rgb([128, 128, 128]))
        })
        .collect();

    // Texture coordinates: one per (chart, vertex).
    let mut uvs: Vec<[f32; 2]> = vec![[2.0, 2.0]];
    let mut uv_chart: Vec<u32> = vec![NONE];
    let mut uv_vertex: Vec<u32> = vec![NONE];
    let mut triangle_uvs = vec![[0u32; 3]; nf];
    let mut triangle_page = vec![0u32; nf];
    let mut index: HashMap<u32, u32> = HashMap::new();
    for (ci, c) in charts.iter().enumerate() {
        index.clear();
        let view = &ws.views[c.view as usize];
        for &f in &c.faces {
            let t = mesh.triangles[f as usize];
            for k in 0..3 {
                let next = uvs.len() as u32;
                let id = *index.entry(t[k]).or_insert_with(|| {
                    let (u, v, _) = project(view, &mesh.vertices[t[k] as usize]);
                    uvs.push([
                        (c.ax as f64 + (u - c.x0) * c.scale) as f32,
                        (c.ay as f64 + (v - c.y0) * c.scale) as f32,
                    ]);
                    uv_chart.push(ci as u32);
                    uv_vertex.push(t[k]);
                    next
                });
                triangle_uvs[f as usize][k] = id;
            }
            triangle_page[f as usize] = c.page as u32;
        }
    }

    let seams = if options.seam_rings > 0 || options.blend_rings > 0 {
        Some(seam_corrections(
            ws,
            mesh,
            &charts,
            &uvs,
            &uv_chart,
            &uv_vertex,
            &triangle_uvs,
            &color,
            options.seam_rings,
            options.blend_rings,
        ))
    } else {
        None
    };
    // The other side's view may blend into a triangle it saw, or failing
    // that one facing it (near a seam the other view saw the neighbouring
    // triangles; the visibility test is strict).
    let sees = |f: u32, v: u32| {
        data_cost(&cands[f as usize], v).is_some()
            || normals[f as usize]
                .dot(&(camera_centre(&ws.views[v as usize]) - centroids[f as usize]))
                > 0.0
    };

    // Copy each chart's box from its view, adding the seam corrections
    // (interpolated over the chart's triangles, then spread to the box's
    // uncovered pixels).
    let blocks: Vec<Vec<[u8; 3]>> = charts
        .par_iter()
        .map(|c| {
            let view = &ws.views[c.view as usize];
            let (w, h) = (c.width, c.height);
            let (fill, blends) = match &seams {
                Some(seams) => chart_correction_field(c, mesh, &uvs, &triangle_uvs, seams, &sees),
                None => (Vec::new(), Vec::new()),
            };
            let mut px = Vec::with_capacity(w * h);
            for j in 0..h {
                for i in 0..w {
                    let u = c.x0 + (i as f64 + 0.5) / c.scale;
                    let v = c.y0 + (j as f64 + 0.5) / c.scale;
                    let own = sample(view, u, v, Some((c.view as usize, &color)));
                    let mut col = [own[0] as f32, own[1] as f32, own[2] as f32];
                    if let Some(d) = fill.get(j * w + i) {
                        for k in 0..3 {
                            col[k] += d[k];
                        }
                    }
                    if let Some(Some(b)) = blends.get(j * w + i) {
                        let other = &ws.views[b.view as usize];
                        let (ou, ov, oz) = project(other, &b.point);
                        if oz > 0.0
                            && ou >= 0.0
                            && ov >= 0.0
                            && ou <= other.width as f64
                            && ov <= other.height as f64
                        {
                            let o = sample(other, ou, ov, Some((b.view as usize, &color)));
                            for k in 0..3 {
                                col[k] = (1.0 - b.weight) * col[k]
                                    + b.weight * (o[k] as f32 + b.correction[k]);
                            }
                        }
                    }
                    px.push([
                        col[0].round().clamp(0.0, 255.0) as u8,
                        col[1].round().clamp(0.0, 255.0) as u8,
                        col[2].round().clamp(0.0, 255.0) as u8,
                    ]);
                }
            }
            px
        })
        .collect();
    for (c, px) in charts.iter().zip(blocks) {
        let img = &mut pages[c.page];
        for j in 0..c.height {
            for i in 0..c.width {
                img.put_pixel(
                    (c.ax + i) as u32,
                    (c.ay + j) as u32,
                    image::Rgb(px[j * c.width + i]),
                );
            }
        }
    }

    // Seam difference: both sides' atlas colours at the shared edge's
    // midpoint.
    let luma = |p: usize, uv: [f32; 2]| {
        let img = &pages[p];
        let x = (uv[0].max(0.0) as u32).min(img.width() - 1);
        let y = (uv[1].max(0.0) as u32).min(img.height() - 1);
        let c = img.get_pixel(x, y).0;
        0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64
    };
    let midpoint = |f: usize, a: u32, b: u32| -> Option<[f32; 2]> {
        let t = mesh.triangles[f];
        let ka = t.iter().position(|&i| i == a)?;
        let kb = t.iter().position(|&i| i == b)?;
        let (ua, ub) = (
            uvs[triangle_uvs[f][ka] as usize],
            uvs[triangle_uvs[f][kb] as usize],
        );
        Some([(ua[0] + ub[0]) / 2.0, (ua[1] + ub[1]) / 2.0])
    };
    let mut pairs: HashMap<(u32, u32), (f64, usize)> = HashMap::new();
    for f in 0..nf {
        for &g in &neighbours[f] {
            let g = g as usize;
            if g == NONE as usize
                || g <= f
                || labels[f] == NONE
                || labels[g] == NONE
                || labels[f] == labels[g]
            {
                continue;
            }
            let shared: Vec<u32> = mesh.triangles[f]
                .iter()
                .copied()
                .filter(|i| mesh.triangles[g].contains(i))
                .collect();
            if let [a, b] = shared[..] {
                if let (Some(mf), Some(mg)) = (midpoint(f, a, b), midpoint(g, a, b)) {
                    let d =
                        luma(triangle_page[f] as usize, mf) - luma(triangle_page[g] as usize, mg);
                    let (cf, cg) = (chart_of[f], chart_of[g]);
                    let (key, d) = if cf < cg {
                        ((cf, cg), d)
                    } else {
                        ((cg, cf), -d)
                    };
                    let e = pairs.entry(key).or_insert((0.0, 0));
                    e.0 += d;
                    e.1 += 1;
                }
            }
        }
    }

    let page_pixels: usize = pages
        .iter()
        .map(|p| (p.width() * p.height()) as usize)
        .sum();
    let stats = TextureStats {
        triangles: nf,
        unseen: labels.iter().filter(|&&l| l == NONE).count(),
        charts: charts.len(),
        relabelled,
        seams_before,
        seams_after,
        pages: pages.len(),
        fill: used as f64 / page_pixels.max(1) as f64,
        seam_difference: {
            let (sum, count) = pairs
                .values()
                .fold((0.0, 0usize), |(s, n), &(d, c)| (s + d.abs(), n + c));
            sum / count.max(1) as f64
        },
        corner_vignetting: color.vignetting.iter().map(|v| v[1]).sum::<f64>().exp(),
        gain_spread: {
            let g = color.gains.iter().map(|g| g[1]);
            (g.clone().fold(f64::NEG_INFINITY, f64::max) - g.fold(f64::INFINITY, f64::min)).exp()
        },
    };
    (
        TexturedMesh {
            vertices: mesh.vertices.clone(),
            triangles: mesh.triangles.clone(),
            uvs,
            triangle_uvs,
            triangle_page,
            pages,
        },
        stats,
    )
}

impl TexturedMesh {
    /// Writes `<dir>/<stem>.obj`, `<stem>.mtl` and `<stem>_<page>.png`.
    /// `offset` is added to the vertices (e.g. to go back to projected
    /// coordinates from a shifted model frame).
    pub fn write_obj(&self, dir: &Path, stem: &str, offset: [f64; 3]) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let mut mtl = BufWriter::new(File::create(dir.join(format!("{stem}.mtl")))?);
        for (p, page) in self.pages.iter().enumerate() {
            let png = format!("{stem}_{p}.png");
            page.save(dir.join(&png)).map_err(std::io::Error::other)?;
            writeln!(
                mtl,
                "newmtl page{p}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nillum 1\nmap_Kd {png}\n"
            )?;
        }
        mtl.flush()?;
        let mut obj = BufWriter::new(File::create(dir.join(format!("{stem}.obj")))?);
        writeln!(obj, "# visloc-rs textured mesh\nmtllib {stem}.mtl")?;
        for v in &self.vertices {
            writeln!(
                obj,
                "v {} {} {}",
                v[0] as f64 + offset[0],
                v[1] as f64 + offset[1],
                v[2] as f64 + offset[2]
            )?;
        }
        // UVs per page dimensions: a coordinate belongs to one page (the
        // shared grey texel is on page 0 and only used there or rescaled
        // below).
        let mut uv_page = vec![0u32; self.uvs.len()];
        for (t, &p) in self.triangle_uvs.iter().zip(&self.triangle_page) {
            for &i in t {
                uv_page[i as usize] = p;
            }
        }
        for (uv, &p) in self.uvs.iter().zip(&uv_page) {
            let page = &self.pages[p as usize];
            writeln!(
                obj,
                "vt {:.7} {:.7}",
                uv[0] as f64 / page.width() as f64,
                1.0 - uv[1] as f64 / page.height() as f64
            )?;
        }
        let mut by_page: Vec<Vec<usize>> = vec![Vec::new(); self.pages.len()];
        for (f, &p) in self.triangle_page.iter().enumerate() {
            by_page[p as usize].push(f);
        }
        for (p, faces) in by_page.iter().enumerate() {
            if faces.is_empty() {
                continue;
            }
            writeln!(obj, "usemtl page{p}")?;
            for &f in faces {
                let t = self.triangles[f];
                let u = self.triangle_uvs[f];
                writeln!(
                    obj,
                    "f {}/{} {}/{} {}/{}",
                    t[0] + 1,
                    u[0] + 1,
                    t[1] + 1,
                    u[1] + 1,
                    t[2] + 1,
                    u[2] + 1
                )?;
            }
        }
        obj.flush()
    }
}

/// Reads a triangle mesh from a PLY file (binary little endian or ASCII;
/// vertex `x y z`, optional `red green blue`, and faces with a vertex
/// index list; polygons are fanned into triangles).
pub fn read_mesh_ply(path: &Path) -> std::io::Result<Mesh> {
    let data = std::fs::read(path)?;
    let bad = |m: &str| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{}: {m}", path.display()),
        )
    };
    let end = data
        .windows(11)
        .position(|w| w == b"end_header\n")
        .ok_or_else(|| bad("no end_header"))?
        + 11;
    let header = std::str::from_utf8(&data[..end]).map_err(|_| bad("header is not UTF-8"))?;
    #[derive(Clone)]
    enum Prop {
        Scalar(String, String),
        List(String, String, String),
    }
    let mut elements: Vec<(String, usize, Vec<Prop>)> = Vec::new();
    let mut ascii = false;
    for line in header.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.as_slice() {
            ["format", "ascii", ..] => ascii = true,
            ["format", "binary_little_endian", ..] => {}
            ["format", ..] => return Err(bad("only ASCII and binary little-endian PLY")),
            ["element", name, n] => elements.push((
                name.to_string(),
                n.parse().map_err(|_| bad("element count"))?,
                Vec::new(),
            )),
            ["property", "list", c, t, name] => elements
                .last_mut()
                .ok_or_else(|| bad("property before element"))?
                .2
                .push(Prop::List(c.to_string(), t.to_string(), name.to_string())),
            ["property", t, name] => elements
                .last_mut()
                .ok_or_else(|| bad("property before element"))?
                .2
                .push(Prop::Scalar(t.to_string(), name.to_string())),
            _ => {}
        }
    }
    let size = |t: &str| match t {
        "char" | "uchar" | "int8" | "uint8" => Ok(1),
        "short" | "ushort" | "int16" | "uint16" => Ok(2),
        "int" | "uint" | "float" | "int32" | "uint32" | "float32" => Ok(4),
        "double" | "float64" => Ok(8),
        _ => Err(bad("unknown property type")),
    };
    let mut pos = end;
    let mut tokens = if ascii {
        std::str::from_utf8(&data[end..])
            .map_err(|_| bad("body is not UTF-8"))?
            .split_whitespace()
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    }
    .into_iter();
    let mut read = |t: &str| -> std::io::Result<f64> {
        if ascii {
            return tokens
                .next()
                .and_then(|s| s.parse::<f64>().ok())
                .ok_or_else(|| bad("truncated ASCII body"));
        }
        let n = size(t)?;
        let b = data
            .get(pos..pos + n)
            .ok_or_else(|| bad("truncated body"))?;
        pos += n;
        Ok(match t {
            "char" | "int8" => b[0] as i8 as f64,
            "uchar" | "uint8" => b[0] as f64,
            "short" | "int16" => i16::from_le_bytes([b[0], b[1]]) as f64,
            "ushort" | "uint16" => u16::from_le_bytes([b[0], b[1]]) as f64,
            "int" | "int32" => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            "uint" | "uint32" => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            "float" | "float32" => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            _ => f64::from_le_bytes(b.try_into().expect("8 bytes")),
        })
    };
    let mut mesh = Mesh {
        vertices: Vec::new(),
        colors: Vec::new(),
        triangles: Vec::new(),
    };
    for (name, count, props) in &elements {
        for _ in 0..*count {
            let mut xyz = [0f32; 3];
            let mut rgb = [200u8; 3];
            for p in props {
                match p {
                    Prop::Scalar(t, n) => {
                        let v = read(t)?;
                        match n.as_str() {
                            "x" => xyz[0] = v as f32,
                            "y" => xyz[1] = v as f32,
                            "z" => xyz[2] = v as f32,
                            "red" => rgb[0] = v as u8,
                            "green" => rgb[1] = v as u8,
                            "blue" => rgb[2] = v as u8,
                            _ => {}
                        }
                    }
                    Prop::List(c, t, n) => {
                        let len = read(c)? as usize;
                        let mut idx = Vec::with_capacity(len);
                        for _ in 0..len {
                            idx.push(read(t)? as u32);
                        }
                        if name == "face" && (n == "vertex_indices" || n == "vertex_index") {
                            for k in 1..idx.len().saturating_sub(1) {
                                mesh.triangles.push([idx[0], idx[k], idx[k + 1]]);
                            }
                        }
                    }
                }
            }
            if name == "vertex" {
                mesh.vertices.push(xyz);
                mesh.colors.push(rgb);
            }
        }
    }
    let nv = mesh.vertices.len() as u32;
    if mesh.triangles.iter().flatten().any(|&i| i >= nv) {
        return Err(bad("face index out of range"));
    }
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Matrix3;

    fn view(name: &str, rgb: [u8; 3]) -> View {
        View {
            name: name.into(),
            width: 64,
            height: 64,
            fx: 64.0,
            fy: 64.0,
            cx: 32.0,
            cy: 32.0,
            rotation: Matrix3::identity(),
            translation: Vector3::new(0.0, 0.0, 2.0),
            gray: Vec::new(),
            rgb: vec![rgb; 64 * 64],
            depth_range: (1.0, 3.0),
            median_depth: 2.0,
            sources: Vec::new(),
        }
    }

    /// A unit square at z = 0 as two triangles, facing -z (the camera).
    fn square() -> Mesh {
        Mesh {
            vertices: vec![
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.5, 0.5, 0.0],
                [-0.5, 0.5, 0.0],
            ],
            colors: vec![[0; 3]; 4],
            triangles: vec![[0, 2, 1], [0, 3, 2]],
        }
    }

    #[test]
    fn closer_view_wins_and_uvs_land_on_its_colour() {
        let far = view("far", [10, 10, 10]);
        let mut near = view("near", [200, 50, 50]);
        near.translation = Vector3::new(0.0, 0.0, 1.5);
        let ws = Workspace {
            views: vec![far, near],
        };
        let (tm, stats) = texture_mesh(&ws, &square(), &TextureOptions::default());
        assert_eq!(stats.unseen, 0);
        assert_eq!(stats.charts, 1);
        for t in &tm.triangle_uvs {
            for &i in t {
                let uv = tm.uvs[i as usize];
                let p = tm.pages[0].get_pixel(uv[0] as u32, uv[1] as u32);
                assert_eq!(p.0, [200, 50, 50]);
            }
        }
    }

    #[test]
    fn occluded_view_is_not_used() {
        // The near view sees a second square in front of the first.
        let mut mesh = square();
        mesh.vertices.extend([
            [-0.6, -0.6, -0.5],
            [0.6, -0.6, -0.5],
            [0.6, 0.6, -0.5],
            [-0.6, 0.6, -0.5],
        ]);
        mesh.triangles.extend([[4, 6, 5], [4, 7, 6]]);
        let ws = Workspace {
            views: vec![view("a", [1, 2, 3])],
        };
        let (_, stats) = texture_mesh(&ws, &mesh, &TextureOptions::default());
        assert_eq!(stats.unseen, 2);
    }

    /// A 20 x 20 grid of squares at z = 0, two triangles each.
    fn grid() -> Mesh {
        let n = 20;
        let mut m = Mesh {
            vertices: Vec::new(),
            colors: Vec::new(),
            triangles: Vec::new(),
        };
        for j in 0..=n {
            for i in 0..=n {
                m.vertices
                    .push([i as f32 / n as f32 - 0.5, j as f32 / n as f32 - 0.5, 0.0]);
                m.colors.push([0; 3]);
            }
        }
        let id = |i: u32, j: u32| j * (n + 1) + i;
        for j in 0..n {
            for i in 0..n {
                m.triangles.push([id(i, j), id(i + 1, j + 1), id(i + 1, j)]);
                m.triangles.push([id(i, j), id(i, j + 1), id(i + 1, j + 1)]);
            }
        }
        m
    }

    #[test]
    fn colour_correction_levels_view_gains() {
        // Two views of a uniform surface, one 1.5 times brighter.
        let a = view("a", [100, 100, 100]);
        let mut b = view("b", [150, 150, 150]);
        b.translation = Vector3::new(0.05, 0.0, 2.0);
        let ws = Workspace { views: vec![a, b] };
        let (tm, stats) = texture_mesh(&ws, &grid(), &TextureOptions::default());
        assert!(
            (stats.gain_spread - 1.5).abs() < 0.02,
            "{}",
            stats.gain_spread
        );
        assert!((stats.corner_vignetting - 1.0).abs() < 0.05);
        // Every textured corner lands on the levelled grey (~122).
        for t in &tm.triangle_uvs {
            for &i in t {
                let uv = tm.uvs[i as usize];
                let p = tm.pages[0].get_pixel(uv[0] as u32, uv[1] as u32).0[0];
                assert!((p as i32 - 122).abs() <= 2, "{p}");
            }
        }
    }

    #[test]
    fn ply_round_trip() {
        let dir = std::env::temp_dir().join(format!("visloc_tex_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.ply");
        let m = square();
        m.write_ply(&path).unwrap();
        let r = read_mesh_ply(&path).unwrap();
        // The writer renumbers vertices in first-use order.
        let corners = |m: &Mesh| -> Vec<[f32; 3]> {
            m.triangles
                .iter()
                .flatten()
                .map(|&i| m.vertices[i as usize])
                .collect()
        };
        assert_eq!(corners(&r), corners(&m));
        std::fs::remove_dir_all(&dir).ok();
    }
}
