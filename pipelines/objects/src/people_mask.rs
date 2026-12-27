//! The pixels of people, and of the bags they carry, in an image: what
//! moves in a filmed scene and should stay out of its reconstruction.
//!
//! [`PeopleSegmenter`] runs an RF-DETR Seg model (Robinson et al., "RF-DETR:
//! Neural Architecture Search for Real-Time Detection Transformers";
//! Apache-2.0) with ONNX Runtime, behind the `onnx-inference` feature.
//! Without it, loading fails with [`PeopleMaskError::FeatureDisabled`]. No
//! model is bundled; `ort` loads the ONNX Runtime library at run time, from
//! `ORT_DYLIB_PATH` or the system library path. The model's contract:
//!
//! - **Input** `(1, 3, N, N)` f32: the image stretched to a square, RGB,
//!   ImageNet mean and deviation. `N` is read from the model.
//! - **Outputs**, told apart by their shapes: class logits `(1, Q, C)`, boxes
//!   `(1, Q, 4)` as centre and size in 0–1, mask logits `(1, Q, M, M)` over
//!   the whole input. Classes are COCO's original ids (1 is a person).
//!
//! The model sees a small square, in which a person across the hall is a few
//! pixels, so an image is looked at in windows ([`windows`]): squares along
//! its long side (a dual-fisheye frame's two lenses), then four overlapping
//! parts of each. What any of them finds is masked.

use std::fmt;
use std::path::Path;

use crate::bbox::BBox;
use crate::image::RgbImage;

/// COCO's original category id of a person.
pub const PERSON: usize = 1;
/// COCO's original category ids of a backpack, a handbag and a suitcase.
pub const BAGS: [usize; 3] = [27, 31, 33];

/// What [`PeopleSegmenter`] masks.
#[derive(Debug, Clone, PartialEq)]
pub struct PeopleMaskConfig {
    /// Take detections scored above this (0.3). Low, because a missed person
    /// costs a ghost, and a false one a few pixels of one frame.
    pub score_threshold: f64,
    /// Also mask the bags whose box, grown by a quarter, meets a person's
    /// (true). The others, such as a shop's, stay.
    pub bags: bool,
    /// Grow the mask by this fraction of the image's short side (0.005),
    /// over the edges the model's coarse masks cut off.
    pub grow: f64,
}

impl Default for PeopleMaskConfig {
    fn default() -> Self {
        Self {
            score_threshold: 0.3,
            bags: true,
            grow: 0.005,
        }
    }
}

/// A rectangle of image pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

/// The windows of a `width x height` image the model looks at: about square
/// ones that cover its long side, and four of 60% of the size in the corners
/// of each.
pub fn windows(width: usize, height: usize) -> Vec<Window> {
    let (long, short) = (width.max(height), width.min(height));
    if short == 0 {
        return Vec::new();
    }
    // A little longer than square is stretched, not cut in two.
    let n = ((long as f64 / short as f64 - 0.1).ceil() as usize).max(1);
    let side = short.max(long.div_ceil(n));
    let mut out = Vec::with_capacity(5 * n);
    for i in 0..n {
        let start = (long - side) * i / (n - 1).max(1);
        let whole = if width >= height {
            Window {
                x: start,
                y: 0,
                width: side,
                height: short,
            }
        } else {
            Window {
                x: 0,
                y: start,
                width: short,
                height: side,
            }
        };
        out.push(whole);
        let (w, h) = (
            (whole.width * 3).div_ceil(5),
            (whole.height * 3).div_ceil(5),
        );
        for dy in [0, whole.height - h] {
            for dx in [0, whole.width - w] {
                out.push(Window {
                    x: whole.x + dx,
                    y: whole.y + dy,
                    width: w,
                    height: h,
                });
            }
        }
    }
    out
}

/// For each of `output` samples across `len` pixels from `start`: the first
/// pixel it averages and the weights, a triangle as wide as the step (at
/// least a pixel each way, so enlarging is bilinear).
fn triangle_weights(start: usize, len: usize, output: usize) -> Vec<(usize, Vec<f32>)> {
    let step = len as f64 / output as f64;
    let radius = step.max(1.0);
    (0..output)
        .map(|i| {
            let centre = (i as f64 + 0.5) * step;
            let first = (centre - radius).floor().max(0.0) as usize;
            let last = ((centre + radius).ceil() as usize).min(len);
            let raw: Vec<f64> = (first..last)
                .map(|p| (1.0 - (p as f64 + 0.5 - centre).abs() / radius).max(0.0))
                .collect();
            let sum: f64 = raw.iter().sum();
            let weights = raw.iter().map(|w| (w / sum) as f32).collect();
            (start + first, weights)
        })
        .collect()
}

/// The model's input for a window of `image`: `(3, size, size)`, RGB.
pub fn input_tensor(image: &RgbImage, window: Window, size: usize) -> Vec<f32> {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const DEVIATION: [f32; 3] = [0.229, 0.224, 0.225];
    let columns = triangle_weights(window.x, window.width, size);
    let rows = triangle_weights(window.y, window.height, size);
    let data = image.data();
    // Across first, for the rows of the window.
    let mut across = vec![0.0f32; window.height * size * 3];
    for (y, out) in across.chunks_exact_mut(size * 3).enumerate() {
        let row = &data[3 * (window.y + y) * image.width()..];
        for ((first, weights), out) in columns.iter().zip(out.chunks_exact_mut(3)) {
            for (w, p) in weights.iter().zip(row[3 * first..].chunks_exact(3)) {
                for (o, &v) in out.iter_mut().zip(p) {
                    *o += w * v as f32;
                }
            }
        }
    }
    let plane = size * size;
    let mut tensor = vec![0.0f32; 3 * plane];
    let mut line = vec![0.0f32; size * 3];
    for (y, (first, weights)) in rows.iter().enumerate() {
        line.fill(0.0);
        let from = first - window.y;
        for (w, row) in weights
            .iter()
            .zip(across[from * size * 3..].chunks_exact(size * 3))
        {
            for (o, v) in line.iter_mut().zip(row) {
                *o += w * v;
            }
        }
        for (x, p) in line.chunks_exact(3).enumerate() {
            for c in 0..3 {
                tensor[c * plane + y * size + x] = (p[c] / 255.0 - MEAN[c]) / DEVIATION[c];
            }
        }
    }
    tensor
}

/// The model's outputs for one window, without the batch dimension.
#[derive(Debug, Clone, Copy)]
pub struct Output<'a> {
    /// `queries x classes` logits.
    pub logits: &'a [f32],
    /// `queries x 4`.
    pub boxes: &'a [f32],
    /// `queries x mask_height x mask_width` logits.
    pub masks: &'a [f32],
    pub queries: usize,
    pub mask_width: usize,
    pub mask_height: usize,
}

/// A person or a bag found in a window.
#[derive(Debug, Clone, PartialEq)]
pub struct Found {
    /// [`PERSON`] or one of [`BAGS`].
    pub class: usize,
    pub score: f64,
    /// In image pixels.
    pub bbox: BBox,
    window: Window,
    /// Mask logits over the window, `mask_width` to a row.
    mask: Vec<f32>,
    mask_width: usize,
}

/// The people and bags in one window's output; an error if its sizes do not
/// fit together.
pub fn decode(
    output: &Output<'_>,
    window: Window,
    score_threshold: f64,
) -> Result<Vec<Found>, String> {
    let q = output.queries;
    let classes = output.logits.len().checked_div(q).unwrap_or(0);
    let cells = output.mask_width * output.mask_height;
    if classes <= BAGS[2]
        || cells == 0
        || output.logits.len() != q * classes
        || output.boxes.len() != 4 * q
        || output.masks.len() != q * cells
    {
        return Err(format!(
            "{q} queries with {} logits, {} box values and {} mask values: not an RF-DETR Seg \
             model of COCO's 91 classes",
            output.logits.len(),
            output.boxes.len(),
            output.masks.len()
        ));
    }
    let mut found = Vec::new();
    for ((logits, b), mask) in output
        .logits
        .chunks_exact(classes)
        .zip(output.boxes.chunks_exact(4))
        .zip(output.masks.chunks_exact(cells))
    {
        let best = std::iter::once(PERSON)
            .chain(BAGS)
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap_or(PERSON);
        let score = 1.0 / (1.0 + (-f64::from(logits[best])).exp());
        // Also drops a NaN.
        if score.partial_cmp(&score_threshold) != Some(std::cmp::Ordering::Greater) {
            continue;
        }
        let (w, h) = (window.width as f64, window.height as f64);
        let [cx, cy, bw, bh] = [b[0], b[1], b[2], b[3]].map(f64::from);
        let (x, y) = (window.x as f64, window.y as f64);
        found.push(Found {
            class: best,
            score,
            bbox: BBox::new(
                x + (cx - 0.5 * bw) * w,
                y + (cy - 0.5 * bh) * h,
                x + (cx + 0.5 * bw) * w,
                y + (cy + 0.5 * bh) * h,
            ),
            window,
            mask: mask.to_vec(),
            mask_width: output.mask_width,
        });
    }
    Ok(found)
}

/// The mask of what was found in a `width x height` image's windows, `true`
/// on people and the bags with them.
pub fn paint(found: &[Found], width: usize, height: usize, config: &PeopleMaskConfig) -> Vec<bool> {
    let mut out = vec![false; width * height];
    let people: Vec<&BBox> = found
        .iter()
        .filter(|f| f.class == PERSON)
        .map(|f| &f.bbox)
        .collect();
    let carried = |bag: &BBox| {
        let (gx, gy) = (
            0.25 * (bag.x_max - bag.x_min),
            0.25 * (bag.y_max - bag.y_min),
        );
        people.iter().any(|p| {
            bag.x_min - gx < p.x_max
                && bag.x_max + gx > p.x_min
                && bag.y_min - gy < p.y_max
                && bag.y_max + gy > p.y_min
        })
    };
    for f in found {
        if f.class != PERSON && !(config.bags && carried(&f.bbox)) {
            continue;
        }
        let (mw, w) = (f.mask_width, f.window);
        let mh = f.mask.len() / mw;
        let columns = bilinear(w.width, mw);
        for (y, (y0, y1, fy)) in bilinear(w.height, mh).into_iter().enumerate() {
            let row = &mut out[(w.y + y) * width + w.x..][..w.width];
            let (top, bottom) = (&f.mask[y0 * mw..][..mw], &f.mask[y1 * mw..][..mw]);
            for (o, &(x0, x1, fx)) in row.iter_mut().zip(&columns) {
                let a = top[x0] * (1.0 - fx) + top[x1] * fx;
                let b = bottom[x0] * (1.0 - fx) + bottom[x1] * fx;
                *o |= a * (1.0 - fy) + b * fy > 0.0;
            }
        }
    }
    let radius = (config.grow * width.min(height) as f64).round() as usize;
    grow(&mut out, width, radius);
    out
}

/// For each of `output` pixels over `input` samples: the two it lies
/// between and the weight of the second.
fn bilinear(output: usize, input: usize) -> Vec<(usize, usize, f32)> {
    let ratio = input as f64 / output as f64;
    (0..output)
        .map(|i| {
            let p = ((i as f64 + 0.5) * ratio - 0.5).clamp(0.0, (input - 1) as f64);
            let first = p as usize;
            (first, (first + 1).min(input - 1), (p - first as f64) as f32)
        })
        .collect()
}

/// Grow the true pixels of a mask by `radius` in x and y.
fn grow(mask: &mut [bool], width: usize, radius: usize) {
    if radius == 0 || width == 0 {
        return;
    }
    let height = mask.len() / width;
    let mut line = Vec::new();
    let mut pass = |start: usize, step: usize, n: usize| {
        line.clear();
        line.extend((0..n).map(|i| mask[start + i * step]));
        // The distance to the last true pixel, forwards then backwards.
        for backwards in [false, true] {
            let mut since = radius + 1;
            for k in 0..n {
                let i = if backwards { n - 1 - k } else { k };
                since = if line[i] { 0 } else { since + 1 };
                if since <= radius {
                    mask[start + i * step] = true;
                }
            }
        }
    };
    for y in 0..height {
        pass(y * width, 1, width);
    }
    for x in 0..width {
        pass(x, width, height);
    }
}

/// Errors of [`PeopleSegmenter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PeopleMaskError {
    /// The `onnx-inference` feature was not compiled in.
    FeatureDisabled,
    /// The model is not an RF-DETR Seg one ([module docs](self)).
    Model(String),
    /// An ONNX Runtime error.
    OnnxRuntime(String),
}

impl fmt::Display for PeopleMaskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FeatureDisabled => write!(
                f,
                "masking people needs the `onnx-inference` feature of visloc-objects"
            ),
            Self::Model(message) => write!(f, "unexpected segmentation model: {message}"),
            Self::OnnxRuntime(message) => write!(f, "ONNX Runtime error: {message}"),
        }
    }
}

impl std::error::Error for PeopleMaskError {}

/// An RF-DETR Seg model that masks people ([module docs](self)).
pub struct PeopleSegmenter {
    pub config: PeopleMaskConfig,
    #[cfg(feature = "onnx-inference")]
    size: usize,
    #[cfg(feature = "onnx-inference")]
    session: ort::session::Session,
}

#[cfg(not(feature = "onnx-inference"))]
impl PeopleSegmenter {
    /// **Stub:** without the `onnx-inference` feature this always fails.
    pub fn load_from_path<P: AsRef<Path>>(
        _path: P,
        _config: PeopleMaskConfig,
    ) -> Result<Self, PeopleMaskError> {
        Err(PeopleMaskError::FeatureDisabled)
    }

    /// **Stub:** without the `onnx-inference` feature this always fails.
    pub fn mask(&mut self, _image: &RgbImage) -> Result<Vec<bool>, PeopleMaskError> {
        Err(PeopleMaskError::FeatureDisabled)
    }
}

#[cfg(feature = "onnx-inference")]
fn runtime_error<E: fmt::Display>(error: E) -> PeopleMaskError {
    PeopleMaskError::OnnxRuntime(error.to_string())
}

#[cfg(feature = "onnx-inference")]
impl PeopleSegmenter {
    /// Load an RF-DETR Seg ONNX model.
    pub fn load_from_path<P: AsRef<Path>>(
        path: P,
        config: PeopleMaskConfig,
    ) -> Result<Self, PeopleMaskError> {
        let session = ort::session::Session::builder()
            .map_err(runtime_error)?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::All)
            .map_err(runtime_error)?
            .commit_from_file(path.as_ref())
            .map_err(runtime_error)?;
        let size = match session.inputs() {
            [input] => input
                .dtype()
                .tensor_shape()
                .and_then(|shape| match shape[..] {
                    [_, 3, h, w] if h == w && h > 0 => usize::try_from(h).ok(),
                    _ => None,
                }),
            _ => None,
        }
        .ok_or_else(|| PeopleMaskError::Model("its input is not one (1, 3, N, N) image".into()))?;
        Ok(Self {
            config,
            size,
            session,
        })
    }

    /// The pixels of `image` on people and the bags with them (`true`),
    /// row-major.
    pub fn mask(&mut self, image: &RgbImage) -> Result<Vec<bool>, PeopleMaskError> {
        let mut found = Vec::new();
        for window in windows(image.width(), image.height()) {
            let input = input_tensor(image, window, self.size);
            let tensor = ort::value::Tensor::from_array((
                [1usize, 3, self.size, self.size],
                input.into_boxed_slice(),
            ))
            .map_err(runtime_error)?;
            let outputs = self
                .session
                .run(ort::inputs![tensor])
                .map_err(runtime_error)?;
            let (mut logits, mut boxes, mut masks) = (None, None, None);
            for i in 0..outputs.len() {
                let (shape, values) = outputs[i]
                    .try_extract_tensor::<f32>()
                    .map_err(runtime_error)?;
                match shape[..] {
                    [1, _, 4] => boxes = Some(values),
                    [1, _, _] => logits = Some(values),
                    [1, q, h, w] => masks = Some((values, q as usize, h as usize, w as usize)),
                    _ => {}
                }
            }
            let (Some(logits), Some(boxes), Some((masks, queries, mask_height, mask_width))) =
                (logits, boxes, masks)
            else {
                return Err(PeopleMaskError::Model(
                    "it does not give class logits, boxes and masks".into(),
                ));
            };
            let output = Output {
                logits,
                boxes,
                masks,
                queries,
                mask_width,
                mask_height,
            };
            found.extend(
                decode(&output, window, self.config.score_threshold)
                    .map_err(PeopleMaskError::Model)?,
            );
        }
        Ok(paint(&found, image.width(), image.height(), &self.config))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_the_image() {
        // Two lenses side by side: each its own, whole and in four parts.
        let w = windows(2880, 1440);
        assert_eq!(w.len(), 10);
        for (lens, x) in [(0, 0), (5, 1440)] {
            let whole = Window {
                x,
                y: 0,
                width: 1440,
                height: 1440,
            };
            assert_eq!(w[lens], whole);
        }
        for (width, height) in [(640, 480), (1080, 1920), (100, 99), (2050, 1000), (7, 1)] {
            let mut seen = vec![0u32; width * height];
            for w in windows(width, height) {
                assert!(w.width.max(w.height) <= 2 * w.width.min(w.height));
                for y in w.y..w.y + w.height {
                    for x in w.x..w.x + w.width {
                        seen[y * width + x] += 1;
                    }
                }
            }
            // At least by a whole window and by a part of one.
            assert!(seen.iter().all(|&n| n >= 2), "{width}x{height}");
        }
        assert!(windows(0, 10).is_empty());
    }

    #[test]
    fn the_input_is_the_window_averaged_and_normalized() {
        // Stripes one pixel wide in the window average to grey.
        let (w, h) = (80, 60);
        let mut data = vec![7u8; w * h * 3];
        for y in 10..50 {
            for x in 20..60 {
                let v = if x % 2 == 0 { 200 } else { 100 };
                data[3 * (y * w + x)..][..3].copy_from_slice(&[v, 0, 255]);
            }
        }
        let image = RgbImage::new(w, h, data).unwrap();
        let window = Window {
            x: 20,
            y: 10,
            width: 40,
            height: 40,
        };
        let t = input_tensor(&image, window, 4);
        assert_eq!(t.len(), 48);
        let red = (150.0 / 255.0 - 0.485) / 0.229;
        for p in 0..16 {
            assert!((t[p] - red).abs() < 0.05, "{} {red}", t[p]);
            assert!((t[16 + p] + 0.456 / 0.224).abs() < 1e-4);
            assert!((t[32 + p] - (1.0 - 0.406) / 0.225).abs() < 1e-4);
        }
    }

    /// Outputs with one query per `(class, box)`, its mask the box itself on
    /// a 10 x 10 grid.
    fn output(found: &[(usize, f32, [f32; 4])]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (mut logits, mut boxes, mut masks) = (Vec::new(), Vec::new(), Vec::new());
        for &(class, logit, [x0, y0, x1, y1]) in found {
            let mut row = vec![-9.0; 91];
            row[class] = logit;
            logits.extend(row);
            boxes.extend([0.5 * (x0 + x1), 0.5 * (y0 + y1), x1 - x0, y1 - y0]);
            masks.extend((0..100).map(|i| {
                let (x, y) = ((i % 10) as f32 / 10.0 + 0.05, (i / 10) as f32 / 10.0 + 0.05);
                let inside = x > x0 && x < x1 && y > y0 && y < y1;
                if inside {
                    5.0
                } else {
                    -5.0
                }
            }));
        }
        (logits, boxes, masks)
    }

    #[test]
    fn masks_people_and_the_bags_with_them() {
        let (logits, boxes, masks) = output(&[
            (PERSON, 3.0, [0.1, 0.1, 0.3, 0.7]),
            // Beside them, and across the room.
            (33, 2.0, [0.3, 0.5, 0.4, 0.7]),
            (33, 2.0, [0.8, 0.5, 0.9, 0.7]),
            // Below the threshold, and a chair.
            (PERSON, -2.0, [0.6, 0.1, 0.7, 0.3]),
            (62, 5.0, [0.6, 0.7, 0.9, 0.9]),
        ]);
        let out = Output {
            logits: &logits,
            boxes: &boxes,
            masks: &masks,
            queries: 5,
            mask_width: 10,
            mask_height: 10,
        };
        // A window in the right half of a 200 x 100 image.
        let window = Window {
            x: 100,
            y: 0,
            width: 100,
            height: 100,
        };
        let found = decode(&out, window, 0.3).unwrap();
        assert_eq!(found.len(), 3);
        assert!((found[0].bbox.x_min - 110.0).abs() < 1e-3);
        let mut config = PeopleMaskConfig {
            grow: 0.0,
            ..Default::default()
        };
        let at = |m: &[bool], x: usize, y: usize| m[y * 200 + x];
        let m = paint(&found, 200, 100, &config);
        assert!(at(&m, 120, 40) && at(&m, 135, 60));
        assert!(!at(&m, 185, 60) && !at(&m, 165, 20) && !at(&m, 175, 80) && !at(&m, 20, 40));
        // The person 20 x 60 px, the suitcase 10 x 20.
        let n = m.iter().filter(|&&m| m).count();
        assert!((1300..1500).contains(&n), "{n}");
        config.grow = 0.03;
        let grown = paint(&found, 200, 100, &config);
        assert!(m.iter().zip(&grown).all(|(a, b)| !a || *b));
        assert!(!at(&m, 108, 40) && at(&grown, 108, 40) && !at(&grown, 105, 40));
        config.bags = false;
        assert!(!at(&paint(&found, 200, 100, &config), 138, 60));

        let short = Output {
            masks: &masks[1..],
            ..out
        };
        assert!(decode(&short, window, 0.3).is_err());
    }

    #[test]
    fn growing_is_a_square_around_each_pixel() {
        let (w, h) = (12, 9);
        let mut m = vec![false; w * h];
        m[4 * w + 5] = true;
        m[0] = true;
        grow(&mut m, w, 2);
        for y in 0..h {
            for x in 0..w {
                let want = (x.abs_diff(5) <= 2 && y.abs_diff(4) <= 2) || (x <= 2 && y <= 2);
                assert_eq!(m[y * w + x], want, "{x} {y}");
            }
        }
    }

    #[cfg(not(feature = "onnx-inference"))]
    #[test]
    fn without_the_feature_loading_fails_cleanly() {
        let error = PeopleSegmenter::load_from_path("missing.onnx", Default::default())
            .err()
            .unwrap();
        assert_eq!(error, PeopleMaskError::FeatureDisabled);
    }
}
