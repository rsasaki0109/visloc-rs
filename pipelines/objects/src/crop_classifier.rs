//! A small CNN that names what a candidate's box shows in the image, run
//! without a framework.
//!
//! `scripts/train_crop_classifier.py` trains it (PyTorch, on SemanticKITTI's
//! LiDAR classes) and, with `--save-weights`, writes it in the format that
//! [`CropClassifier::from_bytes`] reads. The network is four blocks of two
//! 3 x 3 convolutions with batch normalisation (folded into the
//! convolutions on export) and ReLU, each block ending in a 2 x 2 max pool,
//! then a global average pool and a linear layer. Its input is the box,
//! grown by 10 % each way, resized to a square of grey levels the way
//! Pillow's bilinear `resize` with a `box` does ([`CropClassifier::crop`]),
//! so the network sees the crops it was trained on.
//!
//! The weights file: text lines `visloc-crop-cnn 1`, `size N`, `mean M`,
//! `std S`, `classes A,B,...`, `channels C1,C2,...` and `end`, then
//! little-endian `f32`s. For each convolution in order, its weights
//! (`[output][input][3][3]`) and its bias; then the linear layer's weights
//! (`[class][channel]`) and bias.

use std::fmt;

use crate::stereo::GrayView;

/// A trained crop classifier (see the module docs).
#[derive(Clone, Debug)]
pub struct CropClassifier {
    size: usize,
    mean: f32,
    std: f32,
    classes: Vec<String>,
    convolutions: Vec<Convolution>,
    linear_weights: Vec<f32>,
    linear_bias: Vec<f32>,
}

/// A 3 x 3 convolution, padded by one pixel, with its bias.
#[derive(Clone, Debug)]
struct Convolution {
    inputs: usize,
    outputs: usize,
    /// `[output][input][3][3]`.
    weights: Vec<f32>,
    bias: Vec<f32>,
}

/// Why a weights file could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CropClassifierError(String);

impl fmt::Display for CropClassifierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "crop classifier weights: {}", self.0)
    }
}

impl std::error::Error for CropClassifierError {}

fn error(message: impl Into<String>) -> CropClassifierError {
    CropClassifierError(message.into())
}

impl CropClassifier {
    /// Reads a weights file (see the module docs).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CropClassifierError> {
        let mut rest = bytes;
        let mut line = || -> Result<&str, CropClassifierError> {
            let end = rest
                .iter()
                .position(|&b| b == b'\n')
                .ok_or_else(|| error("header ends early"))?;
            let text =
                std::str::from_utf8(&rest[..end]).map_err(|_| error("header is not text"))?;
            rest = &rest[end + 1..];
            Ok(text)
        };
        if line()? != "visloc-crop-cnn 1" {
            return Err(error("not a visloc-crop-cnn 1 file"));
        }
        let (mut size, mut mean, mut std) = (None, None, None);
        let (mut classes, mut channels) = (Vec::new(), Vec::new());
        loop {
            let text = line()?;
            if text == "end" {
                break;
            }
            let (key, value) = text
                .split_once(' ')
                .ok_or_else(|| error(format!("bad line {text:?}")))?;
            let number = || {
                value
                    .parse::<f32>()
                    .map_err(|_| error(format!("bad {key} {value:?}")))
            };
            match key {
                "size" => size = Some(number()? as usize),
                "mean" => mean = Some(number()?),
                "std" => std = Some(number()?),
                "classes" => classes = value.split(',').map(str::to_string).collect(),
                "channels" => {
                    channels = value
                        .split(',')
                        .map(|c| {
                            c.parse::<usize>()
                                .map_err(|_| error(format!("bad channels {value:?}")))
                        })
                        .collect::<Result<_, _>>()?;
                }
                _ => return Err(error(format!("unknown key {key:?}"))),
            }
        }
        let size = size.ok_or_else(|| error("no size"))?;
        let mean = mean.ok_or_else(|| error("no mean"))?;
        let std = std.ok_or_else(|| error("no std"))?;
        if classes.is_empty() || channels.is_empty() {
            return Err(error("no classes or channels"));
        }
        if size == 0 || size % (1 << channels.len()) != 0 {
            return Err(error(format!(
                "size {size} does not halve {} times",
                channels.len()
            )));
        }
        if !rest.len().is_multiple_of(4) {
            return Err(error("weights are not whole f32s"));
        }
        let floats: Vec<f32> = rest
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let mut at = 0;
        let mut take = |n: usize| -> Result<Vec<f32>, CropClassifierError> {
            let chunk = floats
                .get(at..at + n)
                .ok_or_else(|| error("too few weights"))?;
            at += n;
            Ok(chunk.to_vec())
        };
        let mut convolutions = Vec::new();
        let mut inputs = 1;
        for &outputs in &channels {
            for _ in 0..2 {
                convolutions.push(Convolution {
                    inputs,
                    outputs,
                    weights: take(outputs * inputs * 9)?,
                    bias: take(outputs)?,
                });
                inputs = outputs;
            }
        }
        let linear_weights = take(classes.len() * inputs)?;
        let linear_bias = take(classes.len())?;
        if at != floats.len() {
            return Err(error(format!("{} weights left over", floats.len() - at)));
        }
        Ok(Self {
            size,
            mean,
            std,
            classes,
            convolutions,
            linear_weights,
            linear_bias,
        })
    }

    /// The class names, in the order of [`CropClassifier::probabilities`].
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// The side of the square crop (px).
    pub fn size(&self) -> usize {
        self.size
    }

    /// The crop of `image` the network takes for the box
    /// `(u_min, v_min, u_max, v_max)` (px): the box grown by 10 % each way,
    /// clipped to the image and resized to `size x size` as Pillow's
    /// `Image.resize((size, size), Image.BILINEAR, box=...)` does on a grey
    /// image. `None` when the grown box is under 4 px wide or high, or
    /// nothing of it is in the image.
    pub fn crop(&self, image: &GrayView, bounds: (f64, f64, f64, f64)) -> Option<Vec<u8>> {
        let (u0, v0, u1, v1) = bounds;
        let (w, h) = (u1 - u0, v1 - v0);
        let (u0, u1, v0, v1) = (u0 - 0.1 * w, u1 + 0.1 * w, v0 - 0.1 * h, v1 + 0.1 * h);
        if u1 - u0 < 4.0 || v1 - v0 < 4.0 {
            return None;
        }
        let area = (
            u0.max(0.0),
            v0.max(0.0),
            u1.min(image.width as f64),
            v1.min(image.height as f64),
        );
        if area.2 <= area.0 || area.3 <= area.1 {
            return None;
        }
        Some(resize_bilinear(image, area, self.size))
    }

    /// The class probabilities (softmax) for a crop of `size x size` grey
    /// levels, as [`CropClassifier::crop`] makes it.
    ///
    /// # Panics
    ///
    /// When `crop` is not `size x size`.
    pub fn probabilities(&self, crop: &[u8]) -> Vec<f32> {
        let size = self.size;
        assert_eq!(crop.len(), size * size, "the crop is not {size} x {size}");
        let mut planes: Vec<f32> = crop
            .iter()
            .map(|&p| (f32::from(p) / 255.0 - self.mean) / self.std)
            .collect();
        let mut side = size;
        for (k, conv) in self.convolutions.iter().enumerate() {
            planes = conv.apply(&planes, side);
            if k % 2 == 1 {
                planes = max_pool(&planes, conv.outputs, side);
                side /= 2;
            }
        }
        let channels = self.convolutions.last().map_or(1, |c| c.outputs);
        let area = (side * side) as f32;
        let pooled: Vec<f32> = planes
            .chunks_exact(side * side)
            .map(|plane| plane.iter().sum::<f32>() / area)
            .collect();
        let logits: Vec<f32> = self
            .linear_bias
            .iter()
            .zip(self.linear_weights.chunks_exact(channels))
            .map(|(b, w)| b + w.iter().zip(&pooled).map(|(w, x)| w * x).sum::<f32>())
            .collect();
        let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f32> = logits.iter().map(|l| (l - top).exp()).collect();
        let total: f32 = exp.iter().sum();
        exp.iter().map(|e| e / total).collect()
    }
}

impl Convolution {
    /// The convolution, plus bias and ReLU, of `inputs` planes of
    /// `side x side` (channel-major), padded by zeros.
    fn apply(&self, planes: &[f32], side: usize) -> Vec<f32> {
        // Pad each input plane by one pixel, with zeros.
        let padded_side = side + 2;
        let mut padded = vec![0.0f32; self.inputs * padded_side * padded_side];
        for (i, plane) in planes.chunks_exact(side * side).enumerate() {
            let target =
                &mut padded[i * padded_side * padded_side..(i + 1) * padded_side * padded_side];
            for (y, row) in plane.chunks_exact(side).enumerate() {
                let start = (y + 1) * padded_side + 1;
                target[start..start + side].copy_from_slice(row);
            }
        }
        // Each output plane is accumulated with the padded row stride, so
        // that the nine taps of every input are one pass over a flat run
        // (the two columns past each row's end are dropped after).
        let span = (side - 1) * padded_side + side;
        let mut sums = vec![0.0f32; span];
        let mut out = vec![0.0f32; self.outputs * side * side];
        for (o, plane) in out.chunks_exact_mut(side * side).enumerate() {
            sums.fill(self.bias[o]);
            for (i, input) in padded.chunks_exact(padded_side * padded_side).enumerate() {
                let w = &self.weights[(o * self.inputs + i) * 9..(o * self.inputs + i + 1) * 9];
                let row = |dy: usize, dx: usize| &input[dy * padded_side + dx..][..span];
                let (r0, r1, r2) = (row(0, 0), row(0, 1), row(0, 2));
                let (r3, r4, r5) = (row(1, 0), row(1, 1), row(1, 2));
                let (r6, r7, r8) = (row(2, 0), row(2, 1), row(2, 2));
                for k in 0..span {
                    sums[k] += w[0] * r0[k]
                        + w[1] * r1[k]
                        + w[2] * r2[k]
                        + w[3] * r3[k]
                        + w[4] * r4[k]
                        + w[5] * r5[k]
                        + w[6] * r6[k]
                        + w[7] * r7[k]
                        + w[8] * r8[k];
                }
            }
            for (target, source) in plane.chunks_exact_mut(side).zip(sums.chunks(padded_side)) {
                for (t, &v) in target.iter_mut().zip(source) {
                    *t = v.max(0.0);
                }
            }
        }
        out
    }
}

/// 2 x 2 max pooling of `channels` planes of `side x side`.
fn max_pool(planes: &[f32], channels: usize, side: usize) -> Vec<f32> {
    let half = side / 2;
    let mut out = vec![0.0f32; channels * half * half];
    for (plane, target) in planes
        .chunks_exact(side * side)
        .zip(out.chunks_exact_mut(half * half))
    {
        for y in 0..half {
            for x in 0..half {
                let at = |dy: usize, dx: usize| plane[(2 * y + dy) * side + 2 * x + dx];
                target[y * half + x] = at(0, 0).max(at(0, 1)).max(at(1, 0)).max(at(1, 1));
            }
        }
    }
    out
}

/// Pillow's fixed-point precision for 8-bit resampling.
const PRECISION_BITS: u32 = 32 - 8 - 2;

/// The taps of Pillow's bilinear (triangle) filter from `[start, end)` of a
/// line of `length` pixels to `out` samples: for each sample, the first
/// pixel and the fixed-point weights.
fn bilinear_taps(length: usize, start: f64, end: f64, out: usize) -> Vec<(usize, Vec<i64>)> {
    // Pillow takes the box's length in C floats.
    let scale = f64::from(end as f32 - start as f32) / out as f64;
    let filter_scale = scale.max(1.0);
    let support = filter_scale;
    // Pillow multiplies by the inverse, which can round differently.
    let inverse = 1.0 / filter_scale;
    (0..out)
        .map(|k| {
            let center = start + (k as f64 + 0.5) * scale;
            // C's `(int)` truncates towards zero, as `as` does.
            let first = ((center - support + 0.5) as i64).max(0) as usize;
            let last = ((center + support + 0.5) as i64)
                .min(length as i64)
                .max(first as i64) as usize;
            let weights: Vec<f64> = (first..last)
                .map(|x| (1.0 - ((x as f64 - center + 0.5) * inverse).abs()).max(0.0))
                .collect();
            let total: f64 = weights.iter().sum();
            let fixed = weights
                .iter()
                .map(|w| {
                    let w = if total == 0.0 { 0.0 } else { w / total };
                    let scaled = w * f64::from(1u32 << PRECISION_BITS);
                    (if scaled < 0.0 {
                        scaled - 0.5
                    } else {
                        scaled + 0.5
                    }) as i64
                })
                .collect();
            (first, fixed)
        })
        .collect()
}

/// One fixed-point sample, rounded and clipped to a grey level.
fn sample(values: impl Iterator<Item = u8>, weights: &[i64]) -> u8 {
    let sum = values
        .zip(weights)
        .fold(1i64 << (PRECISION_BITS - 1), |s, (v, w)| {
            s + i64::from(v) * w
        });
    (sum >> PRECISION_BITS).clamp(0, 255) as u8
}

/// Pillow's `resize((size, size), BILINEAR, box=area)` of a grey image:
/// horizontal pass first, rounded to 8 bits, then the vertical pass.
/// (Pillow goes vertical first when the height shrinks more than twice as
/// much as the width, which a camera image wider than tall never does.)
fn resize_bilinear(image: &GrayView, area: (f64, f64, f64, f64), size: usize) -> Vec<u8> {
    // Pillow holds the box in C floats.
    let f32_box = |x: f64| f64::from(x as f32);
    let area = (
        f32_box(area.0),
        f32_box(area.1),
        f32_box(area.2),
        f32_box(area.3),
    );
    let columns = bilinear_taps(image.width, area.0, area.2, size);
    let rows = bilinear_taps(image.height, area.1, area.3, size);
    let top = rows.first().map_or(0, |r| r.0);
    let bottom = rows
        .iter()
        .map(|(first, w)| first + w.len())
        .max()
        .unwrap_or(top);
    // The horizontal pass, on the rows the vertical one reads.
    let mut across = vec![0u8; (bottom - top) * size];
    for (y, line) in across.chunks_exact_mut(size).enumerate() {
        let source = &image.pixels[(top + y) * image.width..(top + y + 1) * image.width];
        for (value, (first, weights)) in line.iter_mut().zip(&columns) {
            *value = sample(source[*first..].iter().copied(), weights);
        }
    }
    let mut out = vec![0u8; size * size];
    for (line, (first, weights)) in out.chunks_exact_mut(size).zip(&rows) {
        for (x, value) in line.iter_mut().enumerate() {
            let column = (first - top..).map(|y| across[y * size + x]);
            *value = sample(column, weights);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A weights file for `channels`, every weight from `weight(k)`.
    fn weights_file(
        size: usize,
        classes: &[&str],
        channels: &[usize],
        weight: impl Fn(usize) -> f32,
    ) -> Vec<u8> {
        let mut bytes =
            format!(
            "visloc-crop-cnn 1\nsize {size}\nmean 0.45\nstd 0.25\nclasses {}\nchannels {}\nend\n",
            classes.join(","),
            channels.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(",")
        )
            .into_bytes();
        let mut count = 0;
        let mut inputs = 1;
        for &c in channels {
            count += c * inputs * 9 + c + c * c * 9 + c;
            inputs = c;
        }
        count += classes.len() * inputs + classes.len();
        for k in 0..count {
            bytes.extend(weight(k).to_le_bytes());
        }
        bytes
    }

    #[test]
    fn reads_the_weights_and_rejects_bad_files() {
        let bytes = weights_file(8, &["a", "b"], &[2, 3], |k| k as f32 * 0.01);
        let net = CropClassifier::from_bytes(&bytes).unwrap();
        assert_eq!(net.classes(), ["a", "b"]);
        assert_eq!(net.size(), 8);
        assert_eq!(net.convolutions.len(), 4);
        assert_eq!(net.convolutions[2].weights.len(), 3 * 2 * 9);
        assert!(CropClassifier::from_bytes(&bytes[..bytes.len() - 4]).is_err());
        let mut longer = bytes.clone();
        longer.extend(0f32.to_le_bytes());
        assert!(CropClassifier::from_bytes(&longer).is_err());
        assert!(CropClassifier::from_bytes(b"something else\n").is_err());
    }

    #[test]
    fn the_network_is_computed_by_hand_on_a_small_case() {
        // One block of one channel on a 2 x 2 crop: centre taps only, so
        // each convolution is a scale and a bias.
        let mut bytes =
            b"visloc-crop-cnn 1\nsize 2\nmean 0\nstd 1\nclasses a,b\nchannels 1\nend\n".to_vec();
        let centre = |w: f32| {
            let mut taps = [0.0f32; 9];
            taps[4] = w;
            taps
        };
        let floats: Vec<f32> = [
            centre(2.0).to_vec(),
            vec![-0.5],
            centre(1.0).to_vec(),
            vec![0.25],
            vec![1.0, -1.0], // linear weights, one channel per class
            vec![0.0, 0.5],
        ]
        .concat();
        for f in floats {
            bytes.extend(f.to_le_bytes());
        }
        let net = CropClassifier::from_bytes(&bytes).unwrap();
        // Pixels 0, 51, 102, 255 -> 0, 0.2, 0.4, 1.0; first conv 2x - 0.5
        // and ReLU -> 0, 0, 0.3, 1.5; second x + 0.25 -> 0.25, 0.25, 0.55,
        // 1.75; max pool 1.75; logits 1.75 and -1.25.
        let p = net.probabilities(&[0, 51, 102, 255]);
        let expected = 1.0 / (1.0 + (-3.0f32).exp());
        assert!((p[0] - expected).abs() < 1e-6, "{p:?}");
        assert!((p[0] + p[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_tap_off_the_centre_reads_the_neighbour_and_zero_padding() {
        // A single tap to the right: out(x) = in(x + 1), zero past the edge.
        let mut taps = vec![0.0f32; 9];
        taps[5] = 1.0;
        let conv = Convolution {
            inputs: 1,
            outputs: 1,
            weights: taps,
            bias: vec![0.0],
        };
        let out = conv.apply(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], 3);
        assert_eq!(out, [2.0, 3.0, 0.0, 5.0, 6.0, 0.0, 8.0, 9.0, 0.0]);
    }

    #[test]
    fn crops_match_pillow() {
        // A 20 x 12 ramp; the expected values are Pillow 13's
        // `Image.resize((8, 8), Image.BILINEAR, box=...)` of the same image.
        let (width, height) = (20, 12);
        let pixels: Vec<u8> = (0..width * height)
            .map(|k| ((k % width) * 11 + (k / width) * 7 + (k * k) % 13) as u8)
            .collect();
        let image = GrayView {
            width,
            height,
            pixels: &pixels,
        };
        let crop = resize_bilinear(&image, (1.5, 0.25, 18.75, 11.0), 8);
        assert_eq!(crop, PILLOW_CROP);
        // Enlarging (a box smaller than the output) takes the other branch
        // of the filter's scale.
        let crop = resize_bilinear(&image, (3.0, 2.0, 7.5, 6.0), 8);
        assert_eq!(crop, PILLOW_ENLARGED);
        // A box Pillow holds in single precision: in double precision one
        // pixel comes out one grey level off.
        let crop = resize_bilinear(&image, (0.81, 3.39, 16.41, 8.57), 8);
        assert_eq!(crop, PILLOW_SINGLE);
    }

    #[test]
    fn crop_grows_the_box_and_skips_tiny_ones() {
        let pixels = vec![100u8; 30 * 20];
        let image = GrayView {
            width: 30,
            height: 20,
            pixels: &pixels,
        };
        let net = CropClassifier::from_bytes(&weights_file(8, &["a"], &[1], |_| 0.0)).unwrap();
        let crop = net.crop(&image, (5.0, 5.0, 15.0, 15.0)).unwrap();
        assert_eq!(crop.len(), 64);
        assert!(crop.iter().all(|&p| p == 100));
        assert!(net.crop(&image, (5.0, 5.0, 8.0, 15.0)).is_none());
        assert!(net.crop(&image, (40.0, 5.0, 50.0, 15.0)).is_none());
    }

    const PILLOW_CROP: [u8; 64] = [
        32, 56, 80, 104, 127, 150, 174, 198, 41, 66, 89, 112, 135, 158, 183, 209, 51, 73, 97, 122,
        146, 170, 193, 216, 60, 85, 109, 132, 154, 178, 202, 227, 70, 94, 117, 139, 163, 188, 213,
        235, 78, 102, 127, 151, 175, 197, 220, 209, 89, 113, 136, 159, 182, 206, 231, 163, 98, 122,
        144, 167, 192, 217, 188, 54,
    ];
    const PILLOW_ENLARGED: [u8; 64] = [
        48, 56, 65, 70, 75, 82, 88, 95, 51, 58, 67, 73, 78, 85, 92, 99, 55, 60, 66, 72, 77, 84, 91,
        98, 60, 65, 69, 75, 80, 88, 94, 100, 66, 72, 77, 83, 89, 97, 102, 105, 69, 75, 80, 87, 93,
        101, 107, 110, 68, 73, 79, 86, 92, 100, 108, 115, 71, 76, 82, 89, 96, 102, 110, 119,
    ];
    const PILLOW_SINGLE: [u8; 64] = [
        43, 63, 82, 106, 129, 152, 173, 193, 47, 71, 93, 112, 131, 150, 175, 198, 52, 72, 94, 117,
        138, 159, 180, 202, 56, 74, 96, 121, 144, 167, 186, 206, 61, 85, 105, 125, 143, 165, 190,
        214, 65, 87, 109, 130, 150, 171, 194, 216, 68, 87, 112, 134, 159, 179, 199, 217, 77, 98,
        117, 137, 157, 181, 204, 227,
    ];
}
