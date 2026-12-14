//! Detection on overlapping tiles, for wide images and small objects.
//!
//! A detector with a fixed square input (YOLOX's 640 x 640) shrinks a wide
//! image to fit its width: a KITTI frame (1242 x 375) goes in at half size,
//! and most of the input is padding. A pedestrian 40 m away is then a dozen
//! pixels tall. [`TiledDetector`] runs the detector on the whole image and on
//! `tiles` overlapping vertical strips, each closer to the input's shape,
//! and merges the boxes:
//!
//! - a strip's box that touches a cut between strips is dropped: the object
//!   it belongs to is cut, and the neighbouring strip (the strips overlap)
//!   or the whole image sees it whole;
//! - boxes of one class that overlap by more than the NMS threshold are one
//!   object, the best scored kept.

use crate::bbox::{BBox, Detection};
use crate::detector::ObjectDetector;
use crate::image::RgbImage;
use crate::yolox::non_maximum_suppression;

/// Runs `inner` on the whole image and on overlapping strips of it.
pub struct TiledDetector<D> {
    inner: D,
    tiles: usize,
    overlap: f64,
    nms_threshold: f64,
}

impl<D: ObjectDetector> TiledDetector<D> {
    /// `tiles` strips across the image (1 runs the whole image only), each
    /// overlapping the next by `overlap` of a strip's width; boxes of a
    /// class overlapping by more than `nms_threshold` (IoU) are merged.
    pub fn new(inner: D, tiles: usize, overlap: f64, nms_threshold: f64) -> Self {
        Self {
            inner,
            tiles: tiles.max(1),
            overlap: overlap.clamp(0.0, 0.9),
            nms_threshold,
        }
    }

    /// The strips' column ranges, `[start, end)`.
    pub fn strips(&self, width: usize) -> Vec<(usize, usize)> {
        if self.tiles <= 1 {
            return Vec::new();
        }
        let n = self.tiles as f64;
        // n strips of width w overlapping by o*w cover n*w - (n-1)*o*w.
        let w = width as f64 / (n - (n - 1.0) * self.overlap);
        let step = w * (1.0 - self.overlap);
        (0..self.tiles)
            .map(|i| {
                let start = (i as f64 * step).round() as usize;
                let end = if i + 1 == self.tiles {
                    width
                } else {
                    ((i as f64 * step + w).round() as usize).min(width)
                };
                (start, end)
            })
            .collect()
    }
}

/// Columns `[start, end)` of `image`.
fn crop_columns(image: &RgbImage, start: usize, end: usize) -> RgbImage {
    let (w, h) = (image.width(), image.height());
    let mut data = Vec::with_capacity((end - start) * h * 3);
    for y in 0..h {
        data.extend_from_slice(&image.data()[(y * w + start) * 3..(y * w + end) * 3]);
    }
    RgbImage::new(end - start, h, data).expect("a crop has its own size")
}

impl<D: ObjectDetector> ObjectDetector for TiledDetector<D> {
    type Error = D::Error;

    fn detect(&mut self, image: &RgbImage) -> Result<Vec<Detection>, Self::Error> {
        let mut all = self.inner.detect(image)?;
        let width = image.width();
        const EDGE_PX: f64 = 2.0;
        for (start, end) in self.strips(width) {
            let strip = crop_columns(image, start, end);
            let (left_cut, right_cut) = (start > 0, end < width);
            for d in self.inner.detect(&strip)? {
                let cut = (left_cut && d.bbox.x_min <= EDGE_PX)
                    || (right_cut && d.bbox.x_max >= (end - start) as f64 - EDGE_PX);
                if cut {
                    continue;
                }
                let b = d.bbox;
                all.push(Detection {
                    bbox: BBox::new(
                        b.x_min + start as f64,
                        b.y_min,
                        b.x_max + start as f64,
                        b.y_max,
                    ),
                    ..d
                });
            }
        }
        let mut classes: Vec<u32> = all.iter().map(|d| d.class_id).collect();
        classes.sort_unstable();
        classes.dedup();
        let mut out: Vec<Detection> = classes
            .into_iter()
            .flat_map(|c| {
                let of_class: Vec<Detection> =
                    all.iter().filter(|d| d.class_id == c).copied().collect();
                non_maximum_suppression(of_class, self.nms_threshold)
            })
            .collect();
        out.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    /// "Detects" every red pixel run as a box, if the image is at most
    /// `max_width` wide (a detector that only sees small things up close).
    struct RedRuns {
        max_width: usize,
        calls: Vec<usize>,
    }

    impl ObjectDetector for RedRuns {
        type Error = Infallible;

        fn detect(&mut self, image: &RgbImage) -> Result<Vec<Detection>, Infallible> {
            self.calls.push(image.width());
            if image.width() > self.max_width {
                return Ok(Vec::new());
            }
            let mut out = Vec::new();
            let mut x = 0;
            while x < image.width() {
                if image.pixel(x, 0)[0] == 255 {
                    let start = x;
                    while x < image.width() && image.pixel(x, 0)[0] == 255 {
                        x += 1;
                    }
                    out.push(Detection {
                        bbox: BBox::new(start as f64, 0.0, x as f64, 1.0),
                        score: 0.9,
                        class_id: 0,
                    });
                } else {
                    x += 1;
                }
            }
            Ok(out)
        }
    }

    fn image(width: usize, red: &[(usize, usize)]) -> RgbImage {
        let mut data = vec![0u8; width * 3];
        for &(a, b) in red {
            for x in a..b {
                data[x * 3] = 255;
            }
        }
        RgbImage::new(width, 1, data).unwrap()
    }

    #[test]
    fn strips_cover_the_image_and_overlap() {
        let t = TiledDetector::new(
            RedRuns {
                max_width: 0,
                calls: vec![],
            },
            2,
            0.2,
            0.45,
        );
        let s = t.strips(1242);
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].0, 0);
        assert_eq!(s[1].1, 1242);
        assert!(s[0].1 > s[1].0, "{s:?}");
        let overlap = (s[0].1 - s[1].0) as f64 / (s[0].1 - s[0].0) as f64;
        assert!((overlap - 0.2).abs() < 0.01, "{overlap}");
    }

    #[test]
    fn finds_in_strips_what_the_whole_image_misses_once() {
        // 100 px wide; strips 0..56 and 44..100 (overlap 0.2 of 56).
        let img = image(100, &[(10, 20), (47, 53), (80, 90)]);
        let mut t = TiledDetector::new(
            RedRuns {
                max_width: 60,
                calls: vec![],
            },
            2,
            0.2,
            0.45,
        );
        let mut found: Vec<(f64, f64)> = t
            .detect(&img)
            .unwrap()
            .iter()
            .map(|d| (d.bbox.x_min, d.bbox.x_max))
            .collect();
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        // The run in the overlap is seen by both strips and kept once.
        assert_eq!(found, vec![(10.0, 20.0), (47.0, 53.0), (80.0, 90.0)]);
        assert_eq!(t.inner.calls, vec![100, 56, 56]);
    }

    #[test]
    fn drops_a_box_cut_by_a_strip_edge() {
        // A run across the cut at 56 lies whole in the second strip only.
        let img = image(100, &[(50, 60)]);
        let mut t = TiledDetector::new(
            RedRuns {
                max_width: 60,
                calls: vec![],
            },
            2,
            0.2,
            0.45,
        );
        let found = t.detect(&img).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].bbox.x_min, found[0].bbox.x_max), (50.0, 60.0));
    }
}
