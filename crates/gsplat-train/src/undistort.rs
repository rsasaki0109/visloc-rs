//! Photos through a solved lens as the pinhole photos the splat renderers,
//! the trainers and the depth estimation take.

use nalgebra::{Point2, Point3};
use rayon::prelude::*;
use visloc_core::types::Camera;

/// The way from a lens's photos to a pinhole camera's.
#[derive(Debug, Clone)]
pub struct Undistort {
    lens: Camera,
    flat: Camera,
    /// Each undistorted pixel's place in the photo (pixel centres at
    /// integers); empty if the photos stay as they are.
    map: Vec<(f32, f32)>,
}

impl Undistort {
    /// For photos taken with `lens`. The pinhole camera has its principal
    /// point and image size, and the shortest focal length (0.8 to 1.5 times
    /// the lens's) that leaves no pixel without one of the photo to show. A
    /// lens that bends no pixel by more than half of one leaves the photos as
    /// they are ([`Self::is_identity`]).
    pub fn new(lens: &Camera) -> Result<Self, String> {
        let (w, h) = (lens.width, lens.height);
        let (fx, fy, cx, cy) = lens
            .intrinsics()
            .ok_or_else(|| format!("a {:?} camera has no intrinsics", lens.model))?;
        let pinhole = |s: f64| Camera::pinhole(lens.id, w, h, s * fx, s * fy, cx, cy);
        let border: Vec<Point2<f64>> = (0..w)
            .flat_map(|x| [(x, 0), (x, h - 1)])
            .chain((0..h).flat_map(|y| [(0, y), (w - 1, y)]))
            .map(|(x, y)| Point2::new(x as f64 + 0.5, y as f64 + 0.5))
            .collect();
        // Where in the photo a pixel comes from; a polynomial that has folded
        // back shows another ray there.
        let from = |flat: &Camera, px: &Point2<f64>| -> Option<Point2<f64>> {
            let ray = flat.unit_ray_from_pixel(px)?;
            let seen = lens.project(&Point3::from(ray))?;
            let back = lens.unit_ray_from_pixel(&seen)?;
            ((back - ray).norm() < 1e-6).then_some(seen)
        };
        let same = pinhole(1.0);
        if border
            .iter()
            .all(|px| from(&same, px).is_some_and(|p| (p - px).norm() <= 0.5))
        {
            return Ok(Self {
                lens: lens.clone(),
                flat: same,
                map: Vec::new(),
            });
        }
        let fills = |flat: &Camera| {
            border.iter().all(|px| {
                from(flat, px)
                    .is_some_and(|p| p.x >= 0.0 && p.y >= 0.0 && p.x <= w as f64 && p.y <= h as f64)
            })
        };
        let flat = (0..=140)
            .map(|k| pinhole(0.8 + 0.005 * k as f64))
            .find(fills)
            .ok_or_else(|| {
                format!(
                    "the lens solved ({:?}) is too distorted to undistort the photos",
                    lens.params
                )
            })?;
        let map = (0..w as usize * h as usize)
            .into_par_iter()
            .map(|k| {
                let (x, y) = ((k % w as usize) as f64, (k / w as usize) as f64);
                flat.unit_ray_from_pixel(&Point2::new(x + 0.5, y + 0.5))
                    .and_then(|ray| lens.project(&Point3::from(ray)))
                    .map_or((x as f32, y as f32), |p| {
                        ((p.x - 0.5) as f32, (p.y - 0.5) as f32)
                    })
            })
            .collect();
        Ok(Self {
            lens: lens.clone(),
            flat,
            map,
        })
    }

    /// The pinhole camera of the undistorted photos.
    pub fn camera(&self) -> &Camera {
        &self.flat
    }

    /// Whether the photos stay as they are.
    pub fn is_identity(&self) -> bool {
        self.map.is_empty()
    }

    /// `photo`, of the lens's size, undistorted (bilinear, every channel).
    pub fn image<P: image::Pixel<Subpixel = u8>>(
        &self,
        photo: &image::ImageBuffer<P, Vec<u8>>,
    ) -> image::ImageBuffer<P, Vec<u8>> {
        assert_eq!(
            photo.dimensions(),
            (self.lens.width, self.lens.height),
            "a photo of another size than its camera"
        );
        if self.is_identity() {
            return photo.clone();
        }
        let w = self.lens.width as usize;
        image::ImageBuffer::from_fn(self.lens.width, self.lens.height, |x, y| {
            let (u, v) = self.map[y as usize * w + x as usize];
            bilinear(photo, u, v)
        })
    }

    /// Where the photo's point `px` is in the undistorted one.
    pub fn point(&self, px: &Point2<f64>) -> Option<Point2<f64>> {
        if self.is_identity() {
            return Some(*px);
        }
        self.flat
            .project(&Point3::from(self.lens.unit_ray_from_pixel(px)?))
    }
}

/// `img` at (`u`, `v`) between its pixels (their centres at integers), the
/// border's repeated outside.
fn bilinear<P: image::Pixel<Subpixel = u8>>(
    img: &image::ImageBuffer<P, Vec<u8>>,
    u: f32,
    v: f32,
) -> P {
    let u = u.clamp(0.0, (img.width() - 1) as f32);
    let v = v.clamp(0.0, (img.height() - 1) as f32);
    let (x, y) = (u as u32, v as u32);
    let (x1, y1) = ((x + 1).min(img.width() - 1), (y + 1).min(img.height() - 1));
    let (a, b) = (u - x as f32, v - y as f32);
    let mut out = *img.get_pixel(x, y);
    let corners = [(x, y), (x1, y), (x, y1), (x1, y1)].map(|(x, y)| img.get_pixel(x, y).channels());
    for (k, o) in out.channels_mut().iter_mut().enumerate() {
        let [p, q, r, s] = corners.map(|c| c[k] as f32);
        let top = p + a * (q - p);
        *o = (top + b * (r + a * (s - r) - top)).round() as u8;
    }
    out
}
