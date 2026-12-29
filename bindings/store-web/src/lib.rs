//! `visloc_objects::StoreMapper` for the page in `web/`: plain number arrays
//! in and out ([`Mapper`]), and its wasm-bindgen wrapper on `wasm32`.

#![forbid(unsafe_code)]

use nalgebra::{Isometry3, Quaternion, Translation3, UnitQuaternion};
use visloc_objects::{BBox, StoreMapParams, StoreMapper};

/// Numbers per face in [`Mapper::faces`].
pub const FACE_NUMBERS: usize = 9;
/// Numbers per product in [`Mapper::products`].
pub const PRODUCT_NUMBERS: usize = 8;

pub struct Mapper(StoreMapper);

impl Mapper {
    /// A pinhole camera in the pixels of the tracks and boxes; `min_views`
    /// detections make a product.
    pub fn new(fx: f64, fy: f64, cx: f64, cy: f64, min_views: usize) -> Self {
        Self(StoreMapper::new(
            (fx, fy),
            (cx, cy),
            StoreMapParams {
                min_product_views: min_views,
                // A phone that drops frames drifts in heading; its later
                // shelves must not go for that.
                aisle_tolerance_rad: Some(25f64.to_radians()),
                ..Default::default()
            },
        ))
    }

    /// A tracked frame: `camera` is camera to world, `[qw, qx, qy, qz, tx, ty,
    /// tz]`; `xy` has two numbers for each of `ids`. False if the numbers
    /// make no pose.
    pub fn add_frame(&mut self, id: u64, camera: &[f64], ids: &[u32], xy: &[f32]) -> bool {
        let &[qw, qx, qy, qz, x, y, z] = camera else {
            return false;
        };
        let Some(rotation) = UnitQuaternion::try_new(Quaternion::new(qw, qx, qy, qz), 1e-6) else {
            return false;
        };
        let pose = Isometry3::from_parts(Translation3::new(x, y, z), rotation);
        let seen = ids
            .iter()
            .zip(xy.chunks_exact(2))
            .map(|(id, p)| (u64::from(*id), f64::from(p[0]), f64::from(p[1])))
            .collect();
        self.0.add_frame(id, pose, seen);
        true
    }

    /// Boxes of a frame added before, `x_min, y_min, x_max, y_max` each.
    /// Rebuilds the map; false if the frame is not known.
    pub fn add_detection(&mut self, id: u64, boxes: &[f32]) -> bool {
        let boxes = boxes
            .chunks_exact(4)
            .map(|b| BBox::new(b[0].into(), b[1].into(), b[2].into(), b[3].into()))
            .collect();
        self.0.add_detection(id, boxes)
    }

    pub fn restart_tracks(&mut self) {
        self.0.restart_tracks();
    }

    /// `origin x, y`, `along x, y`, `u_min, u_max, v_min, v_max, points` per
    /// shelf face. A point on it is `origin + u * along`, at height `v`.
    pub fn faces(&self) -> Vec<f64> {
        let faces = &self.0.map().faces;
        faces
            .iter()
            .flat_map(|f| -> [f64; FACE_NUMBERS] {
                [
                    f.origin.x,
                    f.origin.y,
                    f.along.x,
                    f.along.y,
                    f.u_range.0,
                    f.u_range.1,
                    f.v_range.0,
                    f.v_range.1,
                    f.points as f64,
                ]
            })
            .collect()
    }

    /// `face, u_min, u_max, v_min, v_max, views, best view, best box` per
    /// product. Views count the detections that were taken.
    pub fn products(&self) -> Vec<f64> {
        let products = &self.0.map().products;
        products
            .iter()
            .flat_map(|p| -> [f64; PRODUCT_NUMBERS] {
                [
                    p.face as f64,
                    p.u_range.0,
                    p.u_range.1,
                    p.v_range.0,
                    p.v_range.1,
                    p.views as f64,
                    p.best_view.0 as f64,
                    p.best_view.1 as f64,
                ]
            })
            .collect()
    }
}

#[cfg(target_arch = "wasm32")]
mod web {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen(start)]
    fn start() {
        console_error_panic_hook::set_once();
    }

    /// See the Rust `Mapper`; frame ids are JavaScript numbers (integers).
    #[wasm_bindgen]
    pub struct Mapper(crate::Mapper);

    #[wasm_bindgen]
    impl Mapper {
        #[wasm_bindgen(constructor)]
        pub fn new(fx: f64, fy: f64, cx: f64, cy: f64, min_views: usize) -> Self {
            Self(crate::Mapper::new(fx, fy, cx, cy, min_views))
        }

        #[wasm_bindgen(js_name = addFrame)]
        pub fn add_frame(&mut self, id: f64, camera: &[f64], ids: &[u32], xy: &[f32]) -> bool {
            self.0.add_frame(id as u64, camera, ids, xy)
        }

        #[wasm_bindgen(js_name = addDetection)]
        pub fn add_detection(&mut self, id: f64, boxes: &[f32]) -> bool {
            self.0.add_detection(id as u64, boxes)
        }

        #[wasm_bindgen(js_name = restartTracks)]
        pub fn restart_tracks(&mut self) {
            self.0.restart_tracks();
        }

        pub fn faces(&self) -> Vec<f64> {
            self.0.faces()
        }

        pub fn products(&self) -> Vec<f64> {
            self.0.products()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera walking along +x at y = 1.2, looking along -y at a shelf of
    /// 8 x 3 products on y = 0.
    #[test]
    fn a_walk_past_a_shelf_gives_its_products_as_numbers() {
        const F: f64 = 400.0;
        let mut mapper = Mapper::new(F, F, 180.0, 320.0, 2);
        let half = std::f64::consts::FRAC_1_SQRT_2;
        // Camera x = -world x, y = -world z, z = -world y.
        let rotation = [0.0, 0.0, half, -half];
        for i in 0..100u64 {
            let eye = [0.02 * i as f64, 1.2, 1.0];
            let camera = [&rotation[..], &eye[..]].concat();
            let pixel = |x: f64, z: f64| {
                let d = eye[1];
                [
                    (F * (eye[0] - x) / d + 180.0) as f32,
                    (F * (eye[2] - z) / d + 320.0) as f32,
                ]
            };
            let (mut ids, mut xy, mut boxes) = (Vec::new(), Vec::new(), Vec::new());
            for k in 0..24u32 {
                let (x, z) = (0.2 + 0.2 * f64::from(k % 8), 0.7 + 0.3 * f64::from(k / 8));
                for (n, dz) in [-0.1, 0.0, 0.1].iter().enumerate() {
                    ids.push(3 * k + n as u32);
                    xy.extend(pixel(x, z + dz));
                }
                let (a, b) = (pixel(x + 0.09, z + 0.13), pixel(x - 0.09, z - 0.13));
                if a[0] > 0.0 && b[0] < 360.0 {
                    boxes.extend([a[0], a[1], b[0], b[1]]);
                }
            }
            assert!(mapper.add_frame(i, &camera, &ids, &xy));
            if i % 10 == 9 {
                assert!(mapper.add_detection(i, &boxes));
            }
        }
        assert_eq!(mapper.faces().len(), FACE_NUMBERS);
        assert_eq!(mapper.products().len(), 24 * PRODUCT_NUMBERS);
        assert!(!mapper.add_frame(100, &[0.0; 7], &[], &[]));
        assert!(!mapper.add_detection(1000, &[]));
    }
}
