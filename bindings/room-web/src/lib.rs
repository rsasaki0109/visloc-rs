//! `visloc_objects::RoomMapper` for the page in `web/`: plain number arrays
//! in and out ([`Mapper`]), and its wasm-bindgen wrapper on `wasm32`.

#![forbid(unsafe_code)]

use nalgebra::{Isometry3, Quaternion, Translation3, UnitQuaternion};
use visloc_objects::{BBox, RoomMapParams, RoomMapper, ThingBox, ThingClass};

/// Numbers per class given to [`Mapper::new`].
pub const CLASS_NUMBERS: usize = 5;
/// Numbers per box given to [`Mapper::add_detection`].
pub const BOX_NUMBERS: usize = 6;
/// Numbers per thing in [`Mapper::things`].
pub const THING_NUMBERS: usize = 9;

pub struct Mapper(RoomMapper);

impl Mapper {
    /// `camera`: `fx, fy, cx, cy, width, height` in the pixels of the tracks
    /// and boxes. `classes`: `furniture (0 or 1), alike, stacked, least, most`
    /// of each ([`ThingClass`]).
    pub fn new(camera: &[f64], classes: &[f64]) -> Option<Self> {
        let &[fx, fy, cx, cy, width, height] = camera else {
            return None;
        };
        let classes = classes
            .chunks_exact(CLASS_NUMBERS)
            .map(|c| ThingClass {
                furniture: c[0] != 0.0,
                alike: c[1] as u32,
                stacked: c[2] as u32,
                extent: Some((c[3], c[4])),
            })
            .collect();
        Some(Self(RoomMapper::new(
            (fx, fy),
            (cx, cy),
            (width, height),
            classes,
            RoomMapParams::default(),
        )))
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

    /// Boxes of a frame added before, `class, score, x_min, y_min, x_max,
    /// y_max` each. Makes the map anew; false if the frame is not known.
    pub fn add_detection(&mut self, id: u64, boxes: &[f32]) -> bool {
        let boxes: Vec<ThingBox> = boxes
            .chunks_exact(BOX_NUMBERS)
            .map(|b| ThingBox {
                class: b[0] as usize,
                score: b[1].into(),
                bbox: BBox::new(b[2].into(), b[3].into(), b[4].into(), b[5].into()),
            })
            .collect();
        self.0.add_detection(id, &boxes)
    }

    pub fn restart_tracks(&mut self) {
        self.0.restart_tracks();
    }

    /// `class, x, y, z, width, height, views, best view, best box` per thing.
    /// Views count the detections that were taken.
    pub fn things(&self) -> Vec<f64> {
        self.0
            .things()
            .iter()
            .flat_map(|t| -> [f64; THING_NUMBERS] {
                [
                    t.class as f64,
                    t.position.x,
                    t.position.y,
                    t.position.z,
                    t.size.0,
                    t.size.1,
                    t.views as f64,
                    t.best_view.0 as f64,
                    t.best_view.1 as f64,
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
        pub fn new(camera: &[f64], classes: &[f64]) -> Result<Self, JsError> {
            crate::Mapper::new(camera, classes)
                .map(Self)
                .ok_or(JsError::new("the camera has six numbers"))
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

        pub fn things(&self) -> Vec<f64> {
            self.0.things()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera walking along +x at y = 1.2, looking along -y at two cups.
    #[test]
    fn a_walk_past_two_cups_gives_them_as_numbers() {
        const F: f64 = 400.0;
        let camera = [F, F, 180.0, 240.0, 360.0, 480.0];
        assert!(Mapper::new(&camera[..4], &[]).is_none());
        let classes = [1.0, 0.0, 0.0, 0.3, 3.0, 0.0, 1.0, 1.0, 0.04, 0.2];
        let mut mapper = Mapper::new(&camera, &classes).unwrap();
        let half = std::f64::consts::FRAC_1_SQRT_2;
        // Camera x = -world x, y = -world z, z = -world y.
        let rotation = [0.0, 0.0, half, -half];
        for i in 0..100u64 {
            let eye = [0.01 * i as f64, 1.2, 1.0];
            let pose = [&rotation[..], &eye[..]].concat();
            let pixel = |x: f64, z: f64| {
                [
                    (F * (eye[0] - x) / eye[1] + 180.0) as f32,
                    (F * (eye[2] - z) / eye[1] + 240.0) as f32,
                ]
            };
            let (mut ids, mut xy, mut boxes) = (Vec::new(), Vec::new(), Vec::new());
            for (k, x) in [0.4, 0.6].into_iter().enumerate() {
                for (n, dz) in [-0.03, 0.0, 0.03].into_iter().enumerate() {
                    ids.push(3 * k as u32 + n as u32);
                    xy.extend(pixel(x, 0.8 + dz));
                }
                let (a, b) = (pixel(x + 0.04, 0.85), pixel(x - 0.04, 0.75));
                boxes.extend([1.0, 0.9, a[0], a[1], b[0], b[1]]);
            }
            assert!(mapper.add_frame(i, &pose, &ids, &xy));
            if i % 10 == 9 {
                assert!(mapper.add_detection(i, &boxes));
            }
        }
        let things = mapper.things();
        assert_eq!(things.len(), 2 * THING_NUMBERS);
        let mut xs = [things[1], things[1 + THING_NUMBERS]];
        xs.sort_by(f64::total_cmp);
        assert!((xs[0] - 0.4).abs() < 0.02 && (xs[1] - 0.6).abs() < 0.02);
        assert!(!mapper.add_frame(100, &[0.0; 7], &[], &[]));
        assert!(!mapper.add_detection(1000, &[]));
    }
}
