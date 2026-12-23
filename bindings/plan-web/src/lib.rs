//! `visloc_objects::FloorPlanner` for the page in `web/`: plain number arrays
//! in and out ([`Planner`]), and its wasm-bindgen wrapper on `wasm32`.

#![forbid(unsafe_code)]

use nalgebra::{Isometry3, Quaternion, Translation3, UnitQuaternion};
use visloc_objects::FloorPlanner;

pub struct Planner(FloorPlanner);

impl Planner {
    /// A pinhole camera in the pixels of the tracks.
    pub fn new(fx: f64, fy: f64, cx: f64, cy: f64) -> Self {
        Self(FloorPlanner::new((fx, fy), (cx, cy)))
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

    /// The disparity map of a frame added before, row by row, and the tracked
    /// picture's width. Updates the plan; false if the frame is not known.
    pub fn add_depth(&mut self, id: u64, picture_width: f64, width: usize, map: &[f32]) -> bool {
        self.0.add_depth(id, picture_width, width, map)
    }

    pub fn refine(&mut self, rounds: usize) {
        self.0.refine(rounds);
    }

    /// The overlap (0 to 1) with the plan of the `i`th of [`Self::trials`]
    /// slightly other settings.
    pub fn trial(&self, i: usize, rounds: usize) -> f64 {
        self.0.trial(i, rounds)
    }

    pub fn trials() -> usize {
        FloorPlanner::TRIALS
    }

    pub fn restart_tracks(&mut self) {
        self.0.restart_tracks();
    }

    /// `yaw, floor, ceiling`: the plan's axes are the world's turned by yaw;
    /// heights not known yet are NaN.
    pub fn frame(&self) -> Vec<f64> {
        let plan = self.0.plan();
        let height = |h: Option<f64>| h.unwrap_or(f64::NAN);
        vec![plan.yaw, height(plan.floor), height(plan.ceiling)]
    }

    /// Per room: area, number of corners, and `x, y` of each.
    pub fn rooms(&self) -> Vec<f64> {
        let mut numbers = Vec::new();
        for r in &self.0.plan().rooms {
            numbers.extend([r.area, r.outline.len() as f64]);
            numbers.extend(r.outline.iter().flat_map(|p| [p.x, p.y]));
        }
        numbers
    }

    /// Stretches of outlines that nobody looked at yet: the room's number and
    /// `x, y` of both ends.
    pub fn unseen(&self) -> Vec<f64> {
        let rooms = self.0.plan().rooms.iter().enumerate();
        rooms
            .flat_map(|(i, r)| r.unseen.iter().map(move |s| (i, s)))
            .flat_map(|(i, (a, b))| [i as f64, a.x, a.y, b.x, b.y])
            .collect()
    }

    /// `x, y` of both ends, per door.
    pub fn doors(&self) -> Vec<f64> {
        let doors = &self.0.plan().doors;
        doors
            .iter()
            .flat_map(|d| [d.from.x, d.from.y, d.to.x, d.to.y])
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

    /// See the Rust `Planner`; frame ids are JavaScript numbers (integers).
    #[wasm_bindgen]
    pub struct Planner(crate::Planner);

    #[wasm_bindgen]
    impl Planner {
        #[wasm_bindgen(constructor)]
        pub fn new(fx: f64, fy: f64, cx: f64, cy: f64) -> Self {
            Self(crate::Planner::new(fx, fy, cx, cy))
        }

        #[wasm_bindgen(js_name = addFrame)]
        pub fn add_frame(&mut self, id: f64, camera: &[f64], ids: &[u32], xy: &[f32]) -> bool {
            self.0.add_frame(id as u64, camera, ids, xy)
        }

        #[wasm_bindgen(js_name = addDepth)]
        pub fn add_depth(
            &mut self,
            id: f64,
            picture_width: f64,
            width: usize,
            map: &[f32],
        ) -> bool {
            self.0.add_depth(id as u64, picture_width, width, map)
        }

        pub fn refine(&mut self, rounds: usize) {
            self.0.refine(rounds);
        }

        pub fn trial(&self, i: usize, rounds: usize) -> f64 {
            self.0.trial(i, rounds)
        }

        pub fn trials() -> usize {
            crate::Planner::trials()
        }

        #[wasm_bindgen(js_name = restartTracks)]
        pub fn restart_tracks(&mut self) {
            self.0.restart_tracks();
        }

        pub fn frame(&self) -> Vec<f64> {
            self.0.frame()
        }

        pub fn rooms(&self) -> Vec<f64> {
            self.0.rooms()
        }

        pub fn unseen(&self) -> Vec<f64> {
            self.0.unseen()
        }

        pub fn doors(&self) -> Vec<f64> {
            self.0.doors()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_input_is_refused_and_an_empty_plan_has_no_numbers() {
        let mut planner = Planner::new(400.0, 400.0, 180.0, 320.0);
        assert!(!planner.add_frame(1, &[0.0; 7], &[], &[]));
        assert!(!planner.add_depth(1, 360.0, 45, &[1.0; 45 * 80]));
        assert!(planner.add_frame(1, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[7], &[1.0, 2.0]));
        assert!(planner.add_depth(1, 360.0, 45, &[1.0; 45 * 80]));
        planner.refine(1);
        assert_eq!(planner.trial(Planner::trials() - 1, 1), 0.0);
        planner.restart_tracks();
        assert!(planner.frame()[1].is_nan());
        assert!(planner.rooms().is_empty() && planner.unseen().is_empty());
    }
}
