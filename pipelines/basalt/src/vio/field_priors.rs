//! Extra measurements and motion models for field platforms, applied to a
//! running [`BasaltVioEstimator`] as external factors between frames.
//!
//! None of this is upstream Basalt. Each part is opt-in and, when absent,
//! changes nothing:
//!
//! * [`DepthPrior`]: a pressure sensor's depth as a prior on the IMU's height
//!   (underwater vehicles; docs/aqualoc_underwater.md).
//! * [`VelocityPrior`]: a weak zero-velocity motion model for slow platforms,
//!   optionally tighter on frames where vision is starved.
//! * [`SpeedLimit`]: pulls only run-away speeds back to a limit.
//! * [`StaticHold`]: zero velocity from a static start until the IMU moves.
//!
//! [`FieldPriors`] bundles them; a replay loop calls
//! [`FieldPriors::before_frame`] with the frame's IMU samples and
//! [`FieldPriors::after_frame`] after the estimator has processed it.
//! [`FieldPriorOptions`] parses the matching command-line flags, so every
//! demo exposes the same ones.

use std::path::{Path, PathBuf};

use nalgebra::{Vector3, Vector6};
use visloc_core::geometry::SE3;

use super::{BasaltVioEstimator, ExternalFactor, ExternalMeasurement, StaticHold};
use crate::{BasaltNavState, ImuSample};

/// Pressure depth (metres, positive down) as a prior on world z (up):
/// `z = -(depth - depth at the first frame)`, `sigma_m` per frame, nothing
/// on x, y or the rotation. The sensor's lever arm to the IMU is ignored.
#[derive(Debug, Clone)]
pub struct DepthPrior {
    samples: Vec<(i64, f64)>,
    pub sigma_m: f64,
    start_m: Option<f64>,
}

impl DepthPrior {
    /// Samples `(timestamp_ns, depth_m)`, sorted here; single-sample sensor
    /// glitches (more than 1 m from their 5-sample median; AQUALOC has
    /// +-266 m among 3 m readings) are dropped.
    pub fn new(mut samples: Vec<(i64, f64)>, sigma_m: f64) -> Result<Self, String> {
        if !(sigma_m.is_finite() && sigma_m > 0.0) {
            return Err(format!("depth sigma {sigma_m} must be positive"));
        }
        samples.sort_by_key(|row| row.0);
        let filtered: Vec<(i64, f64)> = (0..samples.len())
            .filter(|&i| {
                let lo = i.saturating_sub(2);
                let hi = (i + 3).min(samples.len());
                let mut window: Vec<f64> = samples[lo..hi].iter().map(|row| row.1).collect();
                window.sort_by(f64::total_cmp);
                (samples[i].1 - window[window.len() / 2]).abs() <= 1.0
            })
            .map(|i| samples[i])
            .collect();
        if filtered.is_empty() {
            return Err("no depth samples".into());
        }
        Ok(Self {
            samples: filtered,
            sigma_m,
            start_m: None,
        })
    }

    /// Reads CSV rows `timestamp_ns,depth_m` (lines starting with `#` are
    /// skipped), as `scripts/aqualoc_to_euroc.py` writes them.
    pub fn from_csv(path: &Path, sigma_m: f64) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut rows = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut fields = line.split(',');
            let (Some(t), Some(d)) = (fields.next(), fields.next()) else {
                return Err(format!("bad depth row: {line}"));
            };
            let t = t
                .trim()
                .parse::<i64>()
                .map_err(|e| format!("{line}: {e}"))?;
            let d = d
                .trim()
                .parse::<f64>()
                .map_err(|e| format!("{line}: {e}"))?;
            rows.push((t, d));
        }
        Self::new(rows, sigma_m).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Linear interpolation at `t`; `None` outside the samples.
    pub fn depth_at(&self, t: i64) -> Option<f64> {
        let after = self.samples.partition_point(|row| row.0 < t);
        if after == 0 || after == self.samples.len() {
            return self
                .samples
                .get(after)
                .filter(|row| row.0 == t)
                .map(|row| row.1);
        }
        let (t0, d0) = self.samples[after - 1];
        let (t1, d1) = self.samples[after];
        let a = (t - t0) as f64 / (t1 - t0).max(1) as f64;
        Some(d0 + a * (d1 - d0))
    }

    /// The factor for frame `frame_id` at `t`; the first call fixes the
    /// reference depth.
    pub fn factor(&mut self, frame_id: u64, t: i64) -> Option<ExternalFactor> {
        let depth = self.depth_at(t)?;
        let start = *self.start_m.get_or_insert(depth);
        let mut world_from_imu = SE3::identity();
        world_from_imu.translation.z = -(depth - start);
        Some(ExternalFactor {
            frame_id,
            measurement: ExternalMeasurement::PosePrior {
                world_from_imu,
                sqrt_information: Vector6::new(0.0, 0.0, 1.0 / self.sigma_m, 0.0, 0.0, 0.0),
                huber: 3.0,
            },
        })
    }
}

/// A zero body-velocity factor on every frame, `sigma_m_s` per axis: a motion
/// model for slow platforms (an ROV at 0.1-0.3 m/s). With `max_obs`, frames
/// tracking fewer observations are "starved" and get `starved_sigma_m_s`
/// instead (or, without it, they are the only frames with the prior).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VelocityPrior {
    pub sigma_m_s: f64,
    pub max_obs: Option<usize>,
    pub starved_sigma_m_s: Option<f64>,
}

impl VelocityPrior {
    /// The sigma for a frame with `observations` tracked observations, or
    /// `None` when that frame gets no prior.
    pub fn sigma_for(&self, observations: usize) -> Option<f64> {
        let starved = self.max_obs.is_some_and(|max| observations < max);
        match (self.max_obs, self.starved_sigma_m_s) {
            (None, _) => Some(self.sigma_m_s),
            (Some(_), Some(starved_sigma)) if starved => Some(starved_sigma),
            (Some(_), Some(_)) => Some(self.sigma_m_s),
            (Some(_), None) => starved.then_some(self.sigma_m_s),
        }
    }

    pub fn factor(&self, frame_id: u64, observations: usize) -> Option<ExternalFactor> {
        let sigma = self.sigma_for(observations)?;
        Some(body_velocity_factor(frame_id, Vector3::zeros(), sigma))
    }
}

/// When the newest state's speed exceeds `limit_m_s`, a body-velocity factor
/// towards the same direction at `limit_m_s` (`sigma_m_s` per axis). Slower
/// motion is never touched.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeedLimit {
    pub limit_m_s: f64,
    pub sigma_m_s: f64,
}

impl SpeedLimit {
    pub fn factor(&self, frame_id: u64, state: &BasaltNavState) -> Option<ExternalFactor> {
        let velocity = state.velocity_world_m_s;
        let speed = velocity.norm();
        if !(speed.is_finite() && speed > self.limit_m_s) {
            return None;
        }
        let target_world = velocity * (self.limit_m_s / speed);
        let target_body = state
            .imu_to_world
            .rotation
            .inverse_transform_vector(&target_world);
        Some(body_velocity_factor(frame_id, target_body, self.sigma_m_s))
    }
}

fn body_velocity_factor(frame_id: u64, body_velocity: Vector3<f64>, sigma: f64) -> ExternalFactor {
    ExternalFactor {
        frame_id,
        measurement: ExternalMeasurement::BodyVelocity {
            imu_from_body: SE3::identity(),
            imu_angular_velocity: Vector3::zeros(),
            body_velocity,
            sqrt_information: Vector3::repeat(1.0 / sigma),
        },
    }
}

/// The opt-in field priors of one replay.
#[derive(Debug, Clone, Default)]
pub struct FieldPriors {
    pub static_hold: Option<StaticHold>,
    pub depth: Option<DepthPrior>,
    pub velocity: Option<VelocityPrior>,
    pub speed_limit: Option<SpeedLimit>,
    held: bool,
}

impl FieldPriors {
    /// True when no prior is configured (the replay is unchanged).
    pub fn is_empty(&self) -> bool {
        self.static_hold.is_none()
            && self.depth.is_none()
            && self.velocity.is_none()
            && self.speed_limit.is_none()
    }

    /// Feed the frame's IMU samples before the estimator processes it.
    /// Returns whether the static hold still holds.
    pub fn before_frame(&mut self, imu: &[ImuSample]) -> bool {
        self.held = match self.static_hold.as_mut() {
            Some(hold) => {
                let was_holding = hold.moved_at_ns().is_none();
                let held = hold.observe(imu);
                if was_holding && !held {
                    eprintln!(
                        "static hold: motion at {} ns",
                        hold.moved_at_ns().unwrap_or(0)
                    );
                }
                held
            }
            None => false,
        };
        self.held
    }

    /// Queue this frame's factors on `estimator` after it processed the frame
    /// at `timestamp_ns`; `state` is that frame's estimate and `observations`
    /// its tracked observation count. Returns the number of factors added.
    pub fn after_frame(
        &mut self,
        estimator: &mut BasaltVioEstimator,
        timestamp_ns: i64,
        state: &BasaltNavState,
        observations: usize,
    ) -> usize {
        if self.is_empty() {
            return 0;
        }
        let Some(frame_id) = estimator
            .active_frames()
            .into_iter()
            .find(|(_, stamp)| *stamp == timestamp_ns)
            .map(|(frame_id, _)| frame_id)
        else {
            return 0;
        };
        let mut factors = Vec::new();
        if let Some(limit) = self.speed_limit {
            factors.extend(limit.factor(frame_id, state));
        }
        if let Some(prior) = self.velocity {
            factors.extend(prior.factor(frame_id, observations));
        }
        if let Some(depth) = self.depth.as_mut() {
            factors.extend(depth.factor(frame_id, timestamp_ns));
        }
        if let (true, Some(hold)) = (self.held, self.static_hold.as_ref()) {
            factors.push(hold.factor(frame_id));
        }
        let added = factors.len();
        for factor in factors {
            estimator.add_external_factor(factor);
        }
        added
    }
}

/// The command-line flags shared by the replay demos:
///
/// `--static-hold`, `--depth-csv FILE`, `--depth-sigma-m M` (0.05),
/// `--velocity-prior-sigma S`, `--velocity-prior-max-obs N`,
/// `--velocity-prior-starved-sigma S`, `--speed-limit V`,
/// `--speed-limit-sigma S` (0.1).
#[derive(Debug, Clone, PartialEq)]
pub struct FieldPriorOptions {
    pub static_hold: bool,
    pub depth_csv: Option<PathBuf>,
    pub depth_sigma_m: f64,
    pub velocity_prior_sigma: Option<f64>,
    pub velocity_prior_max_obs: Option<usize>,
    pub velocity_prior_starved_sigma: Option<f64>,
    pub speed_limit: Option<f64>,
    pub speed_limit_sigma: f64,
}

impl Default for FieldPriorOptions {
    fn default() -> Self {
        Self {
            static_hold: false,
            depth_csv: None,
            depth_sigma_m: 0.05,
            velocity_prior_sigma: None,
            velocity_prior_max_obs: None,
            velocity_prior_starved_sigma: None,
            speed_limit: None,
            speed_limit_sigma: 0.1,
        }
    }
}

impl FieldPriorOptions {
    pub const USAGE: &'static str = "[--static-hold] [--depth-csv FILE] [--depth-sigma-m M] \
         [--velocity-prior-sigma S] [--velocity-prior-max-obs N] [--velocity-prior-starved-sigma S] \
         [--speed-limit V] [--speed-limit-sigma S]";

    /// Consumes `option` (and its value from `next`) if it is one of these
    /// flags. `Ok(false)` leaves it to the caller.
    pub fn take<F>(&mut self, option: &str, mut next: F) -> Result<bool, String>
    where
        F: FnMut() -> Option<String>,
    {
        let mut value = |name: &str| next().ok_or_else(|| format!("{name} requires a value"));
        fn number<T: std::str::FromStr>(name: &str, text: String) -> Result<T, String>
        where
            T::Err: std::fmt::Display,
        {
            text.parse::<T>()
                .map_err(|e| format!("invalid {name}: {e}"))
        }
        match option {
            "--static-hold" => self.static_hold = true,
            "--depth-csv" => self.depth_csv = Some(PathBuf::from(value(option)?)),
            "--depth-sigma-m" => self.depth_sigma_m = number(option, value(option)?)?,
            "--velocity-prior-sigma" => {
                self.velocity_prior_sigma = Some(number(option, value(option)?)?);
            }
            "--velocity-prior-max-obs" => {
                self.velocity_prior_max_obs = Some(number(option, value(option)?)?);
            }
            "--velocity-prior-starved-sigma" => {
                self.velocity_prior_starved_sigma = Some(number(option, value(option)?)?);
            }
            "--speed-limit" => self.speed_limit = Some(number(option, value(option)?)?),
            "--speed-limit-sigma" => self.speed_limit_sigma = number(option, value(option)?)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// True when any flag was given.
    pub fn any(&self) -> bool {
        *self != Self::default()
    }

    pub fn build(&self) -> Result<FieldPriors, String> {
        let positive = |name: &str, v: f64| {
            if v.is_finite() && v > 0.0 {
                Ok(v)
            } else {
                Err(format!("{name} must be positive, got {v}"))
            }
        };
        if self.velocity_prior_sigma.is_none()
            && (self.velocity_prior_max_obs.is_some()
                || self.velocity_prior_starved_sigma.is_some())
        {
            return Err("--velocity-prior-max-obs/--velocity-prior-starved-sigma need --velocity-prior-sigma".into());
        }
        if self.velocity_prior_starved_sigma.is_some() && self.velocity_prior_max_obs.is_none() {
            return Err("--velocity-prior-starved-sigma needs --velocity-prior-max-obs".into());
        }
        Ok(FieldPriors {
            static_hold: self.static_hold.then(StaticHold::default),
            depth: self
                .depth_csv
                .as_deref()
                .map(|path| {
                    DepthPrior::from_csv(path, positive("--depth-sigma-m", self.depth_sigma_m)?)
                })
                .transpose()?,
            velocity: self
                .velocity_prior_sigma
                .map(|sigma| -> Result<VelocityPrior, String> {
                    Ok(VelocityPrior {
                        sigma_m_s: positive("--velocity-prior-sigma", sigma)?,
                        max_obs: self.velocity_prior_max_obs,
                        starved_sigma_m_s: self
                            .velocity_prior_starved_sigma
                            .map(|s| positive("--velocity-prior-starved-sigma", s))
                            .transpose()?,
                    })
                })
                .transpose()?,
            speed_limit: self
                .speed_limit
                .map(|limit| -> Result<SpeedLimit, String> {
                    Ok(SpeedLimit {
                        limit_m_s: positive("--speed-limit", limit)?,
                        sigma_m_s: positive("--speed-limit-sigma", self.speed_limit_sigma)?,
                    })
                })
                .transpose()?,
            held: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::UnitQuaternion;

    #[test]
    fn depth_prior_drops_glitches_and_interpolates() {
        let samples = vec![
            (0, 3.0),
            (100, 3.1),
            (200, -266.0),
            (300, 3.3),
            (400, 3.4),
            (500, 3.5),
        ];
        let mut prior = DepthPrior::new(samples, 0.05).unwrap();
        assert!(
            (prior.depth_at(250).unwrap() - 3.25).abs() < 1e-12,
            "glitch at 200 dropped"
        );
        assert_eq!(prior.depth_at(-1), None);
        assert_eq!(prior.depth_at(600), None);
        let first = prior.factor(7, 0).unwrap();
        let later = prior.factor(8, 500).unwrap();
        assert_eq!(first.frame_id, 7);
        match (first.measurement, later.measurement) {
            (
                ExternalMeasurement::PosePrior {
                    world_from_imu: a,
                    sqrt_information: wa,
                    ..
                },
                ExternalMeasurement::PosePrior {
                    world_from_imu: b, ..
                },
            ) => {
                assert!(a.translation.z.abs() < 1e-12);
                assert!(
                    (b.translation.z + 0.5).abs() < 1e-12,
                    "0.5 m deeper is 0.5 m lower"
                );
                assert_eq!(wa, Vector6::new(0.0, 0.0, 20.0, 0.0, 0.0, 0.0));
            }
            other => panic!("unexpected {other:?}"),
        }
        assert!(DepthPrior::new(vec![(0, 1.0)], 0.0).is_err());
    }

    #[test]
    fn velocity_prior_sigma_selection() {
        let always = VelocityPrior {
            sigma_m_s: 0.5,
            max_obs: None,
            starved_sigma_m_s: None,
        };
        assert_eq!(always.sigma_for(10), Some(0.5));
        assert_eq!(always.sigma_for(1000), Some(0.5));
        let starved_only = VelocityPrior {
            sigma_m_s: 0.5,
            max_obs: Some(150),
            starved_sigma_m_s: None,
        };
        assert_eq!(starved_only.sigma_for(149), Some(0.5));
        assert_eq!(starved_only.sigma_for(150), None);
        let two = VelocityPrior {
            sigma_m_s: 0.7,
            max_obs: Some(150),
            starved_sigma_m_s: Some(0.3),
        };
        assert_eq!(two.sigma_for(100), Some(0.3));
        assert_eq!(two.sigma_for(200), Some(0.7));
    }

    #[test]
    fn speed_limit_only_acts_above_the_limit_and_keeps_direction() {
        let limit = SpeedLimit {
            limit_m_s: 1.0,
            sigma_m_s: 0.1,
        };
        let mut state = BasaltNavState {
            imu_to_world: SE3::new(
                UnitQuaternion::from_axis_angle(&Vector3::z_axis(), std::f64::consts::FRAC_PI_2),
                Vector3::zeros(),
            ),
            velocity_world_m_s: Vector3::new(0.5, 0.0, 0.0),
            gyro_bias_rad_s: Vector3::zeros(),
            accel_bias_m_s2: Vector3::zeros(),
        };
        assert!(limit.factor(1, &state).is_none());
        state.velocity_world_m_s = Vector3::new(3.0, 0.0, 0.0);
        match limit.factor(1, &state).unwrap().measurement {
            ExternalMeasurement::BodyVelocity { body_velocity, .. } => {
                // World +x at 1 m/s is body -y for a body turned 90 deg about z.
                assert!((body_velocity - Vector3::new(0.0, -1.0, 0.0)).norm() < 1e-12);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn options_parse_and_validate() {
        let args = [
            "--static-hold",
            "--velocity-prior-sigma",
            "0.7",
            "--velocity-prior-max-obs",
            "150",
            "--velocity-prior-starved-sigma",
            "0.3",
            "--speed-limit",
            "2",
            "--other",
        ];
        let mut options = FieldPriorOptions::default();
        assert!(!options.any());
        let mut it = args.iter().map(|s| s.to_string());
        let mut rest = Vec::new();
        while let Some(option) = it.next() {
            if !options.take(&option, || it.next()).unwrap() {
                rest.push(option);
            }
        }
        assert_eq!(rest, vec!["--other".to_string()]);
        assert!(options.any());
        let priors = options.build().unwrap();
        assert!(priors.static_hold.is_some());
        assert_eq!(
            priors.velocity,
            Some(VelocityPrior {
                sigma_m_s: 0.7,
                max_obs: Some(150),
                starved_sigma_m_s: Some(0.3)
            })
        );
        assert_eq!(
            priors.speed_limit,
            Some(SpeedLimit {
                limit_m_s: 2.0,
                sigma_m_s: 0.1
            })
        );
        let mut bad = FieldPriorOptions::default();
        bad.velocity_prior_max_obs = Some(10);
        assert!(bad.build().is_err());
        assert!(FieldPriorOptions::default()
            .take("--depth-csv", || None)
            .is_err());
        assert!(FieldPriors::default().is_empty());
    }
}
