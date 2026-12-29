//! The VIO's first state when the phone is already moving: velocity and
//! gravity from a second or two of tracks and IMU samples.
//!
//! The estimator starts at zero velocity, with the attitude from the mean
//! specific force. Started in mid-walk, both are wrong, and the points it
//! triangulates from that motion keep the scale wrong for seconds.
//!
//! With the gyroscope's rotations and the accelerometer's double integral
//! `a(t)`, the phone's path in the first frame's axes is
//! `v t + g t^2 / 2 + a(t)`: linear in the unknown velocity `v` and gravity
//! `g`, and so is each point's distance from its viewing rays. That gives a
//! closed-form solution (with `|g|` = 9.81), which is biased towards small
//! motion because it measures metres, not pixels; Levenberg-Marquardt on the
//! reprojection errors then corrects it, with the gyroscope's bias as a third
//! unknown. The accelerometer's bias is left at zero: over so short a time it
//! cannot be told from tilt.

use nalgebra::{Matrix3, SMatrix, SVector, UnitQuaternion, Vector2, Vector3, Vector6};
use visloc_basalt::ImuSample;
use visloc_core::geometry::SE3;

type Matrix6 = SMatrix<f64, 6, 6>;
type Vector9 = SVector<f64, 9>;
type Matrix9 = SMatrix<f64, 9, 9>;

const GRAVITY: f64 = 9.81;
/// A point's track needs this many of the window's frames.
const MIN_OBSERVATIONS: usize = 4;
/// Tracks used at most (the longest), and needed at least.
const MAX_TRACKS: usize = 120;
const MIN_TRACKS: usize = 15;
/// A track fits when its reprojection error (RMS) is under this, pixels.
const INLIER_PX: f64 = 2.0;
/// Random samples of the closed form (fewer for each clock offset), tracks in each, and the error at which
/// a track counts as not fitting one, pixels.
const SAMPLES: usize = 60;
const CLOCK_SAMPLES: usize = 20;
const SAMPLE_TRACKS: usize = 8;
const SAMPLE_PX: f64 = 5.0;
/// The share of [`SAMPLE_PX`] in the mean error above which the best sample is
/// not worth refining.
const HOPELESS: f64 = 0.8;
/// Clock offsets tried by [`solve_with_clock`]: up to this many steps either
/// way. Coarser ones can miss the right one of a phone that shakes fast.
const CLOCK_STEPS: i64 = 6;
const CLOCK_STEP_NS: i64 = 10_000_000;
/// Prior on the gyroscope's bias, rad/s.
const GYRO_BIAS_SIGMA: f64 = 0.01;

/// One frame of the window: undistorted normalized image points by track.
#[derive(Debug, Clone)]
pub struct StartFrame {
    pub timestamp_ns: i64,
    pub points: Vec<(u64, Vector2<f64>)>,
}

/// The state at the window's last frame, in that frame's IMU axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MovingStart {
    pub velocity_m_s: Vector3<f64>,
    /// Gravity, m/s² (pointing down).
    pub gravity_m_s2: Vector3<f64>,
    /// The share of the tracks that fit.
    pub inliers: f64,
}

/// The IMU's pose at a frame relative to the first, but for velocity and
/// gravity: its rotation, and the once and twice integrated specific force.
#[derive(Clone, Copy)]
struct Motion {
    rotation: Matrix3<f64>,
    velocity: Vector3<f64>,
    position: Vector3<f64>,
    seconds: f64,
}

/// Observations of one track: index of the frame, normalized point.
type Track = Vec<(usize, Vector2<f64>)>;

fn sample_at(imu: &[ImuSample], t_ns: f64) -> (Vector3<f64>, Vector3<f64>) {
    let k = imu.partition_point(|s| (s.timestamp_ns as f64) < t_ns);
    if k == 0 {
        return (imu[0].gyro_rad_s, imu[0].accel_m_s2);
    }
    if k == imu.len() {
        return (imu[k - 1].gyro_rad_s, imu[k - 1].accel_m_s2);
    }
    let (a, b) = (&imu[k - 1], &imu[k]);
    let w = (t_ns - a.timestamp_ns as f64) / (b.timestamp_ns - a.timestamp_ns) as f64;
    (
        a.gyro_rad_s.lerp(&b.gyro_rad_s, w),
        a.accel_m_s2.lerp(&b.accel_m_s2, w),
    )
}

fn integrate(imu: &[ImuSample], times_ns: &[i64], gyro_bias: &Vector3<f64>) -> Vec<Motion> {
    let mut rotation = UnitQuaternion::identity();
    let (mut velocity, mut position) = (Vector3::zeros(), Vector3::zeros());
    let mut out = vec![Motion {
        rotation: Matrix3::identity(),
        velocity,
        position,
        seconds: 0.0,
    }];
    for pair in times_ns.windows(2) {
        let span = (pair[1] - pair[0]) as f64;
        let steps = (span / 10e6).round().max(1.0);
        let dt = span / steps * 1e-9;
        for k in 0..steps as usize {
            let middle = pair[0] as f64 + (k as f64 + 0.5) * span / steps;
            let (gyro, accel) = sample_at(imu, middle);
            let half = UnitQuaternion::from_scaled_axis((gyro - gyro_bias) * (dt / 2.0));
            rotation *= half;
            let force = rotation * accel;
            rotation *= half;
            position += velocity * dt + force * (dt * dt / 2.0);
            velocity += force * dt;
        }
        out.push(Motion {
            rotation: rotation.to_rotation_matrix().into_inner(),
            velocity,
            position,
            seconds: (pair[1] - times_ns[0]) as f64 * 1e-9,
        });
    }
    out
}

/// Normal equations of one track in velocity and gravity (the first frame's
/// IMU axes), its point eliminated. `None` for a point without parallax.
fn track_equations(
    motion: &[Motion],
    track: &Track,
    imu_from_camera: &SE3,
) -> Option<(Matrix6, Vector6<f64>)> {
    let extrinsic = imu_from_camera.rotation.to_rotation_matrix().into_inner();
    let mut m = Matrix3::zeros();
    let mut n = SMatrix::<f64, 3, 6>::zeros();
    let mut b = Vector3::zeros();
    let mut h = Matrix6::zeros();
    let mut r = Vector6::zeros();
    for &(k, p) in track {
        let at = &motion[k];
        let ray = (at.rotation * extrinsic * Vector3::new(p.x, p.y, 1.0)).normalize();
        // Distance from the ray.
        let s = Matrix3::identity() - ray * ray.transpose();
        let known = at.position + at.rotation * imu_from_camera.translation;
        let mut j = SMatrix::<f64, 3, 6>::zeros();
        j.fixed_view_mut::<3, 3>(0, 0).copy_from(&(s * at.seconds));
        j.fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(s * (at.seconds * at.seconds / 2.0)));
        m += s;
        n += j;
        b += s * known;
        h += j.transpose() * j;
        r += j.transpose() * known;
    }
    let eigen = m.symmetric_eigenvalues();
    if eigen.min() < 1e-5 * eigen.max() {
        return None;
    }
    let inverse = m.try_inverse()?;
    Some((
        h - n.transpose() * inverse * n,
        n.transpose() * inverse * b - r,
    ))
}

/// Velocity and gravity from the summed equations, under `|g|` = 9.81.
fn closed_form(h: &Matrix6, r: &Vector6<f64>) -> Option<(Vector3<f64>, Vector3<f64>)> {
    // Bisect the multiplier of the constraint, in which |g| falls.
    let solve = |multiplier: f64| -> Option<Vector6<f64>> {
        let mut damped = *h;
        for i in 3..6 {
            damped[(i, i)] += multiplier;
        }
        damped.lu().solve(r)
    };
    let hv = h.fixed_view::<3, 3>(0, 0).into_owned();
    let hvg = h.fixed_view::<3, 3>(0, 3).into_owned();
    let reduced =
        h.fixed_view::<3, 3>(3, 3).into_owned() - hvg.transpose() * hv.try_inverse()? * hvg;
    let smallest = ((reduced + reduced.transpose()) / 2.0)
        .symmetric_eigenvalues()
        .min();
    let (mut low, mut high) = (-smallest, 1e6);
    for _ in 0..60 {
        let middle = (low + high) / 2.0;
        let g = solve(middle).map(|z| z.fixed_rows::<3>(3).norm());
        if g.is_none_or(|g| g > GRAVITY) {
            low = middle;
        } else {
            high = middle;
        }
    }
    let z = solve(high)?;
    let g: Vector3<f64> = z.fixed_rows::<3>(3).into_owned();
    (z.iter().all(|v| v.is_finite()) && g.norm() > 1e-6)
        .then(|| (z.fixed_rows::<3>(0).into_owned(), g.normalize() * GRAVITY))
}

/// Reprojection errors (pixels, two per observation), each track's point
/// triangulated from this motion; appended to `out`, with each track's end.
fn reproject(
    motion: &[Motion],
    tracks: &[Track],
    imu_from_camera: &SE3,
    focal: f64,
    velocity: &Vector3<f64>,
    gravity: &Vector3<f64>,
    out: &mut Vec<f64>,
) {
    let extrinsic = imu_from_camera.rotation.to_rotation_matrix().into_inner();
    let cameras: Vec<(Matrix3<f64>, Vector3<f64>)> = motion
        .iter()
        .map(|m| {
            let t = m.seconds;
            (
                (m.rotation * extrinsic).transpose(),
                velocity * t
                    + gravity * (t * t / 2.0)
                    + m.position
                    + m.rotation * imu_from_camera.translation,
            )
        })
        .collect();
    out.clear();
    for track in tracks {
        let mut point = Vector3::zeros();
        let mut weights = vec![1.0f64; track.len()];
        for _ in 0..2 {
            let mut m = Matrix3::identity() * 1e-10;
            let mut b = Vector3::zeros();
            for (&(k, p), w) in track.iter().zip(&weights) {
                let (rotation, center) = &cameras[k];
                for (row, value) in [(0, p.x), (1, p.y)] {
                    let a = (rotation.row(row) - rotation.row(2) * value).transpose() * *w;
                    m += a * a.transpose();
                    b += a * a.dot(center);
                }
            }
            point = m.try_inverse().map_or(point, |i| i * b);
            for (&(k, _), w) in track.iter().zip(weights.iter_mut()) {
                let (rotation, center) = &cameras[k];
                *w = 1.0 / (rotation * (point - center)).z.max(0.05);
            }
        }
        let start = out.len();
        let mut behind = false;
        for &(k, p) in track {
            let (rotation, center) = &cameras[k];
            let c = rotation * (point - center);
            behind |= c.z < 0.05;
            out.push((c.x / c.z - p.x) * focal);
            out.push((c.y / c.z - p.y) * focal);
        }
        if behind {
            out[start..].fill(20.0);
        }
    }
}

fn track_rms(errors: &[f64], tracks: &[Track]) -> Vec<f64> {
    let mut at = 0;
    tracks
        .iter()
        .map(|t| {
            let e = &errors[at..at + 2 * t.len()];
            at += 2 * t.len();
            (e.iter().map(|v| v * v).sum::<f64>() / t.len() as f64).sqrt()
        })
        .collect()
}

/// Solves for the state at the last of `frames` (in time order, about 0.1 s
/// apart). `imu` must cover them; `focal` turns normalized errors into
/// pixels. `None` when there is too little to go by.
pub fn solve(
    frames: &[StartFrame],
    imu: &[ImuSample],
    imu_from_camera: &SE3,
    focal: f64,
) -> Option<MovingStart> {
    let guess = guess(frames, imu, imu_from_camera, focal, SAMPLES)?;
    refine(guess, imu, imu_from_camera, focal).map(|(start, _)| start)
}

/// A state whose frames' clock was found to be off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClockedStart {
    /// The state at `timestamp_ns`.
    pub start: MovingStart,
    /// On the IMU's clock; the last frame, or the one before it if the IMU
    /// has not got there.
    pub timestamp_ns: i64,
    /// To add to the frames' timestamps for the IMU's.
    pub offset_ns: i64,
}

/// [`solve`] with the frames' clock off by up to 60 ms, for when it fits
/// nothing: the offset, to 10 ms, that the tracks fit best. A walk's shaking
/// tells it (30 ms is a degree or two of rotation), a smooth motion does not.
/// `None` also when the best is the largest offset tried, as it may then lie
/// beyond.
pub fn solve_with_clock(
    frames: &[StartFrame],
    imu: &[ImuSample],
    imu_from_camera: &SE3,
    focal: f64,
) -> Option<ClockedStart> {
    let (imu_first, imu_last) = (imu.first()?.timestamp_ns, imu.last()?.timestamp_ns);
    // The closed form tells the offset, at a fraction of the cost.
    let (offset_ns, guess) = (-CLOCK_STEPS..=CLOCK_STEPS)
        .filter_map(|k| {
            let offset_ns = k * CLOCK_STEP_NS;
            let shifted: Vec<StartFrame> = frames
                .iter()
                .map(|f| StartFrame {
                    timestamp_ns: f.timestamp_ns + offset_ns,
                    points: f.points.clone(),
                })
                .filter(|f| (imu_first..=imu_last).contains(&f.timestamp_ns))
                .collect();
            let guess = guess(&shifted, imu, imu_from_camera, focal, CLOCK_SAMPLES)?;
            Some((offset_ns, guess))
        })
        .min_by(|a, b| a.1.error.total_cmp(&b.1.error))?;
    if offset_ns.abs() == CLOCK_STEPS * CLOCK_STEP_NS {
        return None;
    }
    let timestamp_ns = *guess.times.last()?;
    let (start, _) = refine(guess, imu, imu_from_camera, focal)?;
    Some(ClockedStart {
        start,
        timestamp_ns,
        offset_ns,
    })
}

/// The closed form's answer, for [`refine`].
struct Guess {
    times: Vec<i64>,
    tracks: Vec<Track>,
    velocity: Vector3<f64>,
    gravity: Vector3<f64>,
    /// The mean over the tracks of their reprojection errors (RMS, at most
    /// [`SAMPLE_PX`]), pixels.
    error: f64,
}

/// The closed form, from the tracks that agree.
fn guess(
    frames: &[StartFrame],
    imu: &[ImuSample],
    imu_from_camera: &SE3,
    focal: f64,
    samples: usize,
) -> Option<Guess> {
    let times: Vec<i64> = frames.iter().map(|f| f.timestamp_ns).collect();
    let (first, last) = (*times.first()?, *times.last()?);
    if frames.len() < 5 || imu.first()?.timestamp_ns > first || imu.last()?.timestamp_ns < last {
        return None;
    }
    let mut by_id = std::collections::BTreeMap::<u64, Track>::new();
    for (k, frame) in frames.iter().enumerate() {
        for &(id, p) in &frame.points {
            by_id.entry(id).or_default().push((k, p));
        }
    }
    let mut tracks: Vec<Track> = by_id
        .into_values()
        .filter(|t| t.len() >= MIN_OBSERVATIONS)
        .collect();
    tracks.sort_by_key(|t| std::cmp::Reverse(t.len()));
    tracks.truncate(MAX_TRACKS);
    if tracks.len() < MIN_TRACKS {
        return None;
    }

    // The closed form, from all tracks and from random few (a handful of
    // wrong tracks spoils it), keeping the one most tracks fit.
    let mut errors = Vec::new();
    let motion = integrate(imu, &times, &Vector3::zeros());
    let equations: Vec<_> = tracks
        .iter()
        .filter_map(|t| track_equations(&motion, t, imu_from_camera))
        .collect();
    if equations.len() < MIN_TRACKS {
        return None;
    }
    let mut best: Option<(f64, Vector3<f64>, Vector3<f64>)> = None;
    let mut random = 0x9e37_79b9_7f4a_7c15u64;
    for round in 0..=samples {
        let mut h = Matrix6::zeros();
        let mut r = Vector6::zeros();
        for k in 0..if round == 0 {
            equations.len()
        } else {
            SAMPLE_TRACKS
        } {
            let pick = if round == 0 {
                k
            } else {
                // xorshift64: the same tracks always give the same answer.
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                (random % equations.len() as u64) as usize
            };
            h += equations[pick].0;
            r += equations[pick].1;
        }
        let Some((v, g)) = closed_form(&h, &r) else {
            continue;
        };
        reproject(
            &motion,
            &tracks,
            imu_from_camera,
            focal,
            &v,
            &g,
            &mut errors,
        );
        let score: f64 = track_rms(&errors, &tracks)
            .iter()
            .map(|e| e.min(SAMPLE_PX))
            .sum();
        if best.is_none_or(|b| score < b.0) {
            best = Some((score, v, g));
        }
    }
    let (score, velocity, gravity) = best?;
    let error = score / tracks.len() as f64;
    (error <= HOPELESS * SAMPLE_PX).then_some(Guess {
        times,
        tracks,
        velocity,
        gravity,
        error,
    })
}

/// The state at the last frame that minimizes the reprojection errors, under
/// a Huber loss at 1 px, and their mean as in [`Guess::error`].
fn refine(
    guess: Guess,
    imu: &[ImuSample],
    imu_from_camera: &SE3,
    focal: f64,
) -> Option<(MovingStart, f64)> {
    let Guess {
        times,
        tracks,
        mut velocity,
        mut gravity,
        ..
    } = guess;
    let mut errors = Vec::new();
    let whiten = |x: &Vector9, out: &mut Vec<f64>| {
        let bias: Vector3<f64> = x.fixed_rows::<3>(6).into_owned();
        let g: Vector3<f64> = x.fixed_rows::<3>(3).into_owned();
        reproject(
            &integrate(imu, &times, &bias),
            &tracks,
            imu_from_camera,
            focal,
            &x.fixed_rows::<3>(0).into_owned(),
            &(g.normalize() * GRAVITY),
            out,
        );
        for e in out.iter_mut() {
            if e.abs() > 1.0 {
                *e = e.signum() * (2.0 * e.abs() - 1.0).sqrt();
            }
        }
        out.extend(bias.iter().map(|b| b / GYRO_BIAS_SIGMA));
        out.push(g.norm() - GRAVITY);
    };
    let mut x = Vector9::zeros();
    x.fixed_rows_mut::<3>(0).copy_from(&velocity);
    x.fixed_rows_mut::<3>(3).copy_from(&gravity);
    let cost = |r: &[f64]| r.iter().map(|v| v * v).sum::<f64>();
    let (mut r, mut shifted) = (Vec::new(), Vec::new());
    whiten(&x, &mut r);
    let mut current = cost(&r);
    let mut lambda = 1e-3;
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); 9];
    for _ in 0..12 {
        for (j, column) in columns.iter_mut().enumerate() {
            let step = if j < 6 { 1e-4 } else { 1e-5 };
            let mut y = x;
            y[j] += step;
            whiten(&y, &mut shifted);
            column.clear();
            column.extend(shifted.iter().zip(&r).map(|(a, b)| (a - b) / step));
        }
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let h = Matrix9::from_fn(|i, j| dot(&columns[i], &columns[j]));
        let g = Vector9::from_fn(|i, _| dot(&columns[i], &r));
        let mut better = None;
        for _ in 0..5 {
            let mut damped = h;
            for i in 0..9 {
                damped[(i, i)] *= 1.0 + lambda;
            }
            if let Some(step) = damped.lu().solve(&-g) {
                whiten(&(x + step), &mut shifted);
                let c = cost(&shifted);
                if c < current {
                    better = Some((x + step, c));
                    break;
                }
            }
            lambda *= 10.0;
        }
        let Some((next, c)) = better else { break };
        let done = current - c < 1e-3 * current;
        (x, current) = (next, c);
        std::mem::swap(&mut r, &mut shifted);
        lambda = (lambda / 10.0f64).max(1e-6);
        if done {
            break;
        }
    }

    velocity = x.fixed_rows::<3>(0).into_owned();
    gravity = x.fixed_rows::<3>(3).normalize() * GRAVITY;
    let motion = integrate(imu, &times, &x.fixed_rows::<3>(6).into_owned());
    reproject(
        &motion,
        &tracks,
        imu_from_camera,
        focal,
        &velocity,
        &gravity,
        &mut errors,
    );
    let rms = track_rms(&errors, &tracks);
    let fitting = rms.iter().filter(|&&r| r < INLIER_PX).count();
    let end = motion.last()?;
    let to_end = end.rotation.transpose();
    let result = MovingStart {
        velocity_m_s: to_end * (velocity + gravity * end.seconds + end.velocity),
        gravity_m_s2: to_end * gravity,
        inliers: fitting as f64 / tracks.len() as f64,
    };
    result
        .velocity_m_s
        .iter()
        .chain(result.gravity_m_s2.iter())
        .all(|v| v.is_finite())
        .then(|| {
            let error = rms.iter().map(|e| e.min(SAMPLE_PX)).sum::<f64>() / rms.len() as f64;
            (result, error)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A walk at about 1.2 m/s with 2 Hz steps, turning slowly (and
    /// `rocking` about it, seconds of that turn), past points 2 to 10 m away.
    fn walk(
        outliers: usize,
        rocking: f64,
    ) -> (
        Vec<StartFrame>,
        Vec<ImuSample>,
        SE3,
        Vector3<f64>,
        Vector3<f64>,
    ) {
        let imu_from_camera = SE3::new(
            UnitQuaternion::from_euler_angles(0.1, -0.05, 1.5),
            Vector3::new(0.01, 0.07, -0.01),
        );
        let step = 2.0 * std::f64::consts::PI * 2.0;
        // World z up; the phone starts tilted.
        let attitude = |t: f64| {
            UnitQuaternion::from_euler_angles(0.2, 0.3, 0.4)
                * UnitQuaternion::from_scaled_axis(
                    Vector3::new(0.05, 0.3, -0.1) * (t + rocking * (step * t).sin()),
                )
        };
        let position = |t: f64| {
            Vector3::new(1.2 * t, 0.1 * t, 0.0)
                + Vector3::new(0.004, 0.006, 0.012) * (step * t).sin()
        };
        let velocity = |t: f64| {
            Vector3::new(1.2, 0.1, 0.0)
                + Vector3::new(0.004, 0.006, 0.012) * (step * (step * t).cos())
        };
        let down = Vector3::new(0.0, 0.0, -GRAVITY);
        let imu = (0..=170)
            .map(|k| {
                let t = f64::from(k) * 0.01;
                let a = Vector3::new(0.004, 0.006, 0.012) * (-step * step * (step * t).sin());
                ImuSample::new(
                    (t * 1e9) as i64,
                    Vector3::new(0.05, 0.3, -0.1) * (1.0 + rocking * step * (step * t).cos()),
                    attitude(t).inverse() * (a - down),
                )
            })
            .collect();
        let mut points = Vec::new();
        for k in 0..80u64 {
            let (u, v) = (
                ((k * 37) % 80) as f64 / 40.0 - 1.0,
                ((k * 53) % 80) as f64 / 40.0 - 1.0,
            );
            let depth = 2.0 + (k % 9) as f64;
            let camera = imu_from_camera.rotation * Vector3::new(u * 0.5, v * 0.8, 1.0) * depth;
            points.push(attitude(0.0) * camera);
        }
        let frames = (0..=15)
            .map(|k| {
                let t = f64::from(k) * 0.1;
                StartFrame {
                    timestamp_ns: (t * 1e9) as i64,
                    points: points
                        .iter()
                        .enumerate()
                        .filter_map(|(id, p)| {
                            let body = attitude(t).inverse() * (p - position(t));
                            let c = imu_from_camera.rotation.inverse()
                                * (body - imu_from_camera.translation);
                            // Outliers slide across the image.
                            let slide = if id < outliers {
                                0.03 * f64::from(k)
                            } else {
                                0.0
                            };
                            (c.z > 0.2).then(|| {
                                (
                                    id as u64,
                                    Vector2::new(c.x / c.z + slide, c.y / c.z - slide),
                                )
                            })
                        })
                        .collect(),
                }
            })
            .collect();
        let at_end = attitude(1.5).inverse();
        (
            frames,
            imu,
            imu_from_camera,
            at_end * velocity(1.5),
            at_end * down,
        )
    }

    #[test]
    fn a_walk_gives_its_velocity_and_gravity() {
        for outliers in [0, 12] {
            let (frames, imu, extrinsic, velocity, gravity) = walk(outliers, 0.0);
            let got = solve(&frames, &imu, &extrinsic, 270.0).expect("solved");
            let error = (got.velocity_m_s - velocity).norm();
            assert!(error < 0.05, "{outliers} outliers: off by {error} m/s");
            let tilt = got.gravity_m_s2.angle(&gravity).to_degrees();
            assert!(tilt < 0.5, "{outliers} outliers: off by {tilt} deg");
            assert!(got.inliers > 0.8, "inliers {}", got.inliers);
        }
    }

    #[test]
    fn a_shaking_walk_tells_the_clock_offset() {
        let (frames, imu, extrinsic, ..) = walk(12, 0.2);
        let right = solve(&frames, &imu, &extrinsic, 270.0).expect("solved");
        for offset_ms in [-40, 30] {
            let mut late = frames.clone();
            for frame in &mut late {
                frame.timestamp_ns -= offset_ms * 1_000_000;
            }
            let plain = solve(&late, &imu, &extrinsic, 270.0);
            assert!(plain.is_none_or(|s| s.inliers < 0.6));
            let found = solve_with_clock(&late, &imu, &extrinsic, 270.0).expect("found");
            assert_eq!(found.offset_ns, offset_ms * 1_000_000);
            // The first or last frames can fall outside the IMU's samples.
            if found.timestamp_ns == frames.last().unwrap().timestamp_ns {
                let error = (found.start.velocity_m_s - right.velocity_m_s).norm();
                assert!(error < 0.05, "{offset_ms} ms: off by {error} m/s");
            }
        }
        // As far off as it looks, or farther: not found.
        let mut far = frames;
        for frame in &mut far {
            frame.timestamp_ns -= 80_000_000;
        }
        let found = solve_with_clock(&far, &imu, &extrinsic, 270.0);
        assert!(found.is_none_or(|f| f.start.inliers < 0.6));
    }

    #[test]
    fn too_little_to_go_by_gives_nothing() {
        let (mut frames, imu, extrinsic, ..) = walk(0, 0.0);
        assert!(solve(&frames[..4], &imu, &extrinsic, 270.0).is_none());
        assert!(solve(&frames, &imu[..100], &extrinsic, 270.0).is_none());
        for frame in &mut frames {
            frame.points.truncate(10);
        }
        assert!(solve(&frames, &imu, &extrinsic, 270.0).is_none());
    }
}
