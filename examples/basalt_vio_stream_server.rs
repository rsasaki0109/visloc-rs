//! Basalt stereo-inertial VIO and the online mapper, fed one frame at a time
//! over stdin, answering each frame with its pose on stdout: the visual SLAM
//! a simulated robot steers on (RobotNativeEngine example 164 `--visloc`).
//!
//! ```text
//! basalt_vio_stream_server --calibration CALIB.json --config CONFIG.json --out-dir DIR [--save-map DIR]
//!     [--optimize-every K] [--pose-graph] [--loop-depth M] [--loop-sigma M] [--loop-pointwise DEG] [--moving-tracks [--moving-px PX] [--moving-ratio R] [--moving-strikes N]] [--periodic-iterations N] [--loop-factors] [--propagate-merge]
//! ```
//!
//! `--optimize-every K` (20): a background optimization every K keyframes
//! (the online demo's 100 corrects a robot's pose too seldom).
//! `--pose-graph`: correct the answers from a 4-DoF pose graph solved on every
//! accepted loop (below) instead of from the background optimizations.
//! `--loop-depth M` (8): the farthest stereo point a loop's rigid fit for
//! the pose graph uses; a drone over a street needs about 30.
//! `--loop-sigma M` (0.2): a loop's position noise in the pose graph (m);
//! a loop is dropped past three of it. Fits to points 10-30 m away are
//! looser than the room-scale default.
//! `--loop-pointwise DEG`: fit a loop's relative pose for the pose graph to
//! the angles between stereo points and rays (inliers within DEG) instead of
//! rigidly to the points; for points tens of metres away.
//! `--moving-tracks`: leave out of each frame the tracks whose motion
//! disagrees with the pose the IMU predicts (the estimator's box-free
//! `MovingTrackFilter`): traffic in view. `--moving-px`, `--moving-ratio`
//! and `--moving-strikes` set its `min_residual_px` (3), `reference_ratio`
//! (4) and `strikes` (2).
//! `--periodic-iterations N`, `--loop-factors` and `--propagate-merge` set the
//! online mapper's `periodic_iterations`, `loop_closure_factors` and
//! `propagate_merge_correction`.
//!
//! stdin, one message a line:
//!
//! - `I t_ns gx gy gz ax ay az`: an IMU sample (rad/s, m/s^2, IMU frame).
//! - `F t_ns cam0.png cam1.png`: a stereo frame. Every IMU sample up to and
//!   including `t_ns` must have been sent before it.
//! - `Q`: finish: run the mapper's final optimization, write the
//!   trajectories (and the map) and exit.
//!
//! stdout, one line per frame:
//! `P t_ns tx ty tz qx qy qz qw rx ry rz rqx rqy rqz rqw observations corrections`:
//! the IMU-to-world pose with the mapper's latest correction applied, then the
//! raw VIO pose, the frame's tracked observations and how many corrections
//! the mapper has made. The VIO world is gravity-aligned (z up) at the first
//! frame's IMU position, with its yaw.
//!
//! The correction: when a background optimization of the mapper is merged,
//! the newest keyframe it optimized gives `C = T_mapper(k) * T_vio(k)^-1`,
//! and every later VIO pose is reported as `C * T_vio`. Keyframes added
//! while the optimization ran keep their VIO pose in the mapper, so only the
//! optimized ones are used.
//!
//! The mapper leaves the gauge free (as upstream Basalt does): its whole map
//! can drift in position and yaw away from the VIO world. So the correction
//! is taken back to the VIO world at the mapper's first keyframe: with
//! `G` the yaw and translation of `T_vio(0) * T_mapper(0)^-1` (gravity is
//! observable, so roll and pitch are left to the mapper), the answer is
//! `G * C * T_vio`.
//!
//! The background optimization corrects late: in RNE example 165 (a drone
//! in a ReplicaCAD apartment, about 1000 keyframes) one took 50-60 s on its
//! single thread, so a loop closed at 184 s reached the answers at 235 s.
//! With `--pose-graph` every accepted loop instead adds the relative pose of
//! a rigid fit of the two keyframes' stereo points to a 4-DoF pose graph
//! over the keyframes' VIO poses (`mapper_pose_graph`, about 90 ms for 1000
//! keyframes), and `C` comes from its newest keyframe. Replaying that
//! flight, the answers' error fell from 0.23 m mean, 0.85 m max to 0.09 m
//! mean, 0.30 m max (no alignment).

#[path = "basalt_map/map_files.rs"]
mod map_files;

use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead, BufWriter, Write},
    path::PathBuf,
    sync::{mpsc, Arc, Mutex},
    thread,
};

use nalgebra::{UnitQuaternion, Vector3};
use serde_json::json;
use visloc_basalt::{
    config::BasaltConfig,
    euroc::read_camera_image,
    mapper_correction::{propagate_interpolated, tum_string},
    mapper_online::{OnlineMapperConfig, OnlineNfrMapper, SentImageFilter},
    mapper_pose_graph::PoseGraphConfig,
    vio::MargData,
    BasaltCalibration, BasaltVioEstimatorAdapter, EurocSensorFrame, ImuSample,
};
use visloc_core::geometry::SE3;

/// The last merged optimization: its newest keyframe and that keyframe's
/// pose, its first keyframe and that keyframe's pose, and the merge count.
type Anchor = Arc<Mutex<Option<MergedAnchor>>>;

struct MergedAnchor {
    newest: (u64, SE3),
    first: (u64, SE3),
    merges: usize,
}

/// The yaw (about the gravity-aligned z axis) and translation of `pose`.
fn yaw_and_translation(pose: &SE3) -> SE3 {
    let (_, _, yaw) = pose.rotation.euler_angles();
    SE3 {
        rotation: UnitQuaternion::from_axis_angle(&Vector3::z_axis(), yaw),
        translation: pose.translation,
    }
}

struct Args {
    calibration: PathBuf,
    config: PathBuf,
    out_dir: PathBuf,
    save_map: Option<PathBuf>,
    optimize_every_k: usize,
    periodic_iterations: Option<usize>,
    loop_factors: bool,
    propagate: bool,
    pose_graph: bool,
    loop_depth: Option<f64>,
    loop_sigma: Option<f64>,
    loop_pointwise: Option<f64>,
    moving_tracks: bool,
    moving: visloc_basalt::dynamic_objects::MovingTrackParams,
}

fn parse_args() -> Result<Args, String> {
    let mut calibration = None;
    let mut config = None;
    let mut out_dir = None;
    let mut save_map = None;
    let mut optimize_every_k = 20;
    let mut periodic_iterations = None;
    let mut loop_factors = false;
    let mut propagate = false;
    let mut pose_graph = false;
    let mut loop_depth = None;
    let mut loop_sigma = None;
    let mut loop_pointwise = None;
    let mut moving_tracks = false;
    let mut moving = visloc_basalt::dynamic_objects::MovingTrackParams::default();
    let mut arguments = env::args().skip(1);
    while let Some(option) = arguments.next() {
        let mut value = || {
            arguments
                .next()
                .ok_or_else(|| format!("{option} needs a value"))
        };
        match option.as_str() {
            "--calibration" => calibration = Some(PathBuf::from(value()?)),
            "--config" => config = Some(PathBuf::from(value()?)),
            "--out-dir" => out_dir = Some(PathBuf::from(value()?)),
            "--save-map" => save_map = Some(PathBuf::from(value()?)),
            "--optimize-every" => {
                optimize_every_k = value()?
                    .parse()
                    .map_err(|_| "--optimize-every takes a keyframe count")?;
            }
            "--periodic-iterations" => {
                periodic_iterations = Some(
                    value()?
                        .parse()
                        .map_err(|_| "--periodic-iterations takes a count")?,
                );
            }
            "--loop-factors" => loop_factors = true,
            "--propagate-merge" => propagate = true,
            "--pose-graph" => pose_graph = true,
            "--moving-tracks" => moving_tracks = true,
            "--moving-px" => {
                moving.min_residual_px =
                    value()?.parse().map_err(|_| "--moving-px takes pixels")?;
            }
            "--moving-ratio" => {
                moving.reference_ratio = value()?
                    .parse()
                    .map_err(|_| "--moving-ratio takes a ratio")?;
            }
            "--moving-strikes" => {
                moving.strikes = value()?
                    .parse()
                    .map_err(|_| "--moving-strikes takes a count")?;
            }
            "--loop-pointwise" => {
                loop_pointwise = Some(
                    value()?
                        .parse()
                        .map_err(|_| "--loop-pointwise takes degrees")?,
                );
            }
            "--loop-sigma" => {
                loop_sigma = Some(value()?.parse().map_err(|_| "--loop-sigma takes metres")?);
            }
            "--loop-depth" => {
                loop_depth = Some(value()?.parse().map_err(|_| "--loop-depth takes metres")?);
            }
            other => return Err(format!("unknown option {other}")),
        }
    }
    Ok(Args {
        calibration: calibration.ok_or("--calibration is required")?,
        config: config.ok_or("--config is required")?,
        out_dir: out_dir.ok_or("--out-dir is required")?,
        save_map,
        optimize_every_k,
        periodic_iterations,
        loop_factors,
        propagate,
        pose_graph,
        loop_depth,
        loop_sigma,
        loop_pointwise,
        moving_tracks,
        moving,
    })
}

fn main() {
    if let Err(error) = run() {
        eprintln!("basalt_vio_stream_server: {error}");
        std::process::exit(1);
    }
}

fn numbers(fields: &[&str]) -> Result<Vec<f64>, String> {
    fields
        .iter()
        .map(|f| f.parse::<f64>().map_err(|_| format!("bad number {f:?}")))
        .collect()
}

fn pose_fields(pose: &SE3) -> String {
    let t = pose.translation;
    let q = pose.rotation.quaternion();
    format!(
        "{:.6} {:.6} {:.6} {:.8} {:.8} {:.8} {:.8}",
        t.x, t.y, t.z, q.i, q.j, q.k, q.w
    )
}

#[allow(clippy::too_many_lines)]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args()?;
    fs::create_dir_all(&args.out_dir)?;
    let calibration = BasaltCalibration::from_path(&args.calibration)?;
    let mut config = BasaltConfig::from_json(&fs::read_to_string(&args.config)?)?;
    // As in basalt_euroc_online_slam_demo: urgent keyframes on.
    for (key, value) in [
        ("config.vio_urgent_kf_keypoints_thresh", json!(0.5)),
        ("config.vio_urgent_min_frames_after_kf", json!(2)),
    ] {
        config.values.entry(key.to_string()).or_insert(value);
    }
    let mut adapter = BasaltVioEstimatorAdapter::from_config(&calibration, &config)?;
    adapter.estimator.set_lean_marg_data(true);
    if args.moving_tracks {
        adapter.estimator.set_moving_track_filter(args.moving);
    }

    let online_mapper = OnlineNfrMapper::new(
        config.mapper_config()?,
        calibration.clone(),
        config.offline_mapper_config()?,
        config.mapper_global_ba_config()?,
        OnlineMapperConfig {
            imu_samples: Arc::from([]),
            optimize_every_k: args.optimize_every_k,
            periodic_iterations: args
                .periodic_iterations
                .unwrap_or(OnlineMapperConfig::default().periodic_iterations),
            loop_closure_factors: args.loop_factors,
            propagate_merge_correction: args.propagate,
            pose_graph_loops: args.pose_graph,
            pose_graph_max_depth_m: args
                .loop_depth
                .unwrap_or(OnlineMapperConfig::default().pose_graph_max_depth_m),
            pose_graph_pointwise_deg: args.loop_pointwise.unwrap_or(0.0),
            ..OnlineMapperConfig::default()
        },
    );

    let (sender, receiver) = mpsc::sync_channel::<MargData>(64);
    let anchor: Anchor = Arc::new(Mutex::new(None));
    let anchor_for_mapper = Arc::clone(&anchor);
    let pose_graph = args.pose_graph;
    let mut pose_graph_config = PoseGraphConfig::default();
    if let Some(sigma) = args.loop_sigma {
        pose_graph_config.loop_position_sigma = sigma;
        pose_graph_config.max_loop_position_residual = 3.0 * sigma;
    }
    let mapper_handle = thread::spawn(move || {
        let mut mapper = online_mapper;
        let mut pose_graph_loops = 0usize;
        let mut pending: Option<u64> = None;
        let mut merges = 0usize;
        let mut errors = Vec::new();
        while let Ok(mut packet) = receiver.recv() {
            match mapper.ingest_packet(&mut packet, None) {
                Ok(report) => {
                    if pose_graph && mapper.pose_graph_edges().len() > pose_graph_loops {
                        // A new loop: solve the 4-DoF pose graph and answer
                        // from its newest keyframe (the first keyframe is
                        // held at its VIO pose, so the gauge is the VIO's).
                        pose_graph_loops = mapper.pose_graph_edges().len();
                        let started = std::time::Instant::now();
                        let solution = mapper.solve_pose_graph(&pose_graph_config);
                        if let (Some((&key, pose)), Some((&first, first_pose))) = (
                            solution.poses.iter().next_back(),
                            solution.poses.iter().next(),
                        ) {
                            merges += 1;
                            *anchor_for_mapper.lock().expect("lock") = Some(MergedAnchor {
                                newest: (key, pose.clone()),
                                first: (first, first_pose.clone()),
                                merges,
                            });
                        }
                        eprintln!(
                            "pose graph: {} keyframes, {} loops used, {} dropped, {:.1} ms",
                            solution.poses.len(),
                            solution.loops_used,
                            solution.loops_dropped,
                            started.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    if report.optimize_merge.is_some() && !pose_graph {
                        if let Some(key) = pending.take() {
                            let poses = &mapper.inner().frame_poses;
                            if let (Some(pose), Some((first, first_pose))) =
                                (poses.get(&key), poses.iter().next())
                            {
                                merges += 1;
                                *anchor_for_mapper.lock().expect("lock") = Some(MergedAnchor {
                                    newest: (key, pose.clone()),
                                    first: (*first, first_pose.clone()),
                                    merges,
                                });
                            }
                        }
                    }
                    if report.optimize_triggered {
                        pending = mapper.inner().frame_poses.keys().next_back().copied();
                    }
                    if report.accepted_loop_pair_count > 0 {
                        eprintln!(
                            "mapper: {} loop pairs accepted",
                            report.accepted_loop_pair_count
                        );
                    }
                }
                Err(error) => errors.push(error.to_string()),
            }
        }
        (mapper, errors)
    });

    let mut imu: Vec<ImuSample> = Vec::new();
    let mut frame_id: u64 = 0;
    let mut last_frame_ns: Option<i64> = None;
    let mut sent_images = SentImageFilter::new();
    let mut vio_trajectory: BTreeMap<u64, (i64, SE3)> = BTreeMap::new();
    let mut causal: Vec<(i64, SE3)> = Vec::new();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields.first().copied() {
            Some("I") if fields.len() == 8 => {
                let v = numbers(&fields[2..])?;
                imu.push(ImuSample::new(
                    fields[1].parse()?,
                    Vector3::new(v[0], v[1], v[2]),
                    Vector3::new(v[3], v[4], v[5]),
                ));
            }
            Some("F") if fields.len() == 4 => {
                let t_ns: i64 = fields[1].parse()?;
                let cam0 = read_camera_image(fields[2])?;
                let cam1 = read_camera_image(fields[3])?;
                // As EurocSensorDataset::frame: the samples after the last
                // frame through this one; frame zero also levels its pose
                // with the first sample at or after it.
                let interval: Vec<ImuSample> = imu
                    .iter()
                    .filter(|s| last_frame_ns.is_none_or(|p| s.timestamp_ns > p))
                    .filter(|s| s.timestamp_ns <= t_ns)
                    .copied()
                    .collect();
                let initialization_imu = (frame_id == 0)
                    .then(|| imu.iter().rev().find(|s| s.timestamp_ns <= t_ns).copied())
                    .flatten();
                imu.retain(|s| s.timestamp_ns > t_ns);
                let frame = EurocSensorFrame {
                    frame_id,
                    timestamp_ns: t_ns,
                    cam0,
                    cam1: Some(cam1),
                    cam0_path: PathBuf::from(fields[2]),
                    cam1_path: Some(PathBuf::from(fields[3])),
                    imu: interval,
                    initialization_imu,
                };
                let output = adapter.process(frame)?;
                let vio = output.estimator.state.imu_to_world.clone();
                vio_trajectory.insert(frame_id, (t_ns, vio.clone()));
                if output.estimator.marg_data.is_mapper_packet() {
                    let mut marg = output.estimator.marg_data;
                    sent_images.strip_sent(&mut marg);
                    sender.send(marg).map_err(|_| "the mapper thread ended")?;
                }
                let (corrected, corrections) = match &*anchor.lock().expect("lock") {
                    Some(merged) => match (
                        vio_trajectory.get(&merged.newest.0),
                        vio_trajectory.get(&merged.first.0),
                    ) {
                        (Some((_, vio_at_key)), Some((_, vio_at_first))) => {
                            let gauge = yaw_and_translation(
                                &vio_at_first.compose(&merged.first.1.inverse()),
                            );
                            (
                                gauge
                                    .compose(&merged.newest.1)
                                    .compose(&vio_at_key.inverse())
                                    .compose(&vio),
                                merged.merges,
                            )
                        }
                        _ => (vio.clone(), 0),
                    },
                    None => (vio.clone(), 0),
                };
                writeln!(
                    out,
                    "P {t_ns} {} {} {} {corrections}",
                    pose_fields(&corrected),
                    pose_fields(&vio),
                    output.tracks.observations.len(),
                )?;
                out.flush()?;
                causal.push((t_ns, corrected));
                last_frame_ns = Some(t_ns);
                frame_id += 1;
            }
            Some("Q") => break,
            Some(_) => return Err(format!("bad line {line:?}").into()),
            None => {}
        }
    }
    drop(sender);
    let (mut mapper, errors) = mapper_handle.join().map_err(|_| "mapper thread panicked")?;
    if let Some(error) = errors.first() {
        return Err(format!("mapper: {error}").into());
    }
    if vio_trajectory.is_empty() {
        return Ok(());
    }
    let report = mapper.finalize()?;
    let mapper_poses = visloc_basalt::mapper_correction::result_keyframe_poses(&report.result);
    let interpolated = propagate_interpolated(&vio_trajectory, &mapper_poses)?;
    fs::write(
        args.out_dir.join("trajectory_online.tum"),
        tum_string(&interpolated),
    )?;
    let vio: Vec<(i64, SE3)> = vio_trajectory.values().cloned().collect();
    fs::write(args.out_dir.join("trajectory_vio.tum"), tum_string(&vio))?;
    fs::write(
        args.out_dir.join("trajectory_causal.tum"),
        tum_string(&causal),
    )?;
    fs::write(
        args.out_dir.join("trajectory_online_kf.tum"),
        &report.trajectory_tum,
    )?;
    if let Some(map_dir) = &args.save_map {
        let inner = mapper.inner();
        let export = inner.localization_map()?;
        let saved = map_files::save(
            map_dir,
            &export,
            &calibration,
            inner.feature_config.max_points,
            &map_files::Frontend {
                local_contrast: None,
                smoothing: None,
                quality_level: None,
            },
            false,
        )?;
        eprintln!(
            "saved map: images={} landmarks={} -> {}",
            saved["images"],
            saved["landmarks"],
            map_dir.display()
        );
    }
    eprintln!(
        "frames={} out={}",
        vio_trajectory.len(),
        args.out_dir.display()
    );
    Ok(())
}
