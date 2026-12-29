//! Re-solve the loop-closure pose graph that `stereo_vo_external_deep_files`
//! dumps to `<out-dir>/full/loop_pose_graph.txt`, without re-running the
//! frontend or loop verification. Use it to tune the pose-graph stage
//! (odometry information, GNC) on a fixed set of VO poses and verified loops.
//!
//! ```text
//! cargo run --release --example vo_loop_pose_graph_replay -- \
//!     --graph runs/05/full/loop_pose_graph.txt --out poses.txt \
//!     [--sequential-sigmas 0.05,0.002]
//! ```
//!
//! The output is KITTI-format camera-to-world poses, like `vo_poses.txt`.

use std::env;
use std::fs;

use nalgebra::{Matrix3, Matrix4, Matrix6, Rotation3, UnitQuaternion, Vector3};
use visloc_rs::{
    optimize_vo_loop_pose_graph, LoopClosureConstraint, Pose, SequentialEdgeSigmas,
    VoLoopClosureConfig, SE3,
};

fn se3_from_3x4(values: &[f64]) -> SE3 {
    let r = Matrix3::new(
        values[0], values[1], values[2], values[4], values[5], values[6], values[8], values[9],
        values[10],
    );
    let rotation = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix(&r));
    SE3::new(rotation, Vector3::new(values[3], values[7], values[11]))
}

fn parse_numbers(fields: &[&str]) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    Ok(fields
        .iter()
        .map(|field| field.parse::<f64>())
        .collect::<Result<_, _>>()?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph_path = None;
    let mut out_path = None;
    let mut config = VoLoopClosureConfig::default();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--graph" => graph_path = args.next(),
            "--out" => out_path = args.next(),
            "--sequential-sigmas" => {
                let value = args.next().ok_or("--sequential-sigmas needs a value")?;
                let parts = parse_numbers(&value.split(',').collect::<Vec<_>>())?;
                let [translation_m, rotation_rad] = parts[..] else {
                    return Err("--sequential-sigmas expects <t_m>,<r_rad>".into());
                };
                config.sequential_edge_sigmas = Some(SequentialEdgeSigmas {
                    translation_m,
                    rotation_rad,
                });
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let graph_path = graph_path.ok_or("--graph <loop_pose_graph.txt> is required")?;
    let out_path = out_path.ok_or("--out <poses.txt> is required")?;

    let mut poses = Vec::new();
    let mut constraints = Vec::new();
    let mut informations = Vec::new();
    for line in fs::read_to_string(&graph_path)?.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields.first().copied() {
            Some("VERTEX") if fields.len() >= 14 => {
                let values = parse_numbers(&fields[2..14])?;
                poses.push(Pose {
                    world_to_camera: se3_from_3x4(&values),
                });
            }
            Some("EDGE") if fields.len() >= 16 => {
                let values = parse_numbers(&fields[4..16])?;
                constraints.push(LoopClosureConstraint {
                    from_keyframe_id: fields[1].parse()?,
                    to_keyframe_id: fields[2].parse()?,
                    relative_pose: se3_from_3x4(&values),
                    inlier_count: fields[3].parse()?,
                    inlier_ratio: 1.0,
                    mean_sampson_error: 0.0,
                    score: 0.0,
                });
                informations.push(if fields.len() >= 52 {
                    Some(Matrix6::from_row_slice(&parse_numbers(&fields[16..52])?))
                } else {
                    None
                });
            }
            _ => {}
        }
    }
    let (refined, gnc) = optimize_vo_loop_pose_graph(&poses, &constraints, &informations, &config)?;
    let min_weight = gnc.edge_weights.iter().copied().fold(1.0_f64, f64::min);
    let down_weighted = gnc.edge_weights.iter().filter(|&&w| w < 0.5).count();
    println!(
        "poses={} loops={} cost {:.6} -> {:.6} ({} outer iters, converged={}, \
         inlier scale c={:.3}, min edge weight {:.3}, {} edges below 0.5)",
        poses.len(),
        constraints.len(),
        gnc.initial_cost,
        gnc.final_cost,
        gnc.outer_iterations,
        gnc.converged,
        gnc.inlier_scale,
        min_weight,
        down_weighted
    );
    // Edges are the n-1 sequential edges, then the loops in input order.
    for (index, &weight) in gnc.edge_weights.iter().enumerate() {
        if weight >= 0.5 {
            continue;
        }
        match index.checked_sub(poses.len().saturating_sub(1)) {
            None => println!(
                "  down-weighted sequential edge {index}->{} w={weight:.3}",
                index + 1
            ),
            Some(loop_index) => {
                let c = &constraints[loop_index];
                println!(
                    "  down-weighted loop edge {}->{} ({} inliers) w={weight:.3}",
                    c.from_keyframe_id, c.to_keyframe_id, c.inlier_count
                );
            }
        }
    }
    let mut text = String::new();
    for pose in &refined {
        let m: Matrix4<f64> = pose.world_to_camera.inverse().matrix();
        let row: Vec<String> = (0..3)
            .flat_map(|r| (0..4).map(move |c| (r, c)))
            .map(|(r, c)| format!("{:.9e}", m[(r, c)]))
            .collect();
        text.push_str(&row.join(" "));
        text.push('\n');
    }
    fs::write(&out_path, text)?;
    println!("wrote {out_path}");
    Ok(())
}
