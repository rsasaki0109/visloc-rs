//! `visloc_people_node`: the people around the robot, tracked from its
//! camera and placed in the map while it localizes (`visloc_ros2::people`).
//!
//! Camera-0 images go through YOLOX (ONNX Runtime, loaded from
//! `ORT_DYLIB_PATH`) and ByteTrack; each tracked person is placed on the floor
//! with the body's pose in the map from `visloc_map_localize_node`
//! (`map_pose`) at the image's time. The floor is found in the saved map
//! (`map`), or set by the camera's height (`camera_height_m`). Images come
//! faster than the detector runs: the newest waiting image is taken, the
//! others dropped.

use std::collections::BTreeMap;
use std::io::Write;
use std::process;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use visloc_core::geometry::SE3;
use visloc_objects::yolox::YoloxConfig;
use visloc_objects::{RgbImage, TrackedObject, YoloxOnnxDetector};
use visloc_ros2::dds::{output_qos, publish_logged, sensor_qos, spawn_receiver, RosNode};
use visloc_ros2::image::{decode_luma, LumaPixels};
use visloc_ros2::map_localize::{load_basalt_map, se3_from_ros};
use visloc_ros2::msgs::{Header, Image, PointCloud2, PointField, PoseWithCovarianceStamped, Time};
use visloc_ros2::params::NodeArgs;
use visloc_ros2::people::{ground_from_map, PeopleConfig, PeoplePerception, Person};

const USAGE: &str = "\
visloc_people_node -- people tracked from the camera and placed in the map

USAGE:
  visloc_people_node --model yolox_nano.onnx --calibration calib.json [options]

PARAMETERS (--name value  or  -p name:=value):
  model             YOLOX ONNX model (ORT_DYLIB_PATH names the ONNX Runtime library)
  input_size        the model's input size: 416 (nano, tiny) or 640 (s, m, l, x)  [416]
  calibration       Basalt calibration JSON (camera 0 and T_imu_cam)
  map               saved map directory: the floor from its points             [none]
  camera_height_m   without map: the camera's height above the floor (m)       [none]
  min_score         place tracked people scored at least this                  [0.5]
  keep_head_cut     keep boxes cut only by the top of the image                [true]
  reid_forget_s     people's IDs in the map: a person placed within reid_gate_m
                    (0.4) of one seen in the last reid_forget_s keeps their
                    ID; 0 publishes the image tracks' IDs                      [60]
  body_radius_m     put the person this far beyond the box's bottom (the front
                    of the feet), where the middle of the body stands          [0.15]
  min_height_m      drop people placed shorter (not for boxes cut at the top;
                    0: none)                                                    [1.0]
  max_height_m      drop people placed taller (0: none)                        [2.3]
  max_pose_gap_ms   a map pose within this of the image's time                 [60]
  pose_wait_ms      wait this long for the map pose of an image (it comes after) [300]
  record            CSV of every placed person (object_id,class_id,timestamp_ns,
                    x,y,z,height,distance), for scripts/evaluate_people_tracking.py
  map_frame         frame of the output                                        [map]
  domain_id         DDS domain (default: $ROS_DOMAIN_ID or 0)
  node_name         node name                                                  [visloc_people]

TOPICS (remap with --remap from=to or -r from:=to):
  in : image (sensor_msgs/Image, camera 0), map_pose
       (geometry_msgs/PoseWithCovarianceStamped, visloc_map_localize_node's: the IMU's
       pose in the map)
  out: people (sensor_msgs/PointCloud2 in map_frame: x, y, z of each person's foot,
       id = track ID as float32)
";

fn main() {
    if let Err(error) = run() {
        eprintln!("visloc_people_node: {error}");
        process::exit(1);
    }
}

/// `x, y, z, id` float32 points, little-endian.
fn people_cloud(header: Header, people: &[Person]) -> PointCloud2 {
    let mut data = Vec::with_capacity(people.len() * 16);
    for p in people {
        for value in [
            p.foot.x as f32,
            p.foot.y as f32,
            p.foot.z as f32,
            p.id as f32,
        ] {
            data.extend_from_slice(&value.to_le_bytes());
        }
    }
    let width = people.len() as u32;
    let field = |name: &str, offset| PointField {
        name: name.into(),
        offset,
        datatype: PointField::FLOAT32,
        count: 1,
    };
    PointCloud2 {
        header,
        height: 1,
        width,
        fields: vec![field("x", 0), field("y", 4), field("z", 8), field("id", 12)],
        is_bigendian: false,
        point_step: 16,
        row_step: 16 * width,
        data,
        is_dense: true,
    }
}

fn rgb_from_msg(msg: &Image) -> Result<RgbImage, String> {
    let luma = decode_luma(msg).map_err(|error| format!("image: {error:?}"))?;
    let gray: Vec<u8> = match &luma.pixels {
        LumaPixels::U8(pixels) => pixels.clone(),
        LumaPixels::U16(pixels) => pixels.iter().map(|v| (v >> 8) as u8).collect(),
    };
    RgbImage::from_gray(luma.width, luma.height, &gray).map_err(|error| format!("image: {error:?}"))
}

fn run() -> Result<(), String> {
    let args = NodeArgs::parse(std::env::args().skip(1))?;
    if args.help {
        print!("{USAGE}");
        return Ok(());
    }
    let model = args.string("model").ok_or("model is required")?;
    let calibration_path = args
        .string("calibration")
        .ok_or("calibration is required")?;
    let input_size: usize = args.parsed_or("input_size", 416)?;
    let map_dir = args.string("map");
    let camera_height_m: Option<f64> = args
        .string("camera_height_m")
        .map(|v| v.parse().map_err(|_| format!("camera_height_m: {v}")))
        .transpose()?;
    let min_score: f64 = args.parsed_or("min_score", 0.5)?;
    let keep_head_cut = args.flag("keep_head_cut", true)?;
    let body_radius_m: f64 = args.parsed_or("body_radius_m", 0.15)?;
    let reid_forget_s: f64 = args.parsed_or("reid_forget_s", 60.0)?;
    let reid_gate_m: f64 = args.parsed_or("reid_gate_m", 0.4)?;
    let min_height_m: f64 = args.parsed_or("min_height_m", 1.0)?;
    let max_height_m: f64 = args.parsed_or("max_height_m", 2.3)?;
    let max_gap_ns = (args.parsed_or("max_pose_gap_ms", 60.0f64)? * 1e6) as i64;
    let pose_wait = Duration::from_secs_f64(args.parsed_or("pose_wait_ms", 300.0f64)? * 1e-3);
    let record = args.string("record");
    let map_frame = args.string_or("map_frame", "map");
    let domain_id = args.domain_id()?;
    let node_name = args
        .node_name
        .clone()
        .unwrap_or_else(|| args.string_or("node_name", "visloc_people"));
    let namespace = args.namespace.clone().unwrap_or_else(|| "/".into());
    let image_topic = args.topic("image");
    let pose_topic = args.topic("map_pose");
    let people_topic = args.topic("people");
    args.finish()?;

    let calibration = visloc_basalt::BasaltCalibration::from_json_str(
        &std::fs::read_to_string(&calibration_path)
            .map_err(|error| format!("{calibration_path}: {error}"))?,
    )
    .map_err(|error| format!("{calibration_path}: {error}"))?;
    let ground = match &map_dir {
        Some(dir) => {
            let saved = load_basalt_map(std::path::Path::new(dir))?;
            let ground = ground_from_map(&saved.map).ok_or("no floor found in the map's points")?;
            let heights = &ground.camera_heights;
            let mean = heights.iter().sum::<f64>() / heights.len().max(1) as f64;
            eprintln!(
                "visloc_people_node: floor from {dir}: the map's camera {mean:.2} m above it on average"
            );
            Some(ground)
        }
        None if camera_height_m.is_some() => None,
        None => return Err("map or camera_height_m is required (the floor)".into()),
    };
    let detector = YoloxOnnxDetector::load_from_path(
        &model,
        YoloxConfig {
            input_width: input_size,
            input_height: input_size,
            ..YoloxConfig::default()
        },
    )
    .map_err(|error| format!("{model}: {error}"))?;
    let mut people = PeoplePerception::new(
        detector,
        calibration,
        ground,
        PeopleConfig {
            min_score,
            keep_head_cut,
            camera_height_m,
            body_radius_m,
            reid_forget_s,
            reid_gate_m,
            min_height_m,
            max_height_m,
            ..PeopleConfig::default()
        },
    );
    let mut record = record
        .map(|path| {
            let mut file =
                std::fs::File::create(&path).map_err(|error| format!("{path}: {error}"))?;
            writeln!(
                file,
                "object_id,class_id,timestamp_ns,x,y,z,height,distance"
            )
            .map_err(|error| format!("{path}: {error}"))?;
            Ok::<_, String>(file)
        })
        .transpose()?;

    let poses: Arc<Mutex<BTreeMap<i64, SE3>>> = Arc::default();
    let latest_image: Arc<Mutex<Option<Image>>> = Arc::default();
    let dropped = Arc::new(Mutex::new(0u64));

    let mut ros = RosNode::new(domain_id, &namespace, &node_name)?;
    let image_sub = ros.subscription::<Image>(&image_topic, sensor_qos(5))?;
    let pose_sub = ros.subscription::<PoseWithCovarianceStamped>(&pose_topic, sensor_qos(100))?;
    let people_pub = ros.publisher::<PointCloud2>(&people_topic, output_qos(10))?;
    {
        let poses = Arc::clone(&poses);
        spawn_receiver(
            "pose-rx",
            pose_sub,
            move |msg: PoseWithCovarianceStamped| {
                let mut poses = poses.lock().unwrap_or_else(|e| e.into_inner());
                let stamp = msg.header.stamp.to_nanos();
                poses.insert(stamp, se3_from_ros(&msg.pose.pose));
                // Keep 5 s.
                while poses
                    .first_key_value()
                    .is_some_and(|(&t, _)| t < stamp - 5_000_000_000)
                {
                    poses.pop_first();
                }
            },
        )?;
    }
    {
        let latest = Arc::clone(&latest_image);
        let dropped = Arc::clone(&dropped);
        spawn_receiver("image-rx", image_sub, move |msg: Image| {
            let mut slot = latest.lock().unwrap_or_else(|e| e.into_inner());
            if slot.replace(msg).is_some() {
                *dropped.lock().unwrap_or_else(|e| e.into_inner()) += 1;
            }
        })?;
    }
    eprintln!(
        "visloc_people_node: domain {domain_id}, node {namespace}{node_name}; in: {image_topic} \
         {pose_topic}; out: {people_topic} ({map_frame})"
    );

    let (mut processed, mut placed_total, mut without_pose) = (0u64, 0u64, 0u64);
    let mut busy = Duration::ZERO;
    let mut last_status = Instant::now();
    // Detected images waiting for their map pose: (stamp, tracked, since).
    let mut pending: std::collections::VecDeque<(i64, Vec<TrackedObject>, Instant)> =
        std::collections::VecDeque::new();
    loop {
        // Place what waits for a pose, oldest first, once its pose has come
        // (the newest pose is at or after its time) or it has waited too long.
        while let Some((stamp, _, since)) = pending.front() {
            let stamp = *stamp;
            let (newest, pose) = {
                let poses = poses.lock().unwrap_or_else(|e| e.into_inner());
                let newest = poses.last_key_value().map(|(&t, _)| t);
                let before = poses.range(..=stamp).next_back();
                let after = poses.range(stamp..).next();
                let pose = [before, after]
                    .into_iter()
                    .flatten()
                    .min_by_key(|(&t, _)| (t - stamp).abs())
                    .filter(|(&t, _)| (t - stamp).abs() <= max_gap_ns)
                    .map(|(_, pose)| pose.clone());
                (newest, pose)
            };
            if newest.is_none_or(|t| t < stamp) && since.elapsed() < pose_wait {
                break;
            }
            let Some((_, tracked, _)) = pending.pop_front() else {
                break;
            };
            let Some(pose) = pose else {
                without_pose += 1;
                continue;
            };
            let placed = people.place(stamp, &tracked, &pose);
            placed_total += placed.len() as u64;
            if let Some(file) = record.as_mut() {
                for p in &placed {
                    let _ = writeln!(
                        file,
                        "{},0,{stamp},{:.4},{:.4},{:.4},{:.3},{:.3}",
                        p.id, p.foot.x, p.foot.y, p.foot.z, p.height, p.distance
                    );
                }
            }
            let header = Header {
                stamp: Time::from_nanos(stamp),
                frame_id: map_frame.clone(),
            };
            publish_logged(&people_pub, people_cloud(header, &placed), "people");
        }
        if last_status.elapsed() >= Duration::from_secs(10) {
            last_status = Instant::now();
            if let Some(file) = record.as_mut() {
                let _ = file.flush();
            }
            eprintln!(
                "visloc_people_node: {processed} images ({:.1} ms each, {} dropped, {without_pose} \
                 without a map pose), {placed_total} people placed",
                busy.as_secs_f64() * 1e3 / processed.max(1) as f64,
                *dropped.lock().unwrap_or_else(|e| e.into_inner()),
            );
        }
        let Some(msg) = latest_image
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        else {
            std::thread::sleep(Duration::from_millis(2));
            continue;
        };
        let start = Instant::now();
        let stamp = msg.header.stamp.to_nanos();
        let image = match rgb_from_msg(&msg) {
            Ok(image) => image,
            Err(error) => {
                eprintln!("visloc_people_node: {error}");
                continue;
            }
        };
        // Detect and track now; place when the map pose comes (the
        // localization takes its time, so it comes after the image).
        let tracked = people
            .detect_and_track(&image)
            .map_err(|error| format!("detector: {error}"))?;
        pending.push_back((stamp, tracked, Instant::now()));
        processed += 1;
        busy += start.elapsed();
    }
}
