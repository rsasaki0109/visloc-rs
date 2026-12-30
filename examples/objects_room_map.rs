//! A walk through a room -> what stands where, and how many of each.
//!
//! Runs [`RoomMapper`] over a recording as the page in `bindings/room-web`
//! does live: poses and feature tracks for every frame, named boxes
//! (`scripts/room_map/detect_things.py`) for some, `--delay` frames late.
//!
//! ```text
//! cargo run --release --example objects_room_map -- \
//!     --poses poses.csv --tracks tracks.csv --boxes boxes.csv \
//!     --things bindings/room-web/web/things.json \
//!     --camera 535.4,539.2,320.1,247.6 --size 640,480 --out room.json \
//!     [--every 15] [--delay 15]
//! ```
//!
//! CSVs have a header. Poses: `frame,x,y,z,qw,qx,qy,qz` (camera to world, z
//! up, metres); tracks: `frame,track,x,y`; boxes:
//! `frame,class,score,x_min,y_min,x_max,y_max` with classes numbered as in
//! `things.json`.

use std::collections::HashMap;
use std::time::Instant;

use nalgebra::{Isometry3, Quaternion, Translation3, UnitQuaternion};
use serde_json::{json, Value};
use visloc_rs::objects::{BBox, RoomMapParams, RoomMapper, ThingBox, ThingClass};

type Error = Box<dyn std::error::Error>;

/// Rows of a CSV with a header, by their first number.
fn table(path: &str) -> Result<HashMap<u64, Vec<Vec<f64>>>, Error> {
    let mut rows: HashMap<u64, Vec<Vec<f64>>> = HashMap::new();
    for line in std::fs::read_to_string(path)?.lines().skip(1) {
        let v: Vec<f64> = line
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|e| format!("{path}: {line}: {e}"))?;
        rows.entry(v[0] as u64).or_default().push(v[1..].to_vec());
    }
    Ok(rows)
}

/// The groups of a class, as bits; `names` numbers them.
fn bits(class: &Value, key: &str, names: &mut Vec<String>) -> u32 {
    let groups = class[key].as_array().into_iter().flatten();
    groups.filter_map(Value::as_str).fold(0, |all, name| {
        let at = names.iter().position(|n| n == name).unwrap_or_else(|| {
            names.push(name.to_string());
            names.len() - 1
        });
        all | 1 << at
    })
}

fn main() -> Result<(), Error> {
    let mut options: HashMap<String, String> = HashMap::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let v = args.next().ok_or(format!("{a} needs a value"))?;
        options.insert(a, v);
    }
    let get = |name: &str| options.get(name).ok_or(format!("{name} is required"));
    let numbers = |name: &str| -> Result<Vec<f64>, Error> {
        Ok(get(name)?
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()?)
    };
    let step = |name: &str| options.get(name).map_or(Ok(15), |v| v.parse::<u64>());
    let (every, delay) = (step("--every")?.max(1), step("--delay")?);
    let [fx, fy, cx, cy] = numbers("--camera")?[..] else {
        return Err("--camera fx,fy,cx,cy".into());
    };
    let [width, height] = numbers("--size")?[..] else {
        return Err("--size width,height".into());
    };
    let named: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(get("--things")?)?)?;
    let mut names = Vec::new();
    let classes = named
        .iter()
        .map(|c| ThingClass {
            furniture: c["furniture"] == true,
            alike: bits(c, "alike", &mut names),
            stacked: bits(c, "stacked", &mut names),
            extent: c["size"][0].as_f64().zip(c["size"][1].as_f64()),
        })
        .collect();
    let (poses, mut tracks) = (table(get("--poses")?)?, table(get("--tracks")?)?);
    let boxes: HashMap<u64, Vec<ThingBox>> = table(get("--boxes")?)?
        .into_iter()
        .map(|(frame, rows)| {
            let boxes = rows.iter().map(|r| ThingBox {
                class: r[0] as usize,
                score: r[1],
                bbox: BBox::new(r[2], r[3], r[4], r[5]),
            });
            (frame, boxes.collect())
        })
        .collect();

    let params = RoomMapParams::default();
    let mut mapper = RoomMapper::new((fx, fy), (cx, cy), (width, height), classes, params);
    let last = poses.keys().max().copied().unwrap_or(0);
    let (mut looked, mut times) = (Vec::new(), Vec::new());
    for frame in 0..=last + delay {
        if let Some(p) = poses.get(&frame).map(|rows| &rows[0]) {
            let pose = Isometry3::from_parts(
                Translation3::new(p[0], p[1], p[2]),
                UnitQuaternion::from_quaternion(Quaternion::new(p[3], p[4], p[5], p[6])),
            );
            let seen = tracks.remove(&frame).unwrap_or_default();
            let seen = seen.iter().map(|t| (t[0] as u64, t[1], t[2])).collect();
            mapper.add_frame(frame, pose, seen);
        }
        let Some(back) = frame.checked_sub(delay).filter(|f| f.is_multiple_of(every)) else {
            continue;
        };
        let started = Instant::now();
        if mapper.add_detection(back, boxes.get(&back).map_or(&[][..], |b| b)) {
            looked.push(back);
            times.push(started.elapsed().as_secs_f64() * 1e3);
        }
    }
    let things: Vec<Value> = mapper
        .things()
        .iter()
        .map(|t| {
            let (view, index) = t.best_view;
            let b = boxes[&looked[view]][index].bbox;
            json!({
                "class": named[t.class]["key"],
                "position": [t.position.x, t.position.y, t.position.z],
                "size": [t.size.0, t.size.1],
                "views": t.views,
                "frame": looked[view],
                "box": [b.x_min, b.y_min, b.x_max, b.y_max],
            })
        })
        .collect();
    let mut counts: Vec<(&str, usize)> = Vec::new();
    for key in things.iter().filter_map(|t| t["class"].as_str()) {
        match counts.iter_mut().find(|c| c.0 == key) {
            Some(c) => c.1 += 1,
            None => counts.push((key, 1)),
        }
    }
    println!("{} things: {counts:?}", things.len());
    println!(
        "{} detections, {:.1} ms a map, {:.1} at most",
        times.len(),
        times.iter().sum::<f64>() / times.len().max(1) as f64,
        times.iter().fold(0.0f64, |a, &b| a.max(b)),
    );
    std::fs::write(get("--out")?, serde_json::to_string_pretty(&things)?)?;
    Ok(())
}
