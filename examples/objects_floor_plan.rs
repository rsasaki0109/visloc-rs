//! A home's floor plan from a phone's walk: rooms, sizes and doors.
//!
//! ```text
//! cargo run --release --example objects_floor_plan -- \
//!     --poses traj.csv --tracks tracks.csv --camera fx,fy,cx,cy,width \
//!     --depth depth.bin [--delay 10] [--out plan.svg]
//! ```
//!
//! The poses and tracks are those of `replay` (bindings/wasm); `depth.bin` is
//! written by `scripts/floor_plan/estimate_depth.py`. docs/floor_plan.md has
//! the whole recipe.

use std::collections::{BTreeMap, VecDeque};
use std::error::Error;
use std::fmt::Write as _;
use std::time::Instant;

use nalgebra::{Isometry3, Quaternion, Translation3, UnitQuaternion};
use visloc_objects::{FloorPlan, FloorPlanner};

/// Disparity by frame.
type Maps = BTreeMap<u64, Vec<f32>>;

/// The maps' width, and the maps.
fn read_depth(path: &str) -> Result<(usize, Maps), Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    let word = |at: usize| -> Option<usize> {
        let b = bytes.get(at..at + 4)?;
        Some(u32::from_le_bytes(b.try_into().ok()?) as usize)
    };
    let short = || format!("{path} is not a depth file or is cut short");
    if !bytes.starts_with(b"DEPTH1\0\0") {
        return Err(short().into());
    }
    let (Some(width), Some(height), Some(count)) = (word(8), word(12), word(16)) else {
        return Err(short().into());
    };
    let size = 2 * width * height;
    let mut maps = BTreeMap::new();
    for i in 0..count {
        let at = 20 + i * (4 + size);
        let frame = word(at).ok_or_else(short)?;
        let map = bytes.get(at + 4..at + 4 + size).ok_or_else(short)?;
        let values = map
            .chunks_exact(2)
            .map(|b| f32::from(u16::from_le_bytes([b[0], b[1]])) / 65535.0)
            .collect();
        maps.insert(frame as u64, values);
    }
    Ok((width, maps))
}

fn svg(plan: &FloorPlan) -> String {
    let corners = || plan.rooms.iter().flat_map(|r| &r.outline);
    let low = |axis: usize| corners().map(|p| p[axis]).fold(f64::INFINITY, f64::min) - 0.4;
    let high = |axis: usize| corners().map(|p| p[axis]).fold(f64::NEG_INFINITY, f64::max) + 0.4;
    let (x0, y1) = (low(0), high(1));
    let at = |x: f64, y: f64| format!("{:.1},{:.1}", 100.0 * (x - x0), 100.0 * (y1 - y));
    let mut out = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {:.0} {:.0}\" font-family=\"sans-serif\" font-size=\"26\" text-anchor=\"middle\">\n<!-- turned by {:.4} rad; the left and top edges are at {x0:.3},{y1:.3} m -->\n",
        100.0 * (high(0) - x0),
        100.0 * (y1 - low(1)),
        plan.yaw
    );
    for r in &plan.rooms {
        let points: Vec<_> = r.outline.iter().map(|p| at(p.x, p.y)).collect();
        let _ = writeln!(
            out,
            "<polygon points=\"{}\" fill=\"#f7f3ea\" stroke=\"#222\" stroke-width=\"9\"/>",
            points.join(" ")
        );
    }
    for d in &plan.doors {
        let _ = writeln!(
            out,
            "<polyline points=\"{} {}\" stroke=\"#f7f3ea\" stroke-width=\"11\"/>",
            at(d.from.x, d.from.y),
            at(d.to.x, d.to.y)
        );
    }
    for r in &plan.rooms {
        let n = r.outline.len() as f64;
        let (x, y) = r
            .outline
            .iter()
            .fold((0.0, 0.0), |s, p| (s.0 + p.x / n, s.1 + p.y / n));
        let place = at(x, y);
        let (x, y) = place.split_once(',').unwrap_or_default();
        let _ = writeln!(out, "<text x=\"{x}\" y=\"{y}\">{:.1} m²</text>", r.area);
    }
    out + "</svg>\n"
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str| {
        let at = args.iter().position(|a| a == name)?;
        args.get(at + 1).cloned()
    };
    let needed = |name: &str| option(name).ok_or(format!("{name} is needed"));
    let camera = needed("--camera")?
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<f64>, _>>()?;
    let [fx, fy, cx, cy, picture_width] = camera[..] else {
        return Err("--camera takes fx,fy,cx,cy,width".into());
    };
    let delay: usize = option("--delay").map_or(Ok(10), |d| d.parse())?;
    let (width, depths) = read_depth(&needed("--depth")?)?;

    let mut seen: BTreeMap<u64, Vec<(u64, f64, f64)>> = BTreeMap::new();
    for line in std::fs::read_to_string(needed("--tracks")?)?
        .lines()
        .skip(1)
    {
        let f: Vec<&str> = line.split(',').collect();
        let [frame, _t, id, x, y] = f[..] else {
            return Err(format!("bad track row: {line}").into());
        };
        let track = (id.parse()?, x.parse()?, y.parse()?);
        seen.entry(frame.parse()?).or_default().push(track);
    }
    let text = std::fs::read_to_string(needed("--poses")?)?;
    let mut rows = text.lines();
    let header: Vec<&str> = rows.next().unwrap_or_default().split(',').collect();
    let column = |name: &str| {
        let found = header.iter().position(|h| *h == name);
        found.ok_or(format!("the poses have no column {name}"))
    };
    let status = column("status")?;
    let columns = ["qw", "qx", "qy", "qz", "x", "y", "z"]
        .iter()
        .map(|n| column(n))
        .collect::<Result<Vec<_>, _>>()?;

    let mut planner = FloorPlanner::new((fx, fy), (cx, cy));
    let mut waiting = VecDeque::new();
    let mut times = Vec::new();
    for (i, row) in rows.enumerate() {
        let f: Vec<&str> = row.split(',').collect();
        if matches!(f[status], "wait" | "init" | "coast") || f[status].starts_with("reset") {
            continue; // no pose yet, or none that the camera had a part in
        }
        let v = columns
            .iter()
            .map(|&c| f[c].parse())
            .collect::<Result<Vec<f64>, _>>()?;
        let pose = Isometry3::from_parts(
            Translation3::new(v[4], v[5], v[6]),
            UnitQuaternion::from_quaternion(Quaternion::new(v[0], v[1], v[2], v[3])),
        );
        let id = i as u64;
        planner.add_frame(id, pose, seen.remove(&id).unwrap_or_default());
        if depths.contains_key(&id) {
            waiting.push_back(id);
        }
        while waiting.front().is_some_and(|k| *k + delay as u64 <= id) {
            if let Some(map) = waiting.pop_front().and_then(|k| Some((k, depths.get(&k)?))) {
                let started = Instant::now();
                planner.add_depth(map.0, picture_width, width, map.1);
                times.push(started.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
    let report = |when: &str, plan: &FloorPlan| {
        println!(
            "{when}: {} rooms, {} doors",
            plan.rooms.len(),
            plan.doors.len()
        );
        if let (Some(floor), Some(ceiling)) = (plan.floor, plan.ceiling) {
            println!("  ceiling {:.2} m above the floor", ceiling - floor);
        }
        for r in &plan.rooms {
            let extent = |axis: usize| {
                let v = r.outline.iter().map(|p| p[axis]);
                v.clone().fold(f64::MIN, f64::max) - v.fold(f64::MAX, f64::min)
            };
            println!(
                "  {:.2} m2, {:.2} x {:.2} m, {} corners",
                r.area,
                extent(0),
                extent(1),
                r.outline.len()
            );
        }
        for d in &plan.doors {
            println!("  door {:.2} m wide", (d.to - d.from).norm());
        }
    };
    report("live", planner.plan());
    let started = Instant::now();
    planner.refine(3);
    let refined = started.elapsed().as_secs_f64() * 1e3;
    report("refined", planner.plan());
    let started = Instant::now();
    println!(
        "agreement {:.2} of slightly other settings, {:.1} s",
        planner.agreement(3),
        started.elapsed().as_secs_f64()
    );
    times.sort_by(f64::total_cmp);
    println!(
        "{} of {} disparity maps fitted; update median {:.0} ms, longest {:.0} ms; refining {refined:.0} ms",
        planner.fitted(),
        times.len(),
        times.get(times.len() / 2).copied().unwrap_or_default(),
        times.last().copied().unwrap_or_default()
    );
    if let Some(path) = option("--out") {
        std::fs::write(path, svg(planner.plan()))?;
    }
    Ok(())
}
