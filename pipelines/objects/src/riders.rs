//! People riding bicycles and motorcycles.
//!
//! A detector trained on COCO boxes the rider ("person") and the bicycle
//! separately, while a cyclist is one object: the rider's box stops at the
//! saddle and the bicycle's at the wheels, where it meets the ground.
//! [`find_riders`] pairs a person's track with a two-wheeler's track when,
//! in most of the frames they share, the vehicle's box sits under the
//! person's: they overlap across, and the vehicle reaches lower. Their union
//! is then the cyclist's box.

use std::collections::HashMap;

use crate::BBox;

/// COCO class ids.
const PERSON: u32 = 0;
const BICYCLE: u32 = 1;
const MOTORCYCLE: u32 = 3;

/// One 2D detection of a track.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackBox {
    pub timestamp_ns: i64,
    pub object_id: u64,
    pub class_id: u32,
    pub bbox: BBox,
}

/// Whether `vehicle` sits under `person`: across, they overlap by at least
/// half the narrower box; down, the vehicle starts in the lower part of the
/// person (a rider's legs reach the pedals) and reaches about as low or
/// lower (the wheels).
fn rides(person: &BBox, vehicle: &BBox) -> bool {
    let overlap = person.x_max.min(vehicle.x_max) - person.x_min.max(vehicle.x_min);
    let narrower = (person.x_max - person.x_min).min(vehicle.x_max - vehicle.x_min);
    let height = person.y_max - person.y_min;
    overlap >= 0.5 * narrower
        && vehicle.y_min > person.y_min + 0.2 * height
        && vehicle.y_min < person.y_max
        && vehicle.y_max > person.y_max - 0.05 * height
}

/// Pairs `(person track, vehicle track)` of riders: in at least `min_share`
/// of the shorter track's frames, and in at least three, the vehicle's box
/// sits under the person's. (A detector finds a bicycle under its rider less
/// often than the rider.) Each track is in one pair at most, the pair with the
/// most such frames first.
pub fn find_riders(boxes: &[TrackBox], min_share: f64) -> Vec<(u64, u64)> {
    let mut by_time: HashMap<i64, Vec<&TrackBox>> = HashMap::new();
    let mut frames: HashMap<u64, usize> = HashMap::new();
    for b in boxes {
        by_time.entry(b.timestamp_ns).or_default().push(b);
        *frames.entry(b.object_id).or_default() += 1;
    }
    let mut together: HashMap<(u64, u64), usize> = HashMap::new();
    for frame in by_time.values() {
        for p in frame.iter().filter(|b| b.class_id == PERSON) {
            for v in frame
                .iter()
                .filter(|b| b.class_id == BICYCLE || b.class_id == MOTORCYCLE)
            {
                if rides(&p.bbox, &v.bbox) {
                    *together.entry((p.object_id, v.object_id)).or_default() += 1;
                }
            }
        }
    }
    let mut pairs: Vec<((u64, u64), usize)> = together
        .into_iter()
        .filter(|((p, v), n)| *n >= 3 && *n as f64 >= min_share * frames[p].min(frames[v]) as f64)
        .collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let (mut used_p, mut used_v) = (Vec::new(), Vec::new());
    let mut out = Vec::new();
    for ((p, v), _) in pairs {
        if !used_p.contains(&p) && !used_v.contains(&v) {
            used_p.push(p);
            used_v.push(v);
            out.push((p, v));
        }
    }
    out.sort_unstable();
    out
}

/// Replace each rider pair by one track: the person's ID, the vehicle's
/// class, and in each frame the union of their boxes (the vehicle's alone
/// where the person was not detected, the person's alone where the vehicle
/// was not). The vehicle's own track is removed.
pub fn merge_riders(boxes: &[TrackBox], riders: &[(u64, u64)]) -> Vec<TrackBox> {
    let rider_of: HashMap<u64, u64> = riders.iter().map(|&(p, v)| (v, p)).collect();
    let class_of: HashMap<u64, u32> = boxes
        .iter()
        .filter(|b| rider_of.contains_key(&b.object_id))
        .map(|b| (rider_of[&b.object_id], b.class_id))
        .collect();
    let mut merged: HashMap<(u64, i64), TrackBox> = HashMap::new();
    let mut out = Vec::new();
    for b in boxes {
        let person = rider_of
            .get(&b.object_id)
            .copied()
            .or_else(|| class_of.contains_key(&b.object_id).then_some(b.object_id));
        let Some(person) = person else {
            out.push(*b);
            continue;
        };
        merged
            .entry((person, b.timestamp_ns))
            .and_modify(|m| {
                m.bbox = BBox::new(
                    m.bbox.x_min.min(b.bbox.x_min),
                    m.bbox.y_min.min(b.bbox.y_min),
                    m.bbox.x_max.max(b.bbox.x_max),
                    m.bbox.y_max.max(b.bbox.y_max),
                );
            })
            .or_insert(TrackBox {
                object_id: person,
                class_id: class_of[&person],
                ..*b
            });
    }
    let mut merged: Vec<TrackBox> = merged.into_values().collect();
    merged.sort_by_key(|b| (b.timestamp_ns, b.object_id));
    out.extend(merged);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tb(t: i64, id: u64, class: u32, b: [f64; 4]) -> TrackBox {
        TrackBox {
            timestamp_ns: t,
            object_id: id,
            class_id: class,
            bbox: BBox::new(b[0], b[1], b[2], b[3]),
        }
    }

    /// A cyclist (person 1 on bicycle 2), a pedestrian (3) walking past a
    /// parked bicycle (4) beside it, over five frames.
    fn scene() -> Vec<TrackBox> {
        let mut v = Vec::new();
        for t in 0..5 {
            let x = 100.0 + 10.0 * t as f64;
            v.push(tb(t, 1, PERSON, [x, 50.0, x + 30.0, 130.0]));
            v.push(tb(t, 2, BICYCLE, [x - 15.0, 100.0, x + 45.0, 160.0]));
            v.push(tb(t, 3, PERSON, [400.0, 40.0, 430.0, 160.0]));
            v.push(tb(t, 4, BICYCLE, [440.0, 110.0, 500.0, 165.0]));
        }
        v
    }

    #[test]
    fn pairs_the_rider_not_the_passer_by() {
        assert_eq!(find_riders(&scene(), 0.5), vec![(1, 2)]);
    }

    #[test]
    fn merges_a_rider_into_one_cyclist_box() {
        let boxes = scene();
        let merged = merge_riders(&boxes, &find_riders(&boxes, 0.5));
        assert!(merged.iter().all(|b| b.object_id != 2));
        let cyclist: Vec<&TrackBox> = merged.iter().filter(|b| b.object_id == 1).collect();
        assert_eq!(cyclist.len(), 5);
        let first = cyclist.iter().find(|b| b.timestamp_ns == 0).unwrap();
        assert_eq!(first.class_id, BICYCLE);
        assert_eq!(first.bbox, BBox::new(85.0, 50.0, 145.0, 160.0));
        assert_eq!(merged.len(), 15);
    }
}
