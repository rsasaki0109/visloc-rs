//! A map of landmarks (trees, poles) from the candidates a verifier
//! accepted (`obstacles_offline --verifier ... --map`).
//!
//! Each track that the verifier accepted often enough becomes one landmark
//! at the median of its accepted positions. A tree seen in two tracks (the
//! tracker lost it and found it again) would then be two landmarks, so
//! tracks closer than [`LandmarkMapParams::merge_radius`] are merged,
//! weighted by their sightings, the best-seen first.

/// One accepted candidate: its track and where it stood.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sighting {
    /// The candidate's track.
    pub track: u64,
    /// Position in the world (m).
    pub position: [f64; 3],
    /// The trunk's width at breast height (m), when one was found.
    pub trunk_width: Option<f64>,
}

/// Settings of [`landmark_map`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LandmarkMapParams {
    /// Accepted sightings a track needs to become a landmark (3).
    pub min_sightings: usize,
    /// Tracks closer than this on the ground are one landmark (1 m).
    pub merge_radius: f64,
}

impl Default for LandmarkMapParams {
    fn default() -> Self {
        Self {
            min_sightings: 3,
            merge_radius: 1.0,
        }
    }
}

/// One landmark of the map.
#[derive(Debug, Clone, PartialEq)]
pub struct MapLandmark {
    /// Position in the world (m): per track, the median of its sightings
    /// on each axis; over merged tracks, their mean weighted by sightings.
    pub position: [f64; 3],
    /// Accepted sightings, over all its tracks.
    pub sightings: usize,
    /// The tracks merged into it, best-seen first.
    pub tracks: Vec<u64>,
    /// The median trunk width over the sightings that have one.
    pub trunk_width: Option<f64>,
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    Some(if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    })
}

/// The map of the accepted `sightings` (any order).
pub fn landmark_map(sightings: &[Sighting], params: &LandmarkMapParams) -> Vec<MapLandmark> {
    let mut by_track: std::collections::BTreeMap<u64, Vec<&Sighting>> = Default::default();
    for s in sightings {
        by_track.entry(s.track).or_default().push(s);
    }
    // One candidate landmark per track seen often enough.
    let mut tracks: Vec<(u64, usize, [f64; 3], Vec<f64>)> = by_track
        .into_iter()
        .filter(|(_, v)| v.len() >= params.min_sightings.max(1))
        .map(|(track, v)| {
            let axis = |k: usize| {
                median(&mut v.iter().map(|s| s.position[k]).collect::<Vec<_>>()).unwrap_or(0.0)
            };
            let widths = v.iter().filter_map(|s| s.trunk_width).collect();
            (track, v.len(), [axis(0), axis(1), axis(2)], widths)
        })
        .collect();
    // The best-seen first; ties by track for a repeatable map.
    tracks.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut map: Vec<(MapLandmark, Vec<f64>)> = Vec::new();
    for (track, n, p, widths) in tracks {
        let near = map
            .iter_mut()
            .map(|(l, w)| {
                let d = (l.position[0] - p[0]).hypot(l.position[1] - p[1]);
                (d, l, w)
            })
            .filter(|(d, _, _)| *d <= params.merge_radius)
            .min_by(|a, b| a.0.total_cmp(&b.0));
        match near {
            Some((_, l, w)) => {
                let total = (l.sightings + n) as f64;
                for (old, new) in l.position.iter_mut().zip(p) {
                    *old = (*old * l.sightings as f64 + new * n as f64) / total;
                }
                l.sightings += n;
                l.tracks.push(track);
                w.extend(widths);
            }
            None => map.push((
                MapLandmark {
                    position: p,
                    sightings: n,
                    tracks: vec![track],
                    trunk_width: None,
                },
                widths,
            )),
        }
    }
    map.into_iter()
        .map(|(mut l, mut w)| {
            l.trunk_width = median(&mut w);
            l
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(track: u64, x: f64, y: f64) -> Sighting {
        Sighting {
            track,
            position: [x, y, 0.0],
            trunk_width: None,
        }
    }

    #[test]
    fn a_track_seen_often_enough_is_a_landmark_at_its_median() {
        let s = [
            at(1, 0.0, 0.0),
            at(1, 0.2, 0.1),
            at(1, 9.0, 9.0), // an outlier the median ignores
            at(2, 5.0, 5.0),
            at(2, 5.0, 5.0),
        ];
        let map = landmark_map(&s, &LandmarkMapParams::default());
        assert_eq!(map.len(), 1);
        assert_eq!(map[0].position, [0.2, 0.1, 0.0]);
        assert_eq!((map[0].sightings, map[0].tracks.clone()), (3, vec![1]));
        let all = landmark_map(
            &s,
            &LandmarkMapParams {
                min_sightings: 2,
                ..LandmarkMapParams::default()
            },
        );
        assert_eq!(all.len(), 2);
    }

    #[test]
    fn near_tracks_merge_weighted_by_their_sightings() {
        let mut s: Vec<Sighting> = (0..3).map(|_| at(7, 0.0, 0.0)).collect();
        s.extend((0..6).map(|_| at(4, 0.9, 0.0)));
        s.extend((0..3).map(|_| at(9, 3.0, 0.0)));
        s[0].trunk_width = Some(0.3);
        s[4].trunk_width = Some(0.5);
        let map = landmark_map(&s, &LandmarkMapParams::default());
        assert_eq!(map.len(), 2);
        // Track 4 (six sightings) first, track 7 joins it.
        assert_eq!(map[0].tracks, [4, 7]);
        assert!((map[0].position[0] - 0.6).abs() < 1e-12);
        assert_eq!(map[0].sightings, 9);
        assert_eq!(map[0].trunk_width, Some(0.4));
        assert_eq!(map[1].tracks, [9]);
        assert_eq!(map[1].trunk_width, None);
    }
}
