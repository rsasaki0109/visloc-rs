//! The photos' GPS fixes in the reconstruction: which photos to match, and
//! camera-centre priors for the mapper. (Placing the result on the map is
//! `visloc_mvs::georef`'s, in `rasters`.)

use nalgebra::{Point3, Vector3};
use visloc_io::gps_prior::spatial_pairs;
use visloc_io::kitti_raw_gnss::LocalEnuFrame;
use visloc_mvs::Fix;
use visloc_slam::incremental_sfm::{ImagePositionPrior, SfmPositionPriors};

use crate::candidate_pairs;

/// A photo's GPS fix from its EXIF, if it has one with an altitude.
pub fn exif_fix(bytes: &[u8]) -> Option<Fix> {
    let fix = visloc_io::gps_prior::exif_gps(bytes)?;
    Some(Fix {
        lat: fix.lat_deg,
        lon: fix.lon_deg,
        alt: fix.alt_m?,
    })
}

/// The fixes in metres east-north-up around their mean. `None` when fewer
/// than 3 photos have one, or they spread too little against a receiver's
/// noise to say more than the photos do.
fn local_positions(fixes: &[Option<Fix>]) -> Option<Vec<Option<Point3<f64>>>> {
    let first = fixes.iter().flatten().next()?;
    // Around the first fix, so longitudes average across the antimeridian.
    let frame = LocalEnuFrame::new(first.lat, first.lon, first.alt);
    let enu: Vec<Option<Vector3<f64>>> = fixes
        .iter()
        .map(|f| f.map(|f| frame.geodetic_to_enu(f.lat, f.lon, f.alt)))
        .collect();
    let known: Vec<Vector3<f64>> = enu.iter().flatten().copied().collect();
    let n = known.len() as f64;
    let mean = known.iter().sum::<Vector3<f64>>() / n;
    let variance = known
        .iter()
        .map(|p| (p - mean).xy().norm_squared())
        .sum::<f64>()
        / n;
    (known.len() >= 3 && variance.sqrt() >= visloc_mvs::georef::MIN_SPREAD)
        .then(|| enu.iter().map(|p| p.map(|p| (p - mean).into())).collect())
}

/// The standard deviations taken for a fix, east, north and up in metres.
/// They matter little unless the model is weak (docs/gps_prior_sfm.md,
/// "Choosing σ").
const FIX_STD: [f64; 3] = [1.0, 1.0, 2.0];

/// The mapper's camera-centre priors from the photos' fixes, if they say
/// enough ([`local_positions`]).
pub fn position_priors(fixes: &[Option<Fix>]) -> Option<SfmPositionPriors> {
    let priors = local_positions(fixes)?
        .into_iter()
        .map(|p| {
            p.map(|position| ImagePositionPrior {
                position,
                std_dev: FIX_STD.into(),
            })
        })
        .collect();
    Some(SfmPositionPriors::new(priors))
}

/// The nearest photos each is matched with, from their fixes.
const GPS_NEIGHBOURS: usize = 16;

/// The pairs to match among `n` photos: [`candidate_pairs`], and when that
/// is not all of them, each photo's [`GPS_NEIGHBOURS`] nearest by its fix,
/// which finds the neighbouring strips of a flight.
pub fn photo_pairs(
    n: usize,
    fixes: &[Option<Fix>],
    window: usize,
    exhaustive_max: usize,
) -> Vec<(usize, usize)> {
    let mut pairs = candidate_pairs(n, window, exhaustive_max);
    if n > exhaustive_max {
        if let Some(positions) = local_positions(&fixes[..fixes.len().min(n)]) {
            pairs.extend(spatial_pairs(
                &positions,
                GPS_NEIGHBOURS,
                f64::INFINITY,
                true,
            ));
            pairs.sort_unstable();
            pairs.dedup();
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two strips of 20 photos, 30 m apart, flown there and back.
    fn strips(step: f64) -> Vec<Option<Fix>> {
        (0..40)
            .map(|k| {
                let along = if k < 20 { k } else { 39 - k };
                Some(Fix {
                    lat: 41.3 + step * f64::from(along) / 111_000.0,
                    lon: -83.6 + if k < 20 { 0.0 } else { step / 83_000.0 },
                    alt: 120.0,
                })
            })
            .collect()
    }

    #[test]
    fn gps_pairs_join_neighbouring_strips() {
        let fixes = strips(30.0);
        // Photo 2 is beside photo 37, far from it in time.
        assert!(!candidate_pairs(40, 4, 30).contains(&(2, 37)));
        let pairs = photo_pairs(40, &fixes, 4, 30);
        assert!(pairs.contains(&(2, 37)));
        assert!(pairs.contains(&(0, 4)));
        assert!(pairs.windows(2).all(|w| w[0] < w[1]));
        // Few photos are matched exhaustively, and without fixes in order.
        assert_eq!(photo_pairs(40, &fixes, 4, 40), candidate_pairs(40, 4, 40));
        assert_eq!(photo_pairs(40, &[], 4, 30), candidate_pairs(40, 4, 30));
    }

    #[test]
    fn priors_need_enough_spread_fixes() {
        let mut fixes = strips(30.0);
        fixes[7] = None;
        let priors = position_priors(&fixes).unwrap();
        assert_eq!(priors.num_priors(), 39);
        let at = |k: usize| priors.priors[k].unwrap().position;
        assert!(((at(1) - at(0)).norm() - 30.0).abs() < 0.2);
        assert!((at(2) - at(37)).norm() < 31.0);
        assert!(position_priors(&strips(0.1)).is_none());
        assert!(position_priors(&fixes[..2]).is_none());
        assert!(position_priors(&[]).is_none());
    }
}
