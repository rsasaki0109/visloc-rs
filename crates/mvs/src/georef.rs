//! Georeferencing from the photos' GNSS fixes: WGS84 to UTM, and the
//! similarity from an SfM model onto the fixes, as a [`GroundFrame`] whose
//! rasters are in metres on the UTM grid.
//!
//! The accuracy is the fixes' own: a consumer drone's or phone's are
//! metres off, mostly by a common shift (scale and north are then better
//! than the position), and EXIF altitudes can be off by tens of metres.
//! The fit moves, turns and scales the model; it does not bend it.

use nalgebra::{Matrix3, Rotation3, Unit, Vector3};

use crate::raster::{Crs, GroundFrame};
use crate::workspace::View;

/// A photo's WGS84 fix: degrees, degrees, metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fix {
    pub lat: f64,
    pub lon: f64,
    pub alt: f64,
}

/// The UTM zone (1 to 60) of a longitude, without the exceptions around
/// Norway and Svalbard.
pub fn utm_zone(lon: f64) -> u32 {
    ((lon + 180.0) / 6.0).floor().rem_euclid(60.0) as u32 + 1
}

/// `(easting, northing)` in metres of a WGS84 position in UTM `zone`
/// (Krueger's series to the third order in the flattening: well under a
/// millimetre in the zone); `south` adds the false northing.
pub fn utm(lat: f64, lon: f64, zone: u32, south: bool) -> (f64, f64) {
    const A: f64 = 6_378_137.0;
    const F: f64 = 1.0 / 298.257_223_563;
    let n = F / (2.0 - F);
    let radius = A / (1.0 + n) * (1.0 + n * n / 4.0 + n.powi(4) / 64.0);
    let alpha = [
        n / 2.0 - 2.0 / 3.0 * n * n + 5.0 / 16.0 * n.powi(3),
        13.0 / 48.0 * n * n - 3.0 / 5.0 * n.powi(3),
        61.0 / 240.0 * n.powi(3),
    ];
    let lat = lat.to_radians();
    let central = f64::from(zone) * 6.0 - 183.0;
    // Within half a turn, for zones next to the antimeridian.
    let dlon = ((lon - central + 180.0).rem_euclid(360.0) - 180.0).to_radians();
    let e = 2.0 * n.sqrt() / (1.0 + n);
    let t = (lat.sin().atanh() - e * (e * lat.sin()).atanh()).sinh();
    let xi = t.atan2(dlon.cos());
    let eta = (dlon.sin() / t.hypot(dlon.cos())).asinh();
    let (mut x, mut y) = (eta, xi);
    for (j, a) in alpha.iter().enumerate() {
        let k = 2.0 * (j as f64 + 1.0);
        x += a * (k * xi).cos() * (k * eta).sinh();
        y += a * (k * xi).sin() * (k * eta).cosh();
    }
    let k0 = 0.9996 * radius;
    (
        500_000.0 + k0 * x,
        k0 * y + if south { 10_000_000.0 } else { 0.0 },
    )
}

/// How [`georeference`] fitted the model.
#[derive(Debug, Clone)]
pub struct Georeference {
    /// The UTM grid as the model's ground frame (`scale` metres per model
    /// unit).
    pub frame: GroundFrame,
    /// Fixes the fit uses, and those left out as outliers.
    pub used: usize,
    pub rejected: usize,
    /// Root mean square distances (horizontal, vertical) in metres of the
    /// used camera centres from their fixes.
    pub rms: (f64, f64),
    /// Whether up across the fixes' main direction comes from the photos
    /// ([`GroundFrame::from_views`]), because the fixes are too close to
    /// one line to give it.
    pub up_from_photos: bool,
}

/// The least horizontal spread (standard deviation, metres) of the fixes
/// that gives scale and north: a few times a consumer receiver's noise.
pub const MIN_SPREAD: f64 = 5.0;
/// The least spread across their main direction that gives up as well.
const MIN_CROSS_SPREAD: f64 = 10.0;

/// Fits the model to the fixes of its views (`fixes[v]` is `views[v]`'s,
/// `None` without one), leaving out those over 5 m and 3 times the median
/// distance off. Errors say why there is no fit.
pub fn georeference(views: &[View], fixes: &[Option<Fix>]) -> Result<Georeference, String> {
    let known: Vec<(Vector3<f64>, Fix)> = views
        .iter()
        .zip(fixes)
        .filter_map(|(v, f)| Some((v.center(), (*f)?)))
        .collect();
    if known.len() < 3 {
        return Err(format!(
            "{} of {} photos have a GPS fix with an altitude (3 needed)",
            known.len(),
            views.len()
        ));
    }
    let zone = utm_zone(known[0].1.lon);
    let south = known[0].1.lat < 0.0;
    let grid: Vec<Vector3<f64>> = known
        .iter()
        .map(|(_, f)| {
            let (e, n) = utm(f.lat, f.lon, zone, south);
            Vector3::new(e, n, f.alt)
        })
        .collect();
    // Whole metres near the fixes, so the frame's own numbers stay small.
    let origin = mean(&grid).map(f64::round);
    let mut pairs: Vec<(Vector3<f64>, Vector3<f64>)> = known
        .iter()
        .zip(&grid)
        .map(|((c, _), g)| (*c, g - origin))
        .collect();
    let guess = GroundFrame::from_views(views).ok_or("the photos suggest no up direction")?;
    let all = pairs.len();
    loop {
        let (along, across) = spread(&pairs);
        if pairs.len() < 3 || along < MIN_SPREAD {
            return Err(format!(
                "the GPS fixes spread only {along:.1} m, too little against their noise"
            ));
        }
        let up_from_photos = across < MIN_CROSS_SPREAD;
        let fit = if up_from_photos {
            fit_level(&pairs, &guess)
        } else {
            fit_full(&pairs)
        };
        let mut frame = fit.ok_or("the camera centres do not spread")?;
        let offs: Vec<Vector3<f64>> = pairs.iter().map(|(c, g)| frame.to_ground(c) - g).collect();
        let mut sorted: Vec<f64> = offs.iter().map(|d| d.norm()).collect();
        sorted.sort_by(f64::total_cmp);
        let limit = (3.0 * sorted[sorted.len() / 2]).max(5.0);
        // The worst one at a time: it bends the fit of the others.
        let worst = (0..offs.len())
            .max_by(|&a, &b| offs[a].norm().total_cmp(&offs[b].norm()))
            .expect("at least three pairs");
        if offs[worst].norm() > limit && 2 * (pairs.len() - 1) >= all {
            pairs.remove(worst);
            continue;
        }
        let n = pairs.len() as f64;
        let horizontal = offs.iter().map(|d| d.xy().norm_squared()).sum::<f64>() / n;
        let vertical = offs.iter().map(|d| d.z * d.z).sum::<f64>() / n;
        if horizontal.sqrt() > 0.5 * along {
            return Err(format!(
                "the GPS fixes do not follow the cameras ({:.1} m RMS over a {along:.1} m spread)",
                horizontal.sqrt()
            ));
        }
        frame.crs = Some(Crs {
            epsg: if south { 32_700 } else { 32_600 } + zone,
            east: origin.x,
            north: origin.y,
            up: origin.z,
        });
        return Ok(Georeference {
            frame,
            used: pairs.len(),
            rejected: all - pairs.len(),
            rms: (horizontal.sqrt(), vertical.sqrt()),
            up_from_photos,
        });
    }
}

fn mean(v: &[Vector3<f64>]) -> Vector3<f64> {
    v.iter().sum::<Vector3<f64>>() / v.len().max(1) as f64
}

/// Horizontal standard deviations of the fixes along and across their main
/// direction.
fn spread(pairs: &[(Vector3<f64>, Vector3<f64>)]) -> (f64, f64) {
    let grid: Vec<Vector3<f64>> = pairs.iter().map(|p| p.1).collect();
    let m = mean(&grid);
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for g in &grid {
        let d = g - m;
        xx += d.x * d.x;
        xy += d.x * d.y;
        yy += d.y * d.y;
    }
    let n = grid.len().max(1) as f64;
    let half = (xx + yy) / 2.0;
    let root = ((xx - yy) / 2.0).hypot(xy);
    (
        ((half + root) / n).sqrt(),
        ((half - root).max(0.0) / n).sqrt(),
    )
}

/// The frame whose ground coordinates are `scale * rotation * p + shift`.
fn frame(scale: f64, rotation: &Matrix3<f64>, shift: Vector3<f64>) -> GroundFrame {
    GroundFrame {
        origin: -(rotation.transpose() * shift) / scale,
        east: rotation.row(0).transpose(),
        north: rotation.row(1).transpose(),
        up: rotation.row(2).transpose(),
        scale,
        crs: None,
    }
}

/// Umeyama's least-squares similarity from the centres onto the fixes.
fn fit_full(pairs: &[(Vector3<f64>, Vector3<f64>)]) -> Option<GroundFrame> {
    let (src, dst): (Vec<_>, Vec<_>) = pairs.iter().copied().unzip();
    let (ms, md) = (mean(&src), mean(&dst));
    let mut covariance = Matrix3::zeros();
    let mut variance = 0.0;
    for (s, d) in pairs {
        covariance += (d - md) * (s - ms).transpose();
        variance += (s - ms).norm_squared();
    }
    let svd = covariance.svd(true, true);
    let (u, vt) = (svd.u?, svd.v_t?);
    let mut sign = Vector3::new(1.0, 1.0, 1.0);
    if (u * vt).determinant() < 0.0 {
        sign.z = -1.0;
    }
    let rotation = u * Matrix3::from_diagonal(&sign) * vt;
    let scale = svd.singular_values.dot(&sign) / variance;
    (scale.is_finite() && scale > 0.0)
        .then(|| frame(scale, &rotation, md - scale * (rotation * ms)))
}

/// The similarity from fixes close to one line: scale, heading and shift,
/// the slope along the line (which the altitudes give), and across it, where
/// nothing else says, `guess`'s up.
fn fit_level(pairs: &[(Vector3<f64>, Vector3<f64>)], guess: &GroundFrame) -> Option<GroundFrame> {
    let basis = Matrix3::from_rows(&[
        guess.east.transpose(),
        guess.north.transpose(),
        guess.up.transpose(),
    ]);
    let (src, dst): (Vec<_>, Vec<_>) = pairs.iter().map(|(c, g)| (basis * c, *g)).unzip();
    let (ms, md) = (mean(&src), mean(&dst));
    let (mut dot, mut cross, mut variance) = (0.0, 0.0, 0.0);
    for (s, d) in src.iter().zip(&dst) {
        let (s, d) = (s - ms, d - md);
        dot += s.x * d.x + s.y * d.y;
        cross += s.x * d.y - s.y * d.x;
        variance += s.x * s.x + s.y * s.y;
    }
    let length = dot.hypot(cross);
    let scale = length / variance;
    if !(scale.is_finite() && scale > 0.0) {
        return None;
    }
    let (c, s) = (dot / length, cross / length);
    let turn = Matrix3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0);
    // The line's direction on the grid, and how much the altitudes climb
    // along it beyond the levelled centres.
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for d in &dst {
        let d = d - md;
        xx += d.x * d.x;
        xy += d.x * d.y;
        yy += d.y * d.y;
    }
    let angle = (2.0 * xy).atan2(xx - yy) / 2.0;
    let line = Vector3::new(angle.cos(), angle.sin(), 0.0);
    let (mut climb, mut length2) = (0.0, 0.0);
    for (s, d) in src.iter().zip(&dst) {
        let g = scale * (turn * (s - ms));
        let along = g.dot(&line);
        climb += along * ((d - md).z - g.z);
        length2 += along * along;
    }
    let axis = Unit::new_normalize(line.cross(&Vector3::z()));
    let pitch = Rotation3::from_axis_angle(&axis, (climb / length2).atan());
    let turn = pitch.matrix() * turn;
    let shift = md - scale * (turn * ms);
    Some(frame(scale, &(turn * basis), shift))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utm_matches_proj() {
        // pyproj, EPSG:4326 to the zone's.
        for (lat, lon, epsg, e, n) in UTM_REFERENCE {
            let zone = utm_zone(lon);
            assert_eq!(if lat < 0.0 { 32_700 } else { 32_600 } + zone, epsg);
            let (x, y) = utm(lat, lon, zone, lat < 0.0);
            assert!((x - e).hypot(y - n) < 1e-3, "{lat} {lon}: {x} {y}");
        }
    }

    const UTM_REFERENCE: [(f64, f64, u32, f64, f64); 4] = [
        (41.304, -83.652, 32_617, 277980.3157, 4575897.6383),
        (35.681236, 139.767125, 32_654, 388435.6871, 3949293.9781),
        (-33.8568, 151.2153, 32_756, 334900.5697, 6252288.7529),
        (-0.5, 179.99, 32_760, 832851.6622, 9944659.1205),
    ];

    /// Nadir cameras over a site at `sites` (metres east, north), 60 m up,
    /// in a model turned, shifted and at 0.05 units per metre; their fixes
    /// around `lat`, `lon`, `noise` metres off.
    fn flight(sites: &[(f64, f64)], noise: f64) -> (Vec<View>, Vec<Option<Fix>>, Matrix3<f64>) {
        let turn = Rotation3::from_euler_angles(0.4, -0.7, 2.1).into_inner();
        let down = Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
        let (lat, lon) = (41.3, -83.6);
        let (e0, n0) = utm(lat, lon, 17, false);
        // Metres per degree, by differences on the grid itself.
        let h = 1e-5;
        let (e1, n1) = utm(lat + h, lon, 17, false);
        let (e2, n2) = utm(lat, lon + h, 17, false);
        let j = nalgebra::Matrix2::new(e1 - e0, e2 - e0, n1 - n0, n2 - n0) / h;
        let inverse = j.try_inverse().unwrap();
        let mut views = Vec::new();
        let mut fixes = Vec::new();
        for (k, &(e, n)) in sites.iter().enumerate() {
            let centre = turn * Vector3::new(e, n, 60.0) * 0.05 + Vector3::new(3.0, -1.0, 2.0);
            let rotation = down * turn.transpose();
            views.push(View {
                name: String::new(),
                width: 1,
                height: 1,
                fx: 1.0,
                fy: 1.0,
                cx: 0.5,
                cy: 0.5,
                rotation,
                translation: -(rotation * centre),
                gray: Vec::new(),
                rgb: vec![[0; 3]],
                depth_range: (0.1, 10.0),
                median_depth: 3.0,
                sources: Vec::new(),
            });
            let off = |p: f64| noise * (k as f64 * p).sin();
            let d = inverse * nalgebra::Vector2::new(e + off(1.7), n + off(2.9));
            fixes.push(Some(Fix {
                lat: lat + d.x,
                lon: lon + d.y,
                alt: 260.0 + off(4.1),
            }));
        }
        (views, fixes, turn)
    }

    fn grid() -> Vec<(f64, f64)> {
        (0..12)
            .map(|k| (40.0 * f64::from(k % 4), 50.0 * f64::from(k / 4)))
            .collect()
    }

    #[test]
    fn a_grid_of_fixes_gives_scale_north_and_up() {
        let (views, mut fixes, turn) = flight(&grid(), 0.0);
        // One fix 300 m off, one missing.
        fixes[5].as_mut().unwrap().lat += 300.0 / 111_000.0;
        fixes[9] = None;
        let g = georeference(&views, &fixes).unwrap();
        assert_eq!((g.used, g.rejected, g.up_from_photos), (10, 1, false));
        assert!(g.rms.0 < 0.02 && g.rms.1 < 0.02, "{:?}", g.rms);
        assert!((g.frame.scale - 20.0).abs() < 0.01, "{}", g.frame.scale);
        assert!((g.frame.up - turn * Vector3::z()).norm() < 1e-3);
        assert!((g.frame.north - turn * Vector3::y()).norm() < 1e-3);
        // The site's own origin, 60 m below the cameras: 200 m up.
        let crs = g.frame.crs.clone().unwrap();
        assert_eq!(crs.epsg, 32_617);
        let p = g.frame.to_ground(&Vector3::new(3.0, -1.0, 2.0));
        let (e, n) = utm(41.3, -83.6, 17, false);
        assert!((crs.east + p.x - e).abs() < 0.05);
        assert!((crs.north + p.y - n).abs() < 0.05);
        assert!((crs.up + p.z - 200.0).abs() < 0.05);
        let q = Vector3::new(1.0, 2.0, 3.0);
        assert!((g.frame.to_model(&g.frame.to_ground(&q)) - q).norm() < 1e-9);
    }

    #[test]
    fn a_single_strip_takes_up_from_the_photos() {
        let strip: Vec<(f64, f64)> = (0..8).map(|k| (3.0, 30.0 * f64::from(k))).collect();
        // Metre noise on one line would tip a full fit over.
        let (views, fixes, turn) = flight(&strip, 1.0);
        let g = georeference(&views, &fixes).unwrap();
        assert!(g.up_from_photos);
        assert!((g.frame.up - turn * Vector3::z()).norm() < 0.02);
        assert!((g.frame.north - turn * Vector3::y()).norm() < 0.02);
        assert!((g.frame.scale - 20.0).abs() < 0.4, "{}", g.frame.scale);
        // Every camera pitched 5 degrees along the strip: the altitudes
        // still level it that way.
        let (mut views, fixes, turn) = flight(&strip, 0.0);
        let pitch = Rotation3::from_axis_angle(&Vector3::x_axis(), 5f64.to_radians());
        for v in &mut views {
            let centre = v.center();
            v.rotation = pitch.matrix() * v.rotation;
            v.translation = -(v.rotation * centre);
        }
        let g = georeference(&views, &fixes).unwrap();
        assert!(g.up_from_photos);
        assert!((g.frame.up - turn * Vector3::z()).norm() < 1e-3);
        assert!(g.rms.1 < 0.02, "{:?}", g.rms);
    }

    #[test]
    fn too_few_or_too_close_fixes_give_no_fit() {
        let (views, mut fixes, _) = flight(&grid(), 0.0);
        for f in &mut fixes[2..] {
            *f = None;
        }
        assert!(georeference(&views, &fixes)
            .unwrap_err()
            .contains("2 of 12"));
        let near: Vec<(f64, f64)> = grid().iter().map(|p| (p.0 / 50.0, p.1 / 50.0)).collect();
        let (views, fixes, _) = flight(&near, 1.0);
        assert!(georeference(&views, &fixes).is_err());
    }
}
