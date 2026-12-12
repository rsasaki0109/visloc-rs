//! Coordinate reference systems for survey output: geographic latitude /
//! longitude and transverse Mercator grids (UTM, Japan's plane rectangular
//! systems, Canada's MTM, or any custom one), with their EPSG codes.
//!
//! The projection is Krüger's series to sixth order in the third flattening
//! (Karney 2011, "Transverse Mercator with an accuracy of a few
//! nanometers"): far below a millimetre anywhere within a few thousand
//! kilometres of the central meridian, so well beyond a UTM zone.
//!
//! No datum transformation is applied: WGS84 (as used by GNSS receivers),
//! GRS80-based JGD2000 / JGD2011, NAD83 and ETRS89 are treated as one
//! geocentric frame. Today they differ by up to about 1–2 m (plate motion
//! since their epochs), which is GNSS-fix level: fine for camera priors,
//! not for survey-grade results (use ground control points for those). The
//! two ellipsoids differ by 0.1 mm in the semi-minor axis, which is ignored
//! too (GRS80 is used for every system except WGS84 itself).
//!
//! Projected coordinates are always (easting, northing): GIS order, even
//! where the EPSG definition lists northing first (Japan's `X`, `Y`).

use std::fmt;

/// An ellipsoid of revolution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ellipsoid {
    /// Semi-major axis (metres).
    pub a: f64,
    /// Flattening.
    pub f: f64,
}

impl Ellipsoid {
    pub const WGS84: Self = Self {
        a: 6_378_137.0,
        f: 1.0 / 298.257_223_563,
    };
    pub const GRS80: Self = Self {
        a: 6_378_137.0,
        f: 1.0 / 298.257_222_101,
    };

    /// First eccentricity squared.
    pub fn e2(&self) -> f64 {
        self.f * (2.0 - self.f)
    }

    /// Geodetic (degrees, degrees, metres above the ellipsoid) to ECEF.
    pub fn geodetic_to_ecef(&self, lat_deg: f64, lon_deg: f64, h: f64) -> [f64; 3] {
        let e2 = self.e2();
        let (sl, cl) = lat_deg.to_radians().sin_cos();
        let (so, co) = lon_deg.to_radians().sin_cos();
        let n = self.a / (1.0 - e2 * sl * sl).sqrt();
        [
            (n + h) * cl * co,
            (n + h) * cl * so,
            (n * (1.0 - e2) + h) * sl,
        ]
    }

    /// ECEF to geodetic (degrees, degrees, metres above the ellipsoid).
    /// Iterates Bowring's formula to machine precision; valid for points
    /// above a few kilometres below the surface.
    pub fn ecef_to_geodetic(&self, xyz: [f64; 3]) -> [f64; 3] {
        let e2 = self.e2();
        let [x, y, z] = xyz;
        let p = x.hypot(y);
        let lon = y.atan2(x);
        let mut lat = z.atan2(p * (1.0 - e2));
        let mut h = 0.0;
        for _ in 0..8 {
            let (s, c) = lat.sin_cos();
            let n = self.a / (1.0 - e2 * s * s).sqrt();
            h = if c.abs() > 1e-12 {
                p / c - n
            } else {
                z.abs() - n * (1.0 - e2)
            };
            let next = z.atan2(p * (1.0 - e2 * n / (n + h)));
            if (next - lat).abs() < 1e-15 {
                lat = next;
                break;
            }
            lat = next;
        }
        [lat.to_degrees(), lon.to_degrees(), h]
    }
}

/// A transverse Mercator projection.
#[derive(Debug, Clone, PartialEq)]
pub struct TransverseMercator {
    pub ellipsoid: Ellipsoid,
    /// Latitude of origin (degrees).
    pub lat0_deg: f64,
    /// Central meridian (degrees).
    pub lon0_deg: f64,
    /// Scale on the central meridian.
    pub k0: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    // Derived constants.
    e: f64,
    /// Rectifying radius.
    big_a: f64,
    alpha: [f64; 6],
    beta: [f64; 6],
    /// Northing of the latitude of origin on the central meridian (unscaled).
    xi0: f64,
}

/// Grid convergence and point scale of a projected point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridFactors {
    /// Meridian convergence: the angle from grid north to true north,
    /// positive east of the central meridian in the northern hemisphere
    /// (PROJ's `meridian_convergence`).
    pub convergence_deg: f64,
    /// Ratio of grid distance to ellipsoidal distance.
    pub scale: f64,
}

impl TransverseMercator {
    pub fn new(
        ellipsoid: Ellipsoid,
        lat0_deg: f64,
        lon0_deg: f64,
        k0: f64,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        let f = ellipsoid.f;
        let n = f / (2.0 - f);
        let n2 = n * n;
        let n3 = n2 * n;
        let n4 = n3 * n;
        let n5 = n4 * n;
        let n6 = n5 * n;
        let big_a = ellipsoid.a / (1.0 + n) * (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0);
        let alpha = [
            n / 2.0 - 2.0 * n2 / 3.0 + 5.0 * n3 / 16.0 + 41.0 * n4 / 180.0 - 127.0 * n5 / 288.0
                + 7891.0 * n6 / 37800.0,
            13.0 * n2 / 48.0 - 3.0 * n3 / 5.0 + 557.0 * n4 / 1440.0 + 281.0 * n5 / 630.0
                - 1_983_433.0 * n6 / 1_935_360.0,
            61.0 * n3 / 240.0 - 103.0 * n4 / 140.0
                + 15061.0 * n5 / 26880.0
                + 167_603.0 * n6 / 181_440.0,
            49561.0 * n4 / 161_280.0 - 179.0 * n5 / 168.0 + 6_601_661.0 * n6 / 7_257_600.0,
            34729.0 * n5 / 80640.0 - 3_418_889.0 * n6 / 1_995_840.0,
            212_378_941.0 * n6 / 319_334_400.0,
        ];
        let beta = [
            n / 2.0 - 2.0 * n2 / 3.0 + 37.0 * n3 / 96.0 - n4 / 360.0 - 81.0 * n5 / 512.0
                + 96199.0 * n6 / 604_800.0,
            n2 / 48.0 + n3 / 15.0 - 437.0 * n4 / 1440.0 + 46.0 * n5 / 105.0
                - 1_118_711.0 * n6 / 3_870_720.0,
            17.0 * n3 / 480.0 - 37.0 * n4 / 840.0 - 209.0 * n5 / 4480.0 + 5569.0 * n6 / 90720.0,
            4397.0 * n4 / 161_280.0 - 11.0 * n5 / 504.0 - 830_251.0 * n6 / 7_257_600.0,
            4583.0 * n5 / 161_280.0 - 108_847.0 * n6 / 3_991_680.0,
            20_648_693.0 * n6 / 638_668_800.0,
        ];
        let mut tm = Self {
            ellipsoid,
            lat0_deg,
            lon0_deg,
            k0,
            false_easting,
            false_northing,
            e: ellipsoid.e2().sqrt(),
            big_a,
            alpha,
            beta,
            xi0: 0.0,
        };
        tm.xi0 = tm.xi_eta(lat0_deg.to_radians(), 0.0).0;
        tm
    }

    /// UTM zone `zone` (1–60), north or south hemisphere.
    pub fn utm(ellipsoid: Ellipsoid, zone: u8, north: bool) -> Self {
        let lon0 = -183.0 + 6.0 * f64::from(zone);
        Self::new(
            ellipsoid,
            0.0,
            lon0,
            0.9996,
            500_000.0,
            if north { 0.0 } else { 10_000_000.0 },
        )
    }

    /// Conformal latitude tangent from the geodetic one.
    fn tau_prime(&self, tau: f64) -> f64 {
        let e = self.e;
        let sigma = (e * (e * tau / tau.hypot(1.0)).atanh()).sinh();
        tau * sigma.hypot(1.0) - sigma * tau.hypot(1.0)
    }

    /// Gauss-Krüger `(ξ, η)` (unscaled, before the series) as `(ξ', η')` and
    /// after it, for a latitude and a longitude from the central meridian.
    fn primes(&self, lat: f64, dlon: f64) -> (f64, f64, f64) {
        let tau = lat.tan();
        let tp = if lat.abs() >= std::f64::consts::FRAC_PI_2 - 1e-15 {
            tau.signum() * f64::INFINITY
        } else {
            self.tau_prime(tau)
        };
        let (sl, cl) = dlon.sin_cos();
        let xip = tp.atan2(cl);
        let etap = (sl / tp.hypot(cl)).asinh();
        (xip, etap, tp)
    }

    fn xi_eta(&self, lat: f64, dlon: f64) -> (f64, f64) {
        let (xip, etap, _) = self.primes(lat, dlon);
        let mut xi = xip;
        let mut eta = etap;
        for (j, a) in self.alpha.iter().enumerate() {
            let k = 2.0 * (j as f64 + 1.0);
            xi += a * (k * xip).sin() * (k * etap).cosh();
            eta += a * (k * xip).cos() * (k * etap).sinh();
        }
        (xi, eta)
    }

    fn delta_lon(&self, lon_deg: f64) -> f64 {
        let mut d = lon_deg - self.lon0_deg;
        d -= 360.0 * (d / 360.0).round();
        d.to_radians()
    }

    /// Geodetic (degrees) to (easting, northing) in metres.
    pub fn forward(&self, lat_deg: f64, lon_deg: f64) -> [f64; 2] {
        let (xi, eta) = self.xi_eta(lat_deg.to_radians(), self.delta_lon(lon_deg));
        [
            self.false_easting + self.k0 * self.big_a * eta,
            self.false_northing + self.k0 * self.big_a * (xi - self.xi0),
        ]
    }

    /// (easting, northing) in metres to geodetic (degrees).
    pub fn inverse(&self, easting: f64, northing: f64) -> [f64; 2] {
        let scale = self.k0 * self.big_a;
        let xi = (northing - self.false_northing) / scale + self.xi0;
        let eta = (easting - self.false_easting) / scale;
        let mut xip = xi;
        let mut etap = eta;
        for (j, b) in self.beta.iter().enumerate() {
            let k = 2.0 * (j as f64 + 1.0);
            xip -= b * (k * xi).sin() * (k * eta).cosh();
            etap -= b * (k * xi).cos() * (k * eta).sinh();
        }
        let s = etap.sinh();
        let c = xip.cos();
        let taup = xip.sin() / s.hypot(c);
        let dlon = s.atan2(c);
        // Newton for τ from τ' (Karney eq. 19–21).
        let e2 = self.e * self.e;
        let mut tau = taup;
        for _ in 0..10 {
            let tp = self.tau_prime(tau);
            let dtau = (taup - tp) * (1.0 + (1.0 - e2) * tau * tau)
                / ((1.0 - e2) * tp.hypot(1.0) * tau.hypot(1.0));
            tau += dtau;
            if dtau.abs() < 1e-15 * tau.abs().max(1.0) {
                break;
            }
        }
        let mut lon = self.lon0_deg + dlon.to_degrees();
        lon -= 360.0 * ((lon + 180.0) / 360.0).floor();
        [tau.atan().to_degrees(), lon]
    }

    /// Grid convergence and point scale at a geodetic point.
    pub fn factors(&self, lat_deg: f64, lon_deg: f64) -> GridFactors {
        let lat = lat_deg.to_radians();
        let dlon = self.delta_lon(lon_deg);
        let (xip, etap, tp) = self.primes(lat, dlon);
        let mut p = 1.0;
        let mut q = 0.0;
        for (j, a) in self.alpha.iter().enumerate() {
            let k = 2.0 * (j as f64 + 1.0);
            p += k * a * (k * xip).cos() * (k * etap).cosh();
            q += k * a * (k * xip).sin() * (k * etap).sinh();
        }
        let gamma = (xip.tan() * etap.tanh()).atan() + q.atan2(p);
        let tau = lat.tan();
        let e2 = self.e * self.e;
        let sl = lat.sin();
        let k = (1.0 - e2 * sl * sl).sqrt() * tau.hypot(1.0) / tp.hypot(dlon.cos())
            * (self.big_a / self.ellipsoid.a)
            * p.hypot(q);
        GridFactors {
            convergence_deg: gamma.to_degrees(),
            scale: self.k0 * k,
        }
    }
}

/// Origins (latitude, longitude in degrees) of Japan's plane rectangular
/// coordinate systems I–XIX (国土交通省告示第九号, 2002).
pub const JAPAN_PLANE_ORIGINS: [(f64, f64); 19] = [
    (33.0, 129.5),
    (33.0, 131.0),
    (36.0, 132.0 + 10.0 / 60.0),
    (33.0, 133.5),
    (36.0, 134.0 + 20.0 / 60.0),
    (36.0, 136.0),
    (36.0, 137.0 + 10.0 / 60.0),
    (36.0, 138.5),
    (36.0, 139.0 + 50.0 / 60.0),
    (40.0, 140.0 + 50.0 / 60.0),
    (44.0, 140.25),
    (44.0, 142.25),
    (44.0, 144.25),
    (26.0, 142.0),
    (26.0, 127.5),
    (26.0, 124.0),
    (26.0, 131.0),
    (20.0, 136.0),
    (26.0, 154.0),
];

/// Central meridians (degrees east) of Canada's NAD83 MTM zones 1–10.
pub const MTM_CENTRAL_MERIDIANS: [f64; 10] = [
    -53.0, -56.0, -58.5, -61.5, -64.5, -67.5, -70.5, -73.5, -76.5, -79.5,
];

/// How a CRS places a point horizontally.
#[derive(Debug, Clone, PartialEq)]
pub enum Projection {
    /// Latitude and longitude in degrees.
    Geographic,
    TransverseMercator(TransverseMercator),
}

/// A horizontal coordinate reference system.
#[derive(Debug, Clone, PartialEq)]
pub struct Crs {
    /// EPSG code, when the system is a registered one.
    pub epsg: Option<u32>,
    pub name: String,
    pub projection: Projection,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CrsError {
    #[error("EPSG:{0} is not a supported CRS (see visloc_io::crs::Crs::from_epsg)")]
    UnsupportedEpsg(u32),
    #[error("cannot read CRS {0:?}: {1}")]
    Parse(String, String),
}

fn roman(n: u32) -> &'static str {
    const R: [&str; 19] = [
        "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV",
        "XV", "XVI", "XVII", "XVIII", "XIX",
    ];
    R[(n - 1) as usize]
}

impl Crs {
    fn tm(epsg: Option<u32>, name: String, tm: TransverseMercator) -> Self {
        Self {
            epsg,
            name,
            projection: Projection::TransverseMercator(tm),
        }
    }

    /// Supported EPSG codes:
    ///
    /// - geographic: 4326 (WGS 84), 4269 (NAD83), 4258 (ETRS89), 4612 (JGD2000),
    ///   6668 (JGD2011), 4617 (NAD83(CSRS));
    /// - WGS 84 / UTM: 32601–32660 (north), 32701–32760 (south);
    /// - ETRS89 / UTM 28N–38N: 25828–25838; NAD83 / UTM 1N–23N: 26901–26923;
    /// - JGD2011 / UTM 51N–55N: 6688–6692; JGD2000 / UTM 51N–55N: 3097–3101;
    /// - Japan plane rectangular I–XIX: JGD2011 6669–6687, JGD2000 2443–2461;
    /// - NAD83 / MTM zones 1–10: 32181–32190.
    pub fn from_epsg(code: u32) -> Result<Self, CrsError> {
        let geo = |name: &str| Self {
            epsg: Some(code),
            name: name.to_string(),
            projection: Projection::Geographic,
        };
        let crs = match code {
            4326 => geo("WGS 84"),
            4269 => geo("NAD83"),
            4258 => geo("ETRS89"),
            4612 => geo("JGD2000"),
            6668 => geo("JGD2011"),
            4617 => geo("NAD83(CSRS)"),
            32601..=32660 => {
                let z = (code - 32600) as u8;
                Self::tm(
                    Some(code),
                    format!("WGS 84 / UTM zone {z}N"),
                    TransverseMercator::utm(Ellipsoid::WGS84, z, true),
                )
            }
            32701..=32760 => {
                let z = (code - 32700) as u8;
                Self::tm(
                    Some(code),
                    format!("WGS 84 / UTM zone {z}S"),
                    TransverseMercator::utm(Ellipsoid::WGS84, z, false),
                )
            }
            25828..=25838 => {
                let z = (code - 25800) as u8;
                Self::tm(
                    Some(code),
                    format!("ETRS89 / UTM zone {z}N"),
                    TransverseMercator::utm(Ellipsoid::GRS80, z, true),
                )
            }
            26901..=26923 => {
                let z = (code - 26900) as u8;
                Self::tm(
                    Some(code),
                    format!("NAD83 / UTM zone {z}N"),
                    TransverseMercator::utm(Ellipsoid::GRS80, z, true),
                )
            }
            6688..=6692 => {
                let z = (code - 6688 + 51) as u8;
                Self::tm(
                    Some(code),
                    format!("JGD2011 / UTM zone {z}N"),
                    TransverseMercator::utm(Ellipsoid::GRS80, z, true),
                )
            }
            3097..=3101 => {
                let z = (code - 3097 + 51) as u8;
                Self::tm(
                    Some(code),
                    format!("JGD2000 / UTM zone {z}N"),
                    TransverseMercator::utm(Ellipsoid::GRS80, z, true),
                )
            }
            6669..=6687 | 2443..=2461 => {
                let (datum, base) = if code >= 6669 {
                    ("JGD2011", 6669)
                } else {
                    ("JGD2000", 2443)
                };
                let n = code - base + 1;
                let (lat0, lon0) = JAPAN_PLANE_ORIGINS[(n - 1) as usize];
                Self::tm(
                    Some(code),
                    format!("{datum} / Japan Plane Rectangular CS {}", roman(n)),
                    TransverseMercator::new(Ellipsoid::GRS80, lat0, lon0, 0.9999, 0.0, 0.0),
                )
            }
            32181..=32190 => {
                let z = code - 32180;
                Self::tm(Some(code), format!("NAD83 / MTM zone {z}"), Self::mtm(z))
            }
            _ => return Err(CrsError::UnsupportedEpsg(code)),
        };
        Ok(crs)
    }

    fn mtm(zone: u32) -> TransverseMercator {
        TransverseMercator::new(
            Ellipsoid::GRS80,
            0.0,
            MTM_CENTRAL_MERIDIANS[(zone - 1) as usize],
            0.9999,
            304_800.0,
            0.0,
        )
    }

    /// Reads `EPSG:6677`, a bare `6677`, `utm:54n` / `utm:19s` (WGS 84),
    /// `jgd2011:9` (plane rectangular IX), `mtm:7` (NAD83), or
    /// `tmerc:LAT0,LON0,K0,FALSE_E,FALSE_N` (GRS80).
    pub fn parse(text: &str) -> Result<Self, CrsError> {
        let err = |m: &str| CrsError::Parse(text.to_string(), m.to_string());
        let t = text.trim();
        let lower = t.to_ascii_lowercase();
        let (scheme, rest) = lower.split_once(':').unwrap_or(("epsg", lower.as_str()));
        match scheme {
            "epsg" => {
                let code = rest
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| err("bad EPSG code"))?;
                Self::from_epsg(code)
            }
            "utm" => {
                let rest = rest.trim();
                let (zone, hemi) = rest.split_at(rest.len().saturating_sub(1));
                let zone: u32 = zone.parse().map_err(|_| err("expected utm:<zone><n|s>"))?;
                if !(1..=60).contains(&zone) {
                    return Err(err("UTM zone must be 1–60"));
                }
                match hemi {
                    "n" => Self::from_epsg(32600 + zone),
                    "s" => Self::from_epsg(32700 + zone),
                    _ => Err(err("expected utm:<zone><n|s>")),
                }
            }
            "jgd2011" | "jprcs" => {
                let n: u32 = rest
                    .trim()
                    .parse()
                    .map_err(|_| err("expected jgd2011:<1-19>"))?;
                if !(1..=19).contains(&n) {
                    return Err(err("plane rectangular system must be 1–19"));
                }
                Self::from_epsg(6668 + n)
            }
            "mtm" => {
                let z: u32 = rest
                    .trim()
                    .parse()
                    .map_err(|_| err("expected mtm:<1-10>"))?;
                if !(1..=10).contains(&z) {
                    return Err(err("MTM zone must be 1–10"));
                }
                Self::from_epsg(32180 + z)
            }
            "tmerc" => {
                let v: Vec<f64> = rest
                    .split(',')
                    .map(|s| s.trim().parse::<f64>())
                    .collect::<Result<_, _>>()
                    .map_err(|_| err("expected tmerc:LAT0,LON0,K0,FALSE_E,FALSE_N"))?;
                if v.len() != 5 {
                    return Err(err("expected tmerc:LAT0,LON0,K0,FALSE_E,FALSE_N"));
                }
                Ok(Self::tm(
                    None,
                    format!("Transverse Mercator ({t})"),
                    TransverseMercator::new(Ellipsoid::GRS80, v[0], v[1], v[2], v[3], v[4]),
                ))
            }
            _ => Err(err("unknown scheme (expected epsg|utm|jgd2011|mtm|tmerc)")),
        }
    }

    /// A string [`Self::parse`] reads back to this CRS: `EPSG:<code>`, or the
    /// `tmerc:` form for a custom projection.
    pub fn spec(&self) -> String {
        match (self.epsg, &self.projection) {
            (Some(code), _) => format!("EPSG:{code}"),
            (None, Projection::TransverseMercator(tm)) => format!(
                "tmerc:{},{},{},{},{}",
                tm.lat0_deg, tm.lon0_deg, tm.k0, tm.false_easting, tm.false_northing
            ),
            (None, Projection::Geographic) => "EPSG:4326".to_string(),
        }
    }

    pub fn is_geographic(&self) -> bool {
        matches!(self.projection, Projection::Geographic)
    }

    /// Geodetic (degrees) to this CRS's horizontal coordinates: easting,
    /// northing for a projection; latitude, longitude for a geographic CRS.
    pub fn from_geodetic(&self, lat_deg: f64, lon_deg: f64) -> [f64; 2] {
        match &self.projection {
            Projection::Geographic => [lat_deg, lon_deg],
            Projection::TransverseMercator(tm) => tm.forward(lat_deg, lon_deg),
        }
    }

    /// This CRS's horizontal coordinates to geodetic (latitude, longitude).
    pub fn to_geodetic(&self, xy: [f64; 2]) -> [f64; 2] {
        match &self.projection {
            Projection::Geographic => xy,
            Projection::TransverseMercator(tm) => tm.inverse(xy[0], xy[1]),
        }
    }

    /// The ellipsoid heights refer to.
    pub fn ellipsoid(&self) -> Ellipsoid {
        match &self.projection {
            Projection::TransverseMercator(tm) => tm.ellipsoid,
            Projection::Geographic if self.epsg == Some(4326) => Ellipsoid::WGS84,
            Projection::Geographic => Ellipsoid::GRS80,
        }
    }
}

impl fmt::Display for Crs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.epsg {
            Some(code) => write!(f, "EPSG:{code} ({})", self.name),
            None => write!(f, "{}", self.name),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference values from PROJ 9.8 (pyproj 3.8).
    #[test]
    fn matches_proj_reference_points() {
        let cases: &[(u32, f64, f64, f64, f64)] = &[
            (32654, 35.6812, 139.7671, 388433.374621, 3949290.013536),
            (32719, -33.45, -70.66, 345713.154251, 6297592.028376),
            (6677, 35.6812, 139.7671, -5995.185166, -35367.230133),
            (6669, 33.59, 130.4, 83536.631324, 65793.192328),
            (6680, 43.0621, 141.3544, -72947.413727, -103803.875180),
            (6687, 24.29, 153.98, -2030.246180, -189406.337742),
            (2451, 35.0, 140.5, 60853.167664, -110735.605406),
            (32187, 45.4, -71.89, 195979.159963, 5029835.679521),
            (32181, 47.56, -52.71, 326622.538266, 5269019.543476),
            (26918, 40.7128, -74.006, 583959.372325, 4507350.998128),
            (25832, 48.1351, 11.582, 692095.145202, 5334540.635960),
            (6690, 35.0, 141.9, 1130159.730831, 3894869.414085),
            (32631, 0.5, 5.9, 822823.962553, 55336.377566),
        ];
        for &(code, lat, lon, e, n) in cases {
            let crs = Crs::from_epsg(code).unwrap();
            let [x, y] = crs.from_geodetic(lat, lon);
            assert!(
                (x - e).abs() < 1e-4 && (y - n).abs() < 1e-4,
                "{code}: {x} {y}"
            );
        }
    }

    #[test]
    fn grid_factors_match_proj() {
        for &(code, lat, lon, gamma, k) in &[
            (
                6677,
                35.6812,
                139.7671,
                -0.03863224030301927,
                0.9999004427759498,
            ),
            (32654, 43.0, 144.9, 2.662015840404084, 1.0008434548835472),
            (32187, 45.4, -71.89, -0.9898128933813125, 1.0000455539043152),
        ] {
            let Projection::TransverseMercator(tm) = Crs::from_epsg(code).unwrap().projection
            else {
                unreachable!()
            };
            let f = tm.factors(lat, lon);
            assert!((f.convergence_deg - gamma).abs() < 1e-9, "{code}: {f:?}");
            assert!((f.scale - k).abs() < 1e-10, "{code}: {f:?}");
        }
    }

    #[test]
    fn round_trips_far_from_the_central_meridian() {
        let tm = TransverseMercator::utm(Ellipsoid::WGS84, 54, true);
        for &(lat, lon) in &[(35.0, 141.0), (-40.0, 135.5), (70.0, 150.0), (1.0, 138.0)] {
            let [e, n] = tm.forward(lat, lon);
            let [la, lo] = tm.inverse(e, n);
            assert!((la - lat).abs() < 1e-11 && (lo - lon).abs() < 1e-11);
        }
    }

    #[test]
    fn plane_origin_maps_to_zero() {
        let crs = Crs::parse("jgd2011:9").unwrap();
        assert_eq!(crs.epsg, Some(6677));
        let [e, n] = crs.from_geodetic(36.0, 139.0 + 50.0 / 60.0);
        assert!(e.abs() < 1e-9 && n.abs() < 1e-9);
    }

    #[test]
    fn ecef_round_trip() {
        let ell = Ellipsoid::GRS80;
        for &(lat, lon, h) in &[
            (35.68, 139.76, 40.0),
            (-89.9, 10.0, -20.0),
            (0.0, -170.0, 8000.0),
        ] {
            let g = ell.ecef_to_geodetic(ell.geodetic_to_ecef(lat, lon, h));
            assert!((g[0] - lat).abs() < 1e-11 && (g[1] - lon).abs() < 1e-11);
            assert!((g[2] - h).abs() < 1e-6);
        }
    }

    #[test]
    fn parses_the_short_forms() {
        assert_eq!(Crs::parse("EPSG:32654").unwrap().epsg, Some(32654));
        assert_eq!(Crs::parse("utm:19s").unwrap().epsg, Some(32719));
        assert_eq!(Crs::parse("mtm:7").unwrap().epsg, Some(32187));
        assert_eq!(Crs::parse("6668").unwrap().epsg, Some(6668));
        let custom = Crs::parse("tmerc:0,9,0.9996,500000,0").unwrap();
        assert!(custom.epsg.is_none());
        assert_eq!(Crs::parse(&custom.spec()).unwrap(), custom);
        assert!(Crs::parse("EPSG:3857").is_err());
        assert!(Crs::parse("utm:61n").is_err());
    }
}
