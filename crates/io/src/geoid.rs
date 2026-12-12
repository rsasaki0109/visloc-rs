//! Geoid models: the height of the geoid above the ellipsoid (the
//! undulation `N`), so that an orthometric height ("above sea level",
//! as surveyors and most drones' EXIF report it) is `H = h − N` for an
//! ellipsoidal height `h`.
//!
//! [`GeoidGrid::read`] loads a regular latitude/longitude grid in one of
//! three formats, chosen by the file's first bytes:
//!
//! - **PROJ GeoTIFF** (`*.tif`, as on <https://cdn.proj.org>: e.g.
//!   `us_nga_egm96_15.tif` (EGM96), `jp_gsi_gsigeo2011.tif` (Japan's
//!   GSIGEO2011), `ca_nrc_CGG2013an83.tif`): float32 or 16/32-bit integer
//!   samples with scale and offset, uncompressed or deflate, stripped or
//!   tiled, with the horizontal or floating-point predictor. Only the first
//!   image (the main grid) is read.
//! - **ISG** (`*.isg`, International Service for the Geoid formats 1.0 and
//!   2.0, as GSI distributes its newer geoid models), decimal degrees or
//!   DMS headers, grid-line or cell registration.
//! - **GSI ASCII** (`gsigeo2011_ver2_*.asc`): a one-line header
//!   `LAT0 LON0 DLAT DLON NLAT NLON KIND VERSION`, rows from south to
//!   north, `999.0000` for no data.
//!
//! Interpolation is bilinear between the grid nodes, as PROJ's
//! `vgridshift`: no-data nodes drop out and the remaining weights are
//! renormalised, so a point is undefined only when all four are no-data.
//! Global grids wrap in longitude.

use std::io::Read;
use std::path::Path;

/// A geoid undulation grid with nodes on a regular latitude/longitude
/// lattice.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoidGrid {
    /// Latitude of the northernmost row of nodes (degrees).
    pub north_deg: f64,
    /// Longitude of the westernmost column of nodes (degrees).
    pub west_deg: f64,
    /// Node spacing (degrees).
    pub dlat_deg: f64,
    pub dlon_deg: f64,
    pub rows: usize,
    pub cols: usize,
    /// Row-major from north to south, west to east; `NaN` for no data.
    pub values: Vec<f32>,
    /// Text describing where the grid came from (file description).
    pub description: String,
}

#[derive(Debug, thiserror::Error)]
pub enum GeoidError {
    #[error("read {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("{0}")]
    Format(String),
}

fn fmt_err<T>(msg: impl Into<String>) -> Result<T, GeoidError> {
    Err(GeoidError::Format(msg.into()))
}

impl GeoidGrid {
    /// Reads a PROJ GeoTIFF, ISG or GSI ASCII geoid grid.
    pub fn read(path: &Path) -> Result<Self, GeoidError> {
        let bytes = std::fs::read(path).map_err(|source| GeoidError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let mut grid = Self::from_bytes(&bytes)?;
        if grid.description.is_empty() {
            grid.description = path.display().to_string();
        }
        Ok(grid)
    }

    /// Parses a grid already in memory (see [`Self::read`]).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GeoidError> {
        if bytes.starts_with(b"II*\0") || bytes.starts_with(b"MM\0*") {
            return parse_geotiff(bytes);
        }
        let text = std::str::from_utf8(bytes)
            .map_err(|_| GeoidError::Format("not a GeoTIFF and not text".into()))?;
        if text.contains("begin_of_head") {
            parse_isg(text)
        } else {
            parse_gsi_asc(text)
        }
    }

    /// Whether the grid spans the whole globe in longitude.
    fn wraps(&self) -> bool {
        (self.cols as f64 * self.dlon_deg - 360.0).abs() < self.dlon_deg * 0.5
    }

    /// Geoid undulation `N` (metres above the ellipsoid) at a point, or
    /// `None` outside the grid or where all four surrounding nodes are
    /// no-data.
    pub fn undulation(&self, lat_deg: f64, lon_deg: f64) -> Option<f64> {
        let fy = (self.north_deg - lat_deg) / self.dlat_deg;
        let mut fx = (lon_deg - self.west_deg) / self.dlon_deg;
        let wraps = self.wraps();
        let period = 360.0 / self.dlon_deg;
        if wraps {
            fx = fx.rem_euclid(period);
        } else if fx < 0.0 {
            // A regional grid given in 0..360 longitudes, or the reverse.
            let alt = fx + period;
            if alt <= (self.cols - 1) as f64 {
                fx = alt;
            }
        } else if fx > (self.cols - 1) as f64 {
            let alt = fx - period;
            if alt >= 0.0 {
                fx = alt;
            }
        }
        let eps = 1e-9;
        if !(-eps..=(self.rows - 1) as f64 + eps).contains(&fy) {
            return None;
        }
        if !wraps && !(-eps..=(self.cols - 1) as f64 + eps).contains(&fx) {
            return None;
        }
        let r0 = (fy.floor().max(0.0) as usize).min(self.rows.saturating_sub(2));
        let ty = (fy - r0 as f64).clamp(0.0, 1.0);
        let (c0, c1, tx) = if wraps {
            let c0 = fx.floor() as usize % self.cols;
            (c0, (c0 + 1) % self.cols, fx - fx.floor())
        } else {
            let c0 = (fx.floor().max(0.0) as usize).min(self.cols.saturating_sub(2));
            (
                c0,
                (c0 + 1).min(self.cols - 1),
                (fx - c0 as f64).clamp(0.0, 1.0),
            )
        };
        let r1 = (r0 + 1).min(self.rows - 1);
        // As PROJ: no-data nodes drop out and the others' weights are
        // renormalised.
        let mut sum = 0.0;
        let mut weight = 0.0;
        for (r, c, w) in [
            (r0, c0, (1.0 - tx) * (1.0 - ty)),
            (r0, c1, tx * (1.0 - ty)),
            (r1, c0, (1.0 - tx) * ty),
            (r1, c1, tx * ty),
        ] {
            let v = f64::from(self.values[r * self.cols + c]);
            if v.is_finite() {
                sum += v * w;
                weight += w;
            }
        }
        (weight > 0.0).then(|| sum / weight)
    }
}

// ---------------------------------------------------------------- GSI ASCII

/// Snaps a decimal-degree spacing written with few digits (0.016667) to the
/// whole arc-second it stands for.
fn snap_spacing(deg: f64) -> f64 {
    let arcsec = deg * 3600.0;
    if arcsec >= 1.0 && (arcsec - arcsec.round()).abs() < 0.01 {
        arcsec.round() / 3600.0
    } else {
        deg
    }
}

fn parse_gsi_asc(text: &str) -> Result<GeoidGrid, GeoidError> {
    let mut lines = text.lines();
    let header: Vec<&str> = lines
        .next()
        .map(|l| l.split_whitespace().collect())
        .unwrap_or_default();
    if header.len() < 6 {
        return fmt_err("GSI ASCII geoid: expected a header LAT0 LON0 DLAT DLON NLAT NLON");
    }
    let num = |i: usize| {
        header[i]
            .parse::<f64>()
            .map_err(|_| GeoidError::Format(format!("GSI ASCII geoid: bad header field {}", i + 1)))
    };
    let (lat0, lon0) = (num(0)?, num(1)?);
    let (dlat, dlon) = (snap_spacing(num(2)?), snap_spacing(num(3)?));
    let (nlat, nlon) = (num(4)? as usize, num(5)? as usize);
    if nlat < 2 || nlon < 2 {
        return fmt_err("GSI ASCII geoid: grid smaller than 2x2");
    }
    let mut south_to_north = Vec::with_capacity(nlat * nlon);
    for tok in lines.flat_map(str::split_whitespace) {
        let v: f64 = tok
            .parse()
            .map_err(|_| GeoidError::Format(format!("GSI ASCII geoid: bad value {tok:?}")))?;
        south_to_north.push(if v >= 999.0 { f32::NAN } else { v as f32 });
    }
    if south_to_north.len() < nlat * nlon {
        return fmt_err(format!(
            "GSI ASCII geoid: {} values, header promises {}",
            south_to_north.len(),
            nlat * nlon
        ));
    }
    let mut values = Vec::with_capacity(nlat * nlon);
    for r in (0..nlat).rev() {
        values.extend_from_slice(&south_to_north[r * nlon..(r + 1) * nlon]);
    }
    Ok(GeoidGrid {
        north_deg: lat0 + dlat * (nlat - 1) as f64,
        west_deg: lon0,
        dlat_deg: dlat,
        dlon_deg: dlon,
        rows: nlat,
        cols: nlon,
        values,
        description: format!("GSI ASCII geoid {}", header.get(7).copied().unwrap_or(""))
            .trim()
            .to_string(),
    })
}

// ---------------------------------------------------------------------- ISG

/// Decimal degrees, or `DD°MM'SS"` (ISG 2.0's `dms` units).
fn parse_angle(text: &str) -> Option<f64> {
    let t = text.trim();
    if let Ok(v) = t.parse::<f64>() {
        return Some(v);
    }
    let neg = t.starts_with('-');
    let parts: Vec<f64> = t
        .trim_start_matches(['-', '+'])
        .split(|c: char| !(c.is_ascii_digit() || c == '.'))
        .filter(|s| !s.is_empty())
        .map(str::parse)
        .collect::<Result<_, _>>()
        .ok()?;
    let v = match parts.as_slice() {
        [d] => *d,
        [d, m] => d + m / 60.0,
        [d, m, s] => d + m / 60.0 + s / 3600.0,
        _ => return None,
    };
    Some(if neg { -v } else { v })
}

fn parse_isg(text: &str) -> Result<GeoidGrid, GeoidError> {
    let mut head = std::collections::HashMap::new();
    let mut lines = text.lines();
    let mut in_head = false;
    let mut model_name = String::new();
    for line in lines.by_ref() {
        let l = line.trim();
        if l.starts_with("begin_of_head") {
            in_head = true;
            continue;
        }
        if l.starts_with("end_of_head") {
            break;
        }
        if in_head {
            if let Some((k, v)) = l.split_once('=').or_else(|| l.split_once(':')) {
                let key = k.trim().to_ascii_lowercase();
                let value = v.trim().to_string();
                if key == "model name" {
                    model_name.clone_from(&value);
                }
                head.insert(key, value);
            }
        }
    }
    let get = |k: &str| {
        head.get(k)
            .ok_or_else(|| GeoidError::Format(format!("ISG geoid: header lacks {k:?}")))
    };
    let angle = |k: &str| -> Result<f64, GeoidError> {
        parse_angle(get(k)?).ok_or_else(|| GeoidError::Format(format!("ISG geoid: bad {k:?}")))
    };
    let count = |k: &str| -> Result<usize, GeoidError> {
        get(k)?
            .parse()
            .map_err(|_| GeoidError::Format(format!("ISG geoid: bad {k:?}")))
    };
    if let Some(t) = head.get("coord type") {
        if !t.eq_ignore_ascii_case("geodetic") {
            return fmt_err(format!(
                "ISG geoid: coord type {t:?} (only geodetic is read)"
            ));
        }
    }
    if let Some(o) = head.get("data ordering") {
        let o = o.to_ascii_lowercase().replace(' ', "");
        if !o.starts_with("n-to-s,w-to-e") {
            return fmt_err(format!(
                "ISG geoid: data ordering {o:?} (expected N-to-S, W-to-E)"
            ));
        }
    }
    let (lat_min, lat_max) = (angle("lat min")?, angle("lat max")?);
    let (lon_min, _lon_max) = (angle("lon min")?, angle("lon max")?);
    let (dlat, dlon) = (angle("delta lat")?, angle("delta lon")?);
    let (rows, cols) = (count("nrows")?, count("ncols")?);
    if rows < 2 || cols < 2 {
        return fmt_err("ISG geoid: grid smaller than 2x2");
    }
    let nodata: Option<f64> = head.get("nodata").and_then(|v| v.parse().ok());
    let cell = head
        .get("grid type")
        .is_some_and(|t| t.eq_ignore_ascii_case("cell"));
    let (north, west) = if cell {
        (lat_max - dlat / 2.0, lon_min + dlon / 2.0)
    } else {
        (lat_max, lon_min)
    };
    let _ = lat_min;
    let mut values = Vec::with_capacity(rows * cols);
    for tok in lines.flat_map(str::split_whitespace) {
        let v: f64 = tok
            .parse()
            .map_err(|_| GeoidError::Format(format!("ISG geoid: bad value {tok:?}")))?;
        let missing = nodata.is_some_and(|n| (v - n).abs() < 1e-6);
        values.push(if missing { f32::NAN } else { v as f32 });
    }
    if values.len() < rows * cols {
        return fmt_err(format!(
            "ISG geoid: {} values, header promises {}",
            values.len(),
            rows * cols
        ));
    }
    values.truncate(rows * cols);
    Ok(GeoidGrid {
        north_deg: north,
        west_deg: west,
        dlat_deg: dlat,
        dlon_deg: dlon,
        rows,
        cols,
        values,
        description: format!("ISG geoid {model_name}").trim().to_string(),
    })
}

// ------------------------------------------------------------------ GeoTIFF

struct Tiff<'a> {
    bytes: &'a [u8],
    le: bool,
}

impl Tiff<'_> {
    fn u16(&self, at: usize) -> Result<u16, GeoidError> {
        let b = self
            .bytes
            .get(at..at + 2)
            .ok_or_else(|| GeoidError::Format("GeoTIFF: truncated".into()))?;
        Ok(if self.le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    }
    fn u32(&self, at: usize) -> Result<u32, GeoidError> {
        let b = self
            .bytes
            .get(at..at + 4)
            .ok_or_else(|| GeoidError::Format("GeoTIFF: truncated".into()))?;
        let a = [b[0], b[1], b[2], b[3]];
        Ok(if self.le {
            u32::from_le_bytes(a)
        } else {
            u32::from_be_bytes(a)
        })
    }
    fn f64(&self, at: usize) -> Result<f64, GeoidError> {
        let b = self
            .bytes
            .get(at..at + 8)
            .ok_or_else(|| GeoidError::Format("GeoTIFF: truncated".into()))?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(if self.le {
            f64::from_le_bytes(a)
        } else {
            f64::from_be_bytes(a)
        })
    }
}

/// One IFD entry's values, widened.
#[derive(Default, Clone)]
struct Entry {
    ints: Vec<u64>,
    floats: Vec<f64>,
    text: String,
}

fn read_entry(t: &Tiff, at: usize) -> Result<(u16, Entry), GeoidError> {
    let tag = t.u16(at)?;
    let typ = t.u16(at + 2)?;
    let count = t.u32(at + 4)? as usize;
    let size = match typ {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 => 4,
        5 | 10 | 12 => 8,
        _ => return Ok((tag, Entry::default())),
    };
    let total = size * count;
    let base = if total <= 4 {
        at + 8
    } else {
        t.u32(at + 8)? as usize
    };
    if base + total > t.bytes.len() {
        return fmt_err("GeoTIFF: tag data past the end of the file");
    }
    let mut e = Entry::default();
    for i in 0..count {
        let p = base + i * size;
        match typ {
            1 | 7 => e.ints.push(u64::from(t.bytes[p])),
            2 => {}
            3 => e.ints.push(u64::from(t.u16(p)?)),
            4 => e.ints.push(u64::from(t.u32(p)?)),
            12 => e.floats.push(t.f64(p)?),
            11 => e.floats.push(f64::from(f32::from_bits(t.u32(p)?))),
            _ => {}
        }
    }
    if typ == 2 {
        e.text = String::from_utf8_lossy(&t.bytes[base..base + total])
            .trim_end_matches('\0')
            .to_string();
    }
    Ok((tag, e))
}

/// `<Item name="SCALE" ...>0.001</Item>`-style value from GDAL metadata.
fn gdal_item(xml: &str, name: &str) -> Option<f64> {
    let key = format!("name=\"{name}\"");
    let start = xml.find(&key)?;
    let rest = &xml[start..];
    let open = rest.find('>')? + 1;
    let close = rest.find("</Item>")?;
    rest.get(open..close)?.trim().parse().ok()
}

fn parse_geotiff(bytes: &[u8]) -> Result<GeoidGrid, GeoidError> {
    let t = Tiff {
        bytes,
        le: bytes[0] == b'I',
    };
    let ifd = t.u32(4)? as usize;
    let n = t.u16(ifd)? as usize;
    let mut tags = std::collections::HashMap::new();
    for i in 0..n {
        let (tag, e) = read_entry(&t, ifd + 2 + i * 12)?;
        tags.insert(tag, e);
    }
    let int = |tag: u16| tags.get(&tag).and_then(|e| e.ints.first().copied());
    let ints = |tag: u16| tags.get(&tag).map(|e| e.ints.clone()).unwrap_or_default();
    let floats = |tag: u16| tags.get(&tag).map(|e| e.floats.clone()).unwrap_or_default();
    let text = |tag: u16| tags.get(&tag).map(|e| e.text.clone()).unwrap_or_default();

    let width = int(256).ok_or_else(|| GeoidError::Format("GeoTIFF: no width".into()))? as usize;
    let height = int(257).ok_or_else(|| GeoidError::Format("GeoTIFF: no height".into()))? as usize;
    let bits = int(258).unwrap_or(1) as usize;
    let compression = int(259).unwrap_or(1);
    let spp = int(277).unwrap_or(1) as usize;
    let planar = int(284).unwrap_or(1);
    let predictor = int(317).unwrap_or(1);
    let format = int(339).unwrap_or(1);
    if !matches!(compression, 1 | 8 | 32946) {
        return fmt_err(format!(
            "GeoTIFF geoid: compression {compression} (only none and deflate are read)"
        ));
    }
    let bps = bits / 8;
    let sample_ok = matches!((format, bits), (3, 32) | (3, 64) | (1 | 2, 8 | 16 | 32));
    if !sample_ok {
        return fmt_err(format!(
            "GeoTIFF geoid: sample format {format} with {bits} bits"
        ));
    }
    if spp > 1 && planar == 1 {
        return fmt_err("GeoTIFF geoid: interleaved multi-band grids are not read");
    }
    let scale_tag = floats(33550);
    let tie = floats(33922);
    if scale_tag.len() < 2 || tie.len() < 6 {
        return fmt_err("GeoTIFF geoid: no pixel scale / tie point");
    }
    let keys = ints(34735);
    let mut pixel_is_point = false;
    for k in keys.chunks(4).skip(1) {
        if k.len() == 4 && k[0] == 1025 && k[1] == 0 {
            pixel_is_point = k[3] == 2;
        }
    }
    let meta = text(42112);
    let value_scale = gdal_item(&meta, "SCALE")
        .or_else(|| {
            // <Item name="SCALE" sample="0" role="scale">
            meta.find("role=\"scale\"").and_then(|i| {
                let r = &meta[i..];
                r[r.find('>')? + 1..r.find("</Item>")?].trim().parse().ok()
            })
        })
        .unwrap_or(1.0);
    let value_offset = meta
        .find("role=\"offset\"")
        .and_then(|i| {
            let r = &meta[i..];
            r[r.find('>')? + 1..r.find("</Item>")?].trim().parse().ok()
        })
        .unwrap_or(0.0);
    let nodata: Option<f64> = text(42113).trim().parse().ok();

    // Blocks: tiles or strips.
    let (bw, bh, offsets, counts) = if let Some(tw) = int(322) {
        let th = int(323).unwrap_or(tw) as usize;
        (tw as usize, th, ints(324), ints(325))
    } else {
        let rps = int(278).unwrap_or(height as u64) as usize;
        (width, rps.min(height), ints(273), ints(279))
    };
    let across = width.div_ceil(bw);
    let down = height.div_ceil(bh);
    if offsets.len() < across * down || counts.len() < across * down {
        return fmt_err("GeoTIFF geoid: missing tile/strip offsets");
    }
    let mut raw = vec![f64::NAN; width * height];
    for by in 0..down {
        for bx in 0..across {
            let i = by * across + bx;
            let (o, c) = (offsets[i] as usize, counts[i] as usize);
            let chunk = bytes
                .get(o..o + c)
                .ok_or_else(|| GeoidError::Format("GeoTIFF geoid: block past the end".into()))?;
            let mut data = if compression == 1 {
                chunk.to_vec()
            } else {
                let mut out = Vec::with_capacity(bw * bh * bps);
                flate2::read::ZlibDecoder::new(chunk)
                    .read_to_end(&mut out)
                    .map_err(|e| GeoidError::Format(format!("GeoTIFF geoid: deflate: {e}")))?;
                out
            };
            // Strips at the bottom may be short.
            let rows_here = if int(322).is_some() {
                bh
            } else {
                bh.min(height - by * bh)
            };
            let row_bytes = bw * bps;
            if data.len() < rows_here * row_bytes {
                return fmt_err("GeoTIFF geoid: short block");
            }
            for r in 0..rows_here {
                let row = &mut data[r * row_bytes..(r + 1) * row_bytes];
                match predictor {
                    1 => {}
                    2 => undo_horizontal(row, bps, t.le),
                    3 => undo_float(row, bw, bps),
                    p => return fmt_err(format!("GeoTIFF geoid: predictor {p}")),
                }
                let y = by * bh + r;
                if y >= height {
                    break;
                }
                for c in 0..bw {
                    let x = bx * bw + c;
                    if x >= width {
                        break;
                    }
                    let s = &row[c * bps..(c + 1) * bps];
                    // The floating-point predictor leaves big-endian bytes.
                    let le = t.le && predictor != 3;
                    raw[y * width + x] = decode_sample(s, format, le);
                }
            }
        }
    }
    let values = raw
        .into_iter()
        .map(|v| {
            if !v.is_finite() || nodata.is_some_and(|n| (v - n).abs() < 1e-9) {
                f32::NAN
            } else {
                (v * value_scale + value_offset) as f32
            }
        })
        .collect();
    let (dlon, dlat) = (scale_tag[0], scale_tag[1]);
    // Tie point maps raster (i, j) to (lon, lat); node centres sit half a
    // pixel in for PixelIsArea.
    let half = if pixel_is_point { 0.0 } else { 0.5 };
    let west = tie[3] + (half - tie[0]) * dlon;
    let north = tie[4] - (half - tie[1]) * dlat;
    Ok(GeoidGrid {
        north_deg: north,
        west_deg: west,
        dlat_deg: dlat,
        dlon_deg: dlon,
        rows: height,
        cols: width,
        values,
        description: text(270),
    })
}

fn undo_horizontal(row: &mut [u8], bps: usize, le: bool) {
    let n = row.len() / bps;
    let get = |row: &[u8], i: usize| -> u64 {
        let s = &row[i * bps..(i + 1) * bps];
        let mut v = 0u64;
        for k in 0..bps {
            let b = if le { s[bps - 1 - k] } else { s[k] };
            v = (v << 8) | u64::from(b);
        }
        v
    };
    let mask = if bps == 8 {
        u64::MAX
    } else {
        (1u64 << (8 * bps)) - 1
    };
    for i in 1..n {
        let v = get(row, i).wrapping_add(get(row, i - 1)) & mask;
        let s = &mut row[i * bps..(i + 1) * bps];
        for k in 0..bps {
            let b = ((v >> (8 * k)) & 0xff) as u8;
            if le {
                s[k] = b;
            } else {
                s[bps - 1 - k] = b;
            }
        }
    }
}

/// Undoes TIFF's floating-point predictor (Adobe tech note 3): byte-wise
/// differencing, then the bytes of each sample regrouped (most significant
/// first). The result is big-endian samples.
fn undo_float(row: &mut [u8], width: usize, bps: usize) {
    for i in 1..row.len() {
        row[i] = row[i].wrapping_add(row[i - 1]);
    }
    let planes = row.to_vec();
    for c in 0..width {
        for b in 0..bps {
            row[c * bps + b] = planes[b * width + c];
        }
    }
}

fn decode_sample(s: &[u8], format: u64, le: bool) -> f64 {
    let mut b = s.to_vec();
    if !le {
        b.reverse();
    }
    match (format, b.len()) {
        (3, 4) => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        (3, 8) => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        (2, 1) => f64::from(b[0] as i8),
        (2, 2) => f64::from(i16::from_le_bytes([b[0], b[1]])),
        (2, 4) => f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        (_, 1) => f64::from(b[0]),
        (_, 2) => f64::from(u16::from_le_bytes([b[0], b[1]])),
        (_, 4) => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        _ => f64::NAN,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(lat: f64, lon: f64) -> f64 {
        10.0 + 0.5 * lat - 0.25 * lon
    }

    #[test]
    fn gsi_ascii_grid_is_read_south_to_north() {
        // 3 rows (lat 35.0, 35.5, 36.0) x 4 columns (lon 139.0 .. 139.75).
        let mut text = String::from("35.00000 139.00000 0.500000 0.250000 3 4 1 ver2.1\n");
        for r in 0..3 {
            for c in 0..4 {
                let v = if r == 2 && c == 3 {
                    999.0
                } else {
                    plane(35.0 + 0.5 * r as f64, 139.0 + 0.25 * c as f64)
                };
                text.push_str(&format!("{v:9.4}"));
            }
            text.push('\n');
        }
        let g = GeoidGrid::from_bytes(text.as_bytes()).unwrap();
        assert_eq!((g.rows, g.cols), (3, 4));
        let n = g.undulation(35.3, 139.1).unwrap();
        assert!((n - plane(35.3, 139.1)).abs() < 1e-4);
        // Next to the no-data node, the other three are used.
        let near = g.undulation(35.9, 139.7).unwrap();
        assert!((near - plane(35.9, 139.7)).abs() < 0.1, "{near}");
        assert!(g.undulation(34.9, 139.1).is_none(), "outside");
    }

    #[test]
    fn isg_cell_registered_grid() {
        let mut text = String::from(
            "comment\nbegin_of_head ================\nmodel name     : TEST\n\
             lat min        =    35°00'00\"\nlat max        =    36°00'00\"\n\
             lon min        =   139°00'00\"\nlon max        =   140°00'00\"\n\
             delta lat      =     0°30'00\"\ndelta lon      =     0°30'00\"\n\
             nrows          =          2\nncols          =          2\n\
             nodata         =  -9999.0000\ndata ordering  : N-to-S, W-to-E\n\
             grid type      : cell\ncoord type     : geodetic\ncoord units    : dms\n\
             ISG format     = 2.0\nend_of_head ==================\n",
        );
        // Node centres at lat 35.75 / 35.25, lon 139.25 / 139.75.
        for lat in [35.75, 35.25] {
            for lon in [139.25, 139.75] {
                text.push_str(&format!(" {:.4}", plane(lat, lon)));
            }
            text.push('\n');
        }
        let g = GeoidGrid::from_bytes(text.as_bytes()).unwrap();
        assert!((g.north_deg - 35.75).abs() < 1e-12 && (g.west_deg - 139.25).abs() < 1e-12);
        assert!((g.undulation(35.5, 139.5).unwrap() - plane(35.5, 139.5)).abs() < 1e-4);
        assert!(g.undulation(35.1, 139.5).is_none());
    }

    #[test]
    fn global_grid_wraps_in_longitude() {
        let cols = 4; // 0, 90, 180, 270
        let g = GeoidGrid {
            north_deg: 10.0,
            west_deg: 0.0,
            dlat_deg: 10.0,
            dlon_deg: 90.0,
            rows: 3,
            cols,
            values: vec![0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0],
            description: String::new(),
        };
        assert!((g.undulation(0.0, 315.0).unwrap() - 1.5).abs() < 1e-9);
        assert!((g.undulation(0.0, -45.0).unwrap() - 1.5).abs() < 1e-9);
        assert!((g.undulation(0.0, 45.0).unwrap() - 0.5).abs() < 1e-9);
    }

    #[test]
    fn predictors_round_trip() {
        // Horizontal predictor on little-endian i16.
        let vals: [i16; 4] = [100, -5, 300, 299];
        let mut enc = Vec::new();
        let mut prev = 0i16;
        for (i, v) in vals.iter().enumerate() {
            let d = if i == 0 { *v } else { v.wrapping_sub(prev) };
            enc.extend_from_slice(&d.to_le_bytes());
            prev = *v;
        }
        undo_horizontal(&mut enc, 2, true);
        let dec: Vec<i16> = enc
            .chunks(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(dec, vals);
        // Floating-point predictor.
        let f: [f32; 3] = [1.5, -27.25, 1e-3];
        let w = f.len();
        let mut planes = vec![0u8; w * 4];
        for (c, v) in f.iter().enumerate() {
            for (b, byte) in v.to_be_bytes().iter().enumerate() {
                planes[b * w + c] = *byte;
            }
        }
        for i in (1..planes.len()).rev() {
            planes[i] = planes[i].wrapping_sub(planes[i - 1]);
        }
        undo_float(&mut planes, w, 4);
        for (c, v) in f.iter().enumerate() {
            assert_eq!(
                decode_sample(&planes[c * 4..c * 4 + 4], 3, false),
                f64::from(*v)
            );
        }
    }
}
