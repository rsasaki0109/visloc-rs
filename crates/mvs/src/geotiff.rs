//! A minimal GeoTIFF writer: uncompressed, stripped, little-endian classic
//! TIFF with the GeoTIFF tags GIS software reads (pixel scale, tie point,
//! GeoKey directory) and GDAL's no-data tag.
//!
//! Enough for [`crate::ortho`]'s rasters: a single-band `f32` DSM or an
//! 8-bit grey / RGB image with alpha. Files are limited to classic TIFF's
//! 4 GiB.

use std::io::{self, Write};
use std::path::Path;

/// Where the raster sits in the world: north-up, square-or-not pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoReference {
    /// World `X` of the raster's left edge.
    pub min_x: f64,
    /// World `Y` of the raster's top edge.
    pub max_y: f64,
    pub pixel_size_x: f64,
    pub pixel_size_y: f64,
    /// EPSG code of the projected CRS, if known. Without one the file
    /// carries the transform but no CRS.
    pub epsg: Option<u16>,
}

/// Raster samples, row-major, interleaved per pixel.
pub enum Samples<'a> {
    /// One `f32` band (e.g. heights).
    F32(&'a [f32]),
    /// `channels` 8-bit bands. 2 is grey + alpha, 4 is RGB + alpha; 1 and 3
    /// have no alpha.
    U8 { data: &'a [u8], channels: u16 },
}

#[derive(Clone)]
enum Value {
    Short(Vec<u16>),
    Long(Vec<u32>),
    Double(Vec<f64>),
    Ascii(String),
}

impl Value {
    fn type_and_count(&self) -> (u16, u32) {
        match self {
            Self::Short(v) => (3, v.len() as u32),
            Self::Long(v) => (4, v.len() as u32),
            Self::Double(v) => (12, v.len() as u32),
            Self::Ascii(s) => (2, s.len() as u32 + 1),
        }
    }

    fn bytes(&self) -> Vec<u8> {
        match self {
            Self::Short(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::Long(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::Double(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::Ascii(s) => {
                let mut b = s.as_bytes().to_vec();
                b.push(0);
                b
            }
        }
    }
}

/// Write a GeoTIFF. `nodata` is recorded in GDAL's tag (for a DSM, `NaN`
/// heights are written as they are; pass `Some(f64::NAN)` to declare them).
pub fn write_geotiff(
    path: &Path,
    width: usize,
    height: usize,
    samples: Samples<'_>,
    geo: &GeoReference,
    nodata: Option<f64>,
) -> std::io::Result<()> {
    let invalid = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidInput, m.to_string());
    let (channels, bits, sample_format, raw): (u16, u16, u16, Vec<u8>) = match samples {
        Samples::F32(v) => {
            if v.len() != width * height {
                return Err(invalid("sample count does not match the raster size"));
            }
            (1, 32, 3, v.iter().flat_map(|x| x.to_le_bytes()).collect())
        }
        Samples::U8 { data, channels } => {
            if !(1..=4).contains(&channels) || data.len() != width * height * channels as usize {
                return Err(invalid("sample count does not match the raster size"));
            }
            (channels, 8, 1, data.to_vec())
        }
    };
    let row_bytes = width * channels as usize * (bits as usize / 8);
    let rows_per_strip = (1 << 16)
        .max(row_bytes)
        .div_ceil(row_bytes.max(1))
        .min(height.max(1));
    let strip_count = height.div_ceil(rows_per_strip);
    if raw.len() as u64 + 4096 > u32::MAX as u64 {
        return Err(invalid("raster too large for a classic TIFF"));
    }

    let photometric = match channels {
        3 | 4 => 2, // RGB
        _ => 1,     // min-is-black
    };
    let mut tags: Vec<(u16, Value)> = vec![
        (256, Value::Long(vec![width as u32])),
        (257, Value::Long(vec![height as u32])),
        (258, Value::Short(vec![bits; channels as usize])),
        (259, Value::Short(vec![1])),
        (262, Value::Short(vec![photometric])),
        (273, Value::Long(vec![0; strip_count])), // patched below
        (277, Value::Short(vec![channels])),
        (278, Value::Long(vec![rows_per_strip as u32])),
        (
            279,
            Value::Long(
                (0..strip_count)
                    .map(|s| {
                        let rows = rows_per_strip.min(height - s * rows_per_strip);
                        (rows * row_bytes) as u32
                    })
                    .collect(),
            ),
        ),
        (284, Value::Short(vec![1])),
    ];
    if channels == 2 || channels == 4 {
        tags.push((338, Value::Short(vec![2]))); // unassociated alpha
    }
    tags.push((339, Value::Short(vec![sample_format; channels as usize])));
    tags.push((
        33550,
        Value::Double(vec![geo.pixel_size_x, geo.pixel_size_y, 0.0]),
    ));
    tags.push((
        33922,
        Value::Double(vec![0.0, 0.0, 0.0, geo.min_x, geo.max_y, 0.0]),
    ));
    // GeoKey directory: version 1.1.0; model type, raster type (pixel is
    // area) and, with an EPSG code, the projected CRS.
    let mut keys: Vec<[u16; 4]> = vec![[1024, 0, 1, 1], [1025, 0, 1, 1]];
    if let Some(epsg) = geo.epsg {
        keys.push([3072, 0, 1, epsg]);
    }
    let mut dir = vec![1u16, 1, 0, keys.len() as u16];
    for k in &keys {
        dir.extend_from_slice(k);
    }
    tags.push((34735, Value::Short(dir)));
    if let Some(nd) = nodata {
        let text = if nd.is_nan() {
            "nan".to_string()
        } else {
            format!("{nd}")
        };
        tags.push((42113, Value::Ascii(text)));
    }
    tags.sort_by_key(|(t, _)| *t);

    // Layout: header (8), IFD, out-of-line tag values, then image data.
    let ifd_offset = 8u32;
    let ifd_size = 2 + 12 * tags.len() as u32 + 4;
    let mut extra: Vec<u8> = Vec::new();
    let extra_start = ifd_offset + ifd_size;
    let mut value_offsets = Vec::with_capacity(tags.len());
    for (_, value) in &tags {
        let bytes = value.bytes();
        if bytes.len() > 4 {
            if extra.len() % 2 == 1 {
                extra.push(0);
            }
            value_offsets.push(Some(extra_start + extra.len() as u32));
            extra.extend_from_slice(&bytes);
        } else {
            value_offsets.push(None);
        }
    }
    if extra.len() % 2 == 1 {
        extra.push(0);
    }
    let data_start = extra_start + extra.len() as u32;
    let strip_offsets: Vec<u32> = (0..strip_count)
        .map(|s| data_start + (s * rows_per_strip * row_bytes) as u32)
        .collect();
    // Patch StripOffsets (its bytes live in `extra` or inline).
    let strip_index = tags.iter().position(|(t, _)| *t == 273).unwrap();
    let offsets_bytes = Value::Long(strip_offsets.clone()).bytes();
    match value_offsets[strip_index] {
        Some(off) => {
            let at = (off - extra_start) as usize;
            extra[at..at + offsets_bytes.len()].copy_from_slice(&offsets_bytes);
        }
        None => tags[strip_index].1 = Value::Long(strip_offsets),
    }

    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    out.write_all(b"II")?;
    out.write_all(&42u16.to_le_bytes())?;
    out.write_all(&ifd_offset.to_le_bytes())?;
    out.write_all(&(tags.len() as u16).to_le_bytes())?;
    for ((tag, value), offset) in tags.iter().zip(&value_offsets) {
        let (ty, count) = value.type_and_count();
        out.write_all(&tag.to_le_bytes())?;
        out.write_all(&ty.to_le_bytes())?;
        out.write_all(&count.to_le_bytes())?;
        match offset {
            Some(off) => out.write_all(&off.to_le_bytes())?,
            None => {
                let mut inline = value.bytes();
                inline.resize(4, 0);
                out.write_all(&inline)?;
            }
        }
    }
    out.write_all(&0u32.to_le_bytes())?; // no next IFD
    out.write_all(&extra)?;
    out.write_all(&raw)?;
    out.flush()
}

/// Owned raster samples, as [`read_geotiff`] returns them.
#[derive(Debug, Clone, PartialEq)]
pub enum OwnedSamples {
    F32(Vec<f32>),
    U8 { data: Vec<u8>, channels: usize },
}

/// A raster read back by [`read_geotiff`].
#[derive(Debug, Clone, PartialEq)]
pub struct Raster {
    pub width: usize,
    pub height: usize,
    pub samples: OwnedSamples,
    pub geo: GeoReference,
}

/// Reads a GeoTIFF as [`write_geotiff`] writes it: classic little-endian,
/// uncompressed strips, chunky `float32` or 8-bit samples.
pub fn read_geotiff(path: &Path) -> io::Result<Raster> {
    let b = std::fs::read(path)?;
    let bad = |m: &str| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: {m}", path.display()),
        )
    };
    if b.len() < 8 || &b[0..4] != b"II*\0" {
        return Err(bad("not a little-endian classic TIFF"));
    }
    let u16_at = |at: usize| -> io::Result<u16> {
        b.get(at..at + 2)
            .map(|s| u16::from_le_bytes([s[0], s[1]]))
            .ok_or_else(|| bad("truncated"))
    };
    let u32_at = |at: usize| -> io::Result<u32> {
        b.get(at..at + 4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            .ok_or_else(|| bad("truncated"))
    };
    let f64_at = |at: usize| -> io::Result<f64> {
        b.get(at..at + 8)
            .map(|s| f64::from_le_bytes(s.try_into().unwrap()))
            .ok_or_else(|| bad("truncated"))
    };
    let ifd = u32_at(4)? as usize;
    let n = usize::from(u16_at(ifd)?);
    let mut tags: std::collections::HashMap<u16, Vec<f64>> = std::collections::HashMap::new();
    for i in 0..n {
        let e = ifd + 2 + 12 * i;
        let (tag, ty, count) = (u16_at(e)?, u16_at(e + 2)?, u32_at(e + 4)? as usize);
        let size = match ty {
            3 => 2,
            4 => 4,
            12 => 8,
            _ => continue,
        };
        let base = if size * count <= 4 {
            e + 8
        } else {
            u32_at(e + 8)? as usize
        };
        let mut v = Vec::with_capacity(count);
        for k in 0..count {
            let at = base + size * k;
            v.push(match ty {
                3 => f64::from(u16_at(at)?),
                4 => f64::from(u32_at(at)?),
                _ => f64_at(at)?,
            });
        }
        tags.insert(tag, v);
    }
    let one = |tag: u16| tags.get(&tag).and_then(|v| v.first().copied());
    let width = one(256).ok_or_else(|| bad("no width"))? as usize;
    let height = one(257).ok_or_else(|| bad("no height"))? as usize;
    if one(259).unwrap_or(1.0) != 1.0 {
        return Err(bad("compressed TIFF"));
    }
    let channels = one(277).unwrap_or(1.0) as usize;
    let bits = one(258).unwrap_or(8.0) as usize;
    let float = one(339) == Some(3.0);
    let offsets = tags.get(&273).cloned().unwrap_or_default();
    let counts = tags.get(&279).cloned().unwrap_or_default();
    let mut raw = Vec::with_capacity(width * height * channels * bits / 8);
    for (o, c) in offsets.iter().zip(&counts) {
        let (o, c) = (*o as usize, *c as usize);
        raw.extend_from_slice(b.get(o..o + c).ok_or_else(|| bad("strip past the end"))?);
    }
    let samples = match (float, bits) {
        (true, 32) if channels == 1 => OwnedSamples::F32(
            raw.chunks_exact(4)
                .take(width * height)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        (false, 8) => {
            raw.truncate(width * height * channels);
            OwnedSamples::U8 {
                data: raw,
                channels,
            }
        }
        _ => return Err(bad("only float32 single-band or 8-bit rasters are read")),
    };
    let scale = tags.get(&33550).cloned().unwrap_or_default();
    let tie = tags.get(&33922).cloned().unwrap_or_default();
    if scale.len() < 2 || tie.len() < 6 {
        return Err(bad("no pixel scale / tie point"));
    }
    let keys = tags.get(&34735).cloned().unwrap_or_default();
    let epsg = keys
        .chunks(4)
        .skip(1)
        .find(|k| k.len() == 4 && k[0] == 3072.0)
        .map(|k| k[3] as u16);
    Ok(Raster {
        width,
        height,
        samples,
        geo: GeoReference {
            min_x: tie[3] - tie[0] * scale[0],
            max_y: tie[4] + tie[1] * scale[1],
            pixel_size_x: scale[0],
            pixel_size_y: scale[1],
            epsg,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u16_at(b: &[u8], at: usize) -> u16 {
        u16::from_le_bytes([b[at], b[at + 1]])
    }
    fn u32_at(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    /// (type, count, value-or-offset) of a tag in the first IFD.
    fn tag(b: &[u8], wanted: u16) -> Option<(u16, u32, u32)> {
        let ifd = u32_at(b, 4) as usize;
        let n = u16_at(b, ifd) as usize;
        (0..n).find_map(|i| {
            let e = ifd + 2 + 12 * i;
            (u16_at(b, e) == wanted).then(|| (u16_at(b, e + 2), u32_at(b, e + 4), u32_at(b, e + 8)))
        })
    }

    #[test]
    fn reads_back_what_it_writes() {
        let dir = std::env::temp_dir().join(format!("visloc_geotiff_rt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let geo = GeoReference {
            min_x: -6000.0,
            max_y: -35000.0,
            pixel_size_x: 0.1,
            pixel_size_y: 0.2,
            epsg: Some(6677),
        };
        let heights: Vec<f32> = (0..35 * 20).map(|i| i as f32 * 0.25).collect();
        let p = dir.join("dsm.tif");
        write_geotiff(&p, 35, 20, Samples::F32(&heights), &geo, Some(f64::NAN)).unwrap();
        let r = read_geotiff(&p).unwrap();
        assert_eq!((r.width, r.height, r.geo), (35, 20, geo));
        assert_eq!(r.samples, OwnedSamples::F32(heights));
        let rgba: Vec<u8> = (0..9 * 4 * 3).map(|i| i as u8).collect();
        let p = dir.join("ortho.tif");
        write_geotiff(
            &p,
            9,
            3,
            Samples::U8 {
                data: &rgba,
                channels: 4,
            },
            &geo,
            None,
        )
        .unwrap();
        let r = read_geotiff(&p).unwrap();
        assert_eq!(
            r.samples,
            OwnedSamples::U8 {
                data: rgba,
                channels: 4
            }
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn writes_a_readable_float_raster() {
        let dir = std::env::temp_dir().join(format!("visloc_geotiff_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("dsm.tif");
        let (w, h) = (300, 700);
        let data: Vec<f32> = (0..w * h).map(|i| i as f32 * 0.5).collect();
        let geo = GeoReference {
            min_x: 193000.0,
            max_y: 5025300.0,
            pixel_size_x: 0.05,
            pixel_size_y: 0.05,
            epsg: Some(32187),
        };
        write_geotiff(&path, w, h, Samples::F32(&data), &geo, Some(f64::NAN)).unwrap();
        let b = std::fs::read(&path).unwrap();
        assert_eq!(&b[0..4], &[b'I', b'I', 42, 0]);
        assert_eq!(tag(&b, 256).unwrap().2, w as u32);
        assert_eq!(tag(&b, 257).unwrap().2, h as u32);
        assert_eq!(tag(&b, 339).unwrap().2 & 0xffff, 3);
        // Read the image back through the strips.
        let (_, strips, offsets_at) = tag(&b, 273).unwrap();
        let (_, _, counts_at) = tag(&b, 279).unwrap();
        let read_list = |at: u32, n: u32| -> Vec<u32> {
            if n == 1 {
                vec![at]
            } else {
                (0..n as usize)
                    .map(|i| u32_at(&b, at as usize + 4 * i))
                    .collect()
            }
        };
        let mut pixels = Vec::new();
        for (off, count) in read_list(offsets_at, strips)
            .into_iter()
            .zip(read_list(counts_at, strips))
        {
            pixels.extend_from_slice(&b[off as usize..(off + count) as usize]);
        }
        let back: Vec<f32> = pixels
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(back, data);
        // Tie point and pixel scale.
        let (_, _, tie_at) = tag(&b, 33922).unwrap();
        let x = f64::from_le_bytes(
            b[tie_at as usize + 24..tie_at as usize + 32]
                .try_into()
                .unwrap(),
        );
        assert_eq!(x, 193000.0);
        let (_, keys, keys_at) = tag(&b, 34735).unwrap();
        assert_eq!(keys, 16);
        assert_eq!(u16_at(&b, keys_at as usize + 2 * 15), 32187);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_a_size_mismatch() {
        let path = std::env::temp_dir().join("visloc_geotiff_bad.tif");
        let geo = GeoReference {
            min_x: 0.0,
            max_y: 0.0,
            pixel_size_x: 1.0,
            pixel_size_y: 1.0,
            epsg: None,
        };
        assert!(write_geotiff(&path, 2, 2, Samples::F32(&[0.0; 3]), &geo, None).is_err());
        let rgb = [0u8; 2 * 2 * 4];
        assert!(write_geotiff(
            &path,
            2,
            2,
            Samples::U8 {
                data: &rgb,
                channels: 4
            },
            &geo,
            None
        )
        .is_ok());
        std::fs::remove_file(&path).ok();
    }
}
