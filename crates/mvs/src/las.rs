//! LAS 1.2 point clouds (and LAZ with the `laz` feature), the exchange
//! format of survey point clouds.
//!
//! [`write_las`] writes point data record format 2 (position, colour):
//! coordinates as 32-bit integers with a scale (default 1 mm) and an offset
//! chosen from the data, every point a single return, classification 0
//! ("created, never classified") unless [`write_las_classified`] gives
//! ASPRS classes (1 unclassified, 2 ground, ...). With an EPSG code the file carries the
//! GeoTIFF key directory VLR (`LASF_Projection` / 34735), which LAS 1.2
//! readers use for the CRS. LAZ is the same file compressed with LASzip
//! (`laz` crate, Apache-2.0).

use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

/// LAS output settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LasOptions {
    /// Coordinate resolution in metres.
    pub scale: f64,
    /// Projected CRS of the coordinates.
    pub epsg: Option<u16>,
    /// LASzip compression (needs the `laz` feature).
    pub compress: bool,
}

impl Default for LasOptions {
    fn default() -> Self {
        Self {
            scale: 0.001,
            epsg: None,
            compress: false,
        }
    }
}

const HEADER_SIZE: u16 = 227;
const VLR_HEADER_SIZE: usize = 54;
const RECORD_LEN: u16 = 26;

fn invalid(m: impl Into<String>) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, m.into())
}

fn fixed<const N: usize>(text: &str) -> [u8; N] {
    let mut out = [0u8; N];
    for (o, b) in out.iter_mut().zip(text.bytes().take(N - 1)) {
        *o = b;
    }
    out
}

fn vlr(user: &str, record: u16, description: &str, data: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(VLR_HEADER_SIZE + data.len());
    v.extend_from_slice(&0u16.to_le_bytes());
    v.extend_from_slice(&fixed::<16>(user));
    v.extend_from_slice(&record.to_le_bytes());
    v.extend_from_slice(&(data.len() as u16).to_le_bytes());
    v.extend_from_slice(&fixed::<32>(description));
    v.extend_from_slice(data);
    v
}

/// GeoKeyDirectory for a projected EPSG CRS in metres.
fn geokeys(epsg: u16) -> Vec<u8> {
    let keys: [u16; 16] = [
        1, 1, 0, 3, // header: version 1.1.0, 3 keys
        1024, 0, 1, 1, // GTModelType: projected
        3072, 0, 1, epsg, // ProjectedCSType
        3076, 0, 1, 9001, // ProjLinearUnits: metre
    ];
    keys.iter().flat_map(|k| k.to_le_bytes()).collect()
}

/// Writes `positions` (and `colours`, when given; one per position) to a
/// LAS file, or LAZ with `options.compress`.
pub fn write_las(
    path: &Path,
    positions: &[[f64; 3]],
    colours: Option<&[[u8; 3]]>,
    options: &LasOptions,
) -> std::io::Result<()> {
    write_las_classified(path, positions, colours, None, options)
}

/// ASPRS class "unclassified" (processed, not ground).
pub const CLASS_UNCLASSIFIED: u8 = 1;
/// ASPRS class "ground".
pub const CLASS_GROUND: u8 = 2;

/// [`write_las`] with an ASPRS classification per point (0–31).
pub fn write_las_classified(
    path: &Path,
    positions: &[[f64; 3]],
    colours: Option<&[[u8; 3]]>,
    classes: Option<&[u8]>,
    options: &LasOptions,
) -> std::io::Result<()> {
    if colours.is_some_and(|c| c.len() != positions.len()) {
        return Err(invalid("one colour per point is needed"));
    }
    if classes.is_some_and(|c| c.len() != positions.len()) {
        return Err(invalid("one class per point is needed"));
    }
    if classes.is_some_and(|c| c.iter().any(|&v| v > 31)) {
        return Err(invalid("LAS 1.2 classes are 0-31"));
    }
    if positions.len() > u32::MAX as usize {
        return Err(invalid("LAS 1.2 holds at most 2^32 - 1 points"));
    }
    if options.scale.is_nan() || options.scale <= 0.0 {
        return Err(invalid("the scale must be positive"));
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    if positions.is_empty() {
        lo = [0.0; 3];
        hi = [0.0; 3];
    }
    // Offsets: the minimum rounded down to a whole kilometre, so the
    // integers are small and the offsets readable.
    let offset = lo.map(|v| (v / 1000.0).floor() * 1000.0);
    for k in 0..3 {
        let span = (hi[k] - offset[k]) / options.scale;
        if span > f64::from(i32::MAX) {
            return Err(invalid(format!(
                "coordinate range {:.0} m does not fit 32-bit integers at scale {}",
                hi[k] - lo[k],
                options.scale
            )));
        }
    }

    let mut vlrs = Vec::new();
    let mut num_vlrs = 0u32;
    if let Some(code) = options.epsg {
        vlrs.extend(vlr(
            "LASF_Projection",
            34735,
            "GeoKeyDirectoryTag",
            &geokeys(code),
        ));
        num_vlrs += 1;
    }
    #[cfg(feature = "laz")]
    let laz_vlr = if options.compress {
        let vlr_data = laz::LazVlrBuilder::default()
            .with_point_format(2, 0)
            .map_err(|e| invalid(e.to_string()))?
            .build();
        let mut data = Vec::new();
        vlr_data.write_to(&mut data)?;
        vlrs.extend(vlr(
            laz::LazVlr::USER_ID,
            laz::LazVlr::RECORD_ID,
            laz::LazVlr::DESCRIPTION,
            &data,
        ));
        num_vlrs += 1;
        Some(vlr_data)
    } else {
        None
    };
    #[cfg(not(feature = "laz"))]
    if options.compress {
        return Err(invalid(
            "LAZ output needs visloc-mvs built with the `laz` feature",
        ));
    }

    let point_offset = u32::from(HEADER_SIZE) + vlrs.len() as u32;
    let mut h = Vec::with_capacity(usize::from(HEADER_SIZE));
    h.extend_from_slice(b"LASF");
    h.extend_from_slice(&0u16.to_le_bytes()); // file source id
    h.extend_from_slice(&0u16.to_le_bytes()); // global encoding
    h.extend_from_slice(&[0u8; 16]); // project GUID
    h.extend_from_slice(&[1, 2]); // version 1.2
    h.extend_from_slice(&fixed::<32>("visloc-rs"));
    h.extend_from_slice(&fixed::<32>("visloc-rs visloc_mvs::las"));
    h.extend_from_slice(&0u16.to_le_bytes()); // creation day of year (unset)
    h.extend_from_slice(&0u16.to_le_bytes()); // creation year (unset)
    h.extend_from_slice(&HEADER_SIZE.to_le_bytes());
    h.extend_from_slice(&point_offset.to_le_bytes());
    h.extend_from_slice(&num_vlrs.to_le_bytes());
    h.push(if options.compress { 2 | 0x80 } else { 2 });
    h.extend_from_slice(&RECORD_LEN.to_le_bytes());
    h.extend_from_slice(&(positions.len() as u32).to_le_bytes());
    h.extend_from_slice(&(positions.len() as u32).to_le_bytes());
    h.extend_from_slice(&[0u8; 16]); // returns 2..5
    for _ in 0..3 {
        h.extend_from_slice(&options.scale.to_le_bytes());
    }
    for o in offset {
        h.extend_from_slice(&o.to_le_bytes());
    }
    for k in 0..3 {
        h.extend_from_slice(&hi[k].to_le_bytes());
        h.extend_from_slice(&lo[k].to_le_bytes());
    }
    debug_assert_eq!(h.len(), usize::from(HEADER_SIZE));

    let record = |i: usize| -> [u8; RECORD_LEN as usize] {
        let mut r = [0u8; RECORD_LEN as usize];
        let p = positions[i];
        for k in 0..3 {
            let v = ((p[k] - offset[k]) / options.scale).round() as i32;
            r[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
        // intensity 0; return 1 of 1; classification 0; scan angle 0;
        // user data 0; point source 0.
        r[14] = 0b0000_1001;
        if let Some(c) = classes {
            r[15] = c[i];
        }
        if let Some(c) = colours {
            for (k, v) in c[i].iter().enumerate() {
                let v16 = u16::from(*v) * 257;
                r[20 + 2 * k..22 + 2 * k].copy_from_slice(&v16.to_le_bytes());
            }
        }
        r
    };

    let mut file = File::create(path)?;
    file.write_all(&h)?;
    file.write_all(&vlrs)?;
    #[cfg(feature = "laz")]
    if let Some(vlr_data) = laz_vlr {
        file.seek(SeekFrom::Start(u64::from(point_offset)))?;
        let mut compressor = laz::LasZipCompressor::new(BufWriter::new(file), vlr_data)
            .map_err(|e| invalid(e.to_string()))?;
        for i in 0..positions.len() {
            compressor.compress_one(&record(i))?;
        }
        compressor.done()?;
        let mut inner = compressor.into_inner();
        inner.flush()?;
        return Ok(());
    }
    let mut out = BufWriter::new(file);
    out.seek(SeekFrom::Start(u64::from(point_offset)))?;
    for i in 0..positions.len() {
        out.write_all(&record(i))?;
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    type ReadBack = ([f64; 3], [f64; 3], Vec<[f64; 3]>, Vec<[u16; 3]>, Vec<u8>);

    /// Minimal LAS 1.2 reader for the tests: (scale, offset, points, rgb, header).
    fn read_back(path: &Path) -> ReadBack {
        let b = std::fs::read(path).unwrap();
        assert_eq!(&b[0..4], b"LASF");
        let f64_at = |at: usize| f64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        let u32_at = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let offset_to_points = u32_at(96) as usize;
        let n = u32_at(107) as usize;
        let scale = [f64_at(131), f64_at(139), f64_at(147)];
        let offset = [f64_at(155), f64_at(163), f64_at(171)];
        let mut pts = Vec::new();
        let mut rgb = Vec::new();
        for i in 0..n {
            let r = &b[offset_to_points + 26 * i..offset_to_points + 26 * (i + 1)];
            let v = |k: usize| i32::from_le_bytes(r[4 * k..4 * k + 4].try_into().unwrap());
            pts.push([0, 1, 2].map(|k| f64::from(v(k)) * scale[k] + offset[k]));
            let c = |k: usize| u16::from_le_bytes(r[20 + 2 * k..22 + 2 * k].try_into().unwrap());
            rgb.push([c(0), c(1), c(2)]);
        }
        (scale, offset, pts, rgb, b[..offset_to_points].to_vec())
    }

    #[test]
    fn writes_and_reads_back() {
        let path = std::env::temp_dir().join(format!("visloc_las_{}.las", std::process::id()));
        let positions = vec![
            [193_120.123_4, 5_025_200.5, 301.25],
            [193_200.0, 5_025_100.0, 299.0],
        ];
        let colours = vec![[255, 0, 10], [1, 2, 3]];
        let options = LasOptions {
            epsg: Some(32187),
            ..LasOptions::default()
        };
        write_las(&path, &positions, Some(&colours), &options).unwrap();
        let (scale, offset, pts, rgb, head) = read_back(&path);
        assert_eq!(scale, [0.001; 3]);
        assert_eq!(offset, [193_000.0, 5_025_000.0, 0.0]);
        for (a, b) in pts.iter().zip(&positions) {
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() <= 0.0005 + 1e-9);
            }
        }
        assert_eq!(rgb[0], [65535, 0, 2570]);
        // The GeoKey VLR is there with the EPSG code.
        let keys = &head[227 + 54..];
        let k: Vec<u16> = keys
            .chunks(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(&k[..12], &[1, 1, 0, 3, 1024, 0, 1, 1, 3072, 0, 1, 32187]);
        std::fs::remove_file(&path).ok();
    }

    #[cfg(feature = "laz")]
    #[test]
    fn laz_decompresses_to_the_las_records() {
        let dir = std::env::temp_dir();
        let las = dir.join(format!("visloc_laz_{}.las", std::process::id()));
        let lz = dir.join(format!("visloc_laz_{}.laz", std::process::id()));
        let positions: Vec<[f64; 3]> = (0..5000)
            .map(|i| [i as f64 * 0.013, (i % 97) as f64 * 0.7, (i % 13) as f64])
            .collect();
        let colours: Vec<[u8; 3]> = (0..5000).map(|i| [i as u8, (i / 7) as u8, 9]).collect();
        let mut options = LasOptions::default();
        write_las(&las, &positions, Some(&colours), &options).unwrap();
        options.compress = true;
        write_las(&lz, &positions, Some(&colours), &options).unwrap();
        let plain = std::fs::read(&las).unwrap();
        let packed = std::fs::read(&lz).unwrap();
        assert!(packed.len() < plain.len() / 2);
        assert_eq!(packed[104], 0x82);
        let offset = u32::from_le_bytes(packed[96..100].try_into().unwrap()) as usize;
        let vlr_data = &packed[227 + 54..offset];
        let vlr_parsed = laz::LazVlr::from_buffer(vlr_data).unwrap();
        let mut out = vec![0u8; 26 * positions.len()];
        // The chunk table offset is absolute: decompress from the whole file.
        let mut cursor = std::io::Cursor::new(&packed[..]);
        cursor.set_position(offset as u64);
        let mut d = laz::LasZipDecompressor::new(cursor, vlr_parsed).unwrap();
        d.decompress_many(&mut out).unwrap();
        let plain_offset = u32::from_le_bytes(plain[96..100].try_into().unwrap()) as usize;
        assert_eq!(&out[..], &plain[plain_offset..]);
        std::fs::remove_file(&las).ok();
        std::fs::remove_file(&lz).ok();
    }

    #[test]
    fn writes_classes() {
        let path = std::env::temp_dir().join(format!("visloc_las_cls_{}.las", std::process::id()));
        let positions = vec![[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
        let classes = [CLASS_GROUND, CLASS_UNCLASSIFIED];
        write_las_classified(
            &path,
            &positions,
            None,
            Some(&classes),
            &LasOptions::default(),
        )
        .unwrap();
        let b = std::fs::read(&path).unwrap();
        let at = u32::from_le_bytes(b[96..100].try_into().unwrap()) as usize;
        assert_eq!(b[at + 15], 2);
        assert_eq!(b[at + 26 + 15], 1);
        let bad = write_las_classified(
            &path,
            &positions,
            None,
            Some(&[40, 1]),
            &LasOptions::default(),
        );
        assert!(bad.is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn rejects_mismatched_colours() {
        let path = std::env::temp_dir().join("visloc_las_never.las");
        let err = write_las(&path, &[[0.0; 3]], Some(&[]), &LasOptions::default()).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }
}
