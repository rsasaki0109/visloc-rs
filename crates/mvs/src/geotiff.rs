//! Uncompressed GeoTIFF bytes for north-up rasters: elevations as 32-bit
//! floats and RGBA images, in a projected EPSG coordinate system in metres.

/// What a raster holds, row-major from the north-west corner.
pub enum Samples<'a> {
    /// One float band, `NaN` for no data.
    Float(&'a [f32]),
    /// Red, green, blue and alpha.
    Rgba(&'a [[u8; 4]]),
}

/// The raster as a GeoTIFF: `west` and `north` are the coordinates of its
/// north-west corner, `pixel` its pixels' side. Without `epsg` (a model in
/// its own units) it is a plain TIFF with the same corner and pixel size.
pub fn geotiff(
    width: usize,
    height: usize,
    samples: &Samples<'_>,
    (west, north): (f64, f64),
    pixel: f64,
    epsg: Option<u32>,
) -> Vec<u8> {
    const SHORT: u16 = 3;
    const LONG: u16 = 4;
    const DOUBLE: u16 = 12;
    const ASCII: u16 = 2;
    let shorts = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let long = |v: usize| (v as u32).to_le_bytes().to_vec();
    let doubles = |v: &[f64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let data: Vec<u8> = match samples {
        Samples::Float(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        Samples::Rgba(v) => v.iter().flatten().copied().collect(),
    };
    let float = matches!(samples, Samples::Float(_));
    let bands: u16 = if float { 1 } else { 4 };
    let bits = if float { vec![32] } else { vec![8; 4] };
    let format = if float { vec![3] } else { vec![1; 4] };
    // (tag, type, count, value bytes), in tag order; the image data follows
    // the 8-byte header.
    let mut tags: Vec<(u16, u16, usize, Vec<u8>)> = vec![
        (256, LONG, 1, long(width)),
        (257, LONG, 1, long(height)),
        (258, SHORT, bits.len(), shorts(&bits)),
        (259, SHORT, 1, shorts(&[1])),
        (262, SHORT, 1, shorts(&[if float { 1 } else { 2 }])),
        (273, LONG, 1, long(8)),
        (277, SHORT, 1, shorts(&[bands])),
        (278, LONG, 1, long(height)),
        (279, LONG, 1, long(data.len())),
    ];
    if !float {
        // Unassociated alpha.
        tags.push((338, SHORT, 1, shorts(&[2])));
    }
    tags.push((339, SHORT, format.len(), shorts(&format)));
    tags.push((33_550, DOUBLE, 3, doubles(&[pixel, pixel, 0.0])));
    tags.push((
        33_922,
        DOUBLE,
        6,
        doubles(&[0.0, 0.0, 0.0, west, north, 0.0]),
    ));
    if let Some(epsg) = epsg {
        // Projected, pixels are areas, this EPSG code, metres.
        let keys = [
            1,
            1,
            0,
            4,
            1024,
            0,
            1,
            1,
            1025,
            0,
            1,
            1,
            3072,
            0,
            1,
            epsg as u16,
            3076,
            0,
            1,
            9001,
        ];
        tags.push((34_735, SHORT, keys.len(), shorts(&keys)));
    }
    if float {
        tags.push((42_113, ASCII, 4, b"nan\0".to_vec()));
    }

    let mut out = b"II\x2a\0".to_vec();
    let ifd = (8 + data.len()).next_multiple_of(2);
    out.extend((ifd as u32).to_le_bytes());
    out.extend(data);
    out.resize(ifd, 0);
    out.extend((tags.len() as u16).to_le_bytes());
    let mut extra: Vec<u8> = Vec::new();
    let extra_at = ifd + 2 + 12 * tags.len() + 4;
    for (tag, kind, count, mut value) in tags {
        out.extend(tag.to_le_bytes());
        out.extend(kind.to_le_bytes());
        out.extend((count as u32).to_le_bytes());
        if value.len() <= 4 {
            value.resize(4, 0);
            out.extend(value);
        } else {
            out.extend(((extra_at + extra.len()) as u32).to_le_bytes());
            extra.extend(value);
        }
    }
    out.extend([0; 4]);
    out.extend(extra);
    out
}
