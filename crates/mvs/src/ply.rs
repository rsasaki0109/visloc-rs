//! Binary PLY output of fused point clouds.

use std::io::Write;
use std::path::Path;

use crate::fusion::FusedPoint;

/// Writes `points` as a binary little-endian PLY with positions, normals
/// and colours (the layout COLMAP's `fused.ply` uses).
pub fn write_ply(path: &Path, points: &[FusedPoint]) -> std::io::Result<()> {
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(
        out,
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\n\
         property float x\nproperty float y\nproperty float z\n\
         property float nx\nproperty float ny\nproperty float nz\n\
         property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
        points.len()
    )?;
    let mut record = Vec::with_capacity(27);
    for point in points {
        record.clear();
        for v in point.position.iter().chain(&point.normal) {
            record.extend_from_slice(&v.to_le_bytes());
        }
        record.extend_from_slice(&point.color);
        out.write_all(&record)?;
    }
    out.flush()
}

/// Reads the vertex positions of a binary little-endian PLY (any vertex
/// layout with `x`, `y` and `z` properties, e.g. [`write_ply`]'s or
/// COLMAP's `fused.ply`).
pub fn read_ply_positions(path: &Path) -> std::io::Result<Vec<[f64; 3]>> {
    read_ply_points(path).map(|(positions, _)| positions)
}

/// Positions and, when the vertices have `uchar` `red`, `green` and `blue`,
/// colours of a binary little-endian PLY (see [`read_ply_positions`]).
#[allow(clippy::type_complexity)]
pub fn read_ply_points(path: &Path) -> std::io::Result<(Vec<[f64; 3]>, Option<Vec<[u8; 3]>>)> {
    read_ply_cloud(path).map(|c| (c.positions, c.colours))
}

/// A PLY vertex cloud: positions, and colours and normals when present.
#[derive(Debug, Clone, Default)]
pub struct PlyCloud {
    pub positions: Vec<[f64; 3]>,
    pub colours: Option<Vec<[u8; 3]>>,
    /// From float/double `nx`, `ny`, `nz` properties (e.g. [`write_ply`]'s).
    pub normals: Option<Vec<[f32; 3]>>,
}

/// Positions, colours and normals of a binary little-endian PLY.
pub fn read_ply_cloud(path: &Path) -> std::io::Result<PlyCloud> {
    let bytes = std::fs::read(path)?;
    let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
    let end = bytes
        .windows(11)
        .position(|w| w == b"end_header\n")
        .ok_or_else(|| bad("no PLY header"))?;
    let header = std::str::from_utf8(&bytes[..end]).map_err(|_| bad("header is not text"))?;
    if !header.starts_with("ply") || !header.contains("format binary_little_endian") {
        return Err(bad("only binary little-endian PLY is read"));
    }
    let mut vertices = None;
    let mut in_vertex = false;
    let mut offset = 0usize;
    let mut fields: [Option<(usize, &str)>; 6] = [None; 6];
    let mut colours: [Option<usize>; 3] = [None; 3];
    for line in header.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.as_slice() {
            ["element", "vertex", n] => {
                vertices = Some(n.parse::<usize>().map_err(|_| bad("bad vertex count"))?);
                in_vertex = true;
            }
            ["element", ..] => in_vertex = false,
            ["property", "list", ..] if in_vertex => return Err(bad("list in vertex element")),
            ["property", ty, name] if in_vertex => {
                let size = match *ty {
                    "char" | "uchar" | "int8" | "uint8" => 1,
                    "short" | "ushort" | "int16" | "uint16" => 2,
                    "int" | "uint" | "float" | "int32" | "uint32" | "float32" => 4,
                    "double" | "float64" => 8,
                    _ => return Err(bad("unknown property type")),
                };
                let axis = match *name {
                    "x" => Some(0),
                    "y" => Some(1),
                    "z" => Some(2),
                    "nx" => Some(3),
                    "ny" => Some(4),
                    "nz" => Some(5),
                    _ => None,
                };
                if let Some(axis) = axis {
                    fields[axis] = Some((offset, ty));
                }
                let channel = match *name {
                    "red" => Some(0),
                    "green" => Some(1),
                    "blue" => Some(2),
                    _ => None,
                };
                if let (Some(c), "uchar" | "uint8") = (channel, *ty) {
                    colours[c] = Some(offset);
                }
                offset += size;
            }
            _ => {}
        }
    }
    let n = vertices.ok_or_else(|| bad("no vertex element"))?;
    let stride = offset;
    let body = &bytes[end + 11..];
    if body.len() < n * stride {
        return Err(bad("PLY body shorter than its header says"));
    }
    let read = |record: &[u8], field: Option<(usize, &str)>| -> std::io::Result<f64> {
        let (at, ty) = field.ok_or_else(|| bad("vertex without x, y and z"))?;
        Ok(match ty {
            "float" | "float32" => {
                f32::from_le_bytes(record[at..at + 4].try_into().unwrap()) as f64
            }
            "double" | "float64" => f64::from_le_bytes(record[at..at + 8].try_into().unwrap()),
            _ => return Err(bad("x, y and z must be float or double")),
        })
    };
    let positions = (0..n)
        .map(|i| {
            let record = &body[i * stride..(i + 1) * stride];
            Ok([
                read(record, fields[0])?,
                read(record, fields[1])?,
                read(record, fields[2])?,
            ])
        })
        .collect::<std::io::Result<Vec<_>>>()?;
    let rgb = match colours {
        [Some(r), Some(g), Some(b)] => Some(
            (0..n)
                .map(|i| {
                    let record = &body[i * stride..(i + 1) * stride];
                    [record[r], record[g], record[b]]
                })
                .collect(),
        ),
        _ => None,
    };
    let normals = if fields[3..].iter().all(Option::is_some) {
        Some(
            (0..n)
                .map(|i| {
                    let record = &body[i * stride..(i + 1) * stride];
                    Ok([
                        read(record, fields[3])? as f32,
                        read(record, fields[4])? as f32,
                        read(record, fields[5])? as f32,
                    ])
                })
                .collect::<std::io::Result<Vec<_>>>()?,
        )
    } else {
        None
    };
    Ok(PlyCloud {
        positions,
        colours: rgb,
        normals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_back_written_positions() {
        let path = std::env::temp_dir().join(format!("visloc_ply_{}.ply", std::process::id()));
        let points = vec![
            FusedPoint {
                position: [1.0, 2.0, 3.5],
                normal: [0.0, 0.0, 1.0],
                color: [1, 2, 3],
            },
            FusedPoint {
                position: [-4.0, 5.25, 6.0],
                normal: [0.0, 1.0, 0.0],
                color: [4, 5, 6],
            },
        ];
        write_ply(&path, &points).unwrap();
        let back = read_ply_positions(&path).unwrap();
        assert_eq!(back, vec![[1.0, 2.0, 3.5], [-4.0, 5.25, 6.0]]);
        let (_, rgb) = read_ply_points(&path).unwrap();
        assert_eq!(rgb, Some(vec![[1, 2, 3], [4, 5, 6]]));
        let cloud = read_ply_cloud(&path).unwrap();
        assert_eq!(cloud.normals, Some(vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]));
        std::fs::remove_file(&path).ok();
    }
}
