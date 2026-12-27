//! Lens calibration, IMU and video frame times from a DJI Osmo 360 `.OSV`.
//!
//! The `.OSV` is an MP4 with two HEVC fisheye streams (one per lens) and a
//! metadata track of type `djmd`, one protobuf message per video frame. DJI
//! does not document it; the field numbers are the ones the open-source
//! decoders OpenOSV, osvcut and PanoForge agree on, checked on one Osmo 360
//! recording (firmware 10.00.25.29, schema `dvtm_oq101.proto`;
//! docs/osmo360.md). Read here:
//! - message 0, `2.6`: 24 calibration slots, two per set (the first video
//!   stream's lens, then the second's), [`OsvLens`];
//! - every message, `3.1.2`: the frame's timestamp in microseconds;
//! - `3.2.9` and `3.2.10`: the camera's attitude (`w x y z`) and
//!   accelerometer (g) at that frame;
//! - `3.3.2.1`: the frame's batch of attitudes at about 1 kHz, with the
//!   batch's own timestamp (microseconds, wrapping at 2³²).
//!
//! No raw gyro was found: [`OsvTelemetry::imu`] has the angular velocity
//! between successive 1 kHz attitudes, and the accelerometer, one sample per
//! video frame, interpolated to the same times. Only the metadata is read,
//! never the video.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use nalgebra::{Quaternion, UnitQuaternion, Vector3};

use crate::imu_csv::{ImuCsv, STANDARD_GRAVITY};

/// Larger `moov` boxes and metadata messages than these are taken as damage.
const MAX_MOOV: u64 = 1 << 30;
const MAX_SAMPLE: u64 = 1 << 24;

/// What [`read_osv_telemetry`] returns.
#[derive(Debug, Clone, PartialEq)]
pub struct OsvTelemetry {
    /// The camera's name in the metadata (e.g. "Osmo 360"), if found.
    pub camera: Option<String>,
    /// Seconds from the first video frame, rad/s and m/s², in the frame of
    /// the camera's attitude (see the module docs for what is measured).
    pub imu: ImuCsv,
    /// Each video frame's timestamp, seconds from the first.
    pub frame_times: Vec<f64>,
    /// The two lenses, in the order of the video streams.
    pub lenses: Vec<OsvLens>,
}

/// One lens's factory calibration, in the pixels of a `width x height`
/// image of the lens (3840 square on an Osmo 360).
///
/// The Kannala-Brandt model with five terms: a ray `theta` off the optical
/// axis lands `theta (1 + k1 theta² + … + k5 theta¹⁰)` focal lengths from
/// `(cx, cy)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OsvLens {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub radial: [f64; 5],
    pub width: f64,
    pub height: f64,
    /// Takes a direction in the camera body's frame to the lens's (x right,
    /// y down, z along the optical axis), where recorded.
    pub lens_from_body: Option<UnitQuaternion<f64>>,
}

/// The calibration in message 0.
#[derive(Debug, Clone, PartialEq)]
pub struct OsvCalibration {
    pub camera: Option<String>,
    pub lenses: Vec<OsvLens>,
    /// The camera's Lens Protection Mode setting (0: bare lenses). The
    /// calibration is the bare lenses' whatever it says.
    pub lens_mode: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum OsvError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{path}: no DJI 360 metadata: {message}")]
    Invalid { path: PathBuf, message: String },
}

/// Reads both lenses' calibration (message 0 only).
pub fn read_osv_calibration(path: &Path) -> Result<OsvCalibration, OsvError> {
    let mut track = MetadataTrack::open(path)?;
    let first = track.sample(0)?;
    parse_calibration(&first).map_err(|m| invalid(path, m))
}

/// Reads the calibration, the IMU and the frame times (every message).
pub fn read_osv_telemetry(path: &Path) -> Result<OsvTelemetry, OsvError> {
    let mut track = MetadataTrack::open(path)?;
    let mut calibration = None;
    let mut frames = Vec::with_capacity(track.samples.len());
    for i in 0..track.samples.len() {
        let sample = track.sample(i)?;
        if i == 0 {
            calibration = Some(parse_calibration(&sample).map_err(|m| invalid(path, m))?);
        }
        frames.push(
            parse_frame(&sample)
                .map_err(|m| invalid(path, format!("metadata of frame {i}: {m}")))?,
        );
    }
    let calibration = calibration.ok_or_else(|| invalid(path, "no metadata message".into()))?;
    let origin = frames[0].timestamp;
    Ok(OsvTelemetry {
        camera: calibration.camera,
        imu: imu_samples(&frames).map_err(|m| invalid(path, m))?,
        frame_times: frames
            .iter()
            .map(|f| seconds_since(f.timestamp, origin))
            .collect(),
        lenses: calibration.lenses,
    })
}

fn invalid(path: &Path, message: String) -> OsvError {
    OsvError::Invalid {
        path: path.to_path_buf(),
        message,
    }
}

fn seconds_since(us: u64, origin: u64) -> f64 {
    (i128::from(us) - i128::from(origin)) as f64 * 1e-6
}

// ---------------------------------------------------------------------------
// MP4
// ---------------------------------------------------------------------------

/// The file's first `djmd` track: where each of its samples is.
struct MetadataTrack {
    file: File,
    path: PathBuf,
    samples: Vec<(u64, u32)>,
}

impl MetadataTrack {
    fn open(path: &Path) -> Result<Self, OsvError> {
        let io = |source| OsvError::Io {
            path: path.to_path_buf(),
            source,
        };
        let mut file = File::open(path).map_err(io)?;
        let end = file.metadata().map_err(io)?.len();
        // The top-level boxes up to `moov`, read by their headers alone.
        let mut at = 0u64;
        let moov = loop {
            if end - at < 8 {
                return Err(invalid(path, "no moov box (not an MP4, or cut off)".into()));
            }
            file.seek(SeekFrom::Start(at)).map_err(io)?;
            let mut head = [0u8; 16];
            let have = (end - at).min(16) as usize;
            file.read_exact(&mut head[..have]).map_err(io)?;
            let (kind, header, size) = box_header(&head[..have], end - at)
                .ok_or_else(|| invalid(path, format!("bad MP4 box at byte {at}")))?;
            if &kind == b"moov" {
                if size > MAX_MOOV {
                    return Err(invalid(path, format!("moov box of {size} bytes")));
                }
                let mut data = vec![0u8; (size - header) as usize];
                file.seek(SeekFrom::Start(at + header)).map_err(io)?;
                file.read_exact(&mut data).map_err(io)?;
                break data;
            }
            at += size;
        };
        let samples = children(&moov)
            .filter(|(kind, _)| kind == b"trak")
            .find_map(|(_, trak)| {
                let table = descend(trak, &[b"mdia", b"minf", b"stbl"])?;
                let stsd = descend(table, &[b"stsd"])?;
                // Version/flags, entry count, then the first entry's size, type.
                (stsd.get(12..16)? == b"djmd").then(|| sample_table(table))
            })
            .ok_or_else(|| invalid(path, "no djmd track".into()))?
            .ok_or_else(|| invalid(path, "damaged djmd sample table".into()))?;
        if samples.is_empty() {
            return Err(invalid(path, "empty djmd track".into()));
        }
        Ok(Self {
            file,
            path: path.to_path_buf(),
            samples,
        })
    }

    fn sample(&mut self, i: usize) -> Result<Vec<u8>, OsvError> {
        let (offset, size) = self.samples[i];
        if u64::from(size) > MAX_SAMPLE {
            return Err(invalid(&self.path, format!("djmd sample of {size} bytes")));
        }
        let mut data = vec![0u8; size as usize];
        self.file
            .seek(SeekFrom::Start(offset))
            .and_then(|_| self.file.read_exact(&mut data))
            .map_err(|source| OsvError::Io {
                path: self.path.clone(),
                source,
            })?;
        Ok(data)
    }
}

/// A box's type, header length and whole size, `room` bytes being left.
fn box_header(b: &[u8], room: u64) -> Option<([u8; 4], u64, u64)> {
    let kind = b.get(4..8)?.try_into().ok()?;
    let (header, size) = match be32(b, 0)? {
        0 => (8, room),
        1 => (16, u64::from_be_bytes(b.get(8..16)?.try_into().ok()?)),
        n => (8, u64::from(n)),
    };
    (size >= header && size <= room).then_some((kind, header, size))
}

fn children(mut b: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let (kind, header, size) = box_header(b, b.len() as u64)?;
        let data = &b[header as usize..size as usize];
        b = &b[size as usize..];
        Some((kind, data))
    })
}

fn descend<'a>(b: &'a [u8], path: &[&[u8; 4]]) -> Option<&'a [u8]> {
    path.iter().try_fold(b, |b, name| {
        children(b).find(|(kind, _)| kind == *name).map(|(_, d)| d)
    })
}

fn be32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// Every sample's offset in the file and size, from a `stbl`.
fn sample_table(stbl: &[u8]) -> Option<Vec<(u64, u32)>> {
    // Every table: version/flags, then its fields; `stsz` has a common size
    // before its count.
    let stsz = descend(stbl, &[b"stsz"])?;
    let (common, count) = (be32(stsz, 4)?, be32(stsz, 8)? as usize);
    // A common size leaves no table to bound the count by.
    if count > 100_000_000 {
        return None;
    }
    let size = |i: usize| match common {
        0 => be32(stsz, 12 + 4 * i),
        n => Some(n),
    };
    let chunk_offset = |i: usize| -> Option<u64> {
        if let Some(t) = descend(stbl, &[b"stco"]) {
            return be32(t, 8 + 4 * i).map(u64::from);
        }
        let at = 8 + 8 * i;
        let t = descend(stbl, &[b"co64"])?;
        Some(u64::from_be_bytes(t.get(at..at + 8)?.try_into().ok()?))
    };
    // `stsc` runs: first chunk (from 1), samples per chunk, description.
    let stsc = descend(stbl, &[b"stsc"])?;
    let runs: Vec<(usize, usize)> = (0..be32(stsc, 4)? as usize)
        .map(|r| {
            Some((
                be32(stsc, 8 + 12 * r)? as usize,
                be32(stsc, 12 + 12 * r)? as usize,
            ))
        })
        .collect::<Option<_>>()?;
    let mut out = Vec::new();
    let (mut chunk, mut run) = (0, 0);
    while out.len() < count {
        while runs.get(run + 1).is_some_and(|r| r.0 <= chunk + 1) {
            run += 1;
        }
        let per_chunk = runs.get(run)?.1;
        if per_chunk == 0 {
            return None;
        }
        let mut offset = chunk_offset(chunk)?;
        for _ in 0..per_chunk.min(count - out.len()) {
            let n = size(out.len())?;
            out.push((offset, n));
            offset = offset.checked_add(u64::from(n))?;
        }
        chunk += 1;
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Protobuf
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum Value<'a> {
    Varint(u64),
    Fixed32([u8; 4]),
    Fixed64,
    Bytes(&'a [u8]),
}

/// A message's fields in file order. Fields it does not know are kept.
struct Message<'a>(Vec<(u64, Value<'a>)>);

impl<'a> Message<'a> {
    fn parse(mut b: &'a [u8]) -> Option<Self> {
        let mut fields = Vec::new();
        while !b.is_empty() {
            let key = varint(&mut b)?;
            let value = match key & 7 {
                0 => Value::Varint(varint(&mut b)?),
                1 => {
                    take(&mut b, 8)?;
                    Value::Fixed64
                }
                2 => {
                    let n = varint(&mut b)?;
                    Value::Bytes(take(&mut b, usize::try_from(n).ok()?)?)
                }
                5 => Value::Fixed32(take(&mut b, 4)?.try_into().ok()?),
                _ => return None,
            };
            fields.push((key >> 3, value));
        }
        Some(Self(fields))
    }

    fn all(&self, field: u64) -> impl Iterator<Item = Value<'a>> + '_ {
        self.0
            .iter()
            .filter(move |(f, _)| *f == field)
            .map(|(_, v)| *v)
    }

    fn bytes(&self, field: u64) -> Option<&'a [u8]> {
        self.all(field).find_map(|v| match v {
            Value::Bytes(b) => Some(b),
            _ => None,
        })
    }

    /// The message nested at `path`.
    fn at(&self, path: &[u64]) -> Option<Message<'a>> {
        let (first, rest) = path.split_first()?;
        let inner = Message::parse(self.bytes(*first)?)?;
        if rest.is_empty() {
            Some(inner)
        } else {
            inner.at(rest)
        }
    }

    /// A float field; zero when absent, as proto3 leaves zeros out.
    fn float(&self, field: u64) -> f64 {
        self.all(field)
            .find_map(|v| match v {
                Value::Fixed32(b) => Some(f64::from(f32::from_le_bytes(b))),
                // A single-element packed list.
                Value::Bytes(b) => Some(f64::from(f32::from_le_bytes(b.try_into().ok()?))),
                _ => None,
            })
            .unwrap_or(0.0)
    }

    fn uint(&self, field: u64) -> Option<u64> {
        self.all(field).find_map(|v| match v {
            Value::Varint(n) => Some(n),
            _ => None,
        })
    }

    /// Fields 1 to 4 as `w x y z`; `None` unless about unit length.
    fn quaternion(&self) -> Option<UnitQuaternion<f64>> {
        let q = Quaternion::new(self.float(1), self.float(2), self.float(3), self.float(4));
        ((q.norm() - 1.0).abs() < 0.01).then(|| UnitQuaternion::from_quaternion(q))
    }
}

fn take<'a>(b: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    if n > b.len() {
        return None;
    }
    let (head, tail) = b.split_at(n);
    *b = tail;
    Some(head)
}

fn varint(b: &mut &[u8]) -> Option<u64> {
    let mut out = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = take(b, 1)?[0];
        out |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(out);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

/// The calibration sets, as (first stream's slot, second stream's), best
/// first: refined, refined for far things, and as designed. The camera
/// leaves the sets it has no numbers for zeroed.
const LENS_SLOTS: [(u64, u64); 3] = [(1, 2), (3, 4), (11, 12)];

fn parse_calibration(sample: &[u8]) -> Result<OsvCalibration, String> {
    let message = Message::parse(sample).ok_or("damaged metadata message")?;
    let camera = message
        .at(&[1, 1])
        .and_then(|h| Some(String::from_utf8_lossy(h.bytes(10)?).into_owned()));
    let stream = message.at(&[2]).ok_or("no stream metadata")?;
    let slots = stream
        .at(&[6])
        .ok_or("no lens calibration (decoded for the Osmo 360's layout)")?;
    let lens = |slot: u64| parse_lens(&slots.at(&[slot])?);
    let lenses = LENS_SLOTS
        .iter()
        .find_map(|&(a, b)| Some(vec![lens(a)?, lens(b)?]))
        .ok_or("no lens calibration (decoded for the Osmo 360's layout)")?;
    Ok(OsvCalibration {
        camera,
        lenses,
        lens_mode: stream.at(&[7]).and_then(|m| m.uint(1)).unwrap_or(0),
    })
}

/// A calibration slot, `None` if it is zeroed or makes no sense.
fn parse_lens(m: &Message) -> Option<OsvLens> {
    let lens = OsvLens {
        fx: m.float(1),
        fy: m.float(2),
        cx: m.float(3),
        cy: m.float(4),
        // Field 9 is another model's; the fifth term follows the angles.
        radial: [5, 6, 7, 8, 15].map(|f| m.float(f)),
        width: m.float(10),
        height: m.float(11),
        lens_from_body: m.at(&[28]).and_then(|q| q.quaternion()),
    };
    let finite = lens.radial.iter().all(|k| k.is_finite());
    let inside = |c: f64, side: f64| c > 0.0 && c < side;
    (finite
        && lens.fx > 0.0
        && lens.fy > 0.0
        && lens.fx.is_finite()
        && lens.fy.is_finite()
        && lens.width.is_finite()
        && lens.height.is_finite()
        && inside(lens.cx, lens.width)
        && inside(lens.cy, lens.height))
    .then_some(lens)
}

/// One video frame's part of the IMU log.
struct Frame {
    /// Microseconds since the camera's start.
    timestamp: u64,
    attitude: Option<UnitQuaternion<f64>>,
    /// In g.
    accel: Option<Vector3<f64>>,
    /// The batch's clock (microseconds, wrapping) and its attitudes.
    batch: Option<(u32, Vec<UnitQuaternion<f64>>)>,
}

fn parse_frame(sample: &[u8]) -> Result<Frame, String> {
    let message = Message::parse(sample).ok_or("damaged message")?;
    let frame = message.at(&[3]).ok_or("no frame metadata")?;
    let timestamp = frame
        .at(&[1])
        .and_then(|h| h.uint(2))
        .ok_or("no timestamp")?;
    let batch = frame.at(&[3, 2, 1]).and_then(|b| {
        let attitudes: Option<Vec<_>> = b
            .all(3)
            .map(|v| match v {
                Value::Bytes(q) => Message::parse(q)?.quaternion(),
                _ => None,
            })
            .collect();
        let attitudes = attitudes.filter(|a| !a.is_empty())?;
        Some((b.uint(1)? as u32, attitudes))
    });
    Ok(Frame {
        timestamp,
        attitude: frame.at(&[2, 9]).and_then(|q| q.quaternion()),
        accel: frame
            .at(&[2, 10])
            .map(|a| Vector3::new(a.float(2), a.float(3), a.float(4)))
            .filter(|a| a.iter().all(|x| x.is_finite()) && a.norm() > 0.0),
        batch,
    })
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied()
}

/// The angular velocity between successive attitudes, in the later clock
/// tick's middle, and the accelerometer interpolated there.
///
/// A batch's attitudes are evenly spaced from its timestamp. The frame's own
/// attitude is one of them, and is taken to be the one at the frame's
/// timestamp: that places the batches' clock on the frames'.
fn imu_samples(frames: &[Frame]) -> Result<ImuCsv, String> {
    let origin = frames.first().ok_or("no frames")?.timestamp;
    // The batches' clock, unwrapped.
    let mut batches: Vec<(f64, &Frame, &[UnitQuaternion<f64>])> = Vec::new();
    let mut last: Option<(u32, f64)> = None;
    for frame in frames {
        let Some((tick, attitudes)) = &frame.batch else {
            continue;
        };
        let ticks = last.map_or(0.0, |(t, at)| at + f64::from(tick.wrapping_sub(t) as i32));
        last = Some((*tick, ticks));
        batches.push((ticks, frame, attitudes));
    }
    let spacing = median(
        batches
            .windows(2)
            .map(|w| (w[1].0 - w[0].0) / w[0].2.len() as f64)
            .collect(),
    )
    .filter(|s| *s > 0.0)
    .ok_or("no IMU attitudes")?;
    // From the batches' clock to seconds since the first frame.
    let shift = median(
        batches
            .iter()
            .filter_map(|(ticks, frame, attitudes)| {
                let own = frame.attitude?;
                let i = attitudes
                    .iter()
                    .position(|q| (q.coords - own.coords).norm() < 1e-6)?;
                Some(seconds_since(frame.timestamp, origin) * 1e6 - (ticks + i as f64 * spacing))
            })
            .collect(),
    )
    .ok_or("no frame's attitude is in its IMU batch")?;
    let accel: Vec<(f64, Vector3<f64>)> = frames
        .iter()
        .filter_map(|f| {
            Some((
                seconds_since(f.timestamp, origin),
                f.accel? * STANDARD_GRAVITY,
            ))
        })
        .collect();
    if accel.is_empty() {
        return Err("no accelerometer samples".into());
    }

    let mut out = ImuCsv::default();
    let mut previous: Option<(f64, UnitQuaternion<f64>)> = None;
    let mut next = 0;
    for (ticks, _, attitudes) in &batches {
        for (i, q) in attitudes.iter().enumerate() {
            let t = (ticks + i as f64 * spacing + shift) * 1e-6;
            if let Some((t0, q0)) = previous {
                let dt = t - t0;
                // The clocks' jitter can bring two batches together.
                if dt < 0.5e-6 * spacing {
                    continue;
                }
                let at = 0.5 * (t0 + t);
                while next < accel.len() && accel[next].0 < at {
                    next += 1;
                }
                let a = match (next.checked_sub(1).map(|i| accel[i]), accel.get(next)) {
                    (Some((ta, a)), Some(&(tb, b))) => a + (b - a) * ((at - ta) / (tb - ta)),
                    (Some((_, a)), None) => a,
                    (None, Some(&(_, b))) => b,
                    (None, None) => unreachable!("accel is not empty"),
                };
                out.time.push(at);
                out.gyro.push((q0.inverse() * q).scaled_axis() / dt);
                out.accel.push(a);
            }
            previous = Some((t, *q));
        }
    }
    if out.time.is_empty() {
        return Err("no IMU attitudes".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_varint(out: &mut Vec<u8>, mut n: u64) {
        while n >= 0x80 {
            out.push(n as u8 | 0x80);
            n >>= 7;
        }
        out.push(n as u8);
    }

    fn uint(field: u64, n: u64) -> Vec<u8> {
        let mut out = Vec::new();
        put_varint(&mut out, field << 3);
        put_varint(&mut out, n);
        out
    }

    fn float(field: u64, x: f64) -> Vec<u8> {
        let mut out = Vec::new();
        put_varint(&mut out, field << 3 | 5);
        out.extend((x as f32).to_le_bytes());
        out
    }

    fn message(field: u64, parts: &[Vec<u8>]) -> Vec<u8> {
        let data = parts.concat();
        let mut out = Vec::new();
        put_varint(&mut out, field << 3 | 2);
        put_varint(&mut out, data.len() as u64);
        out.extend(data);
        out
    }

    fn floats(first: u64, v: &[f64]) -> Vec<Vec<u8>> {
        (first..).zip(v).map(|(f, &x)| float(f, x)).collect()
    }

    fn quaternion(field: u64, q: &UnitQuaternion<f64>) -> Vec<u8> {
        message(field, &floats(1, &[q.w, q.i, q.j, q.k]))
    }

    fn lens(field: u64, f: f64) -> Vec<u8> {
        let mut parts = floats(1, &[f, f + 1.0, 1914.0, 1913.0, 0.07, -0.02, 0.017, -0.009]);
        parts.extend([float(10, 3840.0), float(11, 3840.0), float(15, 0.00125)]);
        parts.push(quaternion(28, &UnitQuaternion::identity()));
        message(field, &parts)
    }

    /// The motion the synthetic log records: a constant turn.
    const TURN: [f64; 3] = [0.3, -0.2, 0.5];
    const SPACING_US: f64 = 1000.0;
    const START_US: u64 = 8_000_000_000;

    fn attitude(us: f64) -> UnitQuaternion<f64> {
        UnitQuaternion::from_scaled_axis(Vector3::from(TURN) * us * 1e-6)
    }

    /// Frame `i` at 100 fps: ten attitudes, the third at the frame's time.
    fn frame(i: u64) -> Vec<u8> {
        let us = i * 10_000;
        let first = us as f64 - 2.0 * SPACING_US;
        // The batches run on a clock of their own, about to wrap.
        let tick = (u32::MAX - 25_000).wrapping_add(us as u32);
        let mut batch = vec![uint(1, u64::from(tick))];
        batch.extend((0..10).map(|k| quaternion(3, &attitude(first + k as f64 * SPACING_US))));
        message(
            3,
            &[
                message(1, &[uint(1, 2 * i), uint(2, START_US + us)]),
                message(
                    2,
                    &[
                        quaternion(9, &attitude(us as f64)),
                        message(10, &floats(2, &[0.01 * i as f64, 0.0, -1.0])),
                    ],
                ),
                message(3, &[message(2, &[message(1, &batch)])]),
            ],
        )
    }

    fn header(slots: &[Vec<u8>]) -> Vec<u8> {
        [
            message(1, &[message(1, &[message(10, &[b"Osmo 360".to_vec()])])]),
            message(2, &[message(6, slots), message(7, &[])]),
        ]
        .concat()
    }

    fn mp4_box(kind: &[u8; 4], parts: &[Vec<u8>]) -> Vec<u8> {
        let data = parts.concat();
        let mut out = (data.len() as u32 + 8).to_be_bytes().to_vec();
        out.extend(kind);
        out.extend(data);
        out
    }

    fn table(kind: &[u8; 4], v: &[u32]) -> Vec<u8> {
        let mut data = vec![0u8; 4];
        v.iter().for_each(|x| data.extend(x.to_be_bytes()));
        mp4_box(kind, &[data])
    }

    fn track(format: &[u8; 4], tables: &[Vec<u8>]) -> Vec<u8> {
        let mut stsd = vec![0, 0, 0, 0, 0, 0, 0, 1];
        stsd.extend(mp4_box(format, &[vec![0; 8]]));
        let stbl = [vec![mp4_box(b"stsd", &[stsd])], tables.to_vec()].concat();
        let minf = mp4_box(b"minf", &[mp4_box(b"stbl", &stbl)]);
        mp4_box(b"trak", &[mp4_box(b"mdia", &[minf])])
    }

    /// An MP4 with a video track and a `djmd` track of `samples`, two to
    /// the first chunk and one to each later one, with junk between chunks.
    fn mp4(samples: &[Vec<u8>]) -> Vec<u8> {
        let ftyp = mp4_box(b"ftyp", &[b"isom".to_vec()]);
        let mut data = Vec::new();
        let mut chunks = Vec::new();
        for (i, s) in samples.iter().enumerate() {
            if i != 1 {
                data.extend([0xaa; 7]);
                chunks.push((ftyp.len() + 8 + data.len()) as u32);
            }
            data.extend(s);
        }
        let mut stsz = vec![0, samples.len() as u32];
        stsz.extend(samples.iter().map(|s| s.len() as u32));
        let mut stco = vec![chunks.len() as u32];
        stco.extend(chunks);
        let tables = [
            table(b"stsz", &stsz),
            table(b"stsc", &[2, 1, 2, 1, 2, 1, 1]),
            table(b"stco", &stco),
        ];
        let moov = mp4_box(b"moov", &[track(b"hvc1", &[]), track(b"djmd", &tables)]);
        [ftyp, mp4_box(b"mdat", &[data]), moov].concat()
    }

    fn with_file<T>(name: &str, data: &[u8], f: impl FnOnce(&Path) -> T) -> T {
        let path = std::env::temp_dir().join(format!("osv_{name}_{}.OSV", std::process::id()));
        std::fs::write(&path, data).unwrap();
        let out = f(&path);
        std::fs::remove_file(&path).unwrap();
        out
    }

    fn recording(slots: &[Vec<u8>]) -> Vec<u8> {
        let mut samples: Vec<Vec<u8>> = (0..12).map(frame).collect();
        samples[0] = [header(slots), frame(0)].concat();
        mp4(&samples)
    }

    #[test]
    fn reads_the_lenses_and_the_imu() {
        let file = recording(&[lens(1, 1049.0), lens(2, 1051.0), lens(11, 1.0)]);
        let t = with_file("full", &file, |p| read_osv_telemetry(p).unwrap());
        assert_eq!(t.camera.as_deref(), Some("Osmo 360"));
        assert_eq!(t.lenses.len(), 2);
        assert_eq!((t.lenses[0].fx, t.lenses[0].fy), (1049.0, 1050.0));
        assert_eq!((t.lenses[1].fx, t.lenses[1].width), (1051.0, 3840.0));
        assert!((t.lenses[0].radial[4] - 0.00125).abs() < 1e-9);
        assert!(t.lenses[0].lens_from_body.is_some());

        assert_eq!(t.frame_times.len(), 12);
        assert!((t.frame_times[11] - 0.11).abs() < 1e-12);

        // 120 attitudes, across the batches and the clock's wrap: 119 turns,
        // the first between 2 and 1 ms before the first frame.
        assert_eq!(t.imu.time.len(), 119);
        assert!((t.imu.time[0] + 0.0015).abs() < 1e-9, "{}", t.imu.time[0]);
        for w in t.imu.time.windows(2) {
            assert!((w[1] - w[0] - 0.001).abs() < 1e-9);
        }
        for g in &t.imu.gyro {
            assert!((g - Vector3::from(TURN)).norm() < 1e-3, "{g}");
        }
        // The accelerometer: held before the first frame, linear between.
        let g = STANDARD_GRAVITY;
        assert!((t.imu.accel[0] - Vector3::new(0.0, 0.0, -g)).norm() < 1e-6);
        let i = t.imu.time.iter().position(|x| (x - 0.0145).abs() < 1e-9);
        let a = t.imu.accel[i.unwrap()];
        assert!((a.x - 0.0145 * g).abs() < 1e-6, "{a}");
    }

    #[test]
    fn falls_back_to_a_calibration_with_numbers() {
        let zeroed = |field| message(field, &floats(1, &[0.0; 8]));
        let file = recording(&[zeroed(1), zeroed(2), lens(11, 1000.0), lens(12, 1002.0)]);
        let c = with_file("slots", &file, |p| read_osv_calibration(p).unwrap());
        assert_eq!((c.lenses[0].fx, c.lenses[1].fx), (1000.0, 1002.0));
        assert_eq!(c.lens_mode, 0);
        let none = recording(&[zeroed(1), zeroed(2)]);
        let e = with_file("zeroed", &none, |p| read_osv_calibration(p).unwrap_err());
        assert!(e.to_string().contains("no lens calibration"), "{e}");
    }

    #[test]
    fn rejects_other_and_damaged_files() {
        let whole = recording(&[lens(1, 1049.0), lens(2, 1051.0)]);
        let error = |name: &str, data: &[u8]| {
            with_file(name, data, |p| read_osv_telemetry(p).unwrap_err()).to_string()
        };
        assert!(error("junk", &[1u8; 500]).contains("bad MP4 box"));
        assert!(error("empty", &[]).contains("no moov"));
        let video = mp4_box(b"moov", &[track(b"hvc1", &[])]);
        assert!(error("video", &video).contains("no djmd track"));
        // Cut anywhere, it is an error, not a panic.
        for end in (0..whole.len()).step_by(97) {
            error("cut", &whole[..end]);
        }
        // So is any damaged byte, where it is an error at all.
        with_file("damaged", &whole, |p| {
            for i in (0..whole.len()).step_by(13) {
                let mut data = whole.clone();
                data[i] ^= 0xff;
                std::fs::write(p, &data).unwrap();
                let _ = read_osv_telemetry(p);
            }
        });
    }
}
