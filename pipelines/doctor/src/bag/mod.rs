//! rosbag2 recordings: MCAP and sqlite3 files, read without ROS.

mod cdr;
mod image;
mod mcap;
mod sqlite;

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nalgebra::Vector3;
use visloc_core::types::{Camera, CameraModel};
use visloc_vision::optical_flow::GrayImage;

use crate::calibration::CameraCalibration;
use crate::recording::{CameraStream, ImageSource, ImuSample, Recording, RecordingError};
use cdr::Cdr;

const IMAGE: &str = "sensor_msgs/msg/Image";
const COMPRESSED: &str = "sensor_msgs/msg/CompressedImage";
const IMU: &str = "sensor_msgs/msg/Imu";
const CAMERA_INFO: &str = "sensor_msgs/msg/CameraInfo";

/// Which topics to read from a bag. Empty: decide from their types and names.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TopicSelection {
    /// `cam0`, `cam1`, ... in this order.
    pub images: Vec<String>,
    /// One IMU topic, or the gyroscope's and the accelerometer's.
    pub imu: Vec<String>,
    /// Image topics to use if the bag has all of them, such as the ones a
    /// Kalibr result names.
    pub preferred_images: Vec<String>,
}

/// Where a message's bytes are.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Location {
    Mcap(mcap::Location),
    Sqlite(crate::sqlite::Location),
}

/// One image in a bag.
#[derive(Debug, Clone, PartialEq)]
pub struct BagImage {
    file: Arc<PathBuf>,
    location: Location,
    compressed: bool,
}

#[derive(Debug, Clone)]
struct Message {
    /// When the recorder got it, nanoseconds.
    received: i64,
    /// The first bytes: all of a small message.
    head: Vec<u8>,
    file: Arc<PathBuf>,
    location: Location,
}

#[derive(Debug, Clone, Default)]
struct Topic {
    name: String,
    kind: String,
    encoding: String,
    messages: Vec<Message>,
}

/// Bytes kept of each message while scanning: more than a whole `Imu` or
/// `CameraInfo`, and an image's header.
const HEAD: usize = 1024;

const ZSTD: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

/// What a file's scan gives.
#[derive(Default)]
struct Scan {
    topics: Vec<Topic>,
    /// The file ends early or is damaged.
    truncated: bool,
}

impl Scan {
    fn topic(&mut self, name: &str, kind: &str, encoding: &str) -> usize {
        if let Some(i) = self.topics.iter().position(|t| t.name == name) {
            return i;
        }
        self.topics.push(Topic {
            name: name.into(),
            kind: kind.into(),
            encoding: encoding.into(),
            messages: Vec::new(),
        });
        self.topics.len() - 1
    }
}

fn wanted(kind: &str) -> bool {
    [IMAGE, COMPRESSED, IMU, CAMERA_INFO].contains(&kind)
}

fn bag_error(path: &Path, message: impl Into<String>) -> RecordingError {
    RecordingError::Bag {
        path: path.to_path_buf(),
        message: message.into(),
    }
}

/// The bag's files, if `path` is a bag: a `.mcap` or `.db3` file, or a
/// directory with some.
pub(crate) fn files(path: &Path) -> Option<Vec<PathBuf>> {
    let is_bag = |p: &Path| {
        let name = p.to_string_lossy();
        [".mcap", ".db3", ".mcap.zstd", ".db3.zstd", ".bag"]
            .iter()
            .any(|end| name.ends_with(end))
    };
    if path.is_file() {
        return is_bag(path).then(|| vec![path.to_path_buf()]);
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(path)
        .ok()?
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|p| is_bag(p))
        .collect();
    // rosbag2 numbers a split bag's files `_0`, `_1`, ... `_10`.
    files.sort_by_key(|p| {
        let stem = p.file_stem().unwrap_or_default().to_string_lossy();
        let number = stem.rsplit('_').next().and_then(|n| n.parse::<u64>().ok());
        (number, p.clone())
    });
    (!files.is_empty()).then_some(files)
}

pub(crate) fn open(
    path: &Path,
    files: &[PathBuf],
    selection: &TopicSelection,
) -> Result<Recording, RecordingError> {
    let mut all = Scan::default();
    for file in files {
        let io = |error: io::Error| bag_error(file, error.to_string());
        let shared = Arc::new(file.clone());
        let mut magic = [0; 16];
        let mut handle = File::open(file).map_err(io)?;
        let read = read_up_to(&mut handle, &mut magic).map_err(io)?;
        let scan = if magic.starts_with(&mcap::MAGIC) {
            mcap::scan(&shared).map_err(io)?
        } else if magic.starts_with(crate::sqlite::MAGIC) {
            let wal = PathBuf::from(format!("{}-wal", file.display()));
            if wal.metadata().is_ok_and(|m| m.len() > 0) {
                return Err(bag_error(
                    file,
                    "the recording was not closed: its last part is still in the -wal file. \
                     Fold it in with: sqlite3 FILE 'PRAGMA wal_checkpoint(TRUNCATE)'",
                ));
            }
            sqlite::scan(&shared).map_err(io)?
        } else if magic.starts_with(&ZSTD) {
            return Err(bag_error(
                file,
                "the whole file is compressed: unpack it with `zstd -d` first",
            ));
        } else if magic.starts_with(b"#ROSBAG V2.0") {
            return Err(bag_error(
                file,
                "a ROS 1 bag: convert it first, without ROS: pip install rosbags && \
                 rosbags-convert --src FILE --dst DIRECTORY",
            ));
        } else if read == 0 {
            return Err(bag_error(file, "the file is empty"));
        } else {
            return Err(bag_error(file, "neither an MCAP nor a sqlite3 file"));
        };
        all.truncated |= scan.truncated;
        for topic in scan.topics {
            let i = all.topic(&topic.name, &topic.kind, &topic.encoding);
            all.topics[i].messages.extend(topic.messages);
        }
    }
    build(path, all, selection)
}

fn build(path: &Path, scan: Scan, selection: &TopicSelection) -> Result<Recording, RecordingError> {
    let topics = scan.topics;
    let find = |name: &str| topics.iter().find(|t| t.name == name);
    let listing = || {
        let lines: Vec<String> = topics
            .iter()
            .filter(|t| t.kind == IMAGE || t.kind == COMPRESSED || t.kind == IMU)
            .map(|t| {
                let kind = t.kind.rsplit('/').next().unwrap_or_default();
                format!("  {} ({kind}, {} messages)", t.name, t.messages.len())
            })
            .collect();
        if lines.is_empty() {
            "The bag has no Image, CompressedImage or Imu topic.".to_string()
        } else {
            format!("The bag has:\n{}", lines.join("\n"))
        }
    };
    let chosen = |names: &[String], kinds: &[&str]| {
        names
            .iter()
            .map(|name| {
                find(name)
                    .filter(|t| kinds.contains(&t.kind.as_str()))
                    .ok_or_else(|| {
                        bag_error(path, format!("no usable topic {name}. {}", listing()))
                    })
            })
            .collect::<Result<Vec<_>, _>>()
    };

    let images = if !selection.images.is_empty() {
        chosen(&selection.images, &[IMAGE, COMPRESSED])?
    } else {
        pick_images(&topics, &selection.preferred_images).ok_or_else(|| {
            bag_error(
                path,
                format!(
                    "choose the camera with --image-topic (twice for stereo, cam0 first). {}",
                    listing()
                ),
            )
        })?
    };
    let imu = if !selection.imu.is_empty() {
        chosen(&selection.imu, &[IMU])?
    } else {
        pick_imu(&topics).ok_or_else(|| {
            bag_error(
                path,
                format!("choose the IMU with --imu-topic. {}", listing()),
            )
        })?
    };
    for topic in images.iter().chain(&imu) {
        if topic.encoding != "cdr" {
            return Err(bag_error(
                path,
                format!(
                    "{} is encoded as '{}', not as ROS 2's 'cdr'",
                    topic.name, topic.encoding
                ),
            ));
        }
        if topic.messages.iter().any(|m| m.head.starts_with(&ZSTD)) {
            return Err(bag_error(
                path,
                "rosbag2 compressed every message by itself: unpack them with `ros2 bag convert`, \
                 or record with the MCAP storage's own compression",
            ));
        }
    }

    let mut out = Recording {
        root: path.to_path_buf(),
        truncated: scan.truncated,
        ..Default::default()
    };
    for (index, topic) in images.iter().enumerate() {
        let (timestamps, unstamped) = stamps(topic);
        if unstamped {
            out.unstamped.push(topic.name.clone());
        }
        out.cameras.push(CameraStream {
            name: format!("cam{index}"),
            topic: topic.name.clone(),
            timestamps,
            images: topic
                .messages
                .iter()
                .map(|m| {
                    ImageSource::Bag(BagImage {
                        file: m.file.clone(),
                        location: m.location.clone(),
                        compressed: topic.kind == COMPRESSED,
                    })
                })
                .collect(),
            info: find(&info_topic(&topic.name))
                .and_then(|t| t.messages.first())
                .and_then(|m| camera_info(&m.head, index, &topic.name)),
        });
    }
    let mut streams = Vec::new();
    for topic in &imu {
        let (timestamps, unstamped) = stamps(topic);
        if unstamped {
            out.unstamped.push(topic.name.clone());
        }
        out.imu_topics.push(topic.name.clone());
        let samples: Vec<ImuSample> = topic
            .messages
            .iter()
            .zip(timestamps)
            .filter_map(|(m, timestamp)| imu_sample(&m.head, timestamp))
            .collect();
        streams.push(samples);
    }
    match streams.len() {
        0 => {}
        1 => out.imu = streams.remove(0),
        2 => {
            let accel = streams.remove(1);
            out.imu = join(&streams[0], &accel);
            out.accel_timestamps = accel.iter().map(|s| s.timestamp).collect();
        }
        _ => {
            return Err(bag_error(
                path,
                "give one --imu-topic, or two: the gyroscope's and the accelerometer's",
            ))
        }
    }
    Ok(out)
}

/// The messages' own capture times, or the recorder's when they carry none.
fn stamps(topic: &Topic) -> (Vec<i64>, bool) {
    let own: Vec<i64> = topic
        .messages
        .iter()
        .map(|m| Cdr::new(&m.head).and_then(|mut c| c.header()).unwrap_or(0))
        .collect();
    if !own.is_empty() && own.iter().all(|&t| t == 0) {
        (topic.messages.iter().map(|m| m.received).collect(), true)
    } else {
        (own, false)
    }
}

fn base(name: &str) -> &str {
    name.strip_suffix("/compressed").unwrap_or(name)
}

/// Two topics that differ only in `words`, such as `left` and `right`.
fn differ_by(a: &str, b: &str, words: &[(&str, &str)]) -> bool {
    words
        .iter()
        .any(|(first, second)| a != b && a.contains(first) && a.replace(first, second) == b)
}

fn pick_images<'a>(topics: &'a [Topic], preferred: &[String]) -> Option<Vec<&'a Topic>> {
    let mut candidates: Vec<&Topic> = topics
        .iter()
        .filter(|t| (t.kind == IMAGE || t.kind == COMPRESSED) && !t.messages.is_empty())
        .filter(|t| {
            let name = t.name.to_lowercase();
            !["depth", "disparity", "mask", "debug"]
                .iter()
                .any(|word| name.contains(word))
        })
        .collect();
    // Raw images before their own compressed copies.
    candidates.sort_by_key(|t| (base(&t.name), t.kind == COMPRESSED));
    candidates.dedup_by_key(|t| base(&t.name));
    let named: Option<Vec<&Topic>> = preferred
        .iter()
        .map(|name| {
            candidates
                .iter()
                .copied()
                .find(|t| base(&t.name) == base(name))
        })
        .collect();
    if let Some(named) = named.filter(|n| !n.is_empty()) {
        return Some(named);
    }
    if candidates.len() < 2 {
        return (candidates.len() == 1).then_some(candidates);
    }
    let words = [("left", "right"), ("0", "1"), ("1", "2")];
    let mut pairs = Vec::new();
    for a in &candidates {
        for b in &candidates {
            if differ_by(base(&a.name), base(&b.name), &words) {
                pairs.push(vec![*a, *b]);
            }
        }
    }
    (pairs.len() == 1).then(|| pairs.remove(0))
}

/// `None` when it is not clear; empty without any.
fn pick_imu(topics: &[Topic]) -> Option<Vec<&Topic>> {
    let candidates: Vec<&Topic> = topics
        .iter()
        .filter(|t| t.kind == IMU && !t.messages.is_empty())
        .collect();
    match candidates[..] {
        [] | [_] => Some(candidates),
        [a, b] if differ_by(&a.name, &b.name, &[("gyro", "accel")]) => Some(vec![a, b]),
        [a, b] if differ_by(&b.name, &a.name, &[("gyro", "accel")]) => Some(vec![b, a]),
        _ => None,
    }
}

fn info_topic(image: &str) -> String {
    let parent = base(image).rsplit_once('/').map_or("", |(p, _)| p);
    format!("{parent}/camera_info")
}

fn imu_sample(bytes: &[u8], timestamp: i64) -> Option<ImuSample> {
    let mut cdr = Cdr::new(bytes)?;
    cdr.header()?;
    cdr.f64s(4 + 9)?;
    let gyro = cdr.f64s(3)?;
    cdr.f64s(9)?;
    let accel = cdr.f64s(3)?;
    Some(ImuSample {
        timestamp,
        gyro: Vector3::from_vec(gyro),
        accel: Vector3::from_vec(accel),
    })
}

/// The accelerometer interpolated at the gyroscope's times.
fn join(gyro: &[ImuSample], accel: &[ImuSample]) -> Vec<ImuSample> {
    let mut accel = accel.to_vec();
    accel.sort_by_key(|s| s.timestamp);
    gyro.iter()
        .filter_map(|g| {
            let i = accel.partition_point(|a| a.timestamp <= g.timestamp);
            let (a, b) = (accel.get(i.checked_sub(1)?)?, accel.get(i)?);
            let f = (g.timestamp - a.timestamp) as f64 / (b.timestamp - a.timestamp) as f64;
            Some(ImuSample {
                accel: a.accel.lerp(&b.accel, f),
                ..*g
            })
        })
        .collect()
}

/// `None` without a calibration in the message: drivers send zeros then.
fn camera_info(bytes: &[u8], index: usize, image_topic: &str) -> Option<CameraCalibration> {
    let mut cdr = Cdr::new(bytes)?;
    cdr.header()?;
    let (height, width) = (cdr.u32()?, cdr.u32()?);
    let model = cdr.string()?;
    let count = cdr.u32()? as usize;
    let d = cdr.f64s(count)?;
    let k = cdr.f64s(9)?;
    cdr.f64s(9)?;
    let p = cdr.f64s(12)?;
    // The projection matrix describes a rectified image, without distortion.
    let rectified = image_topic
        .rsplit('/')
        .any(|part| part.contains("rect") && !part.contains("unrect"));
    let (k, d) = if rectified && p[0] > 0.0 {
        ([p[0], p[5], p[2], p[6]], Vec::new())
    } else {
        ([k[0], k[4], k[2], k[5]], d)
    };
    if k[0] <= 0.0 {
        return None;
    }
    let with = |extra: &[f64]| [&k[..], extra].concat();
    let camera = match (model.as_str(), &d[..]) {
        (_, d) if d.iter().all(|v| *v == 0.0) => Some((CameraModel::Pinhole, with(&[]))),
        ("plumb_bob", [k1, k2, p1, p2]) => Some((CameraModel::OpenCv, with(&[*k1, *k2, *p1, *p2]))),
        ("plumb_bob", [k1, k2, p1, p2, k3]) => Some((
            CameraModel::FullOpenCv,
            with(&[*k1, *k2, *p1, *p2, *k3, 0.0, 0.0, 0.0]),
        )),
        ("rational_polynomial", d) if d.len() == 8 => Some((CameraModel::FullOpenCv, with(d))),
        ("equidistant" | "fisheye", d) if d.len() == 4 => {
            Some((CameraModel::OpenCvFisheye, with(d)))
        }
        _ => None,
    };
    Some(CameraCalibration {
        camera: camera.map(|(model, params)| Camera {
            id: index as u64,
            model,
            width,
            height,
            params,
        }),
        model_name: format!("camera_info, {model}"),
        t_cam_imu: None,
        timeshift: 0.0,
        topic: Some(image_topic.to_string()),
    })
}

/// Reads images out of bags; keeps the last file and chunk, since images are
/// read in order.
#[derive(Default)]
pub(crate) struct BagReader {
    file: Option<(Arc<PathBuf>, File)>,
    chunk: Option<(u64, Vec<u8>)>,
}

impl BagReader {
    pub(crate) fn read(&mut self, image: &BagImage) -> Result<GrayImage, String> {
        let place = |error: String| format!("{}: {error}", image.file.display());
        if self.file.as_ref().is_none_or(|(p, _)| *p != image.file) {
            let file = File::open(&*image.file).map_err(|e| place(e.to_string()))?;
            self.file = Some((image.file.clone(), file));
            self.chunk = None;
        }
        let (_, file) = self.file.as_mut().ok_or("no file")?;
        let bytes = match &image.location {
            Location::Mcap(l) => l.read(file, &mut self.chunk),
            Location::Sqlite(l) => l.read(file, usize::MAX),
        }
        .map_err(|e| place(e.to_string()))?;
        image::decode(&bytes, image.compressed).map_err(place)
    }
}

fn read_up_to(file: &mut impl Read, buffer: &mut [u8]) -> io::Result<usize> {
    let mut done = 0;
    while done < buffer.len() {
        match file.read(&mut buffer[done..])? {
            0 => break,
            n => done += n,
        }
    }
    Ok(done)
}

/// `length` bytes at `offset`; fewer only at the end of the file.
pub(crate) fn read_at(file: &mut File, offset: u64, length: usize) -> io::Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))?;
    let mut out = Vec::new();
    file.take(length as u64).read_to_end(&mut out)?;
    Ok(out)
}

pub(crate) fn corrupt(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
