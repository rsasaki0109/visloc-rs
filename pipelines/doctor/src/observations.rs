//! What a sample of the images shows: points tracked over short times.

use nalgebra::Point2;
use rayon::prelude::*;
use visloc_io::images::read_common_image;
use visloc_vision::optical_flow::{
    gray_image_from_features_image, track_points_between, BasaltOpticalFlowConfig, GrayImage,
    OpticalFlowTracker,
};

use crate::bag::BagReader;
use crate::calibration::Calibration;
use crate::recording::{median, seconds, CameraStream, ImageSource, Recording};
use crate::report::Report;

/// How long the camera moves between the two images of a pair, seconds: long
/// enough to turn by some degrees, short enough to keep the points in view.
const PAIR_SECONDS: f64 = 0.15;
/// Faster cameras are read at about this rate.
const TRACKING_RATE: f64 = 30.0;
/// Fewer points than this say little about a rotation.
const MIN_POINTS: usize = 15;

/// How much of the recording to look at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeasureOptions {
    /// Pieces of the recording, spread evenly over it.
    pub chunks: usize,
    /// Length of each, seconds.
    pub chunk_seconds: f64,
}

impl Default for MeasureOptions {
    fn default() -> Self {
        Self {
            chunks: 40,
            chunk_seconds: 1.2,
        }
    }
}

/// The same scene points in two images, in pixels.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PointPairs {
    /// Which piece of the recording this is from.
    pub chunk: usize,
    /// Index of the first image in its [`CameraStream`].
    pub from: usize,
    /// Index of the second image in its [`CameraStream`].
    pub to: usize,
    pub points: Vec<[Point2<f64>; 2]>,
}

/// One camera's share of [`Observations`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CameraObservations {
    pub pairs: Vec<PointPairs>,
    /// Width and height of the first image read.
    pub size: Option<(usize, usize)>,
    /// Images read.
    pub images: usize,
    /// Images that could not be read, with the first one's error.
    pub unreadable: usize,
    pub first_error: Option<String>,
    /// Images identical to the one before them.
    pub repeated: usize,
    /// Mean brightness of each image, 0 to 1.
    pub brightness: Vec<f64>,
    /// Points followed from the image before, for each image.
    pub tracked: Vec<f64>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Observations {
    /// One per camera of the recording.
    pub cameras: Vec<CameraObservations>,
    /// `cam0` to `cam1` at the same moment.
    pub stereo: Vec<PointPairs>,
}

/// A point's ID and position.
type Track = (u64, Point2<f64>);

#[derive(Default)]
struct Chunk {
    camera: CameraObservations,
    stereo: Vec<PointPairs>,
}

impl Observations {
    /// Reads and tracks a sample of the recording's images.
    pub fn measure(recording: &Recording, options: &MeasureOptions) -> Self {
        let mut out = Self::default();
        for (index, stream) in recording.cameras.iter().enumerate() {
            let partner = (index == 0).then(|| recording.cameras.get(1)).flatten();
            let chunks: Vec<Chunk> = chunk_frames(stream, options)
                .into_par_iter()
                .enumerate()
                .map(|(chunk, frames)| measure_chunk(stream, partner, chunk, &frames))
                .collect();
            let mut camera = CameraObservations::default();
            for chunk in chunks {
                let c = chunk.camera;
                camera.pairs.extend(c.pairs);
                camera.size = camera.size.or(c.size);
                camera.images += c.images;
                camera.unreadable += c.unreadable;
                camera.first_error = camera.first_error.or(c.first_error);
                camera.repeated += c.repeated;
                camera.brightness.extend(c.brightness);
                camera.tracked.extend(c.tracked);
                out.stereo.extend(chunk.stereo);
            }
            out.cameras.push(camera);
        }
        out
    }

    /// Findings about the images themselves.
    pub(crate) fn checks(&self, calibration: Option<&Calibration>, report: &mut Report) {
        for (index, camera) in self.cameras.iter().enumerate() {
            let name = format!("cam{index}");
            let mut good = true;
            if camera.unreadable > 0 {
                good = false;
                report.error(
                    "images-unreadable",
                    format!("{name}: images cannot be read"),
                    format!(
                        "{} of {} sampled images; first: {}",
                        camera.unreadable,
                        camera.unreadable + camera.images,
                        camera.first_error.as_deref().unwrap_or("unknown")
                    ),
                    "Export the recording again; data.csv must name PNG or JPEG files in data/.",
                );
            }
            if camera.images == 0 {
                continue;
            }
            let calibrated = calibration
                .and_then(|c| c.cameras.get(index))
                .and_then(|c| c.camera.as_ref())
                .map(|c| (c.width as usize, c.height as usize));
            if let (Some(size), Some(calibrated)) = (camera.size, calibrated) {
                if size != calibrated {
                    good = false;
                    report.error(
                        "image-size-mismatch",
                        format!("{name}: the calibration is for another image size"),
                        format!(
                            "images are {}x{}, the calibration is for {}x{}",
                            size.0, size.1, calibrated.0, calibrated.1
                        ),
                        "Scale fx, fy, cx and cy by the resize factor (and shift cx, cy by any \
                         crop), or calibrate at the size you record.",
                    );
                }
            }
            if camera.repeated * 20 > camera.images {
                good = false;
                report.warning(
                    "images-repeated",
                    format!("{name}: the same image is recorded more than once"),
                    format!(
                        "{} of {} sampled images equal the one before",
                        camera.repeated, camera.images
                    ),
                    "The recorder runs faster than the camera: record each image once, with its \
                     own capture time.",
                );
            }
            let brightness = median(&mut camera.brightness.clone());
            if !(0.08..=0.92).contains(&brightness) {
                good = false;
                report.warning(
                    "images-exposure",
                    format!(
                        "{name}: images are too {}",
                        if brightness < 0.5 { "dark" } else { "bright" }
                    ),
                    format!("median brightness {:.0}% of full scale", brightness * 100.0),
                    "Set the exposure and gain so that the scene is neither black nor saturated.",
                );
            }
            let tracked = median(&mut camera.tracked.clone());
            if tracked < 20.0 {
                good = false;
                report.warning(
                    "images-few-points",
                    format!("{name}: too few points to follow"),
                    format!("a median of {tracked:.0} points survive from one image to the next"),
                    "Look for motion blur (shorten the exposure), a low frame rate, bare walls or \
                     a lens out of focus.",
                );
            }
            if good {
                report.ok(
                    "images",
                    format!("{name} images"),
                    format!(
                        "{} sampled, brightness {:.0}%, {tracked:.0} points followed",
                        camera.images,
                        brightness * 100.0
                    ),
                );
            }
        }
    }
}

/// Indices of the images of each piece.
fn chunk_frames(stream: &CameraStream, options: &MeasureOptions) -> Vec<Vec<usize>> {
    let count = stream.images.len();
    let mut intervals: Vec<f64> = stream
        .timestamps
        .windows(2)
        .map(|t| seconds(t[0], t[1]))
        .collect();
    let interval = median(&mut intervals);
    // Timestamps in the wrong unit still leave the images worth a look.
    let rate = if (1e-3..=1.0).contains(&interval) {
        1.0 / interval
    } else {
        TRACKING_RATE
    };
    let step = ((rate / TRACKING_RATE).round() as usize).max(1);
    let length = ((options.chunk_seconds * rate).round() as usize / step + 1).max(2) * step;
    let chunks = options.chunks.clamp(1, (count / length).max(1));
    (0..chunks)
        .map(|chunk| {
            let start = if chunks == 1 {
                0
            } else {
                (count.saturating_sub(length)) * chunk / (chunks - 1)
            };
            (start..(start + length).min(count)).step_by(step).collect()
        })
        .collect()
}

fn read(source: &ImageSource, bags: &mut BagReader) -> Result<GrayImage, String> {
    let path = match source {
        ImageSource::File(path) => path,
        ImageSource::Bag(image) => return bags.read(image),
    };
    read_common_image(path)
        .map(|image| gray_image_from_features_image(&image))
        .map_err(|error| format!("{}: {error}", path.display()))
}

fn measure_chunk(
    stream: &CameraStream,
    partner: Option<&CameraStream>,
    chunk: usize,
    frames: &[usize],
) -> Chunk {
    let mut out = Chunk::default();
    let camera = &mut out.camera;
    let mut bags = BagReader::default();
    let mut tracker = OpticalFlowTracker::new(BasaltOpticalFlowConfig::default());
    let mut previous: Option<GrayImage> = None;
    // Tracks of every image so far, sorted by ID.
    let mut history: Vec<(usize, Vec<Track>)> = Vec::new();
    let mut first = 0;
    for &frame in frames {
        let image = match read(&stream.images[frame], &mut bags) {
            Ok(image) => image,
            Err(error) => {
                camera.unreadable += 1;
                camera.first_error.get_or_insert(error);
                continue;
            }
        };
        camera.images += 1;
        camera.size.get_or_insert((image.width, image.height));
        let sum: u64 = image.data.iter().map(|&p| u64::from(p)).sum();
        camera
            .brightness
            .push(sum as f64 / (255.0 * image.data.len().max(1) as f64));
        if previous.as_ref().is_some_and(|p| p.data == image.data) {
            camera.repeated += 1;
        }
        if previous
            .as_ref()
            .is_some_and(|p| (p.width, p.height) != (image.width, image.height))
        {
            continue;
        }
        let mut tracks: Vec<Track> = tracker
            .process(&image)
            .iter()
            .map(|o| (o.id, Point2::new(f64::from(o.x), f64::from(o.y))))
            .collect();
        tracks.sort_unstable_by_key(|t| t.0);
        if let Some((_, before)) = history.last() {
            camera.tracked.push(matches(before, &tracks).len() as f64);
        }
        history.push((frame, tracks));
        previous = Some(image);

        let (from, before) = &history[first];
        let (to, now) = &history[history.len() - 1];
        // By count where the timestamps are unusable; the comparison with the
        // gyroscope reads the real times and drops what does not fit.
        let elapsed = seconds(stream.timestamps[*from], stream.timestamps[*to]);
        let usable = (0.0..1.0).contains(&elapsed);
        if (usable && elapsed > PAIR_SECONDS - 5e-3) || (!usable && history.len() - first > 4) {
            let points = matches(before, now);
            if points.len() >= MIN_POINTS {
                camera.pairs.push(PointPairs {
                    chunk,
                    from: *from,
                    to: *to,
                    points,
                });
            }
            first = history.len() - 1;
        }
    }
    // One stereo pair per piece is plenty: the cameras do not move against
    // each other.
    if let (Some(partner), Some(image), Some((from, tracks))) = (partner, previous, history.last())
    {
        out.stereo
            .extend(stereo_pair(stream, partner, chunk, *from, &image, tracks));
    }
    out
}

fn stereo_pair(
    stream: &CameraStream,
    partner: &CameraStream,
    chunk: usize,
    from: usize,
    image: &GrayImage,
    tracks: &[Track],
) -> Option<PointPairs> {
    let time = stream.timestamps[from];
    let to = (0..partner.timestamps.len())
        .min_by_key(|&i| partner.timestamps[i].saturating_sub(time).unsigned_abs())?;
    let other = read(partner.images.get(to)?, &mut BagReader::default()).ok()?;
    let starts: Vec<(f32, f32)> = tracks
        .iter()
        .map(|(_, p)| (p.x as f32, p.y as f32))
        .collect();
    let found = track_points_between(image, &other, &starts, &BasaltOpticalFlowConfig::default());
    let points: Vec<_> = tracks
        .iter()
        .zip(found)
        .filter_map(|((_, p), q)| q.map(|q| [*p, Point2::new(f64::from(q.0), f64::from(q.1))]))
        .collect();
    (points.len() >= MIN_POINTS).then_some(PointPairs {
        chunk,
        from,
        to,
        points,
    })
}

fn matches(before: &[Track], now: &[Track]) -> Vec<[Point2<f64>; 2]> {
    before
        .iter()
        .filter_map(|(id, p)| {
            let i = now.binary_search_by_key(id, |t| t.0).ok()?;
            Some([*p, now[i].1])
        })
        .collect()
}
