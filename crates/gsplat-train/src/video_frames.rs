//! Frames for SfM from an ordinary video, with blurred frames left out.
//!
//! [`extract_video_frames`] samples a video with ffmpeg (on `PATH`) at
//! `fps × sharpest_of` frames a second, scores each candidate's sharpness
//! (the variance of its Laplacian, [`sharpness`]), and keeps the sharpest
//! frame of every run of `sharpest_of` consecutive candidates
//! ([`select_sharpest`]). What is kept is about `fps` frames a second, each
//! the least motion-blurred of its neighbourhood, named `NNNNNN.jpg` by its
//! candidate number so that sorting by name keeps the video's order (the
//! sliding-window matcher relies on it). A report of every candidate's
//! score, and whether it was kept, goes to `video_frames.txt` beside the
//! frame folder.
//!
//! The idea of a video entry point with sampling presets and a blur filter
//! comes from FeedForward for LichtFeld Studio (GPL-3.0); no code was taken
//! (docs/decisions.md, "GPL-Licensed Reference Projects").

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use image::GrayImage;

/// How [`extract_video_frames`] samples a video.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoFrameOptions {
    /// Frames a second to keep.
    pub fps: f64,
    /// Candidates per kept frame: `fps × sharpest_of` are sampled a second
    /// and the sharpest of every `sharpest_of` consecutive ones is kept
    /// (1: no blur filter).
    pub sharpest_of: u32,
    /// Longest side of a frame, in pixels; larger frames are scaled down
    /// (never up). 0: as the video is.
    pub max_size: u32,
}

impl Default for VideoFrameOptions {
    fn default() -> Self {
        Self {
            fps: 3.0,
            sharpest_of: 3,
            max_size: 0,
        }
    }
}

impl VideoFrameOptions {
    /// The named sampling densities: `low` (1 frame a second), `medium` (3)
    /// and `dense` (6).
    pub fn density_fps(name: &str) -> Option<f64> {
        match name {
            "low" => Some(1.0),
            "medium" => Some(3.0),
            "dense" => Some(6.0),
            _ => None,
        }
    }
}

/// One sampled candidate frame.
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateFrame {
    /// File name (`NNNNNN.jpg`, from 1).
    pub name: String,
    /// [`sharpness`] of the frame.
    pub sharpness: f64,
    /// Whether the frame was kept.
    pub kept: bool,
}

/// What [`extract_video_frames`] did.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoFrameReport {
    /// Every candidate, in the video's order.
    pub candidates: Vec<CandidateFrame>,
}

impl VideoFrameReport {
    /// How many frames were kept.
    pub fn kept(&self) -> usize {
        self.candidates.iter().filter(|c| c.kept).count()
    }
}

/// The sharpness of an image: the variance of its 4-neighbour Laplacian,
/// on a copy scaled down to at most 640 px on its longest side (which
/// measures the blur of the scene rather than the sensor's noise, and
/// keeps the score comparable between videos of different resolutions).
/// Higher is sharper; motion blur and defocus lower it.
pub fn sharpness(gray: &GrayImage) -> f64 {
    const SIDE: u32 = 640;
    let (w, h) = gray.dimensions();
    let small;
    let img = if w.max(h) > SIDE {
        let s = SIDE as f64 / w.max(h) as f64;
        let (sw, sh) = (
            ((w as f64 * s).round() as u32).max(1),
            ((h as f64 * s).round() as u32).max(1),
        );
        small = image::imageops::resize(gray, sw, sh, image::imageops::FilterType::Triangle);
        &small
    } else {
        gray
    };
    let (w, h) = img.dimensions();
    if w < 3 || h < 3 {
        return 0.0;
    }
    let px = |x: u32, y: u32| img.get_pixel(x, y)[0] as f64;
    let (mut sum, mut sum_sq) = (0.0f64, 0.0f64);
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let l = px(x - 1, y) + px(x + 1, y) + px(x, y - 1) + px(x, y + 1) - 4.0 * px(x, y);
            sum += l;
            sum_sq += l * l;
        }
    }
    let n = ((w - 2) * (h - 2)) as f64;
    let mean = sum / n;
    (sum_sq / n - mean * mean).max(0.0)
}

/// The index of the sharpest score in every run of `group` consecutive
/// scores (the last run may be shorter). `group` 0 or 1 keeps them all.
/// Ties keep the earlier frame.
pub fn select_sharpest(scores: &[f64], group: usize) -> Vec<usize> {
    let group = group.max(1);
    scores
        .chunks(group)
        .enumerate()
        .map(|(c, chunk)| {
            let mut best = 0;
            for (i, s) in chunk.iter().enumerate() {
                if *s > chunk[best] {
                    best = i;
                }
            }
            c * group + best
        })
        .collect()
}

fn jpgs(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "jpg"))
        .collect();
    v.sort();
    Ok(v)
}

fn report_path(dir: &Path) -> PathBuf {
    dir.parent()
        .unwrap_or(Path::new("."))
        .join("video_frames.txt")
}

/// The report's first lines: which video, sampled how. Frames whose report
/// starts otherwise were cut from something else.
fn report_header(video: &Path, opts: &VideoFrameOptions) -> String {
    format!(
        "# video {} ({} bytes)\n# fps {} sharpest_of {} max_size {}\n",
        video.display(),
        std::fs::metadata(video).map_or(0, |m| m.len()),
        opts.fps,
        opts.sharpest_of.max(1),
        opts.max_size,
    )
}

/// What [`video_frames`] found or did.
#[derive(Clone, Debug, PartialEq)]
pub enum VideoFrames {
    /// `dir` already held this many frames of this video, cut the same way.
    Reused(usize),
    /// The frames were cut now.
    Cut(VideoFrameReport),
}

/// [`extract_video_frames`], unless `dir` already holds the frames of the
/// same video with the same options (by the report beside it). Frames of
/// another video or other options are replaced: only files the report
/// lists are deleted, and any other JPEG in `dir` is an error.
pub fn video_frames(
    video: &Path,
    dir: &Path,
    opts: &VideoFrameOptions,
) -> Result<VideoFrames, String> {
    let have = if dir.is_dir() { jpgs(dir)? } else { Vec::new() };
    if !have.is_empty() {
        let report = std::fs::read_to_string(report_path(dir)).unwrap_or_default();
        if report.starts_with(&report_header(video, opts)) {
            return Ok(VideoFrames::Reused(have.len()));
        }
        let ours: HashSet<&str> = report
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter_map(|l| l.split_whitespace().next())
            .collect();
        let listed = |p: &PathBuf| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| ours.contains(n))
        };
        if !have.iter().all(listed) {
            return Err(format!(
                "{} holds images that were not cut from a video by --video: choose another \
                 output folder, or move them away",
                dir.display()
            ));
        }
        for p in &have {
            std::fs::remove_file(p).map_err(|e| format!("{}: {e}", p.display()))?;
        }
    }
    extract_video_frames(video, dir, opts).map(VideoFrames::Cut)
}

/// Samples `video` with ffmpeg into `dir` as `opts` says, keeping the
/// sharpest of every `opts.sharpest_of` candidates (module docs). `dir`
/// must hold no JPEGs yet. The candidates are cut into a folder beside it
/// (`<dir>.partial-<pid>`) and only the kept ones moved to `dir`, once all
/// are scored, so an interrupted run leaves no unfiltered frames there.
/// Writes the report to `video_frames.txt` beside `dir`, and returns it.
pub fn extract_video_frames(
    video: &Path,
    dir: &Path,
    opts: &VideoFrameOptions,
) -> Result<VideoFrameReport, String> {
    if !(opts.fps.is_finite() && opts.fps > 0.0) {
        return Err(format!("video frame rate {} must be positive", opts.fps));
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if !jpgs(dir)?.is_empty() {
        return Err(format!("{} already holds frames", dir.display()));
    }
    // What interrupted runs left behind.
    let partial_prefix = format!(
        "{}.partial-",
        dir.file_name().unwrap_or_default().to_string_lossy()
    );
    let parent = match dir.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    for e in std::fs::read_dir(parent)
        .map_err(|e| format!("{}: {e}", parent.display()))?
        .flatten()
    {
        if e.file_name().to_string_lossy().starts_with(&partial_prefix) {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
    let partial = parent.join(format!("{partial_prefix}{}", std::process::id()));
    std::fs::create_dir_all(&partial).map_err(|e| format!("{}: {e}", partial.display()))?;
    let result = cut_frames(video, dir, &partial, opts);
    let _ = std::fs::remove_dir_all(&partial);
    result
}

fn cut_frames(
    video: &Path,
    dir: &Path,
    partial: &Path,
    opts: &VideoFrameOptions,
) -> Result<VideoFrameReport, String> {
    let sharpest_of = opts.sharpest_of.max(1);
    let rate = opts.fps * sharpest_of as f64;
    let mut filter = format!("fps={rate}");
    if opts.max_size > 0 {
        let m = opts.max_size;
        // Longest side at most `m`, never enlarged, even dimensions.
        filter.push_str(&format!(
            ",scale='if(gte(iw,ih),min(iw,{m}),-2)':'if(gte(iw,ih),-2,min(ih,{m}))'"
        ));
    }
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(video)
        .args(["-vf", &filter, "-q:v", "2"])
        .arg(partial.join("%06d.jpg"))
        .output()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                "ffmpeg is not on PATH: install ffmpeg, or cut the frames yourself and pass \
                 --images"
                    .to_string()
            } else {
                format!("ffmpeg: {e}")
            }
        })?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg {}: {}",
            video.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let files = jpgs(partial)?;
    if files.is_empty() {
        return Err(format!("ffmpeg cut no frames from {}", video.display()));
    }
    let scores = files
        .iter()
        .map(|p| {
            image::open(p)
                .map(|img| sharpness(&img.to_luma8()))
                .map_err(|e| format!("{}: {e}", p.display()))
        })
        .collect::<Result<Vec<f64>, String>>()?;
    let keep = select_sharpest(&scores, sharpest_of as usize);
    let mut kept = vec![false; files.len()];
    for &i in &keep {
        kept[i] = true;
    }
    let mut candidates = Vec::with_capacity(files.len());
    for ((path, score), keep) in files.iter().zip(&scores).zip(&kept) {
        candidates.push(CandidateFrame {
            name: path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            sharpness: *score,
            kept: *keep,
        });
    }
    let report = VideoFrameReport { candidates };
    let mut text = format!(
        "{}# candidates {} kept {}\n# name sharpness kept\n",
        report_header(video, opts),
        report.candidates.len(),
        report.kept()
    );
    for c in &report.candidates {
        text.push_str(&format!(
            "{} {:.3} {}\n",
            c.name,
            c.sharpness,
            u8::from(c.kept)
        ));
    }
    // The report first: whatever it lists in `dir` is known to be ours, so
    // a run stopped while moving (its report marked incomplete) is redone.
    let path = report_path(dir);
    let write = |t: &str| std::fs::write(&path, t).map_err(|e| format!("{}: {e}", path.display()));
    write(&format!("# incomplete\n{text}"))?;
    for c in report.candidates.iter().filter(|c| c.kept) {
        let to = dir.join(&c.name);
        std::fs::rename(partial.join(&c.name), &to)
            .map_err(|e| format!("{}: {e}", to.display()))?;
    }
    write(&text)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checker(w: u32, h: u32, cell: u32) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            image::Luma([if (x / cell + y / cell).is_multiple_of(2) {
                230
            } else {
                20
            }])
        })
    }

    #[test]
    fn blur_lowers_sharpness() {
        let sharp = checker(320, 240, 8);
        let blurred = image::imageops::blur(&sharp, 3.0);
        let flat = GrayImage::from_pixel(320, 240, image::Luma([128]));
        let (s, b, f) = (sharpness(&sharp), sharpness(&blurred), sharpness(&flat));
        assert!(s > 4.0 * b, "sharp {s} blurred {b}");
        assert_eq!(f, 0.0);
    }

    #[test]
    fn sharpness_is_scored_on_at_most_640_px() {
        // A large image is scored on its 640 px copy.
        let big = checker(1280, 960, 32);
        let small = image::imageops::resize(&big, 640, 480, image::imageops::FilterType::Triangle);
        assert_eq!(sharpness(&big), sharpness(&small));
        // A small one as it is.
        let small = checker(320, 240, 8);
        assert!(sharpness(&small) > 0.0);
    }

    #[test]
    fn keeps_the_sharpest_of_each_run() {
        let s = [1.0, 5.0, 2.0, 7.0, 7.0, 0.0, 3.0];
        assert_eq!(select_sharpest(&s, 3), vec![1, 3, 6]);
        assert_eq!(select_sharpest(&s, 1), (0..7).collect::<Vec<_>>());
        assert_eq!(select_sharpest(&s, 0), (0..7).collect::<Vec<_>>());
        assert!(select_sharpest(&[], 3).is_empty());
    }

    #[test]
    fn densities() {
        assert_eq!(VideoFrameOptions::density_fps("low"), Some(1.0));
        assert_eq!(VideoFrameOptions::density_fps("medium"), Some(3.0));
        assert_eq!(VideoFrameOptions::density_fps("dense"), Some(6.0));
        assert_eq!(VideoFrameOptions::density_fps("x"), None);
    }

    #[test]
    fn extracts_and_filters_a_video() {
        // Needs ffmpeg; skipped without it.
        if Command::new("ffmpeg").arg("-version").output().is_err() {
            return;
        }
        let root = std::env::temp_dir().join(format!("video_frames_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let video = root.join("in.mp4");
        // 2 s at 30 fps, 320x180, with every other second blurred.
        let made = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y"])
            .args([
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=320x180:rate=30:duration=2",
            ])
            .args(["-vf", "boxblur=8:1:enable='lt(mod(t,1),0.5)'"])
            .args(["-pix_fmt", "yuv420p"])
            .arg(&video)
            .status()
            .unwrap();
        assert!(made.success());
        let dir = root.join("frames");
        let opts = VideoFrameOptions {
            fps: 2.0,
            sharpest_of: 3,
            max_size: 160,
        };
        let report = extract_video_frames(&video, &dir, &opts).unwrap();
        assert_eq!(report.candidates.len(), 12);
        assert_eq!(report.kept(), 4);
        let files = jpgs(&dir).unwrap();
        assert_eq!(files.len(), 4);
        let img = image::open(&files[0]).unwrap();
        assert_eq!((img.width(), img.height()), (160, 90));
        // Each kept frame is the sharpest of its three.
        for chunk in report.candidates.chunks(3) {
            let best = chunk.iter().map(|c| c.sharpness).fold(f64::MIN, f64::max);
            let kept: Vec<_> = chunk.iter().filter(|c| c.kept).collect();
            assert_eq!(kept.len(), 1);
            assert_eq!(kept[0].sharpness, best);
        }
        let text = std::fs::read_to_string(root.join("video_frames.txt")).unwrap();
        assert!(text.contains("candidates 12 kept 4"));
        // A second run into the same folder refuses rather than mixing.
        assert!(extract_video_frames(&video, &dir, &opts).is_err());
        // The same cut is reused; another replaces it.
        let again = video_frames(&video, &dir, &opts).unwrap();
        assert_eq!(again, VideoFrames::Reused(4));
        let denser = VideoFrameOptions {
            sharpest_of: 1,
            fps: 5.0,
            ..opts.clone()
        };
        assert!(matches!(
            video_frames(&video, &dir, &denser).unwrap(),
            VideoFrames::Cut(r) if r.kept() == 10
        ));
        assert_eq!(jpgs(&dir).unwrap().len(), 10);
        // A run stopped while moving its frames is not taken as finished.
        let report = std::fs::read_to_string(root.join("video_frames.txt")).unwrap();
        std::fs::write(
            root.join("video_frames.txt"),
            format!("# incomplete\n{report}"),
        )
        .unwrap();
        std::fs::create_dir_all(root.join("frames.partial-1")).unwrap();
        assert!(matches!(
            video_frames(&video, &dir, &denser).unwrap(),
            VideoFrames::Cut(_)
        ));
        assert!(!root.join("frames.partial-1").exists());
        // Someone else's images are never deleted.
        std::fs::write(dir.join("mine.jpg"), b"x").unwrap();
        assert!(video_frames(&video, &dir, &opts).is_err());
        assert_eq!(jpgs(&dir).unwrap().len(), 11);
        let _ = std::fs::remove_dir_all(&root);
    }
}
