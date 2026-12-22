//! Structure from motion only, on the CPU: a folder of photos (or video
//! frames) of one camera -> a COLMAP text model in `<out>/sparse/0`, with the
//! focal length refined when the photos carry none.
//!
//! `gsplat_photos` runs the same SfM and then trains a splat, which needs a
//! GPU; this stops at the model and needs none.
//!
//! ```text
//! cargo run --release -p visloc-gsplat-train --features euroc --example photos_sfm -- \
//!     --images frames --out runs/store [--max-size 960] [--window 12] \
//!     [--exhaustive-max 60] [--features 3000] [--focal-px F]
//! ```

use std::path::PathBuf;
use std::time::Instant;

use visloc_gsplat_train::photos::{build_photo_dataset, PhotoSfmConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut images, mut out) = (None, None);
    let mut cfg = PhotoSfmConfig {
        max_size: 960,
        exhaustive_max: 60,
        window: 12,
        sift_max_keypoints: 3000,
        eval_every: 0,
        gpu: false,
        gpu_sift: false,
        ..PhotoSfmConfig::default()
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let v = args.next().ok_or(format!("{a} needs a value"))?;
        match a.as_str() {
            "--images" => images = Some(PathBuf::from(v)),
            "--out" => out = Some(PathBuf::from(v)),
            "--max-size" => cfg.max_size = v.parse()?,
            "--window" => cfg.window = v.parse()?,
            "--exhaustive-max" => cfg.exhaustive_max = v.parse()?,
            "--features" => cfg.sift_max_keypoints = v.parse()?,
            "--focal-px" => cfg.focal_px = Some(v.parse()?),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let images = images.ok_or("--images is required")?;
    let out = out.ok_or("--out is required")?;
    let started = Instant::now();
    build_photo_dataset(&images, &out, &cfg, &mut |m| println!("{m}"))?;
    println!(
        "model in {} ({:.1} s)",
        out.join("sparse/0").display(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
