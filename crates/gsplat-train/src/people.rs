//! Masks of the people in a folder of photos or video frames, for
//! [`PhotoSfmConfig::mask_dir`](crate::photos::PhotoSfmConfig::mask_dir).

use std::path::Path;

use visloc_objects::PeopleSegmenter;

use crate::euroc::EurocError;
use crate::photos::{list_images, load_oriented};

/// Write the mask of every image in `images` to `masks`, zero on the people
/// and the bags with them: `a.jpg`'s is `a.jpg.png`
/// ([`crate::masks::mask_path`]). A mask newer than its image is kept, so a
/// run that stopped goes on, and one with other SfM options reuses them;
/// delete `masks` after changing the model or its settings. Returns the
/// number written and kept.
pub fn write_people_masks(
    images: &Path,
    masks: &Path,
    segmenter: &mut PeopleSegmenter,
    log: &mut dyn FnMut(&str),
) -> Result<(usize, usize), EurocError> {
    let io = |path: &Path| {
        let path = path.to_path_buf();
        move |source| EurocError::Io { path, source }
    };
    std::fs::create_dir_all(masks).map_err(io(masks))?;
    let modified = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified());
    let files = list_images(images)?;
    let (mut written, mut kept) = (0, 0);
    for (i, file) in files.iter().enumerate() {
        let mut name = file.file_name().unwrap_or_default().to_os_string();
        name.push(".png");
        let path = masks.join(name);
        if matches!((modified(&path), modified(file)), (Ok(m), Ok(f)) if m >= f) {
            kept += 1;
            continue;
        }
        let bytes = std::fs::read(file).map_err(io(file))?;
        let photo = load_oriented(file, &bytes)?;
        let (width, height) = photo.dimensions();
        let fail = |e: String| EurocError::Sfm(format!("people: {}: {e}", file.display()));
        let photo =
            visloc_objects::RgbImage::new(width as usize, height as usize, photo.into_raw())
                .map_err(|e| fail(e.to_string()))?;
        let people = segmenter.mask(&photo).map_err(|e| fail(e.to_string()))?;
        let hidden = people.iter().filter(|&&p| p).count();
        let pixels = people.iter().map(|&p| if p { 0 } else { 255 }).collect();
        let mask = image::GrayImage::from_raw(width, height, pixels).expect("one value per pixel");
        // Renamed once whole, so a run that stops here leaves no half mask.
        let part = path.with_extension("part");
        mask.save_with_format(&part, image::ImageFormat::Png)
            .map_err(|source| EurocError::Image {
                path: part.clone(),
                source,
            })?;
        std::fs::rename(&part, &path).map_err(io(&path))?;
        written += 1;
        if written % 20 == 1 {
            log(&format!(
                "people: {:.1}% of {} ({} of {})",
                100.0 * hidden as f64 / people.len().max(1) as f64,
                file.display(),
                i + 1,
                files.len()
            ));
        }
    }
    Ok((written, kept))
}
