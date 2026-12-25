//! `sensor_msgs/Image` and `CompressedImage` to grey images.

use visloc_io::images::decode_common_image;
use visloc_vision::optical_flow::{gray_image_from_features_image, GrayImage};

use super::cdr::Cdr;

pub(super) fn decode(message: &[u8], compressed: bool) -> Result<GrayImage, String> {
    let mut cdr = Cdr::new(message).ok_or("not a CDR message")?;
    if compressed {
        return decode_compressed(&mut cdr).unwrap_or_else(|| Err("message cut short".into()));
    }
    decode_raw(&mut cdr).unwrap_or_else(|| Err("message cut short".into()))
}

fn decode_compressed(cdr: &mut Cdr<'_>) -> Option<Result<GrayImage, String>> {
    cdr.header()?;
    let format = cdr.string()?;
    let length = cdr.u32()? as usize;
    let data = cdr.bytes(length)?;
    Some(
        decode_common_image(data)
            .map(|image| gray_image_from_features_image(&image))
            .map_err(|error| format!("compressed as '{format}': {error}")),
    )
}

fn decode_raw(cdr: &mut Cdr<'_>) -> Option<Result<GrayImage, String>> {
    cdr.header()?;
    let (height, width) = (cdr.u32()? as usize, cdr.u32()? as usize);
    let encoding = cdr.string()?;
    let big_endian = cdr.u8()? != 0;
    let step = cdr.u32()? as usize;
    let length = cdr.u32()? as usize;
    let data = cdr.bytes(length)?;
    Some(to_gray(width, height, &encoding, big_endian, step, data))
}

fn to_gray(
    width: usize,
    height: usize,
    encoding: &str,
    big_endian: bool,
    step: usize,
    data: &[u8],
) -> Result<GrayImage, String> {
    /// How one pixel's bytes give its brightness.
    enum Pixel {
        Byte(usize),
        Rgb([usize; 3]),
        Bayer,
    }
    let high = usize::from(!big_endian);
    let (size, pixel) = match encoding {
        "mono8" | "8UC1" | "nv12" | "nv21" => (1, Pixel::Byte(0)),
        "mono16" | "16UC1" => (2, Pixel::Byte(high)),
        "yuv422" | "uyvy" => (2, Pixel::Byte(1)),
        "yuv422_yuy2" | "yuyv" => (2, Pixel::Byte(0)),
        "rgb8" => (3, Pixel::Rgb([0, 1, 2])),
        "bgr8" | "8UC3" => (3, Pixel::Rgb([2, 1, 0])),
        "rgba8" => (4, Pixel::Rgb([0, 1, 2])),
        "bgra8" | "8UC4" => (4, Pixel::Rgb([2, 1, 0])),
        "bayer_rggb8" | "bayer_bggr8" | "bayer_gbrg8" | "bayer_grbg8" => (1, Pixel::Bayer),
        _ => return Err(format!("image encoding '{encoding}' is not supported")),
    };
    let row = width.checked_mul(size).ok_or("impossible image size")?;
    if width == 0 || height == 0 || step < row || step.checked_mul(height) > Some(data.len()) {
        return Err(format!(
            "a {width}x{height} {encoding} image with rows of {step} bytes does not fit its {} \
             bytes",
            data.len()
        ));
    }
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        let line = &data[y * step..y * step + row];
        match pixel {
            Pixel::Byte(at) => out.extend(line.chunks_exact(size).map(|p| p[at])),
            Pixel::Rgb([r, g, b]) => out.extend(line.chunks_exact(size).map(|p| {
                ((299 * u32::from(p[r]) + 587 * u32::from(p[g]) + 114 * u32::from(p[b]) + 500)
                    / 1000) as u8
            })),
            // The mean of any 2x2 block holds each colour in the same share.
            Pixel::Bayer => {
                let below = if y + 1 < height { y + 1 } else { y - y.min(1) };
                let next = &data[below * step..below * step + row];
                out.extend((0..width).map(|x| {
                    let right = if x + 1 < width { x + 1 } else { x - x.min(1) };
                    let sum = [line[x], line[right], next[x], next[right]];
                    (sum.iter().map(|&v| u32::from(v)).sum::<u32>() / 4) as u8
                }));
            }
        }
    }
    GrayImage::from_luma8(width, height, out).ok_or_else(|| "impossible image size".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gray(encoding: &str, big: bool, step: usize, data: &[u8]) -> Vec<u8> {
        to_gray(2, 2, encoding, big, step, data).unwrap().data
    }

    #[test]
    fn encodings_give_the_same_brightness() {
        assert_eq!(gray("mono8", false, 3, &[1, 2, 0, 3, 4, 0]), [1, 2, 3, 4]);
        assert_eq!(
            gray("mono16", false, 4, &[9, 1, 9, 2, 9, 3, 9, 4]),
            [1, 2, 3, 4]
        );
        assert_eq!(
            gray("16UC1", true, 4, &[1, 9, 2, 9, 3, 9, 4, 9]),
            [1, 2, 3, 4]
        );
        assert_eq!(
            gray("yuv422", false, 4, &[9, 1, 9, 2, 9, 3, 9, 4]),
            [1, 2, 3, 4]
        );
        assert_eq!(gray("bayer_rggb8", false, 2, &[0, 100, 100, 200]), [100; 4]);
        let rgb = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        let bgr = [0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255];
        assert_eq!(gray("rgb8", false, 6, &rgb), [76, 150, 29, 255]);
        assert_eq!(gray("bgr8", false, 6, &bgr), [76, 150, 29, 255]);
    }

    #[test]
    fn bad_images_are_errors() {
        assert!(to_gray(2, 2, "32FC1", false, 8, &[0; 16]).is_err());
        assert!(to_gray(2, 2, "mono8", false, 2, &[0; 3]).is_err());
        assert!(to_gray(2, 2, "mono8", false, 1, &[0; 4]).is_err());
        assert!(to_gray(usize::MAX, 2, "rgb8", false, 1, &[0; 4]).is_err());
    }
}
