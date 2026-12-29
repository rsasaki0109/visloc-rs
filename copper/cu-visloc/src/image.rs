//! Keep driver formats at the edge of the graph. Both consumers use packed luma.
use cu29::pool::{CuHostMemoryPool, CuPool};
use cu29::prelude::*;
use cu_sensor_payloads::{CuImage, CuImageBufferFormat};
use std::sync::Arc;

pub type CameraImage = CuImage<Vec<u8>>;
pub type Pool = Arc<CuHostMemoryPool<Vec<u8>>>;

pub fn gray_format(width: u32, height: u32) -> CuImageBufferFormat {
    CuImageBufferFormat {
        width,
        height,
        stride: width,
        pixel_format: *b"GRAY",
    }
}

pub fn pool(id: &str, format: CuImageBufferFormat) -> CuResult<Pool> {
    // Inline graph, logging off. One slot may still own the previous frame
    // while we fill the next. Fan-out shares the same handle.
    CuHostMemoryPool::new(id, 2, || vec![0; format.required_bytes()])
}

#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct Luma {
    #[reflect(ignore)]
    format: CuImageBufferFormat,
    #[reflect(ignore)]
    buffers: Pool,
}

impl Freezable for Luma {}

impl CuTask for Luma {
    type Resources<'r> = super::calibration::Resources;
    type Input<'m> = input_msg!(CameraImage);
    type Output<'m> = output_msg!(CameraImage);
    fn new(_: Option<&ComponentConfig>, resources: Self::Resources<'_>) -> CuResult<Self> {
        let rig = resources.rig;
        let format = gray_format(rig.width, rig.height);
        Ok(Self {
            format,
            buffers: pool("luma", format)?,
        })
    }
    fn process(
        &mut self,
        _: &CuContext,
        input: &Self::Input<'_>,
        output: &mut Self::Output<'_>,
    ) -> CuResult<()> {
        output.clear_payload();
        output.tov = input.tov;
        if let Some(image) = input.payload() {
            output.set_payload(self.prepare(image)?);
        }
        Ok(())
    }
}

impl Luma {
    fn prepare(&self, image: &CameraImage) -> CuResult<CameraImage> {
        let f = image.format;
        if f.width == 0
            || f.height == 0
            || (f.width, f.height) != (self.format.width, self.format.height)
        {
            return Err("Camera resolution differs from calibration".into());
        }
        let step = match &f.pixel_format {
            b"GRAY" | b"GREY" | b"Y800" => 1,
            b"YUYV" if f.width.is_multiple_of(2) => 2,
            _ => return Err("Expected mono8 or even-width YUYV".into()),
        };
        let width = f.width as usize;
        let stride = f.stride as usize;
        let size = stride
            .checked_mul(f.height as usize)
            .ok_or("Image size overflow")?;
        if stride / step < width || image.buffer_handle.with_inner(|b| b.len() < size) {
            return Err("Invalid camera stride or truncated image".into());
        }
        let handle = if stride == width {
            image.buffer_handle.clone()
        } else {
            let handle = self.buffers.acquire().ok_or("Luma pool exhausted")?;
            image.buffer_handle.with_inner(|src| {
                handle.with_inner_mut(|dst| {
                    for (row, out) in src.chunks_exact(stride).zip(dst.chunks_exact_mut(width)) {
                        for (pixel, luma) in out.iter_mut().zip(row.iter().step_by(step)) {
                            *pixel = *luma;
                        }
                    }
                })
            });
            handle
        };
        let mut out = CameraImage::new(self.format, handle);
        out.seq = image.seq;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fanout_and_slow_consumer() {
        let format = gray_format(2, 2);
        let source = pool("test-camera", format).unwrap();
        let prep = Luma {
            format,
            buffers: pool("test-luma", format).unwrap(),
        };
        let mut image = CameraImage::new(format, source.acquire().unwrap());
        image.seq = 42;
        let shared = prep.prepare(&image).unwrap();
        assert_eq!(
            image.buffer_handle.storage_id(),
            shared.buffer_handle.storage_id()
        );
        assert_eq!(shared.seq, 42);
        drop(image);
        let next = source.acquire().unwrap();
        assert!(source.acquire().is_none());
        drop(shared);
        assert!(source.acquire().is_some());
        drop(next);
    }

    #[test]
    fn padded_mono_and_yuyv_skip_padding_and_chroma() {
        let format = gray_format(2, 2);
        let prep = Luma {
            format,
            buffers: pool("test-convert", format).unwrap(),
        };
        let source =
            CuHostMemoryPool::new("test-padded", 1, || vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let mut image = CameraImage::new(
            CuImageBufferFormat {
                stride: 4,
                ..format
            },
            source.acquire().unwrap(),
        );
        let mono = prep.prepare(&image).unwrap();
        mono.buffer_handle
            .with_inner(|v| assert_eq!(&v[..], &[1, 2, 5, 6]));
        image.format.pixel_format = *b"YUYV";
        let yuyv = prep.prepare(&image).unwrap();
        yuyv.buffer_handle
            .with_inner(|v| assert_eq!(&v[..], &[1, 3, 5, 7]));
        assert!(prep.prepare(&image).is_err());
        drop(mono);
        assert!(prep.prepare(&image).is_ok());
        image.format.stride = 3;
        assert!(prep.prepare(&image).is_err());
        image.format.stride = 5;
        assert!(prep.prepare(&image).is_err());
        image.format.pixel_format = *b"MJPG";
        assert!(prep.prepare(&image).is_err());
        image.format = gray_format(4, 2);
        assert!(prep.prepare(&image).is_err());
    }
}
