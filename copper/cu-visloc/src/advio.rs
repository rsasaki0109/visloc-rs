//! Read the original browser demo assets without extracting 1801 images to disk.
use cu29::prelude::*;
use cu_visloc::msgs::{CameraFrame, GrayImage16, ImuBatch, ImuMeasurement};
use std::{
    io::Read,
    process::{Child, Command, Stdio},
};
use visloc_wasm::vio::PhoneRig;

const DEMO: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../bindings/wasm/web/demo/advio-02"
);

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Recording {
    pub source: String,
    pub frame_times: Vec<f64>,
    imu: Vec<[f64; 7]>,
    rig: serde_json::Value,
}

impl Recording {
    pub fn load() -> CuResult<Self> {
        let json =
            std::fs::read(format!("{DEMO}.json")).map_err(|e| CuError::from(e.to_string()))?;
        serde_json::from_slice(&json).map_err(|e| CuError::from(e.to_string()))
    }
    pub fn rig(&self) -> CuResult<PhoneRig> {
        visloc_wasm::recording::rig_from_json(&self.rig).map_err(CuError::from)
    }
    // Include the first reading at or after the exposure, as Session::ready requires.
    fn batch(&self, next: &mut usize, stamp: i64) -> CuResult<ImuBatch> {
        let mut samples = Vec::new();
        loop {
            let &[time, gx, gy, gz, ax, ay, az] =
                self.imu.get(*next).ok_or("IMU ended before the video")?;
            *next += 1;
            samples.push(ImuMeasurement::new(ns(time), [gx, gy, gz], [ax, ay, az]));
            if ns(time) >= stamp {
                return Ok(ImuBatch { samples });
            }
        }
    }
}

fn ns(t: f64) -> i64 {
    (t * 1e9).round() as i64
}

// Basalt tracks undistorted pixels. Apply the rig's radial-tangential model
// to put those points back on the original video.
pub fn sensor_pixel(r: &PhoneRig, u: f32, v: f32) -> [f32; 2] {
    let x = (f64::from(u) - r.cx) / r.fx;
    let y = (f64::from(v) - r.cy) / r.fy;
    let [k1, k2, p1, p2] = r.distortion;
    let d = x * x + y * y;
    let radial = 1. + d * (k1 + k2 * d);
    [
        (r.cx + r.fx * (x * radial + 2. * p1 * x * y + p2 * (d + 2. * x * x))) as f32,
        (r.cy + r.fy * (y * radial + p1 * (d + 2. * y * y) + 2. * p2 * x * y)) as f32,
    ]
}

#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct Advio {
    #[reflect(ignore)]
    data: Recording,
    #[reflect(ignore)]
    decoder: Child,
    #[reflect(ignore)]
    gray: Vec<u8>,
    width: u32,
    height: u32,
    frame: usize,
    imu: usize,
}
impl Drop for Advio {
    fn drop(&mut self) {
        let _ = self.decoder.kill();
        let _ = self.decoder.wait();
    }
}
impl Freezable for Advio {}
impl CuSrcTask for Advio {
    type Resources<'r> = ();
    type Output<'m> = output_msg!(ImuBatch, CameraFrame);
    fn new(_: Option<&ComponentConfig>, _: ()) -> CuResult<Self> {
        let data = Recording::load()?;
        let rig = data.rig()?;
        let (width, height) = (rig.width, rig.height);
        let decoder = Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-v",
                "error",
                "-i",
                &format!("{DEMO}.mp4"),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "-fps_mode",
                "passthrough",
                "pipe:1",
            ])
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| {
                CuError::from(format!(
                    "Cannot launch ffmpeg. Install FFmpeg and check PATH. {e}"
                ))
            })?;
        Ok(Self {
            data,
            decoder,
            gray: vec![0; (width * height) as usize],
            width,
            height,
            frame: 0,
            imu: 0,
        })
    }
    fn process(&mut self, _: &CuContext, out: &mut Self::Output<'_>) -> CuResult<()> {
        let stamp_ns = ns(*self
            .data
            .frame_times
            .get(self.frame)
            .ok_or("Recording finished")?);
        self.decoder
            .stdout
            .as_mut()
            .ok_or("Missing decoder pipe")?
            .read_exact(&mut self.gray)
            .map_err(|e| CuError::from(format!("FFmpeg frame {} failed: {e}", self.frame)))?;
        out.0.set_payload(self.data.batch(&mut self.imu, stamp_ns)?);
        out.1.set_payload(CameraFrame {
            stamp_ns,
            left: GrayImage16::from_mono8(self.width, self.height, &self.gray),
            right: None,
        });
        self.frame += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_exposure_has_imu_coverage() {
        let data = Recording::load().unwrap();
        let mut next = 0;
        let mut previous = -1;
        for &t in &data.frame_times {
            let batch = data.batch(&mut next, ns(t)).unwrap();
            for sample in batch.samples {
                assert!(sample.stamp_ns > previous);
                previous = sample.stamp_ns;
            }
            assert!(previous >= ns(t));
        }
    }
}
