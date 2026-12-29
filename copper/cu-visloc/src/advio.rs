//! Read the original browser demo assets without extracting 1801 images to disk.
use super::image::{gray_format, pool, CameraImage, Pool};
use cu29::pool::CuPool;
use std::sync::Arc;

use cu29::prelude::*;
use cu_visloc::msgs::{ImuBatch, ImuMeasurement};
use std::{
    io::Read,
    process::{Child, Command, Stdio},
};
use visloc_wasm::vio::PhoneRig;

pub mod playback {
    use super::*;
    cu29::resources!({ dataset => Shared<Recording> });
}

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

fn exposure(data: &Recording, frame: usize) -> CuResult<CuTime> {
    let seconds = *data.frame_times.get(frame).ok_or("Recording finished")?;
    sensor_time(ns(seconds))
}

fn sensor_time(ns: i64) -> CuResult<CuTime> {
    Ok(CuTime::from_nanos(
        ns.try_into().map_err(|_| "Negative sensor time")?,
    ))
}

// Both sources advance once per replay iteration on the same exposure schedule.
// Only replay knows how to partition the recorded IMU stream.
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct AdvioImu {
    #[reflect(ignore)]
    data: Arc<Recording>,
    frame: usize,
    imu: usize,
}
impl Freezable for AdvioImu {}
impl CuSrcTask for AdvioImu {
    type Resources<'r> = playback::Resources;
    type Output<'m> = output_msg!(ImuBatch);
    fn new(_: Option<&ComponentConfig>, resources: Self::Resources<'_>) -> CuResult<Self> {
        Ok(Self {
            data: resources.dataset,
            frame: 0,
            imu: 0,
        })
    }
    fn process(&mut self, _: &CuContext, out: &mut Self::Output<'_>) -> CuResult<()> {
        let stamp = exposure(&self.data, self.frame)?;
        let batch = self.data.batch(&mut self.imu, stamp.as_nanos() as i64)?;
        out.tov = Tov::Range(CuTimeRange {
            start: sensor_time(batch.samples[0].stamp_ns)?,
            end: sensor_time(batch.samples.last().ok_or("Empty IMU batch")?.stamp_ns)?,
        });
        out.set_payload(batch);
        self.frame += 1;
        Ok(())
    }
}

#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct AdvioCamera {
    #[reflect(ignore)]
    data: Arc<Recording>,
    #[reflect(ignore)]
    decoder: Child,
    #[reflect(ignore)]
    buffers: Pool,
    width: u32,
    height: u32,
    frame: usize,
}
impl Drop for AdvioCamera {
    fn drop(&mut self) {
        let _ = self.decoder.kill();
        let _ = self.decoder.wait();
    }
}
impl Freezable for AdvioCamera {}
impl CuSrcTask for AdvioCamera {
    type Resources<'r> = playback::Resources;
    type Output<'m> = output_msg!(CameraImage);
    fn new(_: Option<&ComponentConfig>, resources: Self::Resources<'_>) -> CuResult<Self> {
        let data = resources.dataset;
        let rig = data.rig()?;
        let (width, height) = (rig.width, rig.height);
        let buffers = pool("advio", gray_format(width, height))?;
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
            buffers,
            width,
            height,
            frame: 0,
        })
    }
    fn process(&mut self, _: &CuContext, out: &mut Self::Output<'_>) -> CuResult<()> {
        out.tov = Tov::Time(exposure(&self.data, self.frame)?);
        out.clear_payload();
        let handle = self.buffers.acquire().ok_or("Camera pool exhausted")?;
        let pipe = self.decoder.stdout.as_mut().ok_or("Missing decoder pipe")?;
        handle
            .with_inner_mut(|bytes| pipe.read_exact(bytes))
            .map_err(|e| CuError::from(format!("FFmpeg frame {} failed: {e}", self.frame)))?;
        let mut image = CameraImage::new(gray_format(self.width, self.height), handle);
        image.seq = self.frame as u64;
        out.set_payload(image);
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
