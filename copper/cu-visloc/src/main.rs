//! Replay the bundled ADVIO walk at sensor time through Copper.
mod advio;
mod native;
mod viewer;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use advio::{AdvioCamera, AdvioImu, Recording};
use cu29::bincode::{Decode, Encode};
use cu29::prelude::*;
use cu_visloc::msgs::ImuBatch;
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};
use viewer::Viewer;
use visloc_wasm::vio::{PhoneRig, Session};

// The graph owns its stream, whether it feeds a native viewer or an RRD file.
pub struct AppBundle;
bundle_resources!(AppBundle: Recording, Rig, Dataset);

impl ResourceBundle for AppBundle {
    fn build(
        _: BundleContext<Self>,
        _: Option<&ComponentConfig>,
        _: &mut ResourceManager,
    ) -> CuResult<()> {
        Err(CuError::from(
            "The application must provide calibration and the Rerun stream",
        ))
    }
}

pub fn resources(rec: rerun::RecordingStream, data: Arc<Recording>) -> CuResult<ResourceManager> {
    let mut resources = ResourceManager::new(&[AppBundleId::COUNT]);
    resources.add_owned(BundleIndex::new(0).key(AppBundleId::Recording), rec)?;
    resources.add_shared(
        BundleIndex::new(0).key(AppBundleId::Rig),
        Arc::new(data.rig()?),
    )?;
    resources.add_shared(BundleIndex::new(0).key(AppBundleId::Dataset), data)?;
    Ok(resources)
}

mod calibration {
    use super::*;
    cu29::resources!({ rig => Shared<PhoneRig> });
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

/// FFmpeg, the phone tracker and Rerun all consume packed 8-bit luma.
#[derive(Default, Debug, Clone, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct MonoFrame {
    size: [u32; 2],
    pixels: Vec<u8>,
}

#[derive(Default, Debug, Clone, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct Estimate {
    position: [f32; 3],
    tracks: Vec<[f32; 2]>,
    landmarks: Vec<[f32; 3]>,
    speed: f64,
    latency_ms: f64,
    resets: u32,
}

#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct PhoneVio {
    #[reflect(ignore)]
    // Reflect requires Sync. The session has Cell counters, but Copper
    // gives process exclusive access, so get_mut never needs to lock.
    session: std::sync::Mutex<Session>,
    #[reflect(ignore)]
    rig: visloc_wasm::vio::PhoneRig,
}

fn exposure_ns(tov: Tov) -> CuResult<i64> {
    let Tov::Time(time) = tov else {
        return Err("Expected camera exposure time".into());
    };
    time.as_nanos()
        .try_into()
        .map_err(|_| "Exposure exceeds estimator clock".into())
}

impl Freezable for PhoneVio {}

impl CuTask for PhoneVio {
    type Resources<'r> = calibration::Resources;
    type Input<'m> = input_msg!('m, ImuBatch, MonoFrame);
    type Output<'m> = output_msg!(Estimate);

    fn new(_: Option<&ComponentConfig>, resources: Self::Resources<'_>) -> CuResult<Self> {
        let rig = (*resources.rig).clone();
        let session = Session::new(rig.clone(), vec![]).map_err(CuError::from)?;
        Ok(Self {
            session: session.into(),
            rig,
        })
    }

    fn process(
        &mut self,
        _: &CuContext,
        input: &Self::Input<'_>,
        output: &mut Self::Output<'_>,
    ) -> CuResult<()> {
        output.clear_payload();
        output.tov = Tov::None;
        let start = Instant::now();
        let session = self.session.get_mut().map_err(|_| "VIO session poisoned")?;
        if let Some(batch) = input.0.payload() {
            for sample in &batch.samples {
                if !session.push_imu(sample.to_basalt().ok_or("Invalid IMU sample")?) {
                    return Err("Out-of-order IMU sample".into());
                }
            }
        }
        let Some(frame) = input.1.payload() else {
            return Ok(());
        };
        let stamp_ns = exposure_ns(input.1.tov)?;
        if !session.ready(stamp_ns) {
            return Err("Camera time must increase and have IMU coverage".into());
        }
        output.tov = input.1.tov;
        let update = session
            .process(stamp_ns, &frame.pixels)
            .map_err(CuError::from)?;
        let latency_ms = start.elapsed().as_secs_f64() * 1000.;
        let tracks = update
            .tracks
            .iter()
            .map(|&(_, x, y)| sensor_pixel(&self.rig, x, y))
            .collect();
        output.set_payload(Estimate {
            position: update.camera_to_world.translation.cast::<f32>().into(),
            tracks,
            landmarks: session.landmarks(),
            speed: update.state.velocity_world_m_s.norm(),
            latency_ms,
            resets: update.resets,
        });
        Ok(())
    }
}

#[copper_runtime(config = "sim.ron")]
struct Walk {}

fn replay(
    rec: rerun::RecordingStream,
    stop: &AtomicBool,
    paced: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let data = Arc::new(Recording::load()?);
    println!("{}\nhttps://github.com/AaltoVision/ADVIO", data.source);
    let dir = tempfile::tempdir_in("target")?;
    let mut app = Walk::builder()
        .with_log_path(dir.path().join("walk.copper"), Some(32 * 1024 * 1024))?
        .with_resources(|_| resources(rec.clone(), data.clone()))
        .build()?
        .start()?;
    let start = Instant::now();
    let mut frames = 0;
    for time in &data.frame_times {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        if paced {
            std::thread::sleep(
                Duration::from_secs_f64(time - data.frame_times[0]).saturating_sub(start.elapsed()),
            );
        }
        app.run_one_iteration()?;
        frames += 1;
    }
    drop(app.stop()?);
    rec.flush_blocking()?;
    println!("Finished {frames} frames.");
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all("target")?;
    let builder =
        rerun::RecordingStreamBuilder::new("Copper • ADVIO 02").with_blueprint(viewer::layout());
    if std::env::args().any(|arg| arg == "--headless") {
        replay(
            builder.save("target/advio.rrd")?,
            &AtomicBool::new(false),
            false,
        )?;
        println!("Saved target/advio.rrd");
        Ok(())
    } else {
        native::run(builder)
    }
}
