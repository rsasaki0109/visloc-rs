//! Replay the bundled ADVIO walk at sensor time through Copper.
mod advio;
mod native;
mod viewer;
use std::sync::atomic::{AtomicBool, Ordering};

use advio::{Advio, Recording};
use cu29::bincode::{Decode, Encode};
use cu29::prelude::*;
use cu_visloc::msgs::ImuBatch;
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};
use viewer::Viewer;
use visloc_wasm::vio::Session;

/// FFmpeg, the phone tracker and Rerun all consume packed 8-bit luma.
#[derive(Default, Debug, Clone, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct MonoFrame {
    stamp_ns: i64,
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

impl Freezable for PhoneVio {}

impl CuTask for PhoneVio {
    type Resources<'r> = ();
    type Input<'m> = input_msg!('m, ImuBatch, MonoFrame);
    type Output<'m> = output_msg!(Estimate);

    fn new(_: Option<&ComponentConfig>, _: ()) -> CuResult<Self> {
        let rig = Recording::load()?.rig()?;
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
        let (Some(batch), Some(frame)) = (input.0.payload(), input.1.payload()) else {
            output.clear_payload();
            return Ok(());
        };
        let start = Instant::now();
        let session = self.session.get_mut().map_err(|_| "VIO session poisoned")?;
        for sample in &batch.samples {
            session.push_imu(sample.to_basalt().ok_or("Invalid IMU sample")?);
        }
        let update = session
            .process(frame.stamp_ns, &frame.pixels)
            .map_err(CuError::from)?;
        let latency_ms = start.elapsed().as_secs_f64() * 1000.;
        let tracks = update
            .tracks
            .iter()
            .map(|&(_, x, y)| advio::sensor_pixel(&self.rig, x, y))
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
    let data = Recording::load()?;
    println!("{}\nhttps://github.com/AaltoVision/ADVIO", data.source);
    let dir = tempfile::tempdir_in("target")?;
    let mut app = Walk::builder()
        .with_log_path(dir.path().join("walk.copper"), Some(32 * 1024 * 1024))?
        .with_resources(|_| viewer::resources(rec.clone()))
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
