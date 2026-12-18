//! Replay the bundled ADVIO walk at sensor time through Copper.
mod advio;
mod viewer;

use advio::{Advio, Recording};
use cu29::bincode::{Decode, Encode};
use cu29::prelude::*;
use cu_visloc::msgs::{CameraFrame, ImuBatch};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};
use viewer::Viewer;
use visloc_wasm::vio::Session;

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
    type Input<'m> = input_msg!('m, ImuBatch, CameraFrame);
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
        let gray: Vec<_> = frame.left.pixels.iter().map(|p| (p >> 8) as u8).collect();
        let update = session
            .process(frame.stamp_ns, &gray)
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data = Recording::load()?;
    println!("{}\nhttps://github.com/AaltoVision/ADVIO", data.source);
    let headless = std::env::args().any(|arg| arg == "--headless");
    let rec = re_sdk::RecordingStreamBuilder::new("Copper • ADVIO 02");
    std::fs::create_dir_all("target")?;
    let rec = if headless {
        rec.save("target/advio.rrd")?
    } else {
        rec.serve_grpc_opts("127.0.0.1", 9876, re_sdk::ServerOptions::default())?
    };
    viewer::layout(&rec)?;
    re_sdk::RecordingStream::set_global(re_sdk::StoreKind::Recording, Some(rec.clone()));
    let dir = tempfile::tempdir_in("target")?;
    let mut app = Walk::builder()
        .with_log_path(dir.path().join("walk.copper"), Some(32 * 1024 * 1024))?
        .build()?
        .start()?;
    let _web = if headless {
        None
    } else {
        let web = re_sdk::serve_web_viewer(re_sdk::web_viewer::WebViewerConfig {
            bind_ip: "127.0.0.1".into(),
            connect_to: vec!["rerun+http://127.0.0.1:9876/proxy".into()],
            ..Default::default()
        })?;
        println!(
            "{}?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A9876%2Fproxy",
            web.server_url()
        );
        Some(web)
    };
    let start = Instant::now();
    for time in &data.frame_times {
        if !headless {
            std::thread::sleep(
                Duration::from_secs_f64(time - data.frame_times[0]).saturating_sub(start.elapsed()),
            );
        }
        app.run_one_iteration()?;
    }
    drop(app.stop()?);
    drop(dir);
    re_sdk::RecordingStream::set_global(re_sdk::StoreKind::Recording, None);
    rec.flush_blocking()?;
    println!("Finished {} frames.", data.frame_times.len());
    if headless {
        println!("Saved target/advio.rrd");
    } else {
        println!("Scrub the recording in Rerun. Press Ctrl+C to stop serving.");
        loop {
            std::thread::park();
        }
    }
    Ok(())
}
