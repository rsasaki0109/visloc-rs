//! Exercise the downstream graph without a camera or FFmpeg.
use super::{
    calibration, exposure_ns, image, resources, AdvioImu, AppBundle, CameraImage, Estimate, Luma,
    PhoneVio, Recording, Viewer,
};
use cu29::pool::CuPool;
use cu29::prelude::*;
use std::sync::atomic::AtomicUsize;
use std::sync::{atomic::Ordering, Arc};

#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct TestCamera {
    #[reflect(ignore)]
    buffers: image::Pool,
    #[reflect(ignore)]
    format: cu_sensor_payloads::CuImageBufferFormat,
    cycle: usize,
}

impl Freezable for TestCamera {}
impl CuSrcTask for TestCamera {
    type Resources<'r> = calibration::Resources;
    type Output<'m> = output_msg!(CameraImage);
    fn new(_: Option<&ComponentConfig>, res: Self::Resources<'_>) -> CuResult<Self> {
        let mut format = image::gray_format(res.rig.width, res.rig.height);
        format.stride += 16;
        format.pixel_format = *b"GREY";
        Ok(Self {
            buffers: image::pool("synthetic", format)?,
            format,
            cycle: 0,
        })
    }
    fn process(&mut self, _: &CuContext, out: &mut Self::Output<'_>) -> CuResult<()> {
        self.cycle += 1;
        out.clear_payload();
        out.tov = Tov::None;
        if self.cycle != 2 {
            out.set_payload(CameraImage::new(
                self.format,
                self.buffers.acquire().unwrap(),
            ));
            out.tov = Tov::Time(CuTime::from_nanos(if self.cycle == 1 {
                119627000
            } else {
                186299000
            }));
        }
        Ok(())
    }
}

static CYCLES: AtomicUsize = AtomicUsize::new(0);

#[derive(Reflect)]
pub struct CheckTime;
impl Freezable for CheckTime {}
impl CuSinkTask for CheckTime {
    type Resources<'r> = ();
    type Input<'m> = input_msg!(Estimate);
    fn new(_: Option<&ComponentConfig>, _: ()) -> CuResult<Self> {
        Ok(Self)
    }
    fn process(&mut self, _: &CuContext, input: &Self::Input<'_>) -> CuResult<()> {
        let expected =
            [Some(119627000), None, Some(186299000)][CYCLES.fetch_add(1, Ordering::Relaxed)];
        assert_eq!(
            input.payload().map(|_| exposure_ns(input.tov).unwrap()),
            expected
        );
        Ok(())
    }
}

#[copper_runtime(config = "tests/phone.ron")]
struct TestWalk {}

#[test]
fn swap_camera_and_skip_one_exposure() {
    let dir = tempfile::tempdir_in("target").unwrap();
    let data = Arc::new(Recording::load().unwrap());
    let mut app = TestWalk::builder()
        .with_log_path(dir.path().join("test.copper"), Some(32 * 1024 * 1024))
        .unwrap()
        .with_resources(|_| resources(rerun::RecordingStream::disabled(), data.clone()))
        .build()
        .unwrap()
        .start()
        .unwrap();
    for _ in 0..3 {
        app.run_one_iteration().unwrap();
    }
    drop(app.stop().unwrap());
    assert_eq!(CYCLES.load(Ordering::Relaxed), 3);
}
