use super::Estimate;
use cu29::prelude::*;
use cu_visloc::msgs::CameraFrame;
use re_sdk::RecordingStream;
use re_sdk_types::{
    archetypes::{Image, LineStrips3D, Points2D, Points3D, Scalars, ViewCoordinates},
    components::Radius,
};

#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct Viewer {
    #[reflect(ignore)]
    rec: RecordingStream,
    path: Vec<[f32; 3]>,
    resets: u32,
    start: Option<i64>,
}

impl Freezable for Viewer {}
impl CuSinkTask for Viewer {
    type Resources<'r> = ();
    type Input<'m> = input_msg!('m, CameraFrame, Estimate);
    fn new(_: Option<&ComponentConfig>, _: ()) -> CuResult<Self> {
        let rec =
            RecordingStream::global(re_sdk::StoreKind::Recording).ok_or("Missing Rerun stream")?;
        rec.log_static("world", &ViewCoordinates::RIGHT_HAND_Z_UP())
            .map_err(|e| CuError::from(e.to_string()))?;
        Ok(Self {
            rec,
            path: vec![],
            resets: 0,
            start: None,
        })
    }
    fn process(&mut self, _: &CuContext, input: &Self::Input<'_>) -> CuResult<()> {
        let (Some(frame), Some(est)) = (input.0.payload(), input.1.payload()) else {
            return Ok(());
        };
        self.draw(frame, est)
            .map_err(|e| CuError::from(e.to_string()))
    }
}

impl Viewer {
    fn draw(
        &mut self,
        frame: &CameraFrame,
        est: &Estimate,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let rec = &self.rec;
        let elapsed = frame.stamp_ns - *self.start.get_or_insert(frame.stamp_ns);
        rec.set_duration_secs("walk", elapsed as f64 * 1e-9);
        let image = &frame.left;
        let gray: Vec<_> = image.pixels.iter().map(|p| (p >> 8) as u8).collect();
        rec.log("camera", &Image::from_l8(gray, [image.width, image.height]))?;
        rec.log(
            "camera/tracks",
            &Points2D::new(est.tracks.iter().copied())
                .with_colors([[53, 255, 180]])
                .with_radii([Radius::new_ui_points(2.)]),
        )?;
        if self.resets != est.resets {
            println!("Estimator reset at {:.2} s", elapsed as f64 * 1e-9);
            self.path.clear();
            self.resets = est.resets;
        }
        self.path.push(est.position);
        rec.log(
            "world/path",
            &LineStrips3D::new([self.path.clone()])
                .with_colors([[255, 145, 70]])
                .with_radii([Radius::new_ui_points(2.)]),
        )?;
        rec.log(
            "world/phone",
            &Points3D::new([est.position])
                .with_colors([[255, 210, 85]])
                .with_radii([Radius::new_ui_points(6.)]),
        )?;
        rec.log(
            "world/landmarks",
            &Points3D::new(est.landmarks.iter().copied())
                .with_colors([[53, 215, 200]])
                .with_radii([Radius::new_ui_points(1.5)]),
        )?;
        for (name, value) in [
            ("tracking/features", est.tracks.len() as f64),
            ("motion/speed_m_s", est.speed),
            ("timing/vio_ms", est.latency_ms),
        ] {
            rec.log(name, &Scalars::new([value]))?;
        }
        if self.path.len().is_multiple_of(150) {
            println!(
                "{:.1} s | {} tracks | {:.2} m/s | {:.1} ms | position {:.1?} m",
                elapsed as f64 * 1e-9,
                est.tracks.len(),
                est.speed,
                est.latency_ms,
                est.position
            );
        }
        Ok(())
    }
}

/// Keep the portrait video and trajectory large, with separate scales for the metrics.
pub fn layout(rec: &RecordingStream) -> re_sdk::RecordingStreamResult<()> {
    use re_sdk::blueprint::{
        components::PanelState, Blueprint, BlueprintPanel, Horizontal, SelectionPanel,
        Spatial2DView, Spatial3DView, TimePanel, TimeSeriesView, Vertical,
    };
    let camera = Spatial2DView::new("ADVIO 02 • Feature tracks")
        .with_origin("camera")
        .with_contents(["/camera/**"]);
    let world = Spatial3DView::new("Camera path and landmarks")
        .with_origin("world")
        .with_contents(["/world/**"]);
    let plots = Vertical::new([
        TimeSeriesView::new("Tracked features")
            .with_contents(["/tracking/**"])
            .into(),
        TimeSeriesView::new("Speed (m/s)")
            .with_contents(["/motion/**"])
            .into(),
        TimeSeriesView::new("VIO processing (ms)")
            .with_contents(["/timing/**"])
            .into(),
    ]);
    let views = Horizontal::new([camera.into(), world.into(), plots.into()])
        .with_column_shares([0.31, 0.45, 0.24]);
    Blueprint::new(views)
        .with_blueprint_panel(BlueprintPanel::from_state(PanelState::Collapsed))
        .with_selection_panel(SelectionPanel::from_state(PanelState::Collapsed))
        .with_time_panel(
            TimePanel::new()
                .with_timeline("walk")
                .with_state(PanelState::Collapsed),
        )
        .send(rec, Default::default())
}
