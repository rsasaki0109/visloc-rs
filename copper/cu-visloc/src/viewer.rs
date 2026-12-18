use super::{Estimate, MonoFrame};
use cu29::prelude::*;
use rerun::RecordingStream;
use rerun::{
    archetypes::{Image, LineStrips3D, Points2D, Points3D, Scalars, ViewCoordinates},
    components::Radius,
};

// The graph owns its stream, whether it feeds a native viewer or an RRD file.
pub struct ViewerBundle;
bundle_resources!(ViewerBundle: Recording);

impl ResourceBundle for ViewerBundle {
    fn build(
        _: BundleContext<Self>,
        _: Option<&ComponentConfig>,
        _: &mut ResourceManager,
    ) -> CuResult<()> {
        Err(CuError::from(
            "The application must provide the Rerun stream",
        ))
    }
}

pub fn resources(rec: RecordingStream) -> CuResult<ResourceManager> {
    let mut resources = ResourceManager::new(&[ViewerBundleId::COUNT]);
    resources.add_owned(BundleIndex::new(0).key(ViewerBundleId::Recording), rec)?;
    Ok(resources)
}

mod inputs {
    use super::*;
    cu29::resources!({ recording => Owned<RecordingStream> });
}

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
    type Resources<'r> = inputs::Resources;
    type Input<'m> = input_msg!('m, MonoFrame, Estimate);
    fn new(_: Option<&ComponentConfig>, resources: Self::Resources<'_>) -> CuResult<Self> {
        let rec = resources.recording.0;
        rec.log_static("world", &ViewCoordinates::RIGHT_HAND_Z_UP())
            .map_err(|e| CuError::from(e.to_string()))?;
        // Give the viewer a metric reference before the first few
        // millimetres of phone motion determine its initial zoom.
        let grid = (-14..=3)
            .map(|i| {
                let x = 5.0 * i as f32;
                vec![[x, -25., -1.5], [x, 35., -1.5]]
            })
            .chain((-5..=7).map(|i| {
                let y = 5.0 * i as f32;
                vec![[-70., y, -1.5], [15., y, -1.5]]
            }));
        rec.log_static(
            "world/grid",
            &LineStrips3D::new(grid)
                .with_colors([[97, 112, 130]])
                .with_radii([Radius::new_ui_points(0.6)]),
        )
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
        frame: &MonoFrame,
        est: &Estimate,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let rec = &self.rec;
        let elapsed = frame.stamp_ns - *self.start.get_or_insert(frame.stamp_ns);
        rec.set_duration_secs("walk", elapsed as f64 * 1e-9);
        rec.log("camera", &Image::from_l8(frame.pixels.clone(), frame.size))?;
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
            &LineStrips3D::new([self.path.as_slice()])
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
pub fn layout() -> rerun::blueprint::Blueprint {
    use rerun::blueprint::{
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
                .with_play_state(rerun::blueprint::components::PlayState::Following)
                .with_state(PanelState::Collapsed),
        )
}
