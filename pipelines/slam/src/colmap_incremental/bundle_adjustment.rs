//! Faithful (C2-scoped) port of `estimators/bundle_adjustment.{h,cc}`'s
//! `BundleAdjustmentConfig` and the driver COLMAP wires around a Ceres
//! problem in `bundle_adjustment_ceres.cc`.
//!
//! Ported from (commit `64805cb870b574a569dccc34918d95a2db2b2fee`, pinned by
//! `docs/colmap_rig_mapper_port_plan.md` §0):
//! - `src/colmap/estimators/bundle_adjustment.h:77-150` — config surface
//!   ([`BundleAdjustmentConfig`]: `add_image`, `set_constant_rig_from_world_pose`,
//!   `add_variable_point`/`add_constant_point`, `fix_gauge`).
//! - `src/colmap/estimators/cost_functions/reprojection_error.h:389-417` —
//!   `RigReprojErrorConstantRigCostFunctor`, the control-configuration
//!   residual (fixed `sensor_from_rig` baked in as data, variable
//!   `rig_from_world` + `point3D`, fixed camera intrinsics). This is
//!   **reused, not re-derived**: `pipelines/slam/src/bundle.rs`'s
//!   `BaRigObservation`/`add_rig_observation` already implements exactly
//!   this formulation (verified against `bundle.rs`'s `rig_residual_jacobians`
//!   by a research pass during this port — `point_rig = pose.transform(X)`,
//!   `point_sensor = sensor_from_rig.transform(point_rig)`,
//!   `residual = project(point_sensor) - xy`, `sensor_from_rig`/intrinsics
//!   fixed, `pose`/`X` variable), per §3.3's explicit reuse instruction.
//! - `bundle_adjustment_ceres.cc:300-409` (`FixGaugeWithTwoCamsFromWorld`)
//!   and `:262-293` (`FixGaugeWithThreePoints`) — gauge fixing, mapped onto
//!   `bundle.rs`'s `fix_pose`/`fix_landmark` (whole-pose / whole-point
//!   fixes; see module doc below for why this port fixes *whole* poses/
//!   points rather than COLMAP's finer per-DoF gauge fix).
//!
//! ## Deviations from COLMAP, documented per the C2 task brief
//!
//! 1. **Per-image, not per-pose-DoF, config granularity.** COLMAP's
//!    `BundleAdjustmentConfig` is keyed by `image_t`/`rig_t`/`camera_t`
//!    independently. This port's callers (`mapper.rs`) always add or
//!    constant-fix a frame's images as a whole unit (never a lone camera of
//!    a 2-camera rig), so [`BundleAdjustmentConfig`] tracks `image_ids`
//!    (residual inclusion, exactly matching COLMAP) plus `constant_frame_ids`
//!    (pose gauge, one level coarser than COLMAP's per-sensor
//!    `SetConstantSensorFromRigPose`: the config holds every sensor of the
//!    solve constant or none, [`BundleAdjustmentConfig::set_constant_sensors_from_rig`]).
//! 2. **Intrinsics and rig refinement on the native backend only, and
//!    coarser.** `refine_focal_length` / `refine_principal_point` /
//!    `refine_extra_params` apply only when one camera with a focal length
//!    is behind every observation (one focal step on `fx` and `fy`; the
//!    distortion parameters' Jacobian by central differences),
//!    `refine_sensor_from_rig` to every calibrated non-reference sensor of
//!    the observed rigs; the control config (`ba_refine_* = 0`, plan
//!    §0.1/§1.2) leaves all of them off.
//! 3. **Point variable/constant policy now faithfully ports
//!    `ParameterizePoints` (`bundle_adjustment_ceres.cc:538-555`) plus
//!    `AddPointToProblem` (`bundle_adjustment_ceres.cc:819-879`).** COLMAP's
//!    rule: a point is held constant iff `track.Length() >
//!    num_observations_added` (i.e. **not every** observation of that point
//!    was added as a residual to *this* problem) or it is in
//!    `ConstantPoints()`; `VariablePoints()` (only — see below for why
//!    `ConstantPoints()` needs no pull-in) works by additionally pulling in
//!    the point's *remaining* observations from images outside
//!    `config.Images()` as extra residuals with that image's pose baked in
//!    as fixed data (`AddPointToProblem`), so `track.Length() ==
//!    num_observations` holds and it becomes free. This port implements
//!    that pull-in (see [`solve`]'s "Deviation 3" comment) by adding the
//!    outside image's *frame* to the `bundle.rs` problem via `add_pose` +
//!    `fix_pose` (a frame added and immediately fixed is bit-for-bit
//!    equivalent to COLMAP's `ReprojErrorConstantPoseCostFunctor`/
//!    `RigReprojErrorConstantRigCostFunctor` with a baked-constant pose: the
//!    residual formula and its point-Jacobian are identical whether the pose
//!    value is "a Ceres parameter block that happens to be constant" or "not
//!    a parameter block at all", and `bundle.rs`'s existing fixed-pose
//!    handling already excludes it from the reduced camera system) —
//!    relying on this port's calling convention (`mapper.rs` always adds or
//!    constant-fixes a frame's images as a whole unit, module doc point 1)
//!    to guarantee an outside track element's frame is never *also* a
//!    variable frame already in `config.Images()` under a different image id
//!    of the same frame (COLMAP itself does not enforce this and would, in
//!    that corner case, add a second residual that treats the same physical
//!    pose as a frozen snapshot disconnected from its live parameter block —
//!    not reachable by this port's callers).
//!    **`ConstantPoints()` does *not* need the same pull-in**: COLMAP does
//!    call `AddPointToProblem` for them too, but since this control never
//!    refines camera intrinsics (deviation 2) every pulled-in residual for a
//!    constant point would have *both* its point (`SetParameterBlockConstant`
//!    via `ParameterizePoints`) and its camera params
//!    (`SetParameterBlockConstant` via `ParameterizeCameras`,
//!    `constant_camera` is always true here) held constant — i.e. zero free
//!    parameters, hence zero contribution to the Jacobian/gradient/Hessian
//!    of the reduced system either way. Skipping it is therefore a provably
//!    numerically-inert simplification for this control, not a deviation in
//!    the solved system.
//! 4. **Gauge fixing is whole-pose / whole-point**, not COLMAP's per-DoF
//!    `SetParameterization` trick (fixing e.g. only the X-translation
//!    component of one frame while leaving its other 5 DoF free).
//!    `bundle.rs` has no partial-DoF pose fix (confirmed by a research pass
//!    during this port); `Gauge::TwoFramesFromWorld` fixes two whole frame
//!    poses (12 numbers, redundantly over-determining the 7-DoF similarity
//!    gauge — generically forces it to identity, same practical effect as
//!    COLMAP's `TWO_CAMS_FROM_WORLD`) and `Gauge::ThreePoints` fixes three
//!    whole 3D points (9 numbers, same over-determination argument as
//!    COLMAP's `THREE_POINTS`). Numerically these are *stricter* than
//!    COLMAP's fix (more parameters pinned to exact values instead of one
//!    scalar per anchor), which only affects convergence rate/conditioning,
//!    not the solution's metric correctness (§1.6 of the port plan: gauge
//!    fixing is orthogonal to the metric-scale guarantee, which comes from
//!    the fixed `sensor_from_rig` baked into every residual, unaffected by
//!    this port's choice of *which* extra DoF to pin numerically).
//! 5. **Convergence criteria differ from Ceres.** COLMAP's
//!    `BundleAdjustmentOptions` sets Ceres `function_tolerance=0`,
//!    `gradient_tolerance` (10.0 local / 1.0 global, i.e. effectively
//!    "run to `max_num_iterations`"), `parameter_tolerance=0`
//!    (`incremental_pipeline.cc:201-210,244-249`) — i.e. COLMAP's control
//!    essentially disables early Ceres convergence checks and always runs
//!    the full iteration budget (local 25, global 50, doubled + halved
//!    tolerances for the first <10 frames). `bundle.rs`'s LM loop instead
//!    uses `step_tolerance`/`cost_tolerance`/`relative_cost_tolerance`
//!    (different quantities: parameter-step norm and absolute/relative
//!    cost decrease, not a gradient-norm test) — this port sets
//!    `max_iterations` from COLMAP's local/global defaults and otherwise
//!    keeps `BaConfig::default()`'s already-tight `step_tolerance=1e-7`/
//!    `cost_tolerance=1e-9`, which in practice also drives most solves to
//!    (or near) the iteration cap on non-trivial problems; exact
//!    iteration-by-iteration parity with Ceres is not claimed (§6 risk in
//!    the port plan).

use std::collections::BTreeSet;

use nalgebra::Point3;

use crate::bundle::{BaConfig, BaRigObservation, BundleAdjustment};
use visloc_core::geometry::{Pose, SE3};

use super::reconstruction::Reconstruction;
use super::rig_ba_solver::{
    Lens, Obs, ObsCamera, ObsCameraTable, PointMajorObs, RigBaInput, RigObs,
};
use super::types::{CameraT, FrameT, ImageT, Point2DT, Point3DT, RigT, SensorT};

/// Port of `BundleAdjustmentGauge` (`bundle_adjustment.h:47-48`). See module
/// doc deviation 4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Gauge {
    /// New (2026-09-16): fix a single whole frame (6 DoF). Because this
    /// port's `sensor_from_rig` baseline is a hard-fixed (non-optimized)
    /// parameter, metric scale is already pinned, so the remaining gauge is
    /// the 6-DoF rigid one. This is closer to COLMAP's
    /// `FixGaugeWithTwoCamsFromWorld` (frame 1 whole + frame 2's largest
    /// baseline translation axis = 7 DoF, where the 7th is the scale axis
    /// this port hard-fixes) than the previous whole-two-frame 12-DoF choice.
    OneFrameFromWorld,
    #[default]
    Unspecified,
    TwoFramesFromWorld,
    ThreePoints,
}

/// Port of `BundleAdjustmentConfig` (`bundle_adjustment.h:77-150`). See
/// module doc deviation 1 for the per-image (not per-sensor) granularity.
#[derive(Debug, Clone, Default)]
pub struct BundleAdjustmentConfig {
    image_ids: BTreeSet<ImageT>,
    constant_frame_ids: BTreeSet<FrameT>,
    constant_point3d_ids: BTreeSet<Point3DT>,
    variable_point3d_ids: BTreeSet<Point3DT>,
    gauge: Gauge,
    constant_intrinsics: bool,
    constant_sensors_from_rig: bool,
    centre_priors: Vec<ImageCentrePrior>,
}

/// A prior on an image's camera centre in the world (e.g. its GPS fix): the
/// residual `(C - position) * sqrt(weights)` joins the reprojection's.
#[derive(Debug, Clone, Copy)]
pub struct ImageCentrePrior {
    pub image_id: ImageT,
    pub position: Point3<f64>,
    /// `1 / sigma^2` per axis, 0 for an unknown one.
    pub weights: nalgebra::Vector3<f64>,
    /// Scale of a Cauchy loss on the normalised residual.
    pub loss_scale: Option<f64>,
}

impl BundleAdjustmentConfig {
    pub fn new() -> Self {
        Self::default()
    }

    /// Priors on the centres of images in the problem. Their images must be
    /// their frames' reference sensors (the frame's origin is constrained).
    /// Native backend only, which [`solve`] then always uses.
    pub fn set_centre_priors(&mut self, priors: Vec<ImageCentrePrior>) {
        self.centre_priors = priors;
    }

    pub fn add_image(&mut self, image_id: ImageT) {
        self.image_ids.insert(image_id);
    }

    /// Convenience matching mapper.rs's usual call pattern: add every image
    /// of `frame_id`.
    pub fn add_frame(&mut self, recon: &Reconstruction, frame_id: FrameT) {
        for image_id in recon.frame(frame_id).image_ids() {
            self.add_image(image_id);
        }
    }

    pub const fn images(&self) -> &BTreeSet<ImageT> {
        &self.image_ids
    }

    pub fn num_images(&self) -> usize {
        self.image_ids.len()
    }

    /// Port of `SetConstantRigFromWorldPose` (`bundle_adjustment.h`).
    pub fn set_constant_rig_from_world_pose(&mut self, frame_id: FrameT) {
        self.constant_frame_ids.insert(frame_id);
    }

    pub fn add_variable_point(&mut self, point3d_id: Point3DT) {
        self.variable_point3d_ids.insert(point3d_id);
    }

    pub fn add_constant_point(&mut self, point3d_id: Point3DT) {
        self.constant_point3d_ids.insert(point3d_id);
    }

    pub const fn fix_gauge(&mut self, gauge: Gauge) {
        self.gauge = gauge;
    }

    /// COLMAP's `SetConstantCamIntrinsics` for the solve's (single) camera:
    /// local BA holds a camera constant unless every registered image of it
    /// is in the window (`incremental_mapper.cc:1036-1065`).
    pub const fn set_constant_intrinsics(&mut self) {
        self.constant_intrinsics = true;
    }

    /// COLMAP's `SetConstantSensorFromRigPose` for every sensor of the solve:
    /// local BA holds a rig's sensors constant unless every registered frame
    /// of it is in the window (`incremental_mapper.cc:1036-1065`).
    pub const fn set_constant_sensors_from_rig(&mut self) {
        self.constant_sensors_from_rig = true;
    }
}

/// Port of `BundleAdjustmentOptions`'s control-relevant subset
/// (`bundle_adjustment_ceres.h`, `incremental_pipeline.cc:192-282`'s
/// `LocalBundleAdjustment`/`GlobalBundleAdjustment` factories). See module
/// doc deviation 5 for why only `max_iterations` is threaded through to
/// `bundle.rs`'s `BaConfig`.
/// C2.5: which BA solver backend `solve` dispatches to. `Native`
/// ([`super::rig_ba_solver`]) is a from-scratch, contiguous-`Vec`,
/// `rayon`-parallel, block-Cholesky-Schur Levenberg-Marquardt solver written
/// to replace `Legacy`'s measured ~340ms/iteration BTreeMap-indexed, dense-
/// Schur `bundle::BundleAdjustment::optimize` path (infeasible past ~10k
/// frames at global-BA scale). `Legacy` is kept selectable for
/// regression/parity checks (`rig_ba_solver`'s `native_vs_legacy_*` tests)
/// and as an escape hatch. See `super::rig_ba_solver`'s module doc for the
/// Native solver's full design (residual model, parameterization, trust
/// region, citations).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BaBackend {
    #[default]
    Native,
    Legacy,
}

/// A/B switch for the "Deviation 3" pull-in behavior documented above
/// (`AddPointToProblem`, `bundle_adjustment_ceres.cc:819-879`). Added after
/// a 5k-frame real-data A/B (lead review) showed the literal COLMAP pull-in
/// regressing ATE relative to the pre-pull-in snapshot at that scale (0.273m
/// -> 0.699m holding the DLT pose solver fixed) despite this port's pull-in
/// mechanics re-auditing clean against COLMAP line-for-line (see this
/// module's `solve()` doc comment on the re-audit) — kept as a live A/B
/// lever pending further investigation, not because a coding bug was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LocalBaPointPolicy {
    /// Faithful `AddPointToProblem` pull-in (this module's "Deviation 3"
    /// fix): a point explicitly requested variable
    /// (`BundleAdjustmentConfig::add_variable_point`) gets its *entire*
    /// track pulled in, including observations from frames outside the
    /// window (added with their pose held fixed).
    #[default]
    Colmap,
    /// A point is variable iff its *entire* track is already inside
    /// `config.image_ids` (`track_fully_in_window`) — an explicit
    /// `add_variable_point` request is honored only when the track is
    /// *already* fully in the window, otherwise the point falls back to
    /// constant. **Not** the pre-C2.6 rule (confirmed by a 2.5k real-data
    /// A/B: this policy underperforms the pre-C2.6 snapshot, 0.198m vs
    /// 0.105m ATE with the DLT pose solver held fixed) — see
    /// [`LocalBaPointPolicy::VariableWithoutPullIn`] for that. Kept as a
    /// distinct, already-tested A/B point rather than removed.
    WindowOnly,
    /// The actual pre-C2.6 rule, restored verbatim from
    /// `git show 053f6e4:.../bundle_adjustment.rs`: a point is variable iff
    /// `add_variable_point` was called for it *or* its track is fully in the
    /// window — same variable/constant *decision* as [`LocalBaPointPolicy::Colmap`]
    /// — but, unlike `Colmap`, an explicitly-variable point whose track
    /// leaves the window is **never pulled in**: it is optimized as a free
    /// point using only whichever of its observations happen to already be
    /// residuals in this problem (i.e. only its in-window observations —
    /// the rest are simply omitted, not added with a fixed pose). This is
    /// what `add_variable_point` alone did before this session's
    /// COLMAP-faithful `AddPointToProblem` pull-in fix.
    VariableWithoutPullIn,
}

/// Port of `CeresBundleAdjustmentOptions::LossFunctionType`
/// (`bundle_adjustment_ceres.h`) restricted to the three variants COLMAP's
/// control actually reaches (`TRIVIAL`, `SOFT_L1`, `CAUCHY` — `HUBER` is
/// never selected by any call site this port implements, see [`solve`]'s
/// doc for the full per-call-site audit, so it is not ported). The `f64`
/// payload on `SoftL1`/`Cauchy` is Ceres' loss-function `scale` parameter
/// `a` (`CeresBundleAdjustmentOptions::loss_function_scale`, or
/// `AbsolutePoseRefinementOptions::loss_function_scale` for the
/// GP3P-refinement call site — see [`super::rig_ba_solver::evaluate_loss`]
/// for where `a` enters the `rho(s)` formula). Evaluated/applied by
/// [`super::rig_ba_solver`]'s `Corrector` (a direct port of Ceres'
/// `internal/ceres/corrector.{h,cc}`); see that module's doc.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum LossFunction {
    #[default]
    Trivial,
    SoftL1(f64),
    Cauchy(f64),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BundleAdjustmentOptions {
    pub max_num_iterations: usize,
    pub backend: BaBackend,
    pub local_ba_point_policy: LocalBaPointPolicy,
    pub loss_function: LossFunction,
    /// Port of Ceres `BundleAdjustmentOptions::refine_points3D`
    /// (`estimators/bundle_adjustment.h:191`, default `true`). When `false`,
    /// `solve` keeps every landmark constant, mirroring
    /// `ParameterizePoints`' `!refine_points3D` branch
    /// (`bundle_adjustment_ceres.cc:546`).
    pub refine_points3d: bool,
    /// Optional **relative** gradient stopping criterion (Ceres
    /// `gradient_tolerance` semantics, see
    /// `rig_ba_solver::optimize_with_tolerance`). `None` keeps this port's
    /// legacy absolute `‖g‖_∞ <= 1e-4` criterion; COLMAP uses `1.0` for
    /// global BA and `10.0` for local BA (`incremental_pipeline.cc:244,201`).
    pub gradient_tolerance_rel: Option<f64>,
    /// COLMAP's `BundleAdjustmentOptions::refine_focal_length` /
    /// `refine_principal_point` (`bundle_adjustment.h`; the pipeline's
    /// `ba_refine_*`). Applied to the solve's camera when every observation
    /// shares one PINHOLE/SIMPLE_PINHOLE camera and the config does not
    /// hold it constant (see [`BundleAdjustmentConfig::set_constant_intrinsics`]);
    /// the native backend only, below its iterative-solve size. Off by
    /// default (the port's controls hold intrinsics fixed).
    pub refine_focal_length: bool,
    pub refine_principal_point: bool,
    /// COLMAP's `refine_extra_params` (`ba_refine_extra_params`): the same
    /// camera's distortion parameters
    /// ([`visloc_core::types::CameraModel::extra_param_indices`]) join the
    /// camera block, under the same conditions. Off by default.
    pub refine_extra_params: bool,
    /// COLMAP's `refine_sensor_from_rig` (`ba_refine_sensor_from_rig`): the
    /// non-reference sensors' `sensor_from_rig` poses of the observed rigs
    /// become parameter blocks unless the config holds them constant
    /// ([`BundleAdjustmentConfig::set_constant_sensors_from_rig`]); native
    /// backend only. Off by default.
    pub refine_sensor_from_rig: bool,
}

impl BundleAdjustmentOptions {
    /// `kDefaultCeresLocalMaxNumIterations` (`incremental_pipeline.cc:47`).
    /// `loss_function`: `LocalBundleAdjustment()` sets `SOFT_L1` with
    /// `loss_function_scale = 1.0` (`incremental_pipeline.cc:217-219`).
    /// Callers driving `IterativeLocalRefinement`'s multi-iteration loop
    /// (`mapper.rs::iterative_local_refinement`) must downgrade this to
    /// `Trivial` after the first iteration themselves — see that function's
    /// doc for the exact COLMAP citation
    /// (`sfm/incremental_mapper.cc:1277-1281`, "Only use robust cost
    /// function for first iteration"); `local()` alone always returns the
    /// first-iteration (robust) configuration.
    pub fn local() -> Self {
        Self {
            max_num_iterations: 25,
            backend: BaBackend::default(),
            local_ba_point_policy: LocalBaPointPolicy::default(),
            loss_function: LossFunction::SoftL1(1.0),
            refine_points3d: true,
            // COLMAP's `LocalBundleAdjustment()` sets the Ceres-relative
            // `gradient_tolerance = 10.0` (`incremental_pipeline.cc:201`),
            // which real Ceres satisfies after ~1 iteration. Matching it is
            // the local-BA counterpart of the global-BA convergence fix
            // (docs/colmap_rig_mapper_port_plan.md §9.1).
            gradient_tolerance_rel: Some(10.0),
            refine_focal_length: false,
            refine_principal_point: false,
            refine_extra_params: false,
            refine_sensor_from_rig: false,
        }
    }
    /// `kDefaultCeresGlobalMaxNumIterations` (`incremental_pipeline.cc:48`).
    /// `local_ba_point_policy` is moot for global BA: `adjust_global_bundle`
    /// never calls `add_variable_point` (every point's track is trivially
    /// "fully in window" once every registered frame is in the config), so
    /// the pull-in branch never fires there either way — kept in sync with
    /// `local()` purely so a single CLI flag can set both without the field
    /// being silently ignored for one of the two call sites.
    /// `loss_function`: `GlobalBundleAdjustment()` sets `TRIVIAL`
    /// (`incremental_pipeline.cc:267-268`) — every `IterativeGlobalRefinement`
    /// iteration uses the *same* `ba_options` unchanged
    /// (`sfm/incremental_mapper.cc:1286-1317`; unlike local refinement there
    /// is no per-iteration loss switch for global BA).
    pub fn global() -> Self {
        Self {
            max_num_iterations: 50,
            backend: BaBackend::default(),
            local_ba_point_policy: LocalBaPointPolicy::default(),
            loss_function: LossFunction::Trivial,
            // COLMAP's global BA refines structure (`refine_points3D=true`)
            // and stops on the Ceres-relative `gradient_tolerance=1.0`
            // (`incremental_pipeline.cc:244`), which real Ceres reaches after
            // ~1-2 iterations (see docs/colmap_rig_mapper_port_plan.md §8.4).
            refine_points3d: true,
            gradient_tolerance_rel: Some(1.0),
            refine_focal_length: false,
            refine_principal_point: false,
            refine_extra_params: false,
            refine_sensor_from_rig: false,
        }
    }
}

fn visloc_slam_bundle_observation(
    keyframe_id: u64,
    landmark_id: u64,
    xy: nalgebra::Point2<f64>,
) -> crate::BaObservation {
    crate::BaObservation {
        keyframe_id,
        landmark_id,
        xy,
    }
}

fn sensor_from_rig_for_image(recon: &Reconstruction, image_id: ImageT) -> SE3 {
    let image = recon.image(image_id);
    let frame = recon.frame(image.frame_id);
    let rig = recon.rig(frame.rig_id());
    let sensor_id = SensorT::camera(image.camera_id);
    if rig.is_ref_sensor(sensor_id) {
        SE3::identity()
    } else {
        rig.sensor_from_rig(sensor_id)
    }
}

/// Port of `CreateDefaultBundleAdjuster(...)->Solve()` for this control's
/// exact case (fixed `sensor_from_rig`, fixed intrinsics, trivial loss —
/// see module doc). Builds one `bundle.rs::BundleAdjustment` problem from
/// every image in `config`, solves it, and writes optimized frame poses /
/// point positions back into `recon`. Returns `true` iff the solve
/// succeeded and produced a usable solution (mirrors
/// `summary->IsSolutionUsable()`).
///
/// ## Pull-in re-audit (5k real-data regression, lead review)
/// A 5k-frame real-data A/B showed `Colmap`'s literal pull-in regressing ATE
/// relative to the pre-pull-in snapshot (holding the DLT pose solver fixed:
/// 0.273m -> 0.699m; COLMAP itself: 0.123m at this scale). Re-audited every
/// mechanical detail against COLMAP with fresh eyes; found no coding bug:
/// - **(a) Which points are pulled in?** Only `config.VariablePoints()`
///   (`bundle_adjustment_ceres.h:616-618`'s constructor loop calling
///   `AddPointToProblem` for `config_.VariablePoints()`), i.e. only the
///   caller-chosen set — `AdjustLocalBundle` populates it from its
///   `point3D_ids` argument (the triangulator's `ModifiedPoints3D()`, *not*
///   "every point observed by a window image"), filtered to
///   `!point3D.HasError() || track.Length() <= 15`
///   (`incremental_mapper.cc:1067-1080`, "make sure we refine all new and
///   short-track 3D points, no matter if they are fully contained in the
///   local image set or not" — pull-in for exactly these points is the
///   documented *intent*, not a side effect). `mapper.rs::adjust_local_bundle`
///   already reproduces this filter faithfully (its own `MAX_TRACK_LENGTH`
///   constant) — confirmed unchanged by this session's work.
/// - **(b) Must pulled-in images be registered?** `AddPointToProblem` never
///   checks `HasPose()`/`IsRegistered()` explicitly — it relies on the
///   invariant that a `Point3D`'s track only ever contains observations from
///   currently-registered images (deregistration removes the observation,
///   `DeRegisterFrameEvent`/`ObservationManager`). This port maintains the
///   same invariant (`observation_manager.rs`'s deregister path removes
///   track elements); a pulled-in image's frame is therefore always
///   currently registered, but its **pose value may be stale** relative to
///   the *last* global BA — this is true of COLMAP's own pull-in too (it
///   reads `image.FramePtr()->RigFromWorld()`, whatever is currently
///   stored, `bundle_adjustment_ceres.cc:852,863`), so staleness itself is
///   not a deviation from COLMAP, but see the hypothesis below.
/// - **(c) Do pulled-in images contribute their *other* residuals?** No —
///   `AddPointToProblem` adds exactly one residual per track element (the
///   *specific* `(point3D_id, track_el.image_id)` observation), never the
///   pulled-in image's other 2D points against other 3D points
///   (`bundle_adjustment_ceres.cc:839-878`). This port's pull-in loop adds
///   exactly one `BaRigObservation` per track element for the same reason —
///   confirmed matching.
/// - **(d) How is the pulled-in image's pose held constant?** Not via
///   `SetParameterBlockConstant` on an existing block — the pose is never a
///   Ceres parameter for that residual at all; `ReprojErrorConstantPoseCostFunctor`
///   bakes `cam_from_world` as plain data (`bundle_adjustment_ceres.cc:852-859`,
///   `:865-870`). This port's `ba.add_pose(..); ba.fix_pose(..)` is the
///   bit-for-bit equivalent given `bundle.rs`'s existing (pre-dating this
///   port) fixed-pose handling: a fixed frame is excluded from
///   `free_frame_slot` entirely (`rig_ba_solver.rs`'s `Problem::free_frame_slot`),
///   so it never gets a column/row in the reduced camera system — confirmed
///   by `native_constant_frames_and_points_unchanged` and this session's new
///   `local_ba_pulls_in_out_of_window_observation_for_variable_point` test
///   (outside pose asserted bit-identical after solve).
/// - **(e) Schur elimination when one fixed frame is shared by many pulled-in
///   points?** Re-checked `rig_ba_solver.rs::linearize_point`: a fixed
///   frame's observations still fold into `hpp`/`bp` (point block,
///   unconditional) but never receive a `bc`/`diag`/`hcp` slot (guarded by
///   `target_frames.binary_search`, and `target_frames` is built from
///   *free* frames only — `point_free_frames`, `build_reduced_system_pattern`).
///   Multiple points sharing the same fixed frame each independently fold
///   their own contribution into their own `hpp`/`bp`; there is no shared,
///   frame-indexed accumulator a fixed frame could corrupt. No indexing bug
///   found.
/// - **Bug hunt (task 3):** re-checked for (i) double-adding a window-image
///   observation via pull-in — guarded by `config.image_ids.contains(...)`
///   `continue`, confirmed exercised by the existing test; (ii) wrong
///   `sensor_from_rig` for the pulled-in image — uses the same
///   `sensor_from_rig_for_image` helper as every other call site; (iii) a
///   pulled-in frame being eligible for `Gauge::TwoFramesFromWorld` — that
///   gauge is only used by `adjust_global_bundle`, which never populates
///   `variable_point3d_ids` at all (every point's track is trivially "fully
///   in window" there), so pull-in structurally cannot interact with it;
///   `Gauge::ThreePoints` (used by local BA) selects from `added_points`
///   filtered to not-yet-fixed, matching COLMAP's own "any unfixed point
///   qualifies" `FixGaugeWithThreePoints` rule exactly. **No coding bug
///   found in (a)-(e) or the bug-hunt list.**
/// - **Leading hypothesis (untested against real data, per instructions):**
///   the regression is a genuine large-scale interaction between two
///   *independently* faithful, already-documented pieces: pulling in a
///   revisited old point's full (possibly wide-track, temporally-distant)
///   track as hard constraints compounds when combined with this module's
///   own **deviation 4** (whole-pose/whole-point `Gauge::ThreePoints`
///   gauge-fixing is strictly more rigid than COLMAP's per-DoF
///   `SetParameterization`) and **deviation 5**/6 (this port's LM
///   convergence criteria differ from Ceres', plausibly letting a
///   pulled-in-biased local window run further from its window-only optimum
///   in the allotted iterations than COLMAP's `gradient_tolerance=1e-4`
///   Ceres solve would). Both are pre-existing, independently-documented
///   deviations, not introduced by the pull-in fix itself — flagged for
///   follow-up, not fixed here. [`LocalBaPointPolicy`] is the requested A/B
///   lever pending the lead's own real-data A/B.
///
/// Every point observed by at least one image in `images`.
///
/// COLMAP's `AddImageToProblem` (`bundle_adjustment_ceres.cc:678`) creates a
/// residual (hence a point parameter block) for every observation whose
/// `point3D_id` is valid and not `IsIgnoredPoint`, so a global config (all
/// registered frames) parameterizes every observed point. `ParameterizePoints`
/// (`:538`) then keeps each one variable iff `refine_points3D` and its track
/// is fully observed in the problem.
pub fn points_observed_by(recon: &Reconstruction, images: &BTreeSet<ImageT>) -> BTreeSet<Point3DT> {
    recon
        .points3d()
        .iter()
        .filter(|(_, point3d)| {
            point3d
                .track
                .iter()
                .any(|element| images.contains(&element.image_id))
        })
        .map(|(&point3d_id, _)| point3d_id)
        .collect()
}

/// The point policy of [`solve`] for one point: whether it is variable and
/// whether its out-of-window track observations are pulled in.
fn point_policy(
    options: &BundleAdjustmentOptions,
    config: &BundleAdjustmentConfig,
    point3d_id: Point3DT,
    track_fully_in_window: bool,
) -> (bool, bool) {
    // Three-way `LocalBaPointPolicy` branch (see each variant's doc):
    // `Colmap` and `VariableWithoutPullIn` both honor an explicit
    // `add_variable_point` request unconditionally (the *variable vs.
    // constant decision* is identical); `WindowOnly` only honors it
    // when the track is already fully in the window. Only `Colmap`
    // then pulls in the rest of the track as extra fixed-pose
    // residuals; `VariableWithoutPullIn` (the actual pre-C2.6 rule,
    // restored from `git show 053f6e4`) leaves the point free but
    // optimizes it from only whichever observations already happen to
    // be in this problem (its in-window observations) — the outside
    // ones are simply never added, not pulled in with a fixed pose.
    let explicit_variable = config.variable_point3d_ids.contains(&point3d_id);
    let honor_explicit_variable = matches!(
        options.local_ba_point_policy,
        LocalBaPointPolicy::Colmap | LocalBaPointPolicy::VariableWithoutPullIn
    );
    // `ParameterizePoints` (`bundle_adjustment_ceres.cc:546`): a point
    // is constant when `!refine_points3D` or when its track is longer
    // than the number of observations added to this problem (the
    // latter is exactly `!track_fully_in_window`).
    let variable = options.refine_points3d
        && !config.constant_point3d_ids.contains(&point3d_id)
        && (track_fully_in_window || (honor_explicit_variable && explicit_variable));
    // `AddPointToProblem` (`bundle_adjustment_ceres.cc:819-879`): pull in
    // every remaining track observation from images outside
    // `config.Images()`, with that image's pose baked in as fixed data, so
    // the point sees its *entire* track (matching `ParameterizePoints`'s
    // `track.Length() == num_observations` free condition exactly instead
    // of only seeing the in-window subset).
    let pull_in = variable
        && options.local_ba_point_policy == LocalBaPointPolicy::Colmap
        && explicit_variable
        && !track_fully_in_window;
    (variable, pull_in)
}

/// Windows of at most this many images (every local BA) collect their
/// points through a bitmap ([`solve_native`]); larger ones in parallel.
const DEDUP_BITMAP_MAX_IMAGES: usize = 64;

/// The share of a solve's keypoints, nearest the principal point first, that
/// a refined lens must keep imaging ([`SharedLens::keeping_reach`]). The
/// last 1% sit at the image's very edge, where a fisheye's dark rim meets
/// its image circle. On FIORD's 200° lens they lie from about 100° off the
/// axis out. There a polynomial fitted to the rest is free to turn back,
/// and holding it bends the fit inside: on one scene it cost 0.4–0.8 dB of
/// held-out PSNR.
///
/// [`SharedLens::keeping_reach`]: super::rig_ba_solver::SharedLens::keeping_reach
const REACH_KEYPOINT_SHARE: f64 = 0.99;

/// [`solve`] for the native solver: the same problem as [`solve_legacy`]
/// (frames, points, gauge, and every observation in the same order), built
/// point by point from the tracks instead of image by image.
///
/// [`solve_legacy`] lists the observations image by image (`config.Images()`
/// ascending, then 2D points ascending), appends the pulled-in ones point by
/// point in track order, and the solver then groups them by point with a
/// stable sort. A point's group is therefore its in-window track elements
/// sorted by `(image_id, point2d_idx)` followed by its pulled-in elements in
/// track order — which this builds directly from the track, in parallel,
/// without the image-ordered list (on a global BA, two copies of every
/// observation and most of the setup time).
fn solve_native(
    options: &BundleAdjustmentOptions,
    config: &BundleAdjustmentConfig,
    recon: &mut Reconstruction,
) -> bool {
    use rayon::prelude::*;
    let solve_started = crate::time_compat::Instant::now();

    let frame_ids: BTreeSet<FrameT> = config
        .image_ids
        .iter()
        .map(|&image_id| recon.image(image_id).frame_id)
        .collect();
    let max_image_id = *config.image_ids.last().expect("non-empty");
    let mut in_window = vec![false; max_image_id as usize + 1];
    for &image_id in &config.image_ids {
        in_window[image_id as usize] = true;
    }
    let in_window = |image_id: ImageT| in_window.get(image_id as usize).copied().unwrap_or(false);

    // Every point observed in the window, plus the configured ones
    // (`AddPointToProblem` for `config.VariablePoints()`/`ConstantPoints()`),
    // ascending and distinct.
    let mut added_points: Vec<Point3DT>;
    if config.image_ids.len() <= DEDUP_BITMAP_MAX_IMAGES {
        // A local BA's window sees each point about three times: a bitmap
        // over point ids keeps the first sighting, so only the distinct
        // points are sorted.
        let mut seen_point: Vec<u64> = Vec::new();
        added_points = Vec::new();
        let mut add_point = |id: Point3DT| {
            let (word, bit) = ((id / 64) as usize, id % 64);
            if word >= seen_point.len() {
                seen_point.resize(word + 1, 0);
            }
            if seen_point[word] & (1 << bit) == 0 {
                seen_point[word] |= 1 << bit;
                added_points.push(id);
            }
        };
        for &image_id in &config.image_ids {
            for point2d in &recon.image(image_id).points2d {
                if let Some(id) = point2d.point3d_id {
                    add_point(id);
                }
            }
        }
        for &id in config
            .variable_point3d_ids
            .iter()
            .chain(&config.constant_point3d_ids)
        {
            add_point(id);
        }
        added_points.par_sort_unstable();
    } else {
        let image_ids: Vec<ImageT> = config.image_ids.iter().copied().collect();
        let per_image: Vec<Vec<Point3DT>> = image_ids
            .par_iter()
            .map(|&image_id| {
                recon
                    .image(image_id)
                    .points2d
                    .iter()
                    .filter_map(|point2d| point2d.point3d_id)
                    .collect()
            })
            .collect();
        added_points = Vec::with_capacity(
            per_image.iter().map(Vec::len).sum::<usize>()
                + config.variable_point3d_ids.len()
                + config.constant_point3d_ids.len(),
        );
        for ids in &per_image {
            added_points.extend_from_slice(ids);
        }
        added_points.extend(&config.variable_point3d_ids);
        added_points.extend(&config.constant_point3d_ids);
        drop(per_image);
        added_points.par_sort_unstable();
        added_points.dedup();
    }

    struct PointPlan {
        xyz: Point3<f64>,
        variable: bool,
        /// In-window track elements, then pulled-in ones.
        n_window: usize,
        n_pulled: usize,
    }
    let plans: Vec<PointPlan> = added_points
        .par_iter()
        .map(|&point3d_id| {
            let point = recon.point3d(point3d_id);
            let n_window = point
                .track
                .iter()
                .filter(|el| in_window(el.image_id))
                .count();
            let (variable, pull_in) =
                point_policy(options, config, point3d_id, n_window == point.track.len());
            PointPlan {
                xyz: point.xyz,
                variable,
                n_window,
                n_pulled: if pull_in {
                    point.track.len() - n_window
                } else {
                    0
                },
            }
        })
        .collect();
    let mut point_obs_range: Vec<(u32, u32)> = Vec::with_capacity(plans.len());
    let mut n_obs = 0usize;
    for plan in &plans {
        let len = plan.n_window + plan.n_pulled;
        point_obs_range.push((n_obs as u32, (n_obs + len) as u32));
        n_obs += len;
    }
    if n_obs == 0 || added_points.is_empty() {
        return false;
    }
    // Each point's observations in problem order, filled in place: its
    // in-window track elements sorted by `(image_id, point2d_idx)`, then
    // its pulled-in ones in track order.
    let mut keys: Vec<(ImageT, Point2DT)> = vec![(0, 0); n_obs];
    let mut chunks: Vec<&mut [(ImageT, Point2DT)]> = Vec::with_capacity(plans.len());
    let mut rest = keys.as_mut_slice();
    for plan in &plans {
        let (chunk, tail) = rest.split_at_mut(plan.n_window + plan.n_pulled);
        chunks.push(chunk);
        rest = tail;
    }
    chunks
        .into_par_iter()
        .zip(&added_points)
        .zip(&plans)
        .for_each(|((chunk, &point3d_id), plan)| {
            let track = &recon.point3d(point3d_id).track;
            let (window, pulled) = chunk.split_at_mut(plan.n_window);
            for (slot, el) in window
                .iter_mut()
                .zip(track.iter().filter(|el| in_window(el.image_id)))
            {
                *slot = (el.image_id, el.point2d_idx);
            }
            window.sort_unstable();
            for (slot, el) in pulled
                .iter_mut()
                .zip(track.iter().filter(|el| !in_window(el.image_id)))
            {
                *slot = (el.image_id, el.point2d_idx);
            }
        });

    // Frames pulled in purely to hold a fixed, baked-constant pose for a
    // variable point's out-of-window observations; never written back.
    let mut pulled_frame_ids: BTreeSet<FrameT> = BTreeSet::new();
    let mut max_obs_image_id = max_image_id;
    for (plan, &(_, end)) in plans.iter().zip(&point_obs_range) {
        let end = end as usize;
        for &(image_id, _) in &keys[end - plan.n_pulled..end] {
            max_obs_image_id = max_obs_image_id.max(image_id);
            let frame_id = recon.image(image_id).frame_id;
            if !frame_ids.contains(&frame_id) {
                pulled_frame_ids.insert(frame_id);
            }
        }
    }

    // Frames ascending (window and pulled-in), as the solver indexes them.
    let all_frame_ids: Vec<FrameT> = frame_ids.union(&pulled_frame_ids).copied().collect();
    let mut frame_fixed: Vec<bool> = all_frame_ids
        .iter()
        .map(|id| config.constant_frame_ids.contains(id) || pulled_frame_ids.contains(id))
        .collect();
    let mut point_fixed: Vec<bool> = plans.iter().map(|plan| !plan.variable).collect();
    let n_gauge_frames = match config.gauge {
        Gauge::OneFrameFromWorld => 1,
        Gauge::TwoFramesFromWorld => 2,
        _ => 0,
    };
    if n_gauge_frames > 0 {
        let candidates: Vec<usize> = frame_ids
            .iter()
            .map(|id| all_frame_ids.binary_search(id).expect("window frame"))
            .filter(|&idx| !frame_fixed[idx])
            .take(n_gauge_frames)
            .collect();
        for idx in candidates {
            frame_fixed[idx] = true;
        }
    }
    if config.gauge == Gauge::ThreePoints {
        for fixed in point_fixed.iter_mut().filter(|fixed| !**fixed).take(3) {
            *fixed = true;
        }
    }

    // Per observed image: its frame's index and its camera as the solver
    // reads them (an index into `cameras`, shared by the images with the
    // same intrinsics and sensor). An unsupported camera model fails the
    // solve.
    struct ImageInfo {
        frame_idx: u32,
        camera: u32,
    }
    let mut cameras = ObsCameraTable::default();
    // One lens per camera, shared by its images (and so by their entries
    // in `cameras`).
    let mut lenses: std::collections::HashMap<CameraT, Option<std::sync::Arc<Lens>>> =
        std::collections::HashMap::new();
    // The refined sensors: each observed rig's calibrated non-reference
    // sensors, in (rig, sensor) order.
    let refine_sensors = options.refine_sensor_from_rig && !config.constant_sensors_from_rig;
    let mut refined_sensors: Vec<(RigT, SensorT)> = Vec::new();
    let mut observed = vec![false; max_obs_image_id as usize + 1];
    for &image_id in &config.image_ids {
        observed[image_id as usize] = true;
    }
    for (plan, &(_, end)) in plans.iter().zip(&point_obs_range) {
        let end = end as usize;
        for &(image_id, _) in &keys[end - plan.n_pulled..end] {
            observed[image_id as usize] = true;
        }
    }
    let mut image_info: Vec<Option<ImageInfo>> = Vec::with_capacity(observed.len());
    for (image_id, &seen) in observed.iter().enumerate() {
        if !seen {
            image_info.push(None);
            continue;
        }
        let image_id = image_id as ImageT;
        let image = recon.image(image_id);
        let camera_model = recon.camera(image.camera_id);
        let Some(intrinsics) = solver_intrinsics(camera_model) else {
            return false;
        };
        let lens = lenses
            .entry(image.camera_id)
            .or_insert_with(|| Lens::of(camera_model).map(std::sync::Arc::new))
            .clone();
        let rig_id = recon.frame(image.frame_id).rig_id();
        let sensor_id = SensorT::camera(image.camera_id);
        let sensor =
            (refine_sensors && recon.rig(rig_id).has_sensor_from_rig(sensor_id)).then(|| {
                let key = (rig_id, sensor_id);
                match refined_sensors.iter().position(|&k| k == key) {
                    Some(i) => i as u32,
                    None => {
                        refined_sensors.push(key);
                        (refined_sensors.len() - 1) as u32
                    }
                }
            });
        let camera =
            ObsCamera::new(intrinsics, sensor_from_rig_for_image(recon, image_id)).with_lens(lens);
        image_info.push(Some(ImageInfo {
            frame_idx: all_frame_ids
                .binary_search(&image.frame_id)
                .expect("observed frame") as u32,
            camera: cameras.index_of(match sensor {
                Some(sensor) => camera.with_sensor(sensor),
                None => camera,
            }),
        }));
    }
    // The camera block: one camera with a focal length behind every
    // observation, not held constant, with a refine option on. A lens keeps
    // its distortion fixed unless `refine_extra_params`.
    let mut shared_intrinsics = None;
    if (options.refine_focal_length
        || options.refine_principal_point
        || options.refine_extra_params)
        && !config.constant_intrinsics
    {
        let mut camera_ids = observed
            .iter()
            .enumerate()
            .filter(|&(_, &seen)| seen)
            .map(|(image_id, _)| recon.image(image_id as ImageT).camera_id);
        let first = camera_ids.next();
        if let Some(camera_id) = first.filter(|&id| camera_ids.all(|other| other == id)) {
            let camera = recon.camera(camera_id);
            if let Some((fx, fy, cx, cy)) = camera.intrinsics() {
                // The lens must keep imaging out to where the solve's images
                // hold keypoints, matched or not: the observations alone may
                // sit near the axis. The outermost keypoints are left out
                // (`REACH_KEYPOINT_SHARE`).
                let keypoint_reach = || {
                    let mut radii: Vec<f64> = observed
                        .iter()
                        .enumerate()
                        .filter(|&(_, &seen)| seen)
                        .flat_map(|(image_id, _)| &recon.image(image_id as ImageT).points2d)
                        .map(|p| (p.xy.x - cx).hypot(p.xy.y - cy))
                        .collect();
                    if radii.is_empty() {
                        return 0.0;
                    }
                    let k =
                        ((radii.len() as f64 * REACH_KEYPOINT_SHARE) as usize).min(radii.len() - 1);
                    *radii.select_nth_unstable_by(k, f64::total_cmp).1
                };
                shared_intrinsics = Some((
                    camera_id,
                    super::rig_ba_solver::SharedIntrinsics {
                        params: [fx, fy, cx, cy],
                        refine_focal_length: options.refine_focal_length,
                        refine_principal_point: options.refine_principal_point,
                        lens: options
                            .refine_extra_params
                            .then(|| super::rig_ba_solver::SharedLens::new(camera))
                            .flatten()
                            .map(|lens| lens.keeping_reach(keypoint_reach())),
                    },
                ));
            }
        }
    }
    let shared_camera_id = shared_intrinsics.as_ref().map(|&(id, _)| id);
    let mut extras = super::rig_ba_solver::ExtraBlocks {
        camera: shared_intrinsics.map(|(_, k)| k),
        sensors: refined_sensors
            .iter()
            .map(|&(rig_id, sensor_id)| recon.rig(rig_id).sensor_from_rig(sensor_id))
            .collect(),
    };
    let point_xyz: Vec<Point3<f64>> = plans.iter().map(|plan| plan.xyz).collect();
    drop(plans);
    let obs: Vec<Obs> = keys
        .par_iter()
        .map(|&(image_id, point2d_idx)| {
            let info = image_info[image_id as usize]
                .as_ref()
                .expect("observed image");
            Obs::new(
                info.frame_idx,
                recon.image(image_id).points2d[point2d_idx].xy,
                info.camera,
            )
        })
        .collect();
    drop(keys);

    let n_lm = added_points.len();
    let n_fixed_lm = point_fixed.iter().filter(|&&fixed| fixed).count();
    let priors = config
        .centre_priors
        .iter()
        .filter(|p| config.image_ids.contains(&p.image_id))
        .map(|p| super::rig_ba_solver::CentrePrior {
            frame: all_frame_ids
                .binary_search(&recon.image(p.image_id).frame_id)
                .expect("window frame"),
            position: p.position,
            weights: p.weights,
            loss_scale: p.loss_scale,
        })
        .collect();
    let mut input = RigBaInput {
        priors,
        poses: all_frame_ids
            .iter()
            .map(|&id| recon.frame(id).rig_from_world().clone())
            .collect(),
        frame_ids: all_frame_ids,
        frame_fixed,
        point_ids: added_points,
        point_fixed,
        points: point_xyz,
    };
    let started = crate::time_compat::Instant::now();
    let solved = super::rig_ba_solver::optimize_point_major(
        &mut input,
        PointMajorObs {
            obs,
            point_obs_range,
            cameras: cameras.into_cameras(),
        },
        options.max_num_iterations,
        options.loss_function,
        options.gradient_tolerance_rel,
        &mut extras,
    );
    let Ok(result) = solved else {
        return false;
    };
    for (&(rig_id, sensor_id), pose) in refined_sensors.iter().zip(&extras.sensors) {
        recon
            .rig_mut(rig_id)
            .add_sensor(sensor_id, Some(pose.clone()));
    }
    if let (Some(camera_id), Some(k)) = (shared_camera_id, &extras.camera) {
        let [fx, fy, cx, cy] = k.params;
        let camera = recon.camera_mut(camera_id);
        camera.set_intrinsics(fx, fy, cx, cy);
        let mut extra = String::new();
        for (i, value) in k.lens.iter().flat_map(|l| l.params()) {
            camera.params[i] = value;
            extra.push_str(&format!(" p{i}={value:.6}"));
        }
        eprintln!(
            "BA_INTRINSICS camera={camera_id} fx={fx:.3} fy={fy:.3} cx={cx:.3} cy={cy:.3}{extra}"
        );
    }
    eprintln!(
        "BA_SOLVE backend={:?} frames={} obs={n_obs} landmarks={n_lm} fixed_landmarks={n_fixed_lm} iterations={} elapsed_ms={}",
        options.backend,
        frame_ids.len(),
        result.iterations.len(),
        started.elapsed().as_millis()
    );

    for &frame_id in &frame_ids {
        let idx = input
            .frame_ids
            .binary_search(&frame_id)
            .expect("frame id present");
        recon
            .frame_mut(frame_id)
            .set_rig_from_world(input.poses[idx].clone());
    }
    for (&point3d_id, &xyz) in input.point_ids.iter().zip(&input.points) {
        recon.point3d_mut(point3d_id).xyz = xyz;
    }
    eprintln!(
        "TIMING ba_solve_total frames={} elapsed_ms={}",
        frame_ids.len(),
        solve_started.elapsed().as_millis()
    );
    true
}

pub fn solve(
    options: &BundleAdjustmentOptions,
    config: &BundleAdjustmentConfig,
    recon: &mut Reconstruction,
) -> bool {
    if config.image_ids.is_empty() {
        return false;
    }
    let accelerate = options.loss_function == LossFunction::Trivial
        && std::env::var_os("VISLOC_PORT_GPU_BA").is_some();
    // The GPU path projects undistorted pinholes only, and the legacy one
    // neither panoramas nor refined lens intrinsics.
    if (options.backend == BaBackend::Native && !accelerate)
        || recon.has_non_pinhole_camera()
        || !config.centre_priors.is_empty()
    {
        return solve_native(options, config, recon);
    }
    solve_legacy(options, config, recon, accelerate)
}

/// The native solver's `(fx, fy, cx, cy)` for `camera`: its pinhole
/// intrinsics (a lens, [`Lens::of`], sits in front of them), or an
/// equirectangular panorama's marker tuple
/// ([`super::rig_ba_solver::equirectangular_intrinsics`]).
fn solver_intrinsics(camera: &visloc_core::types::Camera) -> Option<(f64, f64, f64, f64)> {
    if camera.model == visloc_core::types::CameraModel::Equirectangular {
        let (&w, &h) = (camera.params.first()?, camera.params.get(1)?);
        return Some(super::rig_ba_solver::equirectangular_intrinsics(w, h));
    }
    camera.intrinsics()
}

/// [`solve`] through a [`BundleAdjustment`] problem: the `Legacy` backend and
/// the optional accelerator (falling back to the native solver when it
/// declines).
fn solve_legacy(
    options: &BundleAdjustmentOptions,
    config: &BundleAdjustmentConfig,
    recon: &mut Reconstruction,
    accelerate: bool,
) -> bool {
    let solve_started = crate::time_compat::Instant::now();

    let default_camera = recon
        .camera(
            recon
                .image(*config.image_ids.iter().next().unwrap())
                .camera_id,
        )
        .clone();
    let mut ba = BundleAdjustment::new(default_camera);

    let mut frame_ids: BTreeSet<FrameT> = BTreeSet::new();
    for &image_id in &config.image_ids {
        frame_ids.insert(recon.image(image_id).frame_id);
    }
    for &frame_id in &frame_ids {
        let rig_from_world = recon.frame(frame_id).rig_from_world().clone();
        ba.add_pose(
            frame_id,
            Pose {
                world_to_camera: rig_from_world,
            },
        );
        if config.constant_frame_ids.contains(&frame_id) {
            ba.fix_pose(frame_id);
        }
    }

    // The problem is assembled with rayon (observations per image, per-point
    // decisions) and applied serially in the same order as the original
    // serial loops, so `ba` is identical: observations image by image, then
    // points ascending with their pulled-in observations.
    use rayon::prelude::*;
    let image_ids: Vec<ImageT> = config.image_ids.iter().copied().collect();
    let per_image: Vec<Vec<(RigObs, CameraT)>> = image_ids
        .par_iter()
        .map(|&image_id| {
            let image = recon.image(image_id);
            let frame_id = image.frame_id;
            let intrinsics = recon.camera(image.camera_id).intrinsics();
            let sensor_from_rig = sensor_from_rig_for_image(recon, image_id);
            image
                .points2d
                .iter()
                .filter_map(|point2d| {
                    point2d.point3d_id.map(|point3d_id| {
                        (
                            RigObs {
                                keyframe_id: frame_id,
                                landmark_id: point3d_id,
                                xy: point2d.xy,
                                intrinsics,
                                sensor_from_rig: sensor_from_rig.clone(),
                            },
                            image.camera_id,
                        )
                    })
                })
                .collect()
        })
        .collect();
    // Port of `DefaultBundleAdjuster`'s constructor calling `AddPointToProblem`
    // for every point in `config.VariablePoints()`/`config.ConstantPoints()`
    // (`bundle_adjustment_ceres.cc:616-621`), independent of whether that
    // point had any observation among `config.Images()` at all.
    let mut added_points: Vec<Point3DT> = per_image
        .iter()
        .flatten()
        .map(|(o, _)| o.landmark_id)
        .chain(config.variable_point3d_ids.iter().copied())
        .chain(config.constant_point3d_ids.iter().copied())
        .collect();
    added_points.par_sort_unstable();
    added_points.dedup();
    // The observations in problem order, each with its camera. They go to
    // the solver as compact [`RigObs`]; full `BaRigObservation`s (a `Camera`
    // clone each) are built only for the backends that read
    // `ba.rig_observations`.
    let mut rig_obs: Vec<(RigObs, CameraT)> =
        Vec::with_capacity(per_image.iter().map(Vec::len).sum());
    for obs in per_image {
        rig_obs.extend(obs);
    }

    // Frames pulled in purely to hold a fixed, baked-constant pose for a
    // variable point's out-of-window observations (see module doc deviation
    // 3 / `AddPointToProblem`). Never written back to `recon` below (only
    // `frame_ids`, computed above from `config.image_ids` alone, is).
    let mut pulled_frame_ids: BTreeSet<FrameT> = BTreeSet::new();

    struct PointPlan {
        xyz: Point3<f64>,
        variable: bool,
        /// `(frame_id, observation)` pulled in from outside the window.
        pulled: Vec<(FrameT, (RigObs, CameraT))>,
    }
    let plans: Vec<PointPlan> = added_points
        .par_iter()
        .map(|&point3d_id| {
            let point = recon.point3d(point3d_id);
            // Deviation 3: see module doc for the exact `ParameterizePoints`
            // policy this reproduces.
            let track_fully_in_window = point
                .track
                .iter()
                .all(|el| config.image_ids.contains(&el.image_id));
            let (variable, pull_in) =
                point_policy(options, config, point3d_id, track_fully_in_window);
            let mut pulled = Vec::new();
            if pull_in {
                // `AddPointToProblem` (`bundle_adjustment_ceres.cc:819-879`):
                // pull in every remaining track observation from images
                // outside `config.Images()`, with that image's pose baked in
                // as fixed data, so the point sees its *entire* track
                // (matching `ParameterizePoints`'s `track.Length() ==
                // num_observations` free condition exactly instead of only
                // seeing the in-window subset).
                for el in &point.track {
                    if config.image_ids.contains(&el.image_id) {
                        continue; // already added above (`AddImageToProblem`).
                    }
                    let image = recon.image(el.image_id);
                    pulled.push((
                        image.frame_id,
                        (
                            RigObs {
                                keyframe_id: image.frame_id,
                                landmark_id: point3d_id,
                                xy: image.points2d[el.point2d_idx].xy,
                                intrinsics: recon.camera(image.camera_id).intrinsics(),
                                sensor_from_rig: sensor_from_rig_for_image(recon, el.image_id),
                            },
                            image.camera_id,
                        ),
                    ));
                }
            }
            PointPlan {
                xyz: point.xyz,
                variable,
                pulled,
            }
        })
        .collect();
    // Points in `added_points` order (ascending ids). They reach the
    // native solver as these arrays; `ba`'s landmark maps are filled only
    // for the backends that read them.
    let mut point_xyz: Vec<Point3<f64>> = Vec::with_capacity(added_points.len());
    let mut point_fixed: Vec<bool> = Vec::with_capacity(added_points.len());
    for plan in plans {
        point_xyz.push(plan.xyz);
        point_fixed.push(!plan.variable);
        if !plan.variable {
            continue;
        }
        for (frame_id, o) in plan.pulled {
            if !frame_ids.contains(&frame_id) && pulled_frame_ids.insert(frame_id) {
                let rig_from_world = recon.frame(frame_id).rig_from_world().clone();
                ba.add_pose(
                    frame_id,
                    Pose {
                        world_to_camera: rig_from_world,
                    },
                );
                ba.fix_pose(frame_id);
            }
            rig_obs.push(o);
        }
    }

    if rig_obs.is_empty() || added_points.is_empty() {
        return false;
    }

    match config.gauge {
        Gauge::Unspecified => {}
        Gauge::OneFrameFromWorld => {
            let candidates: Vec<FrameT> = frame_ids
                .iter()
                .copied()
                .filter(|id| !ba.fixed_poses.contains(id))
                .take(1)
                .collect();
            for id in candidates {
                ba.fix_pose(id);
            }
        }
        Gauge::TwoFramesFromWorld => {
            let candidates: Vec<FrameT> = frame_ids
                .iter()
                .copied()
                .filter(|id| !ba.fixed_poses.contains(id))
                .take(2)
                .collect();
            for id in candidates {
                ba.fix_pose(id);
            }
        }
        Gauge::ThreePoints => {
            for fixed in point_fixed.iter_mut().filter(|fixed| !**fixed).take(3) {
                *fixed = true;
            }
        }
    }

    let ba_config = BaConfig {
        max_iterations: options.max_num_iterations,
        // COLMAP's global/local Ceres `gradient_tolerance` is *relative*
        // (1.0 global / 10.0 local, `incremental_pipeline.cc:244,201`) and
        // real Ceres terminates after ~1-2 iterations with it; this port
        // implements that relative criterion in `optimize_with_tolerance`
        // when `options.gradient_tolerance_rel` is `Some`. The cost tolerance
        // below is only a fallback for the legacy absolute path.
        relative_cost_tolerance: Some(1.0e-6),
        ..BaConfig::default()
    };

    let started = crate::time_compat::Instant::now();
    let n_obs = rig_obs.len();
    let n_lm = added_points.len();
    let n_fixed_lm = point_fixed.iter().filter(|&&fixed| fixed).count();
    // Ascending ids: both collections build in bulk.
    ba.landmarks = added_points
        .iter()
        .copied()
        .zip(point_xyz.iter().copied())
        .collect();
    ba.fixed_landmarks = added_points
        .iter()
        .zip(&point_fixed)
        .filter(|(_, &fixed)| fixed)
        .map(|(&id, _)| id)
        .collect();
    ba.rig_observations = rig_obs
        .into_iter()
        .map(|(o, camera_id)| BaRigObservation {
            keyframe_id: o.keyframe_id,
            landmark_id: o.landmark_id,
            xy: o.xy,
            camera: recon.camera(camera_id).clone(),
            sensor_from_rig: o.sensor_from_rig,
        })
        .collect();
    // Optional accelerator (e.g. GPU LM) for trivial-loss (global) problems
    // of a single camera: identity sensor-from-rig observations are ordinary
    // monocular observations. Anything else stays on the native solver.
    //
    // Opt-in (VISLOC_PORT_GPU_BA=1): on 200-frame EuRoC it saved little
    // (per-call setup dominates) and, without the native relative-gradient
    // stop, hurt accuracy (MH_05 2.58 -> 3.06 cm; V1_01 collapsed at a
    // 4-iteration cap), so the native solver stays the default.
    let accelerated = accelerate
        .then(crate::ba_accel::ba_accelerator)
        .flatten()
        .and_then(|accel| {
            let monocular = ba.rig_observations.iter().all(|o| {
                o.camera == ba.camera
                    && o.sensor_from_rig.translation.norm() == 0.0
                    && o.sensor_from_rig.rotation.angle() == 0.0
            });
            if !monocular {
                return None;
            }
            let rig = std::mem::take(&mut ba.rig_observations);
            ba.observations = rig
                .iter()
                .map(|o| visloc_slam_bundle_observation(o.keyframe_id, o.landmark_id, o.xy))
                .collect();
            // The native solver stops on Ceres' relative gradient tolerance
            // after ~1-3 iterations; the accelerator has no such criterion,
            // so cap it (VISLOC_PORT_GPU_BA_ITERS, default 2).
            let iters = std::env::var("VISLOC_PORT_GPU_BA_ITERS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2usize);
            let gpu_config = BaConfig {
                max_iterations: iters.min(options.max_num_iterations),
                relative_cost_tolerance: Some(1.0e-6),
                ..BaConfig::default()
            };
            let result = accel.optimize(&mut ba, &gpu_config, crate::ba_accel::BaScope::Global);
            if result.is_none() {
                // Declined: restore the rig form for the native solver.
                ba.observations.clear();
                ba.rig_observations = rig;
            }
            result
        });
    let solved = if let Some(result) = accelerated {
        result
    } else {
        match options.backend {
            BaBackend::Legacy => {
                // `Legacy` (`bundle::BundleAdjustment::optimize`) predates
                // `LossFunction` and does not implement Ceres' `Corrector`
                // (`super::rig_ba_solver`'s port) — it always solves the
                // trivial-loss problem regardless of `options.loss_function`.
                // Not wired up: `Legacy` is a regression/parity escape hatch,
                // never this port's default backend (`BaBackend::default() ==
                // Native`), and every test/call site that needs robust loss
                // uses `Native`.
                if options.loss_function != LossFunction::Trivial {
                    eprintln!(
                        "BA_SOLVE WARNING backend=Legacy loss_function={:?} is ignored \
                     (Legacy is trivial-loss only); use backend=Native for robust loss",
                        options.loss_function
                    );
                }
                ba.optimize(&ba_config)
            }
            BaBackend::Native => super::rig_ba_solver::optimize_with_tolerance(
                &mut ba,
                options.max_num_iterations,
                options.loss_function,
                options.gradient_tolerance_rel,
            ),
        }
    };
    let Ok(result) = solved else {
        return false;
    };
    eprintln!(
        "BA_SOLVE backend={:?} frames={} obs={n_obs} landmarks={n_lm} fixed_landmarks={n_fixed_lm} iterations={} elapsed_ms={}",
        options.backend,
        frame_ids.len(),
        result.iterations.len(),
        started.elapsed().as_millis()
    );

    for &frame_id in &frame_ids {
        let pose = &ba.poses[&frame_id];
        recon
            .frame_mut(frame_id)
            .set_rig_from_world(pose.world_to_camera.clone());
    }
    for &point3d_id in &added_points {
        let xyz: Point3<f64> = ba.landmarks[&point3d_id];
        recon.point3d_mut(point3d_id).xyz = xyz;
    }
    eprintln!(
        "TIMING ba_solve_total frames={} elapsed_ms={}",
        frame_ids.len(),
        solve_started.elapsed().as_millis()
    );

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector3;

    use crate::colmap_incremental::pipeline::reconstruction_from_cache;
    use crate::colmap_incremental::reconstruction::TrackElement;
    use crate::colmap_incremental::test_support::build_synthetic_rig_scene;

    /// C2 task item 7: "BA on a synthetic rig scene converges to ground
    /// truth". Seeds exact ground-truth poses/points, perturbs every frame
    /// except two anchors and every point, then checks `solve` converges
    /// back within tight tolerances — including translation (hence scale),
    /// which the fixed `sensor_from_rig` baseline should pin exactly per
    /// `docs/colmap_rig_mapper_port_plan.md` §1.6.
    #[test]
    fn solve_converges_synthetic_rig_scene() {
        let scene = build_synthetic_rig_scene(4, 3);
        let mut recon = reconstruction_from_cache(&scene.db);

        for (&frame_id, gt) in &scene.ground_truth_rig_from_world {
            recon.frame_mut(frame_id).set_rig_from_world(gt.clone());
            recon.register_frame(frame_id);
        }

        let mut point3d_ids = Vec::new();
        for (j, gt_xyz) in scene.ground_truth_points.iter().enumerate() {
            let mut track = Vec::new();
            for &(i1, i2) in &scene.images_per_frame {
                track.push(TrackElement {
                    image_id: i1,
                    point2d_idx: j,
                });
                track.push(TrackElement {
                    image_id: i2,
                    point2d_idx: j,
                });
            }
            point3d_ids.push(recon.add_point3d(*gt_xyz, track));
        }

        let anchors = [0u64, (scene.images_per_frame.len() - 1) as u64];
        let noise = Vector3::new(0.03, -0.02, 0.015);
        for &frame_id in scene.ground_truth_rig_from_world.keys() {
            if anchors.contains(&frame_id) {
                continue;
            }
            let mut pose = recon.frame(frame_id).rig_from_world().clone();
            pose.translation += noise;
            recon.frame_mut(frame_id).set_rig_from_world(pose);
        }
        for &pid in &point3d_ids {
            let xyz = recon.point3d(pid).xyz;
            recon.point3d_mut(pid).xyz = xyz + Vector3::new(0.02, -0.015, 0.01);
        }

        let mut config = BundleAdjustmentConfig::new();
        for &(i1, i2) in &scene.images_per_frame {
            config.add_image(i1);
            config.add_image(i2);
        }
        for &pid in &point3d_ids {
            config.add_variable_point(pid);
        }
        for &frame_id in &anchors {
            config.set_constant_rig_from_world_pose(frame_id);
        }

        let mut options = BundleAdjustmentOptions::global();
        options.max_num_iterations = 50;
        assert!(solve(&options, &config, &mut recon), "BA solve failed");

        for (j, gt_xyz) in scene.ground_truth_points.iter().enumerate() {
            let err = (recon.point3d(point3d_ids[j]).xyz - gt_xyz).norm();
            assert!(err < 0.01, "point {j} error {err} too large after BA");
        }
        for (&frame_id, gt) in &scene.ground_truth_rig_from_world {
            let got = recon.frame(frame_id).rig_from_world();
            let dt = (got.translation - gt.translation).norm();
            assert!(
                dt < 0.01,
                "frame {frame_id} translation error {dt} too large after BA"
            );
        }
    }

    /// Shared setup for the Native/Legacy-parity and constant-frame/point
    /// tests below: same perturbed synthetic rig scene as
    /// `solve_converges_synthetic_rig_scene`, factored out so both backends
    /// run from an identical starting point.
    fn build_scene(
        num_frames: usize,
    ) -> (
        crate::colmap_incremental::reconstruction::Reconstruction,
        BundleAdjustmentConfig,
        Vec<u64>,
        [u64; 2],
    ) {
        let scene = build_synthetic_rig_scene(num_frames, 3);
        let mut recon = reconstruction_from_cache(&scene.db);
        for (&frame_id, gt) in &scene.ground_truth_rig_from_world {
            recon.frame_mut(frame_id).set_rig_from_world(gt.clone());
            recon.register_frame(frame_id);
        }
        let mut point3d_ids = Vec::new();
        for (j, gt_xyz) in scene.ground_truth_points.iter().enumerate() {
            let mut track = Vec::new();
            for &(i1, i2) in &scene.images_per_frame {
                track.push(TrackElement {
                    image_id: i1,
                    point2d_idx: j,
                });
                track.push(TrackElement {
                    image_id: i2,
                    point2d_idx: j,
                });
            }
            point3d_ids.push(recon.add_point3d(*gt_xyz, track));
        }
        let anchors = [0u64, (scene.images_per_frame.len() - 1) as u64];
        let noise = Vector3::new(0.03, -0.02, 0.015);
        for &frame_id in scene.ground_truth_rig_from_world.keys() {
            if anchors.contains(&frame_id) {
                continue;
            }
            let mut pose = recon.frame(frame_id).rig_from_world().clone();
            pose.translation += noise;
            recon.frame_mut(frame_id).set_rig_from_world(pose);
        }
        for &pid in &point3d_ids {
            let xyz = recon.point3d(pid).xyz;
            recon.point3d_mut(pid).xyz = xyz + Vector3::new(0.02, -0.015, 0.01);
        }
        let mut config = BundleAdjustmentConfig::new();
        for &(i1, i2) in &scene.images_per_frame {
            config.add_image(i1);
            config.add_image(i2);
        }
        for &pid in &point3d_ids {
            config.add_variable_point(pid);
        }
        for &frame_id in &anchors {
            config.set_constant_rig_from_world_pose(frame_id);
        }
        (recon, config, point3d_ids, anchors)
    }

    /// C2.5 task item 6(c): `Native` and `Legacy` solve the *same* problem
    /// (identical starting poses/points, gauge, iteration budget) to the
    /// same final cost and the same poses/points, within the task's 1e-6
    /// relative tolerance.
    #[test]
    fn native_vs_legacy_same_problem_same_result() {
        let (mut recon_native, config_native, point_ids, _anchors) = build_scene(5);
        let (mut recon_legacy, config_legacy, _point_ids2, _anchors2) = build_scene(5);

        let mut native_options = BundleAdjustmentOptions::global();
        native_options.max_num_iterations = 30;
        // This test compares the two backends' *full-convergence* results, so
        // disable the Ceres-relative early stop to let both run the budget.
        native_options.gradient_tolerance_rel = None;
        native_options.backend = BaBackend::Native;
        let mut legacy_options = native_options;
        legacy_options.backend = BaBackend::Legacy;

        assert!(solve(&native_options, &config_native, &mut recon_native));
        assert!(solve(&legacy_options, &config_legacy, &mut recon_legacy));

        for &pid in &point_ids {
            let a = recon_native.point3d(pid).xyz;
            let b = recon_legacy.point3d(pid).xyz;
            let diff = (a - b).norm();
            let scale = b.coords.norm().max(1.0);
            assert!(
                diff / scale < 1e-6,
                "point {pid} native {a:?} vs legacy {b:?} (relative diff {})",
                diff / scale
            );
        }
        for &frame_id in recon_native.reg_frame_ids() {
            let a = recon_native.frame(frame_id).rig_from_world();
            let b = recon_legacy.frame(frame_id).rig_from_world();
            let dt = (a.translation - b.translation).norm();
            assert!(
                dt < 1e-6 * b.translation.norm().max(1.0),
                "frame {frame_id} native translation {a:?} vs legacy {b:?}"
            );
        }
    }

    /// C3 task item A: a point explicitly requested variable
    /// (`config.add_variable_point`, mirroring `AdjustLocalBundle`'s
    /// "recently modified" point set,
    /// `incremental_mapper.cc:1072-1080`) but whose track has an
    /// observation from a frame *outside* the local window must still be
    /// pulled in fully (`AddPointToProblem`,
    /// `bundle_adjustment_ceres.cc:819-879`) and move under optimization —
    /// contrasted with a second point with the same out-of-window shape
    /// that is *not* explicitly requested variable, which must stay exactly
    /// constant (`ParameterizePoints`, `bundle_adjustment_ceres.cc:538-555`:
    /// `track.Length() > num_observations` for the implicit/default case).
    /// The outside frame pulled in purely to supply the fixed pose for the
    /// extra residual must itself stay bit-identical (never a free
    /// parameter — `AddPointToProblem` bakes it as constant data).
    #[test]
    fn local_ba_pulls_in_out_of_window_observation_for_variable_point() {
        let scene = build_synthetic_rig_scene(6, 5);
        let mut recon = reconstruction_from_cache(&scene.db);
        for (&frame_id, gt) in &scene.ground_truth_rig_from_world {
            recon.frame_mut(frame_id).set_rig_from_world(gt.clone());
            recon.register_frame(frame_id);
        }

        // Two points, each observed by every frame 0..=5 (full track); each
        // uses its own `point2d_idx` (`0`/`1`, matching its position in
        // `ground_truth_points`, which `build_synthetic_rig_scene` uses as
        // every image's `points2d` order).
        let gt_a = scene.ground_truth_points[0];
        let gt_b = scene.ground_truth_points[1];
        let track_for = |idx: usize| {
            let mut track = Vec::new();
            for &(i1, i2) in &scene.images_per_frame {
                track.push(TrackElement {
                    image_id: i1,
                    point2d_idx: idx,
                });
                track.push(TrackElement {
                    image_id: i2,
                    point2d_idx: idx,
                });
            }
            track
        };
        let p_a = recon.add_point3d(gt_a, track_for(0));
        let p_b = recon.add_point3d(gt_b, track_for(1));

        let noise = Vector3::new(0.05, -0.03, 0.02);
        let perturbed_a = gt_a + noise;
        let perturbed_b = gt_b + noise;
        recon.point3d_mut(p_a).xyz = perturbed_a;
        recon.point3d_mut(p_b).xyz = perturbed_b;

        // Window = frames 0..=3; frames 4,5 are outside the window and
        // never added to `config.Images()`. Both points' tracks include
        // observations from the outside frames (every frame, by
        // construction above).
        let window_frames: [u64; 4] = [0, 1, 2, 3];
        let outside_frame = 5u64;
        let outside_pose_before = recon.frame(outside_frame).rig_from_world().clone();

        let mut config = BundleAdjustmentConfig::new();
        for &frame_id in &window_frames {
            let (i1, i2) = scene.images_per_frame[frame_id as usize];
            config.add_image(i1);
            config.add_image(i2);
        }
        config.set_constant_rig_from_world_pose(window_frames[0]);
        config.set_constant_rig_from_world_pose(*window_frames.last().unwrap());
        // Only p_a is explicitly requested variable; p_b is left to the
        // default policy (track not fully in window -> stays constant).
        config.add_variable_point(p_a);

        let options = BundleAdjustmentOptions::global();
        assert!(solve(&options, &config, &mut recon), "BA solve failed");

        let moved = (recon.point3d(p_a).xyz - perturbed_a).norm();
        assert!(
            moved > 1e-4,
            "explicitly-variable out-of-window point p_a did not move ({moved})"
        );
        let err_a = (recon.point3d(p_a).xyz - gt_a).norm();
        assert!(
            err_a < 0.02,
            "p_a did not converge using its full (pulled-in) track: error {err_a}"
        );

        assert_eq!(
            recon.point3d(p_b).xyz,
            perturbed_b,
            "p_b (not explicitly variable, track not fully in window) must stay exactly constant"
        );

        assert_eq!(
            recon.frame(outside_frame).rig_from_world(),
            &outside_pose_before,
            "outside frame pulled in only to supply a fixed pose must stay bit-identical"
        );
    }

    /// The native solve's point-by-point problem build ([`solve_native`])
    /// produces the image-ordered build's problem exactly ([`solve_legacy`]
    /// on the native solver): bit-identical results, on a global-style
    /// scene and on a local window with pulled-in observations, a pulled-in
    /// frame and the three-point gauge.
    #[test]
    fn native_point_major_build_matches_image_order_build() {
        let options = BundleAdjustmentOptions::global();
        let (mut a, config, _, _) = build_scene(5);
        let mut b = a.clone();
        assert!(solve_native(&options, &config, &mut a));
        assert!(solve_legacy(&options, &config, &mut b, false));
        assert_eq!(a, b);

        let scene = build_synthetic_rig_scene(6, 5);
        let mut recon = reconstruction_from_cache(&scene.db);
        for (&frame_id, gt) in &scene.ground_truth_rig_from_world {
            recon.frame_mut(frame_id).set_rig_from_world(gt.clone());
            recon.register_frame(frame_id);
        }
        // Tracks over every image, but in reverse image order, so the
        // in-window observations must be re-sorted.
        let mut point_ids = Vec::new();
        for (idx, gt) in scene.ground_truth_points.iter().enumerate().take(8) {
            let mut track = Vec::new();
            for &(i1, i2) in scene.images_per_frame.iter().rev() {
                for image_id in [i2, i1] {
                    track.push(TrackElement {
                        image_id,
                        point2d_idx: idx,
                    });
                }
            }
            let id = recon.add_point3d(gt + Vector3::new(0.03, -0.02, 0.01), track);
            point_ids.push(id);
        }
        let mut config = BundleAdjustmentConfig::new();
        for frame_id in 0..4usize {
            let (i1, i2) = scene.images_per_frame[frame_id];
            config.add_image(i1);
            config.add_image(i2);
        }
        config.set_constant_rig_from_world_pose(0);
        for &id in &point_ids[..5] {
            config.add_variable_point(id);
        }
        config.fix_gauge(Gauge::ThreePoints);
        let mut options = BundleAdjustmentOptions::local();
        options.local_ba_point_policy = LocalBaPointPolicy::Colmap;
        let mut b = recon.clone();
        assert!(solve_native(&options, &config, &mut recon));
        assert!(solve_legacy(&options, &config, &mut b, false));
        assert_eq!(recon, b);
    }

    /// C2.5 task item 6(d): frames in `constant_frame_ids` and points in
    /// `constant_point3d_ids` are left exactly unchanged by `Native`.
    #[test]
    fn native_constant_frames_and_points_unchanged() {
        let (mut recon, mut config, point_ids, anchors) = build_scene(5);
        // Anchors are already constant (gauge); additionally fix one more
        // frame and one more (otherwise-variable) point explicitly.
        let extra_constant_frame = 2u64;
        config.set_constant_rig_from_world_pose(extra_constant_frame);
        let extra_constant_point = point_ids[0];
        config.add_constant_point(extra_constant_point);

        let before_frame = recon.frame(extra_constant_frame).rig_from_world().clone();
        let before_point = recon.point3d(extra_constant_point).xyz;
        let before_anchor0 = recon.frame(anchors[0]).rig_from_world().clone();

        let options = BundleAdjustmentOptions::global();
        assert!(solve(&options, &config, &mut recon), "BA solve failed");

        assert_eq!(
            recon.frame(extra_constant_frame).rig_from_world(),
            &before_frame,
            "explicitly-constant frame moved"
        );
        assert_eq!(
            recon.point3d(extra_constant_point).xyz,
            before_point,
            "explicitly-constant point moved"
        );
        assert_eq!(
            recon.frame(anchors[0]).rig_from_world(),
            &before_anchor0,
            "gauge-anchor frame moved"
        );
    }

    /// Total squared pixel reprojection error over exactly `window_images`'
    /// own observations (never a pulled-in residual), evaluated at `recon`'s
    /// *current* state — used by
    /// `local_ba_point_policy_matches_colmap_local_bundle_scenario` to
    /// compare `Colmap` vs `WindowOnly` on a common, policy-independent cost.
    fn window_reprojection_cost(recon: &Reconstruction, window_images: &[ImageT]) -> f64 {
        let mut cost = 0.0;
        for &iid in window_images {
            let image = recon.image(iid);
            let rig_from_world = recon.frame(image.frame_id).rig_from_world().clone();
            let sensor_from_rig = sensor_from_rig_for_image(recon, iid);
            let camera = recon.camera(image.camera_id);
            for point2d in &image.points2d {
                let Some(pid) = point2d.point3d_id else {
                    continue;
                };
                let xyz = recon.point3d(pid).xyz;
                let p_rig = rig_from_world.transform_point(&xyz);
                let p_sensor = sensor_from_rig.transform_point(&p_rig);
                cost += match camera.project(&p_sensor) {
                    Some(proj) => (proj - point2d.xy).norm_squared(),
                    None => 1.0e6,
                };
            }
        }
        cost
    }

    /// C2.6 task (lead review after the 5k and 2.5k real-data A/Bs): a small
    /// `AdjustLocalBundle`-shaped scenario — 12 frames, a 6-frame local
    /// window, points seen both inside and outside the window — exercising
    /// all three [`LocalBaPointPolicy`] variants side by side from an
    /// identical starting state. Checks: (1) frames outside the window stay
    /// bit-identical under *every* policy (never a free parameter either way
    /// — `Colmap` adds them fixed for pull-in, `WindowOnly`/
    /// `VariableWithoutPullIn` never touch them at all); (2) a point
    /// explicitly requested variable with a track leaving the window
    /// converges close to ground truth under `Colmap` (pull-in sees its
    /// whole track) and under `VariableWithoutPullIn` (free, but optimized
    /// from only its in-window observations — sufficient here since the
    /// window alone already over-determines the point), but stays *exactly*
    /// at its perturbed value under `WindowOnly` (falls back to constant);
    /// (3) a point whose track is already fully inside the window converges
    /// under all three; (4) on this noiseless, fully-consistent synthetic
    /// scene (a single shared ground truth, so every policy's problem shares
    /// the same zero-cost global optimum for in-window residuals), `Colmap`'s
    /// final window-only reprojection cost is not worse than `WindowOnly`'s.
    #[test]
    fn local_ba_point_policy_matches_colmap_local_bundle_scenario() {
        let scene = build_synthetic_rig_scene(12, 11);
        let window_frames: [u64; 6] = [3, 4, 5, 6, 7, 8];
        let outside_frames: [u64; 6] = [0, 1, 2, 9, 10, 11];

        let build_recon = || {
            let mut recon = reconstruction_from_cache(&scene.db);
            for (&frame_id, gt) in &scene.ground_truth_rig_from_world {
                recon.frame_mut(frame_id).set_rig_from_world(gt.clone());
                recon.register_frame(frame_id);
            }
            recon
        };
        let track_for = |frames: &[u64], idx: usize| -> Vec<TrackElement> {
            let mut track = Vec::new();
            for &f in frames {
                let (i1, i2) = scene.images_per_frame[f as usize];
                track.push(TrackElement {
                    image_id: i1,
                    point2d_idx: idx,
                });
                track.push(TrackElement {
                    image_id: i2,
                    point2d_idx: idx,
                });
            }
            track
        };
        let all_frames: Vec<u64> = (0u64..12).collect();

        // 3 "gauge fodder" points: track confined to 2 window frames, added
        // *before* the real test points so `Gauge::ThreePoints`'s smallest-id
        // scan (`added_points` is a `BTreeSet`, ascending numeric order,
        // matching COLMAP's own "any unfixed point qualifies"
        // `FixGaugeWithThreePoints`) consumes exactly these 3, leaving every
        // other variable point below genuinely free to assert on.
        let noise = Vector3::new(0.02, -0.015, 0.01);
        let mut recon = build_recon();
        let mut gauge_fodder = Vec::new();
        for j in 0..3 {
            let gt = scene.ground_truth_points[j];
            let id = recon.add_point3d(gt, track_for(&[4, 5], j));
            gauge_fodder.push(id);
        }
        // 4 points with a *full* 12-frame track, explicitly requested
        // variable (mirrors a revisited old landmark newly re-observed by
        // the just-registered frame) — the pull-in-vs-constant contrast.
        let mut p_pulled = Vec::new();
        let mut p_pulled_gt = Vec::new();
        for j in 3..7 {
            let gt = scene.ground_truth_points[j];
            let id = recon.add_point3d(gt + noise, track_for(&all_frames, j));
            p_pulled.push(id);
            p_pulled_gt.push(gt);
        }
        // 2 points whose track never leaves the window (freshly triangulated
        // by the local window itself) — variable under both policies.
        let mut p_window_only = Vec::new();
        let mut p_window_only_gt = Vec::new();
        for j in 7..9 {
            let gt = scene.ground_truth_points[j];
            let id = recon.add_point3d(gt + noise, track_for(&window_frames, j));
            p_window_only.push(id);
            p_window_only_gt.push(gt);
        }
        // Remaining points: full 12-frame track, never requested variable —
        // stay constant under both policies, providing direct (unconditional
        // `bc`/`diag`) constraints on the window frames' poses.
        let mut p_control = Vec::new();
        for j in 9..scene.ground_truth_points.len() {
            let gt = scene.ground_truth_points[j];
            let id = recon.add_point3d(gt, track_for(&all_frames, j));
            p_control.push(id);
        }

        let mut config = BundleAdjustmentConfig::new();
        for &f in &window_frames {
            config.add_frame(&recon, f);
        }
        config.fix_gauge(Gauge::ThreePoints);
        for &id in gauge_fodder.iter().chain(&p_pulled).chain(&p_window_only) {
            config.add_variable_point(id);
        }
        let window_images: Vec<ImageT> = window_frames
            .iter()
            .flat_map(|&f| {
                let (i1, i2) = scene.images_per_frame[f as usize];
                [i1, i2]
            })
            .collect();

        let outside_poses_before: Vec<_> = outside_frames
            .iter()
            .map(|&f| recon.frame(f).rig_from_world().clone())
            .collect();

        let mut options = BundleAdjustmentOptions::global();
        options.max_num_iterations = 60;
        // This test asserts the pull-in *point policy* outcome, not the
        // Ceres-relative global convergence; run the full budget.
        options.gradient_tolerance_rel = None;

        // --- Colmap policy ---
        options.local_ba_point_policy = LocalBaPointPolicy::Colmap;
        assert!(
            solve(&options, &config, &mut recon),
            "Colmap-policy solve failed"
        );
        for (&f, before) in outside_frames.iter().zip(&outside_poses_before) {
            assert_eq!(
                recon.frame(f).rig_from_world(),
                before,
                "outside frame {f} moved under Colmap policy"
            );
        }
        for (j, &pid) in p_pulled.iter().enumerate() {
            let err = (recon.point3d(pid).xyz - p_pulled_gt[j]).norm();
            assert!(
                err < 0.01,
                "Colmap policy: pulled-in point {j} did not converge (error {err})"
            );
        }
        for (j, &pid) in p_window_only.iter().enumerate() {
            let err = (recon.point3d(pid).xyz - p_window_only_gt[j]).norm();
            assert!(
                err < 0.01,
                "Colmap policy: window-only point {j} did not converge (error {err})"
            );
        }
        let colmap_cost = window_reprojection_cost(&recon, &window_images);

        // --- WindowOnly policy, from an identical starting state ---
        let mut recon2 = build_recon();
        for j in 0..3 {
            recon2.add_point3d(scene.ground_truth_points[j], track_for(&[4, 5], j));
        }
        for j in 3..7 {
            recon2.add_point3d(
                scene.ground_truth_points[j] + noise,
                track_for(&all_frames, j),
            );
        }
        for j in 7..9 {
            recon2.add_point3d(
                scene.ground_truth_points[j] + noise,
                track_for(&window_frames, j),
            );
        }
        for j in 9..scene.ground_truth_points.len() {
            recon2.add_point3d(scene.ground_truth_points[j], track_for(&all_frames, j));
        }
        options.local_ba_point_policy = LocalBaPointPolicy::WindowOnly;
        assert!(
            solve(&options, &config, &mut recon2),
            "WindowOnly-policy solve failed"
        );
        for &f in &outside_frames {
            assert_eq!(
                recon2.frame(f).rig_from_world(),
                recon.frame(f).rig_from_world(),
                "outside frame {f} moved under WindowOnly policy"
            );
        }
        for (j, &pid) in p_pulled.iter().enumerate() {
            let perturbed = p_pulled_gt[j] + noise;
            assert_eq!(
                recon2.point3d(pid).xyz,
                perturbed,
                "WindowOnly policy: out-of-window point {j} should stay exactly constant"
            );
        }
        for (j, &pid) in p_window_only.iter().enumerate() {
            let err = (recon2.point3d(pid).xyz - p_window_only_gt[j]).norm();
            assert!(
                err < 0.01,
                "WindowOnly policy: window-only point {j} did not converge (error {err})"
            );
        }
        let window_only_cost = window_reprojection_cost(&recon2, &window_images);

        // `WindowOnly` cannot reach zero window-only cost here: `p_pulled`'s
        // points stay frozen at their perturbed positions (constant), yet
        // *are* observed by window images (their track spans all 12
        // frames), so those specific residuals carry irreducible error the
        // window frames' poses cannot compensate away. `Colmap` *can* move
        // those points (pull-in sees their whole track), so on this
        // noiseless, single-ground-truth scene it reaches (about) zero
        // window-only cost — strictly better than (never worse than)
        // `WindowOnly`'s.
        assert!(
            colmap_cost <= window_only_cost + 1.0e-6,
            "Colmap policy window-only cost {colmap_cost} exceeds WindowOnly's {window_only_cost}"
        );
        assert!(
            colmap_cost < 1.0e-6,
            "Colmap policy window-only cost {colmap_cost} not near zero"
        );
        assert!(
            window_only_cost > 1.0,
            "expected WindowOnly's frozen out-of-window points to leave a non-trivial \
             window-only residual (cost {window_only_cost}) — otherwise this test isn't \
             exercising the intended contrast"
        );

        // --- VariableWithoutPullIn policy (the actual pre-C2.6 rule),
        // from an identical starting state ---
        let mut recon3 = build_recon();
        for j in 0..3 {
            recon3.add_point3d(scene.ground_truth_points[j], track_for(&[4, 5], j));
        }
        for j in 3..7 {
            recon3.add_point3d(
                scene.ground_truth_points[j] + noise,
                track_for(&all_frames, j),
            );
        }
        for j in 7..9 {
            recon3.add_point3d(
                scene.ground_truth_points[j] + noise,
                track_for(&window_frames, j),
            );
        }
        for j in 9..scene.ground_truth_points.len() {
            recon3.add_point3d(scene.ground_truth_points[j], track_for(&all_frames, j));
        }
        options.local_ba_point_policy = LocalBaPointPolicy::VariableWithoutPullIn;
        assert!(
            solve(&options, &config, &mut recon3),
            "VariableWithoutPullIn-policy solve failed"
        );
        for &f in &outside_frames {
            assert_eq!(
                recon3.frame(f).rig_from_world(),
                recon.frame(f).rig_from_world(),
                "outside frame {f} moved under VariableWithoutPullIn policy"
            );
        }
        // Unlike `WindowOnly`, these points are free (not frozen at the
        // perturbed value) — optimized from only their in-window
        // observations, which on this noiseless scene are already
        // sufficient (6 window frames x 2 cams) to pin the point back near
        // ground truth without needing the pulled-in outside observations.
        for (j, &pid) in p_pulled.iter().enumerate() {
            let perturbed = p_pulled_gt[j] + noise;
            let moved = (recon3.point3d(pid).xyz - perturbed).norm();
            assert!(
                moved > 1.0e-4,
                "VariableWithoutPullIn policy: out-of-window point {j} did not move (was constant before)"
            );
            let err = (recon3.point3d(pid).xyz - p_pulled_gt[j]).norm();
            assert!(
                err < 0.01,
                "VariableWithoutPullIn policy: out-of-window point {j} did not converge \
                 using in-window observations only (error {err})"
            );
        }
        for (j, &pid) in p_window_only.iter().enumerate() {
            let err = (recon3.point3d(pid).xyz - p_window_only_gt[j]).norm();
            assert!(
                err < 0.01,
                "VariableWithoutPullIn policy: window-only point {j} did not converge (error {err})"
            );
        }

        let _ = p_control; // kept alive: constrains the window frames above.
    }
}
