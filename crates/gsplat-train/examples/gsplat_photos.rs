//! A folder of photos -> trained splat -> mesh, in one command.
//!
//! ```text
//! cargo run --release -p visloc-gsplat-train --features gpu,euroc --example gsplat_photos -- \
//!     (--images <folder> | --video VIDEO | --insv VIDEO.insv | --osv VIDEO.OSV) --out <work dir> [--steps 30000] [--max-size 1600] [--focal PX] \
//!     [--principal-point CX,CY] [--camera "MODEL W H PARAMS..."] \
//!     [--back-images <folder> --back-camera "MODEL W H PARAMS..." [--back-camera-mask MASK.png]] \
//!     [--no-mesh] [--normal-weight 0.005] [--appearance] [--exhaustive-max 300] [--window 20]
//!     [--retrieval 30] [--max-keypoints 8192] [--sift-opt key=value ...] [--match-f32] [--exact-match] [--mask-black 12] \
//!     [--max-angle 100] [--stream-images] [--sift-threads N] [--masks <folder>] [--camera-mask MASK.png] [--flip-mask]
//!     [--cpu] [--cpu-sift] [--no-complete-model] [--gpu-ba] [--equirect [--equirect-independent-faces | --equirect-native]]
//!     [--frame-step 10] [--insv-calibrate | --insv-lenses lenses.txt] [--imu FILE [--imu-frame-period S]]
//!     [--video-fps 3 | --density low|medium|dense] [--sharpest-of 3]
//!     [--viewer [HOST:]PORT [--viewer-hold]]
//! ```
//!
//! `--viewer 8090` serves a page at `http://127.0.0.1:8090` that shows the
//! run's stage and, once training starts, renders the splat as it trains
//! from a camera the page orbits (`visloc_gsplat_train::live_view`).
//! `--viewer-hold` keeps serving the trained splat after `scene.ply` is
//! written, until the process is stopped (the mesh is then not extracted).
//!
//! `--masks` keeps SIFT keypoints off the masked-out pixels of per-image PNG
//! masks (COLMAP's `mask_path`; zero = masked out) and leaves them out of
//! the training loss too. `--camera-mask` does the same with one mask for
//! every photo (COLMAP's `camera_mask_path`), for what moves with the
//! camera: a tripod, a monopod, a car's bonnet.
//!
//! SIFT runs on the GPU (`visloc_sift_gpu::VlfeatSiftGpu`, an f32 port of
//! the CPU extractor) unless `--cpu-sift` or `--cpu`; `--cpu` also matches
//! on the CPU. The mapper extends its largest model with the images it left
//! out (its `complete_largest_model`) unless `--no-complete-model`.
//! `--gpu-ba` also solves the mapper's large bundle adjustments on the GPU
//! (docs/gpu_bundle_adjustment.md). `--equirect` takes 2:1 equirectangular
//! (360°) panoramas: each is cut into six 90° cube faces, at most
//! `--max-size` square, which are reconstructed and trained on as pinhole
//! images (`--window` then counts panoramas). The six faces of a panorama
//! are solved as one rig with one centre, unless
//! `--equirect-independent-faces`. `--equirect-native` runs SfM on the
//! panoramas themselves as equirectangular cameras instead, and poses the
//! faces for training from them. Without `--equirect`, a folder of
//! panoramas gets a warning: the pinhole model cannot fit them.
//! `--video` takes an ordinary video instead of `--images`: it is sampled
//! with ffmpeg at `--video-fps` (or `--density`) times `--sharpest-of`
//! frames a second, and the sharpest of every `--sharpest-of` consecutive
//! frames is kept in `<out>/frames`, scaled to `--max-size` unless
//! `--equirect` (kept and
//! reused by later runs; `visloc_gsplat_train::video_frames`).
//! `--insv` takes an Insta360's dual-fisheye frames instead (both lenses
//! side by side, e.g. ffmpeg's `hstack` of the video's two streams): each
//! lens is cut into five 90° faces with the lens calibration in the video's
//! metadata, a frame's ten faces solved as one rig, and the video's IMU
//! scales the model to metres (docs/photos_to_splat.md). Without
//! `--images`, every `--frame-step`-th frame is cut from the video with
//! ffmpeg into `<out>/frames` (kept and reused by later runs).
//! `--insv-calibrate` reconstructs twice: first into `<out>/calibration`,
//! from which both lenses' optical centres and focal lengths are
//! calibrated (`<out>/lenses.txt`), then with the faces cut from the
//! calibrated lenses; `--insv-lenses` takes such a `lenses.txt` instead
//! (docs/insta360_lens.md).
//! `--osv` does the same with a DJI Osmo 360's `.OSV` (docs/osmo360.md;
//! `--osv-calibrate` and `--osv-lenses` likewise), except that its IMU
//! scales the model only if `--imu` names the video too.
//!
//! SfM from `visloc_gsplat_train::photos` (EXIF focal, SIFT, GPU matching,
//! the COLMAP-port mapper, intrinsics refinement), brush-strategy training,
//! then mesh extraction (`visloc_gsplat_train::mesh`). Writes
//! `<out>/scene.ply` and `<out>/mesh.ply`; no COLMAP or Python involved.

use std::path::PathBuf;
use std::time::Instant;

use visloc_gsplat_core::ply::save_ply;
use visloc_gsplat_render::GpuContext;
use visloc_gsplat_train::dataset::load_view_rgb_mask;
use visloc_gsplat_train::dual_fisheye::{
    extract_dual_fisheye_frames, is_osv, read_video_lenses, LensCalibration,
};
use visloc_gsplat_train::init::seed_scene;
use visloc_gsplat_train::live_view::{viewer_addr, LiveStatus, LiveView, LiveViewConfig};
use visloc_gsplat_train::mesh::{extract_from_splat, MeshOptions};
use visloc_gsplat_train::metrics::psnr_masked;
use visloc_gsplat_train::photos::{
    build_photo_dataset, calibrate_insv_lenses, parse_camera_row, BackLens, PhotoSfmConfig,
};
use visloc_gsplat_train::trainer::{TrainConfig, Trainer};
use visloc_gsplat_train::video_frames::{video_frames, VideoFrameOptions, VideoFrames};

const USAGE: &str = "\
usage: gsplat_photos --images <folder> --out <work dir> [options]
       gsplat_photos --video <VIDEO> --out <work dir> [options]
       gsplat_photos --insv <VIDEO.insv> --out <work dir> [options]
       gsplat_photos --osv <VIDEO.OSV> --out <work dir> [options]

A folder of photos -> camera poses (COLMAP model in <out>/sparse/0),
3D Gaussian splats (<out>/scene.ply) and a mesh (<out>/mesh.ply).

training:
  --steps 30000            training steps (0: SfM only)
  --no-mesh                skip the mesh
  --normal-weight 0        normal regularisation weight (e.g. 0.005)
  --appearance             per-photo colour correction
  --viewer [HOST:]PORT     watch training in a browser (HOST defaults to 127.0.0.1;
                           over SSH, forward the port)
  --viewer-hold            after training, keep serving the splat until stopped (no mesh)
  --mask-black N           leave near-black pixels (channels <= N) out of the loss
  --max-angle DEG          leave pixels past DEG off --camera's axis out of the loss
                           (e.g. 100: a 200° fisheye's image circle)
  --masks DIR              per-image masks (PNG, zero = masked out; photo a.jpg's mask is
                           DIR/a.jpg.png or DIR/a.png, resized to the working images but of
                           their aspect): no SIFT keypoint is kept on a masked-out pixel, and
                           the pixels are left out of the loss. Every photo needs a mask.
                           With --insv or --osv: a mask per dual-fisheye frame in <out>/frames
  --camera-mask FILE       one such mask for every photo or frame (of their aspect), for what moves
                           with the camera (a tripod, a monopod); with --masks, a pixel is
                           masked out where either mask has it out
  --mask-people MODEL.onnx mask the people and the bags with them in every photo or frame, with
                           an RF-DETR Seg model (needs --features people and ONNX Runtime,
                           docs/photos_to_splat.md); the masks are kept in <out>/people_masks
  --flip-mask              with --masks or --camera-mask: 255 is masked out instead, 0 kept
SfM:
  --max-size 1600          longest image side
  --focal PX               focal length prior (default: EXIF, else 1.2 x the long side)
  --principal-point CX,CY  principal point prior (default: image centre)
  --camera \"MODEL W H P..\" the photos' calibrated camera, a cameras.txt row without its id
                           (any COLMAP model, e.g. OPENCV_FISHEYE or THIN_PRISM_FISHEYE),
                           scaled to the working images and held fixed; SfM and training
                           follow its lens on the images as they are
  --refine-camera          refine --camera's focal length, principal point and distortion
                           instead (a rough model, e.g. a fisheye's with zero distortion)
  --back-images DIR        a dual fisheye's back lens: its photos, paired with --images' by
                           name once each folder's common ending is cut off (IMG_1_fisheye1
                           with IMG_1_fisheye2); both lenses solved as one rig, the back lens
                           starting half a turn about the vertical, a frame held out whole
  --back-camera \"MODEL W H P..\"  the back lens's calibrated camera, held fixed
  --back-camera-mask FILE  the back lens's --camera-mask
  --no-refine-intrinsics   keep the intrinsics fixed
  --no-lens-distortion     solve the photos without lens distortion (by default it is solved
                           and the working images are undistorted)
  --refine-intrinsics-max N  skip the final intrinsics refinement above N photos
  --focal-prior-sigma S    a focal length known well (--focal or EXIF): the mapper
                           holds it, the final refinement keeps it within S of it
                           (relative; 1e-5 holds it)
  --exhaustive-max 300     match every pair up to this many photos
  --window 20              past --exhaustive-max: match a sliding window
  --retrieval K            past --exhaustive-max: also the K most similar photos
  --max-keypoints 8192     SIFT keypoints per image
  --stream-images          keep one image in memory at a time (read from the working PNGs
                           written to <out>/images) instead of all: peak RAM no longer scales
                           with the number of photos; same result
  --sift-threads N         threads for SIFT extraction (each holds one image's scale space,
                           ~7 GB at 3840 px). Default: all cores; with --stream-images, as
                           many as fit in half the machine's memory (at least 1)
  --sift-opt key=value     extra SIFT settings (repeatable)
  --match-f32              match f32 descriptors instead of COLMAP's u8 ones
  --exact-match            on the CPU, compare every descriptor pair (slower)
  --no-complete-model      leave the largest model as the mapper built it
video:
  --video FILE             the photos are this video's frames (any format ffmpeg reads),
                           cut into <out>/frames, scaled to --max-size unless --equirect
                           (reused by later runs)
  --video-fps 3            frames a second to keep
  --density NAME           --video-fps by name: low (1), medium (3) or dense (6)
  --sharpest-of 3          sample this many times --video-fps and keep the sharpest of every
                           N consecutive frames (motion blur filter; 1: off). The scores are
                           in <out>/video_frames.txt
360-degree panoramas:
  --equirect               cut each panorama into six cube faces (one rig)
  --equirect-independent-faces  solve each face as its own camera
  --equirect-native        SfM on the panoramas as equirectangular cameras
  --insv VIDEO.insv        the photos are this Insta360 video's dual-fisheye frames (lenses
                           side by side): five faces per lens from its lens calibration;
                           its IMU scales the model to metres. Without --images, the frames
                           are cut with ffmpeg into <out>/frames
  --osv VIDEO.OSV          the same with a DJI Osmo 360's video, but without the metric scale
                           (--imu VIDEO.OSV adds it; experimental). Takes --osv-calibrate and
                           --osv-lenses as --insv takes --insv-calibrate and --insv-lenses
  --frame-step 10          with --insv or --osv and no --images: every N-th video frame
  --insv-calibrate         with --insv: reconstruct once into <out>/calibration, calibrate
                           both lenses' optical centres and focal lengths from it
                           (<out>/lenses.txt), then reconstruct with the calibrated lenses
  --insv-lenses FILE       with --insv: cut the faces from the lenses in this lenses.txt
metric scale (video frames named by frame number):
  --imu FILE               IMU log of the camera (Insta360 .insv, DJI .osv, or CSV: SI,
                           EuRoC or OverMaps360 counts);
                           scales the model to metres (<out>/imu_scale.txt)
  --imu-frame-period S     seconds per frame number to start the timing search from
devices:
  --cpu                    extract SIFT and match on the CPU
  --cpu-sift               extract SIFT on the CPU
  --gpu-ba                 solve large bundle adjustments on the GPU

See docs/photos_to_splat.md.";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut images: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut sfm = PhotoSfmConfig::default();
    let mut steps = 30_000usize;
    let mut mesh = true;
    let mut normal_weight = 0.0f32;
    let mut appearance = false;
    let mut frame_step = 10u32;
    let mut insv_calibrate = false;
    let mut viewer: Option<String> = None;
    let mut video: Option<PathBuf> = None;
    let mut video_opts = VideoFrameOptions::default();
    let mut viewer_hold = false;
    let mut people_model: Option<PathBuf> = None;
    let (mut back_images, mut back_camera, mut back_mask) = (None, None, None);
    while let Some(a) = args.next() {
        let mut next = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--images" => images = Some(PathBuf::from(next()?)),
            "--out" => out = Some(PathBuf::from(next()?)),
            "--steps" => steps = next()?.parse()?,
            "--max-size" => sfm.max_size = next()?.parse()?,
            "--focal" => sfm.focal_px = Some(next()?.parse()?),
            "--camera" => sfm.camera = Some(parse_camera_row(&next()?)?),
            "--refine-camera" => sfm.refine_camera = true,
            // A dual fisheye's back lens, solved with the front one as a rig.
            "--back-images" => back_images = Some(PathBuf::from(next()?)),
            "--back-camera" => back_camera = Some(parse_camera_row(&next()?)?),
            "--back-camera-mask" => back_mask = Some(PathBuf::from(next()?)),
            "--principal-point" => {
                let value = next()?;
                let (x, y) = value
                    .split_once(',')
                    .ok_or("--principal-point takes CX,CY")?;
                sfm.principal_point = Some((x.trim().parse()?, y.trim().parse()?));
            }
            "--no-refine-intrinsics" => sfm.refine_intrinsics = false,
            "--no-lens-distortion" => sfm.lens_distortion = false,
            // Skip the final intrinsics refinement above this many
            // registered photos (default: never).
            "--refine-intrinsics-max" => sfm.refine_intrinsics_max_images = next()?.parse()?,
            "--focal-prior-sigma" => sfm.focal_prior_sigma = Some(next()?.parse()?),
            // Match every pair up to this many photos; beyond it, a sliding
            // window of `--window` photos over the sorted file names.
            "--exhaustive-max" => sfm.exhaustive_max = next()?.parse()?,
            "--window" => sfm.window = next()?.parse()?,
            // Past --exhaustive-max: also match each photo with its N most
            // similar photos by appearance (VLAD), e.g. to join revisits.
            "--retrieval" => sfm.retrieval_k = next()?.parse()?,
            "--match-f32" => sfm.match_u8 = false,
            "--exact-match" => sfm.exact_cpu_match = true,
            // Leave near-black regions (channels <= N, e.g. blacked-out
            // people and cars) out of the training loss and the PSNR.
            "--mask-black" => sfm.mask_black = Some(next()?.parse()?),
            "--max-angle" => sfm.max_angle = Some(next()?.parse()?),
            // One image in memory at a time instead of all of them.
            "--stream-images" => sfm.stream_images = true,
            "--sift-threads" => sfm.sift_threads = Some(next()?.parse()?),
            // Per-image masks: keypoints stay off the masked-out pixels, which
            // are also left out of the training loss.
            "--masks" => sfm.mask_dir = Some(PathBuf::from(next()?)),
            "--camera-mask" => sfm.camera_mask = Some(PathBuf::from(next()?)),
            "--flip-mask" => sfm.mask_flip = true,
            // Those masks for the people in the photos, made here.
            "--mask-people" => people_model = Some(PathBuf::from(next()?)),
            "--max-keypoints" => sfm.sift_max_keypoints = next()?.parse()?,
            // Extra SIFT settings, e.g. `--sift-opt affine=1 --sift-opt
            // domain_size_pooling=1` for strongly oblique / wide-baseline photos.
            "--sift-opt" => sfm.sift_overrides.push(next()?),
            "--cpu" => sfm.gpu = false,
            // Large bundle adjustments' reduced camera systems on the GPU.
            "--gpu-ba" => sfm.gpu_ba = true,
            // SIFT on the CPU (the default extracts on the GPU).
            "--cpu-sift" => sfm.gpu_sift = false,
            // Leave the largest model as the mapper built it.
            "--no-complete-model" => sfm.complete_model = false,
            // The defaults, kept for older command lines.
            "--gpu-sift" => sfm.gpu_sift = true,
            "--complete-model" => sfm.complete_model = true,
            // 360° panoramas -> six cube faces each.
            "--equirect" => sfm.equirect = true,
            // Each face its own camera instead of a six-face rig.
            "--equirect-independent-faces" => sfm.equirect_rig = false,
            // SfM on the panoramas as equirectangular cameras.
            "--equirect-native" => sfm.equirect_native = true,
            // Scale the model to metres from the camera's IMU log.
            "--imu" => sfm.imu = Some(PathBuf::from(next()?)),
            // The file's extension tells an Insta360's from a DJI's.
            "--insv" | "--osv" => {
                let path = PathBuf::from(next()?);
                if is_osv(&path) != (a == "--osv") {
                    return Err(format!(
                        "{a} {}: --insv takes an Insta360's .insv, --osv a DJI's .osv",
                        path.display()
                    )
                    .into());
                }
                sfm.insv = Some(path);
            }
            "--insv-calibrate" | "--osv-calibrate" => insv_calibrate = true,
            "--insv-lenses" | "--osv-lenses" => {
                let path = PathBuf::from(next()?);
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                sfm.insv_lenses = Some(
                    LensCalibration::from_text(&text)
                        .map_err(|e| format!("{}: {e}", path.display()))?,
                );
            }
            "--video" => video = Some(PathBuf::from(next()?)),
            "--video-fps" => video_opts.fps = next()?.parse()?,
            "--density" => {
                let name = next()?;
                video_opts.fps = VideoFrameOptions::density_fps(&name)
                    .ok_or(format!("--density {name}: expected low, medium or dense"))?;
            }
            "--sharpest-of" => video_opts.sharpest_of = next()?.parse()?,
            "--frame-step" => frame_step = next()?.parse()?,
            "--imu-frame-period" => sfm.imu_frame_period = Some(next()?.parse()?),
            "--no-mesh" => mesh = false,
            "--viewer" => viewer = Some(next()?),
            "--viewer-hold" => viewer_hold = true,
            "--normal-weight" => normal_weight = next()?.parse()?,
            // Per-photo colour correction (varying exposure / white balance).
            "--appearance" => appearance = true,
            other => return Err(format!("unknown argument {other} (--help lists them)").into()),
        }
    }
    sfm.back_lens = match (back_images, back_camera) {
        (Some(images), Some(camera)) => Some(BackLens {
            images,
            camera,
            camera_mask: back_mask,
        }),
        (None, None) if back_mask.is_none() => None,
        _ => return Err("--back-images and --back-camera go together".into()),
    };
    if people_model.is_some() {
        if !cfg!(feature = "people") {
            return Err("--mask-people needs a build with --features people".into());
        }
        if sfm.mask_dir.is_some() || sfm.mask_flip {
            return Err("--mask-people takes the place of --masks and --flip-mask".into());
        }
        if sfm.equirect || sfm.equirect_native || sfm.back_lens.is_some() {
            return Err("--mask-people does not combine with --equirect or --back-images".into());
        }
    }
    let out = out.ok_or("--out <work dir> is required (--help for usage)")?;
    std::fs::create_dir_all(&out)?;
    if viewer_hold && viewer.is_none() {
        return Err("--viewer-hold needs --viewer".into());
    }
    let mut live = match &viewer {
        Some(a) => {
            let lv = LiveView::start(&viewer_addr(a), LiveViewConfig::default())?;
            println!("live view: http://{}", lv.addr());
            lv.set_stage("sfm");
            Some(lv)
        }
        None => None,
    };
    if video.is_some() && (images.is_some() || sfm.insv.is_some()) {
        return Err("--video takes the place of --images, --insv and --osv".into());
    }
    let images = match (images, &sfm.insv) {
        (Some(images), _) => images,
        // An ordinary video's sharpest frames, cut once into <out>/frames.
        (None, None) if video.is_some() => {
            let video = video.as_deref().unwrap_or_else(|| unreachable!());
            let frames = out.join("frames");
            // A panorama's --max-size is its faces' size, not its own.
            video_opts.max_size = if sfm.equirect || sfm.equirect_native {
                0
            } else {
                sfm.max_size
            };
            let t = Instant::now();
            match video_frames(video, &frames, &video_opts)? {
                VideoFrames::Reused(n) => {
                    println!("video: reusing the {n} frames in {}", frames.display())
                }
                VideoFrames::Cut(report) => println!(
                    "video: kept {} of {} frames sampled at {} fps (the sharpest of every {}) \
                     in {} ({:.1} s)",
                    report.kept(),
                    report.candidates.len(),
                    video_opts.fps * video_opts.sharpest_of.max(1) as f64,
                    video_opts.sharpest_of.max(1),
                    frames.display(),
                    t.elapsed().as_secs_f64()
                ),
            }
            frames
        }
        // The video's frames, cut once into <out>/frames.
        (None, Some(video)) => {
            let frames = out.join("frames");
            let have = std::fs::read_dir(&frames).map_or(0, |d| {
                d.filter_map(|e| e.ok())
                    .filter(|e| e.path().extension().is_some_and(|x| x == "jpg"))
                    .count()
            });
            if have > 0 {
                println!("insv: reusing the {have} frames in {}", frames.display());
            } else {
                let (lenses, _) = read_video_lenses(video)?;
                let t = Instant::now();
                let n =
                    extract_dual_fisheye_frames(video, &frames, frame_step, &lenses, sfm.max_size)?;
                println!(
                    "insv: cut {n} frames (every {frame_step}th) into {} with ffmpeg ({:.1} s)",
                    frames.display(),
                    t.elapsed().as_secs_f64()
                );
            }
            frames
        }
        (None, None) => {
            return Err("--images <folder> or --video is required (--help for usage)".into())
        }
    };
    #[cfg(feature = "people")]
    if let Some(model) = &people_model {
        let t = Instant::now();
        let masks = out.join("people_masks");
        let mut segmenter =
            visloc_objects::PeopleSegmenter::load_from_path(model, Default::default())?;
        let (written, kept) = visloc_gsplat_train::people::write_people_masks(
            &images,
            &masks,
            &mut segmenter,
            &mut |m: &str| println!("{m}"),
        )?;
        println!(
            "people: wrote {written} masks into {}, reused {kept} ({:.1} s)",
            masks.display(),
            t.elapsed().as_secs_f64()
        );
        sfm.mask_dir = Some(masks);
    }
    let t0 = Instant::now();
    if insv_calibrate {
        if sfm.insv.is_none() {
            return Err("--insv-calibrate needs --insv (--osv-calibrate: --osv)".into());
        }
        let first = out.join("calibration");
        std::fs::create_dir_all(&first)?;
        println!(
            "insv: reconstructing into {} to calibrate the lenses",
            first.display()
        );
        build_photo_dataset(&images, &first, &sfm, &mut |m: &str| println!("{m}"))?;
        let cal = calibrate_insv_lenses(&first, &sfm, &mut |m: &str| println!("{m}"))?;
        std::fs::write(out.join("lenses.txt"), cal.to_text())?;
        sfm.insv_lenses = Some(cal);
        println!(
            "insv: reconstructing with the calibrated lenses ({:.1} s so far)",
            t0.elapsed().as_secs_f64()
        );
    }

    let (dataset, points, report) =
        build_photo_dataset(&images, &out, &sfm, &mut |m: &str| println!("{m}"))?;
    println!(
        "sfm done in {:.1}s: {}/{} registered, focal {:.1} -> {:.1} px ({}), {} points",
        t0.elapsed().as_secs_f64(),
        report.registered,
        report.images,
        report.focal_prior,
        report.focal,
        report.focal_source,
        report.points
    );
    if let Some(scale) = report.metric_scale {
        println!("model in metres: {scale:.4} m per SfM unit (<out>/imu_scale.txt)");
    }
    if steps == 0 {
        return Ok(());
    }

    let init = seed_scene(&points, 3);
    let cfg = TrainConfig {
        steps,
        normal_weight,
        appearance,
        alpha_mask: sfm.mask_black.is_some()
            || sfm.max_angle.is_some()
            || sfm.mask_dir.is_some()
            || sfm.camera_mask.is_some(),
        ..TrainConfig::brush_preset()
    };
    let t_train = Instant::now();
    let mut trainer = Trainer::new(GpuContext::new()?, &dataset, &init, cfg)?;
    if let Some(lv) = live.as_mut() {
        lv.set_cameras(dataset.train.iter().map(|v| (v.name.as_str(), &v.camera)));
    }
    // The held-out views' images, read once. A view masked out whole (a face
    // that sees only whoever holds the camera) has no PSNR.
    let mut held_out = Vec::new();
    for v in &dataset.eval {
        let (gt, valid) = load_view_rgb_mask(v)?;
        if valid.as_ref().is_none_or(|v| v.contains(&true)) {
            held_out.push((v, gt, valid));
        }
    }
    let held_out_psnr = |trainer: &mut Trainer| -> Option<f64> {
        (!held_out.is_empty()).then(|| {
            let sum: f64 = held_out
                .iter()
                .map(|(v, gt, valid)| {
                    psnr_masked(&trainer.render(&v.camera).rgb, gt, valid.as_deref())
                })
                .sum();
            sum / held_out.len() as f64
        })
    };
    let mut last_loss = None;
    let mut log_loss = 0.0f32;
    // With the viewer on, the page's charts get the loss every 100 steps
    // and the held-out PSNR every 1000; without it, the loss is read once
    // per 1000 steps as before.
    let window = if live.is_some() { 100 } else { 1000 };
    for step in 1..=steps {
        trainer.step()?;
        if step % window == 0 {
            let loss = trainer.take_mean_loss();
            last_loss = Some(loss);
            log_loss += loss;
        }
        if step % 1000 == 0 {
            let psnr = match live.as_ref() {
                Some(lv) => held_out_psnr(&mut trainer).inspect(|&p| lv.add_eval(step, p)),
                None => None,
            };
            println!(
                "step {step:6}  l1 {:.4}  {}gaussians {}  ({:.0}s)",
                log_loss / (1000 / window) as f32,
                psnr.map_or(String::new(), |p| format!("held-out psnr {p:.2}  ")),
                trainer.num_gaussians(),
                t_train.elapsed().as_secs_f64()
            );
            log_loss = 0.0;
        }
        if let Some(lv) = live.as_mut() {
            if step % 50 == 0 || step == steps {
                lv.set_status(LiveStatus {
                    stage: "training".into(),
                    step,
                    total_steps: steps,
                    loss: last_loss,
                    gaussians: trainer.num_gaussians(),
                    elapsed_s: t_train.elapsed().as_secs_f64(),
                    editable: false,
                });
            }
            lv.poll(|v| trainer.render(v));
        }
    }
    let psnr = held_out_psnr(&mut trainer);
    if let (Some(lv), Some(p)) = (live.as_ref(), psnr) {
        lv.add_eval(steps, p);
    }
    println!(
        "trained {steps} steps in {:.1}s; held-out psnr {:.2} over {} views",
        t_train.elapsed().as_secs_f64(),
        psnr.unwrap_or(0.0),
        dataset.eval.len()
    );
    let scene = trainer.scene();
    let ply = out.join("scene.ply");
    save_ply(&scene, &ply)?;
    println!("wrote {}", ply.display());
    if let Some(lv) = live.as_mut() {
        if viewer_hold {
            lv.set_stage("trained (holding)");
            println!("live view: serving the trained splat until stopped (Ctrl-C)");
            loop {
                if !lv.poll(|v| trainer.render(v)) {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            }
        }
        lv.stop_rendering();
        lv.set_stage(if mesh { "meshing" } else { "done" });
    }
    drop(trainer);

    if mesh {
        let views: Vec<_> = dataset
            .train
            .iter()
            .chain(&dataset.eval)
            .map(|v| &v.camera)
            .collect();
        let support: Vec<[f32; 3]> = points
            .iter()
            .map(|p| [p.position.x, p.position.y, p.position.z])
            .collect();
        let (m, summary, _) = extract_from_splat(
            GpuContext::new()?,
            &scene,
            &views,
            &support,
            &MeshOptions::default(),
        )?;
        println!("{summary}");
        let path = out.join("mesh.ply");
        m.write_ply(&path)?;
        println!("wrote {}", path.display());
    }
    if let Some(lv) = &live {
        lv.set_stage("done");
    }
    println!("total {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}
