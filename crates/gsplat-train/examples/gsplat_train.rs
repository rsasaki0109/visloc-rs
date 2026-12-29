//! Train a 3DGS scene from a COLMAP dataset with the Rust/wgpu trainer.
//!
//! ```text
//! cargo run --release -p visloc-gsplat-train --features gpu --example gsplat_train -- \
//!     --data <colmap_root> --steps 7000 --out scene.ply [--eval-every 1000] \
//!     [--max-face-size 1600] [--min-face-points 15] [--faces-dir <dir>] [--alpha-mask] \
//!     [--depth-prior <dir> [--depth-weight 0.1] [--depth-every 1]] \
//!     [--lidar-views <dir> [--lidar-weight 10] [--lidar-every 4]] [--viewer [HOST:]PORT]
//! ```
//!
//! `--viewer 8090` serves a page at `http://127.0.0.1:8090` that renders
//! the splat as it trains, from a camera the page orbits
//! (`visloc_gsplat_train::live_view`).
//!
//! `--depth-prior` trains the rendered depth against a prior depth per
//! training view, `<dir>/<image name>.bin` (width, height `u32`, camera-z
//! `f32` per pixel, 0 = none; e.g. a LiDAR scan projected into the view):
//! `--depth-weight` x the mean relative L1 `|D - P| / P` over all pixels,
//! on every `--depth-every`-th step (each such step takes the device
//! rasterizer, slower than the host one on a CPU adapter).
//!
//! `--lidar-views` adds depth-only views at the LiDAR: `<dir>/views.txt`
//! lists cameras (`name qw qx qy qz tx ty tz fx fy cx cy`, COLMAP's
//! world-to-camera pose, pinhole intrinsics at the training image size) and
//! `<dir>/<name>.bin` their prior depth in the `--depth-prior` format, e.g.
//! the scan projected into pinhole faces around the sensor. Every
//! `--lidar-every`-th step trains one of them, round robin, with
//! `--lidar-weight` x the same relative L1 and no photometric term, in place
//! of a photo step (`Trainer::load_lidar_views`). It trades image quality
//! for geometry where the cameras do not look: on KITTI 0018 (613x185, LiDAR
//! depth priors at weight 10), 696 faces from the training frames' scans at
//! weight 10, every 4th step, took a simulated Velodyne's range error behind
//! and beside the car from 7.7 % to 5.7 % and cost 0.85 dB of held-out PSNR;
//! so a splat for a LiDAR simulator, not for the camera.
//!
//! `--alpha-mask` leaves out of the loss the pixels whose image alpha is
//! below 128 (RGBA images: masked-out content such as blurred faces or the
//! camera's holder).
//!
//! `--pose-lr 5e-4` refines the training views' camera poses with the scene
//! from step `--pose-start` on (`visloc_gsplat_train::pose_opt`: the pose
//! gradient through the gaussians' means, Adam per view; at most about that
//! many radians, and that times the scene extent, per step). The refined
//! poses are written beside `--out` as `<out>.images.txt` (COLMAP
//! `images.txt` lines, training views only). The held-out views keep their
//! poses.
//!
//! `--quick` trains with the browser page's short schedule
//! (`TrainConfig::quick_preset`; `--steps` and `--max-gaussians` apply).
//!
//! `--align-held-out N` also reports the held-out PSNR after `N` pose-only
//! steps per held-out view on the finished, frozen splat. It tells a blurred
//! splat from a sharp one seen through slightly wrong held-out poses; the
//! held-out images then are used for their poses, so quote it as such.
//!
//! Initialises from `sparse/0/points3D.txt` (or `points3D.bin`; the model may
//! be text or binary), holds out every 8th view (the brush / Inria split),
//! trains on the rest and reports eval PSNR with the same renderer and
//! metric as `gsplat_eval`.
//!
//! A model whose camera is `EQUIRECTANGULAR` (360° panoramas, as COLMAP 4.1
//! writes it) is trained on the six 90° cube faces of every panorama, the
//! ones `gsplat_photos --equirect` uses: a face is at most `--max-face-size`
//! px square, is left out if it sees fewer than `--min-face-points` of the
//! model's points, and is written as a PNG to `--faces-dir` (default
//! `<colmap_root>/equirect_faces`). Every 8th panorama is held out, with all
//! its faces.

use std::path::PathBuf;
use std::time::Instant;

use visloc_gsplat_core::ply::save_ply;
use visloc_gsplat_render::GpuContext;
use visloc_gsplat_train::config::pack_rgba8;
use visloc_gsplat_train::dataset::{
    find_model_dir, load_colmap_dataset_with, load_view_rgb, EquirectOptions,
};
use visloc_gsplat_train::init::{read_points3d, seed_scene};
use visloc_gsplat_train::live_view::{viewer_addr, LiveStatus, LiveView, LiveViewConfig};
use visloc_gsplat_train::metrics::psnr;
use visloc_gsplat_train::trainer::{TrainConfig, Trainer};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut data: Option<PathBuf> = None;
    let mut out = PathBuf::from("gsplat_train.ply");
    let mut cfg = TrainConfig::default();
    let mut eval_every = 1000usize;
    let mut export_steps: Vec<usize> = Vec::new();
    let mut init_ply: Option<PathBuf> = None;
    let mut viewer: Option<String> = None;
    let mut depth_prior: Option<PathBuf> = None;
    let mut depth_weight = 0.1f32;
    let mut lidar_views: Option<PathBuf> = None;
    let mut lidar_weight = 10.0f32;
    let mut lidar_every = 4usize;
    let mut brush_strategy = false;
    let mut quick = false;
    let mut align_held_out = 0usize;
    let mut mean_noise: Option<f32> = None;
    let mut aux_weights: Option<(f32, f32)> = None;
    let mut max_gaussians: Option<usize> = None;
    let mut equirect = EquirectOptions::default();
    while let Some(a) = args.next() {
        let mut next = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--data" => data = Some(PathBuf::from(next()?)),
            "--out" => out = PathBuf::from(next()?),
            "--steps" => cfg.steps = next()?.parse()?,
            "--eval-every" => eval_every = next()?.parse()?,
            "--quick" => quick = true,
            "--align-held-out" => align_held_out = next()?.parse()?,
            "--no-densify" => cfg.densify = None,
            "--ssim-weight" => cfg.ssim_weight = next()?.parse()?,
            "--ssim-every" => cfg.ssim_every = next()?.parse()?,
            "--sh-interval" => cfg.sh_degree_interval = next()?.parse()?,
            "--max-gaussians" => max_gaussians = Some(next()?.parse()?),
            // The view order, refine sampling and mean noise (default 42).
            "--seed" => cfg.seed = next()?.parse()?,
            // brush strategy ablations: mean noise weight (brush: 40) and
            // the opacity / scale aux-loss weights (brush: 1e-9, 1e-8).
            "--mean-noise" => mean_noise = Some(next()?.parse::<f32>()?),
            "--aux-weights" => {
                let v: Vec<f32> = next()?
                    .split(',')
                    .map(|x| x.parse())
                    .collect::<Result<_, _>>()?;
                aux_weights = Some((v[0], v[1]));
            }
            // brush 0.3's refine strategy, mean noise and learning rates.
            "--strategy" => match next()?.as_str() {
                "brush" => brush_strategy = true,
                "inria" => brush_strategy = false,
                other => return Err(format!("unknown strategy {other}").into()),
            },
            // Depth-normal consistency loss for mesh extraction (0 = off),
            // active from --normal-start on.
            "--normal-weight" => cfg.normal_weight = next()?.parse()?,
            "--normal-start" => cfg.normal_start = next()?.parse()?,
            // Per-image affine colour correction (exposure / white balance).
            "--appearance" => cfg.appearance = true,
            "--alpha-mask" => cfg.alpha_mask = true,
            "--pose-lr" => cfg.pose_lr = next()?.parse()?,
            "--pose-start" => cfg.pose_start = next()?.parse()?,
            "--depth-prior" => depth_prior = Some(PathBuf::from(next()?)),
            "--depth-weight" => depth_weight = next()?.parse()?,
            "--lidar-views" => lidar_views = Some(PathBuf::from(next()?)),
            "--lidar-weight" => lidar_weight = next()?.parse()?,
            "--lidar-every" => lidar_every = next()?.parse()?,
            "--depth-every" => cfg.depth_every = next()?.parse()?,
            "--max-face-size" => equirect.max_face_size = next()?.parse()?,
            "--min-face-points" => equirect.min_face_points = next()?.parse()?,
            "--faces-dir" => equirect.faces_dir = Some(PathBuf::from(next()?)),
            "--init-ply" => init_ply = Some(PathBuf::from(next()?)),
            "--export-steps" => {
                export_steps = next()?
                    .split(',')
                    .map(|s| s.trim().parse())
                    .collect::<Result<_, _>>()?
            }
            "--viewer" => viewer = Some(next()?),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let data = data.ok_or("--data <colmap root> is required")?;
    if lidar_views.is_some() {
        cfg.lidar_weight = lidar_weight;
        cfg.lidar_every = lidar_every;
    }
    if depth_prior.is_some() {
        cfg.depth_weight = depth_weight;
    }
    if brush_strategy {
        let keep_densify_off = cfg.densify.is_none();
        cfg = TrainConfig {
            steps: cfg.steps,
            seed: cfg.seed,
            ssim_weight: cfg.ssim_weight,
            ssim_every: cfg.ssim_every,
            sh_degree_interval: cfg.sh_degree_interval,
            background: cfg.background,
            normal_weight: cfg.normal_weight,
            normal_start: cfg.normal_start,
            depth_every: cfg.depth_every,
            appearance: cfg.appearance,
            pose_lr: cfg.pose_lr,
            pose_start: cfg.pose_start,
            ..TrainConfig::brush_preset()
        };
        if keep_densify_off {
            // --no-densify: no refine either (fixed population).
            cfg.brush_refine = None;
        }
    }
    if quick {
        cfg = TrainConfig {
            seed: cfg.seed,
            pose_lr: cfg.pose_lr,
            pose_start: cfg.pose_start,
            ..TrainConfig::quick_preset(cfg.steps, max_gaussians.unwrap_or(60_000))
        };
    }
    if let Some(w) = mean_noise {
        if let Some(b) = cfg.brush_refine.as_mut() {
            b.mean_noise_weight = w;
        }
    }
    if let Some((o, sc)) = aux_weights {
        cfg.opac_loss_weight = o;
        cfg.scale_loss_weight = sc;
    }
    if let Some(cap) = max_gaussians {
        if let Some(d) = cfg.densify.as_mut() {
            d.max_gaussians = cap;
        }
        if let Some(b) = cfg.brush_refine.as_mut() {
            b.max_gaussians = cap;
        }
    }

    let dataset = load_colmap_dataset_with(&data, Some(8), &equirect, &mut |m| println!("{m}"))?;
    let points = read_points3d(find_model_dir(&data)?)?;
    let init = match &init_ply {
        Some(p) => visloc_gsplat_core::ply::load_ply(p)?,
        None => seed_scene(&points, 3),
    };
    println!(
        "{} points, {} train / {} eval views",
        points.len(),
        dataset.train.len(),
        dataset.eval.len()
    );
    let eval_gt: Vec<Vec<[f32; 3]>> = dataset
        .eval
        .iter()
        .map(load_view_rgb)
        .collect::<Result<_, _>>()?;

    let ctx = GpuContext::new()?;
    println!("adapter: {}", ctx.adapter_info.name);
    let t0 = Instant::now();
    let mut trainer = Trainer::new(ctx, &dataset, &init, cfg.clone())?;
    if let Some(dir) = &depth_prior {
        let found = trainer.load_depth_priors(dir);
        println!(
            "depth priors for {found} / {} training views (weight {}, every {} steps)",
            dataset.train.len(),
            cfg.depth_weight,
            cfg.depth_every.max(1)
        );
    }
    if let Some(dir) = &lidar_views {
        let n = trainer.load_lidar_views(dir)?;
        println!(
            "{n} LiDAR views (weight {}, every {} steps)",
            cfg.lidar_weight, cfg.lidar_every
        );
    }
    println!(
        "setup {:.1}s, scene extent {:.3}",
        t0.elapsed().as_secs_f64(),
        trainer.extent()
    );

    let mut live = match &viewer {
        Some(a) => {
            let mut lv = LiveView::start(&viewer_addr(a), LiveViewConfig::default())?;
            lv.set_cameras(dataset.train.iter().map(|v| (v.name.as_str(), &v.camera)));
            println!("live view: http://{}", lv.addr());
            Some(lv)
        }
        None => None,
    };
    let mut last_loss = None;
    let train_start = Instant::now();
    let eval = |trainer: &mut Trainer| {
        let mut sum = 0.0;
        for (v, gt) in dataset.eval.iter().zip(&eval_gt) {
            let img = trainer.render(&v.camera);
            sum += psnr(&img.rgb, gt);
        }
        sum / dataset.eval.len().max(1) as f64
    };
    for step in 1..=cfg.steps {
        trainer.step()?;
        if export_steps.contains(&step) {
            let p = out.with_file_name(format!(
                "{}_{step:05}.ply",
                out.file_stem().unwrap_or_default().to_string_lossy()
            ));
            save_ply(&trainer.scene(), &p)?;
            println!("  exported {}", p.display());
        }
        if let Some(r) = trainer.take_densify_report() {
            if step % 1000 == 0 {
                println!(
                    "  densify @{step}: {} -> {} (+{} clone, +{} split, -{} prune)",
                    r.before, r.after, r.cloned, r.split, r.pruned
                );
            }
        }
        if step % 1000 == 0 && std::env::var_os("GSPLAT_MEM_REPORT").is_some() {
            if let Some(r) = trainer.memory_report() {
                println!("  {r}");
            }
        }
        if step % 100 == 0 {
            let loss = trainer.take_mean_loss();
            last_loss = Some(loss);
            if let Some(p) = trainer.take_profile() {
                let line: Vec<String> = p
                    .stages
                    .iter()
                    .map(|(n, ms, c)| format!("{n} {:.1}", ms / *c as f64))
                    .collect();
                println!("  profile (ms/step): {}", line.join("  "));
            }
            if step % eval_every == 0 || step == cfg.steps {
                let train_s = train_start.elapsed().as_secs_f64();
                let p = eval(&mut trainer);
                if let Some(lv) = live.as_ref().filter(|_| !dataset.eval.is_empty()) {
                    lv.add_eval(step, p);
                }
                println!(
                    "step {step:6}  l1 {loss:.4}  eval psnr {p:.3}  gaussians {}  ({train_s:.0}s)",
                    trainer.num_gaussians()
                );
            } else if step % 500 == 0 {
                println!(
                    "step {step:6}  l1 {loss:.4}  gaussians {}",
                    trainer.num_gaussians()
                );
            }
        }
        if let Some(lv) = live.as_mut() {
            if step % 50 == 0 || step == cfg.steps {
                lv.set_status(LiveStatus {
                    stage: "training".into(),
                    step,
                    total_steps: cfg.steps,
                    loss: last_loss,
                    gaussians: trainer.num_gaussians(),
                    elapsed_s: train_start.elapsed().as_secs_f64(),
                    editable: false,
                });
            }
            lv.poll(|v| trainer.render(v));
        }
    }
    if let Some(lv) = live.as_mut() {
        lv.stop_rendering();
        lv.set_stage("done");
    }
    println!(
        "trained {} steps in {:.1}s",
        cfg.steps,
        train_start.elapsed().as_secs_f64()
    );
    save_ply(&trainer.scene(), &out)?;
    println!("wrote {}", out.display());
    if align_held_out > 0 && !dataset.eval.is_empty() {
        // The held-out views as the training views of a run that moves
        // nothing but their poses, coarse then fine (the mean rate is
        // interpolated in logarithms, so tiny rather than 0).
        let scene = trainer.scene();
        let mut held_out = dataset.eval.clone();
        for (pose_lr, share) in [(1e-3, 0.6), (2e-4, 0.4)] {
            let steps = (align_held_out as f64 * share).ceil() as usize * held_out.len();
            let frozen = TrainConfig {
                steps,
                lr_mean: 1e-30,
                lr_mean_final: 1e-30,
                lr_quat: 0.0,
                lr_scale: 0.0,
                lr_scale_final: None,
                lr_opacity: 0.0,
                lr_sh_dc: 0.0,
                lr_sh_rest: 0.0,
                sh_degree_interval: 0,
                densify: None,
                brush_refine: None,
                pose_lr,
                pose_start: 0,
                ..cfg.clone()
            };
            let images = eval_gt.iter().map(|gt| pack_rgba8(gt, None)).collect();
            let mut aligner =
                Trainer::from_images(GpuContext::new()?, held_out, images, &scene, frozen)?;
            for _ in 0..steps {
                aligner.step()?;
            }
            held_out = aligner.train_views().to_vec();
        }
        let views: Vec<_> = held_out.iter().map(|v| v.camera).collect();
        let db: f64 = views
            .iter()
            .zip(&eval_gt)
            .map(|(v, gt)| psnr(&trainer.render(v).rgb, gt))
            .sum::<f64>()
            / views.len() as f64;
        println!("held-out PSNR after aligning the held-out poses: {db:.3}");
    }
    if cfg.pose_lr > 0.0 {
        let path = PathBuf::from(format!("{}.images.txt", out.display()));
        let mut text = String::from(
            "# Refined training-view poses: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n",
        );
        for (i, v) in trainer.train_views().iter().enumerate() {
            let r = v.camera.rotation.cast::<f64>();
            let q = nalgebra::UnitQuaternion::from_matrix(&r);
            let t = v.camera.translation;
            text.push_str(&format!(
                "{} {} {} {} {} {} {} {} 1 {}\n\n",
                i + 1,
                q.w,
                q.i,
                q.j,
                q.k,
                t.x,
                t.y,
                t.z,
                v.name
            ));
        }
        std::fs::write(&path, text)?;
        println!("wrote {}", path.display());
    }
    Ok(())
}
