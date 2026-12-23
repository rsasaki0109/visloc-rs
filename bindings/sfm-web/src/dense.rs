//! Dense reconstruction after the mapper: `visloc-mvs`'s PatchMatch depth
//! and normal maps, fused into a coloured point cloud, on the CPU and from
//! memory (the model as COLMAP text, the photos as decoded at the working
//! size). The browser runs it on one thread, so it works on smaller images
//! and fewer source views than the native `mvs` example's defaults.

use image::RgbImage;
use visloc_mvs::{
    estimate, estimate_from, estimate_with_prior, fuse_with, multi_scale_depth_maps,
    parse_text_model, DepthMap, FusedPoint, FusionOptions, MultiScaleOptions, PatchMatchOptions,
    PlanarPrior, PlanarPriorOptions, Workspace, WorkspaceOptions,
};

use visloc_mvs::{
    dem, georeference, orthophoto, Dem, Fix, GroundFrame, Orthophoto, RasterOptions, View,
};

use crate::{colmap_text, Model, Photo};

/// How the dense step runs.
#[derive(Debug, Clone)]
pub struct DenseOptions {
    /// The long side of the images PatchMatch works on, in pixels (at most
    /// the photos' working size).
    pub max_image_size: u32,
    /// Source views per reference view.
    pub num_sources: usize,
    /// Pyramid levels, each half the size of the next.
    pub scales: usize,
    /// Geometric consistency passes per scale.
    pub geom_passes: usize,
    /// ACMP's planar prior after each scale's photometric pass.
    pub planar_prior: bool,
    /// Red-black PatchMatch iterations per pass.
    pub iterations: usize,
    /// Source views that must agree on a fused point.
    pub min_consistent: usize,
}

impl Default for DenseOptions {
    fn default() -> Self {
        Self {
            max_image_size: 640,
            num_sources: 6,
            scales: 2,
            geom_passes: 1,
            planar_prior: true,
            iterations: 3,
            min_consistent: 1,
        }
    }
}

/// What both dense paths run on: the registered photos' workspace and
/// the pass and fusion settings.
struct Prepared {
    ws: Workspace,
    multi_scale: MultiScaleOptions,
    fusion: FusionOptions,
}

fn prepare(
    model: &Model,
    photos: &[Photo],
    images: &[RgbImage],
    options: &DenseOptions,
    log: &mut dyn FnMut(&str),
) -> Result<Prepared, String> {
    if images.len() != photos.len() {
        return Err(format!(
            "{} images for {} photos",
            images.len(),
            photos.len()
        ));
    }
    if model.cameras.len() < 2 {
        return Err("dense reconstruction needs at least two registered photos".into());
    }
    let (w, h) = photos.first().map_or((1, 1), |p| (p.width, p.height));
    // The COLMAP export at the working size lists the registered photos in
    // registration order; the images follow that order.
    let [cameras, images_txt, points] = colmap_text(model, photos, w, h);
    let sparse = parse_text_model(&cameras, &images_txt, &points).map_err(|e| e.to_string())?;
    let registered: Vec<RgbImage> = model
        .cameras
        .iter()
        .map(|c| images[c.index].clone())
        .collect();
    let ws_options = WorkspaceOptions {
        max_image_size: Some(options.max_image_size),
        num_sources: options.num_sources,
        ..WorkspaceOptions::default()
    };
    let ws =
        Workspace::from_images(&sparse, &registered, &ws_options).map_err(|e| e.to_string())?;
    log(&format!(
        "{} views at {}x{}, {} sources each",
        ws.views.len(),
        ws.views[0].width,
        ws.views[0].height,
        options.num_sources
    ));
    let multi_scale = MultiScaleOptions {
        geom_iterations: 2,
        patch_match: PatchMatchOptions {
            iterations: options.iterations,
            ..PatchMatchOptions::default()
        },
        scales: options.scales.max(1),
        geom_passes: options.geom_passes,
        planar_prior: options.planar_prior.then(PlanarPriorOptions::default),
        ..MultiScaleOptions::default()
    };
    let fusion = FusionOptions {
        min_consistent_views: options.min_consistent,
        ..FusionOptions::default()
    };
    Ok(Prepared {
        ws,
        multi_scale,
        fusion,
    })
}

/// The dense point cloud of the registered photos, on the CPU: `images[i]`
/// is photo `i` at its working size (as `photos[i]` was extracted from).
/// `log` receives a line per stage.
pub fn densify(
    model: &Model,
    photos: &[Photo],
    images: &[RgbImage],
    options: &DenseOptions,
    log: &mut dyn FnMut(&str),
) -> Result<Dense, String> {
    let Prepared {
        ws,
        multi_scale,
        fusion,
    } = prepare(model, photos, images, options, log)?;
    // The photometric passes keep their costs (the planar prior reads them);
    // the other passes drop them, as nothing else does.
    let photometric =
        |ws: &Workspace, v: usize, o: &PatchMatchOptions, prior: Option<&[DepthMap]>| {
            estimate(ws, v, o, prior)
        };
    let geometric =
        |ws: &Workspace, v: usize, o: &PatchMatchOptions, prior: Option<&[DepthMap]>| {
            let mut map = estimate(ws, v, o, prior);
            map.cost = Vec::new();
            map
        };
    let prior = |ws: &Workspace,
                 v: usize,
                 o: &PatchMatchOptions,
                 po: &PlanarPriorOptions,
                 start: &DepthMap,
                 prior: &PlanarPrior| {
        let mut map = estimate_with_prior(ws, v, o, po, start, prior);
        map.cost = Vec::new();
        map
    };
    let maps = multi_scale_depth_maps(
        &ws,
        &multi_scale,
        &photometric,
        &estimate_from,
        &prior,
        &geometric,
        log,
    );
    Ok(finish(model, ws, maps, &fusion, log))
}

/// [`densify`] with PatchMatch on WebGPU (fusion stays on the CPU): the
/// passes `visloc-mvs`'s `mvs --gpu` runs, awaited so the browser is not
/// blocked while the GPU works.
#[cfg(target_arch = "wasm32")]
pub async fn densify_gpu(
    model: &Model,
    photos: &[Photo],
    images: &[RgbImage],
    options: &DenseOptions,
    gpu: &visloc_mvs::GpuPatchMatch,
    log: &mut dyn FnMut(&str),
) -> Result<Dense, String> {
    let Prepared {
        ws,
        multi_scale,
        fusion,
    } = prepare(model, photos, images, options, log)?;
    let maps = visloc_mvs::multi_scale_depth_maps_async(&ws, &multi_scale, gpu, log).await;
    Ok(finish(model, ws, maps, &fusion, log))
}

/// A dense reconstruction: the fused points, and what the rasters need
/// besides them: the views PatchMatch worked on and each one's fused depths
/// (camera z per pixel, 0 where none).
pub struct Dense {
    pub points: Vec<FusedPoint>,
    pub views: Vec<View>,
    /// Each view's photo.
    pub photos: Vec<usize>,
    pub depths: Vec<Vec<f32>>,
}

fn finish(
    model: &Model,
    ws: Workspace,
    maps: Vec<DepthMap>,
    fusion: &FusionOptions,
    log: &mut dyn FnMut(&str),
) -> Dense {
    let mut depths = vec![Vec::new(); ws.views.len()];
    let points = fuse_with(&ws, maps, fusion, &mut |v, depth| {
        depths[v] = depth.to_vec();
    });
    log(&format!("fusion: {} points", points.len()));
    Dense {
        points,
        views: ws.views,
        photos: model.cameras.iter().map(|c| c.index).collect(),
        depths,
    }
}

/// A DEM and an orthophoto of a dense reconstruction (see
/// `visloc_mvs::raster`).
pub struct Rasters {
    pub dem: Dem,
    pub ortho: Orthophoto,
}

/// A photo's GPS fix from its EXIF, if it has one with an altitude.
pub fn exif_fix(bytes: &[u8]) -> Option<Fix> {
    let fix = visloc_io::gps_prior::exif_gps(bytes)?;
    Some(Fix {
        lat: fix.lat_deg,
        lon: fix.lon_deg,
        alt: fix.alt_m?,
    })
}

/// The rasters of `dense`: on the UTM grid in metres when the photos' GPS
/// fixes (`fixes[i]` is photo `i`'s) place the model, else over the ground
/// plane the photos suggest, in the model's units. `log` receives a line
/// per step.
pub fn rasters(
    dense: &Dense,
    fixes: &[Option<Fix>],
    options: &RasterOptions,
    log: &mut dyn FnMut(&str),
) -> Result<Rasters, String> {
    let fixes: Vec<Option<Fix>> = dense
        .photos
        .iter()
        .map(|&i| fixes.get(i).copied().flatten())
        .collect();
    let (frame, unit) = match georeference(&dense.views, &fixes) {
        Ok(g) => {
            log(&format!(
                "georeferenced to EPSG:{} by {} GPS fixes ({} left out), {:.1} m horizontal and {:.1} m vertical RMS{}",
                g.frame.crs.as_ref().map_or(0, |c| c.epsg),
                g.used,
                g.rejected,
                g.rms.0,
                g.rms.1,
                if g.up_from_photos {
                    "; the fixes are near one line, so the level across it is the photos'"
                } else {
                    ""
                }
            ));
            (g.frame, "m")
        }
        Err(why) => {
            log(&format!("not georeferenced: {why}"));
            let frame = GroundFrame::from_views(&dense.views).ok_or("no views")?;
            (frame, "model units")
        }
    };
    let dem = dem(&dense.points, &frame, options).ok_or("no dense points")?;
    let base = dem.frame.crs.as_ref().map_or(0.0, |c| c.up);
    let (lo, hi) = dem.range().unwrap_or((0.0, 0.0));
    log(&format!(
        "DEM: {}x{} cells of {:.4}, {:.0}% covered, heights {:.3} to {:.3} {unit}",
        dem.width,
        dem.height,
        dem.cell_size,
        100.0 * dem.coverage(),
        f64::from(lo) + base,
        f64::from(hi) + base
    ));
    let ortho = orthophoto(&dem, &dense.views, &dense.depths, options);
    let seen = ortho.rgba.iter().filter(|p| p[3] > 0).count();
    log(&format!(
        "orthophoto: {}x{} pixels, {:.0}% coloured",
        ortho.width,
        ortho.height,
        100.0 * seen as f64 / ortho.rgba.len().max(1) as f64
    ));
    Ok(Rasters { dem, ortho })
}

/// Positions (`x y z` per point) and colours (`r g b`) of `points`, as the
/// page draws them.
pub fn split_points(points: &[FusedPoint]) -> (Vec<f32>, Vec<u8>) {
    let positions = points.iter().flat_map(|p| p.position).collect();
    let colours = points.iter().flat_map(|p| p.color).collect();
    (positions, colours)
}
