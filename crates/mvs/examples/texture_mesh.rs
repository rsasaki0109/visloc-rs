//! Textures a mesh (`mvs --mesh`'s `mesh.ply`, or any triangle PLY in the
//! sparse model's frame) from the model's images and writes a Wavefront
//! OBJ with an MTL file and PNG atlases.
//!
//! ```text
//! cargo run --release -p visloc-mvs --example texture_mesh -- \
//!     --sparse <dir with cameras.txt/images.txt/points3D.txt> \
//!     --images <undistorted image dir> --mesh <mesh.ply> --out <dir> \
//!     [--max-image-size 3200] [--smoothing 1] [--texture-scale 1] \
//!     [--max-angle 75] [--atlas-size 8192] [--visibility-scale 1] [--min-visible 0.5] [--no-color-correction] [--seam-rings 20] [--blend-rings 4] [--offset X,Y,Z] [--name textured]
//! ```
//!
//! Each triangle takes the view that sees it largest (with a depth-buffer
//! occlusion test), smoothed so neighbours share views; edge-connected
//! triangles with one view are copied into atlas pages as charts. See
//! [`visloc_mvs::texture`]. `--offset` is added to the written vertices.

use std::path::PathBuf;
use std::time::Instant;

use visloc_mvs::texture::{read_mesh_ply, texture_mesh, TextureOptions};
use visloc_mvs::{read_text_model, Workspace, WorkspaceOptions};

const USAGE: &str = "\
usage: texture_mesh --sparse <dir> --images <dir> --mesh <mesh.ply> --out <dir> \
[--max-image-size 3200] [--smoothing 1] [--texture-scale 1] [--max-angle 75] \
[--atlas-size 8192] [--visibility-scale 1] [--min-visible 0.5] [--no-color-correction] [--seam-rings 20] [--blend-rings 4] [--offset X,Y,Z] [--name textured]";

fn main() {
    let mut sparse = None;
    let mut images = None;
    let mut mesh_path = None;
    let mut out = None;
    let mut name = "textured".to_owned();
    let mut offset = [0.0; 3];
    let mut ws_options = WorkspaceOptions::default();
    let mut options = TextureOptions::default();
    let mut args = std::env::args().skip(1);
    let next = |args: &mut dyn Iterator<Item = String>, flag: &str| {
        args.next()
            .unwrap_or_else(|| panic!("{flag} needs a value\n{USAGE}"))
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--sparse" => sparse = Some(PathBuf::from(next(&mut args, &a))),
            "--images" => images = Some(PathBuf::from(next(&mut args, &a))),
            "--mesh" => mesh_path = Some(PathBuf::from(next(&mut args, &a))),
            "--out" => out = Some(PathBuf::from(next(&mut args, &a))),
            "--name" => name = next(&mut args, &a),
            "--max-image-size" => {
                ws_options.max_image_size =
                    Some(next(&mut args, &a).parse().expect("--max-image-size"))
            }
            "--smoothing" => options.smoothing = next(&mut args, &a).parse().expect("--smoothing"),
            "--texture-scale" => {
                options.texture_scale = next(&mut args, &a).parse().expect("--texture-scale")
            }
            "--max-angle" => {
                options.max_angle_deg = next(&mut args, &a).parse().expect("--max-angle")
            }
            "--no-color-correction" => options.color_correction = false,
            "--visibility-scale" => {
                options.visibility_scale = next(&mut args, &a).parse().expect("--visibility-scale")
            }
            "--min-visible" => {
                options.min_visible_fraction = next(&mut args, &a).parse().expect("--min-visible")
            }
            "--blend-rings" => {
                options.blend_rings = next(&mut args, &a).parse().expect("--blend-rings")
            }
            "--seam-rings" => {
                options.seam_rings = next(&mut args, &a).parse().expect("--seam-rings")
            }
            "--atlas-size" => {
                options.max_atlas_size = next(&mut args, &a).parse().expect("--atlas-size")
            }
            "--offset" => {
                let v: Vec<f64> = next(&mut args, &a)
                    .split(',')
                    .map(|s| s.parse().expect("--offset X,Y,Z"))
                    .collect();
                assert_eq!(v.len(), 3, "--offset X,Y,Z");
                offset = [v[0], v[1], v[2]];
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            other => panic!("unknown argument {other}\n{USAGE}"),
        }
    }
    let (Some(sparse), Some(images), Some(mesh_path), Some(out)) = (sparse, images, mesh_path, out)
    else {
        panic!("{USAGE}");
    };

    let started = Instant::now();
    let model = read_text_model(&sparse).expect("reading the sparse model");
    let ws = Workspace::load(&model, &images, &ws_options).expect("loading the workspace");
    let mesh = read_mesh_ply(&mesh_path).expect("reading the mesh");
    eprintln!(
        "{} views, {} vertices, {} triangles loaded in {:.1} s",
        ws.views.len(),
        mesh.vertices.len(),
        mesh.triangles.len(),
        started.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let (textured, stats) = texture_mesh(&ws, &mesh, &options);
    eprintln!(
        "textured in {:.1} s: {} charts, {} of {} triangles unseen, {} relabelled, \
         seams {} -> {}, {} page(s) {}x{}, {:.0}% filled; vignetting at corners x{:.2}, gain spread x{:.2}; seam difference {:.1} grey levels",
        t.elapsed().as_secs_f64(),
        stats.charts,
        stats.unseen,
        stats.triangles,
        stats.relabelled,
        stats.seams_before,
        stats.seams_after,
        stats.pages,
        textured.pages[0].width(),
        textured.pages[0].height(),
        100.0 * stats.fill,
        stats.corner_vignetting,
        stats.gain_spread,
        stats.seam_difference
    );
    textured
        .write_obj(&out, &name, offset)
        .expect("writing the OBJ");
    eprintln!(
        "wrote {} in {:.1} s total",
        out.join(format!("{name}.obj")).display(),
        started.elapsed().as_secs_f64()
    );
}
