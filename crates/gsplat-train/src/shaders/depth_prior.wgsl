// Depth prior on the geometry channels (as gsplat-cuda's depth_loss_kernel).
//
// With D_p = sum_i T_i a_i z_i the renderer's depth channel (out_geo.w) and
// P_p > 0 a prior depth (e.g. a LiDAR scan projected into the view; 0 where
// there is none), the loss is the relative L1
//   L = weight / npix * sum_{p : P_p > 0} |D_p - P_p| / P_p
// (near and far surfaces weigh alike), so dL/dD_p = coef sign(D_p - P_p) / P_p
// with coef = weight / npix. It is written into d_geo.w; with `accumulate` it
// is added to what the depth-normal loss wrote there, else d_geo is set to
// (0, 0, 0, dL/dD).
//
// With var_coef > 0 (LiDAR views; the geometry channels then hold
// (sum T a z^2, 0, 0, sum T a z)) it adds the depth's spread along the ray,
//   var_coef * sum_{p : P_p > 0, A_p > 0.5} (E2 - E1^2) / P_p^2,
// E1 = D_p / A_p, E2 = out_geo.x / A_p, A_p = 1 - final_t the opacity (held
// constant in the gradient), so each ray's depth comes from one surface.

struct PriorUniforms {
    npix: u32,
    // weight / npix
    coef: f32,
    accumulate: u32,
    var_coef: f32,
};

@group(0) @binding(0) var<uniform> pu: PriorUniforms;
@group(0) @binding(1) var<storage, read> out_geo: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prior: array<f32>;
@group(0) @binding(3) var<storage, read_write> d_geo: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> final_t: array<f32>;

@compute @workgroup_size(256)
fn depth_prior(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid3.x + gid3.y * nwg.x * 256u;
    if (i >= pu.npix) {
        return;
    }
    let p = prior[i];
    var g = 0.0;
    var gx = 0.0;
    if (p > 0.0) {
        let diff = out_geo[i].w - p;
        g = pu.coef * sign(diff) / p;
        let a = 1.0 - final_t[i];
        if (pu.var_coef > 0.0 && a > 0.5) {
            let c = pu.var_coef / (p * p * a);
            gx = c;
            g = g - 2.0 * c * out_geo[i].w / a;
        }
    }
    if (pu.accumulate != 0u) {
        d_geo[i].w = d_geo[i].w + g;
        d_geo[i].x = d_geo[i].x + gx;
    } else {
        d_geo[i] = vec4<f32>(gx, 0.0, 0.0, g);
    }
}
