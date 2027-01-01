// `rasterize_backward` for devices without subgroups (WebGPU in Safari, and
// in a browser generally: see `Renderer::ensure_backward`). Same inputs, same
// record layout, same gradients; only the per-tile sums are made differently.
//
// The subgroup kernel adds each splat's 256 per-pixel gradients up with
// subgroup operations and shared-memory CAS adds. Without subgroups those CAS
// adds would have up to 256 threads contending for one word, so here nothing
// in shared memory is atomic. The tile's list is walked back to front K splats
// at a time, in three phases with a barrier between them:
//   1. one thread per pixel: composite the K splats backwards, keeping for
//      each the colour weight a T and dL/dalpha (all the rest follows from
//      them, the pixel and the splat);
//   2. one thread per (splat, tile row): sum the row's 16 pixels;
//   3. one thread per (splat, component): sum the 16 rows and add the total
//      to the gaussian's record (one atomic add, `global_add`).
//
// K is 8 where the device has 32 KiB of workgroup memory and 4 in WebGPU's
// default 16 KiB (`shaders::rasterize_backward_portable` sets it).

@group(0) @binding(0) var<uniform> u: RasterUniforms;
@group(0) @binding(1) var<storage, read> projected_splats: array<f32>;
@group(0) @binding(2) var<storage, read> compact_sorted: array<u32>;
@group(0) @binding(3) var<storage, read> tile_offsets: array<u32>;
@group(0) @binding(5) var<storage, read> final_t: array<f32>;
@group(0) @binding(6) var<storage, read> last_idx: array<u32>;
@group(0) @binding(7) var<storage, read> d_image: array<f32>;
// f32 bits, accumulated with exchanges (`global_add`).
@group(0) @binding(8) var<storage, read_write> screen_grads: array<atomic<u32>>;

const TILE_W: u32 = 16u;
const K: u32 = 4u;
const NG: u32 = 10u;

var<workgroup> bsplat: array<f32, K * 9u>;
// Per (pixel, splat): colour weight a T, and dL/dalpha (0 for a clamped alpha).
var<workgroup> hits: array<vec2<f32>, 256u * K>;
var<workgroup> pix_g: array<f32, 768>;
// Per (splat, tile row, component).
var<workgroup> rows: array<f32, K * TILE_W * NG>;
var<workgroup> tile_last: atomic<u32>;
var<workgroup> tile_last_u: u32;

// Adds `v` without atomicCompareExchangeWeak: Safari 26 turns that built-in
// into Metal that does not compile ("field may not be qualified with an
// address space"), which takes the whole kernel with it. Instead a thread
// takes the sum out (leaving 0), and puts it back with its own share; what
// another thread put there in between comes out of the second exchange and is
// added in the next round. Nothing is lost, and the sum is only read after
// the dispatch.
fn global_add(i: u32, v: f32) {
    var pending = v;
    loop {
        let sum = bitcast<f32>(atomicExchange(&screen_grads[i], 0u)) + pending;
        let displaced = atomicExchange(&screen_grads[i], bitcast<u32>(sum));
        // +0 or -0: nobody was in between.
        if ((displaced & 0x7fffffffu) == 0u) {
            break;
        }
        pending = bitcast<f32>(displaced);
    }
}

@compute @workgroup_size(256)
fn rasterize_backward(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let tile = wid.x + wid.y * nwg.x;
    if (tile >= u.tile_bw * u.tile_bh) { return; }
    let origin_x = (tile % u.tile_bw) * TILE_W;
    let origin_y = (tile / u.tile_bw) * TILE_W;
    let px = origin_x + (tid % TILE_W);
    let py = origin_y + (tid / TILE_W);
    let sample_x = f32(px) + 0.5;
    let sample_y = f32(py) + 0.5;

    let start = tile_offsets[tile * 2u];
    let end = tile_offsets[tile * 2u + 1u];

    var t_cur = 1.0;
    var last = 0u;
    var g = vec3<f32>(0.0, 0.0, 0.0);
    var behind = vec3<f32>(u.bg_r, u.bg_g, u.bg_b);
    if (px < u.img_w && py < u.img_h) {
        let pix = py * u.img_w + px;
        t_cur = final_t[pix];
        last = last_idx[pix];
        g = vec3<f32>(d_image[pix * 3u], d_image[pix * 3u + 1u], d_image[pix * 3u + 2u]);
    }
    pix_g[tid * 3u] = g.x;
    pix_g[tid * 3u + 1u] = g.y;
    pix_g[tid * 3u + 2u] = g.z;
    // `tile_last` starts at 0 (workgroup memory is zeroed).
    atomicMax(&tile_last, last);
    workgroupBarrier();
    if (tid == 0u) {
        tile_last_u = atomicLoad(&tile_last);
    }
    // Empty tiles have start = u32::MAX, end = 0; their pixels have last = 0.
    let stop = min(workgroupUniformLoad(&tile_last_u), end);

    var bend = stop;
    loop {
        if (bend <= start || bend == 0u) { break; }
        var bstart = start;
        if (bend - start > K) {
            bstart = bend - K;
        }
        let cnt = bend - bstart;
        if (tid < cnt * 9u) {
            bsplat[tid] = projected_splats[compact_sorted[bstart + tid / 9u] * 9u + tid % 9u];
        }
        workgroupBarrier();

        // 1. Per pixel, back to front.
        var s = cnt;
        loop {
            if (s == 0u) { break; }
            s = s - 1u;
            var hit = vec2<f32>(0.0, 0.0);
            // `last` is 0 outside the image.
            if (bstart + s < last) {
                let b = s * 9u;
                let dx = sample_x - bsplat[b];
                let dy = sample_y - bsplat[b + 1u];
                // Same expressions as the forward, so the same splats pass.
                let sigma = 0.5 * (bsplat[b + 2u] * dx * dx + bsplat[b + 4u] * dy * dy) + bsplat[b + 3u] * dx * dy;
                if (sigma >= 0.0) {
                    let raw = bsplat[b + 5u] * exp(-sigma);
                    let a = min(0.99, raw);
                    if (a >= 1.0 / 255.0) {
                        let t_before = t_cur / (1.0 - a);
                        let col = max(
                            vec3<f32>(bsplat[b + 6u], bsplat[b + 7u], bsplat[b + 8u]),
                            vec3<f32>(0.0, 0.0, 0.0),
                        );
                        hit.x = a * t_before;
                        if (raw <= 0.99) {
                            hit.y = t_before * dot(col - behind, g);
                        }
                        behind = a * col + (1.0 - a) * behind;
                        t_cur = t_before;
                    }
                }
            }
            hits[s * 256u + tid] = hit;
        }
        workgroupBarrier();

        // 2. Per (splat, row).
        if (tid < cnt * TILE_W) {
            let sp = tid / TILE_W;
            let row = tid % TILE_W;
            let b = sp * 9u;
            let c00 = bsplat[b + 2u];
            let c01 = bsplat[b + 3u];
            let c11 = bsplat[b + 4u];
            let dy = f32(origin_y + row) + 0.5 - bsplat[b + 1u];
            var s_uv = vec2<f32>(0.0, 0.0);
            var s_abc = vec3<f32>(0.0, 0.0, 0.0);
            var s_o = 0.0;
            var s_col = vec3<f32>(0.0, 0.0, 0.0);
            var s_r = 0.0;
            for (var x = 0u; x < TILE_W; x = x + 1u) {
                let p = row * TILE_W + x;
                let hit = hits[sp * 256u + p];
                if (hit.x == 0.0) { continue; }
                s_col = s_col + hit.x * vec3<f32>(pix_g[p * 3u], pix_g[p * 3u + 1u], pix_g[p * 3u + 2u]);
                if (hit.y == 0.0) { continue; }
                let dx = f32(origin_x + x) + 0.5 - bsplat[b];
                let sigma = 0.5 * (c00 * dx * dx + c11 * dy * dy) + c01 * dx * dy;
                let e = exp(-sigma);
                let d_sigma = -hit.y * bsplat[b + 5u] * e;
                let g_uv = -d_sigma * vec2<f32>(c00 * dx + c01 * dy, c01 * dx + c11 * dy);
                s_uv = s_uv + g_uv;
                s_abc = s_abc + d_sigma * vec3<f32>(0.5 * dx * dx, dx * dy, 0.5 * dy * dy);
                s_o = s_o + hit.y * e;
                s_r = s_r + abs(g_uv.x) * f32(u.img_w) + abs(g_uv.y) * f32(u.img_h);
            }
            let o = tid * NG;
            rows[o] = s_uv.x;
            rows[o + 1u] = s_uv.y;
            rows[o + 2u] = s_abc.x;
            rows[o + 3u] = s_abc.y;
            rows[o + 4u] = s_abc.z;
            rows[o + 5u] = s_o;
            rows[o + 6u] = s_col.x;
            rows[o + 7u] = s_col.y;
            rows[o + 8u] = s_col.z;
            rows[o + 9u] = s_r;
        }
        workgroupBarrier();

        // 3. Per (splat, component). `rows` is next written two barriers on.
        if (tid < cnt * NG) {
            let sp = tid / NG;
            let c = tid % NG;
            var total = 0.0;
            for (var row = 0u; row < TILE_W; row = row + 1u) {
                total = total + rows[(sp * TILE_W + row) * NG + c];
            }
            if (total != 0.0) {
                global_add(compact_sorted[bstart + sp] * NG + c, total);
            }
        }
        bend = bstart;
    }
}
