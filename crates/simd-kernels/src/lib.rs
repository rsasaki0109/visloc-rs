//! Runtime-dispatched SIMD kernels that need `std::arch` intrinsics.
//!
//! `visloc-vision` forbids `unsafe` code, so the few kernels that only pay
//! off with instructions beyond the crate-wide AVX2 baseline live here, each
//! behind a run-time CPU check with a safe entry point. Every kernel gives
//! the bits of its scalar fallback (exact integer dot products; bilinear
//! lookups with the scalar code's IEEE operations in its order), so callers
//! get the same answer whichever path runs. `visloc-mvs` takes the bilinear
//! kernel for PatchMatch.
//!
//! The kernels are compiled only with the `avx512` feature, which needs
//! Rust >= 1.89 (the workspace MSRV is 1.88). Without it, [`vnni_available`]
//! and [`avx512f_available`] are `false` and every kernel declines.

#![deny(unsafe_op_in_unsafe_fn)]
// The `avx512` feature documents its own toolchain floor (1.89).
#![cfg_attr(feature = "avx512", allow(clippy::incompatible_msrv))]

/// Rows of train descriptors per packed block of [`pack_i16_pairs_x16`].
pub const BLOCK_ROWS: usize = 16;

/// Whether [`dots_x16`] can run on this CPU (AVX-512 BW + VNNI).
pub fn vnni_available() -> bool {
    #[cfg(all(feature = "avx512", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(all(feature = "avx512", target_arch = "x86_64")))]
    {
        false
    }
}

/// Packs `i16` rows (`dim` values each, `dim` even) into blocks of
/// [`BLOCK_ROWS`] rows with dimensions interleaved in pairs: row `r`,
/// dimension `2p + e` sits at `((r / 16 * pairs + p) * 16 + r % 16) * 2 + e`.
/// Rows past `rows.len() / dim` up to `padded_rows` are zero.
pub fn pack_i16_pairs_x16(rows: &[i16], dim: usize, padded_rows: usize) -> Vec<i16> {
    assert!(dim.is_multiple_of(2) && padded_rows.is_multiple_of(BLOCK_ROWS));
    let pairs = dim / 2;
    let mut out = vec![0i16; padded_rows * dim];
    for (r, row) in rows.chunks_exact(dim).enumerate() {
        let (block, lane) = (r / BLOCK_ROWS, r % BLOCK_ROWS);
        for p in 0..pairs {
            let at = ((block * pairs + p) * BLOCK_ROWS + lane) * 2;
            out[at] = row[2 * p];
            out[at + 1] = row[2 * p + 1];
        }
    }
    out
}

/// Dot products of four query rows with every row of a packed train matrix.
///
/// Each query row is given as `pairs` dimension pairs packed into `i32`
/// (dimension `2p` in the low half, `2p + 1` in the high half). `train` is
/// the output of [`pack_i16_pairs_x16`]. `out[i * n + t]` receives the dot
/// product of query row `i` and train row `t`, where `n = train.len() /
/// (2 * pairs)`. Products are summed in `i32` without saturation, exactly
/// like AVX2 `pmaddwd`; callers keep values small enough not to overflow.
///
/// Returns `false`, writing nothing, when [`vnni_available`] is false.
pub fn dots_x16(rows: [&[i32]; 4], train: &[i16], pairs: usize, out: &mut [i32]) -> bool {
    let block_len = pairs * BLOCK_ROWS * 2;
    assert!(pairs > 0 && train.len().is_multiple_of(block_len));
    let n = train.len() / (2 * pairs);
    assert!(rows.iter().all(|row| row.len() >= pairs) && out.len() >= 4 * n);
    #[cfg(all(feature = "avx512", target_arch = "x86_64"))]
    {
        if vnni_available() {
            // SAFETY: the CPU supports the enabled features (checked above),
            // and the asserts bound every slice access the kernel makes.
            unsafe { dots_x16_vnni(rows, train, pairs, n, out) };
            return true;
        }
    }
    let _ = (rows, out, n);
    false
}

#[cfg(all(feature = "avx512", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dots_x16_vnni(rows: [&[i32]; 4], train: &[i16], pairs: usize, n: usize, out: &mut [i32]) {
    use std::arch::x86_64::{
        __m512i, _mm512_dpwssd_epi32, _mm512_loadu_si512, _mm512_set1_epi32, _mm512_setzero_si512,
        _mm512_storeu_si512,
    };
    let block_len = pairs * BLOCK_ROWS * 2;
    let blocks = train.len() / block_len;
    // Four train blocks at a time: sixteen independent accumulators keep
    // the multiply-add units busy where four would wait on its latency.
    // Integer sums, so the grouping does not change any result.
    let mut block_index = 0;
    while block_index + GROUP <= blocks {
        let group = &train[block_index * block_len..(block_index + GROUP) * block_len];
        let mut acc: [[__m512i; GROUP]; 4] = [[_mm512_setzero_si512(); GROUP]; 4];
        for p in 0..pairs {
            // SAFETY: each block of `group` holds `pairs` runs of 32 i16
            // (64 bytes), so `g * block_len + p * 32` starts one in bounds.
            let t: [__m512i; GROUP] = std::array::from_fn(|g| unsafe {
                _mm512_loadu_si512(group.as_ptr().add(g * block_len + p * 32).cast())
            });
            for (row, acc) in rows.iter().zip(acc.iter_mut()) {
                let q = _mm512_set1_epi32(row[p]);
                for (acc, t) in acc.iter_mut().zip(t) {
                    *acc = _mm512_dpwssd_epi32(*acc, q, t);
                }
            }
        }
        for (i, acc) in acc.iter().enumerate() {
            for (g, acc) in acc.iter().enumerate() {
                let base = (block_index + g) * BLOCK_ROWS;
                let slot = &mut out[i * n + base..i * n + base + BLOCK_ROWS];
                // SAFETY: `slot` is 16 i32 (64 bytes) long.
                unsafe { _mm512_storeu_si512(slot.as_mut_ptr().cast(), *acc) };
            }
        }
        block_index += GROUP;
    }
    for (offset, block) in train[block_index * block_len..]
        .chunks_exact(block_len)
        .enumerate()
    {
        let mut acc: [__m512i; 4] = [_mm512_setzero_si512(); 4];
        for p in 0..pairs {
            // SAFETY: `block` holds `pairs` runs of 32 i16 (64 bytes).
            let t = unsafe { _mm512_loadu_si512(block.as_ptr().add(p * 32).cast()) };
            for (row, acc) in rows.iter().zip(acc.iter_mut()) {
                *acc = _mm512_dpwssd_epi32(*acc, _mm512_set1_epi32(row[p]), t);
            }
        }
        let base = (block_index + offset) * BLOCK_ROWS;
        for (i, acc) in acc.iter().enumerate() {
            let slot = &mut out[i * n + base..i * n + base + BLOCK_ROWS];
            // SAFETY: `slot` is 16 i32 (64 bytes) long.
            unsafe { _mm512_storeu_si512(slot.as_mut_ptr().cast(), *acc) };
        }
    }
}

/// Train blocks per pass of the VNNI kernel's main loop.
#[cfg(all(feature = "avx512", target_arch = "x86_64"))]
const GROUP: usize = 4;

/// Packs byte rows (`dim` values in `[0, 255]` each, `dim` a multiple of 4)
/// for [`dots_u8_x16`]: blocks of [`BLOCK_ROWS`] rows with dimensions
/// interleaved in quads, each value stored minus 128 as `i8`: row `r`,
/// dimension `4p + e` sits at `((r / 16 * quads + p) * 16 + r % 16) * 4 + e`.
/// Rows past `rows.len() / dim` up to `padded_rows` hold value 0 (stored as
/// −128).
pub fn pack_u8_quads_x16(rows: &[u8], dim: usize, padded_rows: usize) -> Vec<i8> {
    assert!(dim.is_multiple_of(4) && padded_rows.is_multiple_of(BLOCK_ROWS));
    let quads = dim / 4;
    let mut out = vec![i8::MIN; padded_rows * dim];
    for (r, row) in rows.chunks_exact(dim).enumerate() {
        let (block, lane) = (r / BLOCK_ROWS, r % BLOCK_ROWS);
        for p in 0..quads {
            let at = ((block * quads + p) * BLOCK_ROWS + lane) * 4;
            for e in 0..4 {
                out[at + e] = (i16::from(row[4 * p + e]) - 128) as i8;
            }
        }
    }
    out
}

/// [`dots_x16`] for byte values: dot products of four query rows with every
/// row of a train matrix packed by [`pack_u8_quads_x16`], with one AVX-512
/// VNNI `vpdpbusd` (64 byte products) where `vpdpwssd` does 32.
///
/// Each query row is `quads` dimension quads packed into `u32` (dimension
/// `4p` in the lowest byte). The train values are stored minus 128, so
/// `q · t = q · (t − 128) + 128 Σ q`; `query_sums[i]` is `Σ q` of query row
/// `i`, and the kernel starts its sums at `128 Σ q`. Exact: every product
/// and sum is an integer well inside `i32`.
///
/// Returns `false`, writing nothing, when [`vnni_available`] is false.
pub fn dots_u8_x16(
    rows: [&[u32]; 4],
    query_sums: [i32; 4],
    train: &[i8],
    quads: usize,
    out: &mut [i32],
) -> bool {
    let block_len = quads * BLOCK_ROWS * 4;
    assert!(quads > 0 && train.len().is_multiple_of(block_len));
    let n = train.len() / (4 * quads);
    assert!(rows.iter().all(|row| row.len() >= quads) && out.len() >= 4 * n);
    #[cfg(all(feature = "avx512", target_arch = "x86_64"))]
    {
        if vnni_available() {
            // SAFETY: the CPU supports the enabled features (checked above),
            // and the asserts bound every slice access the kernel makes.
            unsafe { dots_u8_x16_vnni(rows, query_sums, train, quads, n, out) };
            return true;
        }
    }
    let _ = (rows, query_sums, out, n);
    false
}

#[cfg(all(feature = "avx512", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dots_u8_x16_vnni(
    rows: [&[u32]; 4],
    query_sums: [i32; 4],
    train: &[i8],
    quads: usize,
    n: usize,
    out: &mut [i32],
) {
    use std::arch::x86_64::{
        __m512i, _mm512_dpbusd_epi32, _mm512_loadu_si512, _mm512_set1_epi32, _mm512_storeu_si512,
    };
    let block_len = quads * BLOCK_ROWS * 4;
    let blocks = train.len() / block_len;
    let start: [__m512i; 4] = std::array::from_fn(|i| _mm512_set1_epi32(128 * query_sums[i]));
    // Four train blocks at a time, as `dots_x16_vnni`; the rest one by one.
    let mut block_index = 0;
    while block_index < blocks {
        let group = (blocks - block_index).min(GROUP);
        let base_ptr = train[block_index * block_len..].as_ptr();
        let mut acc: [[__m512i; GROUP]; 4] = std::array::from_fn(|i| [start[i]; GROUP]);
        if group == GROUP {
            for p in 0..quads {
                // SAFETY: each of the GROUP blocks from `base_ptr` holds
                // `quads` runs of 64 bytes.
                let t: [__m512i; GROUP] = std::array::from_fn(|g| unsafe {
                    _mm512_loadu_si512(base_ptr.add(g * block_len + p * 64).cast())
                });
                for (row, acc) in rows.iter().zip(acc.iter_mut()) {
                    let q = _mm512_set1_epi32(row[p] as i32);
                    for (acc, t) in acc.iter_mut().zip(t) {
                        *acc = _mm512_dpbusd_epi32(*acc, q, t);
                    }
                }
            }
        } else {
            for p in 0..quads {
                // SAFETY: the one block at `base_ptr` holds `quads` runs of
                // 64 bytes.
                let t = unsafe { _mm512_loadu_si512(base_ptr.add(p * 64).cast()) };
                for (row, acc) in rows.iter().zip(acc.iter_mut()) {
                    acc[0] = _mm512_dpbusd_epi32(acc[0], _mm512_set1_epi32(row[p] as i32), t);
                }
            }
        }
        let used = if group == GROUP { GROUP } else { 1 };
        for (i, acc) in acc.iter().enumerate() {
            for (g, acc) in acc.iter().enumerate().take(used) {
                let base = (block_index + g) * BLOCK_ROWS;
                let slot = &mut out[i * n + base..i * n + base + BLOCK_ROWS];
                // SAFETY: `slot` is 16 i32 (64 bytes) long.
                unsafe { _mm512_storeu_si512(slot.as_mut_ptr().cast(), *acc) };
            }
        }
        block_index += used;
    }
}

/// Whether [`bilinear_x16`] can run on this CPU (AVX-512 F).
pub fn avx512f_available() -> bool {
    #[cfg(all(feature = "avx512", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(all(feature = "avx512", target_arch = "x86_64")))]
    {
        false
    }
}

/// Bilinear grey levels of a row-major `width × height` image at pixel
/// coordinates `(us[k], vs[k])` (pixel centres at `+0.5`, clamped to the
/// image), sixteen at a time with AVX-512 gathers, into `out[k]`.
///
/// Bit for bit the scalar
///
/// ```text
/// x = (u - 0.5).clamp(0, w - 1); y = (v - 0.5).clamp(0, h - 1)
/// (x0, y0) = (x as usize, y as usize); x1 = min(x0 + 1, w - 1); y1 = ...
/// (fx, fy) = (x - x0, y - y0)
/// top = g[y0][x0] * (1 - fx) + g[y0][x1] * fx; bottom = ... (row y1)
/// out = top * (1 - fy) + bottom * fy
/// ```
///
/// with the same IEEE operations in the same order (no fused multiply-add),
/// NaN coordinates included (they read pixel 0 and give NaN).
///
/// Returns `false`, writing nothing, when [`avx512f_available`] is false.
pub fn bilinear_x16(
    gray: &[f32],
    width: usize,
    height: usize,
    us: &[f32],
    vs: &[f32],
    out: &mut [f32],
) -> bool {
    assert!(width > 0 && height > 0 && gray.len() >= width * height);
    assert!(width * height <= i32::MAX as usize && width <= 1 << 24 && height <= 1 << 24);
    assert!(us.len() == vs.len() && out.len() >= us.len());
    #[cfg(all(feature = "avx512", target_arch = "x86_64"))]
    {
        if avx512f_available() {
            // SAFETY: the CPU supports AVX-512 F (checked above); the kernel
            // clamps every index into the image, which the asserts bound.
            unsafe { bilinear_x16_avx512(gray, width, height, us, vs, out) };
            return true;
        }
    }
    let _ = out;
    false
}

#[cfg(all(feature = "avx512", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn bilinear_x16_avx512(
    gray: &[f32],
    width: usize,
    height: usize,
    us: &[f32],
    vs: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        __m256i, __m512, __m512i, _mm512_add_epi32, _mm512_add_ps, _mm512_castpd_ps,
        _mm512_castsi512_si256, _mm512_cmpeq_epi32_mask, _mm512_cvtepi32_ps, _mm512_cvttps_epi32,
        _mm512_extracti64x4_epi64, _mm512_mask_i32gather_pd, _mm512_mask_i32gather_ps,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_max_epi32, _mm512_max_ps,
        _mm512_min_epi32, _mm512_min_ps, _mm512_mul_ps, _mm512_mullo_epi32, _mm512_permutex2var_ps,
        _mm512_set1_epi32, _mm512_set1_ps, _mm512_set_epi32, _mm512_setzero_pd, _mm512_setzero_ps,
        _mm512_setzero_si512, _mm512_sub_ps,
    };
    let one = _mm512_set1_ps(1.0);
    let half = _mm512_set1_ps(0.5);
    let zero = _mm512_setzero_ps();
    let zero_i = _mm512_setzero_si512();
    let one_i = _mm512_set1_epi32(1);
    let x_max = _mm512_set1_ps((width - 1) as f32);
    let y_max = _mm512_set1_ps((height - 1) as f32);
    let x_max_i = _mm512_set1_epi32((width - 1) as i32);
    let y_max_i = _mm512_set1_epi32((height - 1) as i32);
    let stride = _mm512_set1_epi32(width as i32);
    // The even and the odd floats of two vectors of eight pixel pairs.
    let even = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    let odd = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    let base = gray.as_ptr();
    // `c.clamp(0, max)` as Rust's f32::clamp: `vmaxps`/`vminps` return
    // their second operand when either is NaN or both are zeros, so `c`
    // goes second (NaN and -0.0 pass through as in the scalar code).
    let clamp = |c: __m512, max: __m512| _mm512_min_ps(max, _mm512_max_ps(zero, c));
    // `c as usize` for `c` in `[0, max]`, and 0 for NaN as in Rust.
    let floor = |c: __m512, max_i: __m512i| {
        _mm512_min_epi32(max_i, _mm512_max_epi32(zero_i, _mm512_cvttps_epi32(c)))
    };
    // Pixels `index` and `index + 1` of sixteen lanes, as two vectors
    // (left, right): one 64-bit load per lane, except in the lanes of
    // `edge`, whose `index` is the row's last pixel and which take it as
    // both (`x1 = x0` there).
    let pairs = |index: __m512i, edge: u16| -> (__m512, __m512) {
        let inner = !edge;
        let low: __m256i = _mm512_castsi512_si256(index);
        let high: __m256i = _mm512_extracti64x4_epi64::<1>(index);
        // SAFETY: an inner lane's `index` is not a row's last pixel, so
        // `index + 1` is inside the image; edge lanes load nothing here.
        let (a, b) = unsafe {
            (
                _mm512_castpd_ps(_mm512_mask_i32gather_pd::<4>(
                    _mm512_setzero_pd(),
                    inner as u8,
                    low,
                    base.cast(),
                )),
                _mm512_castpd_ps(_mm512_mask_i32gather_pd::<4>(
                    _mm512_setzero_pd(),
                    (inner >> 8) as u8,
                    high,
                    base.cast(),
                )),
            )
        };
        let mut left = _mm512_permutex2var_ps(a, even, b);
        let mut right = _mm512_permutex2var_ps(a, odd, b);
        if edge != 0 {
            // SAFETY: `index` is inside the image.
            let last = unsafe { _mm512_mask_i32gather_ps::<4>(zero, edge, index, base) };
            left = std::arch::x86_64::_mm512_mask_mov_ps(left, edge, last);
            right = std::arch::x86_64::_mm512_mask_mov_ps(right, edge, last);
        }
        (left, right)
    };
    let n = us.len();
    let mut k = 0;
    while k < n {
        let lanes = (n - k).min(16);
        let mask: u16 = if lanes == 16 {
            u16::MAX
        } else {
            (1u16 << lanes) - 1
        };
        // SAFETY: the masked loads and store touch lanes `k..k + lanes`
        // only, inside `us`, `vs` and `out`.
        let (u, v) = unsafe {
            (
                _mm512_maskz_loadu_ps(mask, us.as_ptr().add(k)),
                _mm512_maskz_loadu_ps(mask, vs.as_ptr().add(k)),
            )
        };
        let x = clamp(_mm512_sub_ps(u, half), x_max);
        let y = clamp(_mm512_sub_ps(v, half), y_max);
        let (x0, y0) = (floor(x, x_max_i), floor(y, y_max_i));
        let y1 = _mm512_min_epi32(_mm512_add_epi32(y0, one_i), y_max_i);
        let fx = _mm512_sub_ps(x, _mm512_cvtepi32_ps(x0));
        let fy = _mm512_sub_ps(y, _mm512_cvtepi32_ps(y0));
        let edge = _mm512_cmpeq_epi32_mask(x0, x_max_i);
        let (g00, g01) = pairs(_mm512_add_epi32(_mm512_mullo_epi32(y0, stride), x0), edge);
        let (g10, g11) = pairs(_mm512_add_epi32(_mm512_mullo_epi32(y1, stride), x0), edge);
        let (gx, gy) = (_mm512_sub_ps(one, fx), _mm512_sub_ps(one, fy));
        let top = _mm512_add_ps(_mm512_mul_ps(g00, gx), _mm512_mul_ps(g01, fx));
        let bottom = _mm512_add_ps(_mm512_mul_ps(g10, gx), _mm512_mul_ps(g11, fx));
        let value = _mm512_add_ps(_mm512_mul_ps(top, gy), _mm512_mul_ps(bottom, fy));
        // SAFETY: as the loads above.
        unsafe { _mm512_mask_storeu_ps(out.as_mut_ptr().add(k), mask, value) };
        k += lanes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_scalar_dot_products() {
        // 3, 7 and 8 blocks: below, across and at the four-block grouping.
        for n_train in [37usize, 100, 128] {
            check_dots(130, n_train);
        }
    }

    #[test]
    fn byte_kernel_matches_scalar_dot_products() {
        for n_train in [37usize, 100, 128] {
            let dim = 128usize;
            let quads = dim / 4;
            let value = |r: usize, k: usize, salt: usize| ((r * 131 + k * 17 + salt) % 256) as u8;
            let train: Vec<u8> = (0..n_train)
                .flat_map(|r| (0..dim).map(move |k| value(r, k, 7)))
                .collect();
            let padded = n_train.next_multiple_of(BLOCK_ROWS);
            let packed = pack_u8_quads_x16(&train, dim, padded);
            let query: Vec<Vec<u8>> = (0..4)
                .map(|r| (0..dim).map(|k| value(r, k, 3)).collect())
                .collect();
            let packed_query: Vec<Vec<u32>> = query
                .iter()
                .map(|row| {
                    (0..quads)
                        .map(|p| u32::from_le_bytes(row[4 * p..4 * p + 4].try_into().unwrap()))
                        .collect()
                })
                .collect();
            let sums: [i32; 4] =
                std::array::from_fn(|i| query[i].iter().map(|&v| i32::from(v)).sum());
            let rows = std::array::from_fn(|i| packed_query[i].as_slice());
            let mut out = vec![0i32; 4 * padded];
            if !dots_u8_x16(rows, sums, &packed, quads, &mut out) {
                assert!(!vnni_available());
                return;
            }
            for (i, q) in query.iter().enumerate() {
                for t in 0..padded {
                    let expected: i32 = if t < n_train {
                        (0..dim)
                            .map(|k| i32::from(q[k]) * i32::from(train[t * dim + k]))
                            .sum()
                    } else {
                        0
                    };
                    assert_eq!(out[i * padded + t], expected, "row {i}, train {t}");
                }
            }
        }
    }

    /// The scalar bilinear lookup `bilinear_x16` reproduces.
    fn bilinear_scalar(gray: &[f32], w: usize, h: usize, u: f32, v: f32) -> f32 {
        let x = (u - 0.5).clamp(0.0, (w - 1) as f32);
        let y = (v - 0.5).clamp(0.0, (h - 1) as f32);
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let top = gray[y0 * w + x0] * (1.0 - fx) + gray[y0 * w + x1] * fx;
        let bottom = gray[y1 * w + x0] * (1.0 - fx) + gray[y1 * w + x1] * fx;
        top * (1.0 - fy) + bottom * fy
    }

    #[test]
    fn bilinear_matches_the_scalar_lookup_bit_for_bit() {
        let (w, h) = (37usize, 23usize);
        let gray: Vec<f32> = (0..w * h)
            .map(|i| ((i * 7919) % 256) as f32 + 0.25 * (i % 4) as f32)
            .collect();
        let mut seed = 12345u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32
        };
        let mut us: Vec<f32> = (0..1000).map(|_| next() * (w as f32 + 4.0) - 2.0).collect();
        let mut vs: Vec<f32> = (0..1000).map(|_| next() * (h as f32 + 4.0) - 2.0).collect();
        // Edges, signed zeros, infinities and NaN.
        let special = [
            0.5,
            -0.0,
            0.0,
            0.4999,
            w as f32 - 0.5,
            w as f32 + 0.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1e30,
            -1e30,
            1.0e-40,
        ];
        for (i, &value) in special.iter().enumerate() {
            us.push(value);
            vs.push(special[(i * 5) % special.len()]);
            us.push(3.25);
            vs.push(value);
        }
        // Every tail length.
        for len in [us.len(), 1, 15, 16, 17, 33] {
            let mut out = vec![-7.0f32; len];
            if !bilinear_x16(&gray, w, h, &us[..len], &vs[..len], &mut out) {
                assert!(!avx512f_available());
                return;
            }
            for k in 0..len {
                let expected = bilinear_scalar(&gray, w, h, us[k], vs[k]);
                assert_eq!(
                    out[k].to_bits(),
                    expected.to_bits(),
                    "({}, {})",
                    us[k],
                    vs[k]
                );
            }
        }
    }

    fn check_dots(dim: usize, n_train: usize) {
        let pairs = dim / 2;
        let value = |r: usize, k: usize, salt: usize| ((r * 131 + k * 17 + salt) % 256) as i16;
        let train: Vec<i16> = (0..n_train)
            .flat_map(|r| (0..dim).map(move |k| value(r, k, 7)))
            .collect();
        let padded = n_train.next_multiple_of(BLOCK_ROWS);
        let packed = pack_i16_pairs_x16(&train, dim, padded);
        let query: Vec<Vec<i16>> = (0..4)
            .map(|r| (0..dim).map(|k| value(r, k, 3)).collect())
            .collect();
        let packed_query: Vec<Vec<i32>> = query
            .iter()
            .map(|row| {
                (0..pairs)
                    .map(|p| {
                        (row[2 * p] as u16 as u32 | (row[2 * p + 1] as u16 as u32) << 16) as i32
                    })
                    .collect()
            })
            .collect();
        let rows = std::array::from_fn(|i| packed_query[i].as_slice());
        let mut out = vec![0i32; 4 * padded];
        if !dots_x16(rows, &packed, pairs, &mut out) {
            assert!(!vnni_available());
            return;
        }
        for (i, q) in query.iter().enumerate() {
            for t in 0..padded {
                let expected: i32 = if t < n_train {
                    (0..dim)
                        .map(|k| q[k] as i32 * train[t * dim + k] as i32)
                        .sum()
                } else {
                    0
                };
                assert_eq!(out[i * padded + t], expected, "row {i}, train {t}");
            }
        }
    }
}
