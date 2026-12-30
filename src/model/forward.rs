use super::{
    activation::silu_simd8,
    constants::*,
    layers::{
        as_array_chunks, as_array_chunks_mut, dense_forward_simd8, embed_units_with_engram_simd,
        simd_level,
    },
    runtime::{Model, MonarchBlock, MonarchWeights},
};
use fearless_simd::{Simd, SimdBase, SimdFloat, dispatch, f32x8};

impl Model {
    /// Run the MSQ2 Winograd Monarch-Engram forward pass over `units` (length `1..=MAX_UNITS`).
    pub(crate) fn logits(&self, units: &[i32]) -> [f32; CLASSES] {
        let valid = units.len().min(MAX_UNITS);
        if valid == 0 {
            return [0.0; CLASSES];
        }
        let level = simd_level();
        dispatch!(level, simd => self.logits_simd(simd, &units[..valid]))
    }

    #[inline(always)]
    fn logits_simd<S: Simd>(&self, simd: S, units: &[i32]) -> [f32; CLASSES] {
        let len = units.len();

        // 1. Token K=3 embedding (1024×24) + Bigram K=2 Engram (1024×24) + SiLU -> [len, 48]
        let mut emb_buf = vec![0.0f32; len * IN_DIM];
        embed_units_with_engram_simd(simd, &self.embedding, &self.engram, units, &mut emb_buf);

        // 2. Winograd F(4, 3) Stem Conv1d(48 -> 128, k=3, pad=1) + SiLU + fused MaxPool(4) -> [l1, 128]
        let l1 = len.div_ceil(STEM_POOL);
        let mut buf_a = vec![0.0f32; l1 * D_MODEL];
        stem_winograd_f43_silu_maxpool4(
            simd,
            &emb_buf,
            len,
            &self.stem_winograd,
            &self.stem_bias,
            &mut buf_a,
        );

        // 3. Block 0 at length l1 -> MaxPool(2) -> [l2, 128]
        let mut scratch = vec![0.0f32; l1 * D_MODEL];
        run_monarch_block(simd, &self.blocks[0], &mut buf_a, &mut scratch, l1);

        let l2 = l1.div_ceil(BLOCK0_POOL);
        let mut buf_b = vec![0.0f32; l2 * D_MODEL];
        maxpool2(simd, &buf_a, l1, &mut buf_b);

        // 4. Blocks 1 and 2 at length l2
        run_monarch_block(
            simd,
            &self.blocks[1],
            &mut buf_b,
            &mut scratch[..l2 * D_MODEL],
            l2,
        );
        run_monarch_block(
            simd,
            &self.blocks[2],
            &mut buf_b,
            &mut scratch[..l2 * D_MODEL],
            l2,
        );

        // 5. Final RMSNorm + AttentivePool (Mean + Max + Attention-Weighted Mean -> 384)
        let pooled = norm_and_attentive_pool(
            simd,
            &mut buf_b,
            l2,
            &self.norm_out,
            &self.attn_weight,
            self.attn_bias,
        );

        // 6. Dense(384 -> 96) + SiLU -> Head(96 -> 48)
        let mut dense_out = [0.0f32; DENSE];
        dense_forward_simd8(
            simd,
            &pooled,
            &self.dense_weight,
            &self.dense_bias,
            &mut dense_out,
        );
        for chunk in as_array_chunks_mut::<8>(&mut dense_out) {
            let v = f32x8::from_slice(simd, chunk);
            silu_simd8(simd, v).store_slice(chunk);
        }

        let mut logits = [0.0f32; CLASSES];
        dense_forward_simd8(
            simd,
            &dense_out,
            &self.head_weight,
            &self.head_bias,
            &mut logits,
        );
        logits
    }
}

/// 1D Winograd F(4, 3) Conv1d(48 -> 128, k=3, pad=1) + SiLU + fused MaxPool(4).
/// Each 4-output Winograd tile corresponds 1:1 to a single MaxPool(4) output row, so
/// the unpooled `[len, 128]` tensor is never materialized in memory.
#[inline(always)]
fn stem_winograd_f43_silu_maxpool4<S: Simd>(
    simd: S,
    input: &[f32],
    len: usize,
    u_weight: &[f32],
    bias: &[f32; D_MODEL],
    out: &mut [f32],
) {
    let in_rows = as_array_chunks::<IN_DIM>(input);
    let out_rows = as_array_chunks_mut::<D_MODEL>(out);
    let zero_row = [0.0f32; IN_DIM];
    let plane_stride = IN_DIM * D_MODEL;

    let mut v = [[0.0f32; IN_DIM]; 6];
    let mut m = [[0.0f32; D_MODEL]; 6];
    let c2 = f32x8::splat(simd, 2.0);
    let c4 = f32x8::splat(simd, 4.0);
    let c5 = f32x8::splat(simd, 5.0);
    let c8 = f32x8::splat(simd, 8.0);

    for (tile_idx, dst_row) in out_rows.iter_mut().enumerate() {
        let t0 = tile_idx * STEM_POOL;
        let rem = (len - t0).min(STEM_POOL);

        // Fetch 6 input rows d0..d5 corresponding to positions (t0 - 1 .. t0 + 4) with zero padding.
        let get = |pos: isize| -> &[f32; IN_DIM] {
            if pos >= 0 && (pos as usize) < len {
                &in_rows[pos as usize]
            } else {
                &zero_row
            }
        };
        let t0i = t0 as isize;
        let d0 = get(t0i - 1);
        let d1 = get(t0i);
        let d2 = get(t0i + 1);
        let d3 = get(t0i + 2);
        let d4 = get(t0i + 3);
        let d5 = get(t0i + 4);

        // Input transform: v = B^T d (6 chunks of 8 = 48 channels).
        for ch in 0..(IN_DIM / 8) {
            let off = ch * 8;
            let vd0 = f32x8::from_slice(simd, &d0[off..off + 8]);
            let vd1 = f32x8::from_slice(simd, &d1[off..off + 8]);
            let vd2 = f32x8::from_slice(simd, &d2[off..off + 8]);
            let vd3 = f32x8::from_slice(simd, &d3[off..off + 8]);
            let vd4 = f32x8::from_slice(simd, &d4[off..off + 8]);
            let vd5 = f32x8::from_slice(simd, &d5[off..off + 8]);

            let four_d1 = c4 * vd1;
            let four_d2 = c4 * vd2;
            let two_d1 = c2 * vd1;
            let two_d3 = c2 * vd3;
            let d4_m_d2 = vd4 - vd2;

            (c4 * vd0 - c5 * vd2 + vd4).store_slice(&mut v[0][off..off + 8]);
            (vd4 - four_d2 - four_d1 + vd3).store_slice(&mut v[1][off..off + 8]);
            (vd4 - four_d2 + four_d1 - vd3).store_slice(&mut v[2][off..off + 8]);
            (d4_m_d2 - two_d1 + two_d3).store_slice(&mut v[3][off..off + 8]);
            (d4_m_d2 + two_d1 - two_d3).store_slice(&mut v[4][off..off + 8]);
            (four_d1 - c5 * vd3 + vd5).store_slice(&mut v[5][off..off + 8]);
        }

        // 6 element-wise channel matrix-vector products: m[p] = v[p] @ U[p].
        for p in 0..6 {
            let mut acc = [f32x8::splat(simd, 0.0); D_MODEL / 8];
            let u_plane = &u_weight[p * plane_stride..(p + 1) * plane_stride];
            for (c, &vc) in v[p].iter().enumerate() {
                if vc == 0.0 {
                    continue;
                }
                let vx = f32x8::splat(simd, vc);
                let w_row = &u_plane[c * D_MODEL..(c + 1) * D_MODEL];
                for (a, wc) in acc.iter_mut().zip(as_array_chunks::<8>(w_row)) {
                    *a = f32x8::from_slice(simd, wc).mul_add(vx, *a);
                }
            }
            for (mc, a) in as_array_chunks_mut::<8>(&mut m[p])
                .iter_mut()
                .zip(acc.iter())
            {
                a.store_slice(mc);
            }
        }

        // Output transform A^T m + bias + SiLU + fused MaxPool(4) across valid outputs 0..rem.
        for ch in 0..(D_MODEL / 8) {
            let off = ch * 8;
            let b = f32x8::from_slice(simd, &bias[off..off + 8]);
            let m0 = f32x8::from_slice(simd, &m[0][off..off + 8]);
            let m1 = f32x8::from_slice(simd, &m[1][off..off + 8]);
            let m2 = f32x8::from_slice(simd, &m[2][off..off + 8]);
            let m3 = f32x8::from_slice(simd, &m[3][off..off + 8]);
            let m4 = f32x8::from_slice(simd, &m[4][off..off + 8]);
            let m5 = f32x8::from_slice(simd, &m[5][off..off + 8]);

            let s12 = m1 + m2;
            let d12 = m1 - m2;
            let s34 = m3 + m4;
            let d34 = m3 - m4;

            let y0 = silu_simd8(simd, m0 + s12 + s34 + b);
            let mut best = y0;
            if rem > 1 {
                let y1 = silu_simd8(simd, d12 + c2 * d34 + b);
                best = best.max(y1);
            }
            if rem > 2 {
                let y2 = silu_simd8(simd, s12 + c4 * s34 + b);
                best = best.max(y2);
            }
            if rem > 3 {
                let y3 = silu_simd8(simd, d12 + c8 * d34 + m5 + b);
                best = best.max(y3);
            }
            best.store_slice(&mut dst_row[off..off + 8]);
        }
    }
}

/// Stride-2 MaxPool over `[len, 128]` -> `[ceil(len/2), 128]`.
#[inline(always)]
fn maxpool2<S: Simd>(simd: S, input: &[f32], len: usize, out: &mut [f32]) {
    let in_rows = as_array_chunks::<D_MODEL>(input);
    let out_rows = as_array_chunks_mut::<D_MODEL>(out);
    for (g, dst) in out_rows.iter_mut().enumerate() {
        let t0 = g * 2;
        let t1 = t0 + 1;
        if t1 < len {
            let r0 = &in_rows[t0];
            let r1 = &in_rows[t1];
            for ((dc, c0), c1) in as_array_chunks_mut::<8>(dst)
                .iter_mut()
                .zip(as_array_chunks::<8>(r0))
                .zip(as_array_chunks::<8>(r1))
            {
                let v0 = f32x8::from_slice(simd, c0);
                let v1 = f32x8::from_slice(simd, c1);
                v0.max(v1).store_slice(dc);
            }
        } else {
            dst.copy_from_slice(&in_rows[t0]);
        }
    }
}

/// RMSNorm one 128-dim vector using `f32x8`.
#[inline(always)]
fn rms_norm_128<S: Simd>(
    simd: S,
    x: &[f32; D_MODEL],
    weight: &[f32; D_MODEL],
    dst: &mut [f32; D_MODEL],
) {
    let mut sum_sq = f32x8::splat(simd, 0.0);
    for c in as_array_chunks::<8>(x) {
        let v = f32x8::from_slice(simd, c);
        sum_sq = v.mul_add(v, sum_sq);
    }
    let mut tmp = [0.0f32; 8];
    sum_sq.store_slice(&mut tmp);
    let mean_sq = (tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7])
        * (1.0 / D_MODEL as f32);
    let inv_rms = f32x8::splat(simd, (mean_sq + RMS_EPS).sqrt().recip());

    for ((dc, xc), wc) in as_array_chunks_mut::<8>(dst)
        .iter_mut()
        .zip(as_array_chunks::<8>(x))
        .zip(as_array_chunks::<8>(weight))
    {
        let vx = f32x8::from_slice(simd, xc);
        let vw = f32x8::from_slice(simd, wc);
        (vx * inv_rms * vw).store_slice(dc);
    }
}

/// Monarch-2b matrix multiply (`D = 16 * 8 = 128`): `z = P^T @ B2 @ P @ B1(x)`.
#[inline(always)]
fn monarch_128<S: Simd>(simd: S, x: &[f32; D_MODEL], w: &MonarchWeights, out: &mut [f32; D_MODEL]) {
    let mut ym = [0.0f32; D_MODEL];
    for blk in 0..MONARCH_N {
        let x_blk = &x[blk * MONARCH_M..(blk + 1) * MONARCH_M];
        let w_base = blk * MONARCH_M * MONARCH_M;
        let mut a = f32x8::splat(simd, 0.0);
        for (i, &xv) in x_blk.iter().enumerate() {
            let vx = f32x8::splat(simd, xv);
            let w_row = &w.b1[w_base + i * MONARCH_M..w_base + (i + 1) * MONARCH_M];
            a = f32x8::from_slice(simd, w_row).mul_add(vx, a);
        }
        let mut y_blk = [0.0f32; MONARCH_M];
        a.store_slice(&mut y_blk);
        for m in 0..MONARCH_M {
            ym[m * MONARCH_N + blk] = y_blk[m];
        }
    }

    for blk in 0..MONARCH_M {
        let y_blk = &ym[blk * MONARCH_N..(blk + 1) * MONARCH_N];
        let w_base = blk * MONARCH_N * MONARCH_N;
        let mut a0 = f32x8::splat(simd, 0.0);
        let mut a1 = f32x8::splat(simd, 0.0);
        for (i, &yv) in y_blk.iter().enumerate() {
            let vy = f32x8::splat(simd, yv);
            let w_row = &w.b2[w_base + i * MONARCH_N..w_base + (i + 1) * MONARCH_N];
            a0 = f32x8::from_slice(simd, &w_row[0..8]).mul_add(vy, a0);
            a1 = f32x8::from_slice(simd, &w_row[8..16]).mul_add(vy, a1);
        }
        let mut z_blk = [0.0f32; MONARCH_N];
        a0.store_slice(&mut z_blk[0..8]);
        a1.store_slice(&mut z_blk[8..16]);
        for n in 0..MONARCH_N {
            out[n * MONARCH_M + blk] = z_blk[n];
        }
    }
}

/// One residual MonarchDW block in place on `x` (`[len, 128]`), using `norm_buf` as scratch.
#[inline(always)]
fn run_monarch_block<S: Simd>(
    simd: S,
    blk: &MonarchBlock,
    x: &mut [f32],
    norm_buf: &mut [f32],
    len: usize,
) {
    {
        let x_rows = as_array_chunks::<D_MODEL>(x);
        let n_rows = as_array_chunks_mut::<D_MODEL>(norm_buf);
        for t in 0..len {
            rms_norm_128(simd, &x_rows[t], &blk.norm1, &mut n_rows[t]);
        }
    }

    let n_rows = as_array_chunks::<D_MODEL>(norm_buf);
    let x_rows = as_array_chunks_mut::<D_MODEL>(x);
    let pad = ((DW_KERNEL / 2) * blk.dilation) as isize;
    let dil = blk.dilation as isize;

    for (t, xr) in x_rows.iter_mut().enumerate().take(len) {
        let mut acc = [f32x8::splat(simd, 0.0); D_MODEL / 8];
        for (a, b) in acc.iter_mut().zip(as_array_chunks::<8>(&blk.dw_bias)) {
            *a = f32x8::from_slice(simd, b);
        }
        for k in 0..DW_KERNEL {
            let src = t as isize + (k as isize) * dil - pad;
            if src < 0 || src >= len as isize {
                continue;
            }
            let nr = &n_rows[src as usize];
            let wr = &blk.dw_weight[k * D_MODEL..(k + 1) * D_MODEL];
            for ((a, nc), wc) in acc
                .iter_mut()
                .zip(as_array_chunks::<8>(nr))
                .zip(as_array_chunks::<8>(wr))
            {
                *a = f32x8::from_slice(simd, wc).mul_add(f32x8::from_slice(simd, nc), *a);
            }
        }
        for (xc, a) in as_array_chunks_mut::<8>(xr).iter_mut().zip(acc.iter()) {
            let vx = f32x8::from_slice(simd, xc);
            (vx + *a).store_slice(xc);
        }
    }

    let mut h = [0.0f32; D_MODEL];
    let mut gate = [0.0f32; D_MODEL];
    let mut up = [0.0f32; D_MODEL];
    let mut mid = [0.0f32; D_MODEL];
    let mut down = [0.0f32; D_MODEL];

    for xr in x_rows.iter_mut() {
        rms_norm_128(simd, xr, &blk.norm2, &mut h);
        monarch_128(simd, &h, &blk.w_gate, &mut gate);
        monarch_128(simd, &h, &blk.w_up, &mut up);
        for ((mc, gc), uc) in as_array_chunks_mut::<8>(&mut mid)
            .iter_mut()
            .zip(as_array_chunks::<8>(&gate))
            .zip(as_array_chunks::<8>(&up))
        {
            let vg = silu_simd8(simd, f32x8::from_slice(simd, gc));
            let vu = f32x8::from_slice(simd, uc);
            (vg * vu).store_slice(mc);
        }
        monarch_128(simd, &mid, &blk.w_down, &mut down);
        for (xc, dc) in as_array_chunks_mut::<8>(xr)
            .iter_mut()
            .zip(as_array_chunks::<8>(&down))
        {
            let vx = f32x8::from_slice(simd, xc);
            let vd = f32x8::from_slice(simd, dc);
            (vx + vd).store_slice(xc);
        }
    }
}

/// Final RMSNorm + AttentivePool: `[Mean(128) | Max(128) | AttentiveMean(128)]`.
#[inline(always)]
fn norm_and_attentive_pool<S: Simd>(
    simd: S,
    x: &mut [f32],
    len: usize,
    norm_w: &[f32; D_MODEL],
    attn_w: &[f32; D_MODEL],
    attn_b: f32,
) -> [f32; POOLED] {
    let rows = as_array_chunks_mut::<D_MODEL>(x);
    let mut mean_acc = [f32x8::splat(simd, 0.0); D_MODEL / 8];
    let mut max_acc = [f32x8::splat(simd, f32::NEG_INFINITY); D_MODEL / 8];
    let mut scores = [0.0f32; MAX_UNITS / (STEM_POOL * BLOCK0_POOL)];
    let mut max_score = f32::NEG_INFINITY;
    let mut normed = [0.0f32; D_MODEL];

    for (t, row) in rows.iter_mut().enumerate() {
        rms_norm_128(simd, row, norm_w, &mut normed);
        *row = normed;

        let mut dot = f32x8::splat(simd, 0.0);
        for (((ma, mx), nc), ac) in mean_acc
            .iter_mut()
            .zip(max_acc.iter_mut())
            .zip(as_array_chunks::<8>(&normed))
            .zip(as_array_chunks::<8>(attn_w))
        {
            let vn = f32x8::from_slice(simd, nc);
            let va = f32x8::from_slice(simd, ac);
            *ma += vn;
            *mx = mx.max(vn);
            dot = vn.mul_add(va, dot);
        }
        let mut tmp = [0.0f32; 8];
        dot.store_slice(&mut tmp);
        let s = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7] + attn_b;
        scores[t] = s;
        if s > max_score {
            max_score = s;
        }
    }

    let mut sum_exp = 0.0f32;
    for s in &mut scores[..len] {
        *s = (*s - max_score).exp();
        sum_exp += *s;
    }
    let inv_sum_exp = sum_exp.recip();

    let mut attn_acc = [f32x8::splat(simd, 0.0); D_MODEL / 8];
    for (t, row) in rows.iter().enumerate() {
        let w = f32x8::splat(simd, scores[t] * inv_sum_exp);
        for (aa, nc) in attn_acc.iter_mut().zip(as_array_chunks::<8>(row)) {
            *aa = f32x8::from_slice(simd, nc).mul_add(w, *aa);
        }
    }

    let inv_len = f32x8::splat(simd, (len as f32).recip());
    let mut pooled = [0.0f32; POOLED];
    for (i, ma) in mean_acc.iter().enumerate() {
        (*ma * inv_len).store_slice(&mut pooled[i * 8..(i + 1) * 8]);
    }
    for (i, mx) in max_acc.iter().enumerate() {
        mx.store_slice(&mut pooled[D_MODEL + i * 8..D_MODEL + (i + 1) * 8]);
    }
    for (i, aa) in attn_acc.iter().enumerate() {
        aa.store_slice(&mut pooled[2 * D_MODEL + i * 8..2 * D_MODEL + (i + 1) * 8]);
    }
    pooled
}
