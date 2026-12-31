use super::{
    activation::silu_simd8,
    constants::*,
    layers::{
        as_array_chunks, as_array_chunks_mut, dense_forward_simd8, embed_one_unit_simd, simd_level,
    },
    runtime::{Model, MonarchBlock, MonarchWeights},
};
use fearless_simd::{Simd, SimdBase, SimdFloat, dispatch, f32x4, f32x8};
use std::cell::RefCell;

const WINO_BATCH: usize = 8;
const MON_BATCH: usize = 8;

struct MonarchScratch {
    h_batch: [[f32; D_MODEL]; MON_BATCH],
    gate_batch: [[f32; D_MODEL]; MON_BATCH],
    up_batch: [[f32; D_MODEL]; MON_BATCH],
    ym4: [[f32; D_MODEL]; 4],
}

struct ForwardScratch {
    buf: Vec<f32>,
    norm: Vec<f32>,
    v_batch: [[[f32; IN_DIM]; WINO_BATCH]; 6],
    m_batch: [[[f32; D_MODEL]; 6]; WINO_BATCH],
    mon: MonarchScratch,
}

impl ForwardScratch {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            norm: Vec::new(),
            v_batch: [[[0.0; IN_DIM]; WINO_BATCH]; 6],
            m_batch: [[[0.0; D_MODEL]; 6]; WINO_BATCH],
            mon: MonarchScratch {
                h_batch: [[0.0; D_MODEL]; MON_BATCH],
                gate_batch: [[0.0; D_MODEL]; MON_BATCH],
                up_batch: [[0.0; D_MODEL]; MON_BATCH],
                ym4: [[0.0; D_MODEL]; 4],
            },
        }
    }

    #[inline]
    fn ensure(&mut self, elems: usize) {
        if self.buf.len() < elems {
            self.buf.resize(elems, 0.0);
        }
        if self.norm.len() < elems {
            self.norm.resize(elems, 0.0);
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<ForwardScratch> = RefCell::new(ForwardScratch::new());
}

impl Model {
    /// Run the MSQ2 Winograd Monarch-Engram forward pass over `units` (length `1..=MAX_UNITS`).
    pub(crate) fn logits(&self, units: &[i32]) -> [f32; CLASSES] {
        let valid = units.len().min(MAX_UNITS);
        if valid == 0 {
            return [0.0; CLASSES];
        }
        let level = simd_level();
        SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            dispatch!(level, simd => self.logits_simd(simd, &units[..valid], &mut scratch))
        })
    }

    #[inline(always)]
    fn logits_simd<S: Simd>(
        &self,
        simd: S,
        units: &[i32],
        scratch: &mut ForwardScratch,
    ) -> [f32; CLASSES] {
        let len = units.len();
        let l1 = len.div_ceil(STEM_POOL);
        let elems1 = l1 * D_MODEL;
        scratch.ensure(elems1);

        let buf_a = &mut scratch.buf[..elems1];
        let norm_buf = &mut scratch.norm[..elems1];

        // 1+2. Fused K=3 Token + K=2 Bigram Engram + Winograd F(4,3) Stem + SiLU + MaxPool(4)
        //      (streams 6-row embedding ring buffer in L1 cache; 4×24 GEMM micro-kernel).
        fused_embed_winograd_f43_silu_maxpool4(
            simd,
            self,
            units,
            &mut scratch.v_batch,
            &mut scratch.m_batch,
            buf_a,
        );

        // 3. Block 0 at length l1 -> in-place MaxPool(2) -> [l2, 96]
        run_monarch_block(simd, &self.blocks[0], buf_a, norm_buf, l1, &mut scratch.mon);

        let l2 = l1.div_ceil(BLOCK0_POOL);
        maxpool2_in_place(simd, buf_a, l1);
        let buf_b = &mut buf_a[..l2 * D_MODEL];

        // 4. Remaining blocks at length l2
        for blk in &self.blocks[1..] {
            run_monarch_block(
                simd,
                blk,
                buf_b,
                &mut norm_buf[..l2 * D_MODEL],
                l2,
                &mut scratch.mon,
            );
        }

        // 5. Final RMSNorm + AttentivePool (Mean + Max + Attention-Weighted Mean -> 288)
        let pooled = norm_and_attentive_pool(
            simd,
            buf_b,
            l2,
            &self.norm_out,
            &self.attn_weight,
            self.attn_bias,
        );

        // 6. Dense(288 -> 56) + SiLU -> Head(56 -> 48)
        let mut dense_out = [0.0f32; DENSE];
        dense_forward_simd8::<DENSE, { DENSE / 8 }, S>(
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
        dense_forward_simd8::<CLASSES, { CLASSES / 8 }, S>(
            simd,
            &dense_out,
            &self.head_weight,
            &self.head_bias,
            &mut logits,
        );
        logits
    }
}

/// Winograd F(4, 3) input transform `v = B^T d` for one tile (`6 × 32 -> 6 × 32`).
#[inline(always)]
fn winograd_input_transform<S: Simd>(
    simd: S,
    ring: &[[f32; IN_DIM]; 6],
    v_batch: &mut [[[f32; IN_DIM]; WINO_BATCH]; 6],
    b: usize,
) {
    let [v0, v1, v2, v3, v4, v5] = v_batch;
    let c2 = f32x8::splat(simd, 2.0);
    let c4 = f32x8::splat(simd, 4.0);
    let c5 = f32x8::splat(simd, 5.0);
    for ch in 0..(IN_DIM / 8) {
        let off = ch * 8;
        let vd0 = f32x8::from_slice(simd, &ring[0][off..off + 8]);
        let vd1 = f32x8::from_slice(simd, &ring[1][off..off + 8]);
        let vd2 = f32x8::from_slice(simd, &ring[2][off..off + 8]);
        let vd3 = f32x8::from_slice(simd, &ring[3][off..off + 8]);
        let vd4 = f32x8::from_slice(simd, &ring[4][off..off + 8]);
        let vd5 = f32x8::from_slice(simd, &ring[5][off..off + 8]);

        let four_d1 = c4 * vd1;
        let four_d2 = c4 * vd2;
        let two_d1 = c2 * vd1;
        let two_d3 = c2 * vd3;
        let d4_m_d2 = vd4 - vd2;

        (c4 * vd0 - c5 * vd2 + vd4).store_slice(&mut v0[b][off..off + 8]);
        (vd4 - four_d2 - four_d1 + vd3).store_slice(&mut v1[b][off..off + 8]);
        (vd4 - four_d2 + four_d1 - vd3).store_slice(&mut v2[b][off..off + 8]);
        (d4_m_d2 - two_d1 + two_d3).store_slice(&mut v3[b][off..off + 8]);
        (d4_m_d2 + two_d1 - two_d3).store_slice(&mut v4[b][off..off + 8]);
        (four_d1 - c5 * vd3 + vd5).store_slice(&mut v5[b][off..off + 8]);
    }
}

/// Winograd F(4, 3) output transform `A^T m + bias + SiLU + MaxPool(4)` for one tile.
#[inline(always)]
fn winograd_output_transform<S: Simd>(
    simd: S,
    m: &[[f32; D_MODEL]; 6],
    bias: &[f32; D_MODEL],
    rem: usize,
    dst_row: &mut [f32; D_MODEL],
) {
    let c2 = f32x8::splat(simd, 2.0);
    let c4 = f32x8::splat(simd, 4.0);
    let c8 = f32x8::splat(simd, 8.0);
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

/// Advance the 6-row embedding ring buffer by 4 tokens (`STEM_POOL`).
#[inline(always)]
fn advance_embed_ring<S: Simd>(
    simd: S,
    emb_rows: &[[f32; EMB_DIM]],
    eng_rows: &[[f32; ENGRAM_DIM]],
    units: &[i32],
    t0: usize,
    prev: &mut u32,
    ring: &mut [[f32; IN_DIM]; 6],
) {
    let len = units.len();
    if t0 + STEM_POOL < len {
        ring[0] = ring[4];
        ring[1] = ring[5];
        let next_start = t0 + 5;
        for k in 0..4 {
            let pos = next_start + k;
            if pos < len {
                let cur = units[pos] as u32;
                embed_one_unit_simd(simd, emb_rows, eng_rows, *prev, cur, &mut ring[2 + k]);
                *prev = cur;
            } else {
                ring[2 + k] = [0.0f32; IN_DIM];
            }
        }
    }
}

/// Fused K=3 Token + K=2 Bigram Engram embedding + 1D Winograd F(4, 3) Conv1d(32 -> 96, k=3, pad=1),
/// SiLU, and MaxPool(4). Streams a 6-row `[6, 32]` embedding ring buffer in L1 cache and batches
/// up to 8 Winograd tiles across each contiguous 3 KB (`32 × 24`) packed weight block so `u_weight`
/// stays L1-resident.
#[inline(always)]
fn fused_embed_winograd_f43_silu_maxpool4<S: Simd>(
    simd: S,
    model: &Model,
    units: &[i32],
    v_batch: &mut [[[f32; IN_DIM]; WINO_BATCH]; 6],
    m_batch: &mut [[[f32; D_MODEL]; 6]; WINO_BATCH],
    out: &mut [f32],
) {
    const WINO_BLK: usize = 24;
    const NUM_BLKS: usize = D_MODEL / WINO_BLK;
    const BLK_STRIDE: usize = IN_DIM * WINO_BLK;
    const PLANE_STRIDE: usize = NUM_BLKS * BLK_STRIDE;

    let emb_rows = as_array_chunks::<EMB_DIM>(&model.embedding);
    let eng_rows = as_array_chunks::<ENGRAM_DIM>(&model.engram);
    let u_weight = &model.stem_winograd;
    let bias = &model.stem_bias;
    let out_rows = as_array_chunks_mut::<D_MODEL>(out);
    let len = units.len();
    let num_tiles = out_rows.len();

    let mut ring = [[0.0f32; IN_DIM]; 6];
    let mut prev: u32 = 0;
    let init_end = len.min(5);
    for (slot, &id) in units[..init_end].iter().enumerate() {
        let cur = id as u32;
        embed_one_unit_simd(simd, emb_rows, eng_rows, prev, cur, &mut ring[slot + 1]);
        prev = cur;
    }

    let mut tile_idx = 0usize;
    while tile_idx < num_tiles {
        let n = (num_tiles - tile_idx).min(WINO_BATCH);
        for b in 0..n {
            let t0 = (tile_idx + b) * STEM_POOL;
            winograd_input_transform(simd, &ring, v_batch, b);
            advance_embed_ring(simd, emb_rows, eng_rows, units, t0, &mut prev, &mut ring);
        }

        // Packed 4×24 GEMM per Winograd plane & output block: each 3 KB weight block stays in L1
        // across all `n` tiles (up to 16 tiles = 4 sub-batches of 4).
        let n_quads = n / 4;
        for p in 0..6 {
            let u_plane = &u_weight[p * PLANE_STRIDE..(p + 1) * PLANE_STRIDE];
            let vp = &v_batch[p];
            for out_blk in 0..NUM_BLKS {
                let off = out_blk * WINO_BLK;
                let w_blk = as_array_chunks::<WINO_BLK>(
                    &u_plane[out_blk * BLK_STRIDE..(out_blk + 1) * BLK_STRIDE],
                );

                for q in 0..n_quads {
                    let b0 = q * 4;
                    let zero = f32x8::splat(simd, 0.0);
                    let (mut a00, mut a01, mut a02) = (zero, zero, zero);
                    let (mut a10, mut a11, mut a12) = (zero, zero, zero);
                    let (mut a20, mut a21, mut a22) = (zero, zero, zero);
                    let (mut a30, mut a31, mut a32) = (zero, zero, zero);

                    for (c, w_row) in w_blk.iter().enumerate() {
                        let w0 = f32x8::from_slice(simd, &w_row[0..8]);
                        let w1 = f32x8::from_slice(simd, &w_row[8..16]);
                        let w2 = f32x8::from_slice(simd, &w_row[16..24]);

                        let vx0 = f32x8::splat(simd, vp[b0][c]);
                        a00 = w0.mul_add(vx0, a00);
                        a01 = w1.mul_add(vx0, a01);
                        a02 = w2.mul_add(vx0, a02);

                        let vx1 = f32x8::splat(simd, vp[b0 + 1][c]);
                        a10 = w0.mul_add(vx1, a10);
                        a11 = w1.mul_add(vx1, a11);
                        a12 = w2.mul_add(vx1, a12);

                        let vx2 = f32x8::splat(simd, vp[b0 + 2][c]);
                        a20 = w0.mul_add(vx2, a20);
                        a21 = w1.mul_add(vx2, a21);
                        a22 = w2.mul_add(vx2, a22);

                        let vx3 = f32x8::splat(simd, vp[b0 + 3][c]);
                        a30 = w0.mul_add(vx3, a30);
                        a31 = w1.mul_add(vx3, a31);
                        a32 = w2.mul_add(vx3, a32);
                    }

                    a00.store_slice(&mut m_batch[b0][p][off..off + 8]);
                    a01.store_slice(&mut m_batch[b0][p][off + 8..off + 16]);
                    a02.store_slice(&mut m_batch[b0][p][off + 16..off + 24]);

                    a10.store_slice(&mut m_batch[b0 + 1][p][off..off + 8]);
                    a11.store_slice(&mut m_batch[b0 + 1][p][off + 8..off + 16]);
                    a12.store_slice(&mut m_batch[b0 + 1][p][off + 16..off + 24]);

                    a20.store_slice(&mut m_batch[b0 + 2][p][off..off + 8]);
                    a21.store_slice(&mut m_batch[b0 + 2][p][off + 8..off + 16]);
                    a22.store_slice(&mut m_batch[b0 + 2][p][off + 16..off + 24]);

                    a30.store_slice(&mut m_batch[b0 + 3][p][off..off + 8]);
                    a31.store_slice(&mut m_batch[b0 + 3][p][off + 8..off + 16]);
                    a32.store_slice(&mut m_batch[b0 + 3][p][off + 16..off + 24]);
                }

                for b in (n_quads * 4)..n {
                    let zero = f32x8::splat(simd, 0.0);
                    let (mut a0, mut a1, mut a2) = (zero, zero, zero);
                    for (c, w_row) in w_blk.iter().enumerate() {
                        let vx = f32x8::splat(simd, vp[b][c]);
                        a0 = f32x8::from_slice(simd, &w_row[0..8]).mul_add(vx, a0);
                        a1 = f32x8::from_slice(simd, &w_row[8..16]).mul_add(vx, a1);
                        a2 = f32x8::from_slice(simd, &w_row[16..24]).mul_add(vx, a2);
                    }
                    a0.store_slice(&mut m_batch[b][p][off..off + 8]);
                    a1.store_slice(&mut m_batch[b][p][off + 8..off + 16]);
                    a2.store_slice(&mut m_batch[b][p][off + 16..off + 24]);
                }
            }
        }

        for b in 0..n {
            let t0 = (tile_idx + b) * STEM_POOL;
            let rem = (len - t0).min(STEM_POOL);
            winograd_output_transform(simd, &m_batch[b], bias, rem, &mut out_rows[tile_idx + b]);
        }
        tile_idx += n;
    }
}

/// In-place stride-2 MaxPool over `[len, D_MODEL]` -> `[ceil(len/2), D_MODEL]`.
#[inline(always)]
fn maxpool2_in_place<S: Simd>(simd: S, buf: &mut [f32], len: usize) {
    let rows = as_array_chunks_mut::<D_MODEL>(buf);
    let out_len = len.div_ceil(2);
    for g in 0..out_len {
        let t0 = g * 2;
        let t1 = t0 + 1;
        if t1 < len {
            let r0 = rows[t0];
            let r1 = rows[t1];
            let dst = &mut rows[g];
            for ((dc, c0), c1) in as_array_chunks_mut::<8>(dst)
                .iter_mut()
                .zip(as_array_chunks::<8>(&r0))
                .zip(as_array_chunks::<8>(&r1))
            {
                let v0 = f32x8::from_slice(simd, c0);
                let v1 = f32x8::from_slice(simd, c1);
                v0.max(v1).store_slice(dc);
            }
        } else if g != t0 {
            rows[g] = rows[t0];
        }
    }
}

/// RMSNorm one `D_MODEL`-dim vector using `f32x8`.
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

/// Batched 4-token Monarch-2b projection `B2 @ P @ B1(x)` WITHOUT the final `P^T` transpose.
/// Outputs stay in `[MONARCH_M][MONARCH_N]` contiguous SIMD order so element-wise SwiGLU
/// (`SiLU(gate) * up`) runs directly on contiguous vectors with zero scatter overhead.
#[inline(always)]
fn monarch_4x_notranspose<S: Simd>(
    simd: S,
    xs: &[[f32; D_MODEL]; 4],
    w: &MonarchWeights,
    ym: &mut [[f32; D_MODEL]; 4],
    outs: &mut [[f32; D_MODEL]; 4],
) {
    let b1_rows = as_array_chunks::<MONARCH_M>(&w.b1);
    for blk in 0..MONARCH_N {
        let x_off = blk * MONARCH_M;
        let w_blk = &b1_rows[blk * MONARCH_M..(blk + 1) * MONARCH_M];
        let zero = f32x8::splat(simd, 0.0);
        let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
        for (i, w_row) in w_blk.iter().enumerate() {
            let vw = f32x8::from_slice(simd, w_row);
            a0 = vw.mul_add(f32x8::splat(simd, xs[0][x_off + i]), a0);
            a1 = vw.mul_add(f32x8::splat(simd, xs[1][x_off + i]), a1);
            a2 = vw.mul_add(f32x8::splat(simd, xs[2][x_off + i]), a2);
            a3 = vw.mul_add(f32x8::splat(simd, xs[3][x_off + i]), a3);
        }
        a0.store_slice(&mut ym[0][x_off..x_off + MONARCH_M]);
        a1.store_slice(&mut ym[1][x_off..x_off + MONARCH_M]);
        a2.store_slice(&mut ym[2][x_off..x_off + MONARCH_M]);
        a3.store_slice(&mut ym[3][x_off..x_off + MONARCH_M]);
    }

    let b2_rows = as_array_chunks::<MONARCH_N>(&w.b2);
    for blk in 0..MONARCH_M {
        let out_off = blk * MONARCH_N;
        let w_blk = &b2_rows[blk * MONARCH_N..(blk + 1) * MONARCH_N];
        let z8 = f32x8::splat(simd, 0.0);
        let z4 = f32x4::splat(simd, 0.0);
        let (mut a00, mut a01) = (z8, z4);
        let (mut a10, mut a11) = (z8, z4);
        let (mut a20, mut a21) = (z8, z4);
        let (mut a30, mut a31) = (z8, z4);
        for (i, w_row) in w_blk.iter().enumerate() {
            let vw0 = f32x8::from_slice(simd, &w_row[0..8]);
            let vw1 = f32x4::from_slice(simd, &w_row[8..12]);
            let ym_idx = i * MONARCH_M + blk;

            let v0 = ym[0][ym_idx];
            a00 = vw0.mul_add(f32x8::splat(simd, v0), a00);
            a01 = vw1.mul_add(f32x4::splat(simd, v0), a01);

            let v1 = ym[1][ym_idx];
            a10 = vw0.mul_add(f32x8::splat(simd, v1), a10);
            a11 = vw1.mul_add(f32x4::splat(simd, v1), a11);

            let v2 = ym[2][ym_idx];
            a20 = vw0.mul_add(f32x8::splat(simd, v2), a20);
            a21 = vw1.mul_add(f32x4::splat(simd, v2), a21);

            let v3 = ym[3][ym_idx];
            a30 = vw0.mul_add(f32x8::splat(simd, v3), a30);
            a31 = vw1.mul_add(f32x4::splat(simd, v3), a31);
        }
        a00.store_slice(&mut outs[0][out_off..out_off + 8]);
        a01.store_slice(&mut outs[0][out_off + 8..out_off + 12]);
        a10.store_slice(&mut outs[1][out_off..out_off + 8]);
        a11.store_slice(&mut outs[1][out_off + 8..out_off + 12]);
        a20.store_slice(&mut outs[2][out_off..out_off + 8]);
        a21.store_slice(&mut outs[2][out_off + 8..out_off + 12]);
        a30.store_slice(&mut outs[3][out_off..out_off + 8]);
        a31.store_slice(&mut outs[3][out_off + 8..out_off + 12]);
    }
}

/// Batched 4-token Monarch-2b down-projection reading pre-transposed `[MONARCH_M][MONARCH_N]`
/// inputs and accumulating `P^T @ B2 @ P @ B1(P^T(x_raw))` directly into `outs` (`+=`).
#[inline(always)]
fn monarch_4x_from_raw_add<S: Simd>(
    simd: S,
    xs_raw: &[[f32; D_MODEL]; 4],
    w: &MonarchWeights,
    ym: &mut [[f32; D_MODEL]; 4],
    outs: &mut [[f32; D_MODEL]; 4],
) {
    let b1_rows = as_array_chunks::<MONARCH_M>(&w.b1);
    for blk in 0..MONARCH_N {
        let x_off = blk * MONARCH_M;
        let w_blk = &b1_rows[blk * MONARCH_M..(blk + 1) * MONARCH_M];
        let zero = f32x8::splat(simd, 0.0);
        let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
        for (i, w_row) in w_blk.iter().enumerate() {
            let vw = f32x8::from_slice(simd, w_row);
            let raw_idx = i * MONARCH_N + blk;
            a0 = vw.mul_add(f32x8::splat(simd, xs_raw[0][raw_idx]), a0);
            a1 = vw.mul_add(f32x8::splat(simd, xs_raw[1][raw_idx]), a1);
            a2 = vw.mul_add(f32x8::splat(simd, xs_raw[2][raw_idx]), a2);
            a3 = vw.mul_add(f32x8::splat(simd, xs_raw[3][raw_idx]), a3);
        }
        a0.store_slice(&mut ym[0][x_off..x_off + MONARCH_M]);
        a1.store_slice(&mut ym[1][x_off..x_off + MONARCH_M]);
        a2.store_slice(&mut ym[2][x_off..x_off + MONARCH_M]);
        a3.store_slice(&mut ym[3][x_off..x_off + MONARCH_M]);
    }

    let b2_rows = as_array_chunks::<MONARCH_N>(&w.b2);
    for blk in 0..MONARCH_M {
        let w_blk = &b2_rows[blk * MONARCH_N..(blk + 1) * MONARCH_N];
        let z8 = f32x8::splat(simd, 0.0);
        let z4 = f32x4::splat(simd, 0.0);
        let (mut a00, mut a01) = (z8, z4);
        let (mut a10, mut a11) = (z8, z4);
        let (mut a20, mut a21) = (z8, z4);
        let (mut a30, mut a31) = (z8, z4);
        for (i, w_row) in w_blk.iter().enumerate() {
            let vw0 = f32x8::from_slice(simd, &w_row[0..8]);
            let vw1 = f32x4::from_slice(simd, &w_row[8..12]);
            let ym_idx = i * MONARCH_M + blk;

            let v0 = ym[0][ym_idx];
            a00 = vw0.mul_add(f32x8::splat(simd, v0), a00);
            a01 = vw1.mul_add(f32x4::splat(simd, v0), a01);

            let v1 = ym[1][ym_idx];
            a10 = vw0.mul_add(f32x8::splat(simd, v1), a10);
            a11 = vw1.mul_add(f32x4::splat(simd, v1), a11);

            let v2 = ym[2][ym_idx];
            a20 = vw0.mul_add(f32x8::splat(simd, v2), a20);
            a21 = vw1.mul_add(f32x4::splat(simd, v2), a21);

            let v3 = ym[3][ym_idx];
            a30 = vw0.mul_add(f32x8::splat(simd, v3), a30);
            a31 = vw1.mul_add(f32x4::splat(simd, v3), a31);
        }
        let mut z0 = [0.0f32; MONARCH_N];
        let mut z1 = [0.0f32; MONARCH_N];
        let mut z2 = [0.0f32; MONARCH_N];
        let mut z3 = [0.0f32; MONARCH_N];
        a00.store_slice(&mut z0[0..8]);
        a01.store_slice(&mut z0[8..12]);
        a10.store_slice(&mut z1[0..8]);
        a11.store_slice(&mut z1[8..12]);
        a20.store_slice(&mut z2[0..8]);
        a21.store_slice(&mut z2[8..12]);
        a30.store_slice(&mut z3[0..8]);
        a31.store_slice(&mut z3[8..12]);
        for n in 0..MONARCH_N {
            let dst = n * MONARCH_M + blk;
            outs[0][dst] += z0[n];
            outs[1][dst] += z1[n];
            outs[2][dst] += z2[n];
            outs[3][dst] += z3[n];
        }
    }
}

/// Single-token Monarch-2b projection without final `P^T` (tail tokens `len % 4`).
#[inline(always)]
fn monarch_128_notranspose<S: Simd>(
    simd: S,
    x: &[f32; D_MODEL],
    w: &MonarchWeights,
    out: &mut [f32; D_MODEL],
) {
    let mut ym = [0.0f32; D_MODEL];
    let b1_rows = as_array_chunks::<MONARCH_M>(&w.b1);
    for (blk, x_blk) in as_array_chunks::<MONARCH_M>(x).iter().enumerate() {
        let w_blk = &b1_rows[blk * MONARCH_M..(blk + 1) * MONARCH_M];
        let mut a = f32x8::splat(simd, 0.0);
        for (&xv, w_row) in x_blk.iter().zip(w_blk.iter()) {
            let vx = f32x8::splat(simd, xv);
            a = f32x8::from_slice(simd, w_row).mul_add(vx, a);
        }
        a.store_slice(&mut ym[blk * MONARCH_M..(blk + 1) * MONARCH_M]);
    }

    let b2_rows = as_array_chunks::<MONARCH_N>(&w.b2);
    for blk in 0..MONARCH_M {
        let out_off = blk * MONARCH_N;
        let w_blk = &b2_rows[blk * MONARCH_N..(blk + 1) * MONARCH_N];
        let mut a0 = f32x8::splat(simd, 0.0);
        let mut a1 = f32x4::splat(simd, 0.0);
        for (i, w_row) in w_blk.iter().enumerate() {
            let yv = ym[i * MONARCH_M + blk];
            a0 = f32x8::from_slice(simd, &w_row[0..8]).mul_add(f32x8::splat(simd, yv), a0);
            a1 = f32x4::from_slice(simd, &w_row[8..12]).mul_add(f32x4::splat(simd, yv), a1);
        }
        a0.store_slice(&mut out[out_off..out_off + 8]);
        a1.store_slice(&mut out[out_off + 8..out_off + 12]);
    }
}

/// Single-token Monarch-2b down-projection from raw `[MONARCH_M][MONARCH_N]`, adding into `out`.
#[inline(always)]
fn monarch_128_from_raw_add<S: Simd>(
    simd: S,
    x_raw: &[f32; D_MODEL],
    w: &MonarchWeights,
    out: &mut [f32; D_MODEL],
) {
    let mut ym = [0.0f32; D_MODEL];
    let b1_rows = as_array_chunks::<MONARCH_M>(&w.b1);
    for blk in 0..MONARCH_N {
        let w_blk = &b1_rows[blk * MONARCH_M..(blk + 1) * MONARCH_M];
        let mut a = f32x8::splat(simd, 0.0);
        for (i, w_row) in w_blk.iter().enumerate() {
            let vx = f32x8::splat(simd, x_raw[i * MONARCH_N + blk]);
            a = f32x8::from_slice(simd, w_row).mul_add(vx, a);
        }
        a.store_slice(&mut ym[blk * MONARCH_M..(blk + 1) * MONARCH_M]);
    }

    let b2_rows = as_array_chunks::<MONARCH_N>(&w.b2);
    for blk in 0..MONARCH_M {
        let w_blk = &b2_rows[blk * MONARCH_N..(blk + 1) * MONARCH_N];
        let mut a0 = f32x8::splat(simd, 0.0);
        let mut a1 = f32x4::splat(simd, 0.0);
        for (i, w_row) in w_blk.iter().enumerate() {
            let yv = ym[i * MONARCH_M + blk];
            a0 = f32x8::from_slice(simd, &w_row[0..8]).mul_add(f32x8::splat(simd, yv), a0);
            a1 = f32x4::from_slice(simd, &w_row[8..12]).mul_add(f32x4::splat(simd, yv), a1);
        }
        let mut z_blk = [0.0f32; MONARCH_N];
        a0.store_slice(&mut z_blk[0..8]);
        a1.store_slice(&mut z_blk[8..12]);
        for n in 0..MONARCH_N {
            out[n * MONARCH_M + blk] += z_blk[n];
        }
    }
}

/// Apply one DWConv position `t` and add into `xr`.
#[inline(always)]
fn dwconv_add_one<S: Simd>(
    simd: S,
    n_rows: &[[f32; D_MODEL]],
    blk: &MonarchBlock,
    len: usize,
    t: usize,
    xr: &mut [f32; D_MODEL],
) {
    let dw_rows = as_array_chunks::<D_MODEL>(&blk.dw_weight);
    let dil = blk.dilation;
    let pad = (DW_KERNEL / 2) * dil;

    let mut acc = [f32x8::splat(simd, 0.0); D_MODEL / 8];
    for (a, b) in acc.iter_mut().zip(as_array_chunks::<8>(&blk.dw_bias)) {
        *a = f32x8::from_slice(simd, b);
    }

    if t >= pad && t + pad < len {
        let base = t - pad;
        for (k, wr) in dw_rows.iter().enumerate() {
            let nr = &n_rows[base + k * dil];
            for ((a, nc), wc) in acc
                .iter_mut()
                .zip(as_array_chunks::<8>(nr))
                .zip(as_array_chunks::<8>(wr))
            {
                *a = f32x8::from_slice(simd, wc).mul_add(f32x8::from_slice(simd, nc), *a);
            }
        }
    } else {
        let ti = t as isize;
        let padi = pad as isize;
        let dili = dil as isize;
        let leni = len as isize;
        for (k, wr) in dw_rows.iter().enumerate() {
            let src = ti + (k as isize) * dili - padi;
            if src < 0 || src >= leni {
                continue;
            }
            let nr = &n_rows[src as usize];
            for ((a, nc), wc) in acc
                .iter_mut()
                .zip(as_array_chunks::<8>(nr))
                .zip(as_array_chunks::<8>(wr))
            {
                *a = f32x8::from_slice(simd, wc).mul_add(f32x8::from_slice(simd, nc), *a);
            }
        }
    }

    for (xc, a) in as_array_chunks_mut::<8>(xr).iter_mut().zip(acc.iter()) {
        let vx = f32x8::from_slice(simd, xc);
        (vx + *a).store_slice(xc);
    }
}

/// One residual MonarchDW block in place on `x` (`[len, D_MODEL]`), using `norm_buf` as scratch.
/// Fuses DWConv + 4-token batched Monarch-SwiGLU so `x[t..t+8]` stays hot in L1 cache.
#[inline(always)]
fn run_monarch_block<S: Simd>(
    simd: S,
    blk: &MonarchBlock,
    x: &mut [f32],
    norm_buf: &mut [f32],
    len: usize,
    mon: &mut MonarchScratch,
) {
    {
        let x_rows = as_array_chunks::<D_MODEL>(x);
        let n_rows = as_array_chunks_mut::<D_MODEL>(norm_buf);
        for (xr, nr) in x_rows.iter().zip(n_rows.iter_mut()).take(len) {
            rms_norm_128(simd, xr, &blk.norm1, nr);
        }
    }

    let n_rows = as_array_chunks::<D_MODEL>(norm_buf);
    let x_rows = as_array_chunks_mut::<D_MODEL>(x);
    let h_batch = &mut mon.h_batch;
    let gate_batch = &mut mon.gate_batch;
    let up_batch = &mut mon.up_batch;
    let ym4 = &mut mon.ym4;

    let mut t = 0usize;
    while t < len {
        let n = (len - t).min(MON_BATCH);
        for b in 0..n {
            dwconv_add_one(simd, n_rows, blk, len, t + b, &mut x_rows[t + b]);
            rms_norm_128(simd, &x_rows[t + b], &blk.norm2, &mut h_batch[b]);
        }

        let n_quads = n / 4;
        for q in 0..n_quads {
            let b0 = q * 4;
            let h4: &[[f32; D_MODEL]; 4] = (&h_batch[b0..b0 + 4]).try_into().unwrap();
            let g4: &mut [[f32; D_MODEL]; 4] = (&mut gate_batch[b0..b0 + 4]).try_into().unwrap();
            monarch_4x_notranspose(simd, h4, &blk.w_gate, ym4, g4);
        }
        for b in (n_quads * 4)..n {
            monarch_128_notranspose(simd, &h_batch[b], &blk.w_gate, &mut gate_batch[b]);
        }

        for q in 0..n_quads {
            let b0 = q * 4;
            let h4: &[[f32; D_MODEL]; 4] = (&h_batch[b0..b0 + 4]).try_into().unwrap();
            let u4: &mut [[f32; D_MODEL]; 4] = (&mut up_batch[b0..b0 + 4]).try_into().unwrap();
            monarch_4x_notranspose(simd, h4, &blk.w_up, ym4, u4);
        }
        for b in (n_quads * 4)..n {
            monarch_128_notranspose(simd, &h_batch[b], &blk.w_up, &mut up_batch[b]);
        }

        // In-place SwiGLU directly on untransposed [MONARCH_M][MONARCH_N] vectors.
        for b in 0..n {
            for (gc, uc) in as_array_chunks_mut::<8>(&mut gate_batch[b])
                .iter_mut()
                .zip(as_array_chunks::<8>(&up_batch[b]))
            {
                let vg = silu_simd8(simd, f32x8::from_slice(simd, gc));
                let vu = f32x8::from_slice(simd, uc);
                (vg * vu).store_slice(gc);
            }
        }

        for q in 0..n_quads {
            let b0 = q * 4;
            let m4: &[[f32; D_MODEL]; 4] = (&gate_batch[b0..b0 + 4]).try_into().unwrap();
            let x4: &mut [[f32; D_MODEL]; 4] =
                (&mut x_rows[t + b0..t + b0 + 4]).try_into().unwrap();
            monarch_4x_from_raw_add(simd, m4, &blk.w_down, ym4, x4);
        }
        for b in (n_quads * 4)..n {
            monarch_128_from_raw_add(simd, &gate_batch[b], &blk.w_down, &mut x_rows[t + b]);
        }
        t += n;
    }
}

/// Final RMSNorm + AttentivePool: `[Mean(D_MODEL) | Max(D_MODEL) | AttentiveMean(D_MODEL)]`.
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
    let inv_sum = if sum_exp > 0.0 { sum_exp.recip() } else { 0.0 };

    let mut attn_acc = [f32x8::splat(simd, 0.0); D_MODEL / 8];
    for (row, &w) in rows.iter().zip(scores[..len].iter()) {
        let vw = f32x8::splat(simd, w * inv_sum);
        for (aa, rc) in attn_acc.iter_mut().zip(as_array_chunks::<8>(row)) {
            *aa = f32x8::from_slice(simd, rc).mul_add(vw, *aa);
        }
    }

    let inv_len = f32x8::splat(simd, (len as f32).recip());
    let mut pooled = [0.0f32; POOLED];
    for (i, ((ma, mx), aa)) in mean_acc
        .iter()
        .zip(max_acc.iter())
        .zip(attn_acc.iter())
        .enumerate()
    {
        let off = i * 8;
        (*ma * inv_len).store_slice(&mut pooled[off..off + 8]);
        mx.store_slice(&mut pooled[D_MODEL + off..D_MODEL + off + 8]);
        aa.store_slice(&mut pooled[2 * D_MODEL + off..2 * D_MODEL + off + 8]);
    }
    pooled
}
