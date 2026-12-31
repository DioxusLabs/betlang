use super::{
    constants::*,
    embedded::MODEL_BYTES,
    reader::{
        read_bit2_per_col, read_bit2_with_row_scales, read_f16_array, read_f16_vec, read_f32_array,
        read_int4_with_row_scales,
    },
};
#[cfg(test)]
use super::{tokenizer::tokenize, window::TokenWindow};
use std::sync::OnceLock;

#[derive(Debug)]
pub(crate) struct MonarchWeights {
    /// `[MONARCH_N][MONARCH_M_in][MONARCH_M_out]` = `[16][8][8]` (1,024 f32).
    pub(crate) b1: Box<[f32]>,
    /// `[MONARCH_M][MONARCH_N_in][MONARCH_N_out]` = `[8][16][16]` (2,048 f32).
    pub(crate) b2: Box<[f32]>,
}

#[derive(Debug)]
pub(crate) struct MonarchBlock {
    pub(crate) dilation: usize,
    pub(crate) norm1: [f32; D_MODEL],
    /// Transposed depthwise kernel: `[DW_KERNEL][D_MODEL]`.
    pub(crate) dw_weight: Box<[f32]>,
    pub(crate) dw_bias: [f32; D_MODEL],
    pub(crate) norm2: [f32; D_MODEL],
    pub(crate) w_gate: MonarchWeights,
    pub(crate) w_up: MonarchWeights,
    pub(crate) w_down: MonarchWeights,
}

#[derive(Debug)]
pub(crate) struct Model {
    /// `1024 × 24` dequantized 2-bit-plane token embedding rows.
    pub(crate) embedding: Box<[f32]>,
    /// `1024 × 24` dequantized 2-bit-plane bigram Engram rows (pre-multiplied by `engram_gate`).
    pub(crate) engram: Box<[f32]>,
    /// Stem conv kernel transposed to `[STEM_KERNEL][IN_DIM][D_MODEL]` (`3 × 48 × 128`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) stem_weight: Box<[f32]>,
    /// Pre-transformed Winograd F(4, 3) stem filters: `[6][IN_DIM][D_MODEL]` (`6 × 48 × 128`).
    pub(crate) stem_winograd: Box<[f32]>,
    pub(crate) stem_bias: [f32; D_MODEL],
    /// Three Depthwise Conv1D + Monarch-2b SwiGLU residual blocks.
    pub(crate) blocks: [MonarchBlock; NUM_BLOCKS],
    pub(crate) norm_out: [f32; D_MODEL],
    pub(crate) attn_weight: [f32; D_MODEL],
    pub(crate) attn_bias: f32,
    /// Transposed `[POOLED][DENSE]` (`384 × 96`).
    pub(crate) dense_weight: Box<[f32]>,
    pub(crate) dense_bias: [f32; DENSE],
    /// Transposed `[DENSE][CLASSES]` (`96 × 48`).
    pub(crate) head_weight: Box<[f32]>,
    pub(crate) head_bias: [f32; CLASSES],
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Box<[f32]> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst.into_boxed_slice()
}

/// Precompute 1D Winograd F(4, 3) filter transform `U = G g` for all `(c, o)`.
/// Layout: `[6][D_MODEL / 24][IN_DIM][24]` — packed into contiguous 3 KB (`32 × 24`) blocks
/// for the 4×24 AVX2 GEMM micro-kernel.
fn transform_stem_winograd(stem_weight: &[f32]) -> Box<[f32]> {
    const BLK: usize = 24;
    let num_blks = D_MODEL / BLK;
    let stride = IN_DIM * D_MODEL;
    let blk_stride = IN_DIM * BLK;
    let plane_stride = num_blks * blk_stride;
    let mut u = vec![0.0f32; 6 * plane_stride];
    for c in 0..IN_DIM {
        for o in 0..D_MODEL {
            let idx = c * D_MODEL + o;
            let g0 = stem_weight[idx];
            let g1 = stem_weight[stride + idx];
            let g2 = stem_weight[2 * stride + idx];
            let g0_p_g2 = g0 + g2;
            let g0_p_4g2 = g0 + 4.0 * g2;
            let two_g1 = 2.0 * g1;
            let ob = o / BLK;
            let ol = o % BLK;
            let dst = ob * blk_stride + c * BLK + ol;
            u[dst] = 0.25 * g0;
            u[plane_stride + dst] = (-1.0 / 6.0) * (g0_p_g2 + g1);
            u[2 * plane_stride + dst] = (-1.0 / 6.0) * (g0_p_g2 - g1);
            u[3 * plane_stride + dst] = (1.0 / 24.0) * (g0_p_4g2 + two_g1);
            u[4 * plane_stride + dst] = (1.0 / 24.0) * (g0_p_4g2 - two_g1);
            u[5 * plane_stride + dst] = g2;
        }
    }
    u.into_boxed_slice()
}

fn read_monarch(cur: &mut usize) -> MonarchWeights {
    let s1 = read_f16_vec(cur, MONARCH_N * MONARCH_M);
    let raw_b1 = read_bit2_with_row_scales(cur, MONARCH_N * MONARCH_M, MONARCH_M, &s1);
    let mut b1 = vec![0.0f32; MONARCH_N * MONARCH_M * MONARCH_M];
    for blk in 0..MONARCH_N {
        let base = blk * MONARCH_M * MONARCH_M;
        for o in 0..MONARCH_M {
            for i in 0..MONARCH_M {
                b1[base + i * MONARCH_M + o] = raw_b1[base + o * MONARCH_M + i];
            }
        }
    }

    let s2 = read_f16_vec(cur, MONARCH_M * MONARCH_N);
    let raw_b2 = read_bit2_with_row_scales(cur, MONARCH_M * MONARCH_N, MONARCH_N, &s2);
    let mut b2 = vec![0.0f32; MONARCH_M * MONARCH_N * MONARCH_N];
    for blk in 0..MONARCH_M {
        let base = blk * MONARCH_N * MONARCH_N;
        for o in 0..MONARCH_N {
            for i in 0..MONARCH_N {
                b2[base + i * MONARCH_N + o] = raw_b2[base + o * MONARCH_N + i];
            }
        }
    }

    MonarchWeights {
        b1: b1.into_boxed_slice(),
        b2: b2.into_boxed_slice(),
    }
}

impl Model {
    fn load() -> Self {
        assert!(MODEL_BYTES.starts_with(&MODEL_MAGIC), "bad MSQ2 magic");
        let mut cur = MODEL_MAGIC.len();

        // 1. Token embedding [1024, 24]
        let embedding = read_bit2_per_col(&mut cur, EMB_BINS, EMB_DIM);

        // 2. Bigram Engram [1024, 24] + pre-fused gate [24]
        let mut engram = read_bit2_per_col(&mut cur, ENGRAM_BINS, ENGRAM_DIM);
        let engram_gate = read_f16_array::<ENGRAM_DIM>(&mut cur);
        for row in engram.as_chunks_mut::<ENGRAM_DIM>().0 {
            for (v, &g) in row.iter_mut().zip(engram_gate.iter()) {
                *v *= g;
            }
        }

        // 3. Stem Conv [128, 48, 3] -> transpose to [3, 48, 128] + Winograd F(4, 3) [6, 48, 128]
        let stem_scales = read_f16_vec(&mut cur, D_MODEL);
        let stem_bias = read_f16_array::<D_MODEL>(&mut cur);
        let stem_raw =
            read_bit2_with_row_scales(&mut cur, D_MODEL, IN_DIM * STEM_KERNEL, &stem_scales);
        let mut stem_weight = vec![0.0f32; STEM_KERNEL * IN_DIM * D_MODEL];
        for o in 0..D_MODEL {
            for c in 0..IN_DIM {
                for k in 0..STEM_KERNEL {
                    stem_weight[(k * IN_DIM + c) * D_MODEL + o] =
                        stem_raw[(o * IN_DIM + c) * STEM_KERNEL + k];
                }
            }
        }
        let stem_winograd = transform_stem_winograd(&stem_weight);

        // 4. Three MonarchDW blocks
        let blocks = std::array::from_fn(|idx| {
            let norm1 = read_f16_array::<D_MODEL>(&mut cur);
            let dw_scales = read_f16_vec(&mut cur, D_MODEL);
            let dw_bias = read_f16_array::<D_MODEL>(&mut cur);
            let dw_raw = read_int4_with_row_scales(&mut cur, D_MODEL, DW_KERNEL, &dw_scales);
            let dw_weight = transpose_2d(&dw_raw, D_MODEL, DW_KERNEL);
            let norm2 = read_f16_array::<D_MODEL>(&mut cur);
            let w_gate = read_monarch(&mut cur);
            let w_up = read_monarch(&mut cur);
            let w_down = read_monarch(&mut cur);
            MonarchBlock {
                dilation: BLOCK_DILATIONS[idx],
                norm1,
                dw_weight,
                dw_bias,
                norm2,
                w_gate,
                w_up,
                w_down,
            }
        });

        // 5. Final norm + attentive pooling
        let norm_out = read_f16_array::<D_MODEL>(&mut cur);
        let attn_weight = read_f16_array::<D_MODEL>(&mut cur);
        let attn_bias = read_f16_array::<1>(&mut cur)[0];

        // 6. Dense [96, 384] -> [384, 96]
        let dense_scales = read_f16_vec(&mut cur, DENSE);
        let dense_bias = read_f16_array::<DENSE>(&mut cur);
        let dense_raw = read_bit2_with_row_scales(&mut cur, DENSE, POOLED, &dense_scales);
        let dense_weight = transpose_2d(&dense_raw, DENSE, POOLED);

        // 7. Output head [48, 96] -> [96, 48]
        let head_scales = read_f16_vec(&mut cur, CLASSES);
        let head_bias = read_f32_array::<CLASSES>(&mut cur);
        let head_raw = read_int4_with_row_scales(&mut cur, CLASSES, DENSE, &head_scales);
        let head_weight = transpose_2d(&head_raw, CLASSES, DENSE);

        assert_eq!(cur, MODEL_BYTES.len(), "unexpected MSQ2 payload length");

        Self {
            embedding,
            engram,
            stem_weight: stem_weight.into_boxed_slice(),
            stem_winograd,
            stem_bias,
            blocks,
            norm_out,
            attn_weight,
            attn_bias,
            dense_weight,
            dense_bias,
            head_weight,
            head_bias,
        }
    }

    pub(crate) fn get() -> &'static Self {
        static MODEL: OnceLock<Model> = OnceLock::new();
        MODEL.get_or_init(Self::load)
    }

    #[cfg(test)]
    pub(crate) fn tokenize_units(&self, window: &TokenWindow<'_>) -> Vec<i32> {
        tokenize(window)
    }
}
