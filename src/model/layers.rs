use super::{
    activation::silu_simd8,
    constants::{EMB_BINS, EMB_DIM, ENGRAM_BINS, ENGRAM_DIM, IN_DIM},
};
use fearless_simd::{Level, Simd, SimdBase, SimdFloat, f32x8};
use std::sync::OnceLock;

const PRIMES: [u32; 4] = [2_654_435_761, 2_246_822_519, 3_266_489_917, 668_265_263];

/// Detect the best available SIMD level once per process.
pub(crate) fn simd_level() -> Level {
    static LEVEL: OnceLock<Level> = OnceLock::new();
    *LEVEL.get_or_init(Level::new)
}

#[inline(always)]
pub(crate) fn as_array_chunks<const N: usize>(slice: &[f32]) -> &[[f32; N]] {
    let (chunks, remainder) = slice.as_chunks::<N>();
    debug_assert!(remainder.is_empty());
    chunks
}

#[inline(always)]
pub(crate) fn as_array_chunks_mut<const N: usize>(slice: &mut [f32]) -> &mut [[f32; N]] {
    let (chunks, remainder) = slice.as_chunks_mut::<N>();
    debug_assert!(remainder.is_empty());
    chunks
}

/// K=3 prime-mix token hash matching `hash_units_k3_torch` in the Python trainer.
#[inline(always)]
fn hash_token_bin(unit: u32, head: usize) -> usize {
    let p1 = PRIMES[head % PRIMES.len()];
    let p2 = PRIMES[(head + 1) % PRIMES.len()];
    let mut h = unit.wrapping_mul(p1);
    h ^= h >> 13;
    h = h.wrapping_mul(p2);
    (h as usize) % EMB_BINS
}

/// K=2 prime-mix bigram hash matching `hash_bigrams_k2_torch` in the Python trainer.
#[inline(always)]
fn hash_bigram_bins(prev: u32, cur: u32) -> (usize, usize) {
    let m0 = prev.wrapping_mul(PRIMES[0]) ^ cur.wrapping_mul(PRIMES[1]);
    let h0 = (m0 ^ (m0 >> 13)).wrapping_mul(PRIMES[2]);
    let m1 = prev.wrapping_mul(PRIMES[2]) ^ cur.wrapping_mul(PRIMES[3]);
    let h1 = (m1 ^ (m1 >> 13)).wrapping_mul(PRIMES[0]);
    ((h0 as usize) % ENGRAM_BINS, (h1 as usize) % ENGRAM_BINS)
}

/// Embed one unit `(prev, cur)` with K=3 token hash + K=2 bigram Engram (with pre-fused gate),
/// writing `SiLU([emb(16) | engram(16)])` into `out`.
#[inline(always)]
pub(crate) fn embed_one_unit_simd<S: Simd>(
    simd: S,
    emb_rows: &[[f32; EMB_DIM]],
    eng_rows: &[[f32; ENGRAM_DIM]],
    prev: u32,
    cur: u32,
    out: &mut [f32; IN_DIM],
) {
    let r0 = &emb_rows[hash_token_bin(cur, 0)];
    let r1 = &emb_rows[hash_token_bin(cur, 1)];
    let r2 = &emb_rows[hash_token_bin(cur, 2)];
    for i in 0..(EMB_DIM / 8) {
        let off = i * 8;
        let s = f32x8::from_slice(simd, &r0[off..off + 8])
            + f32x8::from_slice(simd, &r1[off..off + 8])
            + f32x8::from_slice(simd, &r2[off..off + 8]);
        silu_simd8(simd, s).store_slice(&mut out[off..off + 8]);
    }

    let (g0, g1) = hash_bigram_bins(prev, cur);
    let e0 = &eng_rows[g0];
    let e1 = &eng_rows[g1];
    for i in 0..(ENGRAM_DIM / 8) {
        let off = i * 8;
        let s =
            f32x8::from_slice(simd, &e0[off..off + 8]) + f32x8::from_slice(simd, &e1[off..off + 8]);
        silu_simd8(simd, s).store_slice(&mut out[EMB_DIM + off..EMB_DIM + off + 8]);
    }
}

/// Embed each unit with K=3 token hash + K=2 bigram Engram (with pre-fused gate),
/// writing `SiLU([emb(16) | engram(16)])` into `dst` (length `units.len() * 32`).
#[cfg(test)]
#[inline(always)]
pub(crate) fn embed_units_with_engram_simd<S: Simd>(
    simd: S,
    embedding: &[f32],
    engram: &[f32],
    units: &[i32],
    dst: &mut [f32],
) {
    let emb_rows = as_array_chunks::<EMB_DIM>(embedding);
    let eng_rows = as_array_chunks::<ENGRAM_DIM>(engram);
    let out_rows = as_array_chunks_mut::<IN_DIM>(dst);
    debug_assert_eq!(out_rows.len(), units.len());

    let mut prev: u32 = 0;
    for (&id, out) in units.iter().zip(out_rows.iter_mut()) {
        let cur = id as u32;
        embed_one_unit_simd(simd, emb_rows, eng_rows, prev, cur, out);
        prev = cur;
    }
}

/// 8-wide SIMD dense forward keeping output accumulators in registers:
/// `out = bias + input @ kernel`, where `kernel` is `[in_len, OUT]` and `OUT = CHUNKS * 8`.
#[inline(always)]
pub(crate) fn dense_forward_simd8<const OUT: usize, const CHUNKS: usize, S: Simd>(
    simd: S,
    input: &[f32],
    kernel: &[f32],
    bias: &[f32; OUT],
    out: &mut [f32; OUT],
) {
    debug_assert_eq!(OUT, CHUNKS * 8);
    debug_assert_eq!(kernel.len(), input.len() * OUT);

    let mut acc = [f32x8::splat(simd, 0.0); CHUNKS];
    for (a, bc) in acc.iter_mut().zip(as_array_chunks::<8>(bias)) {
        *a = f32x8::from_slice(simd, bc);
    }
    for (&x, krow) in input.iter().zip(as_array_chunks::<OUT>(kernel)) {
        let vx = f32x8::splat(simd, x);
        for (a, kc) in acc.iter_mut().zip(as_array_chunks::<8>(krow)) {
            *a = f32x8::from_slice(simd, kc).mul_add(vx, *a);
        }
    }
    for (oc, a) in as_array_chunks_mut::<8>(out).iter_mut().zip(acc.iter()) {
        a.store_slice(oc);
    }
}
