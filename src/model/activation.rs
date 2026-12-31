use fearless_simd::{Simd, SimdBase, SimdFloat, f32x8};

/// SiLU (Swish): `x * sigmoid(x) = 0.5 * x * (1 + tanh(0.5 * x))`.
#[cfg(test)]
#[inline(always)]
pub(crate) fn silu(x: f32) -> f32 {
    0.5 * x * (1.0 + tanh_approx(0.5 * x))
}

/// [7/6] Padé approximation of tanh, accurate to ~1e-4 over the clamped range.
/// Replaces libm `tanh` so activations stay pure register math.
#[cfg(test)]
#[inline(always)]
fn tanh_approx(x: f32) -> f32 {
    let x = x.clamp(-5.0, 5.0);
    let x2 = x * x;
    let num = x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)));
    let den = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0));
    num / den
}

#[inline(always)]
pub(crate) fn silu_simd8<S: Simd>(simd: S, x: f32x8<S>) -> f32x8<S> {
    let half = f32x8::splat(simd, 0.5);
    let one = f32x8::splat(simd, 1.0);
    let t = tanh_approx_simd8(simd, half * x);
    half * x * (one + t)
}

/// 8-wide SIMD [7/6] Padé tanh approximation matching `tanh_approx`.
#[inline(always)]
fn tanh_approx_simd8<S: Simd>(simd: S, x: f32x8<S>) -> f32x8<S> {
    let neg5 = f32x8::splat(simd, -5.0);
    let pos5 = f32x8::splat(simd, 5.0);
    let x = x.max(neg5).min(pos5);
    let x2 = x * x;
    let c28 = f32x8::splat(simd, 28.0);
    let c378 = f32x8::splat(simd, 378.0);
    let c3150 = f32x8::splat(simd, 3150.0);
    let c17325 = f32x8::splat(simd, 17325.0);
    let c62370 = f32x8::splat(simd, 62370.0);
    let c135135 = f32x8::splat(simd, 135135.0);
    let num = x * (c135135 + x2 * (c17325 + x2 * (c378 + x2)));
    let den = c135135 + x2 * (c62370 + x2 * (c3150 + c28 * x2));
    num / den
}

#[cfg(test)]
mod tests {
    use super::*;
    use fearless_simd::{Level, Simd, SimdBase, dispatch, f32x8};

    #[test]
    fn tanh_approx_tracks_reference_over_clamped_range() {
        for i in 0..=240 {
            let x = -6.0 + i as f32 * 12.0 / 240.0;
            let expected = x.clamp(-5.0, 5.0).tanh();
            let actual = tanh_approx(x);
            assert!(
                (actual - expected).abs() <= 1.25e-4,
                "x={x}, actual={actual}, expected={expected}"
            );
            assert!(actual.is_finite(), "x={x}, actual={actual}");
        }
    }

    #[test]
    fn silu_tracks_exact_reference() {
        for i in 0..=160 {
            let x = -8.0 + i as f32 * 16.0 / 160.0;
            let expected = x / (1.0 + (-x).exp());
            let actual = silu(x);
            assert!(
                (actual - expected).abs() <= 1.5e-3,
                "x={x}, actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn simd_silu_matches_scalar_lanes() {
        let level = Level::new();
        dispatch!(level, simd => assert_silu_simd_matches_scalar(simd));
    }

    fn assert_silu_simd_matches_scalar<S: Simd>(simd: S) {
        let inputs = [
            -10.0, -6.0, -5.0, -3.0, -1.25, -0.5, 0.0, 0.5, 1.25, 3.0, 5.0, 10.0, -2.0, 2.0, 0.25,
            -0.25,
        ];
        let (inputs, []) = inputs.as_chunks::<8>() else {
            unreachable!();
        };
        for input in inputs {
            let mut actual = [0.0; 8];
            silu_simd8(simd, f32x8::from_slice(simd, input)).store_slice(&mut actual);
            for (&x, &actual) in input.iter().zip(actual.iter()) {
                assert_eq!(actual, silu(x), "x={x}");
            }
        }
    }
}
