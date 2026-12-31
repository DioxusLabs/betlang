//! Inference for the MSQ2 Monarch-Engram source-language student.
//!
//! Loads `assets/magika/source-student-q4.bin` (47,594-byte MSQ2 weights-only
//! export) and runs a `fearless_simd` forward pass:
//! - byte-window extraction -> word-unit tokenization (v3)
//! - K=3 2-bit-plane token HashEmbedding (1024×24) + K=2 2-bit-plane Bigram Engram (1024×20)
//! - 2-bit-plane stem Conv1d (44->128, k=5) + SiLU + MaxPool(4)
//! - 3 residual blocks: RMSNorm + Int4 DWConv1d(k=7, d∈{1,2,1}) + RMSNorm + 2-bit Monarch(16×8) SwiGLU
//!   with MaxPool(2) after block 0
//! - RMSNorm + AttentivePool (Mean + Max + 1-head Attention -> 384)
//! - 2-bit-plane Dense (384->96) + SiLU + Int4 Output Head (96->48)

mod activation;
mod constants;
mod embedded;
mod forward;
mod layers;
mod reader;
mod runtime;
#[cfg(test)]
mod tests;
mod tokenizer;
mod window;

use self::{
    constants::{CLASSES, MAX_UNITS},
    runtime::Model,
    tokenizer::tokenize_into,
    window::build_window,
};
use crate::{Detection, Language};
use std::cell::RefCell;

thread_local! {
    static UNIT_BUF: RefCell<[i32; MAX_UNITS]> = const { RefCell::new([0; MAX_UNITS]) };
}

pub(crate) fn detect(source: &[u8]) -> Detection {
    let Some(window) = build_window(source) else {
        return Detection::empty();
    };
    let model = Model::get();
    let logits = UNIT_BUF.with(|cell| {
        let mut units = cell.borrow_mut();
        let len = tokenize_into(&window, &mut units);
        model.logits(&units[..len])
    });
    detection_from_logits(&logits)
}

fn detection_from_logits(logits: &[f32; CLASSES]) -> Detection {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return Detection::empty();
    }

    let mut exps = [0.0f32; CLASSES];
    let mut denominator = 0.0f32;
    for (dst, &logit) in exps.iter_mut().zip(logits.iter()) {
        debug_assert!(logit.is_finite());
        let e = (logit - max).exp();
        *dst = e;
        denominator += e;
    }
    if !denominator.is_finite() || denominator == 0.0 {
        return Detection::empty();
    }

    debug_assert_eq!(CLASSES, Language::MODEL_LABEL_COUNT);
    let inv_denom = denominator.recip();
    let mut predictions = [(0.0f32, Language::Rust); CLASSES];
    for (index, (&e, slot)) in exps.iter().zip(predictions.iter_mut()).enumerate() {
        let language = Language::from_model_index(index).expect("model label index");
        *slot = (e * inv_denom, language);
    }

    predictions
        .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.slug().cmp(b.1.slug())));
    Detection::from_array(predictions)
}
