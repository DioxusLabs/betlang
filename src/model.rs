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

use self::{constants::CLASSES, runtime::Model, window::build_window};
use crate::{Detection, Language};

pub(crate) fn detect(source: &[u8]) -> Detection {
    let Some(window) = build_window(source) else {
        return Detection::from_predictions(Vec::new());
    };
    let model = Model::get();
    let units = model.tokenize_units(&window);
    let logits = model.logits(&units);
    detection_from_logits(&logits)
}

fn detection_from_logits(logits: &[f32; CLASSES]) -> Detection {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return Detection::from_predictions(Vec::new());
    }

    for &logit in logits {
        debug_assert!(logit.is_finite());
    }

    let denominator: f32 = logits.iter().map(|logit| (logit - max).exp()).sum();
    if !denominator.is_finite() || denominator == 0.0 {
        return Detection::from_predictions(Vec::new());
    }

    debug_assert_eq!(CLASSES, Language::MODEL_LABEL_COUNT);
    let mut predictions = Vec::with_capacity(logits.len());
    for (index, &logit) in logits.iter().enumerate() {
        let language = Language::from_model_index(index).expect("model label index");
        let probability = (logit - max).exp() / denominator;
        predictions.push((probability, language));
    }

    predictions.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.slug().cmp(b.1.slug())));
    Detection::from_predictions(predictions)
}
