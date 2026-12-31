#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![doc = include_str!("../README.md")]

mod language;
mod model;

pub use language::{Language, ParseLanguageError};

/// Source-language detection result.
///
/// Use [`Detection::language`] to read the top language and
/// [`Detection::top_languages`] to iterate over ranked probability/language
/// pairs. [`Detection::language`] returns [`None`] when the input is empty,
/// effectively whitespace only, or too short to build the model window.
///
/// ```
/// let detection = betlang::detect("fn main() { println!(\"hi\"); }");
///
/// assert_eq!(detection.language(), Some(betlang::Language::Rust));
/// ```
#[derive(Debug)]
pub struct Detection {
    predictions: [(f32, Language); Language::MODEL_LABEL_COUNT],
    len: usize,
}

impl Detection {
    /// Return the most likely detected language.
    ///
    /// Returns [`None`] when the input is empty, effectively whitespace only, or
    /// too short to build the model window.
    ///
    /// ```
    /// let detection = betlang::detect("fn main() { println!(\"hi\"); }");
    ///
    /// assert_eq!(detection.language(), Some(betlang::Language::Rust));
    /// ```
    pub fn language(&self) -> Option<Language> {
        self.predictions[..self.len]
            .first()
            .map(|(_, language)| *language)
    }

    /// Return detected languages sorted from most likely to least likely.
    ///
    /// The iterator yields `(probability, language)` pairs, one per model
    /// output language.
    ///
    /// ```
    /// let detection = betlang::detect("fn main() { println!(\"hi\"); }");
    /// let Some((probability, language)) = detection.top_languages().next() else {
    ///     panic!("expected a language prediction");
    /// };
    ///
    /// assert_eq!(language, betlang::Language::Rust);
    /// assert!(probability > 0.0);
    /// ```
    pub fn top_languages(&self) -> impl Iterator<Item = (f32, Language)> + '_ {
        self.predictions[..self.len].iter().copied()
    }

    pub(crate) fn empty() -> Self {
        Self {
            predictions: [(0.0, Language::Rust); Language::MODEL_LABEL_COUNT],
            len: 0,
        }
    }

    pub(crate) fn from_array(predictions: [(f32, Language); Language::MODEL_LABEL_COUNT]) -> Self {
        Self {
            predictions,
            len: Language::MODEL_LABEL_COUNT,
        }
    }
}

/// Detect the source language for bytes-like input.
///
/// Use [`Language::slug`] to read the model label slug. [`Detection::language`]
/// returns [`None`] when the input is empty, effectively whitespace only, or too
/// short to build the model window. The input may be a UTF-8 string, raw byte
/// slice, or another type that can be borrowed as bytes.
///
/// ```
/// let detection = betlang::detect("fn main() { println!(\"hi\"); }");
///
/// assert_eq!(detection.language(), Some(betlang::Language::Rust));
/// ```
pub fn detect(source: impl AsRef<[u8]>) -> Detection {
    model::detect(source.as_ref())
}
