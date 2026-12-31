# Betlang

[![Crates.io](https://img.shields.io/crates/v/betlang.svg)](https://crates.io/crates/betlang)
[![Docs.rs](https://docs.rs/betlang/badge.svg)](https://docs.rs/betlang)

CPU source-language detection for code with a tiny 50kb model. Try it in browser [here](https://dioxuslabs.github.io/dioxus-code/#playground)

```toml
[dependencies]
betlang = "0.1.1"
```

```rust
let detection = betlang::detect("fn main() { println!(\"hi\"); }");

assert_eq!(detection.language(), Some(betlang::Language::Rust));
```

Use `betlang::detect(source)` for UTF-8 source strings or byte slices. It
returns a `Detection`; call `Detection::language()` to read the top language.
Call `Detection::top_languages()` when you need ranked probabilities.

## Supported Languages

Slugs parse through the standard `FromStr` implementation:

```rust
assert_eq!("rust".parse::<betlang::Language>(), Ok(betlang::Language::Rust));
```

`asm`, `batch`, `c`, `clojure`, `cmake`, `cobol`, `cpp`, `cs`, `css`, `dart`,
`dockerfile`, `elixir`, `erlang`, `gemfile`, `gemspec`, `go`, `gradle`,
`groovy`, `haskell`, `html`, `ini`, `java`, `javascript`, `json`, `julia`,
`kotlin`, `lisp`, `lua`, `markdown`, `objectivec`, `ocaml`, `perl`, `php`,
`powershell`, `python`, `r`, `ruby`, `rust`, `scala`, `shell`, `sql`, `swift`,
`toml`, `typescript`, `vba`, `verilog`, `xml`, `yaml`.

These are the model's 48 output labels. Runtime detections expose them
one-to-one with no label aggregation.

The confusion matrix uses the same labels:

![Betlang wordseq confusion](https://raw.githubusercontent.com/ealmloff/betlang/ee771279730cc12bc2c60ba4db34e38dd0b0ef9a/assets/confusion-overall.png)

## Model

The embedded model is `assets/magika/source-student-q4.bin`, a 22,602-byte
weights-only MSQ2 payload with SHA-256:

```text
31fff36d4d2b4785ed5bf4cd2caa3665d55b1de0657158d15c00a7fa90510158
```

Architecture: `msq2-bit2-monarch-engram-wino` (2-bit-plane `{-3,-1,+1,+3}`
weights, hashed bigram Engram memory, Winograd F(4,3) `k=3` stem, 2×
RMSNorm + depthwise conv + Monarch-2b SwiGLU blocks, and attentive pooling),
tokenizer version 3. On the 48-language held-out test split (17,898 files,
repo-disjoint) it reaches `test_fs_accuracy=0.9477` (`valid_fs_accuracy=0.9529`),
`macro_recall=0.9367`, and `test_teacher_parity=0.9585` (`valid_teacher_parity=0.9632`),
beating the prior 47,840-byte MSQ1 (`test_fs_accuracy=0.9421`, `test_teacher_parity=0.9494`)
at less than half the size and 3.2×–7.1× faster CPU latency. Probabilities are
calibrated: ambiguous inputs report split scores instead of a confident label.

See [MODEL_CARD.md](MODEL_CARD.md) for the training and evaluation summary.

## Performance

Betlang uses a fixed 4096-byte Magika window and pads runtime inference to the
same 2048-token shape used by evaluation. The model is loaded once per process
and then reused through a `OnceLock`.

Native CPU inference dispatches through `fearless_simd`. Benchmark entry points
are available through `cargo bench`. Current baseline numbers are tracked in
[BENCHMARKS.md](BENCHMARKS.md).

## License And Attribution

Betlang is licensed under MIT. The embedded student model was trained from
outputs of Google's Magika teacher model; Magika is published by Google under
Apache-2.0. Keep this attribution with redistributed model artifacts.

## Confusion By File Size

The shipped wordseq model is evaluated below on the held-out test split. Each
panel is a row-normalized confusion matrix for one file-size bucket: actual
labels are rows, predicted labels are columns, and the diagonal is correct
classification.

![Betlang wordseq confusion by file size](https://raw.githubusercontent.com/ealmloff/betlang/ee771279730cc12bc2c60ba4db34e38dd0b0ef9a/assets/confusion-by-size.png)
