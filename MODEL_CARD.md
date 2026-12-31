# Betlang Model Card

## Artifact

- File: `assets/magika/source-student-q4.bin`
- Format: weights-only MSQ2 (`MSQ2\x01\x00\x00\x00`) quantized tensor payload
- Size: 22,602 bytes (25,238 bytes / 52.8% smaller than the prior 47,840-byte MSQ1 payload)
- SHA-256: `31fff36d4d2b4785ed5bf4cd2caa3665d55b1de0657158d15c00a7fa90510158`
- Architecture: `msq2-bit2-monarch-engram-wino` — 2-bit-plane `{-3,-1,+1,+3}`
  hash embedding (`1024×16`, `K=3`) + 2-bit hashed bigram Engram (`512×16`,
  `K=2`, gated), `k=3` 2-bit stem conv (`32→96`, executed via Winograd F(4,3)
  fused with `SiLU` + `MaxPool(4)`), 2× `RMSNorm + DWConv(k=7, dil=[1,2]) +
  Monarch-2b(12×8) SwiGLU` blocks (with `MaxPool(2)` after block 0), attentive
  mean/max/attn pooling (`288`), 2-bit dense (`288→56`), int4 output head (`56→48`)
- Tokenizer: word-unit tokenizer version 3
- Output head: 48 model labels exposed one-to-one as public `Language` variants

## Intended Use

Betlang is intended for fast source-language detection on code snippets or
source files. It is suitable for routing files to syntax-aware tooling when a
best-effort content classifier is acceptable. It is not intended for security
decisions, malware classification, or legal identification of file provenance.

## Training Source

The student was originally trained from Google's Magika v3.3 teacher
predictions over a source-language corpus assembled from extension-suffixed
files (the `bigorig` split, extracted from a GitHub partial-clone blob index of
roughly 6,000 popular code repositories).

The shipped artifact is that model fine-tuned from its exported checkpoint on a
rebuilt public corpus (see `scripts/build_finetune_corpus.py`): per-language
samples from `bigcode/the-stack-smol-xl` and `bigcode/the-stack`, GitHub repo
files for labels absent from The Stack, and a small synthetic set targeting the
Markdown/YAML bare-list ambiguity reported in issue #5, including train-only
bare `- item` lists.

The fine-tune distills the same Magika v3.3 teacher one-vs-all: per-class
binary cross-entropy against the teacher's raw head-label marginals, plus a
hard term against the teacher argmax discounted by the teacher's in-head
probability mass. Unlike the original softmax distillation, this never
renormalizes away the probability mass the teacher assigns to labels outside
the 48-label head (such as `txt`), so inputs the teacher considers ambiguous
or out-of-scope train toward uniformly low logits and keep low softmax
confidence at inference.

The shipped run additionally self-distills from a ~2x larger intermediate
parent (`wordseq-b1536-k3-m2048-med-3conv-hidden`, 0.9492 test teacher parity)
trained on the same corpus with the same one-vs-all scheme; the parent's
per-class sigmoid marginals are cached with `scripts/cache_self_distill.py`
and added as a second BCE term.

The model distills teacher probabilities and filesystem-extension labels. It
does not contain original source files, but its labels and soft targets are
derived from the training corpus and Magika teacher.

## Evaluation

Held-out repo-disjoint 48-language test split (223,951 train / 11,109 valid /
17,898 test files from `bigcode/the-stack-smol-xl`, strictly repo-disjoint
public GitHub repos for rare/absent labels, and synthetic Markdown/YAML/INI/CMake
calibration samples, distilled from Magika v3.3 + a 1.2M FP32 `MSQ2Parent`
teacher with step-0 2-bit STE QAT and WSD learning-rate schedule):

- `test_fs_accuracy=0.9477` (`valid_fs_accuracy=0.9529`)
- `macro_recall=0.9367` (`valid_macro_recall=0.9372`)
- `test_teacher_parity=0.9585` (`valid_teacher_parity=0.9632`)
- `test_teacher_bce=0.00739` (`valid_teacher_bce=0.00679`)
- Bare `- item` list mean max sigmoid: `0.318`

On the exact same held-out test split, the prior shipped 47,840-byte MSQ1
artifact scores `test_fs_accuracy=0.9421` and `test_teacher_parity=0.9494`.
MSQ2 improves held-out test accuracy by +0.56% and teacher parity by +0.91%
while using 52.8% fewer bytes (22,602 B vs 47,840 B) and running 4.82× faster
on short inputs and 1.98× faster on full-window inputs.

Most remaining confusion sits on genuinely ambiguous pairs where the teacher
also splits its probability on the confused files: `c`/`cpp`,
`javascript`/`typescript`, `markdown`/`yaml`, `ini`/`toml`, `batch`/`shell`,
and `php`/`html`. Several other cells are corpus extension-label noise (for
example `.vb` files containing SQL dumps) where the teacher agrees with the
model on 80%+ of the confused files.

The README confusion matrix groups the same held-out split by file-size bucket.

## Known Weaknesses

- Very short inputs are intentionally rejected when fewer than eight
  non-whitespace bytes are available.
- Ambiguous snippets can put several languages close together even when a human
  can infer the language from file naming context. A bare `- item` list with no
  heading is valid YAML and valid Markdown; the model reports a split
  YAML/Markdown distribution for such inputs rather than picking one with
  certainty.
- The classifier uses content only. It does not inspect file names, extensions,
  shebangs outside the model window, repository metadata, or build-system
  context.
- Non-source formats are out of scope unless represented by a public
  source-language variant.

## Reproducibility

Training and evaluation scripts live under `scripts/`. The frozen recipe is
documented in `scripts/TRAINING.md`, including the expected external Magika
teacher assets, cache layout, training command, evaluation command, and
expected metrics.

The published crate package intentionally includes only the runtime model
artifact and user-facing docs. Training scripts and generated analysis files
remain repository artifacts.

## Attribution

The embedded student model was trained from outputs of Google's Magika teacher
model. Magika is published by Google under Apache-2.0. Betlang's source code is
MIT licensed; keep Magika attribution with redistributed model artifacts.
