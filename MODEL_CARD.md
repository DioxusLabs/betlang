# Betlang Model Card

## Artifact

- File: `assets/magika/source-student-q4.bin`
- Format: weights-only MSQ2 (`MSQ2\x01\x00\x00\x00`) quantized tensor payload
- Size: 46,202 bytes (1,638 bytes smaller than the prior 47,840-byte MSQ1 payload)
- SHA-256: `a6eb09102342efca2679aadda1ade1c747083da2e1229daf8cdd9b33eb6fd234`
- Architecture: `msq2-bit2-monarch-engram-wino` — 2-bit-plane `{-3,-1,+1,+3}`
  hash embedding (`1024×24`, `K=3`) + 2-bit hashed bigram Engram (`1024×24`,
  `K=2`, gated), `k=3` 2-bit stem conv (`48→128`, executed via Winograd F(4,3)
  fused with `SiLU` + `MaxPool(4)`), 3× `RMSNorm + DWConv(k=7, dil=[1,2,1]) +
  Monarch-2b SwiGLU` blocks (with `MaxPool(2)` after block 0), attentive
  mean/max/attn pooling (`384`), 2-bit dense (`384→96`), int4 output head (`96→48`)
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

Held-out repo-disjoint 48-language test split (69,513 train / 11,109 valid /
17,898 test files from `bigcode/the-stack-smol-xl`, public GitHub repos for
rare labels, and synthetic Markdown/YAML/INI/CMake calibration samples,
distilled from Magika v3.3 one-vs-all marginals with step-0 2-bit STE QAT and
WSD learning-rate schedule):

- `test_fs_accuracy=0.9106` (`valid_fs_accuracy=0.9437`)
- `macro_recall=0.9193` (`valid_macro_recall=0.9318`)
- `test_teacher_parity=0.9324` (`valid_teacher_parity=0.9669`)
- `test_teacher_bce=0.00966` (`valid_teacher_bce=0.00662`)
- Bare `- item` list mean max sigmoid: `0.318` (e.g. `- one`..`- five`: 55.2% YAML / 36.5% Markdown)

On the same corpus and matched ≤48 KB budget, the prior MSQ1 architecture
retrained from scratch reaches `test_fs_accuracy=0.8973`,
`macro_recall=0.8869`, `test_teacher_parity=0.9130`, and
`test_teacher_bce=0.01194`. MSQ2 improves test accuracy by +1.33%, macro recall
by +3.24%, teacher parity by +1.94%, and reduces teacher BCE by 19.1% while
using 1,638 fewer bytes and running 2.5× faster on short inputs.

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
