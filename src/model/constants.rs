pub(crate) const MODEL_MAGIC: [u8; 8] = [0x4d, 0x53, 0x51, 0x32, 0x01, 0x00, 0x00, 0x00];

pub(crate) const MAGIKA_BEG_SIZE: usize = 1_024;
pub(crate) const MAGIKA_END_SIZE: usize = 1_024;
pub(crate) const MAGIKA_WINDOW_SIZE: usize = MAGIKA_BEG_SIZE + MAGIKA_END_SIZE;
pub(crate) const MAGIKA_BLOCK_SIZE: usize = 4_096;

// MSQ2 Winograd Monarch-Engram architecture constants. Must match the exported binary.
// Every channel dimension (24, 48, 128, 384, 96, 48) is a multiple of 8 for f32x8 SIMD,
// and EMB_BINS / ENGRAM_BINS are powers of two for branchless bitmask hashing.
pub(crate) const EMB_BINS: usize = 1_024;
pub(crate) const EMB_DIM: usize = 24;
pub(crate) const ENGRAM_BINS: usize = 1_024;
pub(crate) const ENGRAM_DIM: usize = 24;
pub(crate) const IN_DIM: usize = EMB_DIM + ENGRAM_DIM; // 48
pub(crate) const MAX_UNITS: usize = 2_048;

pub(crate) const STEM_KERNEL: usize = 3;
pub(crate) const STEM_POOL: usize = 4;
pub(crate) const D_MODEL: usize = 128;

pub(crate) const NUM_BLOCKS: usize = 3;
pub(crate) const BLOCK_DILATIONS: [usize; NUM_BLOCKS] = [1, 2, 1];
pub(crate) const DW_KERNEL: usize = 7;
pub(crate) const MONARCH_N: usize = 16;
pub(crate) const MONARCH_M: usize = 8;
pub(crate) const BLOCK0_POOL: usize = 2;

pub(crate) const POOLED: usize = D_MODEL * 3; // Mean + Max + AttentiveMean = 384
pub(crate) const DENSE: usize = 96;
pub(crate) const CLASSES: usize = 48;
pub(crate) const RMS_EPS: f32 = 1e-5;

// Tokenizer flag bits. Must match the Python trainer.
pub(crate) const WORD_MASK: u32 = 0x00FF_FFFF;
pub(crate) const PUNCT_FLAG: u32 = 0x1000_0000;
pub(crate) const INDENT_FLAG: u32 = 0x2000_0000;
pub(crate) const NUM_FLAG: u32 = 0x4000_0000;
pub(crate) const BRACKET_FLAG: u32 = 0x5000_0000;
