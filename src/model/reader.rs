use super::embedded::MODEL_BYTES;

/// Exact IEEE-754 binary16 (f16) to binary32 (f32) conversion.
#[inline]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal f16 -> normal f32
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

pub(crate) fn read_f16_vec(cursor: &mut usize, count: usize) -> Vec<f32> {
    let bytes = &MODEL_BYTES[*cursor..*cursor + count * 2];
    *cursor += count * 2;
    let (chunks, remainder) = bytes.as_chunks::<2>();
    debug_assert!(remainder.is_empty());
    chunks
        .iter()
        .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
        .collect()
}

pub(crate) fn read_f16_array<const N: usize>(cursor: &mut usize) -> [f32; N] {
    let mut out = [0.0; N];
    let (chunks, remainder) = MODEL_BYTES[*cursor..*cursor + N * 2].as_chunks::<2>();
    debug_assert!(remainder.is_empty());
    for (value, bytes) in out.iter_mut().zip(chunks) {
        *value = f16_to_f32(u16::from_le_bytes(*bytes));
    }
    *cursor += N * 2;
    out
}

pub(crate) fn read_f32_array<const N: usize>(cursor: &mut usize) -> [f32; N] {
    let mut out = [0.0; N];
    let (chunks, remainder) = MODEL_BYTES[*cursor..*cursor + N * 4].as_chunks::<4>();
    debug_assert!(remainder.is_empty());
    for (value, bytes) in out.iter_mut().zip(chunks) {
        *value = f32::from_le_bytes(*bytes);
    }
    *cursor += N * 4;
    out
}

/// Read 2-bit-plane codes `{-3, -1, +1, +3}` (4 per byte, LSB first) for a `[rows, cols]`
/// tensor with per-column f16 scales (preceding the packed weights).
pub(crate) fn read_bit2_per_col(cursor: &mut usize, rows: usize, cols: usize) -> Box<[f32]> {
    let scales = read_f16_vec(cursor, cols);
    let count = rows * cols;
    let nbytes = count.div_ceil(4);
    let payload = &MODEL_BYTES[*cursor..*cursor + nbytes];
    *cursor += nbytes;

    const LUT: [f32; 4] = [-3.0, -1.0, 1.0, 3.0];
    let mut out = Vec::with_capacity(count);
    for &packed in payload {
        for shift in [0u32, 2, 4, 6] {
            if out.len() >= count {
                break;
            }
            let col = out.len() % cols;
            let code = ((packed >> shift) & 0x03) as usize;
            out.push(LUT[code] * scales[col]);
        }
    }
    out.into_boxed_slice()
}

/// Read 2-bit-plane codes `{-3, -1, +1, +3}` for `[rows, cols]` with externally supplied
/// per-row scales (length `rows`).
pub(crate) fn read_bit2_with_row_scales(
    cursor: &mut usize,
    rows: usize,
    cols: usize,
    scales: &[f32],
) -> Vec<f32> {
    debug_assert_eq!(scales.len(), rows);
    let count = rows * cols;
    let nbytes = count.div_ceil(4);
    let payload = &MODEL_BYTES[*cursor..*cursor + nbytes];
    *cursor += nbytes;

    const LUT: [f32; 4] = [-3.0, -1.0, 1.0, 3.0];
    let mut out = Vec::with_capacity(count);
    for &packed in payload {
        for shift in [0u32, 2, 4, 6] {
            if out.len() >= count {
                break;
            }
            let row = out.len() / cols;
            let code = ((packed >> shift) & 0x03) as usize;
            out.push(LUT[code] * scales[row]);
        }
    }
    out
}

/// Read signed int4 codes `[-7..+7]` (stored as `q + 8`, 2 per byte, lo nibble first)
/// for `[rows, cols]` with externally supplied per-row scales (length `rows`).
pub(crate) fn read_int4_with_row_scales(
    cursor: &mut usize,
    rows: usize,
    cols: usize,
    scales: &[f32],
) -> Vec<f32> {
    debug_assert_eq!(scales.len(), rows);
    let count = rows * cols;
    let nbytes = count.div_ceil(2);
    let payload = &MODEL_BYTES[*cursor..*cursor + nbytes];
    *cursor += nbytes;

    let mut out = Vec::with_capacity(count);
    for &packed in payload {
        if out.len() < count {
            let row = out.len() / cols;
            let lo = (packed & 0x0f) as i8 - 8;
            out.push(lo as f32 * scales[row]);
        }
        if out.len() < count {
            let row = out.len() / cols;
            let hi = (packed >> 4) as i8 - 8;
            out.push(hi as f32 * scales[row]);
        }
    }
    out
}
