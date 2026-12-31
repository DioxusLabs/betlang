use super::constants::{MAGIKA_BEG_SIZE, MAGIKA_BLOCK_SIZE, MAGIKA_END_SIZE, MAGIKA_WINDOW_SIZE};

#[allow(clippy::large_enum_variant)]
pub(crate) enum TokenWindow<'a> {
    Borrowed(&'a [u8]),
    Full([u8; MAGIKA_WINDOW_SIZE]),
}

impl<'a> TokenWindow<'a> {
    #[inline]
    pub(crate) fn bytes(&self) -> &[u8] {
        match self {
            TokenWindow::Borrowed(slice) => slice,
            TokenWindow::Full(buf) => buf,
        }
    }
}

/// Build the (begin + end) byte window and its first padding boundary.
/// Mirrors `magika_features` in the trainer.
#[inline]
pub(crate) fn build_window(source: &[u8]) -> Option<TokenWindow<'_>> {
    if source.is_empty() {
        return None;
    }
    let block = source.len().min(MAGIKA_BLOCK_SIZE);
    let stripped_beg_full = source[..block].trim_ascii_start();
    if stripped_beg_full.len() < 8 {
        return None;
    }

    let beg_len = stripped_beg_full.len().min(MAGIKA_BEG_SIZE);
    if beg_len < MAGIKA_BEG_SIZE {
        return Some(TokenWindow::Borrowed(&stripped_beg_full[..beg_len]));
    }

    let stripped_end_full = source[source.len() - block..].trim_ascii_end();
    let end_len = stripped_end_full.len().min(MAGIKA_END_SIZE);
    if end_len < MAGIKA_END_SIZE {
        return Some(TokenWindow::Borrowed(&stripped_beg_full[..MAGIKA_BEG_SIZE]));
    }

    let mut buf = [0u8; MAGIKA_WINDOW_SIZE];
    buf[..MAGIKA_BEG_SIZE].copy_from_slice(&stripped_beg_full[..MAGIKA_BEG_SIZE]);
    let end_src = &stripped_end_full[stripped_end_full.len() - MAGIKA_END_SIZE..];
    buf[MAGIKA_BEG_SIZE..].copy_from_slice(end_src);
    Some(TokenWindow::Full(buf))
}
