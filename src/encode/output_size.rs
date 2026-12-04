//! Upper bounds on the bytes written by the JPEG encoders.

use crate::consts::{DCTSIZE, DCTSIZE2};
use crate::error::{Error, Result};
use crate::marker::{EXIF_ID, ICC_CHUNK_LEN, ICC_HEADER_LEN, SEGMENT_OVERHEAD, XMP_ID};
use crate::trellis_exact::RestartSpec;
use crate::types::Subsampling;

const MAX_HUFFMAN_BITS: u64 = 16;
const COEFFICIENT_BITS: u64 = i16::BITS as u64;
const BLOCK_BITS: u64 = DCTSIZE2 as u64 * (MAX_HUFFMAN_BITS + COEFFICIENT_BITS);

// The fixed scripts and the scan search emit at most two first AC bands and
// three one-bit AC refinements per component. Search trials do not reach the
// writer. There is one DC pass per component.
const MAX_AC_REFINEMENTS: u64 = 3;
const MAX_AC_SCANS: u64 = 2 + MAX_AC_REFINEMENTS;

// In sequential coding each Huffman symbol accounts for at least one
// coefficient slot, including ZRL and EOB. In progressive coding a coefficient
// can become nonzero only once. Budget additional bits for refinement of
// existing nonzero coefficients, repeated ZRLs, and one EOBRUN per block per AC
// scan. An EOBRUN carries at most 14 extra bits.
const AC_COEFFICIENTS: u64 = DCTSIZE2 as u64 - 1;
const PROGRESSIVE_BLOCK_BITS: u64 = BLOCK_BITS
    + AC_COEFFICIENTS * MAX_AC_REFINEMENTS
    + (AC_COEFFICIENTS / 16) * (1 + MAX_AC_REFINEMENTS) * MAX_HUFFMAN_BITS
    + MAX_AC_SCANS * (MAX_HUFFMAN_BITS + 14);

/// Size before EXIF, XMP, ICC and custom APP markers. Dimensions must have
/// passed `validate_dimensions`, so the geometry and byte counts fit in u64.
pub(super) fn image_bytes(
    width: u32,
    height: u32,
    sampling: Subsampling,
    progressive: bool,
    restart: RestartSpec,
) -> u64 {
    let (h_samp, v_samp) = sampling.luma_factors();
    let mcu_cols = width.div_ceil(DCTSIZE as u32 * u32::from(h_samp));
    let mcu_rows = height.div_ceil(DCTSIZE as u32 * u32::from(v_samp));
    let mcus = u64::from(mcu_cols) * u64::from(mcu_rows);
    let gray = sampling == Subsampling::Gray;
    let components = if gray { 1 } else { 3 };
    let table_pairs = if gray { 1 } else { 2 };
    let blocks = mcus * (u64::from(h_samp) * u64::from(v_samp) + components - 1);

    let (block_bits, scans, scan_mcus) = if progressive {
        // Single-component scans visit at most the padded number of blocks.
        let passes_per_component = 1 + MAX_AC_SCANS;
        (
            PROGRESSIVE_BLOCK_BITS,
            components * passes_per_component,
            blocks * passes_per_component,
        )
    } else {
        (BLOCK_BITS, 1, mcus)
    };

    // Interleaved scans and chroma scans have mcu_cols units per row. A luma
    // AC scan can have more. Use the smallest interval for a row-based DRI.
    let interval = restart.for_scan(mcu_cols as usize) as u64;
    let restarts = (scan_mcus - 1).checked_div(interval).unwrap_or(0);
    // Double the entropy bytes for 0xFF stuffing. Each scan end and restart
    // can add a padded byte (also stuffed), and each RST marker is two bytes.
    let entropy_bytes = (blocks * block_bits).div_ceil(8) * 2 + 2 * scans + 4 * restarts;

    let segment = SEGMENT_OVERHEAD as u64;
    let dqt = segment + 1 + 2 * DCTSIZE2 as u64; // 16-bit table
    let dht = segment + 1 + MAX_HUFFMAN_BITS + 256;
    let sof = 10 + 3 * components;
    let sos = 8 + 2 * components;
    let dri = if interval == 0 { 0 } else { 6 };
    let scan_dht = if progressive { dht } else { 0 };
    // SOI/EOI, JFIF (also covers the smaller Adobe marker), frame tables,
    // and scan headers with their possible table and restart definitions.
    4 + 18
        + sof
        + table_pairs * (dqt + 2 * dht)
        + dri
        + scans * (sos + dri + scan_dht)
        + entropy_bytes
}

pub(super) fn with_metadata(
    image_bytes: u64,
    exif: Option<&[u8]>,
    xmp: Option<&[u8]>,
    icc: Option<&[u8]>,
    custom: &[(u8, Vec<u8>)],
) -> Result<usize> {
    let mut total = usize::try_from(image_bytes).map_err(|_| Error::AllocationFailed)?;
    let mut add_segment_bytes = |payload: &[u8], overhead: usize| -> Result<()> {
        total = total
            .checked_add(payload.len())
            .and_then(|size| size.checked_add(overhead))
            .ok_or(Error::AllocationFailed)?;
        Ok(())
    };
    if let Some(exif) = exif {
        add_segment_bytes(exif, SEGMENT_OVERHEAD + EXIF_ID.len())?;
    }
    if let Some(xmp) = xmp {
        add_segment_bytes(xmp, SEGMENT_OVERHEAD + XMP_ID.len())?;
    }
    if let Some(icc) = icc {
        let chunks = icc.len().div_ceil(ICC_CHUNK_LEN);
        add_segment_bytes(icc, chunks * (SEGMENT_OVERHEAD + ICC_HEADER_LEN))?;
    }
    for (_, payload) in custom {
        add_segment_bytes(payload, SEGMENT_OVERHEAD)?;
    }
    if total > isize::MAX as usize {
        return Err(Error::AllocationFailed);
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progressive::{
        generate_mozjpeg_max_compression_generic_scans, generate_mozjpeg_max_compression_scans,
    };
    use crate::scan_optimize::{ScanSearchConfig, ScanSearchResult};
    use crate::types::ScanInfo;

    // The estimate budgets the emitted scripts, including all possible
    // scan-search winners. Guard the assumptions behind the entropy bound.
    #[test]
    fn output_size_covers_progressive_scan_scripts() {
        for components in [1, 3] {
            let mut scripts = vec![
                generate_mozjpeg_max_compression_scans(components),
                generate_mozjpeg_max_compression_generic_scans(components),
            ];
            let config = ScanSearchConfig::default();
            for luma_al in 0..=config.al_max_luma {
                for chroma_al in 0..=config.al_max_chroma {
                    for split in 0..=config.frequency_splits.len() {
                        let result = ScanSearchResult {
                            best_al_luma: luma_al,
                            best_al_chroma: chroma_al,
                            best_freq_split_luma: split,
                            best_freq_split_chroma: split,
                            interleave_chroma_dc: false,
                            scan_sizes: Vec::new(),
                        };
                        scripts.push(result.build_final_scans(components, &config));
                    }
                }
            }
            for script in scripts {
                for component in 0..components {
                    check_scan_budget(&script, component);
                }
            }
        }
    }

    fn check_scan_budget(script: &[ScanInfo], component: u8) {
        let mut dc = 0;
        let mut ac = 0;
        let mut first = [0; DCTSIZE2];
        let mut refinements = [0; DCTSIZE2];
        for scan in script {
            if !scan.component_index[..scan.comps_in_scan as usize].contains(&component) {
                continue;
            }
            if scan.is_dc_scan() {
                dc += 1;
                assert_eq!(scan.ah, 0);
            } else {
                ac += 1;
                let counts = if scan.ah == 0 {
                    &mut first
                } else {
                    &mut refinements
                };
                for count in &mut counts[scan.ss as usize..=scan.se as usize] {
                    *count += 1;
                }
            }
        }
        assert_eq!(dc, 1);
        assert!(ac <= MAX_AC_SCANS);
        assert!(first[1..].iter().all(|&count| count == 1));
        assert!(refinements.iter().all(|&count| count <= MAX_AC_REFINEMENTS));
    }
}
