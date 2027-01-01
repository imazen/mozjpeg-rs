//! JPEG encoder pipeline.
//!
//! This module provides two encoder types:
//!
//! - [`Encoder`]: Full-featured encoder with trellis quantization, progressive mode,
//!   and Huffman optimization. Batch encoding only.
//! - [`StreamingEncoder`]: Streaming-capable encoder without optimizations.
//!   Supports both batch and scanline-by-scanline encoding.
//!
//! Both implement the [`Encode`] trait for batch encoding.
//!
//! # Examples
//!
//! ```ignore
//! use mozjpeg_rs::{Encoder, Preset};
//!
//! // Full-featured batch encoding
//! let jpeg = Encoder::new(Preset::default())
//!     .quality(85)
//!     .encode_rgb(&pixels, width, height)?;
//!
//! // Streaming encoding (memory-efficient for large images)
//! let mut stream = Encoder::streaming()
//!     .quality(85)
//!     .start(width, height, file)?;
//! for row in scanlines.chunks(16) {
//!     stream.write_scanlines(row)?;
//! }
//! stream.finish()?;
//! ```

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::bitstream::BitWriter;
use crate::color::convert_rgb_to_ycbcr_c_compat;
use crate::consts::{DCTSIZE, DCTSIZE2, QuantTableIdx};
use crate::deringing::preprocess_deringing;
use crate::entropy::{EntropyEncoder, ProgressiveEncoder, ProgressiveSymbolCounter, SymbolCounter};
use crate::error::{Error, Result};
use crate::huffman::DerivedTable;
use crate::huffman::FrequencyCounter;
use crate::marker::MarkerWriter;
use crate::progressive::{
    generate_baseline_scan, generate_mozjpeg_max_compression_generic_scans,
    generate_mozjpeg_max_compression_scans,
};
use crate::quant::{RecipQuantTable, create_quant_tables, quantize_block_recip};
use crate::sample;
use crate::scan_optimize::{ScanSearchConfig, ScanSelector, generate_search_scans};
use crate::scan_trial::ScanTrialEncoder;
use crate::simd::SimdOps;
#[cfg(target_arch = "x86_64")]
use crate::simd::x86_64::entropy::SimdEntropyEncoder;
use crate::trellis::trellis_quantize_block;
use crate::trellis_exact::{
    ComponentGrid, ExactComponent, RestartSpec, StdHuffTables, fill_main_pass_dummies,
    run_exact_trellis,
};
use crate::types::{JpegColorSpace, Limits, PixelDensity, Preset, Subsampling, TrellisConfig};

pub(crate) mod helpers;
mod output_size;
mod streaming;

#[cfg(feature = "imgref")]
pub(crate) use helpers::MAX_DIMENSION;
pub(crate) use helpers::{
    create_components, create_std_ac_chroma_table, create_std_ac_luma_table,
    create_std_dc_chroma_table, create_std_dc_luma_table, create_ycbcr_components,
    natural_to_zigzag, run_dc_trellis_by_row, try_alloc_vec, try_alloc_vec_array,
    validate_dimensions, write_dht_marker, write_sos_marker,
};
pub use streaming::{EncodingStream, StreamingEncoder};

// ============================================================================
// Cancellation Support
// ============================================================================

/// Internal context for cancellation checking during encoding.
///
/// This is passed through the encoding pipeline to allow periodic
/// cancellation checks without function signature changes everywhere.
///
/// Implements [`enough::Stop`] so it can be used interchangeably with
/// any cooperative cancellation source.
#[derive(Clone, Copy)]
pub(crate) struct CancellationContext<'a> {
    /// Optional cancellation flag - if set to true, encoding should abort.
    pub cancel: Option<&'a AtomicBool>,
    /// Optional deadline - if current time exceeds this, encoding should abort.
    pub deadline: Option<Instant>,
}

impl<'a> CancellationContext<'a> {
    /// Create a context with no cancellation (always succeeds).
    #[allow(dead_code)]
    pub const fn none() -> Self {
        Self {
            cancel: None,
            deadline: None,
        }
    }

    /// Create a context from optional cancel flag and timeout.
    #[allow(dead_code)]
    pub fn new(cancel: Option<&'a AtomicBool>, timeout: Option<Duration>) -> Self {
        Self {
            cancel,
            deadline: timeout.map(|d| Instant::now() + d),
        }
    }

    /// Check if cancellation has been requested.
    ///
    /// Returns `Ok(())` if encoding should continue, or `Err` if cancelled/timed out.
    #[inline]
    pub fn check(&self) -> Result<()> {
        if let Some(c) = self.cancel
            && c.load(Ordering::Relaxed)
        {
            return Err(Error::Cancelled);
        }
        if let Some(d) = self.deadline
            && Instant::now() > d
        {
            return Err(Error::TimedOut);
        }
        Ok(())
    }

    /// Check cancellation every N iterations (to reduce overhead).
    ///
    /// Only performs the check when `iteration % interval == 0`.
    #[inline]
    #[allow(dead_code)]
    pub fn check_periodic(&self, iteration: usize, interval: usize) -> Result<()> {
        if iteration.is_multiple_of(interval) {
            self.check()
        } else {
            Ok(())
        }
    }
}

impl enough::Stop for CancellationContext<'_> {
    fn check(&self) -> std::result::Result<(), enough::StopReason> {
        if let Some(c) = self.cancel
            && c.load(Ordering::Relaxed)
        {
            return Err(enough::StopReason::Cancelled);
        }
        if let Some(d) = self.deadline
            && Instant::now() > d
        {
            return Err(enough::StopReason::TimedOut);
        }
        Ok(())
    }

    fn may_stop(&self) -> bool {
        self.cancel.is_some() || self.deadline.is_some()
    }
}

// ============================================================================
// Encode Trait (internal, for potential future streaming API)
// ============================================================================

/// Trait for JPEG encoding (batch mode).
///
/// Implemented by both [`Encoder`] and [`StreamingEncoder`].
#[allow(dead_code)]
pub trait Encode {
    /// Encode RGB image data to JPEG.
    ///
    /// # Arguments
    /// * `rgb_data` - RGB pixel data (3 bytes per pixel, row-major order)
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    fn encode_rgb(&self, rgb_data: &[u8], width: u32, height: u32) -> Result<Vec<u8>>;

    /// Encode grayscale image data to JPEG.
    ///
    /// # Arguments
    /// * `gray_data` - Grayscale pixel data (1 byte per pixel, row-major order)
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    fn encode_gray(&self, gray_data: &[u8], width: u32, height: u32) -> Result<Vec<u8>>;
}

/// JPEG encoder with configurable quality and features.
#[derive(Debug, Clone)]
pub struct Encoder {
    /// Quality level (1-100)
    quality: u8,
    /// Optional independent chroma quality (1-100). `None` means reuse
    /// [`Self::quality`] for the chrominance quant table (the
    /// historical behaviour, bit-identical to pre-PR callers).
    /// `Some(cq)` scales the chrominance base table by `cq`'s
    /// quality-scale factor while luma is scaled by `quality`.
    chroma_quality: Option<u8>,
    /// Enable progressive mode
    progressive: bool,
    /// Chroma subsampling mode
    subsampling: Subsampling,
    /// Color space color input is stored in (YCbCr or untransformed RGB)
    color_space: JpegColorSpace,
    /// Quantization table variant
    quant_table_idx: QuantTableIdx,
    /// Custom luminance quantization table (overrides quant_table_idx if set)
    custom_luma_qtable: Option<[u16; DCTSIZE2]>,
    /// Custom chrominance quantization table (overrides quant_table_idx if set)
    custom_chroma_qtable: Option<[u16; DCTSIZE2]>,
    /// Trellis quantization configuration
    trellis: TrellisConfig,
    /// Force baseline-compatible output
    force_baseline: bool,
    /// Optimize Huffman tables (requires 2-pass)
    optimize_huffman: bool,
    /// Enable overshoot deringing (reduces ringing on white backgrounds)
    overshoot_deringing: bool,
    /// Use C mozjpeg-compatible color conversion for exact parity.
    /// Produces bytewise-identical YCbCr values to C mozjpeg.
    /// Enabled by default; use `.fast_color()` for faster yuv crate (~40% faster, ±1 rounding).
    c_compat_color: bool,
    /// Optimize progressive scan configuration (tries multiple configs, picks smallest)
    optimize_scans: bool,
    /// Restart interval in MCUs (0 = disabled)
    restart_interval: u16,
    /// Restart interval in MCU *rows* (0 = disabled). Mutually exclusive
    /// with `restart_interval` — C `-restart N` vs `-restart NB`.
    restart_in_rows: u16,
    /// Whether `subsampling` was explicitly set (vs. a preset default).
    /// C's `-quality` handler only overrides sampling when `-sample` wasn't
    /// given (rdswitch.c), so exact mode needs the distinction.
    subsampling_explicit: bool,
    /// Pixel density for JFIF APP0 marker
    pixel_density: PixelDensity,
    /// EXIF data to embed (raw TIFF structure, without "Exif\0\0" header)
    exif_data: Option<Vec<u8>>,
    /// XMP packet to embed (raw XML/RDF, without the APP1 identifier)
    xmp_data: Option<Vec<u8>>,
    /// ICC color profile to embed (will be chunked into APP2 markers)
    icc_profile: Option<Vec<u8>>,
    /// Custom APP markers to embed (marker number 0-15, data)
    custom_markers: Vec<(u8, Vec<u8>)>,
    /// SIMD operations dispatch (detected once at construction)
    simd: SimdOps,
    /// Smoothing factor (0-100, 0 = disabled)
    /// Applies a weighted average filter to reduce fine-scale noise.
    /// Useful for converting dithered images (like GIFs) to JPEG.
    smoothing: u8,
    /// Resource limits (dimensions, memory, ICC size)
    limits: Limits,
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new(Preset::default())
    }
}

impl Encoder {
    /// Create an encoder with the specified preset.
    ///
    /// # Arguments
    ///
    /// * `preset` - Encoding preset (see [`Preset`] for details):
    ///   - [`BaselineFastest`](Preset::BaselineFastest): No optimizations, fastest encoding
    ///   - [`BaselineBalanced`](Preset::BaselineBalanced): Baseline with all optimizations
    ///   - [`ProgressiveBalanced`](Preset::ProgressiveBalanced): Progressive with optimizations (default)
    ///   - [`ProgressiveSmallest`](Preset::ProgressiveSmallest): Maximum compression
    ///
    /// # Preset Comparison
    ///
    /// | Preset | Time | Size | Best For |
    /// |--------|------|------|----------|
    /// | `BaselineFastest` | ~2ms | baseline | Real-time, thumbnails |
    /// | `BaselineBalanced` | ~7ms | -13% | Sequential playback |
    /// | `ProgressiveBalanced` | ~9ms | -13% | Web images (default) |
    /// | `ProgressiveSmallest` | ~21ms | -14% | Storage, archival |
    ///
    /// *Benchmarks: 512×512 Q75 image*
    ///
    /// # Example
    ///
    /// ```no_run
    /// use mozjpeg_rs::{Encoder, Preset};
    ///
    /// let pixels: Vec<u8> = vec![128; 256 * 256 * 3];
    ///
    /// // Default: progressive with good balance
    /// let jpeg = Encoder::new(Preset::default())
    ///     .quality(85)
    ///     .encode_rgb(&pixels, 256, 256)
    ///     .unwrap();
    ///
    /// // Fastest for real-time applications
    /// let jpeg = Encoder::new(Preset::BaselineFastest)
    ///     .quality(80)
    ///     .encode_rgb(&pixels, 256, 256)
    ///     .unwrap();
    ///
    /// // Maximum compression (matches C mozjpeg)
    /// let jpeg = Encoder::new(Preset::ProgressiveSmallest)
    ///     .quality(85)
    ///     .encode_rgb(&pixels, 256, 256)
    ///     .unwrap();
    /// ```
    pub fn new(preset: Preset) -> Self {
        match preset {
            Preset::BaselineFastest => Self::fastest(),
            Preset::BaselineBalanced => Self::baseline_optimized(),
            Preset::ProgressiveBalanced => Self::progressive_balanced(),
            Preset::ProgressiveSmallest => Self::max_compression(),
        }
    }

    /// Create an encoder with the most optimized baseline (non-progressive) settings.
    ///
    /// This is the recommended starting point for most use cases. It produces
    /// sequential (non-progressive) JPEGs with all mozjpeg optimizations enabled:
    /// trellis quantization, Huffman optimization, and overshoot deringing.
    ///
    /// # Default Settings
    ///
    /// | Setting | Value | Notes |
    /// |---------|-------|-------|
    /// | quality | 75 | Good balance of size/quality |
    /// | progressive | **false** | Sequential baseline JPEG |
    /// | optimize_scans | **false** | N/A for baseline mode |
    /// | subsampling | 4:2:0 | Standard chroma subsampling |
    /// | trellis | **enabled** | AC + DC trellis quantization |
    /// | optimize_huffman | **true** | 2-pass for optimal Huffman tables |
    /// | overshoot_deringing | **true** | Reduces ringing on hard edges |
    /// | quant_tables | ImageMagick | Same as C mozjpeg default |
    /// | force_baseline | false | Allows 16-bit DQT at very low Q |
    ///
    /// # Comparison with C mozjpeg
    ///
    /// **Important:** This differs from C mozjpeg's `jpeg_set_defaults()`!
    ///
    /// C mozjpeg uses `JCP_MAX_COMPRESSION` profile by default, which enables
    /// progressive mode and optimize_scans. This produces ~20% smaller files
    /// but with slower encoding and progressive rendering.
    ///
    /// | Setting | `baseline_optimized()` | C mozjpeg default |
    /// |---------|------------------------|-------------------|
    /// | progressive | **false** | true |
    /// | optimize_scans | **false** | true |
    /// | trellis | true | true |
    /// | deringing | true | true |
    ///
    /// To match C mozjpeg's default behavior, use [`max_compression()`](Self::max_compression).
    ///
    /// # Example
    ///
    /// ```no_run
    /// use mozjpeg_rs::Encoder;
    ///
    /// let pixels: Vec<u8> = vec![128; 256 * 256 * 3];
    /// let jpeg = Encoder::baseline_optimized()
    ///     .quality(85)
    ///     .encode_rgb(&pixels, 256, 256)
    ///     .unwrap();
    /// ```
    pub fn baseline_optimized() -> Self {
        Self {
            quality: 75,
            progressive: false,
            subsampling: Subsampling::S420,
            color_space: JpegColorSpace::YCbCr,
            quant_table_idx: QuantTableIdx::ImageMagick,
            chroma_quality: None,
            custom_luma_qtable: None,
            custom_chroma_qtable: None,
            trellis: TrellisConfig::default(),
            force_baseline: false,
            optimize_huffman: true,
            overshoot_deringing: true,
            c_compat_color: true,
            optimize_scans: false,
            restart_interval: 0,
            restart_in_rows: 0,
            subsampling_explicit: false,
            pixel_density: PixelDensity::default(),
            exif_data: None,
            xmp_data: None,
            icc_profile: None,
            custom_markers: Vec::new(),
            simd: SimdOps::detect(),
            smoothing: 0,
            limits: Limits::none(),
        }
    }

    /// Create encoder with maximum compression (matches C mozjpeg defaults).
    ///
    /// This matches the `JCP_MAX_COMPRESSION` profile used by C mozjpeg's
    /// `jpeg_set_defaults()` and the `mozjpeg` crate.
    ///
    /// # Settings (differences from `new()` in **bold**)
    ///
    /// | Setting | Value | Notes |
    /// |---------|-------|-------|
    /// | quality | 75 | Same as `new()` |
    /// | progressive | **true** | Multi-scan progressive JPEG |
    /// | optimize_scans | **true** | Tries multiple scan configs |
    /// | subsampling | 4:2:0 | Same as `new()` |
    /// | trellis | enabled | Same as `new()` |
    /// | optimize_huffman | true | Same as `new()` |
    /// | overshoot_deringing | true | Same as `new()` |
    ///
    /// # File Size Comparison
    ///
    /// Typical results at Q75 (256×256 image):
    /// - `Encoder::baseline_optimized()`: ~650 bytes (baseline)
    /// - `Encoder::max_compression()`: ~520 bytes (**~20% smaller**)
    ///
    /// # Example
    ///
    /// ```no_run
    /// use mozjpeg_rs::Encoder;
    ///
    /// // Match C mozjpeg's default compression
    /// let pixels: Vec<u8> = vec![128; 256 * 256 * 3];
    /// let jpeg = Encoder::max_compression()
    ///     .quality(85)
    ///     .encode_rgb(&pixels, 256, 256)
    ///     .unwrap();
    /// ```
    pub fn max_compression() -> Self {
        Self {
            quality: 75,
            progressive: true,
            subsampling: Subsampling::S420,
            color_space: JpegColorSpace::YCbCr,
            quant_table_idx: QuantTableIdx::ImageMagick,
            chroma_quality: None,
            custom_luma_qtable: None,
            custom_chroma_qtable: None,
            trellis: TrellisConfig::default(),
            force_baseline: false,
            optimize_huffman: true,
            overshoot_deringing: true,
            c_compat_color: true,
            optimize_scans: true,
            restart_interval: 0,
            restart_in_rows: 0,
            subsampling_explicit: false,
            pixel_density: PixelDensity::default(),
            exif_data: None,
            xmp_data: None,
            icc_profile: None,
            custom_markers: Vec::new(),
            simd: SimdOps::detect(),
            smoothing: 0,
            limits: Limits::none(),
        }
    }

    /// Create encoder with progressive mode and all optimizations except optimize_scans.
    ///
    /// This is the **recommended default** for most use cases. It provides:
    /// - Progressive rendering (blurry-to-sharp loading)
    /// - All mozjpeg optimizations (trellis, Huffman, deringing)
    /// - Good balance between file size and encoding speed
    ///
    /// # Settings
    ///
    /// | Setting | Value | Notes |
    /// |---------|-------|-------|
    /// | progressive | **true** | Multi-scan progressive JPEG |
    /// | optimize_scans | **false** | Uses fixed 9-scan config |
    /// | trellis | enabled | AC + DC trellis quantization |
    /// | optimize_huffman | true | 2-pass for optimal tables |
    /// | overshoot_deringing | true | Reduces ringing on hard edges |
    ///
    /// # vs `max_compression()`
    ///
    /// This preset omits `optimize_scans` which:
    /// - Saves ~100% encoding time (9ms vs 21ms at 512×512)
    /// - Loses only ~1% file size reduction
    ///
    /// Use `max_compression()` only when file size is critical.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use mozjpeg_rs::Encoder;
    ///
    /// let pixels: Vec<u8> = vec![128; 256 * 256 * 3];
    /// let jpeg = Encoder::progressive_balanced()
    ///     .quality(85)
    ///     .encode_rgb(&pixels, 256, 256)
    ///     .unwrap();
    /// ```
    pub fn progressive_balanced() -> Self {
        Self {
            quality: 75,
            progressive: true,
            subsampling: Subsampling::S420,
            color_space: JpegColorSpace::YCbCr,
            quant_table_idx: QuantTableIdx::ImageMagick,
            chroma_quality: None,
            custom_luma_qtable: None,
            custom_chroma_qtable: None,
            trellis: TrellisConfig::default(),
            force_baseline: false,
            optimize_huffman: true,
            overshoot_deringing: true,
            c_compat_color: true,
            optimize_scans: false, // Key difference from max_compression()
            restart_interval: 0,
            restart_in_rows: 0,
            subsampling_explicit: false,
            pixel_density: PixelDensity::default(),
            exif_data: None,
            xmp_data: None,
            icc_profile: None,
            custom_markers: Vec::new(),
            simd: SimdOps::detect(),
            smoothing: 0,
            limits: Limits::none(),
        }
    }

    /// Create encoder with fastest settings (libjpeg-turbo compatible).
    ///
    /// Disables all mozjpeg-specific optimizations for maximum encoding speed.
    /// Output is compatible with standard libjpeg/libjpeg-turbo.
    ///
    /// # Settings (differences from `new()` in **bold**)
    ///
    /// | Setting | Value | Notes |
    /// |---------|-------|-------|
    /// | quality | 75 | Same as `new()` |
    /// | progressive | false | Same as `new()` |
    /// | trellis | **disabled** | No trellis quantization |
    /// | optimize_huffman | **false** | Uses default Huffman tables |
    /// | overshoot_deringing | **false** | No deringing filter |
    /// | force_baseline | **true** | 8-bit DQT only |
    ///
    /// # Performance
    ///
    /// Encoding is ~4-10x faster than `new()`, but files are ~10-20% larger.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use mozjpeg_rs::Encoder;
    ///
    /// // Fast encoding for real-time applications
    /// let pixels: Vec<u8> = vec![128; 256 * 256 * 3];
    /// let jpeg = Encoder::fastest()
    ///     .quality(80)
    ///     .encode_rgb(&pixels, 256, 256)
    ///     .unwrap();
    /// ```
    pub fn fastest() -> Self {
        Self {
            quality: 75,
            progressive: false,
            subsampling: Subsampling::S420,
            color_space: JpegColorSpace::YCbCr,
            quant_table_idx: QuantTableIdx::ImageMagick,
            chroma_quality: None,
            custom_luma_qtable: None,
            custom_chroma_qtable: None,
            trellis: TrellisConfig::disabled(),
            force_baseline: true,
            optimize_huffman: false,
            overshoot_deringing: false,
            c_compat_color: true,
            optimize_scans: false,
            restart_interval: 0,
            restart_in_rows: 0,
            subsampling_explicit: false,
            pixel_density: PixelDensity::default(),
            exif_data: None,
            xmp_data: None,
            icc_profile: None,
            custom_markers: Vec::new(),
            simd: SimdOps::detect(),
            smoothing: 0,
            limits: Limits::none(),
        }
    }

    /// Set quality level (1-100).
    ///
    /// Higher values produce larger, higher-quality images.
    pub fn quality(mut self, quality: u8) -> Self {
        self.quality = quality.clamp(1, 100);
        self
    }

    /// Set an independent chroma quality (1-100).
    ///
    /// `None` (the default) uses [`Self::quality`] for both luma and
    /// chroma quant tables — bit-identical to pre-PR behaviour.
    /// `Some(cq)` scales the chrominance base table with `cq`'s
    /// quality-scale factor while luma continues to use
    /// [`Self::quality`].
    ///
    /// Typical uses:
    /// - Flat-chroma photos: `chroma_quality(Some(quality - 15))`
    ///   drops ~10-15% bytes with imperceptible chroma degradation.
    /// - Analyzer-driven (e.g. `evalchroma::adjust_sampling().chroma_quality`):
    ///   pass the analyzer's recommendation directly.
    ///
    /// Grayscale encodes ignore this setting. Clamped to 1..=100.
    ///
    /// *Hidden from rustdoc while the surface is experimental and
    /// downstream calibration is ongoing. The API is stable and
    /// tested, but semantics may tighten before the setter is
    /// promoted to public documentation.*
    #[doc(hidden)]
    pub fn chroma_quality(mut self, chroma_quality: Option<u8>) -> Self {
        self.chroma_quality = chroma_quality.map(|q| q.clamp(1, 100));
        self
    }

    /// Returns the configured independent chroma quality, or `None`
    /// when the encoder should use [`Self::quality`] for both tables.
    #[doc(hidden)]
    pub fn get_chroma_quality(&self) -> Option<u8> {
        self.chroma_quality
    }

    /// Enable or disable progressive mode.
    pub fn progressive(mut self, enable: bool) -> Self {
        self.progressive = enable;
        self
    }

    /// Set chroma subsampling mode.
    pub fn subsampling(mut self, mode: Subsampling) -> Self {
        self.subsampling = mode;
        self.subsampling_explicit = true;
        self
    }

    /// Set the color space color input is stored in.
    ///
    /// [`JpegColorSpace::YCbCr`] (default) converts to YCbCr and applies
    /// [`subsampling`](Self::subsampling). [`JpegColorSpace::Rgb`] stores
    /// R, G and B without a color transform — always 4:4:4, every channel
    /// quantized with the luma table — for data whose channels must stay
    /// independent. In RGB mode the `subsampling` setting (other than
    /// [`Subsampling::Gray`], which is rejected as contradictory),
    /// `chroma_quality` and [`custom_chroma_qtable`](Self::custom_chroma_qtable)
    /// have no effect.
    ///
    /// Applies to [`encode_rgb`](Self::encode_rgb),
    /// [`encode_rgba`](Self::encode_rgba) and their variants. Grayscale input
    /// is always encoded as grayscale, and the pre-converted
    /// [`encode_ycbcr_planar`](Self::encode_ycbcr_planar) input cannot be
    /// stored as RGB (encoding returns [`Error::UnsupportedFeature`]).
    ///
    /// # Example
    ///
    /// ```
    /// use mozjpeg_rs::{Encoder, JpegColorSpace, Preset};
    ///
    /// let pixels = vec![0u8; 16 * 16 * 3];
    /// let jpeg = Encoder::new(Preset::default())
    ///     .quality(90)
    ///     .color_space(JpegColorSpace::Rgb)
    ///     .encode_rgb(&pixels, 16, 16)?;
    /// # Ok::<(), mozjpeg_rs::Error>(())
    /// ```
    pub fn color_space(mut self, color_space: JpegColorSpace) -> Self {
        self.color_space = color_space;
        self
    }

    /// Set quantization table variant.
    pub fn quant_tables(mut self, idx: QuantTableIdx) -> Self {
        self.quant_table_idx = idx;
        self
    }

    /// Configure trellis quantization.
    pub fn trellis(mut self, config: TrellisConfig) -> Self {
        self.trellis = config;
        self
    }

    /// Force baseline-compatible output.
    pub fn force_baseline(mut self, enable: bool) -> Self {
        self.force_baseline = enable;
        self
    }

    /// Enable Huffman table optimization.
    pub fn optimize_huffman(mut self, enable: bool) -> Self {
        self.optimize_huffman = enable;
        self
    }

    /// Enable overshoot deringing.
    ///
    /// Reduces visible ringing artifacts near hard edges, especially on white
    /// backgrounds. Works by allowing encoded values to "overshoot" above 255
    /// (which will clamp back to 255 when decoded) to create smoother waveforms.
    ///
    /// This is a mozjpeg-specific feature that can improve visual quality at
    /// minimal file size cost. Enabled by default.
    pub fn overshoot_deringing(mut self, enable: bool) -> Self {
        self.overshoot_deringing = enable;
        self
    }

    /// Use faster color conversion with the `yuv` crate.
    ///
    /// - `fast_color(true)` — ~40% faster RGB→YCbCr using the `yuv` crate (±1 rounding vs C mozjpeg)
    /// - `fast_color(false)` — exact C mozjpeg parity, bytewise identical output (default)
    ///
    /// The ±1 rounding differences are invisible in decoded images but may cause
    /// slightly different file sizes (typically <1% for baseline mode).
    ///
    /// # Example
    ///
    /// ```
    /// use mozjpeg_rs::{Encoder, Preset};
    ///
    /// // Faster color conversion
    /// let encoder = Encoder::new(Preset::default()).quality(85).fast_color(true);
    ///
    /// // Exact C mozjpeg parity (default, explicit)
    /// let encoder = Encoder::new(Preset::default()).quality(85).fast_color(false);
    /// ```
    #[cfg(feature = "fast-yuv")]
    pub fn fast_color(mut self, enable: bool) -> Self {
        self.c_compat_color = !enable;
        self
    }

    /// Legacy API for color conversion mode.
    ///
    /// **Deprecated:** Use [`fast_color()`](Self::fast_color) instead.
    /// - `c_compat_color(true)` = `fast_color(false)` (exact C parity)
    /// - `c_compat_color(false)` = `fast_color(true)` (faster yuv crate)
    #[deprecated(since = "0.7.0", note = "Use fast_color() instead")]
    pub fn c_compat_color(mut self, enable: bool) -> Self {
        self.c_compat_color = enable;
        self
    }

    /// Override SIMD operations dispatch for testing alternative DCT implementations.
    ///
    /// The default dispatch selects the best available i32-based DCT. Use this to
    /// test experimental paths like `SimdOps::avx2_i16()` (x86_64 only, so this is
    /// deliberately not an intra-doc link — it does not resolve on other targets),
    /// which uses 16-bit packed SIMD and is vulnerable to overflow with
    /// [`overshoot_deringing`](Self::overshoot_deringing) enabled
    /// (see [mozilla/mozjpeg#453](https://github.com/mozilla/mozjpeg/pull/453)).
    ///
    /// Test patterns for this bug are in the codec-corpus at
    /// `imageflow/test_inputs/dct_overflow_patterns/`.
    pub fn simd_ops(mut self, ops: SimdOps) -> Self {
        self.simd = ops;
        self
    }

    /// Enable or disable scan optimization for progressive mode.
    ///
    /// When enabled, the encoder tries multiple scan configurations and
    /// picks the one that produces the smallest output. This can improve
    /// compression by 1-3% but increases encoding time.
    ///
    /// Only has effect when progressive mode is enabled.
    pub fn optimize_scans(mut self, enable: bool) -> Self {
        self.optimize_scans = enable;
        self
    }

    /// Set input smoothing factor (0-100).
    ///
    /// Applies a weighted average filter to reduce fine-scale noise in the
    /// input image before encoding. This is particularly useful for converting
    /// dithered images (like GIFs) to JPEG.
    ///
    /// - 0 = disabled (default)
    /// - 10-50 = recommended for dithered images
    /// - Higher values = more smoothing (may blur the image)
    ///
    /// # Example
    /// ```
    /// use mozjpeg_rs::Encoder;
    ///
    /// // Convert a dithered GIF to JPEG with smoothing
    /// let encoder = Encoder::baseline_optimized()
    ///     .quality(85)
    ///     .smoothing(30);
    /// ```
    pub fn smoothing(mut self, factor: u8) -> Self {
        self.smoothing = factor.min(100);
        self
    }

    /// Set restart interval in MCUs.
    ///
    /// Restart markers are inserted every N MCUs, which can help with
    /// error recovery and parallel decoding. Set to 0 to disable (default).
    ///
    /// Common values: 0 (disabled), or image width in MCUs for row-by-row restarts.
    ///
    /// Equivalent to C mozjpeg `-restart NB`. Mutually exclusive with
    /// [`restart_interval_rows`](Self::restart_interval_rows) — setting one
    /// clears the other (cjpeg semantics).
    pub fn restart_interval(mut self, interval: u16) -> Self {
        self.restart_interval = interval;
        self.restart_in_rows = 0;
        self
    }

    /// Set restart interval in MCU *rows*.
    ///
    /// Restart markers are inserted every N rows of MCUs. Equivalent to C
    /// mozjpeg `-restart N` (no `B` suffix): the actual marker interval is
    /// converted per scan via that scan's `MCUs_per_row`, so
    /// single-component progressive scans restart at a different cadence
    /// than interleaved scans. Mutually exclusive with
    /// [`restart_interval`](Self::restart_interval) — setting one clears
    /// the other (cjpeg semantics).
    pub fn restart_interval_rows(mut self, rows: u16) -> Self {
        self.restart_in_rows = rows;
        self.restart_interval = 0;
        self
    }

    /// Set EXIF data to embed in the JPEG.
    ///
    /// # Arguments
    /// * `data` - Raw EXIF data (TIFF structure). The "Exif\0\0" header
    ///   will be added automatically.
    ///
    /// Pass empty or call without this method to omit EXIF data.
    pub fn exif_data(mut self, data: Vec<u8>) -> Self {
        self.exif_data = if data.is_empty() { None } else { Some(data) };
        self
    }

    /// Set XMP metadata to embed in the JPEG.
    ///
    /// # Arguments
    /// * `data` - Raw XMP packet (XML/RDF). The
    ///   `"http://ns.adobe.com/xap/1.0/\0"` identifier is added automatically,
    ///   and the packet is emitted in an APP1 marker after the EXIF APP1.
    ///
    /// Extended XMP (the multi-segment `xmpNote:` scheme for packets over
    /// ~64KB) is not supported: the packet must fit in a single APP1
    /// segment, and oversized payloads are rejected at encode time.
    ///
    /// Pass empty or call without this method to omit XMP data.
    ///
    /// # Example
    /// ```
    /// use mozjpeg_rs::Encoder;
    ///
    /// let xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"/></x:xmpmeta>"#;
    /// let encoder = Encoder::baseline_optimized().xmp_data(xmp.to_vec());
    /// ```
    pub fn xmp_data(mut self, data: Vec<u8>) -> Self {
        self.xmp_data = if data.is_empty() { None } else { Some(data) };
        self
    }

    /// Set pixel density for the JFIF APP0 marker.
    ///
    /// This specifies the physical pixel density (DPI/DPC) or aspect ratio.
    /// Note that most software ignores JFIF density in favor of EXIF metadata.
    ///
    /// # Example
    /// ```
    /// use mozjpeg_rs::{Encoder, PixelDensity};
    ///
    /// let encoder = Encoder::baseline_optimized()
    ///     .pixel_density(PixelDensity::dpi(300, 300)); // 300 DPI
    /// ```
    pub fn pixel_density(mut self, density: PixelDensity) -> Self {
        self.pixel_density = density;
        self
    }

    /// Set ICC color profile to embed.
    ///
    /// The profile will be embedded in APP2 markers with the standard
    /// "ICC_PROFILE" identifier. Large profiles are automatically chunked.
    ///
    /// # Arguments
    /// * `profile` - Raw ICC profile data
    pub fn icc_profile(mut self, profile: Vec<u8>) -> Self {
        self.icc_profile = if profile.is_empty() {
            None
        } else {
            Some(profile)
        };
        self
    }

    /// Add a custom APP marker.
    ///
    /// # Arguments
    /// * `app_num` - APP marker number (0-15, e.g., 1 for EXIF, 2 for ICC)
    /// * `data` - Raw marker data (including any identifier prefix)
    ///
    /// Multiple markers with the same number are allowed.
    /// Markers are written in the order they are added.
    pub fn add_marker(mut self, app_num: u8, data: Vec<u8>) -> Self {
        if app_num <= 15 && !data.is_empty() {
            self.custom_markers.push((app_num, data));
        }
        self
    }

    /// Set custom luminance quantization table.
    ///
    /// This overrides the table selected by `quant_tables()`.
    /// Values should be in natural (row-major) order, not zigzag.
    ///
    /// # Arguments
    /// * `table` - 64 quantization values (quality scaling still applies)
    pub fn custom_luma_qtable(mut self, table: [u16; DCTSIZE2]) -> Self {
        self.custom_luma_qtable = Some(table);
        self
    }

    /// Set custom chrominance quantization table.
    ///
    /// This overrides the table selected by `quant_tables()`.
    /// Values should be in natural (row-major) order, not zigzag.
    ///
    /// # Arguments
    /// * `table` - 64 quantization values (quality scaling still applies)
    pub fn custom_chroma_qtable(mut self, table: [u16; DCTSIZE2]) -> Self {
        self.custom_chroma_qtable = Some(table);
        self
    }

    // =========================================================================
    // Resource Limits
    // =========================================================================

    /// Set resource limits for the encoder.
    ///
    /// Limits can restrict:
    /// - Maximum image width and height
    /// - Maximum pixel count (width × height)
    /// - Maximum estimated memory allocation
    /// - Maximum ICC profile size
    /// - Maximum EXIF payload size
    /// - Maximum combined size of the custom APP markers
    ///
    /// Every limit is off by default. All of them are checked at the start of
    /// each `encode_*` call, before any color conversion, DCT or trellis work.
    ///
    /// # Example
    /// ```
    /// use mozjpeg_rs::{Encoder, Preset, Limits};
    ///
    /// let limits = Limits::default()
    ///     .max_width(4096)
    ///     .max_height(4096)
    ///     .max_pixel_count(16_000_000)
    ///     .max_alloc_bytes(100 * 1024 * 1024);
    ///
    /// let encoder = Encoder::new(Preset::default())
    ///     .limits(limits);
    /// ```
    pub fn limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Check all resource limits before encoding.
    ///
    /// # Arguments
    /// * `width` - Image width
    /// * `height` - Image height
    /// * `is_gray` - True for grayscale images (affects memory estimate)
    // Extra live staging bytes allocated by `encode_rgb` / `encode_rgb_with_stop`
    // beyond the base resource estimate (the converted gray plane under
    // `Subsampling::Gray`, plus any live input-smoothing buffer).
    fn rgb_staging_extra(&self, width: u32, height: u32) -> usize {
        let w = width as usize;
        let h = height as usize;
        let pixels = w.saturating_mul(h);
        let is_gray = self.subsampling == Subsampling::Gray;
        let mut extra = if is_gray { pixels } else { 0 };
        if self.smoothing > 0 {
            if self.exact_mode() {
                if is_gray {
                    let bw = w.div_ceil(DCTSIZE).saturating_mul(DCTSIZE);
                    let bh = h.div_ceil(DCTSIZE).saturating_mul(DCTSIZE);
                    extra = extra.saturating_add(bw.saturating_mul(bh));
                }
            } else {
                extra = extra.saturating_add(pixels.saturating_mul(3));
            }
        }
        extra
    }

    fn check_limits(&self, width: u32, height: u32, is_gray: bool) -> Result<()> {
        self.check_limits_with_staging(width, height, is_gray, 0)
    }

    fn check_limits_with_staging(
        &self,
        width: u32,
        height: u32,
        is_gray: bool,
        extra_staging_bytes: usize,
    ) -> Result<()> {
        let limits = &self.limits;

        // Check dimension limits
        if (limits.max_width > 0 && width > limits.max_width)
            || (limits.max_height > 0 && height > limits.max_height)
        {
            return Err(Error::DimensionLimitExceeded {
                width,
                height,
                max_width: limits.max_width,
                max_height: limits.max_height,
            });
        }

        // Check pixel count limit
        if limits.max_pixel_count > 0 {
            let pixel_count = width as u64 * height as u64;
            if pixel_count > limits.max_pixel_count {
                return Err(Error::PixelCountExceeded {
                    pixel_count,
                    limit: limits.max_pixel_count,
                });
            }
        }

        // Check allocation limit
        if limits.max_alloc_bytes > 0 {
            let estimate = if is_gray {
                self.estimate_resources_gray(width, height)
            } else {
                self.estimate_resources(width, height)
            };
            let peak = estimate
                .peak_memory_bytes
                .saturating_add(extra_staging_bytes);
            if peak > limits.max_alloc_bytes {
                return Err(Error::AllocationLimitExceeded {
                    estimated: peak,
                    limit: limits.max_alloc_bytes,
                });
            }
        }

        // Check ICC profile size limit
        if limits.max_icc_profile_bytes > 0
            && let Some(ref icc) = self.icc_profile
            && icc.len() > limits.max_icc_profile_bytes
        {
            return Err(Error::IccProfileTooLarge {
                size: icc.len(),
                limit: limits.max_icc_profile_bytes,
            });
        }

        // Check EXIF payload size limit
        if limits.max_exif_bytes > 0
            && let Some(ref exif) = self.exif_data
            && exif.len() > limits.max_exif_bytes
        {
            return Err(Error::ExifDataTooLarge {
                size: exif.len(),
                limit: limits.max_exif_bytes,
            });
        }

        // Check combined APP marker size limit (custom markers + XMP)
        if limits.max_marker_bytes > 0 {
            let xmp_len = self.xmp_data.as_ref().map_or(0, Vec::len);
            let total: usize = self
                .custom_markers
                .iter()
                .map(|(_, data)| data.len())
                .sum::<usize>()
                + xmp_len;
            if total > limits.max_marker_bytes {
                return Err(Error::MarkerDataTooLarge {
                    size: total,
                    limit: limits.max_marker_bytes,
                });
            }
        }

        Ok(())
    }

    // =========================================================================
    // Aliases for rimage/CLI-style naming
    // =========================================================================

    /// Set baseline mode (opposite of progressive).
    ///
    /// When `true`, produces a sequential JPEG (non-progressive).
    /// This is equivalent to `progressive(false)`.
    ///
    /// # Example
    /// ```
    /// use mozjpeg_rs::Encoder;
    ///
    /// // These are equivalent:
    /// let enc1 = Encoder::baseline_optimized().baseline(true);
    /// let enc2 = Encoder::baseline_optimized().progressive(false);
    /// ```
    #[inline]
    pub fn baseline(self, enable: bool) -> Self {
        self.progressive(!enable)
    }

    /// Enable or disable Huffman coding optimization.
    ///
    /// Alias for [`optimize_huffman()`](Self::optimize_huffman).
    /// This name matches mozjpeg's CLI flag naming.
    #[inline]
    pub fn optimize_coding(self, enable: bool) -> Self {
        self.optimize_huffman(enable)
    }

    /// Set chroma subsampling mode.
    ///
    /// Alias for [`subsampling()`](Self::subsampling).
    #[inline]
    pub fn chroma_subsampling(self, mode: Subsampling) -> Self {
        self.subsampling(mode)
    }

    /// Set quantization table variant.
    ///
    /// Alias for [`quant_tables()`](Self::quant_tables).
    #[inline]
    pub fn qtable(self, idx: QuantTableIdx) -> Self {
        self.quant_tables(idx)
    }

    // =========================================================================
    // Resource Estimation
    // =========================================================================

    /// Upper bound in bytes for a JPEG encoded from RGB, RGBA, or planar YCbCr
    /// input with these settings and dimensions.
    ///
    /// Use this to size a fixed buffer for
    /// [`encode_rgb_to_writer`](Self::encode_rgb_to_writer) or another color
    /// writer method. The bound includes configured metadata and can be
    /// substantially larger than a typical JPEG. Use
    /// [`max_output_size_gray`](Self::max_output_size_gray) for grayscale input.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions are invalid or the bound is too large
    /// for a buffer on this platform. Encoding still checks input and limits.
    pub fn max_output_size(&self, width: u32, height: u32) -> Result<usize> {
        let packed_sampling = if self.color_space == JpegColorSpace::Rgb {
            Subsampling::S444
        } else {
            self.c_sampling()
        };
        // Planar input is already downsampled and uses the configured sampling
        // even when packed input gets the C-compatible sampling override.
        self.output_size_bound(width, height, packed_sampling, self.subsampling)
    }

    /// Upper bound in bytes for a JPEG written by
    /// [`encode_gray_to_writer`](Self::encode_gray_to_writer).
    ///
    /// Includes configured metadata. Returns an error for invalid dimensions
    /// or if the bound is too large for a buffer on this platform.
    pub fn max_output_size_gray(&self, width: u32, height: u32) -> Result<usize> {
        self.output_size_bound(width, height, Subsampling::Gray, Subsampling::Gray)
    }

    fn output_size_bound(
        &self,
        width: u32,
        height: u32,
        packed_sampling: Subsampling,
        planar_sampling: Subsampling,
    ) -> Result<usize> {
        validate_dimensions(width, height)?;
        let restart = RestartSpec {
            interval: self.restart_interval.into(),
            rows: self.restart_in_rows.into(),
        };
        let image_bytes =
            |sampling| output_size::image_bytes(width, height, sampling, self.progressive, restart);
        output_size::with_metadata(
            image_bytes(packed_sampling).max(image_bytes(planar_sampling)),
            self.exif_data.as_deref(),
            self.xmp_data.as_deref(),
            self.icc_profile.as_deref(),
            &self.custom_markers,
        )
    }

    /// Estimate resource usage for encoding an RGB image of the given dimensions.
    ///
    /// Returns peak memory usage (in bytes) and a relative CPU cost multiplier.
    /// Useful for scheduling, enforcing resource limits, or providing feedback.
    /// For a fixed output buffer, use [`max_output_size`](Self::max_output_size).
    ///
    /// # Arguments
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    ///
    /// # Example
    ///
    /// ```
    /// use mozjpeg_rs::{Encoder, Preset};
    ///
    /// let encoder = Encoder::new(Preset::ProgressiveBalanced).quality(85);
    /// let estimate = encoder.estimate_resources(1920, 1080);
    ///
    /// println!("Peak memory: {} MB", estimate.peak_memory_bytes / 1_000_000);
    /// println!("Relative CPU cost: {:.1}x", estimate.cpu_cost_multiplier);
    /// ```
    pub fn estimate_resources(&self, width: u32, height: u32) -> crate::types::ResourceEstimate {
        let width = width as usize;
        let height = height as usize;
        let pixels = width * height;

        // Calculate chroma dimensions based on subsampling (RGB output is
        // always 4:4:4)
        let (h_samp, v_samp) = if self.color_space == JpegColorSpace::Rgb {
            (1, 1)
        } else {
            self.subsampling.luma_factors()
        };
        let chroma_width = (width + h_samp as usize - 1) / h_samp as usize;
        let chroma_height = (height + v_samp as usize - 1) / v_samp as usize;
        let chroma_pixels = chroma_width * chroma_height;

        // MCU-aligned dimensions
        let mcu_h = 8 * h_samp as usize;
        let mcu_v = 8 * v_samp as usize;
        let mcu_width = (width + mcu_h - 1) / mcu_h * mcu_h;
        let mcu_height = (height + mcu_v - 1) / mcu_v * mcu_v;

        // Block counts
        let y_blocks = (mcu_width / 8) * (mcu_height / 8);
        let chroma_block_w = (chroma_width + 7) / 8;
        let chroma_block_h = (chroma_height + 7) / 8;
        let chroma_blocks = chroma_block_w * chroma_block_h;
        let total_blocks = y_blocks + 2 * chroma_blocks;

        // --- Memory estimation ---
        let mut memory: usize = 0;

        // Color conversion buffers (Y, Cb, Cr planes)
        memory += 3 * pixels;

        // Chroma subsampled buffers
        memory += 2 * chroma_pixels;

        // MCU-padded buffers
        memory += mcu_width * mcu_height; // Y
        let mcu_chroma_w = (chroma_width + 7) / 8 * 8;
        let mcu_chroma_h = (chroma_height + 7) / 8 * 8;
        memory += 2 * mcu_chroma_w * mcu_chroma_h; // Cb, Cr

        // Block storage (needed for progressive or optimize_huffman)
        let needs_block_storage = self.progressive || self.optimize_huffman;
        if needs_block_storage {
            // i16[64] per block = 128 bytes
            memory += total_blocks * 128;
        }

        // Raw DCT storage (needed for DC trellis)
        if self.trellis.dc_enabled {
            // i32[64] per block = 256 bytes
            memory += total_blocks * 256;
        }

        // Output buffer estimate (varies by quality, ~0.3-1.0x input for typical images)
        // Use a conservative estimate based on quality
        let output_ratio = if self.quality >= 95 {
            0.8
        } else if self.quality >= 85 {
            0.5
        } else if self.quality >= 75 {
            0.3
        } else {
            0.2
        };
        memory += (pixels as f64 * 3.0 * output_ratio) as usize;

        // --- CPU cost estimation ---
        // Reference: BaselineFastest Q75 = 1.0
        let mut cpu_cost = 1.0;

        // Trellis AC quantization is the biggest CPU factor
        if self.trellis.enabled {
            cpu_cost += 3.5;
        }

        // DC trellis adds extra work
        if self.trellis.dc_enabled {
            cpu_cost += 0.5;
        }

        // Huffman optimization (frequency counting pass)
        if self.optimize_huffman {
            cpu_cost += 0.3;
        }

        // Progressive mode (multiple scan encoding)
        if self.progressive {
            cpu_cost += 1.5;
        }

        // optimize_scans (trial encoding many scan configurations)
        if self.optimize_scans {
            cpu_cost += 3.0;
        }

        // High quality increases trellis work (more candidates to evaluate)
        // This matters most when trellis is enabled
        if self.trellis.enabled && self.quality >= 85 {
            let quality_factor = 1.0 + (self.quality as f64 - 85.0) / 30.0;
            cpu_cost *= quality_factor;
        }

        crate::types::ResourceEstimate {
            peak_memory_bytes: memory,
            cpu_cost_multiplier: cpu_cost,
            block_count: total_blocks,
        }
    }

    /// Estimate resource usage for encoding a grayscale image.
    ///
    /// Similar to [`estimate_resources`](Self::estimate_resources) but for single-channel images.
    pub fn estimate_resources_gray(
        &self,
        width: u32,
        height: u32,
    ) -> crate::types::ResourceEstimate {
        let width = width as usize;
        let height = height as usize;
        let pixels = width * height;

        // MCU-aligned dimensions (always 8x8 for grayscale)
        let mcu_width = (width + 7) / 8 * 8;
        let mcu_height = (height + 7) / 8 * 8;

        // Block count
        let blocks = (mcu_width / 8) * (mcu_height / 8);

        // --- Memory estimation ---
        let mut memory: usize = 0;

        // MCU-padded buffer
        memory += mcu_width * mcu_height;

        // Block storage (needed for progressive or optimize_huffman)
        let needs_block_storage = self.progressive || self.optimize_huffman;
        if needs_block_storage {
            memory += blocks * 128;
        }

        // Raw DCT storage (needed for DC trellis)
        if self.trellis.dc_enabled {
            memory += blocks * 256;
        }

        // Output buffer estimate
        let output_ratio = if self.quality >= 95 {
            0.8
        } else if self.quality >= 85 {
            0.5
        } else if self.quality >= 75 {
            0.3
        } else {
            0.2
        };
        memory += (pixels as f64 * output_ratio) as usize;

        // --- CPU cost (same formula, but less work due to single channel) ---
        let mut cpu_cost = 1.0;

        if self.trellis.enabled {
            cpu_cost += 3.5;
        }
        if self.trellis.dc_enabled {
            cpu_cost += 0.5;
        }
        if self.optimize_huffman {
            cpu_cost += 0.3;
        }
        if self.progressive {
            cpu_cost += 1.0; // Less for grayscale (fewer scans)
        }
        if self.optimize_scans {
            cpu_cost += 2.0; // Less for grayscale
        }
        if self.trellis.enabled && self.quality >= 85 {
            let quality_factor = 1.0 + (self.quality as f64 - 85.0) / 30.0;
            cpu_cost *= quality_factor;
        }

        // Grayscale is ~1/3 the work of RGB (single channel)
        cpu_cost /= 3.0;

        crate::types::ResourceEstimate {
            peak_memory_bytes: memory,
            cpu_cost_multiplier: cpu_cost,
            block_count: blocks,
        }
    }

    // =========================================================================
    // Encoding
    // =========================================================================

    /// Encode RGB image data to JPEG.
    ///
    /// # Arguments
    /// * `rgb_data` - RGB pixel data (3 bytes per pixel, row-major)
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    ///
    /// # Returns
    /// JPEG-encoded data as a `Vec<u8>`.
    pub fn encode_rgb(&self, rgb_data: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
        // Validate dimensions: must be non-zero
        validate_dimensions(width, height)?;

        // Check all resource limits
        let is_gray = self.subsampling == Subsampling::Gray;
        self.check_limits_with_staging(
            width,
            height,
            is_gray,
            self.rgb_staging_extra(width, height),
        )?;

        // Use checked arithmetic to prevent overflow
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or(Error::InvalidDimensions { width, height })?;

        if rgb_data.len() != expected_len {
            return Err(Error::BufferSizeMismatch {
                expected: expected_len,
                actual: rgb_data.len(),
            });
        }

        // Apply smoothing if enabled. MozjpegExact skips this RGB-domain
        // filter — C mozjpeg smooths the converted Y/Cb/Cr planes inside the
        // downsample stage (jcsample.c), which `encode_ycbcr_planes_to_writer`
        // reproduces instead.
        let rgb_data = if self.smoothing > 0 && !self.exact_mode() {
            std::borrow::Cow::Owned(crate::smooth::smooth_rgb(
                rgb_data,
                width,
                height,
                self.smoothing,
            ))
        } else {
            std::borrow::Cow::Borrowed(rgb_data)
        };

        let mut output = Vec::new();
        self.encode_rgb_to_writer(&rgb_data, width, height, &mut output)?;
        Ok(output)
    }

    /// Encode grayscale image data to JPEG.
    ///
    /// # Arguments
    /// * `gray_data` - Grayscale pixel data (1 byte per pixel, row-major)
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    ///
    /// # Returns
    /// JPEG-encoded data as a `Vec<u8>`.
    pub fn encode_gray(&self, gray_data: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
        // Validate dimensions: must be non-zero
        validate_dimensions(width, height)?;

        // Check all resource limits
        self.check_limits(width, height, true)?;

        // Use checked arithmetic to prevent overflow
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .ok_or(Error::InvalidDimensions { width, height })?;

        if gray_data.len() != expected_len {
            return Err(Error::BufferSizeMismatch {
                expected: expected_len,
                actual: gray_data.len(),
            });
        }

        // Apply smoothing if enabled. MozjpegExact skips this filter — the
        // C-compatible fullsize smoothing happens on the Y plane inside
        // `encode_gray_to_writer_impl` instead.
        let gray_data = if self.smoothing > 0 && !self.exact_mode() {
            std::borrow::Cow::Owned(crate::smooth::smooth_grayscale(
                gray_data,
                width,
                height,
                self.smoothing,
            ))
        } else {
            std::borrow::Cow::Borrowed(gray_data)
        };

        let mut output = Vec::new();
        self.encode_gray_to_writer(&gray_data, width, height, &mut output)?;
        Ok(output)
    }

    /// Encode RGB image data with row stride to JPEG.
    ///
    /// Use this when your pixel buffer has padding between rows (e.g., memory-aligned
    /// buffers, cropped regions without copying, GPU textures).
    ///
    /// # Arguments
    /// * `rgb_data` - RGB pixel data with optional row padding
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    /// * `stride` - Number of bytes between the start of consecutive rows.
    ///   Must be >= `width * 3`. A stride of `width * 3` means tightly packed rows.
    ///
    /// # Returns
    /// JPEG-encoded data as a `Vec<u8>`.
    ///
    /// # Example
    /// ```no_run
    /// use mozjpeg_rs::{Encoder, Preset};
    ///
    /// // 100x100 image with rows padded to 320 bytes (for 64-byte alignment)
    /// let stride = 320;
    /// let buffer: Vec<u8> = vec![128; stride * 100];
    ///
    /// let jpeg = Encoder::new(Preset::default())
    ///     .quality(85)
    ///     .encode_rgb_strided(&buffer, 100, 100, stride)?;
    /// # Ok::<(), mozjpeg_rs::Error>(())
    /// ```
    pub fn encode_rgb_strided(
        &self,
        rgb_data: &[u8],
        width: u32,
        height: u32,
        stride: usize,
    ) -> Result<Vec<u8>> {
        let width_usize = width as usize;
        let height_usize = height as usize;
        let row_bytes = width_usize
            .checked_mul(3)
            .ok_or(Error::InvalidDimensions { width, height })?;

        // Validate stride
        if stride < row_bytes {
            return Err(Error::InvalidStride {
                stride,
                minimum: row_bytes,
            });
        }

        // If stride equals row_bytes, use the fast path
        if stride == row_bytes {
            return self.encode_rgb(rgb_data, width, height);
        }

        // Validate buffer size
        let expected_len = stride
            .checked_mul(height_usize.saturating_sub(1))
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or(Error::InvalidDimensions { width, height })?;

        if rgb_data.len() < expected_len {
            return Err(Error::BufferSizeMismatch {
                expected: expected_len,
                actual: rgb_data.len(),
            });
        }

        // Copy to contiguous buffer
        let mut contiguous = try_alloc_vec(0u8, row_bytes * height_usize)?;
        for y in 0..height_usize {
            let src_start = y * stride;
            let dst_start = y * row_bytes;
            contiguous[dst_start..dst_start + row_bytes]
                .copy_from_slice(&rgb_data[src_start..src_start + row_bytes]);
        }

        self.encode_rgb(&contiguous, width, height)
    }

    /// Encode grayscale image data with row stride to JPEG.
    ///
    /// Use this when your pixel buffer has padding between rows (e.g., memory-aligned
    /// buffers, cropped regions without copying).
    ///
    /// # Arguments
    /// * `gray_data` - Grayscale pixel data with optional row padding
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    /// * `stride` - Number of bytes between the start of consecutive rows.
    ///   Must be >= `width`. A stride of `width` means tightly packed rows.
    ///
    /// # Returns
    /// JPEG-encoded data as a `Vec<u8>`.
    pub fn encode_gray_strided(
        &self,
        gray_data: &[u8],
        width: u32,
        height: u32,
        stride: usize,
    ) -> Result<Vec<u8>> {
        let width_usize = width as usize;
        let height_usize = height as usize;

        // Validate stride
        if stride < width_usize {
            return Err(Error::InvalidStride {
                stride,
                minimum: width_usize,
            });
        }

        // If stride equals width, use the fast path
        if stride == width_usize {
            return self.encode_gray(gray_data, width, height);
        }

        // Validate buffer size
        let expected_len = stride
            .checked_mul(height_usize.saturating_sub(1))
            .and_then(|n| n.checked_add(width_usize))
            .ok_or(Error::InvalidDimensions { width, height })?;

        if gray_data.len() < expected_len {
            return Err(Error::BufferSizeMismatch {
                expected: expected_len,
                actual: gray_data.len(),
            });
        }

        // Copy to contiguous buffer
        let mut contiguous = try_alloc_vec(0u8, width_usize * height_usize)?;
        for y in 0..height_usize {
            let src_start = y * stride;
            let dst_start = y * width_usize;
            contiguous[dst_start..dst_start + width_usize]
                .copy_from_slice(&gray_data[src_start..src_start + width_usize]);
        }

        self.encode_gray(&contiguous, width, height)
    }

    /// Encode RGB image data to JPEG with cooperative cancellation.
    ///
    /// Accepts any [`Stop`](enough::Stop) implementation for cooperative
    /// cancellation. Use [`Unstoppable`](enough::Unstoppable) when
    /// cancellation is not needed (zero runtime cost).
    ///
    /// # Arguments
    /// * `rgb_data` - RGB pixel data (3 bytes per pixel, row-major)
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    /// * `stop` - Cancellation token checked before, during, and after encoding.
    ///
    /// # Returns
    /// * `Ok(Vec<u8>)` - JPEG-encoded data
    /// * `Err(Error::Cancelled)` - If stopped via the token
    /// * `Err(Error::TimedOut)` - If a deadline-based stop timed out
    ///
    /// # Example
    /// ```no_run
    /// use mozjpeg_rs::{Encoder, Preset, Unstoppable};
    ///
    /// let encoder = Encoder::new(Preset::ProgressiveBalanced);
    /// let pixels: Vec<u8> = vec![128; 1920 * 1080 * 3];
    ///
    /// let result = encoder.encode_rgb_with_stop(&pixels, 1920, 1080, &Unstoppable);
    /// ```
    pub fn encode_rgb_with_stop(
        &self,
        rgb_data: &[u8],
        width: u32,
        height: u32,
        stop: &dyn enough::Stop,
    ) -> Result<Vec<u8>> {
        // Validate dimensions
        validate_dimensions(width, height)?;

        // Check all resource limits
        let is_gray = self.subsampling == Subsampling::Gray;
        self.check_limits_with_staging(
            width,
            height,
            is_gray,
            self.rgb_staging_extra(width, height),
        )?;

        // Check buffer size
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or(Error::InvalidDimensions { width, height })?;

        if rgb_data.len() != expected_len {
            return Err(Error::BufferSizeMismatch {
                expected: expected_len,
                actual: rgb_data.len(),
            });
        }

        // Check for immediate cancellation
        stop.check()?;

        // Apply smoothing if enabled (skipped in MozjpegExact — see
        // `encode_rgb` above).
        let rgb_data = if self.smoothing > 0 && !self.exact_mode() {
            std::borrow::Cow::Owned(crate::smooth::smooth_rgb(
                rgb_data,
                width,
                height,
                self.smoothing,
            ))
        } else {
            std::borrow::Cow::Borrowed(rgb_data)
        };

        let mut output = Vec::new();
        // Check cancellation before, during (per-MCU-row / per-scan-trial), and
        // after encoding by threading the token through the encode pipeline.
        stop.check()?;
        self.encode_rgb_to_writer_impl(&rgb_data, width, height, &mut output, stop)?;
        stop.check()?;

        Ok(output)
    }

    /// Encode grayscale image data to JPEG with cooperative cancellation.
    ///
    /// Accepts any [`Stop`](enough::Stop) implementation. Use
    /// [`Unstoppable`](enough::Unstoppable) when cancellation is not needed.
    ///
    /// # Arguments
    /// * `gray_data` - Grayscale pixel data (1 byte per pixel, row-major)
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    /// * `stop` - Cancellation token checked before, during, and after encoding.
    ///
    /// # Returns
    /// * `Ok(Vec<u8>)` - JPEG-encoded data
    /// * `Err(Error::Cancelled)` - If stopped via the token
    /// * `Err(Error::TimedOut)` - If a deadline-based stop timed out
    pub fn encode_gray_with_stop(
        &self,
        gray_data: &[u8],
        width: u32,
        height: u32,
        stop: &dyn enough::Stop,
    ) -> Result<Vec<u8>> {
        // Validate dimensions
        validate_dimensions(width, height)?;

        // Check all resource limits
        self.check_limits(width, height, true)?;

        // Check buffer size
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .ok_or(Error::InvalidDimensions { width, height })?;

        if gray_data.len() != expected_len {
            return Err(Error::BufferSizeMismatch {
                expected: expected_len,
                actual: gray_data.len(),
            });
        }

        // Check for immediate cancellation
        stop.check()?;

        // Apply smoothing if enabled (skipped in MozjpegExact — see
        // `encode_gray` above).
        let gray_data = if self.smoothing > 0 && !self.exact_mode() {
            std::borrow::Cow::Owned(crate::smooth::smooth_grayscale(
                gray_data,
                width,
                height,
                self.smoothing,
            ))
        } else {
            std::borrow::Cow::Borrowed(gray_data)
        };

        let mut output = Vec::new();
        // Check cancellation before, during (per-MCU-row / per-scan), and
        // after encoding by threading the token through the encode pipeline.
        stop.check()?;
        self.encode_gray_to_writer_impl(&gray_data, width, height, &mut output, stop)?;
        stop.check()?;

        Ok(output)
    }

    /// Encode RGBA image data to JPEG.
    ///
    /// Reads 4 bytes per pixel (R, G, B, A), ignores alpha, and encodes to JPEG.
    /// No intermediate RGB buffer is needed — the color conversion reads RGBA directly.
    ///
    /// To encode BGRA data, swizzle to RGBA first with `garb::bytes::bgra_to_rgba`
    /// (or an in-place variant).
    ///
    /// # Arguments
    /// * `rgba_data` - RGBA pixel data (4 bytes per pixel, row-major)
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    ///
    /// # Returns
    /// JPEG-encoded data as a `Vec<u8>`.
    pub fn encode_rgba(&self, rgba_data: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
        validate_dimensions(width, height)?;
        self.check_limits(width, height, false)?;

        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or(Error::InvalidDimensions { width, height })?;

        if rgba_data.len() != expected_len {
            return Err(Error::BufferSizeMismatch {
                expected: expected_len,
                actual: rgba_data.len(),
            });
        }

        let mut output = Vec::new();
        self.encode_rgba_to_writer(rgba_data, width, height, &mut output)?;
        Ok(output)
    }

    /// Encode RGBA image data to JPEG with cooperative cancellation.
    ///
    /// Reads 4 bytes per pixel (R, G, B, A), ignores alpha.
    pub fn encode_rgba_with_stop(
        &self,
        rgba_data: &[u8],
        width: u32,
        height: u32,
        stop: &dyn enough::Stop,
    ) -> Result<Vec<u8>> {
        validate_dimensions(width, height)?;
        self.check_limits(width, height, false)?;

        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or(Error::InvalidDimensions { width, height })?;

        if rgba_data.len() != expected_len {
            return Err(Error::BufferSizeMismatch {
                expected: expected_len,
                actual: rgba_data.len(),
            });
        }

        stop.check()?;
        let mut output = Vec::new();
        self.encode_rgba_to_writer_impl(rgba_data, width, height, &mut output, stop)?;
        stop.check()?;
        Ok(output)
    }

    /// Encode RGB image data to JPEG with cancellation and timeout support.
    ///
    /// **Deprecated:** Use [`encode_rgb_with_stop()`](Self::encode_rgb_with_stop) instead,
    /// which accepts any [`Stop`](enough::Stop) implementation.
    #[deprecated(
        since = "0.10.0",
        note = "Use encode_rgb_with_stop() with any enough::Stop implementation"
    )]
    pub fn encode_rgb_cancellable(
        &self,
        rgb_data: &[u8],
        width: u32,
        height: u32,
        cancel: Option<&AtomicBool>,
        timeout: Option<Duration>,
    ) -> Result<Vec<u8>> {
        let ctx = CancellationContext::new(cancel, timeout);
        self.encode_rgb_with_stop(rgb_data, width, height, &ctx)
    }

    /// Encode grayscale image data to JPEG with cancellation and timeout support.
    ///
    /// **Deprecated:** Use [`encode_gray_with_stop()`](Self::encode_gray_with_stop) instead,
    /// which accepts any [`Stop`](enough::Stop) implementation.
    #[deprecated(
        since = "0.10.0",
        note = "Use encode_gray_with_stop() with any enough::Stop implementation"
    )]
    pub fn encode_gray_cancellable(
        &self,
        gray_data: &[u8],
        width: u32,
        height: u32,
        cancel: Option<&AtomicBool>,
        timeout: Option<Duration>,
    ) -> Result<Vec<u8>> {
        let ctx = CancellationContext::new(cancel, timeout);
        self.encode_gray_with_stop(gray_data, width, height, &ctx)
    }

    /// Encode grayscale image data to a writer.
    pub fn encode_gray_to_writer<W: Write>(
        &self,
        gray_data: &[u8],
        width: u32,
        height: u32,
        output: W,
    ) -> Result<()> {
        self.encode_gray_to_writer_impl(gray_data, width, height, output, &enough::Unstoppable)
    }

    /// Stop-aware body of [`encode_gray_to_writer`](Self::encode_gray_to_writer).
    /// The public method passes `Unstoppable`; `encode_gray_with_stop` passes
    /// the caller's token, which is checked once per MCU row in the block
    /// loops and once per scan in progressive mode.
    fn encode_gray_to_writer_impl<W: Write>(
        &self,
        gray_data: &[u8],
        width: u32,
        height: u32,
        output: W,
        stop: &dyn enough::Stop,
    ) -> Result<()> {
        let width = width as usize;
        let height = height as usize;

        // For grayscale, Y plane is the input directly (no conversion needed)
        let y_plane = gray_data;

        // Grayscale uses 1x1 sampling
        let (mcu_width, mcu_height) = sample::mcu_aligned_dimensions(width, height, 1, 1);

        // C mozjpeg input smoothing applies its fullsize kernel to the
        // single component's plane during downsampling (jcsample.c).
        let c_smooth = self.exact_mode() && self.smoothing > 0;
        let mut y_smoothed;
        let (y_plane, y_plane_w, y_plane_h) = if c_smooth {
            let bw = width.div_ceil(DCTSIZE) * DCTSIZE;
            let bh = height.div_ceil(DCTSIZE) * DCTSIZE;
            y_smoothed = try_alloc_vec(0u8, bw.checked_mul(bh).ok_or(Error::AllocationFailed)?)?;
            sample::fullsize_smooth_downsample(
                y_plane,
                width,
                height,
                bw,
                &mut y_smoothed,
                self.smoothing as i64,
            );
            (&y_smoothed[..], bw, bh)
        } else {
            (y_plane, width, height)
        };

        let mcu_y_size = mcu_width
            .checked_mul(mcu_height)
            .ok_or(Error::AllocationFailed)?;
        let mut y_mcu = try_alloc_vec(0u8, mcu_y_size)?;
        sample::expand_to_mcu(
            y_plane, y_plane_w, y_plane_h, &mut y_mcu, mcu_width, mcu_height,
        );

        // Create quantization table (only luma needed)
        let luma_qtable = if let Some(ref custom) = self.custom_luma_qtable {
            crate::quant::create_quant_table(custom, self.quality, self.force_baseline)
        } else {
            let (luma, _) =
                create_quant_tables(self.quality, self.quant_table_idx, self.force_baseline);
            luma
        };

        // Create Huffman tables (only luma needed)
        let dc_luma_huff = create_std_dc_luma_table();
        let ac_luma_huff = create_std_ac_luma_table();
        let dc_luma_derived = DerivedTable::from_huff_table(&dc_luma_huff, true)?;
        let ac_luma_derived = DerivedTable::from_huff_table(&ac_luma_huff, false)?;

        // Single component for grayscale. C's deferred `-quality` sampling
        // rule still rewrites comp0's SOF byte (`-sample` wins; else last
        // quality rating >=90 -> 1x1, >=80 -> 2x1; below 80 the grayscale
        // colorspace default 1x1 stands). Single-component scans always use
        // one block per MCU, so only the emitted byte differs.
        let mut components = create_components(Subsampling::Gray);
        if self.exact_mode() {
            let last_q = self.chroma_quality.unwrap_or(self.quality);
            let (gh, gv) = if self.subsampling_explicit {
                self.subsampling.luma_factors()
            } else if last_q >= 80 && last_q < 90 {
                (2, 1)
            } else {
                (1, 1)
            };
            components[0].h_samp_factor = gh;
            components[0].v_samp_factor = gv;
        }

        // Write JPEG file
        let mut marker_writer = MarkerWriter::new(output);

        // SOI
        marker_writer.write_soi()?;

        // APP0 (JFIF) with pixel density
        marker_writer.write_jfif_app0(
            self.pixel_density.unit as u8,
            self.pixel_density.x,
            self.pixel_density.y,
        )?;

        // EXIF (if present)
        if let Some(ref exif) = self.exif_data {
            marker_writer.write_app1_exif(exif)?;
        }

        // XMP (if present)
        if let Some(ref xmp) = self.xmp_data {
            marker_writer.write_app1_xmp(xmp)?;
        }

        // ICC profile (if present)
        if let Some(ref icc) = self.icc_profile {
            marker_writer.write_icc_profile(icc)?;
        }

        // Custom APP markers
        for (app_num, data) in &self.custom_markers {
            marker_writer.write_app(*app_num, data)?;
        }

        // DQT (only luma table for grayscale)
        let luma_qtable_zz = natural_to_zigzag(&luma_qtable.values);
        marker_writer.write_dqt(0, &luma_qtable_zz, false)?;

        // SOF (baseline or progressive)
        marker_writer.write_sof(
            self.progressive,
            8,
            height as u16,
            width as u16,
            &components,
        )?;

        let mcu_rows = mcu_height / DCTSIZE;
        let mcu_cols = mcu_width / DCTSIZE;
        // Single-component scan: MCUs_per_row = width_in_blocks = mcu_cols.
        let restart_interval = self.effective_restart(mcu_cols);

        // DRI (restart interval). C's emit_dri runs inside write_scan_header
        // — after that scan's DHT tables, right before SOS — so exact mode
        // defers to the buffered arms below.
        if restart_interval > 0 && !self.exact_mode() {
            marker_writer.write_dri(restart_interval as u16)?;
        }

        // DHT (only luma tables for grayscale) - written later for progressive
        // and for exact trellis (which emits C's post-gather slot tables).
        if !self.progressive && !self.optimize_huffman && !self.use_exact_trellis() {
            marker_writer
                .write_dht_multiple(&[(0, false, &dc_luma_huff), (0, true, &ac_luma_huff)])?;
            // Direct path under exact emission semantics: C puts DRI after
            // the DHT, right before SOS.
            if restart_interval > 0 && self.exact_mode() {
                marker_writer.write_dri(restart_interval as u16)?;
            }
        }

        let num_blocks = mcu_rows
            .checked_mul(mcu_cols)
            .ok_or(Error::AllocationFailed)?;

        if self.progressive {
            // Progressive mode: collect all blocks, then encode multiple scans
            let mut y_blocks = try_alloc_vec_array::<i16, DCTSIZE2>(num_blocks)?;
            let mut dct_block = [0i16; DCTSIZE2];

            // Optionally collect raw DCT for DC trellis / exact mode
            let exact_trellis = self.use_exact_trellis();
            let dc_trellis_enabled =
                self.trellis.enabled && (self.trellis.dc_enabled || exact_trellis);
            let mut y_raw_dct = if dc_trellis_enabled {
                Some(try_alloc_vec_array::<i32, DCTSIZE2>(num_blocks)?)
            } else {
                None
            };

            let luma_recip = RecipQuantTable::new(&luma_qtable.values);

            // Collect all blocks
            for mcu_row in 0..mcu_rows {
                // Cooperative cancellation: once per MCU row (DCT + trellis
                // per block is the expensive part). No-op for `Unstoppable`.
                stop.check()?;
                for mcu_col in 0..mcu_cols {
                    let block_idx = mcu_row * mcu_cols + mcu_col;
                    self.process_block_to_storage_with_raw(
                        &y_mcu,
                        mcu_width,
                        mcu_row,
                        mcu_col,
                        &luma_qtable.values,
                        &luma_recip,
                        &ac_luma_derived,
                        &mut y_blocks[block_idx],
                        &mut dct_block,
                        y_raw_dct.as_mut().map(|v| v[block_idx].as_mut_slice()),
                    )?;
                }
            }

            // C mozjpeg trellis passes (exact mode) or optimized DC trellis
            let mut exact_tables = None;
            if exact_trellis {
                if let Some(ref y_raw) = y_raw_dct {
                    let grid = ComponentGrid {
                        width_in_blocks: mcu_cols,
                        height_in_blocks: mcu_rows,
                        h_samp: 1,
                        v_samp: 1,
                        mcu_cols,
                        mcu_rows,
                    };
                    let std_tables = StdHuffTables {
                        dc_luma: &dc_luma_huff,
                        dc_chroma: &dc_luma_huff,
                        ac_luma: &ac_luma_huff,
                        ac_chroma: &ac_luma_huff,
                    };
                    let mut comps = [ExactComponent {
                        blocks: &mut y_blocks,
                        raw: y_raw,
                        grid,
                        qtbl: &luma_qtable.values,
                        dc_tbl_no: 0,
                        ac_tbl_no: 0,
                        blocks_per_mcu: 1,
                    }];
                    exact_tables = Some(run_exact_trellis(
                        &mut comps,
                        true,
                        self.optimize_huffman,
                        RestartSpec {
                            interval: self.restart_interval as usize,
                            rows: self.restart_in_rows as usize,
                        },
                        &std_tables,
                        &self.trellis,
                    )?);
                }
            } else {
                // Run DC trellis optimization if enabled
                if dc_trellis_enabled && let Some(ref y_raw) = y_raw_dct {
                    run_dc_trellis_by_row(
                        y_raw,
                        &mut y_blocks,
                        luma_qtable.values[0],
                        &dc_luma_derived,
                        self.trellis.lambda_log_scale1,
                        self.trellis.lambda_log_scale2,
                        mcu_rows,
                        mcu_cols,
                        mcu_cols,
                        1,
                        1,
                        self.trellis.delta_dc_weight,
                    );
                }

                // Run EOB optimization if enabled (cross-block EOBRUN optimization)
                if self.trellis.enabled && self.trellis.eob_opt {
                    use crate::trellis::{estimate_block_eob_info, optimize_eob_runs};

                    // Estimate EOB info for each block
                    let eob_info: Vec<_> = y_blocks
                        .iter()
                        .map(|block| estimate_block_eob_info(block, &ac_luma_derived, 1, 63))
                        .collect();

                    // Optimize EOB runs across all blocks
                    optimize_eob_runs(&mut y_blocks, &eob_info, &ac_luma_derived, 1, 63);
                }
            }

            // Generate progressive scan script for grayscale (1 component)
            let (scans, scan_dri_flags) = if self.optimize_scans {
                self.optimize_progressive_scans(
                    1,
                    &y_blocks,
                    &[],
                    &[],
                    mcu_rows,
                    mcu_cols,
                    1,
                    1,
                    width,
                    height,
                    0,
                    0,
                    &dc_luma_derived,
                    &dc_luma_derived,
                    &ac_luma_derived,
                    &ac_luma_derived,
                    stop,
                )?
            } else {
                (generate_mozjpeg_max_compression_scans(1), None)
            };

            // Exact trellis without Huffman optimization reuses C's
            // post-trellis slot tables for every scan.
            let exact_scan_tables = exact_tables.and_then(|t| {
                if self.optimize_huffman {
                    None
                } else {
                    Some((
                        t.dc_huff[0].clone().unwrap_or_else(|| dc_luma_huff.clone()),
                        t.ac_huff[0].clone().unwrap_or_else(|| ac_luma_huff.clone()),
                    ))
                }
            });

            let opt_dc_huff;
            if let Some((ref exact_dc, _)) = exact_scan_tables {
                // Slot table: emitted where C's sent_table dedup puts it,
                // before the first (DC) scan.
                marker_writer.write_dht_multiple(&[(0, false, exact_dc)])?;
                opt_dc_huff = exact_dc.clone();
            } else {
                // Build optimized Huffman tables
                let mut dc_freq = FrequencyCounter::new();
                for scan in &scans {
                    let is_dc_first_scan = scan.ss == 0 && scan.se == 0 && scan.ah == 0;
                    if is_dc_first_scan {
                        // Count DC symbols using progressive counter. C's
                        // gather resets DC predictions at restart boundaries
                        // (and at each scan's start_pass).
                        let mut dc_counter = ProgressiveSymbolCounter::new();
                        let mut restarts_to_go = restart_interval;
                        for block in &y_blocks {
                            if restart_interval > 0 && restarts_to_go == 0 {
                                dc_counter.count_restart(None);
                                restarts_to_go = restart_interval;
                            }
                            dc_counter.count_dc_first(block, 0, scan.al, &mut dc_freq);
                            restarts_to_go = restarts_to_go.saturating_sub(1);
                        }
                    }
                }

                opt_dc_huff = dc_freq.generate_table()?;

                // Write DC Huffman table upfront
                marker_writer.write_dht_multiple(&[(0, false, &opt_dc_huff)])?;
            }
            let opt_dc_derived = DerivedTable::from_huff_table(&opt_dc_huff, true)?;

            // Encode each scan
            let output = marker_writer.into_inner();
            let mut bit_writer = BitWriter::new(output);
            let mut exact_ac_dht_written = false;
            // C re-emits DRI inside write_scan_header whenever the per-scan
            // converted interval changes (constant for grayscale, so this is
            // "first scan only"). Under optimize_scans the decision was made
            // per trial buffer — `scan_dri_flags` carries that simulation.
            let mut last_dri: usize = 0;

            for (scan_idx, scan) in scans.iter().enumerate() {
                // Cooperative cancellation: once per scan (each scan walks
                // every block). No-op for `Unstoppable`.
                stop.check()?;
                let is_dc_scan = scan.ss == 0 && scan.se == 0;
                let emit_dri = match &scan_dri_flags {
                    Some(flags) => flags[scan_idx],
                    None => {
                        let changed = restart_interval != last_dri;
                        if changed {
                            last_dri = restart_interval;
                        }
                        changed
                    }
                };

                if is_dc_scan {
                    // DC scan
                    marker_writer = MarkerWriter::new(bit_writer.into_inner());
                    if emit_dri {
                        marker_writer.write_dri(restart_interval as u16)?;
                    }
                    marker_writer.write_sos(scan, &components)?;
                    bit_writer = BitWriter::new(marker_writer.into_inner());

                    let mut prog_encoder = ProgressiveEncoder::new(&mut bit_writer);

                    let mut restarts_to_go = restart_interval;
                    let mut restart_num = 0u8;
                    if scan.ah == 0 {
                        // DC first scan
                        for block in &y_blocks {
                            if restart_interval > 0 && restarts_to_go == 0 {
                                prog_encoder.emit_restart(restart_num, None)?;
                                restart_num = restart_num.wrapping_add(1) & 0x07;
                                restarts_to_go = restart_interval;
                            }
                            prog_encoder.encode_dc_first(block, 0, &opt_dc_derived, scan.al)?;
                            restarts_to_go = restarts_to_go.saturating_sub(1);
                        }
                    } else {
                        // DC refinement scan
                        for block in &y_blocks {
                            if restart_interval > 0 && restarts_to_go == 0 {
                                prog_encoder.emit_restart(restart_num, None)?;
                                restart_num = restart_num.wrapping_add(1) & 0x07;
                                restarts_to_go = restart_interval;
                            }
                            prog_encoder.encode_dc_refine(block, scan.al)?;
                            restarts_to_go = restarts_to_go.saturating_sub(1);
                        }
                    }

                    prog_encoder.finish_scan(None)?;
                } else {
                    // AC scan - generate per-scan Huffman table, or reuse the
                    // exact-trellis slot table (already emitted upfront).
                    let opt_ac_huff;
                    if let Some((_, ref exact_ac)) = exact_scan_tables {
                        opt_ac_huff = exact_ac.clone();
                    } else {
                        let mut ac_freq = FrequencyCounter::new();
                        let mut ac_counter = ProgressiveSymbolCounter::new();
                        let mut restarts_to_go = restart_interval;

                        for block in &y_blocks {
                            if restart_interval > 0 && restarts_to_go == 0 {
                                ac_counter.count_restart(Some(&mut ac_freq));
                                restarts_to_go = restart_interval;
                            }
                            if scan.ah == 0 {
                                ac_counter.count_ac_first(
                                    block,
                                    scan.ss,
                                    scan.se,
                                    scan.al,
                                    &mut ac_freq,
                                );
                            } else {
                                ac_counter.count_ac_refine(
                                    block,
                                    scan.ss,
                                    scan.se,
                                    scan.ah,
                                    scan.al,
                                    &mut ac_freq,
                                );
                            }
                            restarts_to_go = restarts_to_go.saturating_sub(1);
                        }
                        ac_counter.finish_scan(Some(&mut ac_freq));

                        opt_ac_huff = ac_freq.generate_table()?;
                    }
                    let opt_ac_derived = DerivedTable::from_huff_table(&opt_ac_huff, false)?;

                    // Write AC Huffman table and SOS. Exact mode emits the
                    // slot table once, before the first AC scan (C sent_table
                    // dedup); optimized mode emits per-scan tables.
                    marker_writer = MarkerWriter::new(bit_writer.into_inner());
                    if exact_scan_tables.is_none() || !exact_ac_dht_written {
                        marker_writer.write_dht_multiple(&[(0, true, &opt_ac_huff)])?;
                        exact_ac_dht_written = true;
                    }
                    if emit_dri {
                        marker_writer.write_dri(restart_interval as u16)?;
                    }
                    marker_writer.write_sos(scan, &components)?;
                    bit_writer = BitWriter::new(marker_writer.into_inner());

                    let mut prog_encoder = ProgressiveEncoder::new(&mut bit_writer);

                    let mut restarts_to_go = restart_interval;
                    let mut restart_num = 0u8;
                    for block in &y_blocks {
                        if restart_interval > 0 && restarts_to_go == 0 {
                            prog_encoder.emit_restart(restart_num, Some(&opt_ac_derived))?;
                            restart_num = restart_num.wrapping_add(1) & 0x07;
                            restarts_to_go = restart_interval;
                        }
                        if scan.ah == 0 {
                            prog_encoder.encode_ac_first(
                                block,
                                scan.ss,
                                scan.se,
                                scan.al,
                                &opt_ac_derived,
                            )?;
                        } else {
                            prog_encoder.encode_ac_refine(
                                block,
                                scan.ss,
                                scan.se,
                                scan.ah,
                                scan.al,
                                &opt_ac_derived,
                            )?;
                        }
                        restarts_to_go = restarts_to_go.saturating_sub(1);
                    }

                    prog_encoder.finish_scan(Some(&opt_ac_derived))?;
                }
            }

            let mut output = bit_writer.into_inner();
            output.write_all(&[0xFF, 0xD9])?; // EOI
        } else if self.optimize_huffman || self.use_exact_trellis() {
            // 2-pass (or C-exact trellis): collect blocks, then encode
            let mut y_blocks = try_alloc_vec_array::<i16, DCTSIZE2>(num_blocks)?;
            let mut dct_block = [0i16; DCTSIZE2];

            let exact_trellis = self.use_exact_trellis();
            let dc_trellis_enabled = self.trellis.enabled && self.trellis.dc_enabled;
            let keep_raw = self.trellis.enabled && (dc_trellis_enabled || exact_trellis);
            let mut y_raw_dct = if keep_raw {
                Some(try_alloc_vec_array::<i32, DCTSIZE2>(num_blocks)?)
            } else {
                None
            };

            let luma_recip = RecipQuantTable::new(&luma_qtable.values);

            // Collect all blocks using the same process as RGB encoding
            for mcu_row in 0..mcu_rows {
                // Cooperative cancellation: once per MCU row.
                stop.check()?;
                for mcu_col in 0..mcu_cols {
                    let block_idx = mcu_row * mcu_cols + mcu_col;
                    self.process_block_to_storage_with_raw(
                        &y_mcu,
                        mcu_width,
                        mcu_row,
                        mcu_col,
                        &luma_qtable.values,
                        &luma_recip,
                        &ac_luma_derived,
                        &mut y_blocks[block_idx],
                        &mut dct_block,
                        y_raw_dct.as_mut().map(|v| v[block_idx].as_mut_slice()),
                    )?;
                }
            }

            // C mozjpeg trellis passes (exact mode) or optimized DC trellis
            let mut out_dc_huff = None;
            let mut out_ac_huff = None;
            if exact_trellis {
                if let Some(ref y_raw) = y_raw_dct {
                    let grid = ComponentGrid {
                        width_in_blocks: mcu_cols,
                        height_in_blocks: mcu_rows,
                        h_samp: 1,
                        v_samp: 1,
                        mcu_cols,
                        mcu_rows,
                    };
                    let std_tables = StdHuffTables {
                        dc_luma: &dc_luma_huff,
                        dc_chroma: &dc_luma_huff,
                        ac_luma: &ac_luma_huff,
                        ac_chroma: &ac_luma_huff,
                    };
                    let mut comps = [ExactComponent {
                        blocks: &mut y_blocks,
                        raw: y_raw,
                        grid,
                        qtbl: &luma_qtable.values,
                        dc_tbl_no: 0,
                        ac_tbl_no: 0,
                        blocks_per_mcu: 1,
                    }];
                    let tables = run_exact_trellis(
                        &mut comps,
                        false,
                        self.optimize_huffman,
                        RestartSpec {
                            interval: self.restart_interval as usize,
                            rows: self.restart_in_rows as usize,
                        },
                        &std_tables,
                        &self.trellis,
                    )?;
                    out_dc_huff = tables.dc_huff[0].clone();
                    out_ac_huff = tables.ac_huff[0].clone();
                }
            } else if dc_trellis_enabled && let Some(ref y_raw) = y_raw_dct {
                run_dc_trellis_by_row(
                    y_raw,
                    &mut y_blocks,
                    luma_qtable.values[0],
                    &dc_luma_derived,
                    self.trellis.lambda_log_scale1,
                    self.trellis.lambda_log_scale2,
                    mcu_rows,
                    mcu_cols,
                    mcu_cols,
                    1,
                    1,
                    self.trellis.delta_dc_weight,
                );
            }

            // Select Huffman tables: optimized gather, or C's post-trellis
            // slot tables for exact mode (which gathers with restart resets
            // the generic counter doesn't model).
            let (opt_dc_huff, opt_ac_huff);
            if self.use_exact_trellis() {
                opt_dc_huff = out_dc_huff.unwrap_or_else(|| dc_luma_huff.clone());
                opt_ac_huff = out_ac_huff.unwrap_or_else(|| ac_luma_huff.clone());
            } else if self.optimize_huffman {
                // Count frequencies using SymbolCounter. C's gather resets
                // DC predictions at restart boundaries.
                let mut dc_freq = FrequencyCounter::new();
                let mut ac_freq = FrequencyCounter::new();
                let mut counter = SymbolCounter::new();
                let mut restarts_to_go = restart_interval;
                for block in &y_blocks {
                    if restart_interval > 0 && restarts_to_go == 0 {
                        counter.reset();
                        restarts_to_go = restart_interval;
                    }
                    counter.count_block(block, 0, &mut dc_freq, &mut ac_freq);
                    restarts_to_go = restarts_to_go.saturating_sub(1);
                }
                opt_dc_huff = dc_freq.generate_table()?;
                opt_ac_huff = ac_freq.generate_table()?;
            } else {
                opt_dc_huff = out_dc_huff.unwrap_or_else(|| dc_luma_huff.clone());
                opt_ac_huff = out_ac_huff.unwrap_or_else(|| ac_luma_huff.clone());
            }
            let opt_dc_derived = DerivedTable::from_huff_table(&opt_dc_huff, true)?;
            let opt_ac_derived = DerivedTable::from_huff_table(&opt_ac_huff, false)?;

            // Write optimized Huffman tables
            marker_writer
                .write_dht_multiple(&[(0, false, &opt_dc_huff), (0, true, &opt_ac_huff)])?;

            // C emits DRI after the scan's DHT, right before SOS
            if restart_interval > 0 && self.exact_mode() {
                marker_writer.write_dri(restart_interval as u16)?;
            }

            // Write SOS and encode
            let scans = generate_baseline_scan(1);
            marker_writer.write_sos(&scans[0], &components)?;

            let output = marker_writer.into_inner();
            let mut bit_writer = BitWriter::new(output);
            let mut encoder = EntropyEncoder::new(&mut bit_writer);

            // Restart marker support for grayscale (each block = 1 MCU)
            let mut restart_num = 0u8;

            for (mcu_count, block) in y_blocks.iter().enumerate() {
                // Emit restart marker if needed
                if restart_interval > 0
                    && mcu_count > 0
                    && mcu_count.is_multiple_of(restart_interval)
                {
                    encoder.emit_restart(restart_num)?;
                    restart_num = restart_num.wrapping_add(1) & 0x07;
                }
                encoder.encode_block(block, 0, &opt_dc_derived, &opt_ac_derived)?;
            }

            bit_writer.flush()?;
            let mut output = bit_writer.into_inner();
            output.write_all(&[0xFF, 0xD9])?; // EOI
        } else {
            // Single-pass encoding
            let scans = generate_baseline_scan(1);
            marker_writer.write_sos(&scans[0], &components)?;

            let output = marker_writer.into_inner();
            let mut bit_writer = BitWriter::new(output);
            let mut encoder = EntropyEncoder::new(&mut bit_writer);
            let luma_recip = RecipQuantTable::new(&luma_qtable.values);
            let mut dct_block = [0i16; DCTSIZE2];
            let mut quant_block = [0i16; DCTSIZE2];

            // Restart marker support
            let mut mcu_count = 0usize;
            let mut restart_num = 0u8;

            for mcu_row in 0..mcu_rows {
                // Cooperative cancellation: once per MCU row.
                stop.check()?;
                for mcu_col in 0..mcu_cols {
                    // Emit restart marker if needed
                    if restart_interval > 0
                        && mcu_count > 0
                        && mcu_count.is_multiple_of(restart_interval)
                    {
                        encoder.emit_restart(restart_num)?;
                        restart_num = restart_num.wrapping_add(1) & 0x07;
                    }

                    // Process block directly to quant_block
                    self.process_block_to_storage_with_raw(
                        &y_mcu,
                        mcu_width,
                        mcu_row,
                        mcu_col,
                        &luma_qtable.values,
                        &luma_recip,
                        &ac_luma_derived,
                        &mut quant_block,
                        &mut dct_block,
                        None,
                    )?;
                    encoder.encode_block(&quant_block, 0, &dc_luma_derived, &ac_luma_derived)?;
                    mcu_count += 1;
                }
            }

            bit_writer.flush()?;
            let mut output = bit_writer.into_inner();
            output.write_all(&[0xFF, 0xD9])?; // EOI
        }

        Ok(())
    }

    /// Encode pre-converted planar YCbCr image data to JPEG.
    ///
    /// This method accepts tightly packed YCbCr data (no row padding).
    /// For strided data, use [`encode_ycbcr_planar_strided`](Self::encode_ycbcr_planar_strided).
    ///
    /// # Arguments
    /// * `y` - Luma plane (width × height bytes, tightly packed)
    /// * `cb` - Cb chroma plane (chroma_width × chroma_height bytes)
    /// * `cr` - Cr chroma plane (chroma_width × chroma_height bytes)
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    ///
    /// The chroma plane dimensions depend on the subsampling mode:
    /// - 4:4:4: chroma_width = width, chroma_height = height
    /// - 4:2:2: chroma_width = ceil(width/2), chroma_height = height
    /// - 4:2:0: chroma_width = ceil(width/2), chroma_height = ceil(height/2)
    /// - [`Subsampling::Gray`]: only `y` is encoded; `cb` and `cr` are not read
    ///
    /// # Returns
    /// JPEG-encoded data as a `Vec<u8>`.
    ///
    /// # Errors
    /// Returns an error if plane sizes don't match expected dimensions, or
    /// [`Error::UnsupportedFeature`] with [`JpegColorSpace::Rgb`].
    pub fn encode_ycbcr_planar(
        &self,
        y: &[u8],
        cb: &[u8],
        cr: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        // For packed data, stride equals width
        let (luma_h, luma_v) = self.subsampling.luma_factors();
        let (chroma_width, _) = sample::subsampled_dimensions(
            width as usize,
            height as usize,
            luma_h as usize,
            luma_v as usize,
        );
        self.encode_ycbcr_planar_strided(
            y,
            width as usize,
            cb,
            chroma_width,
            cr,
            chroma_width,
            width,
            height,
        )
    }

    /// Encode pre-converted planar YCbCr image data to a writer.
    ///
    /// See [`encode_ycbcr_planar`](Self::encode_ycbcr_planar) for details.
    pub fn encode_ycbcr_planar_to_writer<W: Write>(
        &self,
        y: &[u8],
        cb: &[u8],
        cr: &[u8],
        width: u32,
        height: u32,
        output: W,
    ) -> Result<()> {
        // For packed data, stride equals width
        let (luma_h, luma_v) = self.subsampling.luma_factors();
        let (chroma_width, _) = sample::subsampled_dimensions(
            width as usize,
            height as usize,
            luma_h as usize,
            luma_v as usize,
        );
        self.encode_ycbcr_planar_strided_to_writer(
            y,
            width as usize,
            cb,
            chroma_width,
            cr,
            chroma_width,
            width,
            height,
            output,
        )
    }

    /// Encode pre-converted planar YCbCr image data with arbitrary strides.
    ///
    /// This method accepts YCbCr data that has already been:
    /// 1. Converted from RGB to YCbCr color space
    /// 2. Downsampled according to the encoder's subsampling mode
    ///
    /// Use this when you have YCbCr data from video decoders or other sources
    /// that may have row padding (stride > width).
    ///
    /// # Arguments
    /// * `y` - Luma plane data
    /// * `y_stride` - Bytes per row in luma plane (must be >= width)
    /// * `cb` - Cb chroma plane data
    /// * `cb_stride` - Bytes per row in Cb plane (must be >= chroma_width)
    /// * `cr` - Cr chroma plane data
    /// * `cr_stride` - Bytes per row in Cr plane (must be >= chroma_width)
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    ///
    /// The chroma plane dimensions depend on the subsampling mode:
    /// - 4:4:4: chroma_width = width, chroma_height = height
    /// - 4:2:2: chroma_width = ceil(width/2), chroma_height = height
    /// - 4:2:0: chroma_width = ceil(width/2), chroma_height = ceil(height/2)
    /// - [`Subsampling::Gray`]: only `y` is encoded; `cb` and `cr` are not read
    ///
    /// # Returns
    /// JPEG-encoded data as a `Vec<u8>`.
    ///
    /// # Errors
    /// Returns an error if:
    /// - Strides are less than the required width
    /// - Plane sizes don't match stride × height
    /// - The encoder is set to [`JpegColorSpace::Rgb`] (planar input is YCbCr)
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ycbcr_planar_strided(
        &self,
        y: &[u8],
        y_stride: usize,
        cb: &[u8],
        cb_stride: usize,
        cr: &[u8],
        cr_stride: usize,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        let mut output = Vec::new();
        self.encode_ycbcr_planar_strided_to_writer(
            y,
            y_stride,
            cb,
            cb_stride,
            cr,
            cr_stride,
            width,
            height,
            &mut output,
        )?;
        Ok(output)
    }

    /// Encode pre-converted planar YCbCr image data with arbitrary strides to a writer.
    ///
    /// See [`encode_ycbcr_planar_strided`](Self::encode_ycbcr_planar_strided) for details.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ycbcr_planar_strided_to_writer<W: Write>(
        &self,
        y: &[u8],
        y_stride: usize,
        cb: &[u8],
        cb_stride: usize,
        cr: &[u8],
        cr_stride: usize,
        width: u32,
        height: u32,
        output: W,
    ) -> Result<()> {
        // Validate dimensions (against the SOF 2-byte field limit) before
        // widening to usize for the geometry math below.
        validate_dimensions(width, height)?;
        let width = width as usize;
        let height = height as usize;

        // Validate Y stride
        if y_stride < width {
            return Err(Error::InvalidSamplingFactor {
                h: y_stride as u8,
                v: width as u8,
            });
        }

        if self.color_space == JpegColorSpace::Rgb {
            return Err(Error::UnsupportedFeature(
                "planar input is YCbCr; JpegColorSpace::Rgb needs RGB input",
            ));
        }

        // Grayscale output keeps only the luma plane (C mozjpeg's YCbCr ->
        // JCS_GRAYSCALE `grayscale_convert`); `cb` and `cr` are not read.
        if self.subsampling == Subsampling::Gray {
            let y_size = y_stride
                .checked_mul(height)
                .ok_or(Error::InvalidDimensions {
                    width: width as u32,
                    height: height as u32,
                })?;
            if y.len() < y_size {
                return Err(Error::BufferSizeMismatch {
                    expected: y_size,
                    actual: y.len(),
                });
            }
            let packed;
            let y_plane = if y_stride == width {
                &y[..width * height]
            } else {
                let mut buf = try_alloc_vec(0u8, width * height)?;
                for (dst, src) in buf.chunks_exact_mut(width).zip(y.chunks(y_stride)) {
                    dst.copy_from_slice(&src[..width]);
                }
                packed = buf;
                &packed[..]
            };
            return self.encode_gray_to_writer_impl(
                y_plane,
                width as u32,
                height as u32,
                output,
                &enough::Unstoppable,
            );
        }

        let (luma_h, luma_v) = self.subsampling.luma_factors();
        let (chroma_width, chroma_height) =
            sample::subsampled_dimensions(width, height, luma_h as usize, luma_v as usize);

        // Validate chroma strides
        if cb_stride < chroma_width {
            return Err(Error::InvalidSamplingFactor {
                h: cb_stride as u8,
                v: chroma_width as u8,
            });
        }
        if cr_stride < chroma_width {
            return Err(Error::InvalidSamplingFactor {
                h: cr_stride as u8,
                v: chroma_width as u8,
            });
        }

        // Calculate expected plane sizes (stride × height)
        let y_size = y_stride
            .checked_mul(height)
            .ok_or(Error::InvalidDimensions {
                width: width as u32,
                height: height as u32,
            })?;
        let cb_size = cb_stride
            .checked_mul(chroma_height)
            .ok_or(Error::AllocationFailed)?;
        let cr_size = cr_stride
            .checked_mul(chroma_height)
            .ok_or(Error::AllocationFailed)?;

        // Validate Y plane size
        if y.len() < y_size {
            return Err(Error::BufferSizeMismatch {
                expected: y_size,
                actual: y.len(),
            });
        }

        // Validate Cb plane size
        if cb.len() < cb_size {
            return Err(Error::BufferSizeMismatch {
                expected: cb_size,
                actual: cb.len(),
            });
        }

        // Validate Cr plane size
        if cr.len() < cr_size {
            return Err(Error::BufferSizeMismatch {
                expected: cr_size,
                actual: cr.len(),
            });
        }

        // Expand planes to MCU-aligned dimensions
        let (mcu_width, mcu_height) =
            sample::mcu_aligned_dimensions(width, height, luma_h as usize, luma_v as usize);
        let (mcu_chroma_w, mcu_chroma_h) =
            (mcu_width / luma_h as usize, mcu_height / luma_v as usize);

        let mcu_y_size = mcu_width
            .checked_mul(mcu_height)
            .ok_or(Error::AllocationFailed)?;
        let mcu_chroma_size = mcu_chroma_w
            .checked_mul(mcu_chroma_h)
            .ok_or(Error::AllocationFailed)?;
        let mut y_mcu = try_alloc_vec(0u8, mcu_y_size)?;
        let mut cb_mcu = try_alloc_vec(0u8, mcu_chroma_size)?;
        let mut cr_mcu = try_alloc_vec(0u8, mcu_chroma_size)?;

        sample::expand_to_mcu_strided(
            y, width, y_stride, height, &mut y_mcu, mcu_width, mcu_height,
        );
        sample::expand_to_mcu_strided(
            cb,
            chroma_width,
            cb_stride,
            chroma_height,
            &mut cb_mcu,
            mcu_chroma_w,
            mcu_chroma_h,
        );
        sample::expand_to_mcu_strided(
            cr,
            chroma_width,
            cr_stride,
            chroma_height,
            &mut cr_mcu,
            mcu_chroma_w,
            mcu_chroma_h,
        );

        // Encode using shared helper. Planar input is already subsampled —
        // `subsampling` is descriptive here, so C's `-quality` auto-rule
        // does not apply.
        self.encode_ycbcr_mcu_to_writer(
            &y_mcu,
            &cb_mcu,
            &cr_mcu,
            width,
            height,
            mcu_width,
            mcu_height,
            chroma_width,
            chroma_height,
            mcu_chroma_w,
            mcu_chroma_h,
            self.subsampling,
            output,
            &enough::Unstoppable,
        )
    }

    /// Encode RGB image data to a writer.
    ///
    /// Use [`max_output_size`](Self::max_output_size) to size a fixed buffer.
    pub fn encode_rgb_to_writer<W: Write>(
        &self,
        rgb_data: &[u8],
        width: u32,
        height: u32,
        output: W,
    ) -> Result<()> {
        self.encode_rgb_to_writer_impl(rgb_data, width, height, output, &enough::Unstoppable)
    }

    /// Stop-aware body of [`encode_rgb_to_writer`](Self::encode_rgb_to_writer).
    /// The public method passes `Unstoppable`; `encode_rgb_with_stop` passes
    /// the caller's token, which is checked in the per-MCU and scan-trial loops.
    fn encode_rgb_to_writer_impl<W: Write>(
        &self,
        rgb_data: &[u8],
        width: u32,
        height: u32,
        output: W,
        stop: &dyn enough::Stop,
    ) -> Result<()> {
        let width = width as usize;
        let height = height as usize;

        let num_pixels = width.checked_mul(height).ok_or(Error::InvalidDimensions {
            width: width as u32,
            height: height as u32,
        })?;

        if self.color_space == JpegColorSpace::Rgb {
            return self.encode_color_as_rgb(rgb_data, 3, width, height, output, stop);
        }
        if self.subsampling == Subsampling::Gray {
            return self.encode_color_as_gray(rgb_data, 3, width, height, output, stop);
        }

        let mut y_plane = try_alloc_vec(0u8, num_pixels)?;
        let mut cb_plane = try_alloc_vec(0u8, num_pixels)?;
        let mut cr_plane = try_alloc_vec(0u8, num_pixels)?;

        if self.c_compat_color {
            convert_rgb_to_ycbcr_c_compat(
                rgb_data,
                &mut y_plane,
                &mut cb_plane,
                &mut cr_plane,
                num_pixels,
            );
        } else {
            (self.simd.color_convert_rgb_to_ycbcr)(
                rgb_data,
                &mut y_plane,
                &mut cb_plane,
                &mut cr_plane,
                num_pixels,
            );
        }

        self.encode_ycbcr_planes_to_writer(
            &y_plane, &cb_plane, &cr_plane, width, height, output, stop,
        )
    }

    /// Encode RGBA image data to a writer.
    ///
    /// Reads 4 bytes per pixel (R, G, B, A), ignores alpha, and encodes to JPEG.
    /// Uses the C mozjpeg-compatible color conversion (no intermediate RGB buffer).
    pub fn encode_rgba_to_writer<W: Write>(
        &self,
        rgba_data: &[u8],
        width: u32,
        height: u32,
        output: W,
    ) -> Result<()> {
        self.encode_rgba_to_writer_impl(rgba_data, width, height, output, &enough::Unstoppable)
    }

    /// Stop-aware strided 4bpp (RGBA/RGBX or BGRA/BGRX) encoder.
    ///
    /// Converts row-by-row with a single-row RGB scratch buffer (no full-frame
    /// intermediate allocation) and routes YCbCr conversion through the encoder's
    /// SIMD/C-compat RGB-to-YCbCr path. Matches `encode_rgb_with_stop`
    /// byte-for-byte when smoothing is 0, which is always true for the
    /// `zencodec` adapter.
    #[cfg(feature = "zencodec")]
    pub(crate) fn encode_strided_4bpp_with_stop(
        &self,
        src: &[u8],
        stride: usize,
        width: u32,
        height: u32,
        is_bgra: bool,
        stop: &dyn enough::Stop,
    ) -> Result<Vec<u8>> {
        validate_dimensions(width, height)?;
        let is_gray = self.subsampling == Subsampling::Gray;
        let row_scratch = (width as usize).saturating_mul(3);
        let extra = if is_gray {
            (width as usize)
                .saturating_mul(height as usize)
                .saturating_add(row_scratch)
        } else {
            row_scratch
        };
        self.check_limits_with_staging(width, height, is_gray, extra)?;

        let w = width as usize;
        let h = height as usize;
        let row_bytes = w
            .checked_mul(4)
            .ok_or(Error::InvalidDimensions { width, height })?;
        if stride < row_bytes {
            return Err(Error::BufferSizeMismatch {
                expected: row_bytes,
                actual: stride,
            });
        }
        let min_len = if h == 0 {
            0
        } else {
            stride
                .checked_mul(h - 1)
                .and_then(|v| v.checked_add(row_bytes))
                .ok_or(Error::InvalidDimensions { width, height })?
        };
        if src.len() < min_len {
            return Err(Error::BufferSizeMismatch {
                expected: min_len,
                actual: src.len(),
            });
        }

        stop.check()?;
        let mut output = Vec::new();
        self.encode_rows_4bpp_to_writer_impl(w, h, is_bgra, &mut output, stop, |y| {
            &src[y * stride..y * stride + row_bytes]
        })?;
        stop.check()?;
        Ok(output)
    }

    /// Returns true if this encoder outputs a single-component grayscale JPEG.
    #[cfg(feature = "zencodec")]
    pub(crate) fn is_grayscale_output(&self) -> bool {
        self.subsampling == Subsampling::Gray
    }

    /// Stop-aware row-provider 4bpp (RGBA/RGBX or BGRA/BGRX) encoder.
    ///
    /// Checks dimensions, limits, and cancellation before allocating, then
    /// streams logical rows using a single-row RGB scratch buffer.
    #[cfg(feature = "zencodec")]
    pub(crate) fn encode_rows_4bpp_with_stop<'a, F>(
        &self,
        width: u32,
        height: u32,
        is_bgra: bool,
        stop: &dyn enough::Stop,
        row_at: F,
    ) -> Result<Vec<u8>>
    where
        F: Fn(usize) -> &'a [u8],
    {
        validate_dimensions(width, height)?;
        let is_gray = self.subsampling == Subsampling::Gray;
        let row_scratch = (width as usize).saturating_mul(3);
        let extra = if is_gray {
            (width as usize)
                .saturating_mul(height as usize)
                .saturating_add(row_scratch)
        } else {
            row_scratch
        };
        self.check_limits_with_staging(width, height, is_gray, extra)?;
        stop.check()?;
        let mut output = Vec::new();
        self.encode_rows_4bpp_to_writer_impl(
            width as usize,
            height as usize,
            is_bgra,
            &mut output,
            stop,
            row_at,
        )?;
        stop.check()?;
        Ok(output)
    }

    /// Stop-aware row-provider 3bpp RGB encoder for strided/banded views.
    ///
    /// Checks dimensions, limits, and cancellation before allocating.
    #[cfg(feature = "zencodec")]
    pub(crate) fn encode_rows_rgb_with_stop<'a, F>(
        &self,
        width: u32,
        height: u32,
        stop: &dyn enough::Stop,
        row_at: F,
    ) -> Result<Vec<u8>>
    where
        F: Fn(usize) -> &'a [u8],
    {
        validate_dimensions(width, height)?;
        let is_gray = self.subsampling == Subsampling::Gray;
        let extra = if is_gray {
            (width as usize).saturating_mul(height as usize)
        } else {
            0
        };
        self.check_limits_with_staging(width, height, is_gray, extra)?;
        stop.check()?;
        let w = width as usize;
        let h = height as usize;
        let num_pixels = w
            .checked_mul(h)
            .ok_or(Error::InvalidDimensions { width, height })?;
        let row_bytes = w
            .checked_mul(3)
            .ok_or(Error::InvalidDimensions { width, height })?;
        let mut output = Vec::new();

        if self.color_space == JpegColorSpace::Rgb {
            if self.subsampling == Subsampling::Gray {
                return Err(Error::UnsupportedFeature(
                    "JpegColorSpace::Rgb cannot be combined with Subsampling::Gray",
                ));
            }
            let mut r_plane = try_alloc_vec(0u8, num_pixels)?;
            let mut g_plane = try_alloc_vec(0u8, num_pixels)?;
            let mut b_plane = try_alloc_vec(0u8, num_pixels)?;
            for y in 0..h {
                if y & 63 == 0 {
                    stop.check()?;
                }
                let raw = row_at(y);
                let row = raw.get(..row_bytes).ok_or(Error::BufferSizeMismatch {
                    expected: row_bytes,
                    actual: raw.len(),
                })?;
                let off = y * w;
                let end = off + w;
                crate::color::deinterleave_3bpp_to_rgb_planes(
                    row,
                    &mut r_plane[off..end],
                    &mut g_plane[off..end],
                    &mut b_plane[off..end],
                );
            }
            self.encode_ycbcr_planes_to_writer(
                &r_plane,
                &g_plane,
                &b_plane,
                w,
                h,
                &mut output,
                stop,
            )?;
            stop.check()?;
            return Ok(output);
        }

        if self.subsampling == Subsampling::Gray {
            let mut gray = try_alloc_vec(0u8, num_pixels)?;
            for y in 0..h {
                if y & 63 == 0 {
                    stop.check()?;
                }
                let raw = row_at(y);
                let row = raw.get(..row_bytes).ok_or(Error::BufferSizeMismatch {
                    expected: row_bytes,
                    actual: raw.len(),
                })?;
                let off = y * w;
                crate::color::convert_rgb_to_gray(row, &mut gray[off..off + w], w, 1);
            }
            self.encode_gray_to_writer_impl(&gray, width, height, &mut output, stop)?;
            stop.check()?;
            return Ok(output);
        }

        let mut y_plane = try_alloc_vec(0u8, num_pixels)?;
        let mut cb_plane = try_alloc_vec(0u8, num_pixels)?;
        let mut cr_plane = try_alloc_vec(0u8, num_pixels)?;
        for y in 0..h {
            if y & 63 == 0 {
                stop.check()?;
            }
            let raw = row_at(y);
            let row = raw.get(..row_bytes).ok_or(Error::BufferSizeMismatch {
                expected: row_bytes,
                actual: raw.len(),
            })?;
            let off = y * w;
            let end = off + w;
            if self.c_compat_color {
                convert_rgb_to_ycbcr_c_compat(
                    row,
                    &mut y_plane[off..end],
                    &mut cb_plane[off..end],
                    &mut cr_plane[off..end],
                    w,
                );
            } else {
                (self.simd.color_convert_rgb_to_ycbcr)(
                    row,
                    &mut y_plane[off..end],
                    &mut cb_plane[off..end],
                    &mut cr_plane[off..end],
                    w,
                );
            }
        }
        self.encode_ycbcr_planes_to_writer(
            &y_plane,
            &cb_plane,
            &cr_plane,
            w,
            h,
            &mut output,
            stop,
        )?;
        stop.check()?;
        Ok(output)
    }

    /// Stop-aware row-provider 1bpp grayscale encoder for strided/banded views.
    ///
    /// Checks dimensions, limits, and cancellation before allocating.
    #[cfg(feature = "zencodec")]
    pub(crate) fn encode_rows_gray_with_stop<'a, F>(
        &self,
        width: u32,
        height: u32,
        stop: &dyn enough::Stop,
        row_at: F,
    ) -> Result<Vec<u8>>
    where
        F: Fn(usize) -> &'a [u8],
    {
        validate_dimensions(width, height)?;
        let extra = (width as usize).saturating_mul(height as usize);
        self.check_limits_with_staging(width, height, true, extra)?;
        stop.check()?;
        let w = width as usize;
        let h = height as usize;
        let num_pixels = w
            .checked_mul(h)
            .ok_or(Error::InvalidDimensions { width, height })?;
        let mut gray = try_alloc_vec(0u8, num_pixels)?;
        for y in 0..h {
            if y & 63 == 0 {
                stop.check()?;
            }
            let raw = row_at(y);
            let row = raw.get(..w).ok_or(Error::BufferSizeMismatch {
                expected: w,
                actual: raw.len(),
            })?;
            let off = y * w;
            gray[off..off + w].copy_from_slice(row);
        }
        let mut output = Vec::new();
        self.encode_gray_to_writer_impl(&gray, width, height, &mut output, stop)?;
        stop.check()?;
        Ok(output)
    }

    #[cfg(feature = "zencodec")]
    #[inline]
    fn strip_4bpp_row_to_rgb(row: &[u8], row_rgb: &mut [u8], is_bgra: bool) -> Result<()> {
        let conv_res = if is_bgra {
            garb::bytes::bgra_to_rgb(row, row_rgb)
        } else {
            garb::bytes::rgba_to_rgb(row, row_rgb)
        };
        conv_res.map_err(|_| Error::BufferSizeMismatch {
            expected: row_rgb.len() / 3 * 4,
            actual: row.len(),
        })
    }

    #[cfg(feature = "zencodec")]
    #[allow(clippy::too_many_arguments)]
    fn encode_rows_4bpp_to_writer_impl<'a, W: Write, F>(
        &self,
        width: usize,
        height: usize,
        is_bgra: bool,
        output: W,
        stop: &dyn enough::Stop,
        row_at: F,
    ) -> Result<()>
    where
        F: Fn(usize) -> &'a [u8],
    {
        let num_pixels = width.checked_mul(height).ok_or(Error::InvalidDimensions {
            width: width as u32,
            height: height as u32,
        })?;
        let row_bytes = width.checked_mul(4).ok_or(Error::InvalidDimensions {
            width: width as u32,
            height: height as u32,
        })?;

        if self.color_space == JpegColorSpace::Rgb {
            if self.subsampling == Subsampling::Gray {
                return Err(Error::UnsupportedFeature(
                    "JpegColorSpace::Rgb cannot be combined with Subsampling::Gray",
                ));
            }
            let mut r_plane = try_alloc_vec(0u8, num_pixels)?;
            let mut g_plane = try_alloc_vec(0u8, num_pixels)?;
            let mut b_plane = try_alloc_vec(0u8, num_pixels)?;
            for y in 0..height {
                if y & 63 == 0 {
                    stop.check()?;
                }
                let raw = row_at(y);
                let row = raw.get(..row_bytes).ok_or(Error::BufferSizeMismatch {
                    expected: row_bytes,
                    actual: raw.len(),
                })?;
                let off = y * width;
                let end = off + width;
                crate::color::deinterleave_4bpp_to_rgb_planes(
                    row,
                    &mut r_plane[off..end],
                    &mut g_plane[off..end],
                    &mut b_plane[off..end],
                    is_bgra,
                );
            }
            return self.encode_ycbcr_planes_to_writer(
                &r_plane, &g_plane, &b_plane, width, height, output, stop,
            );
        }

        if self.subsampling == Subsampling::Gray {
            let mut gray = try_alloc_vec(0u8, num_pixels)?;
            let mut row_rgb = try_alloc_vec(0u8, width * 3)?;
            for y in 0..height {
                if y & 63 == 0 {
                    stop.check()?;
                }
                let raw = row_at(y);
                let row = raw.get(..row_bytes).ok_or(Error::BufferSizeMismatch {
                    expected: row_bytes,
                    actual: raw.len(),
                })?;
                Self::strip_4bpp_row_to_rgb(row, &mut row_rgb, is_bgra)?;
                let off = y * width;
                crate::color::convert_rgb_to_gray(&row_rgb, &mut gray[off..off + width], width, 1);
            }
            return self.encode_gray_to_writer_impl(
                &gray,
                width as u32,
                height as u32,
                output,
                stop,
            );
        }

        let mut y_plane = try_alloc_vec(0u8, num_pixels)?;
        let mut cb_plane = try_alloc_vec(0u8, num_pixels)?;
        let mut cr_plane = try_alloc_vec(0u8, num_pixels)?;
        let mut row_rgb = try_alloc_vec(0u8, width * 3)?;

        for y in 0..height {
            if y & 63 == 0 {
                stop.check()?;
            }
            let raw = row_at(y);
            let row = raw.get(..row_bytes).ok_or(Error::BufferSizeMismatch {
                expected: row_bytes,
                actual: raw.len(),
            })?;
            Self::strip_4bpp_row_to_rgb(row, &mut row_rgb, is_bgra)?;
            let off = y * width;
            let end = off + width;
            if self.c_compat_color {
                convert_rgb_to_ycbcr_c_compat(
                    &row_rgb,
                    &mut y_plane[off..end],
                    &mut cb_plane[off..end],
                    &mut cr_plane[off..end],
                    width,
                );
            } else {
                (self.simd.color_convert_rgb_to_ycbcr)(
                    &row_rgb,
                    &mut y_plane[off..end],
                    &mut cb_plane[off..end],
                    &mut cr_plane[off..end],
                    width,
                );
            }
        }

        self.encode_ycbcr_planes_to_writer(
            &y_plane, &cb_plane, &cr_plane, width, height, output, stop,
        )
    }

    /// Stop-aware body of [`encode_rgba_to_writer`](Self::encode_rgba_to_writer).
    fn encode_rgba_to_writer_impl<W: Write>(
        &self,
        rgba_data: &[u8],
        width: u32,
        height: u32,
        output: W,
        stop: &dyn enough::Stop,
    ) -> Result<()> {
        let width = width as usize;
        let height = height as usize;

        let num_pixels = width.checked_mul(height).ok_or(Error::InvalidDimensions {
            width: width as u32,
            height: height as u32,
        })?;

        if self.color_space == JpegColorSpace::Rgb {
            return self.encode_color_as_rgb(rgba_data, 4, width, height, output, stop);
        }
        if self.subsampling == Subsampling::Gray {
            return self.encode_color_as_gray(rgba_data, 4, width, height, output, stop);
        }

        let mut y_plane = try_alloc_vec(0u8, num_pixels)?;
        let mut cb_plane = try_alloc_vec(0u8, num_pixels)?;
        let mut cr_plane = try_alloc_vec(0u8, num_pixels)?;

        crate::color::convert_rgba_to_ycbcr_c_compat(
            rgba_data,
            &mut y_plane,
            &mut cb_plane,
            &mut cr_plane,
            num_pixels,
        );

        self.encode_ycbcr_planes_to_writer(
            &y_plane, &cb_plane, &cr_plane, width, height, output, stop,
        )
    }

    /// [`Subsampling::Gray`] with color input: compute only the luma plane
    /// (C mozjpeg's `rgb_gray_convert`, i.e. the exact Y of its YCbCr
    /// conversion) and encode it as a single-component JPEG.
    ///
    /// `bytes_per_pixel` is 3 for RGB or 4 for RGBA/RGBX (the 4th byte is
    /// ignored).
    fn encode_color_as_gray<W: Write>(
        &self,
        pixels: &[u8],
        bytes_per_pixel: usize,
        width: usize,
        height: usize,
        output: W,
        stop: &dyn enough::Stop,
    ) -> Result<()> {
        let num_pixels = width.checked_mul(height).ok_or(Error::InvalidDimensions {
            width: width as u32,
            height: height as u32,
        })?;
        let mut gray = try_alloc_vec(0u8, num_pixels)?;
        if bytes_per_pixel == 3 {
            crate::color::convert_rgb_to_gray(pixels, &mut gray, width, height);
        } else {
            for (g, px) in gray.iter_mut().zip(pixels.chunks_exact(bytes_per_pixel)) {
                *g = crate::color::rgb_to_gray(px[0], px[1], px[2]);
            }
        }
        self.encode_gray_to_writer_impl(&gray, width as u32, height as u32, output, stop)
    }

    /// [`JpegColorSpace::Rgb`]: split the channels into planes without any
    /// color transform (C mozjpeg's `rgb_rgb_convert`) and run them through
    /// the three-component pipeline in the Y/Cb/Cr slots.
    ///
    /// `bytes_per_pixel` is 3 for RGB or 4 for RGBA/RGBX (the 4th byte is
    /// ignored).
    fn encode_color_as_rgb<W: Write>(
        &self,
        pixels: &[u8],
        bytes_per_pixel: usize,
        width: usize,
        height: usize,
        output: W,
        stop: &dyn enough::Stop,
    ) -> Result<()> {
        if self.subsampling == Subsampling::Gray {
            return Err(Error::UnsupportedFeature(
                "JpegColorSpace::Rgb cannot be combined with Subsampling::Gray",
            ));
        }
        let num_pixels = width.checked_mul(height).ok_or(Error::InvalidDimensions {
            width: width as u32,
            height: height as u32,
        })?;
        let expected = num_pixels
            .checked_mul(bytes_per_pixel)
            .ok_or(Error::InvalidDimensions {
                width: width as u32,
                height: height as u32,
            })?;
        let slice = pixels.get(..expected).ok_or(Error::BufferSizeMismatch {
            expected,
            actual: pixels.len(),
        })?;
        let mut r_plane = try_alloc_vec(0u8, num_pixels)?;
        let mut g_plane = try_alloc_vec(0u8, num_pixels)?;
        let mut b_plane = try_alloc_vec(0u8, num_pixels)?;
        match bytes_per_pixel {
            3 => crate::color::deinterleave_3bpp_to_rgb_planes(
                slice,
                &mut r_plane,
                &mut g_plane,
                &mut b_plane,
            ),
            4 => crate::color::deinterleave_4bpp_to_rgb_planes(
                slice,
                &mut r_plane,
                &mut g_plane,
                &mut b_plane,
                false,
            ),
            _ => {
                return Err(Error::UnsupportedFeature(
                    "encode_color_as_rgb requires 3 or 4 bytes per pixel",
                ));
            }
        }
        self.encode_ycbcr_planes_to_writer(
            &r_plane, &g_plane, &b_plane, width, height, output, stop,
        )
    }

    /// Internal helper: downsample, MCU-align, and encode Y/Cb/Cr planes.
    #[allow(clippy::too_many_arguments)]
    fn encode_ycbcr_planes_to_writer<W: Write>(
        &self,
        y_plane: &[u8],
        cb_plane: &[u8],
        cr_plane: &[u8],
        width: usize,
        height: usize,
        output: W,
        stop: &dyn enough::Stop,
    ) -> Result<()> {
        // C's deferred `-quality` rule can override the sampling when no
        // explicit `-sample` equivalent was given (exact mode only). RGB
        // output is never subsampled (`jpeg_set_colorspace(JCS_RGB)` sets
        // 1x1 for every component).
        let sampling = if self.color_space == JpegColorSpace::Rgb {
            Subsampling::S444
        } else {
            self.c_sampling()
        };
        let (luma_h, luma_v) = sampling.luma_factors();
        let (mut chroma_width, mut chroma_height) =
            sample::subsampled_dimensions(width, height, luma_h as usize, luma_v as usize);

        let (mcu_width, mcu_height) =
            sample::mcu_aligned_dimensions(width, height, luma_h as usize, luma_v as usize);
        let (mcu_chroma_w, mcu_chroma_h) =
            (mcu_width / luma_h as usize, mcu_height / luma_v as usize);

        // C mozjpeg applies INPUT_SMOOTHING inside the downsample stage on
        // the converted planes (jcsample.c): components at the max factors
        // get fullsize_smooth_downsample (always luma, and chroma under
        // 1x1), chroma under 2x2 gets h2v2_smooth_downsample, and other
        // chroma ratios get plain downsampling (C emits a SMOOTH_NOTIMPL
        // trace). MozjpegExact reproduces this; Optimized keeps the cheaper
        // RGB-domain smoothing applied by the entry points.
        let c_smooth = self.exact_mode() && self.smoothing > 0;
        let c_smooth_h2v2 = c_smooth && luma_h == 2 && luma_v == 2;
        let c_smooth_fullsize = c_smooth && luma_h == 1 && luma_v == 1;

        // In MozjpegExact mode, horizontally-downsampled planes must match
        // C byte-for-byte: C expands the *input* to the padded output width
        // before averaging, so its alternating rounding bias acts on the
        // padding columns too (instead of flat edge replication).
        // (The 2x2 smoothing arm above takes precedence; h2v1 chroma still
        // lands here when smoothing is on, matching C's plain downsample.)
        let c_padded_chroma = self.exact_mode() && luma_h == 2;

        // The smoothed kernels write the component's block-padded plane —
        // for 2x2 that is exactly the MCU-aligned chroma extent.
        let block_chroma_w = chroma_width.div_ceil(DCTSIZE) * DCTSIZE;
        let block_chroma_h = chroma_height.div_ceil(DCTSIZE) * DCTSIZE;
        let (subsampled_stride, subsampled_rows) = if c_smooth_h2v2 || c_smooth_fullsize {
            (block_chroma_w, block_chroma_h)
        } else if c_padded_chroma {
            (mcu_chroma_w, chroma_height)
        } else {
            (chroma_width, chroma_height)
        };
        let chroma_size = subsampled_stride
            .checked_mul(subsampled_rows)
            .ok_or(Error::AllocationFailed)?;
        let mut cb_subsampled = try_alloc_vec(0u8, chroma_size)?;
        let mut cr_subsampled = try_alloc_vec(0u8, chroma_size)?;

        if c_smooth_h2v2 {
            sample::h2v2_smooth_downsample(
                cb_plane,
                width,
                height,
                block_chroma_w,
                &mut cb_subsampled,
                self.smoothing as i64,
            );
            sample::h2v2_smooth_downsample(
                cr_plane,
                width,
                height,
                block_chroma_w,
                &mut cr_subsampled,
                self.smoothing as i64,
            );
            chroma_width = block_chroma_w;
            chroma_height = block_chroma_h;
        } else if c_smooth_fullsize {
            sample::fullsize_smooth_downsample(
                cb_plane,
                width,
                height,
                block_chroma_w,
                &mut cb_subsampled,
                self.smoothing as i64,
            );
            sample::fullsize_smooth_downsample(
                cr_plane,
                width,
                height,
                block_chroma_w,
                &mut cr_subsampled,
                self.smoothing as i64,
            );
            chroma_width = block_chroma_w;
            chroma_height = block_chroma_h;
        } else if c_padded_chroma {
            let rows = sample::downsample_plane_h2_c_padded(
                cb_plane,
                width,
                height,
                luma_v as usize,
                mcu_chroma_w,
                &mut cb_subsampled,
            );
            debug_assert_eq!(rows, chroma_height);
            let rows = sample::downsample_plane_h2_c_padded(
                cr_plane,
                width,
                height,
                luma_v as usize,
                mcu_chroma_w,
                &mut cr_subsampled,
            );
            debug_assert_eq!(rows, chroma_height);
            chroma_width = mcu_chroma_w;
        } else {
            sample::downsample_plane(
                cb_plane,
                width,
                height,
                luma_h as usize,
                luma_v as usize,
                &mut cb_subsampled,
            );
            sample::downsample_plane(
                cr_plane,
                width,
                height,
                luma_h as usize,
                luma_v as usize,
                &mut cr_subsampled,
            );
        }

        // Luma always carries the max sampling factors, so under C input
        // smoothing it gets the fullsize kernel, written at the
        // block-padded extent (padding columns inside real blocks are
        // smoothed edge-expanded values, not replicated rows).
        let mut y_smoothed = Vec::new();
        let (y_plane_w, y_plane_h) = if c_smooth {
            let bw = width.div_ceil(DCTSIZE) * DCTSIZE;
            let bh = height.div_ceil(DCTSIZE) * DCTSIZE;
            y_smoothed = try_alloc_vec(0u8, bw.checked_mul(bh).ok_or(Error::AllocationFailed)?)?;
            sample::fullsize_smooth_downsample(
                y_plane,
                width,
                height,
                bw,
                &mut y_smoothed,
                self.smoothing as i64,
            );
            (bw, bh)
        } else {
            (width, height)
        };
        let y_plane = if c_smooth { &y_smoothed[..] } else { y_plane };

        let mcu_y_size = mcu_width
            .checked_mul(mcu_height)
            .ok_or(Error::AllocationFailed)?;
        let mcu_chroma_size = mcu_chroma_w
            .checked_mul(mcu_chroma_h)
            .ok_or(Error::AllocationFailed)?;
        let mut y_mcu = try_alloc_vec(0u8, mcu_y_size)?;
        let mut cb_mcu = try_alloc_vec(0u8, mcu_chroma_size)?;
        let mut cr_mcu = try_alloc_vec(0u8, mcu_chroma_size)?;

        sample::expand_to_mcu(
            y_plane, y_plane_w, y_plane_h, &mut y_mcu, mcu_width, mcu_height,
        );
        sample::expand_to_mcu(
            &cb_subsampled,
            chroma_width,
            chroma_height,
            &mut cb_mcu,
            mcu_chroma_w,
            mcu_chroma_h,
        );
        sample::expand_to_mcu(
            &cr_subsampled,
            chroma_width,
            chroma_height,
            &mut cr_mcu,
            mcu_chroma_w,
            mcu_chroma_h,
        );

        self.encode_ycbcr_mcu_to_writer(
            &y_mcu,
            &cb_mcu,
            &cr_mcu,
            width,
            height,
            mcu_width,
            mcu_height,
            chroma_width,
            chroma_height,
            mcu_chroma_w,
            mcu_chroma_h,
            sampling,
            output,
            stop,
        )
    }

    /// Internal helper: Encode MCU-aligned YCbCr planes to JPEG.
    ///
    /// This is the shared encoding logic used by both `encode_rgb_to_writer`
    /// and `encode_ycbcr_planar_to_writer`. Under [`JpegColorSpace::Rgb`] the
    /// three planes are R, G and B (4:4:4) and, as in C's `JCS_RGB`, every
    /// component uses quantization table 0 and Huffman slot 0. The Cb/Cr
    /// ("chroma") tables below then hold the same content as the luma ones,
    /// and optimized tables are built from the joint statistics.
    #[allow(clippy::too_many_arguments)]
    fn encode_ycbcr_mcu_to_writer<W: Write>(
        &self,
        y_mcu: &[u8],
        cb_mcu: &[u8],
        cr_mcu: &[u8],
        width: usize,
        height: usize,
        mcu_width: usize,
        mcu_height: usize,
        chroma_width: usize,
        chroma_height: usize,
        mcu_chroma_w: usize,
        mcu_chroma_h: usize,
        sampling: Subsampling,
        output: W,
        stop: &dyn enough::Stop,
    ) -> Result<()> {
        // Every entry point routes Subsampling::Gray to the single-component
        // path; reaching here with it would write a 1-component SOF over
        // 3-component scans.
        if sampling == Subsampling::Gray {
            return Err(Error::InternalError(
                "grayscale output reached the 3-component pipeline",
            ));
        }
        let (luma_h, luma_v) = sampling.luma_factors();
        let rgb = self.color_space == JpegColorSpace::Rgb;

        // Step 4: Create quantization tables
        let (luma_qtable, chroma_qtable) = {
            // Chroma quality falls back to luma quality when unset —
            // bit-identical to pre-chroma_quality callers.
            let chroma_q = self.chroma_quality.unwrap_or(self.quality);
            let (default_luma, default_chroma) = crate::quant::create_quant_tables_split(
                self.quality,
                self.chroma_quality,
                self.quant_table_idx,
                self.force_baseline,
            );
            let luma = if let Some(ref custom) = self.custom_luma_qtable {
                crate::quant::create_quant_table(custom, self.quality, self.force_baseline)
            } else {
                default_luma
            };
            let chroma = if rgb {
                // JCS_RGB: every component uses quant table 0.
                luma
            } else if let Some(ref custom) = self.custom_chroma_qtable {
                crate::quant::create_quant_table(custom, chroma_q, self.force_baseline)
            } else {
                default_chroma
            };
            (luma, chroma)
        };

        // Step 5: Create Huffman tables (standard tables). C codes every
        // JCS_RGB component with slot 0, so in RGB mode the tables used for
        // G and B are the luma ones (also trellis's rate model for them).
        let dc_luma_huff = create_std_dc_luma_table();
        let ac_luma_huff = create_std_ac_luma_table();
        let (dc_chroma_huff, ac_chroma_huff) = if rgb {
            (dc_luma_huff.clone(), ac_luma_huff.clone())
        } else {
            (create_std_dc_chroma_table(), create_std_ac_chroma_table())
        };

        let dc_luma_derived = DerivedTable::from_huff_table(&dc_luma_huff, true)?;
        let dc_chroma_derived = DerivedTable::from_huff_table(&dc_chroma_huff, true)?;
        let ac_luma_derived = DerivedTable::from_huff_table(&ac_luma_huff, false)?;
        let ac_chroma_derived = DerivedTable::from_huff_table(&ac_chroma_huff, false)?;

        // Huffman slot of components 1 and 2 (Cb/Cr, or G/B sharing R's).
        let chroma_slot: usize = if rgb { 0 } else { 1 };

        // Step 6: Set up components
        let mut components = create_ycbcr_components(sampling);
        if rgb {
            // jpeg_set_colorspace(JCS_RGB): SET_COMP(ci, 'R'/'G'/'B', 1,1, 0, 0,0)
            for (comp, id) in components.iter_mut().zip(*b"RGB") {
                comp.component_id = id;
                comp.quant_tbl_no = 0;
                comp.dc_tbl_no = 0;
                comp.ac_tbl_no = 0;
            }
        }

        // Step 7: Write JPEG file
        let mut marker_writer = MarkerWriter::new(output);

        // SOI
        marker_writer.write_soi()?;

        if rgb {
            // JFIF requires YCbCr; RGB is flagged with Adobe APP14
            // transform 0 instead (C's write_Adobe_marker for JCS_RGB).
            marker_writer.write_adobe_app14(0)?;
        } else {
            // APP0 (JFIF) with pixel density
            marker_writer.write_jfif_app0(
                self.pixel_density.unit as u8,
                self.pixel_density.x,
                self.pixel_density.y,
            )?;
        }

        // APP1 (EXIF) - if present
        if let Some(ref exif) = self.exif_data {
            marker_writer.write_app1_exif(exif)?;
        }

        // APP1 (XMP) - if present
        if let Some(ref xmp) = self.xmp_data {
            marker_writer.write_app1_xmp(xmp)?;
        }

        // ICC profile (if present)
        if let Some(ref icc) = self.icc_profile {
            marker_writer.write_icc_profile(icc)?;
        }

        // Custom APP markers
        for (app_num, data) in &self.custom_markers {
            marker_writer.write_app(*app_num, data)?;
        }

        // DQT (quantization tables in zigzag order) - combined into single marker
        let luma_qtable_zz = natural_to_zigzag(&luma_qtable.values);
        let chroma_qtable_zz = natural_to_zigzag(&chroma_qtable.values);
        if rgb {
            marker_writer.write_dqt(0, &luma_qtable_zz, false)?;
        } else {
            marker_writer.write_dqt_multiple(&[
                (0, &luma_qtable_zz, false),
                (1, &chroma_qtable_zz, false),
            ])?;
        }

        // SOF
        marker_writer.write_sof(
            self.progressive,
            8,
            height as u16,
            width as u16,
            &components,
        )?;

        // DRI (restart interval) - if enabled. C emits it right before SOS
        // (after the scan's DHT); exact mode writes it in the buffered arms,
        // and progressive mode emits it per scan since the rows form
        // converts against each scan's own MCUs_per_row.
        let baseline_restart = self.effective_restart(mcu_width / (DCTSIZE * luma_h as usize));
        if baseline_restart > 0 && !self.exact_mode() && !self.progressive {
            marker_writer.write_dri(baseline_restart as u16)?;
        }

        // DHT (Huffman tables) - written here for non-optimized modes,
        // or later after frequency counting for optimized modes.
        // Exact trellis writes its C slot tables in the buffered arms below,
        // and exact-mode baseline always takes the buffered arm (for C's
        // dummy-block synthesis), which writes its own DHT and DRI.
        if !self.optimize_huffman
            && !self.use_exact_trellis()
            && !(self.exact_mode() && !self.progressive)
        {
            if rgb {
                marker_writer
                    .write_dht_multiple(&[(0, false, &dc_luma_huff), (0, true, &ac_luma_huff)])?;
            } else if self.exact_mode() {
                // C emit_multi_dht order: dc then ac per scan component.
                marker_writer.write_dht_multiple(&[
                    (0, false, &dc_luma_huff),
                    (0, true, &ac_luma_huff),
                    (1, false, &dc_chroma_huff),
                    (1, true, &ac_chroma_huff),
                ])?;
            } else {
                // Combine all tables into single DHT marker for smaller file size
                marker_writer.write_dht_multiple(&[
                    (0, false, &dc_luma_huff),
                    (1, false, &dc_chroma_huff),
                    (0, true, &ac_luma_huff),
                    (1, true, &ac_chroma_huff),
                ])?;
            }
        }

        if self.progressive {
            // Progressive mode: Store all blocks, then encode multiple scans
            let mcu_rows = mcu_height / (DCTSIZE * luma_v as usize);
            let mcu_cols = mcu_width / (DCTSIZE * luma_h as usize);
            let num_y_blocks = mcu_rows
                .checked_mul(mcu_cols)
                .and_then(|n| n.checked_mul(luma_h as usize))
                .and_then(|n| n.checked_mul(luma_v as usize))
                .ok_or(Error::AllocationFailed)?;
            let num_chroma_blocks = mcu_rows
                .checked_mul(mcu_cols)
                .ok_or(Error::AllocationFailed)?;

            // Collect all quantized blocks
            let mut y_blocks = try_alloc_vec_array::<i16, DCTSIZE2>(num_y_blocks)?;
            let mut cb_blocks = try_alloc_vec_array::<i16, DCTSIZE2>(num_chroma_blocks)?;
            let mut cr_blocks = try_alloc_vec_array::<i16, DCTSIZE2>(num_chroma_blocks)?;

            // Optionally collect raw DCT for DC trellis / exact mode
            let exact_trellis = self.use_exact_trellis();
            let dc_trellis_enabled =
                self.trellis.enabled && (self.trellis.dc_enabled || exact_trellis);
            let mut y_raw_dct = if dc_trellis_enabled {
                Some(try_alloc_vec_array::<i32, DCTSIZE2>(num_y_blocks)?)
            } else {
                None
            };
            let mut cb_raw_dct = if dc_trellis_enabled {
                Some(try_alloc_vec_array::<i32, DCTSIZE2>(num_chroma_blocks)?)
            } else {
                None
            };
            let mut cr_raw_dct = if dc_trellis_enabled {
                Some(try_alloc_vec_array::<i32, DCTSIZE2>(num_chroma_blocks)?)
            } else {
                None
            };

            self.collect_blocks(
                y_mcu,
                mcu_width,
                mcu_height,
                cb_mcu,
                cr_mcu,
                mcu_chroma_w,
                mcu_chroma_h,
                &luma_qtable.values,
                &chroma_qtable.values,
                &ac_luma_derived,
                &ac_chroma_derived,
                &mut y_blocks,
                &mut cb_blocks,
                &mut cr_blocks,
                y_raw_dct.as_deref_mut(),
                cb_raw_dct.as_deref_mut(),
                cr_raw_dct.as_deref_mut(),
                luma_h,
                luma_v,
                stop,
            )?;

            // C's compress_first_pass synthesizes right-edge/bottom dummy
            // blocks (zero AC, DC copied) instead of DCT-ing the replicated
            // pad region. `run_exact_trellis` does this internally; apply it
            // here for exact emission without the exact quantizer
            // (C's `-notrellis`).
            if self.exact_mode() && !exact_trellis {
                let y_grid = ComponentGrid {
                    width_in_blocks: width.div_ceil(DCTSIZE),
                    height_in_blocks: height.div_ceil(DCTSIZE),
                    h_samp: luma_h as usize,
                    v_samp: luma_v as usize,
                    mcu_cols,
                    mcu_rows,
                };
                let c_grid = ComponentGrid {
                    width_in_blocks: mcu_cols,
                    height_in_blocks: mcu_rows,
                    h_samp: 1,
                    v_samp: 1,
                    mcu_cols,
                    mcu_rows,
                };
                fill_main_pass_dummies(&mut y_blocks, &y_grid);
                fill_main_pass_dummies(&mut cb_blocks, &c_grid);
                fill_main_pass_dummies(&mut cr_blocks, &c_grid);
            }

            // C mozjpeg trellis passes (exact mode) or optimized trellis
            let mut exact_tables = None;
            if exact_trellis {
                if let (Some(y_raw), Some(cb_raw), Some(cr_raw)) = (
                    y_raw_dct.as_deref(),
                    cb_raw_dct.as_deref(),
                    cr_raw_dct.as_deref(),
                ) {
                    let y_grid = ComponentGrid {
                        width_in_blocks: width.div_ceil(DCTSIZE),
                        height_in_blocks: height.div_ceil(DCTSIZE),
                        h_samp: luma_h as usize,
                        v_samp: luma_v as usize,
                        mcu_cols,
                        mcu_rows,
                    };
                    let c_grid = ComponentGrid {
                        width_in_blocks: mcu_cols,
                        height_in_blocks: mcu_rows,
                        h_samp: 1,
                        v_samp: 1,
                        mcu_cols,
                        mcu_rows,
                    };
                    let std_tables = StdHuffTables {
                        dc_luma: &dc_luma_huff,
                        dc_chroma: &dc_chroma_huff,
                        ac_luma: &ac_luma_huff,
                        ac_chroma: &ac_chroma_huff,
                    };
                    let mut comps = [
                        ExactComponent {
                            blocks: &mut y_blocks,
                            raw: y_raw,
                            grid: y_grid,
                            qtbl: &luma_qtable.values,
                            dc_tbl_no: 0,
                            ac_tbl_no: 0,
                            blocks_per_mcu: (luma_h * luma_v) as usize,
                        },
                        ExactComponent {
                            blocks: &mut cb_blocks,
                            raw: cb_raw,
                            grid: c_grid,
                            qtbl: &chroma_qtable.values,
                            dc_tbl_no: chroma_slot,
                            ac_tbl_no: chroma_slot,
                            blocks_per_mcu: 1,
                        },
                        ExactComponent {
                            blocks: &mut cr_blocks,
                            raw: cr_raw,
                            grid: c_grid,
                            qtbl: &chroma_qtable.values,
                            dc_tbl_no: chroma_slot,
                            ac_tbl_no: chroma_slot,
                            blocks_per_mcu: 1,
                        },
                    ];
                    exact_tables = Some(run_exact_trellis(
                        &mut comps,
                        true,
                        self.optimize_huffman,
                        RestartSpec {
                            interval: self.restart_interval as usize,
                            rows: self.restart_in_rows as usize,
                        },
                        &std_tables,
                        &self.trellis,
                    )?);
                }
            } else {
                // Run DC trellis optimization if enabled
                // C mozjpeg processes DC trellis row by row (each row is an independent chain)
                if dc_trellis_enabled {
                    let h = luma_h as usize;
                    let v = luma_v as usize;
                    let y_block_cols = mcu_cols * h;
                    let y_block_rows = mcu_rows * v;

                    if let Some(ref y_raw) = y_raw_dct {
                        run_dc_trellis_by_row(
                            y_raw,
                            &mut y_blocks,
                            luma_qtable.values[0],
                            &dc_luma_derived,
                            self.trellis.lambda_log_scale1,
                            self.trellis.lambda_log_scale2,
                            y_block_rows,
                            y_block_cols,
                            mcu_cols,
                            h,
                            v,
                            self.trellis.delta_dc_weight,
                        );
                    }
                    // Chroma has 1x1 per MCU, so MCU order = row order
                    if let Some(ref cb_raw) = cb_raw_dct {
                        run_dc_trellis_by_row(
                            cb_raw,
                            &mut cb_blocks,
                            chroma_qtable.values[0],
                            &dc_chroma_derived,
                            self.trellis.lambda_log_scale1,
                            self.trellis.lambda_log_scale2,
                            mcu_rows,
                            mcu_cols,
                            mcu_cols,
                            1,
                            1,
                            self.trellis.delta_dc_weight,
                        );
                    }
                    if let Some(ref cr_raw) = cr_raw_dct {
                        run_dc_trellis_by_row(
                            cr_raw,
                            &mut cr_blocks,
                            chroma_qtable.values[0],
                            &dc_chroma_derived,
                            self.trellis.lambda_log_scale1,
                            self.trellis.lambda_log_scale2,
                            mcu_rows,
                            mcu_cols,
                            mcu_cols,
                            1,
                            1,
                            self.trellis.delta_dc_weight,
                        );
                    }
                }

                // Run EOB optimization if enabled (cross-block EOBRUN optimization)
                if self.trellis.enabled && self.trellis.eob_opt {
                    use crate::trellis::{estimate_block_eob_info, optimize_eob_runs};

                    // Y component
                    let y_eob_info: Vec<_> = y_blocks
                        .iter()
                        .map(|block| estimate_block_eob_info(block, &ac_luma_derived, 1, 63))
                        .collect();
                    optimize_eob_runs(&mut y_blocks, &y_eob_info, &ac_luma_derived, 1, 63);

                    // Cb component
                    let cb_eob_info: Vec<_> = cb_blocks
                        .iter()
                        .map(|block| estimate_block_eob_info(block, &ac_chroma_derived, 1, 63))
                        .collect();
                    optimize_eob_runs(&mut cb_blocks, &cb_eob_info, &ac_chroma_derived, 1, 63);

                    // Cr component
                    let cr_eob_info: Vec<_> = cr_blocks
                        .iter()
                        .map(|block| estimate_block_eob_info(block, &ac_chroma_derived, 1, 63))
                        .collect();
                    optimize_eob_runs(&mut cr_blocks, &cr_eob_info, &ac_chroma_derived, 1, 63);
                }
            }

            // Generate progressive scan script
            let (scans, scan_dri_flags) = if self.optimize_scans {
                // When optimize_scans is enabled, use the scan optimizer to find
                // the best frequency split and Al levels, including SA refinement.
                // DIVERGENCE from C (see DIVERGENCES.md): C searches only for
                // YCbCr; under JCS_RGB it ignores optimize_scans and uses the
                // all-purpose script. RGB here runs the search too.
                self.optimize_progressive_scans(
                    3, // num_components
                    &y_blocks,
                    &cb_blocks,
                    &cr_blocks,
                    mcu_rows,
                    mcu_cols,
                    luma_h,
                    luma_v,
                    width,
                    height,
                    chroma_width,
                    chroma_height,
                    &dc_luma_derived,
                    &dc_chroma_derived,
                    &ac_luma_derived,
                    &ac_chroma_derived,
                    stop,
                )?
            } else {
                // Use C mozjpeg's 9-scan JCP_MAX_COMPRESSION script.
                // This matches jcparam.c lines 932-947 (the JCP_MAX_COMPRESSION branch).
                // mozjpeg-sys defaults to JCP_MAX_COMPRESSION profile, which uses:
                // - DC with no successive approximation (Al=0)
                // - 8/9 frequency split for luma with successive approximation
                // - No successive approximation for chroma
                // C uses that script only for YCbCr; JCS_RGB gets the
                // all-purpose script with luma-style SA on every channel.
                let script = if rgb {
                    generate_mozjpeg_max_compression_generic_scans(3)
                } else {
                    generate_mozjpeg_max_compression_scans(3)
                };
                (script, None)
            };

            // Build Huffman tables and encode scans
            //
            // When optimize_scans=true, each AC scan gets its own optimal Huffman table
            // written immediately before the scan. This matches C mozjpeg behavior and
            // ensures the trial encoder's size estimates match actual encoded sizes.
            //
            // When optimize_huffman=true, use per-scan AC tables (matching C mozjpeg).
            // C automatically enables optimize_coding for progressive mode and does
            // 2 passes per scan: gather statistics, then output with optimal tables.

            if self.optimize_huffman {
                // Per-scan AC tables mode: DC tables global, AC tables per-scan
                // This matches C mozjpeg's progressive behavior

                // Count DC frequencies for first-pass DC scans only (Ah == 0)
                // DC refinement scans (Ah > 0) don't use Huffman coding - they output raw bits
                let mut dc_luma_freq = FrequencyCounter::new();
                let mut dc_chroma_freq = FrequencyCounter::new();

                for scan in &scans {
                    let is_dc_first_scan = scan.ss == 0 && scan.se == 0 && scan.ah == 0;
                    if is_dc_first_scan {
                        self.count_dc_scan_symbols(
                            scan,
                            &y_blocks,
                            &cb_blocks,
                            &cr_blocks,
                            mcu_rows,
                            mcu_cols,
                            luma_h,
                            luma_v,
                            self.effective_restart(Self::scan_mcus_per_row(
                                scan,
                                mcu_cols,
                                width,
                                chroma_width,
                            )),
                            &mut dc_luma_freq,
                            &mut dc_chroma_freq,
                        );
                    }
                }

                // Generate and write DC tables upfront
                let (opt_dc_luma_huff, opt_dc_chroma_huff);
                if rgb {
                    dc_luma_freq.merge(&dc_chroma_freq);
                    opt_dc_luma_huff = dc_luma_freq.generate_table()?;
                    opt_dc_chroma_huff = opt_dc_luma_huff.clone();
                    marker_writer.write_dht_multiple(&[(0, false, &opt_dc_luma_huff)])?;
                } else {
                    opt_dc_luma_huff = dc_luma_freq.generate_table()?;
                    opt_dc_chroma_huff = dc_chroma_freq.generate_table()?;
                    marker_writer.write_dht_multiple(&[
                        (0, false, &opt_dc_luma_huff),
                        (1, false, &opt_dc_chroma_huff),
                    ])?;
                }

                let opt_dc_luma = DerivedTable::from_huff_table(&opt_dc_luma_huff, true)?;
                let opt_dc_chroma = DerivedTable::from_huff_table(&opt_dc_chroma_huff, true)?;

                // Get output writer from marker_writer
                let output = marker_writer.into_inner();
                let mut bit_writer = BitWriter::new(output);
                // C re-emits DRI inside write_scan_header whenever the
                // per-scan converted interval changes (the rows form differs
                // across scan geometries; the MCU form is constant). Under
                // optimize_scans the decision was made per trial buffer —
                // `scan_dri_flags` carries that simulation.
                let mut last_dri: usize = 0;

                // Encode each scan with per-scan AC tables
                for (scan_idx, scan) in scans.iter().enumerate() {
                    // Cooperative cancellation: once per scan (each scan
                    // walks every block twice). No-op for `Unstoppable`.
                    stop.check()?;
                    bit_writer.flush()?;
                    let mut inner = bit_writer.into_inner();

                    let is_dc_scan = scan.ss == 0 && scan.se == 0;
                    let scan_restart = self.effective_restart(Self::scan_mcus_per_row(
                        scan,
                        mcu_cols,
                        width,
                        chroma_width,
                    ));
                    let emit_dri = match &scan_dri_flags {
                        Some(flags) => flags[scan_idx],
                        None => {
                            let changed = scan_restart != last_dri;
                            if changed {
                                last_dri = scan_restart;
                            }
                            changed
                        }
                    };

                    if !is_dc_scan {
                        // AC scan: build per-scan optimal Huffman table
                        let comp_idx = scan.component_index[0] as usize;
                        let blocks = match comp_idx {
                            0 => &y_blocks,
                            1 => &cb_blocks,
                            2 => &cr_blocks,
                            _ => &y_blocks,
                        };
                        let (block_cols, block_rows) = if comp_idx == 0 {
                            (width.div_ceil(DCTSIZE), height.div_ceil(DCTSIZE))
                        } else {
                            (
                                chroma_width.div_ceil(DCTSIZE),
                                chroma_height.div_ceil(DCTSIZE),
                            )
                        };

                        // Count frequencies for this scan only
                        let mut ac_freq = FrequencyCounter::new();
                        self.count_ac_scan_symbols(
                            scan,
                            blocks,
                            mcu_rows,
                            mcu_cols,
                            luma_h,
                            luma_v,
                            comp_idx,
                            block_cols,
                            block_rows,
                            scan_restart,
                            &mut ac_freq,
                        );

                        // Build optimal table and write DHT
                        let ac_huff = ac_freq.generate_table()?;
                        let table_idx = if comp_idx == 0 { 0 } else { chroma_slot as u8 };
                        write_dht_marker(&mut inner, table_idx, true, &ac_huff)?;

                        // C's emit_dri runs inside write_scan_header: after
                        // the scan's DHT, before SOS.
                        if emit_dri {
                            MarkerWriter::new(&mut inner).write_dri(scan_restart as u16)?;
                        }

                        // Write SOS and encode
                        write_sos_marker(&mut inner, scan, &components)?;
                        bit_writer = BitWriter::new(inner);

                        let ac_derived = DerivedTable::from_huff_table(&ac_huff, false)?;
                        let mut prog_encoder = ProgressiveEncoder::new(&mut bit_writer);

                        self.encode_progressive_scan(
                            scan,
                            &y_blocks,
                            &cb_blocks,
                            &cr_blocks,
                            mcu_rows,
                            mcu_cols,
                            luma_h,
                            luma_v,
                            width,
                            height,
                            chroma_width,
                            chroma_height,
                            &opt_dc_luma,
                            &opt_dc_chroma,
                            &ac_derived,
                            &ac_derived, // Not used for AC scans, but needed for signature
                            scan_restart,
                            &mut prog_encoder,
                        )?;
                        prog_encoder.finish_scan(Some(&ac_derived))?;
                    } else {
                        // DC scan: use global DC tables. DRI placement is the
                        // same — after (no) per-scan DHT, before SOS.
                        if emit_dri {
                            MarkerWriter::new(&mut inner).write_dri(scan_restart as u16)?;
                        }
                        write_sos_marker(&mut inner, scan, &components)?;
                        bit_writer = BitWriter::new(inner);

                        let mut prog_encoder = ProgressiveEncoder::new(&mut bit_writer);
                        self.encode_progressive_scan(
                            scan,
                            &y_blocks,
                            &cb_blocks,
                            &cr_blocks,
                            mcu_rows,
                            mcu_cols,
                            luma_h,
                            luma_v,
                            width,
                            height,
                            chroma_width,
                            chroma_height,
                            &opt_dc_luma,
                            &opt_dc_chroma,
                            &ac_luma_derived, // Not used for DC scans
                            &ac_chroma_derived,
                            scan_restart,
                            &mut prog_encoder,
                        )?;
                        prog_encoder.finish_scan(None)?;
                    }
                }

                // Flush and write EOI
                bit_writer.flush()?;
                let mut output = bit_writer.into_inner();
                output.write_all(&[0xFF, 0xD9])?;
            } else {
                // Standard tables mode (no optimization). With exact trellis
                // these are C's post-trellis slot tables, not necessarily std,
                // emitted per scan with C's sent_table dedup.
                let (sc_dc_luma_h, sc_dc_chroma_h, sc_ac_luma_h, sc_ac_chroma_h);
                if let Some(ref t) = exact_tables {
                    sc_dc_luma_h = t.dc_huff[0].clone().unwrap_or_else(|| dc_luma_huff.clone());
                    sc_dc_chroma_h = t.dc_huff[chroma_slot]
                        .clone()
                        .unwrap_or_else(|| dc_chroma_huff.clone());
                    sc_ac_luma_h = t.ac_huff[0].clone().unwrap_or_else(|| ac_luma_huff.clone());
                    sc_ac_chroma_h = t.ac_huff[chroma_slot]
                        .clone()
                        .unwrap_or_else(|| ac_chroma_huff.clone());
                } else {
                    sc_dc_luma_h = dc_luma_huff.clone();
                    sc_dc_chroma_h = dc_chroma_huff.clone();
                    sc_ac_luma_h = ac_luma_huff.clone();
                    sc_ac_chroma_h = ac_chroma_huff.clone();
                }
                let sc_dc_luma = DerivedTable::from_huff_table(&sc_dc_luma_h, true)?;
                let sc_dc_chroma = DerivedTable::from_huff_table(&sc_dc_chroma_h, true)?;
                let sc_ac_luma = DerivedTable::from_huff_table(&sc_ac_luma_h, false)?;
                let sc_ac_chroma = DerivedTable::from_huff_table(&sc_ac_chroma_h, false)?;

                let output = marker_writer.into_inner();
                let mut bit_writer = BitWriter::new(output);
                // C sent_table flags: tables are emitted at first use per
                // scan. For non-exact mode all four were already written by
                // the early combined DHT, so they start "sent".
                let mut sent_dc = [!self.use_exact_trellis(); 4];
                let mut sent_ac = sent_dc;
                // C re-emits DRI inside write_scan_header whenever the
                // per-scan converted interval changes. Under optimize_scans
                // the decision was made per trial buffer — `scan_dri_flags`
                // carries that simulation.
                let mut last_dri: usize = 0;

                for (scan_idx, scan) in scans.iter().enumerate() {
                    // Cooperative cancellation: once per scan.
                    stop.check()?;
                    bit_writer.flush()?;
                    let mut inner = bit_writer.into_inner();
                    let scan_restart = self.effective_restart(Self::scan_mcus_per_row(
                        scan,
                        mcu_cols,
                        width,
                        chroma_width,
                    ));
                    let emit_dri = match &scan_dri_flags {
                        Some(flags) => flags[scan_idx],
                        None => {
                            let changed = scan_restart != last_dri;
                            if changed {
                                last_dri = scan_restart;
                            }
                            changed
                        }
                    };
                    if self.use_exact_trellis() {
                        // emit_multi_dht: needed-but-unsent tables for this
                        // scan, in scan-component order (dc then ac per comp).
                        let needs_dc = scan.ss == 0 && scan.ah == 0;
                        let mut tables = Vec::new();
                        for &ci in &scan.component_index[..scan.comps_in_scan as usize] {
                            let no = if ci == 0 { 0 } else { chroma_slot };
                            if needs_dc && !sent_dc[no] {
                                tables.push((
                                    no as u8,
                                    false,
                                    if ci == 0 {
                                        &sc_dc_luma_h
                                    } else {
                                        &sc_dc_chroma_h
                                    },
                                ));
                                sent_dc[no] = true;
                            }
                            if scan.se > 0 && !sent_ac[no] {
                                tables.push((
                                    no as u8,
                                    true,
                                    if ci == 0 {
                                        &sc_ac_luma_h
                                    } else {
                                        &sc_ac_chroma_h
                                    },
                                ));
                                sent_ac[no] = true;
                            }
                        }
                        if !tables.is_empty() {
                            MarkerWriter::new(&mut inner).write_dht_multiple(&tables)?;
                        }
                    }
                    // C's emit_dri runs after the scan's DHT, before SOS.
                    if emit_dri {
                        MarkerWriter::new(&mut inner).write_dri(scan_restart as u16)?;
                    }
                    write_sos_marker(&mut inner, scan, &components)?;

                    bit_writer = BitWriter::new(inner);
                    let mut prog_encoder = ProgressiveEncoder::new_standard_tables(&mut bit_writer);

                    self.encode_progressive_scan(
                        scan,
                        &y_blocks,
                        &cb_blocks,
                        &cr_blocks,
                        mcu_rows,
                        mcu_cols,
                        luma_h,
                        luma_v,
                        width,
                        height,
                        chroma_width,
                        chroma_height,
                        &sc_dc_luma,
                        &sc_dc_chroma,
                        &sc_ac_luma,
                        &sc_ac_chroma,
                        scan_restart,
                        &mut prog_encoder,
                    )?;

                    let ac_table = if scan.ss > 0 {
                        if scan.component_index[0] == 0 {
                            Some(&sc_ac_luma)
                        } else {
                            Some(&sc_ac_chroma)
                        }
                    } else {
                        None
                    };
                    prog_encoder.finish_scan(ac_table)?;
                }

                bit_writer.flush()?;
                let mut output = bit_writer.into_inner();
                output.write_all(&[0xFF, 0xD9])?;
            }
        } else if self.optimize_huffman || self.exact_mode() {
            // Baseline mode with Huffman optimization (2-pass), or C-exact
            // mode which also requires the buffered whole-image pass (for
            // dummy-block synthesis even when the quantizer is off).
            // Pass 1: Collect blocks and count frequencies
            let mcu_rows = mcu_height / (DCTSIZE * luma_v as usize);
            let mcu_cols = mcu_width / (DCTSIZE * luma_h as usize);
            let num_y_blocks = mcu_rows
                .checked_mul(mcu_cols)
                .and_then(|n| n.checked_mul(luma_h as usize))
                .and_then(|n| n.checked_mul(luma_v as usize))
                .ok_or(Error::AllocationFailed)?;
            let num_chroma_blocks = mcu_rows
                .checked_mul(mcu_cols)
                .ok_or(Error::AllocationFailed)?;

            let mut y_blocks = try_alloc_vec_array::<i16, DCTSIZE2>(num_y_blocks)?;
            let mut cb_blocks = try_alloc_vec_array::<i16, DCTSIZE2>(num_chroma_blocks)?;
            let mut cr_blocks = try_alloc_vec_array::<i16, DCTSIZE2>(num_chroma_blocks)?;

            // Optionally collect raw DCT for DC trellis / exact mode
            let exact_trellis = self.use_exact_trellis();
            let dc_trellis_enabled =
                self.trellis.enabled && (self.trellis.dc_enabled || exact_trellis);
            let mut y_raw_dct = if dc_trellis_enabled {
                Some(try_alloc_vec_array::<i32, DCTSIZE2>(num_y_blocks)?)
            } else {
                None
            };
            let mut cb_raw_dct = if dc_trellis_enabled {
                Some(try_alloc_vec_array::<i32, DCTSIZE2>(num_chroma_blocks)?)
            } else {
                None
            };
            let mut cr_raw_dct = if dc_trellis_enabled {
                Some(try_alloc_vec_array::<i32, DCTSIZE2>(num_chroma_blocks)?)
            } else {
                None
            };

            self.collect_blocks(
                y_mcu,
                mcu_width,
                mcu_height,
                cb_mcu,
                cr_mcu,
                mcu_chroma_w,
                mcu_chroma_h,
                &luma_qtable.values,
                &chroma_qtable.values,
                &ac_luma_derived,
                &ac_chroma_derived,
                &mut y_blocks,
                &mut cb_blocks,
                &mut cr_blocks,
                y_raw_dct.as_deref_mut(),
                cb_raw_dct.as_deref_mut(),
                cr_raw_dct.as_deref_mut(),
                luma_h,
                luma_v,
                stop,
            )?;

            // C's compress_first_pass synthesizes right-edge/bottom dummy
            // blocks (zero AC, DC copied) instead of DCT-ing the replicated
            // pad region. `run_exact_trellis` does this internally; apply it
            // here for exact emission without the exact quantizer
            // (C's `-notrellis`).
            if self.exact_mode() && !exact_trellis {
                let y_grid = ComponentGrid {
                    width_in_blocks: width.div_ceil(DCTSIZE),
                    height_in_blocks: height.div_ceil(DCTSIZE),
                    h_samp: luma_h as usize,
                    v_samp: luma_v as usize,
                    mcu_cols,
                    mcu_rows,
                };
                let c_grid = ComponentGrid {
                    width_in_blocks: mcu_cols,
                    height_in_blocks: mcu_rows,
                    h_samp: 1,
                    v_samp: 1,
                    mcu_cols,
                    mcu_rows,
                };
                fill_main_pass_dummies(&mut y_blocks, &y_grid);
                fill_main_pass_dummies(&mut cb_blocks, &c_grid);
                fill_main_pass_dummies(&mut cr_blocks, &c_grid);
            }

            // C mozjpeg trellis passes (exact mode) or optimized DC trellis
            let mut exact_tables = None;
            if exact_trellis {
                if let (Some(y_raw), Some(cb_raw), Some(cr_raw)) = (
                    y_raw_dct.as_deref(),
                    cb_raw_dct.as_deref(),
                    cr_raw_dct.as_deref(),
                ) {
                    let y_grid = ComponentGrid {
                        width_in_blocks: width.div_ceil(DCTSIZE),
                        height_in_blocks: height.div_ceil(DCTSIZE),
                        h_samp: luma_h as usize,
                        v_samp: luma_v as usize,
                        mcu_cols,
                        mcu_rows,
                    };
                    let c_grid = ComponentGrid {
                        width_in_blocks: mcu_cols,
                        height_in_blocks: mcu_rows,
                        h_samp: 1,
                        v_samp: 1,
                        mcu_cols,
                        mcu_rows,
                    };
                    let std_tables = StdHuffTables {
                        dc_luma: &dc_luma_huff,
                        dc_chroma: &dc_chroma_huff,
                        ac_luma: &ac_luma_huff,
                        ac_chroma: &ac_chroma_huff,
                    };
                    let mut comps = [
                        ExactComponent {
                            blocks: &mut y_blocks,
                            raw: y_raw,
                            grid: y_grid,
                            qtbl: &luma_qtable.values,
                            dc_tbl_no: 0,
                            ac_tbl_no: 0,
                            blocks_per_mcu: (luma_h * luma_v) as usize,
                        },
                        ExactComponent {
                            blocks: &mut cb_blocks,
                            raw: cb_raw,
                            grid: c_grid,
                            qtbl: &chroma_qtable.values,
                            dc_tbl_no: chroma_slot,
                            ac_tbl_no: chroma_slot,
                            blocks_per_mcu: 1,
                        },
                        ExactComponent {
                            blocks: &mut cr_blocks,
                            raw: cr_raw,
                            grid: c_grid,
                            qtbl: &chroma_qtable.values,
                            dc_tbl_no: chroma_slot,
                            ac_tbl_no: chroma_slot,
                            blocks_per_mcu: 1,
                        },
                    ];
                    exact_tables = Some(run_exact_trellis(
                        &mut comps,
                        false,
                        self.optimize_huffman,
                        RestartSpec {
                            interval: self.restart_interval as usize,
                            rows: self.restart_in_rows as usize,
                        },
                        &std_tables,
                        &self.trellis,
                    )?);
                }
            } else if dc_trellis_enabled {
                // C mozjpeg processes DC trellis row by row (each row is an independent chain)
                let h = luma_h as usize;
                let v = luma_v as usize;
                let y_block_cols = mcu_cols * h;
                let y_block_rows = mcu_rows * v;

                if let Some(ref y_raw) = y_raw_dct {
                    run_dc_trellis_by_row(
                        y_raw,
                        &mut y_blocks,
                        luma_qtable.values[0],
                        &dc_luma_derived,
                        self.trellis.lambda_log_scale1,
                        self.trellis.lambda_log_scale2,
                        y_block_rows,
                        y_block_cols,
                        mcu_cols,
                        h,
                        v,
                        self.trellis.delta_dc_weight,
                    );
                }
                // Chroma has 1x1 per MCU, so MCU order = row order
                if let Some(ref cb_raw) = cb_raw_dct {
                    run_dc_trellis_by_row(
                        cb_raw,
                        &mut cb_blocks,
                        chroma_qtable.values[0],
                        &dc_chroma_derived,
                        self.trellis.lambda_log_scale1,
                        self.trellis.lambda_log_scale2,
                        mcu_rows,
                        mcu_cols,
                        mcu_cols,
                        1,
                        1,
                        self.trellis.delta_dc_weight,
                    );
                }
                if let Some(ref cr_raw) = cr_raw_dct {
                    run_dc_trellis_by_row(
                        cr_raw,
                        &mut cr_blocks,
                        chroma_qtable.values[0],
                        &dc_chroma_derived,
                        self.trellis.lambda_log_scale1,
                        self.trellis.lambda_log_scale2,
                        mcu_rows,
                        mcu_cols,
                        mcu_cols,
                        1,
                        1,
                        self.trellis.delta_dc_weight,
                    );
                }
            }

            // Count symbol frequencies (Huffman optimization) or reuse the
            // tables C's trellis pass sequence left in its slots.
            let blocks_per_mcu_y = (luma_h * luma_v) as usize;
            let mut y_idx = 0;
            let mut c_idx = 0;
            let (opt_dc_luma_huff, opt_dc_chroma_huff, opt_ac_luma_huff, opt_ac_chroma_huff);
            if self.use_exact_trellis() {
                // C-exact: emit the tables the last gather left in the
                // slots — for !optimize_huffman the final trellis-pass
                // gather, for optimize_huffman the real-scan huff_opt
                // gather — rather than re-counting here (C's gather
                // handles restarts and joint chroma slots differently).
                let tables = exact_tables.unwrap_or_default();
                opt_dc_luma_huff = tables.dc_huff[0]
                    .clone()
                    .unwrap_or_else(|| dc_luma_huff.clone());
                opt_dc_chroma_huff = tables.dc_huff[chroma_slot]
                    .clone()
                    .unwrap_or_else(|| dc_chroma_huff.clone());
                opt_ac_luma_huff = tables.ac_huff[0]
                    .clone()
                    .unwrap_or_else(|| ac_luma_huff.clone());
                opt_ac_chroma_huff = tables.ac_huff[chroma_slot]
                    .clone()
                    .unwrap_or_else(|| ac_chroma_huff.clone());
            } else if self.optimize_huffman {
                let mut dc_luma_freq = FrequencyCounter::new();
                let mut dc_chroma_freq = FrequencyCounter::new();
                let mut ac_luma_freq = FrequencyCounter::new();
                let mut ac_chroma_freq = FrequencyCounter::new();

                let mut counter = SymbolCounter::new();
                // C's gather resets DC predictions at restart boundaries
                // (jchuff encode_mcu_gather), so the stats must too.
                let mut restarts_to_go = baseline_restart;

                for _mcu_row in 0..mcu_rows {
                    for _mcu_col in 0..mcu_cols {
                        if baseline_restart > 0 && restarts_to_go == 0 {
                            counter.reset();
                            restarts_to_go = baseline_restart;
                        }
                        // Y blocks
                        for _ in 0..blocks_per_mcu_y {
                            counter.count_block(
                                &y_blocks[y_idx],
                                0,
                                &mut dc_luma_freq,
                                &mut ac_luma_freq,
                            );
                            y_idx += 1;
                        }
                        // Cb block
                        counter.count_block(
                            &cb_blocks[c_idx],
                            1,
                            &mut dc_chroma_freq,
                            &mut ac_chroma_freq,
                        );
                        // Cr block
                        counter.count_block(
                            &cr_blocks[c_idx],
                            2,
                            &mut dc_chroma_freq,
                            &mut ac_chroma_freq,
                        );
                        c_idx += 1;
                        restarts_to_go = restarts_to_go.saturating_sub(1);
                    }
                }

                // Generate optimized Huffman tables (one joint pair for RGB)
                if rgb {
                    dc_luma_freq.merge(&dc_chroma_freq);
                    ac_luma_freq.merge(&ac_chroma_freq);
                    opt_dc_luma_huff = dc_luma_freq.generate_table()?;
                    opt_ac_luma_huff = ac_luma_freq.generate_table()?;
                    opt_dc_chroma_huff = opt_dc_luma_huff.clone();
                    opt_ac_chroma_huff = opt_ac_luma_huff.clone();
                } else {
                    opt_dc_luma_huff = dc_luma_freq.generate_table()?;
                    opt_dc_chroma_huff = dc_chroma_freq.generate_table()?;
                    opt_ac_luma_huff = ac_luma_freq.generate_table()?;
                    opt_ac_chroma_huff = ac_chroma_freq.generate_table()?;
                }
            } else {
                // !optimize_huffman without exact mode: standard tables.
                opt_dc_luma_huff = dc_luma_huff.clone();
                opt_dc_chroma_huff = dc_chroma_huff.clone();
                opt_ac_luma_huff = ac_luma_huff.clone();
                opt_ac_chroma_huff = ac_chroma_huff.clone();
            }

            let opt_dc_luma = DerivedTable::from_huff_table(&opt_dc_luma_huff, true)?;
            let opt_dc_chroma = DerivedTable::from_huff_table(&opt_dc_chroma_huff, true)?;
            let opt_ac_luma = DerivedTable::from_huff_table(&opt_ac_luma_huff, false)?;
            let opt_ac_chroma = DerivedTable::from_huff_table(&opt_ac_chroma_huff, false)?;

            // Write DHT with optimized tables - combined into single marker.
            // Exact mode uses C emit_multi_dht's per-component order
            // (dc,ac per comp); optimized mode keeps the grouped order.
            if rgb {
                marker_writer.write_dht_multiple(&[
                    (0, false, &opt_dc_luma_huff),
                    (0, true, &opt_ac_luma_huff),
                ])?;
            } else if self.exact_mode() {
                marker_writer.write_dht_multiple(&[
                    (0, false, &opt_dc_luma_huff),
                    (0, true, &opt_ac_luma_huff),
                    (1, false, &opt_dc_chroma_huff),
                    (1, true, &opt_ac_chroma_huff),
                ])?;
            } else {
                marker_writer.write_dht_multiple(&[
                    (0, false, &opt_dc_luma_huff),
                    (1, false, &opt_dc_chroma_huff),
                    (0, true, &opt_ac_luma_huff),
                    (1, true, &opt_ac_chroma_huff),
                ])?;
            }

            // C emits DRI after the scan's DHT, right before SOS
            if baseline_restart > 0 && self.exact_mode() {
                marker_writer.write_dri(baseline_restart as u16)?;
            }

            // Write SOS and encode
            let scans = generate_baseline_scan(3);
            let scan = &scans[0];
            marker_writer.write_sos(scan, &components)?;

            let mut output = marker_writer.into_inner();

            // Use SIMD entropy encoder on x86_64 for ~2x faster encoding
            #[cfg(target_arch = "x86_64")]
            {
                let mut simd_entropy = SimdEntropyEncoder::new();

                // Encode from stored blocks with restart marker support
                y_idx = 0;
                c_idx = 0;
                let restart_interval = baseline_restart;
                let mut mcu_count = 0usize;
                let mut restart_num = 0u8;

                for _mcu_row in 0..mcu_rows {
                    // Cooperative cancellation: once per MCU row.
                    stop.check()?;
                    for _mcu_col in 0..mcu_cols {
                        // Emit restart marker if needed (before this MCU, not first)
                        if restart_interval > 0
                            && mcu_count > 0
                            && mcu_count.is_multiple_of(restart_interval)
                        {
                            simd_entropy.emit_restart(restart_num);
                            restart_num = restart_num.wrapping_add(1) & 0x07;
                        }

                        // Y blocks
                        for _ in 0..blocks_per_mcu_y {
                            simd_entropy.encode_block(
                                &y_blocks[y_idx],
                                0,
                                &opt_dc_luma,
                                &opt_ac_luma,
                            );
                            y_idx += 1;
                        }
                        // Cb block
                        simd_entropy.encode_block(
                            &cb_blocks[c_idx],
                            1,
                            &opt_dc_chroma,
                            &opt_ac_chroma,
                        );
                        // Cr block
                        simd_entropy.encode_block(
                            &cr_blocks[c_idx],
                            2,
                            &opt_dc_chroma,
                            &opt_ac_chroma,
                        );
                        c_idx += 1;
                        mcu_count += 1;
                    }
                }

                simd_entropy.flush();
                output.write_all(simd_entropy.get_buffer())?;
            }

            // Fallback for non-x86_64 platforms
            #[cfg(not(target_arch = "x86_64"))]
            {
                let mut bit_writer = BitWriter::new(output);
                let mut entropy = EntropyEncoder::new(&mut bit_writer);

                // Encode from stored blocks with restart marker support
                y_idx = 0;
                c_idx = 0;
                let restart_interval = baseline_restart;
                let mut mcu_count = 0usize;
                let mut restart_num = 0u8;

                for _mcu_row in 0..mcu_rows {
                    // Cooperative cancellation: once per MCU row.
                    stop.check()?;
                    for _mcu_col in 0..mcu_cols {
                        // Emit restart marker if needed (before this MCU, not first)
                        if restart_interval > 0
                            && mcu_count > 0
                            && mcu_count.is_multiple_of(restart_interval)
                        {
                            entropy.emit_restart(restart_num)?;
                            restart_num = restart_num.wrapping_add(1) & 0x07;
                        }

                        // Y blocks
                        for _ in 0..blocks_per_mcu_y {
                            entropy.encode_block(
                                &y_blocks[y_idx],
                                0,
                                &opt_dc_luma,
                                &opt_ac_luma,
                            )?;
                            y_idx += 1;
                        }
                        // Cb block
                        entropy.encode_block(
                            &cb_blocks[c_idx],
                            1,
                            &opt_dc_chroma,
                            &opt_ac_chroma,
                        )?;
                        // Cr block
                        entropy.encode_block(
                            &cr_blocks[c_idx],
                            2,
                            &opt_dc_chroma,
                            &opt_ac_chroma,
                        )?;
                        c_idx += 1;
                        mcu_count += 1;
                    }
                }

                bit_writer.flush()?;
                output = bit_writer.into_inner();
            }

            output.write_all(&[0xFF, 0xD9])?;
        } else {
            // Baseline mode: Encode directly (streaming)
            let scans = generate_baseline_scan(3);
            let scan = &scans[0]; // Baseline has only one scan
            marker_writer.write_sos(scan, &components)?;

            // Encode MCU data
            let output = marker_writer.into_inner();
            let mut bit_writer = BitWriter::new(output);
            let mut entropy = EntropyEncoder::new(&mut bit_writer);

            self.encode_mcus(
                y_mcu,
                mcu_width,
                mcu_height,
                cb_mcu,
                cr_mcu,
                mcu_chroma_w,
                mcu_chroma_h,
                &luma_qtable.values,
                &chroma_qtable.values,
                &dc_luma_derived,
                &dc_chroma_derived,
                &ac_luma_derived,
                &ac_chroma_derived,
                &mut entropy,
                luma_h,
                luma_v,
                stop,
            )?;

            // Flush bits and get output back
            bit_writer.flush()?;
            let mut output = bit_writer.into_inner();

            // EOI
            output.write_all(&[0xFF, 0xD9])?;
        }

        Ok(())
    }

    /// Encode all MCUs (Minimum Coded Units).
    #[allow(clippy::too_many_arguments)]
    fn encode_mcus<W: Write>(
        &self,
        y_plane: &[u8],
        y_width: usize,
        y_height: usize,
        cb_plane: &[u8],
        cr_plane: &[u8],
        chroma_width: usize,
        _chroma_height: usize,
        luma_qtable: &[u16; DCTSIZE2],
        chroma_qtable: &[u16; DCTSIZE2],
        dc_luma: &DerivedTable,
        dc_chroma: &DerivedTable,
        ac_luma: &DerivedTable,
        ac_chroma: &DerivedTable,
        entropy: &mut EntropyEncoder<W>,
        h_samp: u8,
        v_samp: u8,
        stop: &dyn enough::Stop,
    ) -> Result<()> {
        let mcu_rows = y_height / (DCTSIZE * v_samp as usize);
        let mcu_cols = y_width / (DCTSIZE * h_samp as usize);
        let total_mcus = mcu_rows * mcu_cols;

        let luma_recip = RecipQuantTable::new(luma_qtable);
        let chroma_recip = RecipQuantTable::new(chroma_qtable);

        let mut dct_block = [0i16; DCTSIZE2];
        let mut quant_block = [0i16; DCTSIZE2];

        // Restart marker tracking
        let restart_interval = self.effective_restart(mcu_cols);
        let mut mcu_count = 0usize;
        let mut restart_num = 0u8;

        for mcu_row in 0..mcu_rows {
            // Cooperative cancellation: check once per MCU row. Cheap relative
            // to the per-MCU DCT/quantize/entropy work, and a no-op for
            // `Unstoppable` so output is byte-identical.
            stop.check()?;
            for mcu_col in 0..mcu_cols {
                // Check if we need to emit a restart marker BEFORE this MCU
                // (except for the first MCU)
                if restart_interval > 0
                    && mcu_count > 0
                    && mcu_count.is_multiple_of(restart_interval)
                {
                    entropy.emit_restart(restart_num)?;
                    restart_num = restart_num.wrapping_add(1) & 0x07;
                }

                // Encode Y blocks (may be multiple per MCU for subsampling)
                for v in 0..v_samp as usize {
                    for h in 0..h_samp as usize {
                        let block_row = mcu_row * v_samp as usize + v;
                        let block_col = mcu_col * h_samp as usize + h;

                        self.encode_block(
                            y_plane,
                            y_width,
                            block_row,
                            block_col,
                            luma_qtable,
                            &luma_recip,
                            dc_luma,
                            ac_luma,
                            0, // Y component
                            entropy,
                            &mut dct_block,
                            &mut quant_block,
                        )?;
                    }
                }

                // Encode Cb block
                self.encode_block(
                    cb_plane,
                    chroma_width,
                    mcu_row,
                    mcu_col,
                    chroma_qtable,
                    &chroma_recip,
                    dc_chroma,
                    ac_chroma,
                    1, // Cb component
                    entropy,
                    &mut dct_block,
                    &mut quant_block,
                )?;

                // Encode Cr block
                self.encode_block(
                    cr_plane,
                    chroma_width,
                    mcu_row,
                    mcu_col,
                    chroma_qtable,
                    &chroma_recip,
                    dc_chroma,
                    ac_chroma,
                    2, // Cr component
                    entropy,
                    &mut dct_block,
                    &mut quant_block,
                )?;

                mcu_count += 1;
            }
        }

        // Suppress unused variable warning
        let _ = total_mcus;

        Ok(())
    }

    /// Encode a single 8x8 block.
    #[allow(clippy::too_many_arguments)]
    fn encode_block<W: Write>(
        &self,
        plane: &[u8],
        plane_width: usize,
        block_row: usize,
        block_col: usize,
        qtable: &[u16; DCTSIZE2],
        recip_table: &RecipQuantTable,
        dc_table: &DerivedTable,
        ac_table: &DerivedTable,
        component: usize,
        entropy: &mut EntropyEncoder<W>,
        dct_block: &mut [i16; DCTSIZE2],
        quant_block: &mut [i16; DCTSIZE2],
    ) -> Result<()> {
        // Extract 8x8 block from plane
        let mut samples = [0u8; DCTSIZE2];
        let base_y = block_row * DCTSIZE;
        let base_x = block_col * DCTSIZE;

        for row in 0..DCTSIZE {
            let src_offset = (base_y + row) * plane_width + base_x;
            let dst_offset = row * DCTSIZE;
            samples[dst_offset..dst_offset + DCTSIZE]
                .copy_from_slice(&plane[src_offset..src_offset + DCTSIZE]);
        }

        // Level shift (center around 0 for DCT)
        let mut shifted = [0i16; DCTSIZE2];
        for i in 0..DCTSIZE2 {
            shifted[i] = (samples[i] as i16) - 128;
        }

        // Apply overshoot deringing if enabled (reduces ringing on white backgrounds)
        if self.overshoot_deringing {
            preprocess_deringing(&mut shifted, qtable[0]);
        }

        // Forward DCT (output scaled by factor of 8)
        self.simd.do_forward_dct(&shifted, dct_block);

        // Convert to i32 for quantization
        let mut dct_i32 = [0i32; DCTSIZE2];
        for i in 0..DCTSIZE2 {
            dct_i32[i] = dct_block[i] as i32;
        }

        // Use trellis quantization if enabled
        // Both paths expect raw DCT (scaled by 8) and handle the scaling internally
        if self.trellis.enabled {
            trellis_quantize_block(&dct_i32, quant_block, qtable, ac_table, &self.trellis);
        } else {
            // Non-trellis path: C's reciprocal quantization (not true division)
            quantize_block_recip(&dct_i32, recip_table, quant_block);
        }

        // Entropy encode
        entropy.encode_block(quant_block, component, dc_table, ac_table)?;

        Ok(())
    }

    /// Whether C-exact trellis mode is active.
    ///
    /// In this mode the collection pass stores normally-quantized
    /// coefficients and [`run_exact_trellis`] replays C mozjpeg's trellis
    /// pass sequence afterwards; the optimized path quantizes inline.
    #[inline]
    fn use_exact_trellis(&self) -> bool {
        self.trellis.enabled && self.trellis.mode.is_exact()
    }

    /// Whether C-mozjpeg-compatible emission semantics are active. Set by
    /// selecting `TrellisMode::MozjpegExact`, and applies whether or not
    /// the trellis quantizer itself is enabled — matching C, where
    /// `-notrellis` changes only quantization, not DHT ordering, DRI
    /// placement, restart handling, or chroma padding geometry.
    fn exact_mode(&self) -> bool {
        self.trellis.mode.is_exact()
    }

    /// Per-scan effective restart interval in that scan's MCUs. C converts
    /// `restart_in_rows` per scan via `MCUs_per_row` (per_scan_setup):
    /// interleaved scans count iMCUs, single-component scans count that
    /// component's real blocks. The `B` (absolute-MCU) form is used
    /// verbatim in every scan's MCU units. Capped at 65535 like C.
    fn effective_restart(&self, mcus_per_row: usize) -> usize {
        if self.restart_in_rows > 0 {
            (self.restart_in_rows as usize * mcus_per_row).min(65535)
        } else {
            self.restart_interval as usize
        }
    }

    /// `MCUs_per_row` for a given scan, matching C's `per_scan_setup`: a
    /// single-component scan uses that component's `width_in_blocks`;
    /// interleaved scans use the frame's MCU row count.
    fn scan_mcus_per_row(
        scan: &crate::types::ScanInfo,
        mcu_cols: usize,
        width: usize,
        chroma_width: usize,
    ) -> usize {
        if scan.comps_in_scan == 1 {
            if scan.component_index[0] == 0 {
                width.div_ceil(DCTSIZE)
            } else {
                chroma_width.div_ceil(DCTSIZE)
            }
        } else {
            mcu_cols
        }
    }

    /// C mozjpeg's deferred `-quality` sampling rule (rdswitch.c
    /// `set_quality_ratings`): when `-sample` wasn't given, a last quality
    /// rating ≥90 forces 1x1 and ≥80 forces 2x1 luma factors — even for
    /// grayscale, whose `jpeg_set_colorspace` default (1x1) is overridden.
    /// The rule reads the *last* rating (`chroma_quality` when set).
    /// Only applied in exact mode; optimized mode keeps the
    /// configured/default value.
    fn c_sampling(&self) -> Subsampling {
        if self.subsampling_explicit || !self.exact_mode() {
            return self.subsampling;
        }
        let last_q = self.chroma_quality.unwrap_or(self.quality);
        if last_q >= 90 {
            Subsampling::S444
        } else if last_q >= 80 {
            Subsampling::S422
        } else {
            self.subsampling
        }
    }

    /// Collect all quantized DCT blocks for progressive encoding.
    /// Also collects raw DCT blocks if DC trellis is enabled.
    #[allow(clippy::too_many_arguments)]
    fn collect_blocks(
        &self,
        y_plane: &[u8],
        y_width: usize,
        y_height: usize,
        cb_plane: &[u8],
        cr_plane: &[u8],
        chroma_width: usize,
        _chroma_height: usize,
        luma_qtable: &[u16; DCTSIZE2],
        chroma_qtable: &[u16; DCTSIZE2],
        ac_luma: &DerivedTable,
        ac_chroma: &DerivedTable,
        y_blocks: &mut [[i16; DCTSIZE2]],
        cb_blocks: &mut [[i16; DCTSIZE2]],
        cr_blocks: &mut [[i16; DCTSIZE2]],
        mut y_raw_dct: Option<&mut [[i32; DCTSIZE2]]>,
        mut cb_raw_dct: Option<&mut [[i32; DCTSIZE2]]>,
        mut cr_raw_dct: Option<&mut [[i32; DCTSIZE2]]>,
        h_samp: u8,
        v_samp: u8,
        stop: &dyn enough::Stop,
    ) -> Result<()> {
        let mcu_rows = y_height / (DCTSIZE * v_samp as usize);
        let mcu_cols = y_width / (DCTSIZE * h_samp as usize);

        let luma_recip = RecipQuantTable::new(luma_qtable);
        let chroma_recip = RecipQuantTable::new(chroma_qtable);

        let mut y_idx = 0;
        let mut c_idx = 0;
        let mut dct_block = [0i16; DCTSIZE2];

        for mcu_row in 0..mcu_rows {
            // Cooperative cancellation: check once per MCU row. This loop is
            // where the forward DCT and trellis quantization run for every
            // block, so it is the longest phase of every preset except
            // BaselineFastest (which streams through `encode_mcus`). A no-op
            // for `Unstoppable`, so output is byte-identical.
            stop.check()?;
            for mcu_col in 0..mcu_cols {
                // Collect Y blocks (may be multiple per MCU for subsampling)
                for v in 0..v_samp as usize {
                    for h in 0..h_samp as usize {
                        let block_row = mcu_row * v_samp as usize + v;
                        let block_col = mcu_col * h_samp as usize + h;

                        // Get mutable reference to raw DCT output if collecting
                        let raw_dct_out = y_raw_dct.as_mut().map(|arr| &mut arr[y_idx][..]);
                        self.process_block_to_storage_with_raw(
                            y_plane,
                            y_width,
                            block_row,
                            block_col,
                            luma_qtable,
                            &luma_recip,
                            ac_luma,
                            &mut y_blocks[y_idx],
                            &mut dct_block,
                            raw_dct_out,
                        )?;
                        y_idx += 1;
                    }
                }

                // Collect Cb block
                let raw_dct_out = cb_raw_dct.as_mut().map(|arr| &mut arr[c_idx][..]);
                self.process_block_to_storage_with_raw(
                    cb_plane,
                    chroma_width,
                    mcu_row,
                    mcu_col,
                    chroma_qtable,
                    &chroma_recip,
                    ac_chroma,
                    &mut cb_blocks[c_idx],
                    &mut dct_block,
                    raw_dct_out,
                )?;

                // Collect Cr block
                let raw_dct_out = cr_raw_dct.as_mut().map(|arr| &mut arr[c_idx][..]);
                self.process_block_to_storage_with_raw(
                    cr_plane,
                    chroma_width,
                    mcu_row,
                    mcu_col,
                    chroma_qtable,
                    &chroma_recip,
                    ac_chroma,
                    &mut cr_blocks[c_idx],
                    &mut dct_block,
                    raw_dct_out,
                )?;

                c_idx += 1;
            }
        }

        Ok(())
    }

    /// Process a block: DCT + quantize, storing the result.
    /// Optionally stores raw DCT coefficients for DC trellis.
    #[allow(clippy::too_many_arguments)]
    fn process_block_to_storage_with_raw(
        &self,
        plane: &[u8],
        plane_width: usize,
        block_row: usize,
        block_col: usize,
        qtable: &[u16; DCTSIZE2],
        recip_table: &RecipQuantTable,
        ac_table: &DerivedTable,
        out_block: &mut [i16; DCTSIZE2],
        dct_block: &mut [i16; DCTSIZE2],
        raw_dct_out: Option<&mut [i32]>,
    ) -> Result<()> {
        // Extract 8x8 block from plane
        let mut samples = [0u8; DCTSIZE2];
        let base_y = block_row * DCTSIZE;
        let base_x = block_col * DCTSIZE;

        for row in 0..DCTSIZE {
            let src_offset = (base_y + row) * plane_width + base_x;
            let dst_offset = row * DCTSIZE;
            samples[dst_offset..dst_offset + DCTSIZE]
                .copy_from_slice(&plane[src_offset..src_offset + DCTSIZE]);
        }

        // Level shift (center around 0 for DCT)
        let mut shifted = [0i16; DCTSIZE2];
        for i in 0..DCTSIZE2 {
            shifted[i] = (samples[i] as i16) - 128;
        }

        // Apply overshoot deringing if enabled (reduces ringing on white backgrounds)
        if self.overshoot_deringing {
            preprocess_deringing(&mut shifted, qtable[0]);
        }

        // Forward DCT (output scaled by factor of 8)
        self.simd.do_forward_dct(&shifted, dct_block);

        // Convert to i32 for quantization
        let mut dct_i32 = [0i32; DCTSIZE2];
        for i in 0..DCTSIZE2 {
            dct_i32[i] = dct_block[i] as i32;
        }

        // Store raw DCT if requested (for DC trellis)
        if let Some(raw_out) = raw_dct_out {
            raw_out.copy_from_slice(&dct_i32);
        }

        // Use trellis quantization if enabled. In MozjpegExact mode the
        // collection pass produces normally-quantized coefficients only;
        // the C-exact requantization runs afterwards in dedicated passes.
        if self.trellis.enabled && !self.trellis.mode.is_exact() {
            trellis_quantize_block(&dct_i32, out_block, qtable, ac_table, &self.trellis);
        } else {
            // Non-trellis / exact-collection path: C's reciprocal quantization
            quantize_block_recip(&dct_i32, recip_table, out_block);
        }

        Ok(())
    }

    /// Optimize progressive scan configuration (C mozjpeg-compatible).
    ///
    /// This implements the optimize_scans feature from C mozjpeg:
    /// 1. Generate 64 individual candidate scans
    /// 2. Trial-encode scans SEQUENTIALLY to get accurate sizes
    /// 3. Use ScanSelector to find optimal Al levels and frequency splits
    /// 4. Build the final scan script from the selection
    ///
    /// IMPORTANT: Scans must be encoded sequentially (not independently) because
    /// refinement scans (Ah > 0) need context from previous scans to produce
    /// correct output sizes.
    #[allow(clippy::too_many_arguments)]
    fn optimize_progressive_scans(
        &self,
        num_components: u8,
        y_blocks: &[[i16; DCTSIZE2]],
        cb_blocks: &[[i16; DCTSIZE2]],
        cr_blocks: &[[i16; DCTSIZE2]],
        mcu_rows: usize,
        mcu_cols: usize,
        h_samp: u8,
        v_samp: u8,
        actual_width: usize,
        actual_height: usize,
        chroma_width: usize,
        chroma_height: usize,
        dc_luma: &DerivedTable,
        dc_chroma: &DerivedTable,
        ac_luma: &DerivedTable,
        ac_chroma: &DerivedTable,
        stop: &dyn enough::Stop,
    ) -> Result<(Vec<crate::types::ScanInfo>, Option<Vec<bool>>)> {
        let config = ScanSearchConfig::default();
        let candidate_scans = generate_search_scans(num_components, &config);
        let selector = ScanSelector::new(num_components, config.clone());

        // Use ScanTrialEncoder for sequential trial encoding with proper state
        // tracking. The trial encoder checks `stop` between scans (the scan
        // search trial-encodes the whole image once per candidate scan — the
        // most expensive optimize-scans phase); a no-op for `Unstoppable`.
        let mut trial_encoder = ScanTrialEncoder::new(
            y_blocks,
            cb_blocks,
            cr_blocks,
            dc_luma,
            dc_chroma,
            ac_luma,
            ac_chroma,
            mcu_rows,
            mcu_cols,
            h_samp,
            v_samp,
            actual_width,
            actual_height,
            chroma_width,
            chroma_height,
        )
        .with_stop(stop);

        // C mozjpeg encodes the candidate scans in order and lets
        // `select_scans` make the Al decision between them: the
        // frequency-split candidates (luma scans 12..23, chroma 42..63) are
        // then trial-encoded with `cinfo->Al` *overridden* to the chosen
        // best_Al — the emitted scans are buffer copies of those trials, so
        // the override must be applied here the same way (jcmaster.c
        // `select_scan_parameters`).
        let n = candidate_scans.len();
        let mut scan_sizes = vec![0usize; n];

        let lfss = selector.luma_freq_split_scan_start();
        let nsl = selector.num_scans_luma();
        let cfss = selector.chroma_freq_split_scan_start();
        // Chroma unsplit pair precedes its freq-split region by 2 scans.
        let chroma_full_base = if num_components >= 3 { cfss - 2 } else { n };

        for i in 0..lfss {
            stop.check()?;
            scan_sizes[i] = trial_encoder.encode_scan(&candidate_scans[i])?;
        }
        let best_al_luma = selector.select_luma_al(&scan_sizes);
        for i in lfss..nsl {
            let mut scan = candidate_scans[i];
            scan.al = best_al_luma;
            scan_sizes[i] = trial_encoder.encode_scan(&scan)?;
        }

        if num_components >= 3 {
            for i in nsl..chroma_full_base {
                scan_sizes[i] = trial_encoder.encode_scan(&candidate_scans[i])?;
            }
            let best_al_chroma = selector.select_chroma_al(&scan_sizes);
            // Chroma freq region = unsplit pair + all split quads.
            for i in chroma_full_base..n {
                let mut scan = candidate_scans[i];
                scan.al = best_al_chroma;
                scan_sizes[i] = trial_encoder.encode_scan(&scan)?;
            }
        }

        // Use ScanSelector to find the optimal configuration
        let result = selector.select_best(&scan_sizes);

        // Build the final scan script from the selection
        let scans = result.build_final_scans(num_components, &config);

        // C mozjpeg emits each candidate scan's header (incl. DRI) into its
        // trial buffer; `last_restart_interval` therefore evolves in TRIAL
        // order, not final-scan order, and a winning buffer carries a DRI
        // iff its trial's converted interval differed from the previous
        // emitting trial's. Simulate that emission so the final file's DRI
        // markers match byte-for-byte (jcmaster.c `copy_buffer` order).
        let dri_flags = (self.restart_interval > 0 || self.restart_in_rows > 0).then(|| {
            let mut emit: Vec<bool> = Vec::with_capacity(n);
            let mut last = 0usize;
            for cand in &candidate_scans {
                let mpr = Self::scan_mcus_per_row(cand, mcu_cols, actual_width, chroma_width);
                let ri = self.effective_restart(mpr);
                emit.push(ri != last);
                if ri != last {
                    last = ri;
                }
            }
            // Map each emitted final scan to its source candidate index.
            let mut winners: Vec<usize> = Vec::with_capacity(scans.len());
            let al = result.best_al_luma as usize;
            let al_c = result.best_al_chroma as usize;
            let min_al = al.min(al_c);
            winners.push(0);
            if num_components >= 3 && config.dc_scan_opt_mode != 0 {
                if result.interleave_chroma_dc && config.dc_scan_opt_mode != 1 {
                    winners.push(nsl);
                } else {
                    winners.push(nsl + 1);
                    winners.push(nsl + 2);
                }
            }
            if result.best_freq_split_luma > 0 {
                let k = result.best_freq_split_luma;
                winners.push(lfss + 2 * (k - 1) + 1);
                winners.push(lfss + 2 * (k - 1) + 2);
            } else {
                winners.push(lfss);
            }
            for ra in (min_al..al).rev() {
                winners.push(3 + 3 * ra);
            }
            if num_components >= 3 {
                // `chroma_full_base` = C's chroma_freq_split_scan_start.
                if result.best_freq_split_chroma > 0 {
                    let k = result.best_freq_split_chroma;
                    for off in 0..4 {
                        winners.push(chroma_full_base + 4 * (k - 1) + 2 + off);
                    }
                } else {
                    winners.push(chroma_full_base);
                    winners.push(chroma_full_base + 1);
                }
                let base = nsl + 3; // num_scans_chroma_dc
                for ra in (min_al..al_c).rev() {
                    winners.push(base + 6 * ra + 4);
                    winners.push(base + 6 * ra + 5);
                }
            }
            for ra in (0..min_al).rev() {
                winners.push(3 + 3 * ra);
                if num_components >= 3 {
                    winners.push(nsl + 3 + 6 * ra + 4);
                    winners.push(nsl + 3 + 6 * ra + 5);
                }
            }
            debug_assert_eq!(winners.len(), scans.len());
            winners.into_iter().map(|i| emit[i]).collect::<Vec<bool>>()
        });

        Ok((scans, dri_flags))
    }

    /// Encode a single progressive scan.
    #[allow(clippy::too_many_arguments)]
    fn encode_progressive_scan<W: Write>(
        &self,
        scan: &crate::types::ScanInfo,
        y_blocks: &[[i16; DCTSIZE2]],
        cb_blocks: &[[i16; DCTSIZE2]],
        cr_blocks: &[[i16; DCTSIZE2]],
        mcu_rows: usize,
        mcu_cols: usize,
        h_samp: u8,
        v_samp: u8,
        actual_width: usize,
        actual_height: usize,
        chroma_width: usize,
        chroma_height: usize,
        dc_luma: &DerivedTable,
        dc_chroma: &DerivedTable,
        ac_luma: &DerivedTable,
        ac_chroma: &DerivedTable,
        restart_interval: usize,
        encoder: &mut ProgressiveEncoder<W>,
    ) -> Result<()> {
        let is_dc_scan = scan.ss == 0 && scan.se == 0;
        let is_refinement = scan.ah != 0;

        if is_dc_scan {
            // DC scan - can be interleaved (multiple components)
            self.encode_dc_scan(
                scan,
                y_blocks,
                cb_blocks,
                cr_blocks,
                mcu_rows,
                mcu_cols,
                h_samp,
                v_samp,
                dc_luma,
                dc_chroma,
                is_refinement,
                restart_interval,
                encoder,
            )?;
        } else {
            // AC scan - single component only (non-interleaved)
            // For non-interleaved scans, use actual component block dimensions
            let comp_idx = scan.component_index[0] as usize;
            let blocks = match comp_idx {
                0 => y_blocks,
                1 => cb_blocks,
                2 => cr_blocks,
                _ => return Err(Error::InvalidComponentIndex(comp_idx)),
            };
            let ac_table = if comp_idx == 0 { ac_luma } else { ac_chroma };

            // Calculate actual block dimensions for this component.
            // Non-interleaved AC scans encode only the actual image blocks, not MCU padding.
            // This differs from interleaved DC scans which encode all MCU blocks.
            // Reference: ITU-T T.81 Section F.2.3
            let (block_cols, block_rows) = if comp_idx == 0 {
                // Y component: full resolution
                (
                    actual_width.div_ceil(DCTSIZE),
                    actual_height.div_ceil(DCTSIZE),
                )
            } else {
                // Chroma components: subsampled resolution
                (
                    chroma_width.div_ceil(DCTSIZE),
                    chroma_height.div_ceil(DCTSIZE),
                )
            };

            self.encode_ac_scan(
                scan,
                blocks,
                mcu_rows,
                mcu_cols,
                h_samp,
                v_samp,
                comp_idx,
                block_cols,
                block_rows,
                ac_table,
                is_refinement,
                restart_interval,
                encoder,
            )?;
        }

        Ok(())
    }

    /// Encode a DC scan (Ss=Se=0).
    #[allow(clippy::too_many_arguments)]
    fn encode_dc_scan<W: Write>(
        &self,
        scan: &crate::types::ScanInfo,
        y_blocks: &[[i16; DCTSIZE2]],
        cb_blocks: &[[i16; DCTSIZE2]],
        cr_blocks: &[[i16; DCTSIZE2]],
        mcu_rows: usize,
        mcu_cols: usize,
        h_samp: u8,
        v_samp: u8,
        dc_luma: &DerivedTable,
        dc_chroma: &DerivedTable,
        is_refinement: bool,
        restart_interval: usize,
        encoder: &mut ProgressiveEncoder<W>,
    ) -> Result<()> {
        let blocks_per_mcu_y = (h_samp * v_samp) as usize;
        let mut y_idx = 0;
        let mut c_idx = 0;
        let mut restarts_to_go = restart_interval;
        let mut restart_num = 0u8;

        for _mcu_row in 0..mcu_rows {
            for _mcu_col in 0..mcu_cols {
                // Emit restart marker at MCU boundaries (jcphuff emit_restart)
                if restart_interval > 0 && restarts_to_go == 0 {
                    encoder.emit_restart(restart_num, None)?;
                    restart_num = restart_num.wrapping_add(1) & 0x07;
                    restarts_to_go = restart_interval;
                }
                // Encode Y blocks
                for _ in 0..blocks_per_mcu_y {
                    if is_refinement {
                        encoder.encode_dc_refine(&y_blocks[y_idx], scan.al)?;
                    } else {
                        encoder.encode_dc_first(&y_blocks[y_idx], 0, dc_luma, scan.al)?;
                    }
                    y_idx += 1;
                }

                // Encode Cb
                if is_refinement {
                    encoder.encode_dc_refine(&cb_blocks[c_idx], scan.al)?;
                } else {
                    encoder.encode_dc_first(&cb_blocks[c_idx], 1, dc_chroma, scan.al)?;
                }

                // Encode Cr
                if is_refinement {
                    encoder.encode_dc_refine(&cr_blocks[c_idx], scan.al)?;
                } else {
                    encoder.encode_dc_first(&cr_blocks[c_idx], 2, dc_chroma, scan.al)?;
                }

                c_idx += 1;
                restarts_to_go = restarts_to_go.saturating_sub(1);
            }
        }

        Ok(())
    }

    /// Encode an AC scan (Ss > 0).
    ///
    /// **IMPORTANT**: Progressive AC scans are always non-interleaved, meaning blocks
    /// must be encoded in component raster order (row-major within the component's
    /// block grid), NOT in MCU-interleaved order.
    ///
    /// For non-interleaved scans, the number of blocks is determined by the actual
    /// component dimensions (ceil(width/8) × ceil(height/8)), NOT the MCU-padded
    /// dimensions. This is different from interleaved DC scans which use MCU order.
    /// The padding blocks (beyond actual image dimensions) have DC coefficients but
    /// no AC coefficients - the decoder only outputs the actual image dimensions.
    ///
    /// Reference: ITU-T T.81 Section F.2.3 - "The scan data for a non-interleaved
    /// scan shall consist of a sequence of entropy-coded segments... The data units
    /// are processed in the order defined by the scan component."
    #[allow(clippy::too_many_arguments)]
    fn encode_ac_scan<W: Write>(
        &self,
        scan: &crate::types::ScanInfo,
        blocks: &[[i16; DCTSIZE2]],
        _mcu_rows: usize,
        mcu_cols: usize,
        h_samp: u8,
        v_samp: u8,
        comp_idx: usize,
        block_cols: usize,
        block_rows: usize,
        ac_table: &DerivedTable,
        is_refinement: bool,
        restart_interval: usize,
        encoder: &mut ProgressiveEncoder<W>,
    ) -> Result<()> {
        // For Y component with subsampling, blocks are stored in MCU-interleaved order
        // but AC scans must encode them in component raster order.
        // For chroma components (1 block per MCU), the orders are identical.
        //
        // For non-interleaved scans, encode only the actual image blocks (block_rows × block_cols),
        // not all MCU-padded blocks. Padding blocks have DC coefficients but no AC coefficients.

        let blocks_per_mcu = if comp_idx == 0 {
            (h_samp * v_samp) as usize
        } else {
            1
        };
        // Non-interleaved scans restart per block (each block is one "MCU").
        let mut restarts_to_go = restart_interval;
        let mut restart_num = 0u8;

        if blocks_per_mcu == 1 {
            // Chroma or 4:4:4 Y: storage order = raster order
            let total_blocks = block_rows * block_cols;
            for block in blocks.iter().take(total_blocks) {
                if restart_interval > 0 && restarts_to_go == 0 {
                    encoder.emit_restart(restart_num, Some(ac_table))?;
                    restart_num = restart_num.wrapping_add(1) & 0x07;
                    restarts_to_go = restart_interval;
                }
                if is_refinement {
                    encoder
                        .encode_ac_refine(block, scan.ss, scan.se, scan.ah, scan.al, ac_table)?;
                } else {
                    encoder.encode_ac_first(block, scan.ss, scan.se, scan.al, ac_table)?;
                }
                restarts_to_go = restarts_to_go.saturating_sub(1);
            }
        } else {
            // Y component with subsampling (h_samp > 1 or v_samp > 1)
            // Convert from MCU-interleaved storage to component raster order
            let h = h_samp as usize;
            let v = v_samp as usize;

            for block_row in 0..block_rows {
                for block_col in 0..block_cols {
                    // Convert raster position to MCU-interleaved storage index
                    let mcu_row = block_row / v;
                    let mcu_col = block_col / h;
                    let v_idx = block_row % v;
                    let h_idx = block_col % h;
                    let storage_idx = mcu_row * (mcu_cols * blocks_per_mcu)
                        + mcu_col * blocks_per_mcu
                        + v_idx * h
                        + h_idx;

                    if restart_interval > 0 && restarts_to_go == 0 {
                        encoder.emit_restart(restart_num, Some(ac_table))?;
                        restart_num = restart_num.wrapping_add(1) & 0x07;
                        restarts_to_go = restart_interval;
                    }

                    if is_refinement {
                        encoder.encode_ac_refine(
                            &blocks[storage_idx],
                            scan.ss,
                            scan.se,
                            scan.ah,
                            scan.al,
                            ac_table,
                        )?;
                    } else {
                        encoder.encode_ac_first(
                            &blocks[storage_idx],
                            scan.ss,
                            scan.se,
                            scan.al,
                            ac_table,
                        )?;
                    }
                    restarts_to_go = restarts_to_go.saturating_sub(1);
                }
            }
        }

        Ok(())
    }

    /// Count DC symbols for a progressive DC scan.
    #[allow(clippy::too_many_arguments)]
    fn count_dc_scan_symbols(
        &self,
        scan: &crate::types::ScanInfo,
        y_blocks: &[[i16; DCTSIZE2]],
        cb_blocks: &[[i16; DCTSIZE2]],
        cr_blocks: &[[i16; DCTSIZE2]],
        mcu_rows: usize,
        mcu_cols: usize,
        h_samp: u8,
        v_samp: u8,
        restart_interval: usize,
        dc_luma_freq: &mut FrequencyCounter,
        dc_chroma_freq: &mut FrequencyCounter,
    ) {
        let blocks_per_mcu_y = (h_samp * v_samp) as usize;
        let mut y_idx = 0;
        let mut c_idx = 0;
        let mut counter = ProgressiveSymbolCounter::new();
        // C's gather applies the same restart resets as the output pass
        // (jchuff encode_mcu_gather / jcphuff emit_restart under
        // gather_statistics): DC predictions zero at each boundary.
        let mut restarts_to_go = restart_interval;

        for _mcu_row in 0..mcu_rows {
            for _mcu_col in 0..mcu_cols {
                if restart_interval > 0 && restarts_to_go == 0 {
                    counter.count_restart(None);
                    restarts_to_go = restart_interval;
                }
                // Y blocks
                for _ in 0..blocks_per_mcu_y {
                    counter.count_dc_first(&y_blocks[y_idx], 0, scan.al, dc_luma_freq);
                    y_idx += 1;
                }
                // Cb block
                counter.count_dc_first(&cb_blocks[c_idx], 1, scan.al, dc_chroma_freq);
                // Cr block
                counter.count_dc_first(&cr_blocks[c_idx], 2, scan.al, dc_chroma_freq);
                c_idx += 1;
                restarts_to_go = restarts_to_go.saturating_sub(1);
            }
        }
    }

    /// Count AC symbols for a progressive AC scan.
    ///
    /// Must iterate blocks in the same order as `encode_ac_scan` (component raster order)
    /// to ensure EOBRUN counts match and Huffman tables are correct.
    ///
    /// Uses actual block dimensions (not MCU-padded) for non-interleaved scans.
    #[allow(clippy::too_many_arguments)]
    fn count_ac_scan_symbols(
        &self,
        scan: &crate::types::ScanInfo,
        blocks: &[[i16; DCTSIZE2]],
        _mcu_rows: usize,
        mcu_cols: usize,
        h_samp: u8,
        v_samp: u8,
        comp_idx: usize,
        block_cols: usize,
        block_rows: usize,
        restart_interval: usize,
        ac_freq: &mut FrequencyCounter,
    ) {
        let blocks_per_mcu = if comp_idx == 0 {
            (h_samp * v_samp) as usize
        } else {
            1
        };

        let mut counter = ProgressiveSymbolCounter::new();
        let is_refinement = scan.ah != 0;
        let mut restarts_to_go = restart_interval;

        if blocks_per_mcu == 1 {
            // Chroma or 4:4:4 Y: storage order = raster order
            let total_blocks = block_rows * block_cols;
            for block in blocks.iter().take(total_blocks) {
                // Restart boundary: pending EOBRUN counts flush into stats
                // (C's emit_restart under gather_statistics).
                if restart_interval > 0 && restarts_to_go == 0 {
                    counter.count_restart(Some(ac_freq));
                    restarts_to_go = restart_interval;
                }
                if is_refinement {
                    counter.count_ac_refine(block, scan.ss, scan.se, scan.ah, scan.al, ac_freq);
                } else {
                    counter.count_ac_first(block, scan.ss, scan.se, scan.al, ac_freq);
                }
                restarts_to_go = restarts_to_go.saturating_sub(1);
            }
        } else {
            // Y component with subsampling - iterate in raster order (matching encode_ac_scan)
            let h = h_samp as usize;
            let v = v_samp as usize;

            for block_row in 0..block_rows {
                for block_col in 0..block_cols {
                    // Convert raster position to MCU-interleaved storage index
                    let mcu_row = block_row / v;
                    let mcu_col = block_col / h;
                    let v_idx = block_row % v;
                    let h_idx = block_col % h;
                    let storage_idx = mcu_row * (mcu_cols * blocks_per_mcu)
                        + mcu_col * blocks_per_mcu
                        + v_idx * h
                        + h_idx;

                    if restart_interval > 0 && restarts_to_go == 0 {
                        counter.count_restart(Some(ac_freq));
                        restarts_to_go = restart_interval;
                    }

                    if is_refinement {
                        counter.count_ac_refine(
                            &blocks[storage_idx],
                            scan.ss,
                            scan.se,
                            scan.ah,
                            scan.al,
                            ac_freq,
                        );
                    } else {
                        counter.count_ac_first(
                            &blocks[storage_idx],
                            scan.ss,
                            scan.se,
                            scan.al,
                            ac_freq,
                        );
                    }
                    restarts_to_go = restarts_to_go.saturating_sub(1);
                }
            }
        }

        // Flush any pending EOBRUN
        counter.finish_scan(Some(ac_freq));
    }
}

// ============================================================================
// Encode Trait Implementation
// ============================================================================

impl Encode for Encoder {
    fn encode_rgb(&self, rgb_data: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
        self.encode_rgb(rgb_data, width, height)
    }

    fn encode_gray(&self, gray_data: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
        self.encode_gray(gray_data, width, height)
    }
}

// Note: StreamingEncoder and EncodingStream are in the `streaming` module.

// Add streaming() method to Encoder
impl Encoder {
    /// Create a streaming encoder.
    ///
    /// Returns a [`StreamingEncoder`] which supports scanline-by-scanline encoding.
    /// Note that streaming mode does NOT support trellis quantization, progressive
    /// mode, or Huffman optimization (these require buffering the entire image).
    ///
    /// For full-featured encoding with all mozjpeg optimizations, use [`Encoder::new()`]
    /// with [`encode_rgb()`](Encoder::encode_rgb) or [`encode_gray()`](Encoder::encode_gray).
    ///
    /// # Example
    ///
    /// ```ignore
    /// use mozjpeg_rs::Encoder;
    /// use std::fs::File;
    ///
    /// let file = File::create("output.jpg")?;
    /// let mut stream = Encoder::streaming()
    ///     .quality(85)
    ///     .start_rgb(1920, 1080, file)?;
    ///
    /// // Write scanlines...
    /// stream.finish()?;
    /// ```
    pub fn streaming() -> StreamingEncoder {
        StreamingEncoder::baseline_fastest()
    }
}

// ============================================================================
// C mozjpeg differential-testing plumbing (crates/sys-config)
// ============================================================================

impl Encoder {
    /// Snapshot of the settings the C mozjpeg differential-testing layer
    /// needs. This is internal plumbing for the unpublished
    /// `crates/sys-config` crate (consumed by `CMozjpeg::from_encoder`), not
    /// part of the public API, and may change at any time.
    #[doc(hidden)]
    pub fn c_compat_config(&self) -> CCompatConfig {
        CCompatConfig {
            quality: self.quality,
            force_baseline: self.force_baseline,
            subsampling: self.subsampling,
            color_space: self.color_space,
            progressive: self.progressive,
            optimize_huffman: self.optimize_huffman,
            optimize_scans: self.optimize_scans,
            trellis: self.trellis,
            overshoot_deringing: self.overshoot_deringing,
            smoothing: self.smoothing,
            restart_interval: self.restart_interval,
            restart_in_rows: self.restart_in_rows,
            quant_table_idx: self.quant_table_idx,
            has_custom_qtables: self.custom_luma_qtable.is_some()
                || self.custom_chroma_qtable.is_some(),
            exif_data: self.exif_data.clone(),
            xmp_data: self.xmp_data.clone(),
            icc_profile: self.icc_profile.clone(),
            custom_markers: self.custom_markers.clone(),
        }
    }
}

/// Settings snapshot consumed by the unpublished `crates/sys-config` crate to
/// configure C mozjpeg identically to this encoder. Internal plumbing behind
/// [`Encoder::c_compat_config`]; not part of the public API.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct CCompatConfig {
    /// Quality level (1-100).
    pub quality: u8,
    /// Force baseline-compatible output.
    pub force_baseline: bool,
    /// Chroma subsampling mode.
    pub subsampling: Subsampling,
    /// Stored color space (YCbCr or untransformed RGB).
    pub color_space: JpegColorSpace,
    /// Progressive mode.
    pub progressive: bool,
    /// Huffman table optimization.
    pub optimize_huffman: bool,
    /// Progressive scan optimization.
    pub optimize_scans: bool,
    /// Trellis quantization configuration.
    pub trellis: TrellisConfig,
    /// Overshoot deringing.
    pub overshoot_deringing: bool,
    /// Smoothing factor (0 = disabled).
    pub smoothing: u8,
    /// Restart interval in MCUs.
    pub restart_interval: u16,
    /// Restart interval in MCU rows.
    pub restart_in_rows: u16,
    /// Quantization table variant.
    pub quant_table_idx: QuantTableIdx,
    /// Whether a custom luma/chroma quant table is set (C mozjpeg can't mirror it).
    pub has_custom_qtables: bool,
    /// EXIF payload.
    pub exif_data: Option<Vec<u8>>,
    /// XMP payload.
    pub xmp_data: Option<Vec<u8>>,
    /// ICC profile payload.
    pub icc_profile: Option<Vec<u8>>,
    /// Custom APP markers.
    pub custom_markers: Vec<(u8, Vec<u8>)>,
}

/// Unit tests for private encoder internals.
/// Public API tests are in tests/encode_tests.rs.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encoder_defaults() {
        // Default preset is ProgressiveBalanced
        let enc = Encoder::default();
        assert_eq!(enc.quality, 75);
        assert!(enc.progressive); // ProgressiveBalanced is progressive
        assert_eq!(enc.subsampling, Subsampling::S420);
        assert!(enc.trellis.enabled);
        assert!(enc.optimize_huffman);
        assert!(!enc.optimize_scans); // ProgressiveBalanced does NOT include optimize_scans
    }

    #[test]
    fn test_encoder_presets() {
        let fastest = Encoder::new(Preset::BaselineFastest);
        assert!(!fastest.progressive);
        assert!(!fastest.trellis.enabled);
        assert!(!fastest.optimize_huffman);

        let baseline = Encoder::new(Preset::BaselineBalanced);
        assert!(!baseline.progressive);
        assert!(baseline.trellis.enabled);
        assert!(baseline.optimize_huffman);

        let prog_balanced = Encoder::new(Preset::ProgressiveBalanced);
        assert!(prog_balanced.progressive);
        assert!(prog_balanced.trellis.enabled);
        assert!(!prog_balanced.optimize_scans);

        let prog_smallest = Encoder::new(Preset::ProgressiveSmallest);
        assert!(prog_smallest.progressive);
        assert!(prog_smallest.optimize_scans);
    }

    #[test]
    fn test_encoder_builder_fields() {
        let enc = Encoder::baseline_optimized()
            .quality(90)
            .progressive(true)
            .subsampling(Subsampling::S444);

        assert_eq!(enc.quality, 90);
        assert!(enc.progressive);
        assert_eq!(enc.subsampling, Subsampling::S444);
    }

    #[test]
    fn test_quality_clamping() {
        let enc = Encoder::baseline_optimized().quality(0);
        assert_eq!(enc.quality, 1);

        let enc = Encoder::baseline_optimized().quality(150);
        assert_eq!(enc.quality, 100);
    }

    #[test]
    fn test_natural_to_zigzag() {
        let mut natural = [0u16; 64];
        for i in 0..64 {
            natural[i] = i as u16;
        }
        let zigzag = natural_to_zigzag(&natural);

        assert_eq!(zigzag[0], 0);
        assert_eq!(zigzag[1], 1);
    }

    #[test]
    fn test_max_compression_uses_all_optimizations() {
        let encoder = Encoder::max_compression();
        assert!(encoder.trellis.enabled);
        assert!(encoder.progressive);
        assert!(encoder.optimize_huffman);
        assert!(encoder.optimize_scans);
    }

    #[test]
    fn test_encode_ycbcr_planar_444() {
        let width = 32u32;
        let height = 32u32;

        // Create test image with gradient pattern
        let y_plane: Vec<u8> = (0..width * height)
            .map(|i| ((i % width) * 255 / width) as u8)
            .collect();
        let cb_plane: Vec<u8> = (0..width * height)
            .map(|i| ((i / width) * 255 / height) as u8)
            .collect();
        let cr_plane: Vec<u8> = vec![128u8; (width * height) as usize];

        let encoder = Encoder::new(Preset::BaselineBalanced)
            .quality(85)
            .subsampling(Subsampling::S444);

        let jpeg_data = encoder
            .encode_ycbcr_planar(&y_plane, &cb_plane, &cr_plane, width, height)
            .expect("encode_ycbcr_planar should succeed");

        // Verify it's a valid JPEG
        assert!(jpeg_data.starts_with(&[0xFF, 0xD8, 0xFF])); // SOI + marker
        assert!(jpeg_data.ends_with(&[0xFF, 0xD9])); // EOI
        assert!(jpeg_data.len() > 200); // Reasonable size for 32x32
    }

    #[test]
    fn test_encode_ycbcr_planar_420() {
        let width = 32u32;
        let height = 32u32;

        // For 4:2:0, chroma planes are half resolution in each dimension
        let chroma_w = (width + 1) / 2;
        let chroma_h = (height + 1) / 2;

        let y_plane: Vec<u8> = vec![128u8; (width * height) as usize];
        let cb_plane: Vec<u8> = vec![100u8; (chroma_w * chroma_h) as usize];
        let cr_plane: Vec<u8> = vec![150u8; (chroma_w * chroma_h) as usize];

        let encoder = Encoder::new(Preset::BaselineBalanced)
            .quality(85)
            .subsampling(Subsampling::S420);

        let jpeg_data = encoder
            .encode_ycbcr_planar(&y_plane, &cb_plane, &cr_plane, width, height)
            .expect("encode_ycbcr_planar with 4:2:0 should succeed");

        // Verify it's a valid JPEG
        assert!(jpeg_data.starts_with(&[0xFF, 0xD8, 0xFF]));
        assert!(jpeg_data.ends_with(&[0xFF, 0xD9]));
    }

    #[test]
    fn test_encode_ycbcr_planar_422() {
        let width = 32u32;
        let height = 32u32;

        // For 4:2:2, chroma is half width, full height
        let chroma_w = (width + 1) / 2;

        let y_plane: Vec<u8> = vec![128u8; (width * height) as usize];
        let cb_plane: Vec<u8> = vec![100u8; (chroma_w * height) as usize];
        let cr_plane: Vec<u8> = vec![150u8; (chroma_w * height) as usize];

        let encoder = Encoder::new(Preset::BaselineBalanced)
            .quality(85)
            .subsampling(Subsampling::S422);

        let jpeg_data = encoder
            .encode_ycbcr_planar(&y_plane, &cb_plane, &cr_plane, width, height)
            .expect("encode_ycbcr_planar with 4:2:2 should succeed");

        assert!(jpeg_data.starts_with(&[0xFF, 0xD8, 0xFF]));
        assert!(jpeg_data.ends_with(&[0xFF, 0xD9]));
    }

    #[test]
    fn test_encode_ycbcr_planar_wrong_size() {
        let width = 32u32;
        let height = 32u32;

        // Correct Y plane but wrong chroma plane sizes for 4:2:0
        let y_plane: Vec<u8> = vec![128u8; (width * height) as usize];
        let cb_plane: Vec<u8> = vec![100u8; 10]; // Too small!
        let cr_plane: Vec<u8> = vec![150u8; 10]; // Too small!

        let encoder = Encoder::new(Preset::BaselineBalanced)
            .quality(85)
            .subsampling(Subsampling::S420);

        let result = encoder.encode_ycbcr_planar(&y_plane, &cb_plane, &cr_plane, width, height);

        assert!(result.is_err());
    }

    #[test]
    fn test_encode_ycbcr_planar_strided() {
        let width = 30u32; // Not a multiple of stride
        let height = 20u32;
        let y_stride = 32usize; // Stride with 2 bytes padding per row

        // For 4:2:0, chroma is half resolution
        let chroma_width = 15usize;
        let chroma_height = 10usize;
        let cb_stride = 16usize; // Stride with 1 byte padding per row

        // Create Y plane with stride (fill with gradient, padding with zeros)
        let mut y_plane = vec![0u8; y_stride * height as usize];
        for row in 0..height as usize {
            for col in 0..width as usize {
                y_plane[row * y_stride + col] = ((col * 255) / width as usize) as u8;
            }
        }

        // Create chroma planes with stride
        let mut cb_plane = vec![0u8; cb_stride * chroma_height];
        let mut cr_plane = vec![0u8; cb_stride * chroma_height];
        for row in 0..chroma_height {
            for col in 0..chroma_width {
                cb_plane[row * cb_stride + col] = 100;
                cr_plane[row * cb_stride + col] = 150;
            }
        }

        let encoder = Encoder::new(Preset::BaselineBalanced)
            .quality(85)
            .subsampling(Subsampling::S420);

        let jpeg_data = encoder
            .encode_ycbcr_planar_strided(
                &y_plane, y_stride, &cb_plane, cb_stride, &cr_plane, cb_stride, width, height,
            )
            .expect("strided encoding should succeed");

        // Verify it's a valid JPEG
        assert!(jpeg_data.starts_with(&[0xFF, 0xD8, 0xFF]));
        assert!(jpeg_data.ends_with(&[0xFF, 0xD9]));
    }

    #[test]
    fn test_encode_ycbcr_planar_strided_matches_packed() {
        let width = 32u32;
        let height = 32u32;

        // Create packed plane data
        let y_packed: Vec<u8> = (0..width * height).map(|i| (i % 256) as u8).collect();
        let chroma_w = (width + 1) / 2;
        let chroma_h = (height + 1) / 2;
        let cb_packed: Vec<u8> = vec![100u8; (chroma_w * chroma_h) as usize];
        let cr_packed: Vec<u8> = vec![150u8; (chroma_w * chroma_h) as usize];

        let encoder = Encoder::new(Preset::BaselineBalanced)
            .quality(85)
            .subsampling(Subsampling::S420);

        // Encode with packed API
        let jpeg_packed = encoder
            .encode_ycbcr_planar(&y_packed, &cb_packed, &cr_packed, width, height)
            .expect("packed encoding should succeed");

        // Encode with strided API (stride == width means packed)
        let jpeg_strided = encoder
            .encode_ycbcr_planar_strided(
                &y_packed,
                width as usize,
                &cb_packed,
                chroma_w as usize,
                &cr_packed,
                chroma_w as usize,
                width,
                height,
            )
            .expect("strided encoding should succeed");

        // Both should produce identical output
        assert_eq!(jpeg_packed, jpeg_strided);
    }

    // =========================================================================
    // Resource Estimation Tests
    // =========================================================================

    #[test]
    fn test_estimate_resources_basic() {
        let encoder = Encoder::new(Preset::BaselineBalanced);
        let estimate = encoder.estimate_resources(1920, 1080);

        // Should have reasonable memory estimate (> input size)
        let input_size = 1920 * 1080 * 3;
        assert!(
            estimate.peak_memory_bytes > input_size,
            "Peak memory {} should exceed input size {}",
            estimate.peak_memory_bytes,
            input_size
        );

        // Should have reasonable CPU cost (> 1.0 due to trellis)
        assert!(
            estimate.cpu_cost_multiplier > 1.0,
            "CPU cost {} should be > 1.0 for BaselineBalanced",
            estimate.cpu_cost_multiplier
        );

        // Block count should match expected
        assert!(estimate.block_count > 0, "Block count should be > 0");
    }

    #[test]
    fn test_estimate_resources_fastest_has_lower_cpu() {
        let fastest = Encoder::new(Preset::BaselineFastest);
        let balanced = Encoder::new(Preset::BaselineBalanced);

        let est_fast = fastest.estimate_resources(512, 512);
        let est_balanced = balanced.estimate_resources(512, 512);

        // Fastest should have lower CPU cost (no trellis)
        assert!(
            est_fast.cpu_cost_multiplier < est_balanced.cpu_cost_multiplier,
            "Fastest ({:.2}) should have lower CPU cost than Balanced ({:.2})",
            est_fast.cpu_cost_multiplier,
            est_balanced.cpu_cost_multiplier
        );
    }

    #[test]
    fn test_estimate_resources_progressive_has_higher_cpu() {
        let baseline = Encoder::new(Preset::BaselineBalanced);
        let progressive = Encoder::new(Preset::ProgressiveBalanced);

        let est_baseline = baseline.estimate_resources(512, 512);
        let est_prog = progressive.estimate_resources(512, 512);

        // Progressive should have higher CPU cost (multiple scans)
        assert!(
            est_prog.cpu_cost_multiplier > est_baseline.cpu_cost_multiplier,
            "Progressive ({:.2}) should have higher CPU cost than Baseline ({:.2})",
            est_prog.cpu_cost_multiplier,
            est_baseline.cpu_cost_multiplier
        );
    }

    #[test]
    fn test_estimate_resources_gray() {
        let encoder = Encoder::new(Preset::BaselineBalanced);
        let rgb_estimate = encoder.estimate_resources(512, 512);
        let gray_estimate = encoder.estimate_resources_gray(512, 512);

        // Grayscale should use less memory (1 channel vs 3)
        assert!(
            gray_estimate.peak_memory_bytes < rgb_estimate.peak_memory_bytes,
            "Grayscale memory {} should be less than RGB {}",
            gray_estimate.peak_memory_bytes,
            rgb_estimate.peak_memory_bytes
        );

        // Grayscale should have lower CPU cost
        assert!(
            gray_estimate.cpu_cost_multiplier < rgb_estimate.cpu_cost_multiplier,
            "Grayscale CPU {:.2} should be less than RGB {:.2}",
            gray_estimate.cpu_cost_multiplier,
            rgb_estimate.cpu_cost_multiplier
        );
    }

    // =========================================================================
    // Resource Limit Tests
    // =========================================================================

    #[test]
    fn test_dimension_limit_width() {
        let limits = Limits::default().max_width(100).max_height(100);
        let encoder = Encoder::new(Preset::BaselineFastest).limits(limits);

        let pixels = vec![128u8; 200 * 50 * 3];
        let result = encoder.encode_rgb(&pixels, 200, 50);

        assert!(matches!(result, Err(Error::DimensionLimitExceeded { .. })));
    }

    #[test]
    fn test_dimension_limit_height() {
        let limits = Limits::default().max_width(100).max_height(100);
        let encoder = Encoder::new(Preset::BaselineFastest).limits(limits);

        let pixels = vec![128u8; 50 * 200 * 3];
        let result = encoder.encode_rgb(&pixels, 50, 200);

        assert!(matches!(result, Err(Error::DimensionLimitExceeded { .. })));
    }

    #[test]
    fn test_dimension_limit_passes_when_within() {
        let limits = Limits::default().max_width(100).max_height(100);
        let encoder = Encoder::new(Preset::BaselineFastest).limits(limits);

        let pixels = vec![128u8; 64 * 64 * 3];
        let result = encoder.encode_rgb(&pixels, 64, 64);

        assert!(result.is_ok());
    }

    #[test]
    fn test_allocation_limit() {
        let limits = Limits::default().max_alloc_bytes(1000); // Very small limit
        let encoder = Encoder::new(Preset::BaselineFastest).limits(limits);

        let pixels = vec![128u8; 256 * 256 * 3];
        let result = encoder.encode_rgb(&pixels, 256, 256);

        assert!(matches!(result, Err(Error::AllocationLimitExceeded { .. })));
    }

    #[test]
    fn test_allocation_limit_passes_when_within() {
        let limits = Limits::default().max_alloc_bytes(10_000_000); // 10 MB limit
        let encoder = Encoder::new(Preset::BaselineFastest).limits(limits);

        let pixels = vec![128u8; 64 * 64 * 3];
        let result = encoder.encode_rgb(&pixels, 64, 64);

        assert!(result.is_ok());
    }

    #[test]
    fn test_pixel_count_limit() {
        let limits = Limits::default().max_pixel_count(1000); // Very small limit
        let encoder = Encoder::new(Preset::BaselineFastest).limits(limits);

        let pixels = vec![128u8; 64 * 64 * 3]; // 4096 pixels
        let result = encoder.encode_rgb(&pixels, 64, 64);

        assert!(matches!(result, Err(Error::PixelCountExceeded { .. })));
    }

    #[test]
    fn test_pixel_count_limit_passes_when_within() {
        let limits = Limits::default().max_pixel_count(10000); // 10000 pixels
        let encoder = Encoder::new(Preset::BaselineFastest).limits(limits);

        let pixels = vec![128u8; 64 * 64 * 3]; // 4096 pixels
        let result = encoder.encode_rgb(&pixels, 64, 64);

        assert!(result.is_ok());
    }

    #[test]
    fn test_icc_profile_size_limit() {
        let limits = Limits::default().max_icc_profile_bytes(100);
        let encoder = Encoder::new(Preset::BaselineFastest)
            .limits(limits)
            .icc_profile(vec![0u8; 1000]); // 1000 byte ICC profile

        let pixels = vec![128u8; 64 * 64 * 3];
        let result = encoder.encode_rgb(&pixels, 64, 64);

        assert!(matches!(result, Err(Error::IccProfileTooLarge { .. })));
    }

    #[test]
    fn test_icc_profile_size_limit_passes_when_within() {
        let limits = Limits::default().max_icc_profile_bytes(2000);
        let encoder = Encoder::new(Preset::BaselineFastest)
            .limits(limits)
            .icc_profile(vec![0u8; 1000]); // 1000 byte ICC profile

        let pixels = vec![128u8; 64 * 64 * 3];
        let result = encoder.encode_rgb(&pixels, 64, 64);

        assert!(result.is_ok());
    }

    #[test]
    fn test_limits_disabled_by_default() {
        let encoder = Encoder::new(Preset::BaselineFastest);
        assert_eq!(encoder.limits, Limits::none());
    }

    #[test]
    fn test_limits_has_limits() {
        assert!(!Limits::none().has_limits());
        assert!(Limits::default().max_width(100).has_limits());
        assert!(Limits::default().max_height(100).has_limits());
        assert!(Limits::default().max_pixel_count(1000).has_limits());
        assert!(Limits::default().max_alloc_bytes(1000).has_limits());
        assert!(Limits::default().max_icc_profile_bytes(1000).has_limits());
        assert!(Limits::default().max_exif_bytes(1000).has_limits());
        assert!(Limits::default().max_marker_bytes(1000).has_limits());
    }

    // =========================================================================
    // Metadata size limits (EXIF / custom APP markers) — issue #5 P2
    //
    // These are policy limits BELOW the JPEG 65533-byte per-segment format
    // bound (enforced unconditionally in marker.rs). They are checked in
    // `check_limits`, i.e. before any color conversion / DCT / trellis work.
    // =========================================================================

    /// 64x64 solid-gray RGB test image shared by the metadata-limit tests.
    fn metadata_test_pixels() -> Vec<u8> {
        vec![128u8; 64 * 64 * 3]
    }

    #[test]
    fn test_exif_size_limit_boundary() {
        // Cap at exactly 1000 bytes: 999 and 1000 pass, 1001 is rejected.
        for (len, should_pass) in [(999usize, true), (1000, true), (1001, false)] {
            let encoder = Encoder::new(Preset::BaselineFastest)
                .limits(Limits::default().max_exif_bytes(1000))
                .exif_data(vec![0u8; len]);

            let result = encoder.encode_rgb(&metadata_test_pixels(), 64, 64);

            if should_pass {
                assert!(result.is_ok(), "EXIF of {len} bytes should pass a 1000 cap");
            } else {
                assert!(
                    matches!(
                        result,
                        Err(Error::ExifDataTooLarge {
                            size: 1001,
                            limit: 1000
                        })
                    ),
                    "EXIF of {len} bytes should be rejected by a 1000 cap, got {result:?}"
                );
            }
        }
    }

    #[test]
    fn test_marker_size_limit_boundary() {
        // Cap at exactly 1000 bytes across all custom APP markers.
        for (len, should_pass) in [(999usize, true), (1000, true), (1001, false)] {
            let encoder = Encoder::new(Preset::BaselineFastest)
                .limits(Limits::default().max_marker_bytes(1000))
                .add_marker(4, vec![0u8; len]);

            let result = encoder.encode_rgb(&metadata_test_pixels(), 64, 64);

            if should_pass {
                assert!(
                    result.is_ok(),
                    "marker of {len} bytes should pass a 1000 cap"
                );
            } else {
                assert!(
                    matches!(
                        result,
                        Err(Error::MarkerDataTooLarge {
                            size: 1001,
                            limit: 1000
                        })
                    ),
                    "marker of {len} bytes should be rejected by a 1000 cap, got {result:?}"
                );
            }
        }
    }

    #[test]
    fn test_marker_size_limit_sums_across_markers() {
        // Three individually-legal markers whose sum exceeds the cap.
        let encoder = Encoder::new(Preset::BaselineFastest)
            .limits(Limits::default().max_marker_bytes(1000))
            .add_marker(4, vec![0u8; 400])
            .add_marker(5, vec![0u8; 400])
            .add_marker(6, vec![0u8; 400]);

        let result = encoder.encode_rgb(&metadata_test_pixels(), 64, 64);
        assert!(
            matches!(
                result,
                Err(Error::MarkerDataTooLarge {
                    size: 1200,
                    limit: 1000
                })
            ),
            "combined 1200 bytes should trip a 1000 cap, got {result:?}"
        );
    }

    #[test]
    fn test_metadata_limits_are_independent() {
        // An EXIF cap must not constrain custom markers, and vice versa.
        let exif_capped = Encoder::new(Preset::BaselineFastest)
            .limits(Limits::default().max_exif_bytes(100))
            .add_marker(4, vec![0u8; 5000]);
        assert!(
            exif_capped
                .encode_rgb(&metadata_test_pixels(), 64, 64)
                .is_ok()
        );

        let marker_capped = Encoder::new(Preset::BaselineFastest)
            .limits(Limits::default().max_marker_bytes(100))
            .exif_data(vec![0u8; 5000]);
        assert!(
            marker_capped
                .encode_rgb(&metadata_test_pixels(), 64, 64)
                .is_ok()
        );
    }

    #[test]
    fn test_metadata_limits_off_by_default_byte_identical() {
        let pixels = metadata_test_pixels();
        let exif = vec![7u8; 5000];
        let marker = vec![9u8; 5000];

        let build = |limits: Limits| {
            Encoder::new(Preset::ProgressiveBalanced)
                .quality(85)
                .limits(limits)
                .exif_data(exif.clone())
                .add_marker(4, marker.clone())
                .encode_rgb(&pixels, 64, 64)
                .expect("encode should succeed")
        };

        // No limits at all — the pre-existing behaviour.
        let baseline = build(Limits::none());
        // All-zero `Limits::default()` must behave identically to `none()`.
        assert_eq!(baseline, build(Limits::default()));
        // Generous caps must not perturb a single output byte either.
        assert_eq!(
            baseline,
            build(
                Limits::default()
                    .max_exif_bytes(1_000_000)
                    .max_marker_bytes(1_000_000)
            )
        );
        // And the metadata really is in the output (so the comparison is not vacuous).
        assert!(
            baseline.windows(16).any(|w| w == [7u8; 16]),
            "EXIF payload should appear in the encoded JPEG"
        );
        assert!(
            baseline.windows(16).any(|w| w == [9u8; 16]),
            "custom marker payload should appear in the encoded JPEG"
        );
    }

    #[test]
    fn test_metadata_limits_reject_before_encoding() {
        // Oversized metadata is rejected even when the pixel buffer is a size
        // mismatch that a later stage would catch: proves the metadata check
        // runs in `check_limits`, ahead of any pixel work.
        let result = Encoder::new(Preset::ProgressiveSmallest)
            .limits(Limits::default().max_exif_bytes(10))
            .exif_data(vec![0u8; 100])
            .encode_rgb(&[], 64, 64);
        assert!(
            matches!(result, Err(Error::ExifDataTooLarge { .. })),
            "EXIF cap should fire before the buffer-size check, got {result:?}"
        );

        let result = Encoder::new(Preset::ProgressiveSmallest)
            .limits(Limits::default().max_marker_bytes(10))
            .add_marker(4, vec![0u8; 100])
            .encode_rgb(&[], 64, 64);
        assert!(
            matches!(result, Err(Error::MarkerDataTooLarge { .. })),
            "marker cap should fire before the buffer-size check, got {result:?}"
        );
    }

    #[test]
    fn test_metadata_limits_apply_to_grayscale_and_rgba() {
        let gray = vec![128u8; 64 * 64];
        let rgba = vec![128u8; 64 * 64 * 4];

        let enc = |limits: Limits| {
            Encoder::new(Preset::BaselineFastest)
                .limits(limits)
                .exif_data(vec![0u8; 100])
                .add_marker(4, vec![0u8; 100])
        };

        assert!(matches!(
            enc(Limits::default().max_exif_bytes(50)).encode_gray(&gray, 64, 64),
            Err(Error::ExifDataTooLarge { .. })
        ));
        assert!(matches!(
            enc(Limits::default().max_marker_bytes(50)).encode_gray(&gray, 64, 64),
            Err(Error::MarkerDataTooLarge { .. })
        ));
        assert!(matches!(
            enc(Limits::default().max_exif_bytes(50)).encode_rgba(&rgba, 64, 64),
            Err(Error::ExifDataTooLarge { .. })
        ));
        assert!(matches!(
            enc(Limits::default().max_marker_bytes(50)).encode_rgba(&rgba, 64, 64),
            Err(Error::MarkerDataTooLarge { .. })
        ));
    }

    // =========================================================================
    // Stop-based Cancellation Tests
    // =========================================================================

    #[test]
    fn test_encode_rgb_with_stop_unstoppable() {
        use enough::Unstoppable;
        let encoder = Encoder::new(Preset::BaselineFastest);
        let pixels = vec![128u8; 64 * 64 * 3];

        let result = encoder.encode_rgb_with_stop(&pixels, 64, 64, &Unstoppable);
        assert!(result.is_ok());
    }

    #[test]
    fn test_encode_rgb_with_stop_pre_cancelled() {
        // Use CancellationContext with an already-set flag as our Stop impl
        let cancel = AtomicBool::new(true);
        let ctx = CancellationContext::new(Some(&cancel), None);

        let encoder = Encoder::new(Preset::BaselineFastest);
        let pixels = vec![128u8; 64 * 64 * 3];
        let result = encoder.encode_rgb_with_stop(&pixels, 64, 64, &ctx);

        assert!(matches!(result, Err(Error::Cancelled)));
    }

    #[test]
    fn test_encode_gray_with_stop_unstoppable() {
        use enough::Unstoppable;
        let encoder = Encoder::new(Preset::BaselineFastest);
        let pixels = vec![128u8; 64 * 64];

        let result = encoder.encode_gray_with_stop(&pixels, 64, 64, &Unstoppable);
        assert!(result.is_ok());
    }

    #[test]
    fn test_encode_with_stop_limits() {
        use enough::Unstoppable;
        let limits = Limits::default().max_width(32);
        let encoder = Encoder::new(Preset::BaselineFastest).limits(limits);

        let pixels = vec![128u8; 64 * 64 * 3];
        let result = encoder.encode_rgb_with_stop(&pixels, 64, 64, &Unstoppable);

        assert!(matches!(result, Err(Error::DimensionLimitExceeded { .. })));
    }

    /// A `Stop` that returns `Ok` for its first `limit` checks, then
    /// `Cancelled`. Used to prove the *loop* checks fire, not just the entry
    /// checks.
    struct CancelAfter {
        seen: std::sync::atomic::AtomicUsize,
        limit: usize,
    }
    impl enough::Stop for CancelAfter {
        fn check(&self) -> core::result::Result<(), enough::StopReason> {
            let n = self.seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n >= self.limit {
                Err(enough::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    /// Counts every `check()` call and never cancels. Used to derive a
    /// preset-independent check budget for the loop-cancellation tests.
    struct CountChecks(std::sync::atomic::AtomicUsize);
    impl enough::Stop for CountChecks {
        fn check(&self) -> core::result::Result<(), enough::StopReason> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
    }

    const ALL_PRESETS: [Preset; 4] = [
        Preset::BaselineFastest,
        Preset::BaselineBalanced,
        Preset::ProgressiveBalanced,
        Preset::ProgressiveSmallest,
    ];

    /// Non-uniform RGB test image so real coefficients/MCUs are exercised.
    fn gradient_rgb(w: u32, h: u32) -> Vec<u8> {
        let mut pixels = vec![0u8; (w * h) as usize * 3];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) as usize) * 3;
                pixels[i] = (x.wrapping_mul(4)) as u8;
                pixels[i + 1] = (y.wrapping_mul(5)) as u8;
                pixels[i + 2] = ((x + y).wrapping_mul(3)) as u8;
            }
        }
        pixels
    }

    fn gradient_gray(w: u32, h: u32) -> Vec<u8> {
        let mut pixels = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                pixels[(y * w + x) as usize] = ((x * 3 + y * 7) & 0xFF) as u8;
            }
        }
        pixels
    }

    #[test]
    fn test_encode_with_stop_unstoppable_is_byte_identical_all_presets() {
        use enough::Unstoppable;
        let (w, h) = (64u32, 48u32);
        let rgb = gradient_rgb(w, h);
        let gray = gradient_gray(w, h);
        // Every preset takes a different loop path (streaming baseline,
        // 2-pass baseline, progressive, progressive + optimize_scans); each
        // of those loops now carries a stop check that must be a no-op.
        for preset in ALL_PRESETS {
            let enc = Encoder::new(preset).quality(85);
            let plain = enc.encode_rgb(&rgb, w, h).unwrap();
            let stopped = enc.encode_rgb_with_stop(&rgb, w, h, &Unstoppable).unwrap();
            assert_eq!(
                plain, stopped,
                "Unstoppable must be byte-identical to encode_rgb ({preset:?})"
            );

            let plain = enc.encode_gray(&gray, w, h).unwrap();
            let stopped = enc
                .encode_gray_with_stop(&gray, w, h, &Unstoppable)
                .unwrap();
            assert_eq!(
                plain, stopped,
                "Unstoppable must be byte-identical to encode_gray ({preset:?})"
            );
        }
    }

    /// For every preset: measure how many checks a single-MCU-row image
    /// makes, then prove that (a) that exact budget lets the tiny image
    /// finish, and (b) the same budget cancels an image with many more MCU
    /// rows. The only way (b) can hold is if a check sits inside a loop
    /// whose trip count grows with image height — i.e. the block loop.
    #[test]
    fn test_encode_rgb_with_stop_cancels_inside_block_loop_all_presets() {
        let small = gradient_rgb(16, 16);
        let large = gradient_rgb(256, 512); // 32 MCU rows at 4:2:0
        for preset in ALL_PRESETS {
            let enc = Encoder::new(preset).quality(85);

            let counter = CountChecks(0.into());
            enc.encode_rgb_with_stop(&small, 16, 16, &counter).unwrap();
            let budget = counter.0.load(std::sync::atomic::Ordering::Relaxed);

            let small_stop = CancelAfter {
                seen: 0.into(),
                limit: budget,
            };
            assert!(
                enc.encode_rgb_with_stop(&small, 16, 16, &small_stop)
                    .is_ok(),
                "{preset:?}: tiny image must finish within its own check budget ({budget})"
            );

            let loop_stop = CancelAfter {
                seen: 0.into(),
                limit: budget,
            };
            assert!(
                matches!(
                    enc.encode_rgb_with_stop(&large, 256, 512, &loop_stop),
                    Err(Error::Cancelled)
                ),
                "{preset:?}: taller image must be cancelled by a per-MCU-row loop check (budget {budget})"
            );
        }
    }

    /// Same proof for the grayscale pipeline, which has its own three loop
    /// paths (single-pass, 2-pass Huffman, progressive) and previously never
    /// checked the token between the entry and exit checks.
    #[test]
    fn test_encode_gray_with_stop_cancels_inside_block_loop_all_presets() {
        let small = gradient_gray(16, 16);
        let large = gradient_gray(256, 512); // 64 MCU rows (8x8 MCUs)
        for preset in ALL_PRESETS {
            let enc = Encoder::new(preset).quality(85);

            let counter = CountChecks(0.into());
            enc.encode_gray_with_stop(&small, 16, 16, &counter).unwrap();
            let budget = counter.0.load(std::sync::atomic::Ordering::Relaxed);

            let small_stop = CancelAfter {
                seen: 0.into(),
                limit: budget,
            };
            assert!(
                enc.encode_gray_with_stop(&small, 16, 16, &small_stop)
                    .is_ok(),
                "{preset:?}: tiny gray image must finish within its own check budget ({budget})"
            );

            let loop_stop = CancelAfter {
                seen: 0.into(),
                limit: budget,
            };
            assert!(
                matches!(
                    enc.encode_gray_with_stop(&large, 256, 512, &loop_stop),
                    Err(Error::Cancelled)
                ),
                "{preset:?}: taller gray image must be cancelled by a per-MCU-row loop check (budget {budget})"
            );
        }
    }

    /// Progressive mode must check once per scan in addition to once per MCU
    /// row: a 16x16 image has one (RGB, 4:2:0) or two (gray) MCU rows, so
    /// the total check count must exceed entry + rows + exit by at least
    /// the number of scans in the fixed progressive script.
    #[test]
    fn test_encode_with_stop_checks_each_progressive_scan() {
        let enc = Encoder::new(Preset::ProgressiveBalanced).quality(85);

        let rgb = gradient_rgb(16, 16);
        let counter = CountChecks(0.into());
        enc.encode_rgb_with_stop(&rgb, 16, 16, &counter).unwrap();
        let rgb_checks = counter.0.load(std::sync::atomic::Ordering::Relaxed);
        let rgb_scans = generate_mozjpeg_max_compression_scans(3).len();
        // 2 entry checks + 1 MCU row (collect_blocks) + 1 exit check.
        assert!(
            rgb_checks >= 4 + rgb_scans,
            "RGB progressive: expected >= {} checks (4 fixed + {rgb_scans} scans), got {rgb_checks}",
            4 + rgb_scans
        );

        let gray = gradient_gray(16, 16);
        let counter = CountChecks(0.into());
        enc.encode_gray_with_stop(&gray, 16, 16, &counter).unwrap();
        let gray_checks = counter.0.load(std::sync::atomic::Ordering::Relaxed);
        let gray_scans = generate_mozjpeg_max_compression_scans(1).len();
        // 2 entry checks + 2 MCU rows (8x8 MCUs) + 1 exit check.
        assert!(
            gray_checks >= 5 + gray_scans,
            "gray progressive: expected >= {} checks (5 fixed + {gray_scans} scans), got {gray_checks}",
            5 + gray_scans
        );
    }

    #[test]
    fn test_encode_rgb_with_stop_cancels_inside_mcu_loop() {
        // Same small check budget for both: a tiny single-MCU-row image
        // finishes (only entry + 1 row checked), while a large multi-MCU-row
        // image is cancelled — proving the cancellation comes from the
        // per-MCU-row loop check, not just the fixed entry checks.
        let enc = Encoder::new(Preset::BaselineFastest).quality(85);

        let small = vec![128u8; 16 * 16 * 3];
        let small_stop = CancelAfter {
            seen: 0.into(),
            limit: 10,
        };
        assert!(
            enc.encode_rgb_with_stop(&small, 16, 16, &small_stop)
                .is_ok(),
            "tiny image should finish within the check budget"
        );

        let large = vec![128u8; 256 * 256 * 3];
        let loop_stop = CancelAfter {
            seen: 0.into(),
            limit: 10,
        };
        assert!(
            matches!(
                enc.encode_rgb_with_stop(&large, 256, 256, &loop_stop),
                Err(Error::Cancelled)
            ),
            "large image must be cancelled by the per-MCU-row loop check"
        );
    }

    #[test]
    fn test_cancellation_context_implements_stop() {
        let ctx = CancellationContext::none();
        assert!(!enough::Stop::may_stop(&ctx));
        assert!(enough::Stop::check(&ctx).is_ok());

        let cancel = AtomicBool::new(false);
        let ctx = CancellationContext::new(Some(&cancel), None);
        assert!(enough::Stop::may_stop(&ctx));
        assert!(enough::Stop::check(&ctx).is_ok());

        cancel.store(true, Ordering::Relaxed);
        assert!(enough::Stop::check(&ctx).is_err());
    }

    #[test]
    fn test_cancellation_context_timeout_via_stop() {
        let ctx = CancellationContext {
            cancel: None,
            deadline: Some(Instant::now() - Duration::from_secs(1)),
        };
        assert!(enough::Stop::may_stop(&ctx));
        let err = enough::Stop::check(&ctx).unwrap_err();
        assert!(matches!(err, enough::StopReason::TimedOut));
    }

    #[test]
    fn test_stop_reason_to_error_cancelled() {
        let err: Error = enough::StopReason::Cancelled.into();
        assert!(matches!(err, Error::Cancelled));
    }

    #[test]
    fn test_stop_reason_to_error_timed_out() {
        let err: Error = enough::StopReason::TimedOut.into();
        assert!(matches!(err, Error::TimedOut));
    }

    // =========================================================================
    // Deprecated Cancellation Tests (backwards compat)
    // =========================================================================

    #[test]
    #[allow(deprecated)]
    fn test_cancellable_with_no_cancellation() {
        let encoder = Encoder::new(Preset::BaselineFastest);
        let pixels = vec![128u8; 64 * 64 * 3];

        let result = encoder.encode_rgb_cancellable(&pixels, 64, 64, None, None);

        assert!(result.is_ok());
    }

    #[test]
    #[allow(deprecated)]
    fn test_cancellable_immediate_cancel() {
        let encoder = Encoder::new(Preset::BaselineFastest);
        let pixels = vec![128u8; 64 * 64 * 3];
        let cancel = AtomicBool::new(true); // Already cancelled

        let result = encoder.encode_rgb_cancellable(&pixels, 64, 64, Some(&cancel), None);

        assert!(matches!(result, Err(Error::Cancelled)));
    }

    #[test]
    #[allow(deprecated)]
    fn test_cancellable_with_timeout() {
        let encoder = Encoder::new(Preset::BaselineFastest);
        let pixels = vec![128u8; 64 * 64 * 3];

        // 10 second timeout - should complete well within this
        let result =
            encoder.encode_rgb_cancellable(&pixels, 64, 64, None, Some(Duration::from_secs(10)));

        assert!(result.is_ok());
    }

    #[test]
    #[allow(deprecated)]
    fn test_cancellable_gray() {
        let encoder = Encoder::new(Preset::BaselineFastest);
        let pixels = vec![128u8; 64 * 64];

        let result = encoder.encode_gray_cancellable(&pixels, 64, 64, None, None);

        assert!(result.is_ok());
    }

    #[test]
    #[allow(deprecated)]
    fn test_cancellable_with_limits() {
        // Test that limits work in cancellable method too
        let limits = Limits::default().max_width(32);
        let encoder = Encoder::new(Preset::BaselineFastest).limits(limits);

        let pixels = vec![128u8; 64 * 64 * 3];
        let result = encoder.encode_rgb_cancellable(&pixels, 64, 64, None, None);

        assert!(matches!(result, Err(Error::DimensionLimitExceeded { .. })));
    }

    #[test]
    fn test_cancellation_context_none() {
        let ctx = CancellationContext::none();
        assert!(ctx.check().is_ok());
    }

    #[test]
    fn test_cancellation_context_with_cancel_flag() {
        use std::sync::atomic::Ordering;

        let cancel = AtomicBool::new(false);
        let ctx = CancellationContext::new(Some(&cancel), None);
        assert!(ctx.check().is_ok());

        cancel.store(true, Ordering::Relaxed);
        assert!(matches!(ctx.check(), Err(Error::Cancelled)));
    }

    #[test]
    fn test_cancellation_context_with_expired_deadline() {
        // Create a deadline that's already passed
        let ctx = CancellationContext {
            cancel: None,
            deadline: Some(Instant::now() - Duration::from_secs(1)),
        };

        assert!(matches!(ctx.check(), Err(Error::TimedOut)));
    }

    #[test]
    fn test_dimension_exact_at_limit_passes() {
        // Dimensions exactly at limit should pass
        let limits = Limits::default().max_width(64).max_height(64);
        let encoder = Encoder::new(Preset::BaselineFastest).limits(limits);

        let pixels = vec![128u8; 64 * 64 * 3];
        let result = encoder.encode_rgb(&pixels, 64, 64);

        assert!(result.is_ok());
    }

    #[test]
    fn test_pixel_count_exact_at_limit_passes() {
        // Pixel count exactly at limit should pass
        let limits = Limits::default().max_pixel_count(4096); // Exactly 64*64
        let encoder = Encoder::new(Preset::BaselineFastest).limits(limits);

        let pixels = vec![128u8; 64 * 64 * 3];
        let result = encoder.encode_rgb(&pixels, 64, 64);

        assert!(result.is_ok());
    }

    #[test]
    fn test_multiple_limits_all_checked() {
        // Test that all limits are checked, not just the first
        let limits = Limits::default()
            .max_width(1000)
            .max_height(1000)
            .max_pixel_count(100); // This should fail

        let encoder = Encoder::new(Preset::BaselineFastest).limits(limits);
        let pixels = vec![128u8; 64 * 64 * 3]; // 4096 pixels

        let result = encoder.encode_rgb(&pixels, 64, 64);
        assert!(matches!(result, Err(Error::PixelCountExceeded { .. })));
    }

    #[test]
    fn test_limits_with_grayscale() {
        let limits = Limits::default().max_pixel_count(100);
        let encoder = Encoder::new(Preset::BaselineFastest).limits(limits);

        let pixels = vec![128u8; 64 * 64]; // Grayscale, 4096 pixels
        let result = encoder.encode_gray(&pixels, 64, 64);

        assert!(matches!(result, Err(Error::PixelCountExceeded { .. })));
    }

    #[test]
    fn test_estimate_resources_with_subsampling() {
        let encoder_444 = Encoder::new(Preset::BaselineBalanced).subsampling(Subsampling::S444);
        let encoder_420 = Encoder::new(Preset::BaselineBalanced).subsampling(Subsampling::S420);

        let est_444 = encoder_444.estimate_resources(512, 512);
        let est_420 = encoder_420.estimate_resources(512, 512);

        // 4:4:4 should use more memory than 4:2:0 (no chroma downsampling)
        assert!(
            est_444.peak_memory_bytes > est_420.peak_memory_bytes,
            "4:4:4 memory {} should exceed 4:2:0 memory {}",
            est_444.peak_memory_bytes,
            est_420.peak_memory_bytes
        );
    }

    #[test]
    fn test_estimate_resources_block_count() {
        // With 4:2:0 subsampling (default): Y gets full blocks, chroma gets 1/4
        let encoder = Encoder::new(Preset::BaselineFastest);

        // 64x64 image with 4:2:0:
        // Y blocks: 8x8 = 64
        // Chroma: 32x32 pixels, 4x4 blocks each = 16 per component
        // Total: 64 + 16 + 16 = 96
        let estimate = encoder.estimate_resources(64, 64);
        assert_eq!(estimate.block_count, 96);

        // With 4:4:4 subsampling: all components get full blocks
        let encoder_444 = Encoder::new(Preset::BaselineFastest).subsampling(Subsampling::S444);
        let estimate_444 = encoder_444.estimate_resources(64, 64);
        // 64 blocks * 3 components = 192
        assert_eq!(estimate_444.block_count, 192);
    }

    #[test]
    #[allow(deprecated)]
    fn test_cancellable_gray_with_limits() {
        let limits = Limits::default().max_width(32);
        let encoder = Encoder::new(Preset::BaselineFastest).limits(limits);

        let pixels = vec![128u8; 64 * 64];
        let result = encoder.encode_gray_cancellable(&pixels, 64, 64, None, None);

        assert!(matches!(result, Err(Error::DimensionLimitExceeded { .. })));
    }
}
