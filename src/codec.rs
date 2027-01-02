//! zencodec trait implementations for mozjpeg-rs.
//!
//! Provides [`MozjpegEncoderConfig`] implementing the encode trait hierarchy
//! from zencodec, wrapping the native mozjpeg-rs [`Encoder`](crate::Encoder) API.
//!
//! This is a thin adapter layer — the native API remains untouched.
//!
//! # Trait mapping
//!
//! | zencodec | mozjpeg-rs adapter |
//! |----------------|-----------------|
//! | `EncoderConfig` | [`MozjpegEncoderConfig`] |
//! | `EncodeJob` | [`MozjpegEncodeJob`] |
//! | `Encoder` | [`MozjpegEncoder`] |
//! | `RowEncoder` | [`MozjpegRowEncoder`] |

use zencodec::encode::{
    BoxedError, BufferedRowEncoder, BufferedRowError, EncodeCapabilities, EncodeDeclaration,
    EncodeOutput, EncodePlan, EncodePolicy, InputRetention, OutputTiming, RowEncoder, Unsupported,
};
use zencodec::output_patch::OutputFinish;
use zencodec::{
    ImageFormat, Metadata, MetadataPolicy, Orientation, ResourceLimits, SharedPulse,
    UnsupportedOperation,
};
use zenpixels::{PixelFormat, PixelView, PixelViewMut};

use crate::error::Error;
use crate::types::{JpegColorSpace, Preset, Subsampling};

// ============================================================================
// Capabilities
// ============================================================================

/// JPEG encode capabilities.
static MOZJPEG_ENCODE_CAPS: EncodeCapabilities = EncodeCapabilities::new()
    .with_icc(true)
    .with_exif(true)
    .with_xmp(true)
    .with_stop(true)
    .with_lossy(true)
    .with_push_rows(true)
    .with_native_gray(true)
    .with_enforces_max_pixels(true)
    .with_enforces_max_memory(true)
    .with_quality_range(1.0, 100.0)
    .with_effort_range(0, 3);

const fn srgb_opaque() -> zenpixels::ColorSpace {
    zenpixels::ColorSpace::rgb(
        zenpixels::Primaries::Bt709,
        zenpixels::Transfer::Srgb,
        zenpixels::SignalRange::Full,
        zenpixels::AlphaMode::Opaque,
        None,
    )
}

const RGBA8_SRGB_OPAQUE: PixelFormat =
    PixelFormat::new_const(zenpixels::SampleLayout::RGBA8, srgb_opaque());
const BGRA8_SRGB_OPAQUE: PixelFormat =
    PixelFormat::new_const(zenpixels::SampleLayout::BGRA8, srgb_opaque());

/// Supported encode pixel formats.
///
/// RGBA8, RGBX8, BGRA8, and BGRX8 (including opaque alpha variants) are
/// supported directly — the 4th byte (alpha or padding) is ignored and rows
/// are converted row-by-row with a single-row scratch buffer (no full-frame
/// intermediate allocation).
static ENCODE_PIXEL_FORMATS: &[PixelFormat] = &[
    PixelFormat::RGB8_SRGB,
    PixelFormat::RGBA8_SRGB,
    RGBA8_SRGB_OPAQUE,
    PixelFormat::RGBX8_SRGB,
    PixelFormat::BGRA8_SRGB,
    BGRA8_SRGB_OPAQUE,
    PixelFormat::BGRX8_SRGB,
    PixelFormat::GRAY8_SRGB,
];

/// XMP APP1 namespace header (`http://ns.adobe.com/xap/1.0/\0`).
const XMP_APP1_NAMESPACE: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";

/// Maximum XMP payload that fits in a single JPEG APP1 marker
/// (65535 - 2 length bytes - 29 namespace bytes).
const MAX_SINGLE_MARKER_XMP_LEN: usize = 65_535 - 2 - XMP_APP1_NAMESPACE.len();

/// Maximum EXIF payload that fits in a single JPEG APP1 marker
/// (65535 - 2 length bytes - 6 `Exif\0\0` bytes).
const MAX_SINGLE_MARKER_EXIF_LEN: usize = 65_535 - 2 - 6;

/// Maximum ICC profile bytes across 255 APP2 chunks (65519 bytes per chunk).
const MAX_ICC_PROFILE_LEN: usize = 255 * 65_519;

// ============================================================================
// EncoderConfig
// ============================================================================

/// mozjpeg-rs encoder configuration implementing [`zencodec::encode::EncoderConfig`].
///
/// Wraps [`crate::Encoder`] with the zencodec trait interface.
/// Defaults to `Preset::ProgressiveBalanced` at quality 85.
///
/// # Effort mapping
///
/// | Effort | Preset |
/// |--------|--------|
/// | 0 | `BaselineFastest` |
/// | 1 | `BaselineBalanced` |
/// | 2 | `ProgressiveBalanced` (default) |
/// | 3 | `ProgressiveSmallest` |
#[derive(Clone, Debug)]
pub struct MozjpegEncoderConfig {
    quality: u8,
    effort: i32,
    subsampling: Subsampling,
    color_space: JpegColorSpace,
    /// Original codec quality selected through the fidelity API.
    generic_quality_input: Option<f32>,
}

impl MozjpegEncoderConfig {
    /// Create a default config at quality 85, effort 2 (progressive balanced).
    #[must_use]
    pub fn new() -> Self {
        Self {
            quality: 85,
            effort: 2,
            subsampling: Subsampling::S420,
            color_space: JpegColorSpace::YCbCr,
            generic_quality_input: None,
        }
    }

    /// Set chroma subsampling mode.
    #[must_use]
    pub fn with_subsampling(mut self, subsampling: Subsampling) -> Self {
        self.subsampling = subsampling;
        self
    }

    /// Set the color space color input is stored in. See
    /// [`crate::Encoder::color_space`].
    #[must_use]
    pub fn with_color_space(mut self, color_space: JpegColorSpace) -> Self {
        self.color_space = color_space;
        self
    }

    fn with_codec_quality(mut self, quality: f32) -> Self {
        let clamped = quality.clamp(1.0, 100.0);
        self.generic_quality_input = Some(clamped);
        self.quality = clamped.round() as u8;
        self
    }

    /// Build the native [`crate::Encoder`] from current settings.
    fn to_encoder(&self) -> crate::Encoder {
        let preset = match self.effort {
            0 => Preset::BaselineFastest,
            1 => Preset::BaselineBalanced,
            3 => Preset::ProgressiveSmallest,
            _ => Preset::ProgressiveBalanced,
        };
        crate::Encoder::new(preset)
            .quality(self.quality)
            .subsampling(self.subsampling)
            .color_space(self.color_space)
    }
}

impl Default for MozjpegEncoderConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl zencodec::encode::EncoderConfig for MozjpegEncoderConfig {
    type Error = Error;
    type Job = MozjpegEncodeJob;

    fn format() -> ImageFormat {
        ImageFormat::Jpeg
    }

    fn supported_pixel_formats() -> &'static [PixelFormat] {
        ENCODE_PIXEL_FORMATS
    }

    fn capabilities() -> &'static EncodeCapabilities {
        &MOZJPEG_ENCODE_CAPS
    }

    fn with_generic_effort(mut self, effort: i32) -> Self {
        self.effort = effort.clamp(0, 3);
        self
    }

    fn generic_effort(&self) -> Option<i32> {
        Some(self.effort)
    }

    /// Honor a [`Fidelity`](zencodec::encode::Fidelity) target as natively as
    /// mozjpeg allows. JPEG has no lossless codestream, and mozjpeg-rs exposes a
    /// single quality dial (no native metric loop), so every target maps onto
    /// that dial:
    ///
    /// - `Lossless` → best-effort top quality (100); `resolved_target_fidelity`
    ///   reports the lossy quality, never `Lossless`.
    /// - `CodecSpecificQuality(q)` → the mozjpeg quality dial directly.
    /// - `ApproxSsim2(s)` → the score fed onto the quality dial (no native
    ///   SSIM2), reported as `codec_quality`.
    /// - `ApproxButteraugli(d)` → coarse linear map onto the quality dial.
    fn with_fidelity(self, fidelity: zencodec::encode::Fidelity) -> Self {
        use zencodec::encode::{Fidelity, LossyTarget};
        match fidelity {
            Fidelity::Lossless => self.with_codec_quality(100.0),
            Fidelity::Lossy(LossyTarget::CodecSpecificQuality(q)) => self.with_codec_quality(q),
            Fidelity::Lossy(LossyTarget::ApproxSsim2(s)) => self.with_codec_quality(s),
            Fidelity::Lossy(LossyTarget::ApproxButteraugli(d)) => {
                let q = (100.0 - 12.0 * d).clamp(0.0, 100.0);
                self.with_codec_quality(q)
            }
            // `Fidelity` / `LossyTarget` are `#[non_exhaustive]`.
            _ => self.with_codec_quality(85.0),
        }
    }

    fn resolved_target_fidelity(&self) -> Option<zencodec::encode::Fidelity> {
        Some(zencodec::encode::Fidelity::codec_quality(
            self.generic_quality_input
                .unwrap_or(f32::from(self.quality)),
        ))
    }

    /// Uncalibrated structural estimate of encode peak memory / time.
    ///
    /// mozjpeg encodes JPEG serially (single-threaded from our perspective).
    /// Peak ≈ input + libjpeg working buffers (a few MB plus a fraction of the
    /// input); output is a small fraction of the input (JPEG ~0.1× typical).
    /// These coefficients are structural placeholders, not measured.
    fn estimate_encode_resources(
        &self,
        image: &zencodec::estimate::ImageCharacteristics,
        compute: &zencodec::estimate::ComputeEnvironment,
    ) -> zencodec::estimate::ResourceEstimate {
        use zencodec::estimate::{ResourceEstimate, ThreadingInformation};
        let input = image.uncompressed_frame_bytes();
        // mozjpeg: serial; peak ~ input + libjpeg working buffers
        // (~a few MB + a fraction of input) + small output (~0.1x input typical).
        let working = (input / 2).saturating_add(4u64 << 20);
        let typ = input.saturating_add(working);
        ResourceEstimate::new(typ, (image.pixels() as f64 / 80_000.0) as u64)
            .with_peak_memory_bytes_max(typ.saturating_mul(2))
            .with_threading(ThreadingInformation::SERIAL)
            .at_cores(compute.cores())
    }

    fn job(self) -> Self::Job {
        MozjpegEncodeJob {
            config: self,
            pulse: None,
            metadata: None,
            metadata_requirement: None,
            limits: ResourceLimits::none(),
            image_size: None,
        }
    }
}

// ============================================================================
// EncodeJob
// ============================================================================

/// Per-operation mozjpeg encode job.
///
/// Created by [`zencodec::encode::EncoderConfig::job()`] on
/// [`MozjpegEncoderConfig`]. Consumed by creating a [`MozjpegEncoder`].
pub struct MozjpegEncodeJob {
    config: MozjpegEncoderConfig,
    pulse: Option<SharedPulse>,
    metadata: Option<Metadata>,
    metadata_requirement: Option<Metadata>,
    limits: ResourceLimits,
    image_size: Option<(u32, u32)>,
}

impl zencodec::encode::EncodeJob for MozjpegEncodeJob {
    type Error = Error;
    type Enc = MozjpegEncoder;
    type RowEnc = MozjpegRowEncoder;
    type AnimationFrameEnc = Unsupported<Self::Error>;

    fn with_pulse(mut self, pulse: SharedPulse) -> Self {
        self.pulse = Some(pulse);
        self
    }

    fn with_unfiltered_metadata(mut self, meta: Metadata) -> Self {
        self.metadata = Some(meta);
        self
    }

    fn try_set_metadata_policy(
        &mut self,
        meta: Metadata,
        policy: MetadataPolicy,
    ) -> Result<(), BoxedError> {
        let retained = zenmeta::metadata::filter(&meta, &policy);
        // JPEG has no exact carrier for CICP or HDR light-level/mastering values.
        if retained.cicp.is_some()
            || retained.content_light_level.is_some()
            || retained.mastering_display.is_some()
            || retained.diffuse_white.is_some()
        {
            return Err(Box::new(UnsupportedOperation::MetadataRetention));
        }
        // Reject blobs that the marker writer cannot emit byte-exact.
        if retained
            .icc_profile
            .as_ref()
            .is_some_and(|icc| icc.is_empty() || icc.len() > MAX_ICC_PROFILE_LEN)
            || retained.xmp.as_ref().is_some_and(|xmp| {
                xmp.is_empty()
                    || xmp.len() > MAX_SINGLE_MARKER_XMP_LEN
                    || core::str::from_utf8(xmp).is_err()
            })
            || retained.exif.as_ref().is_some_and(|exif| {
                exif.is_empty()
                    || exif.len() > MAX_SINGLE_MARKER_EXIF_LEN
                    || exif.starts_with(b"Exif\0\0")
            })
        {
            return Err(Box::new(UnsupportedOperation::MetadataRetention));
        }
        if let Some(exif) = &retained.exif {
            let Some(parsed) = zenmeta::exif::Exif::parse(exif) else {
                return Err(Box::new(UnsupportedOperation::MetadataRetention));
            };
            if retained.orientation != Orientation::Identity
                && parsed.orientation() != Some(retained.orientation)
            {
                return Err(Box::new(UnsupportedOperation::MetadataRetention));
            }
        } else if retained.orientation != Orientation::Identity {
            // Without an EXIF carrier, mozjpeg-rs cannot represent non-identity orientation.
            return Err(Box::new(UnsupportedOperation::MetadataRetention));
        }
        if policy == MetadataPolicy::PreserveExact && meta.exif.is_some() && retained.exif.is_none()
        {
            return Err(Box::new(UnsupportedOperation::MetadataRetention));
        }
        if self.config.to_encoder().is_grayscale_output()
            && retained
                .icc_profile
                .as_deref()
                .is_some_and(|icc| !icc_profile_matches_output(icc, true))
        {
            return Err(Box::new(UnsupportedOperation::MetadataRetention));
        }
        self.metadata = Some(retained.clone());
        self.metadata_requirement = Some(retained);
        Ok(())
    }

    fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }

    fn try_set_policy(&mut self, policy: EncodePolicy) -> Result<(), UnsupportedOperation> {
        if policy != EncodePolicy::none() {
            return Err(UnsupportedOperation::EncodePolicy);
        }
        Ok(())
    }

    fn with_canvas_size(mut self, width: u32, height: u32) -> Self {
        self.image_size = Some((width, height));
        self
    }

    fn encoder(self) -> Result<MozjpegEncoder, Self::Error> {
        self.validate_metadata()?;
        Ok(MozjpegEncoder {
            inner: self.config.to_encoder(),
            pulse: self.pulse,
            metadata: self.metadata,
            limits: self.limits,
        })
    }

    fn resource_limits(&self) -> Option<ResourceLimits> {
        Some(self.limits)
    }

    fn plan_encode(&self, declaration: &EncodeDeclaration) -> Result<EncodePlan, BoxedError> {
        self.validate_metadata()?;
        self.validate_row_declaration(declaration)?;
        Ok(EncodePlan::rows(OutputTiming::AT_FINISH).with_retention(InputRetention::FullFrame))
    }

    fn row_encoder(self, declaration: &EncodeDeclaration) -> Result<Self::RowEnc, Self::Error> {
        let max_bytes = self.validate_row_declaration(declaration)?;
        let encoder = self.encoder()?;
        BufferedRowEncoder::with_max_bytes(encoder, declaration, max_bytes)
            .map(MozjpegRowEncoder)
            .map_err(map_row_error)
    }

    fn animation_frame_encoder(self) -> Result<Self::AnimationFrameEnc, Self::Error> {
        Err(Error::UnsupportedFeature("JPEG does not support animation"))
    }
}

impl MozjpegEncodeJob {
    fn validate_metadata(&self) -> Result<(), Error> {
        if self.metadata_requirement.is_some() && self.metadata != self.metadata_requirement {
            return Err(Error::UnsupportedFeature(
                "metadata modified after try_set_metadata_policy",
            ));
        }
        Ok(())
    }

    fn validate_row_declaration(&self, declaration: &EncodeDeclaration) -> Result<usize, Error> {
        let (width, height) = (declaration.width, declaration.height);
        if width == 0 || height == 0 || width > u32::from(u16::MAX) || height > u32::from(u16::MAX)
        {
            return Err(Error::InvalidDimensions { width, height });
        }
        if self.image_size.is_some_and(|size| size != (width, height)) {
            return Err(Error::UnsupportedFeature(
                "row declaration disagrees with the configured canvas",
            ));
        }
        if !ENCODE_PIXEL_FORMATS.contains(&declaration.pixel_format) {
            return Err(Error::from(UnsupportedOperation::PixelFormat));
        }
        let output_is_gray = declaration.pixel_format == PixelFormat::GRAY8_SRGB
            || self.config.to_encoder().is_grayscale_output();
        if self
            .metadata
            .as_ref()
            .and_then(|m| m.icc_profile.as_deref())
            .is_some_and(|icc| !icc_profile_matches_output(icc, output_is_gray))
        {
            return Err(Error::from(UnsupportedOperation::MetadataRetention));
        }
        declaration
            .validate_exact_depth()
            .map_err(|_| Error::UnsupportedFeature("invalid exact-depth declaration"))?;
        self.limits
            .check_dimensions(width, height)
            .map_err(Error::from)?;
        let max_bytes = self
            .limits
            .max_memory_bytes
            .and_then(|bytes| usize::try_from(bytes).ok())
            .unwrap_or(usize::MAX);
        let estimated = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| {
                pixels.checked_mul(declaration.pixel_format.layout().bytes_per_pixel())
            })
            .ok_or(Error::InvalidDimensions { width, height })?;
        if estimated > max_bytes {
            return Err(Error::AllocationLimitExceeded {
                estimated,
                limit: max_bytes,
            });
        }
        Ok(max_bytes)
    }
}

// ============================================================================
// Encoder
// ============================================================================

/// Single-image mozjpeg encoder implementing [`zencodec::encode::Encoder`].
///
/// Supports one-shot encoding from a complete pixel view.
pub struct MozjpegEncoder {
    inner: crate::Encoder,
    pulse: Option<SharedPulse>,
    metadata: Option<Metadata>,
    limits: ResourceLimits,
}

impl MozjpegEncoder {
    /// Apply metadata, limits, and policy to the inner encoder.
    fn prepare_encoder(&self) -> crate::Encoder {
        let mut enc = self.inner.clone();

        // Apply resource limits
        let mut native_limits = crate::Limits::none();
        if let Some(max_px) = self.limits.max_pixels {
            native_limits = native_limits.max_pixel_count(max_px);
        }
        if let Some(max_mem) = self.limits.max_memory_bytes {
            native_limits = native_limits.max_alloc_bytes(max_mem as usize);
        }
        if let Some(max_w) = self.limits.max_width {
            native_limits = native_limits.max_width(max_w);
        }
        if let Some(max_h) = self.limits.max_height {
            native_limits = native_limits.max_height(max_h);
        }
        if native_limits.has_limits() {
            enc = enc.limits(native_limits);
        }

        if let Some(ref meta) = self.metadata {
            if let Some(ref icc) = meta.icc_profile {
                enc = enc.icc_profile(icc.to_vec());
            }
            if let Some(ref exif) = meta.exif {
                enc = enc.exif_data(exif.to_vec());
            }
            if let Some(ref xmp) = meta.xmp {
                enc = enc.xmp_data(xmp.to_vec());
            }
        }

        enc
    }

    /// Get a reference to the stop token for passing to encode methods.
    fn stop_ref(&self) -> &dyn enough::Stop {
        match self.pulse {
            Some(ref p) => p,
            None => &enough::Unstoppable,
        }
    }
}

/// Check whether an ICC profile's data color space (ICC header bytes `16..20`,
/// present when the standard `acsp` signature appears at bytes `36..40`) is
/// compatible with the JPEG output component count (1-component grayscale vs
/// 3-component RGB/YCbCr).
fn icc_profile_matches_output(icc: &[u8], output_is_gray: bool) -> bool {
    if icc.len() >= 40 && &icc[36..40] == b"acsp" {
        let data_cs = &icc[16..20];
        if output_is_gray {
            data_cs == b"GRAY"
        } else {
            data_cs == b"RGB " || data_cs == b"YCbr"
        }
    } else {
        true
    }
}

impl zencodec::encode::Encoder for MozjpegEncoder {
    type Error = Error;

    fn reject(op: UnsupportedOperation) -> Self::Error {
        Error::from(op)
    }

    fn encode(self, pixels: PixelView<'_>) -> Result<EncodeOutput, Error> {
        let enc = self.prepare_encoder();
        let width = pixels.width();
        let height = pixels.height();
        let format = pixels.format();

        if !ENCODE_PIXEL_FORMATS.contains(format) {
            return Err(Self::reject(UnsupportedOperation::PixelFormat));
        }

        let output_is_gray = *format == PixelFormat::GRAY8_SRGB || enc.is_grayscale_output();
        if self
            .metadata
            .as_ref()
            .and_then(|m| m.icc_profile.as_deref())
            .is_some_and(|icc| !icc_profile_matches_output(icc, output_is_gray))
        {
            return Err(Self::reject(UnsupportedOperation::MetadataRetention));
        }

        let is_4bpp = *format == PixelFormat::RGBA8_SRGB
            || *format == RGBA8_SRGB_OPAQUE
            || *format == PixelFormat::RGBX8_SRGB
            || *format == PixelFormat::BGRA8_SRGB
            || *format == BGRA8_SRGB_OPAQUE
            || *format == PixelFormat::BGRX8_SRGB;
        let is_bgra = *format == PixelFormat::BGRA8_SRGB
            || *format == BGRA8_SRGB_OPAQUE
            || *format == PixelFormat::BGRX8_SRGB;
        let stop = self.stop_ref();

        let jpeg_data = if is_4bpp {
            if let Some((data, stride)) = pixels.as_strided() {
                enc.encode_strided_4bpp_with_stop(data, stride, width, height, is_bgra, stop)?
            } else {
                enc.encode_rows_4bpp_with_stop(width, height, is_bgra, stop, |y| {
                    pixels.row(y as u32)
                })?
            }
        } else if *format == PixelFormat::RGB8_SRGB {
            if let Some(data) = pixels.as_contiguous_bytes() {
                enc.encode_rgb_with_stop(data, width, height, stop)?
            } else {
                enc.encode_rows_rgb_with_stop(width, height, stop, |y| pixels.row(y as u32))?
            }
        } else if *format == PixelFormat::GRAY8_SRGB {
            if let Some(data) = pixels.as_contiguous_bytes() {
                enc.encode_gray_with_stop(data, width, height, stop)?
            } else {
                enc.encode_rows_gray_with_stop(width, height, stop, |y| pixels.row(y as u32))?
            }
        } else {
            return Err(Self::reject(UnsupportedOperation::PixelFormat));
        };

        Ok(EncodeOutput::new(jpeg_data, ImageFormat::Jpeg))
    }

    fn encode_in_place(self, pixels: PixelViewMut<'_>) -> Result<EncodeOutput, Error> {
        self.encode(pixels.as_view())
    }
}

/// Accumulates strips for a one-shot JPEG encode at finish.
pub struct MozjpegRowEncoder(BufferedRowEncoder<MozjpegEncoder>);

impl RowEncoder for MozjpegRowEncoder {
    type Error = Error;

    fn reject(op: UnsupportedOperation) -> Self::Error {
        Error::from(op)
    }

    fn plan(&self) -> &EncodePlan {
        self.0.plan()
    }

    fn preferred_strip_height(&self) -> u32 {
        16
    }

    fn push_rows(&mut self, rows: PixelView<'_>) -> Result<(), Self::Error> {
        self.0.push_rows(rows).map_err(map_row_error)
    }

    fn finish_output(self) -> Result<OutputFinish<EncodeOutput>, Self::Error> {
        self.0.finish_output().map_err(map_row_error)
    }
}

fn map_row_error(error: BufferedRowError<Error>) -> Error {
    match error {
        BufferedRowError::Encoder(error) => error,
        BufferedRowError::Unsupported(operation) => Error::from(operation),
        BufferedRowError::BufferLimitExceeded { required, max } => Error::AllocationLimitExceeded {
            estimated: required,
            limit: max,
        },
        BufferedRowError::RowCountMismatch { expected, actual } => Error::ScanlineCountMismatch {
            expected,
            received: actual,
        },
        BufferedRowError::Buffer(_) => Error::AllocationFailed,
        BufferedRowError::WidthMismatch { .. } | BufferedRowError::FormatMismatch { .. } => {
            Error::UnsupportedFeature("row width or pixel format disagrees with the declaration")
        }
        BufferedRowError::ExactDepth(_) | BufferedRowError::ExactDepthContradiction { .. } => {
            Error::UnsupportedFeature("row does not satisfy the declared exact depth")
        }
        _ => Error::UnsupportedFeature("invalid row encode declaration"),
    }
}

// ============================================================================
// Error interop
// ============================================================================

impl From<UnsupportedOperation> for Error {
    fn from(op: UnsupportedOperation) -> Self {
        Error::UnsupportedFeature(match op {
            UnsupportedOperation::AnimationEncode => "JPEG does not support animation",
            UnsupportedOperation::RowLevelEncode => "row-level encoding not supported",
            UnsupportedOperation::PullEncode => "pull-based encoding not supported",
            UnsupportedOperation::PixelFormat => "unsupported pixel format",
            UnsupportedOperation::EncodePolicy => "unsupported encode policy",
            UnsupportedOperation::MetadataRetention => "unsupported metadata retention",
            UnsupportedOperation::GainMapEncode => "gain map encoding not supported",
            _ => "unsupported operation",
        })
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use zencodec::encode::{EncodeJob as _, Encoder as _, EncoderConfig as _};

    static RGB8: PixelFormat = PixelFormat::RGB8_SRGB;
    static RGBA8: PixelFormat = PixelFormat::RGBA8_SRGB;
    static RGBX8: PixelFormat = PixelFormat::RGBX8_SRGB;
    static GRAY8: PixelFormat = PixelFormat::GRAY8_SRGB;
    static BGRA8: PixelFormat = PixelFormat::BGRA8_SRGB;

    fn test_pixels_rgb(width: u32, height: u32) -> Vec<u8> {
        vec![128u8; (width * height * 3) as usize]
    }

    fn discard_metadata() -> MetadataPolicy {
        MetadataPolicy::Custom(zencodec::advanced::MetadataFields::DISCARD_ALL)
    }

    #[test]
    fn default_roundtrip() {
        let pixels = test_pixels_rgb(64, 64);
        let config = MozjpegEncoderConfig::new();
        let view = PixelView::new(&pixels, 64, 64, 64 * 3, &RGB8).unwrap();

        let output = config.job().encoder().unwrap().encode(view).unwrap();
        assert!(!output.data().is_empty());
        assert_eq!(output.format(), ImageFormat::Jpeg);
        assert_eq!(&output.data()[..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn quality_and_effort() {
        let config = MozjpegEncoderConfig::new()
            .with_fidelity(zencodec::encode::Fidelity::codec_quality(50.0))
            .with_generic_effort(0);

        assert_eq!(
            config.resolved_target_fidelity(),
            Some(zencodec::encode::Fidelity::codec_quality(50.0))
        );
        assert_eq!(config.generic_effort(), Some(0));
        assert_eq!(config.quality, 50);
        assert_eq!(config.effort, 0);
    }

    #[test]
    fn effort_clamping() {
        let config = MozjpegEncoderConfig::new().with_generic_effort(99);
        assert_eq!(config.effort, 3);

        let config = MozjpegEncoderConfig::new().with_generic_effort(-5);
        assert_eq!(config.effort, 0);
    }

    #[test]
    fn fidelity_targets_roundtrip() {
        use zencodec::encode::Fidelity;

        // JPEG is never lossless: a lossless request resolves to top quality and
        // is reported as lossy (not Lossless).
        let ll = MozjpegEncoderConfig::new().with_fidelity(Fidelity::Lossless);
        assert_eq!(
            ll.resolved_target_fidelity(),
            Some(Fidelity::codec_quality(100.0))
        );

        // Codec quality dial round-trips as itself.
        let cq = MozjpegEncoderConfig::new().with_fidelity(Fidelity::codec_quality(70.0));
        assert_eq!(
            cq.resolved_target_fidelity(),
            Some(Fidelity::codec_quality(70.0))
        );

        // SSIM2 + butteraugli map onto the quality dial, reported as codec_quality.
        let s2 = MozjpegEncoderConfig::new().with_fidelity(Fidelity::ssim2(90.0));
        assert_eq!(
            s2.resolved_target_fidelity(),
            Some(Fidelity::codec_quality(90.0))
        );
        let bt = MozjpegEncoderConfig::new().with_fidelity(Fidelity::butteraugli(2.0));
        assert_eq!(
            bt.resolved_target_fidelity(),
            Some(Fidelity::codec_quality(76.0))
        );
    }

    #[test]
    fn with_unfiltered_metadata() {
        let pixels = test_pixels_rgb(32, 32);
        let config = MozjpegEncoderConfig::new();
        let meta = Metadata::default().with_icc(vec![0u8; 100]);
        let view = PixelView::new(&pixels, 32, 32, 32 * 3, &RGB8).unwrap();

        let output = config
            .job()
            .with_unfiltered_metadata(meta)
            .encoder()
            .unwrap()
            .encode(view)
            .unwrap();
        assert!(!output.data().is_empty());
    }

    #[test]
    fn xmp_metadata_emits_app1() {
        let pixels = test_pixels_rgb(32, 32);
        let config = MozjpegEncoderConfig::new();
        let xmp = b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">packet</x:xmpmeta>";
        let meta = Metadata::default().with_xmp(xmp.to_vec());
        let slice = PixelView::new(&pixels, 32, 32, 32 * 3, &RGB8).unwrap();

        let output = config
            .job()
            .with_unfiltered_metadata(meta)
            .encoder()
            .unwrap()
            .encode(slice)
            .unwrap();

        // The XMP APP1 payload is namespace + packet, emitted verbatim.
        let mut expected = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
        expected.extend_from_slice(xmp);
        assert!(
            output
                .data()
                .windows(expected.len())
                .any(|w| w == expected.as_slice()),
            "XMP APP1 (namespace + packet) not found in output"
        );
    }

    #[test]
    fn grayscale_encode() {
        let pixels = vec![128u8; 32 * 32];
        let config = MozjpegEncoderConfig::new();
        let view = PixelView::new(&pixels, 32, 32, 32, &GRAY8).unwrap();

        let output = config.job().encoder().unwrap().encode(view).unwrap();
        assert!(!output.data().is_empty());
        assert_eq!(&output.data()[..2], &[0xFF, 0xD8]);
    }

    /// Component IDs from the frame header (SOF0/SOF1/SOF2).
    fn sof_component_ids(jpeg: &[u8]) -> Vec<u8> {
        let mut i = 2;
        while i + 4 <= jpeg.len() {
            assert_eq!(jpeg[i], 0xFF, "marker expected at {i}");
            let marker = jpeg[i + 1];
            let len = u16::from_be_bytes([jpeg[i + 2], jpeg[i + 3]]) as usize;
            if matches!(marker, 0xC0..=0xC2) {
                let n = jpeg[i + 9] as usize;
                return (0..n).map(|c| jpeg[i + 10 + 3 * c]).collect();
            }
            i += 2 + len;
        }
        panic!("no SOF marker");
    }

    #[test]
    fn gray_subsampling_with_rgb_input_encodes_grayscale() {
        // Issue #9 through the zencodec surface: every effort level.
        let pixels = test_pixels_rgb(16, 16);
        for effort in 0..=3 {
            let config = MozjpegEncoderConfig::new()
                .with_generic_effort(effort)
                .with_subsampling(Subsampling::Gray);
            let slice = PixelView::new(&pixels, 16, 16, 16 * 3, &RGB8).unwrap();
            let output = config.job().encoder().unwrap().encode(slice).unwrap();
            assert_eq!(sof_component_ids(output.data()), [1], "effort {effort}");
        }
    }

    #[test]
    fn rgb_color_space_encode() {
        let pixels = test_pixels_rgb(16, 16);
        let config = MozjpegEncoderConfig::new().with_color_space(JpegColorSpace::Rgb);
        let slice = PixelView::new(&pixels, 16, 16, 16 * 3, &RGB8).unwrap();
        let output = config.job().encoder().unwrap().encode(slice).unwrap();
        assert_eq!(sof_component_ids(output.data()), *b"RGB");
    }

    #[test]
    fn push_rows_encode() {
        let pixels = test_pixels_rgb(32, 32);
        let config = MozjpegEncoderConfig::new().with_generic_effort(0);

        let declaration = EncodeDeclaration::new(32, 32, RGB8.clone());
        let one_shot = config
            .clone()
            .job()
            .encode(PixelView::new(&pixels, 32, 32, 32 * 3, &RGB8).unwrap())
            .unwrap();
        let job = config.job().with_canvas_size(32, 32);
        let plan = job.plan_encode(&declaration).unwrap();
        let mut encoder = job.row_encoder(&declaration).unwrap();
        assert_eq!(encoder.plan(), &plan);

        for chunk_start in (0..32u32).step_by(16) {
            let rows = 16u32.min(32 - chunk_start);
            let start = chunk_start as usize * 32 * 3;
            let end = start + rows as usize * 32 * 3;
            let view = PixelView::new(&pixels[start..end], 32, rows, 32 * 3, &RGB8).unwrap();
            encoder.push_rows(view).unwrap();
        }

        let output = encoder.finish().unwrap();
        assert!(!output.data().is_empty());
        assert_eq!(output.data(), one_shot.data());
        assert_eq!(&output.data()[..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn capabilities() {
        let caps = MozjpegEncoderConfig::capabilities();
        assert!(caps.icc());
        assert!(caps.exif());
        assert!(caps.lossy());
        assert!(!caps.lossless());
        assert!(!caps.animation());
        assert!(caps.native_gray());
        assert!(caps.push_rows());
    }

    #[test]
    fn animation_returns_unsupported() {
        let config = MozjpegEncoderConfig::new();
        let result = config.job().animation_frame_encoder();
        assert!(result.is_err());
    }

    #[test]
    fn max_pixels_limit_enforced() {
        // 64x64 = 4096 pixels; limit set to 100 → must reject.
        let pixels = test_pixels_rgb(64, 64);
        let config = MozjpegEncoderConfig::new();
        let view = PixelView::new(&pixels, 64, 64, 64 * 3, &RGB8).unwrap();

        let limits = ResourceLimits::none().with_max_pixels(100);
        let result = config
            .job()
            .with_limits(limits)
            .encoder()
            .unwrap()
            .encode(view);

        let err = result.expect_err("encode should fail when pixel limit exceeded");
        assert!(
            matches!(err, Error::PixelCountExceeded { .. }),
            "expected PixelCountExceeded, got: {err:?}"
        );
    }

    #[test]
    fn pulse_cancels_encode() {
        use enough::{Stop, StopReason};
        use zencodec::how_far::StopOnly;

        struct AlreadyCancelled;
        impl Stop for AlreadyCancelled {
            fn check(&self) -> Result<(), StopReason> {
                Err(StopReason::Cancelled)
            }
            fn may_stop(&self) -> bool {
                true
            }
        }

        let pixels = test_pixels_rgb(64, 64);
        let config = MozjpegEncoderConfig::new();
        let view = PixelView::new(&pixels, 64, 64, 64 * 3, &RGB8).unwrap();

        let pulse = SharedPulse::new(StopOnly::new(AlreadyCancelled));
        let result = config
            .job()
            .with_pulse(pulse)
            .encoder()
            .unwrap()
            .encode(view);

        let err = result.expect_err("encode should fail when pulse reports cancelled");
        assert!(
            matches!(err, Error::Cancelled),
            "expected Error::Cancelled, got: {err:?}"
        );
    }

    #[test]
    fn strip_metadata_with_retention_policy() {
        let pixels = test_pixels_rgb(32, 32);
        let config = MozjpegEncoderConfig::new();
        let meta = Metadata::default()
            .with_icc(vec![0u8; 100])
            .with_exif(vec![0u8; 50]);

        let view = PixelView::new(&pixels, 32, 32, 32 * 3, &RGB8).unwrap();

        let output_stripped = config
            .clone()
            .job()
            .try_with_metadata_policy(meta.clone(), discard_metadata())
            .unwrap()
            .encoder()
            .unwrap()
            .encode(view)
            .unwrap();

        let view2 = PixelView::new(&pixels, 32, 32, 32 * 3, &RGB8).unwrap();

        let output_with_meta = config
            .job()
            .with_unfiltered_metadata(meta)
            .encoder()
            .unwrap()
            .encode(view2)
            .unwrap();

        // The version with metadata should be larger
        assert!(output_with_meta.data().len() > output_stripped.data().len());
    }

    #[test]
    fn try_set_policy_rejects_unsupported_fields() {
        let mut job = MozjpegEncoderConfig::new().job();
        job.try_set_policy(EncodePolicy::none()).unwrap();

        let err = job
            .try_set_policy(EncodePolicy::none().with_strict(true))
            .unwrap_err();
        assert_eq!(err, UnsupportedOperation::EncodePolicy);

        let err = job
            .try_set_policy(EncodePolicy::none().with_color(zencodec::ColorEmitPolicy::Compact))
            .unwrap_err();
        assert_eq!(err, UnsupportedOperation::EncodePolicy);
    }

    #[test]
    fn try_set_metadata_policy_strips_and_rejects_unrepresentable() {
        let pixels = test_pixels_rgb(32, 32);
        let config = MozjpegEncoderConfig::new();

        // DISCARD_ALL accepts even records carrying CICP/HDR because filtering drops them.
        let meta_with_cicp = Metadata::default()
            .with_icc(vec![1u8; 64])
            .with_cicp(zencodec::Cicp::SRGB);
        let discard_all = discard_metadata();
        let stripped = config
            .clone()
            .job()
            .try_with_metadata_policy(meta_with_cicp.clone(), discard_all)
            .unwrap()
            .encoder()
            .unwrap()
            .encode(PixelView::new(&pixels, 32, 32, 32 * 3, &RGB8).unwrap())
            .unwrap();

        // PreserveExact refuses CICP because JPEG has no native CICP carrier.
        let err = config
            .clone()
            .job()
            .try_with_metadata_policy(meta_with_cicp, MetadataPolicy::PreserveExact)
            .err()
            .expect("CICP must be rejected under PreserveExact");
        assert!(err.to_string().contains("metadata_retention"));

        // Preserving a non-empty ICC profile embeds it.
        let meta_icc = Metadata::default().with_icc(vec![1u8; 100]);
        let with_icc = config
            .job()
            .try_with_metadata_policy(meta_icc, MetadataPolicy::PreserveExact)
            .unwrap()
            .encoder()
            .unwrap()
            .encode(PixelView::new(&pixels, 32, 32, 32 * 3, &RGB8).unwrap())
            .unwrap();
        assert!(with_icc.data().len() > stripped.data().len());
    }

    #[test]
    fn dyn_encode_job_roundtrip() {
        use zencodec::encode::DynEncoderConfig as _;

        let pixels = test_pixels_rgb(32, 32);
        let config = MozjpegEncoderConfig::new().with_generic_effort(0);
        let mut job = config.dyn_job();
        job.set_pulse(SharedPulse::default());
        job.set_unfiltered_metadata(Metadata::default().with_icc(vec![1u8; 64]));
        job.try_set_policy(EncodePolicy::none()).unwrap();
        let enc = job.into_encoder().unwrap();
        let output = enc
            .encode(PixelView::new(&pixels, 32, 32, 32 * 3, &RGB8).unwrap())
            .unwrap();
        assert_eq!(output.format(), ImageFormat::Jpeg);
        assert_eq!(&output.data()[..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn rgba8_encode() {
        // RGBA8 pixel data: R=255, G=128, B=0, A=200
        let mut rgba = vec![0u8; 64 * 64 * 4];
        for i in 0..64 * 64 {
            rgba[i * 4] = 255; // R
            rgba[i * 4 + 1] = 128; // G
            rgba[i * 4 + 2] = 0; // B
            rgba[i * 4 + 3] = 200; // A (should be ignored)
        }
        let config = MozjpegEncoderConfig::new();
        let view = PixelView::new(&rgba, 64, 64, 64 * 4, &RGBA8).unwrap();

        let output = config.job().encoder().unwrap().encode(view).unwrap();
        assert!(!output.data().is_empty());
        assert_eq!(&output.data()[..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn rgba8_matches_rgb_encode() {
        // Encode the same pixel colors via RGBA8 and RGB8 — output should match.
        let (r, g, b) = (200u8, 100, 50);
        let w: u32 = 32;
        let h: u32 = 32;
        let n = (w * h) as usize;

        let mut rgb = vec![0u8; n * 3];
        let mut rgba = vec![0u8; n * 4];
        for i in 0..n {
            rgb[i * 3] = r;
            rgb[i * 3 + 1] = g;
            rgb[i * 3 + 2] = b;
            rgba[i * 4] = r;
            rgba[i * 4 + 1] = g;
            rgba[i * 4 + 2] = b;
            rgba[i * 4 + 3] = 128; // alpha ignored
        }

        let config = MozjpegEncoderConfig::new().with_generic_effort(0);
        let rgb_view = PixelView::new(&rgb, w, h, w as usize * 3, &RGB8).unwrap();
        let rgb_output = config
            .clone()
            .job()
            .encoder()
            .unwrap()
            .encode(rgb_view)
            .unwrap();

        let rgba_view = PixelView::new(&rgba, w, h, w as usize * 4, &RGBA8).unwrap();
        let rgba_output = config.job().encoder().unwrap().encode(rgba_view).unwrap();

        assert_eq!(
            rgb_output.data().len(),
            rgba_output.data().len(),
            "RGBA and RGB encodes should produce identical output for the same pixel colors"
        );
        assert_eq!(rgb_output.data(), rgba_output.data());
    }

    #[test]
    fn encode_in_place_contiguous_and_strided_rgba8_match_rgb8() {
        let w: u32 = 32;
        let h: u32 = 32;
        let stride_bytes = (w as usize + 5) * 4;

        let mut rgb = vec![0u8; (w * h * 3) as usize];
        let mut rgba_tight = vec![0u8; (w * h * 4) as usize];
        // Tight-last-row strided buffer (matches PixelViewMut minimum length)
        let mut rgba_strided = vec![0xAAu8; stride_bytes * (h as usize - 1) + (w as usize) * 4];

        for y in 0..h as usize {
            for x in 0..w as usize {
                let r = ((x * 7 + y * 3) & 0xFF) as u8;
                let g = ((x * 3 + y * 5) & 0xFF) as u8;
                let b = ((x * 11 + y) & 0xFF) as u8;
                let i = y * w as usize + x;
                rgb[i * 3] = r;
                rgb[i * 3 + 1] = g;
                rgb[i * 3 + 2] = b;
                rgba_tight[i * 4] = r;
                rgba_tight[i * 4 + 1] = g;
                rgba_tight[i * 4 + 2] = b;
                rgba_tight[i * 4 + 3] = 0x7F;
                let s = y * stride_bytes + x * 4;
                rgba_strided[s] = r;
                rgba_strided[s + 1] = g;
                rgba_strided[s + 2] = b;
                rgba_strided[s + 3] = 0x33;
            }
        }

        let config = MozjpegEncoderConfig::new().with_generic_effort(0);
        let rgb_out = config
            .clone()
            .job()
            .encoder()
            .unwrap()
            .encode(PixelView::new(&rgb, w, h, w as usize * 3, &RGB8).unwrap())
            .unwrap();

        let tight_view = PixelViewMut::new(&mut rgba_tight, w, h, w as usize * 4, &RGBA8).unwrap();
        let tight_out = config
            .clone()
            .job()
            .encoder()
            .unwrap()
            .encode_in_place(tight_view)
            .unwrap();

        let strided_view =
            PixelViewMut::new(&mut rgba_strided, w, h, stride_bytes, &RGBA8).unwrap();
        let strided_out = config
            .job()
            .encoder()
            .unwrap()
            .encode_in_place(strided_view)
            .unwrap();

        assert_eq!(tight_out.data(), rgb_out.data());
        assert_eq!(strided_out.data(), rgb_out.data());
    }

    #[test]
    fn banded_rgba_and_rgbx_match_contiguous_encoding() {
        use zenpixels::{BandSizing, PixelBuf};

        let (width, height) = (13, 19);
        let pixels = (0..width * height * 4)
            .map(|index| (index * 37) as u8)
            .collect::<Vec<_>>();
        let stride = width as usize * 4;
        let config = MozjpegEncoderConfig::new();
        for format in [RGBA8.clone(), RGBX8.clone()] {
            let contiguous = PixelView::new(&pixels, width, height, stride, &format).unwrap();
            let mut banded =
                PixelBuf::new_banded(width, height, format.clone(), BandSizing::RowsPerBand(5))
                    .unwrap();
            for (y, row) in pixels.chunks_exact(stride).enumerate() {
                banded.row_mut(y as u32).copy_from_slice(row);
            }
            assert!(banded.as_view().as_strided().is_none());

            let encode = |view| {
                config
                    .clone()
                    .job()
                    .encoder()
                    .unwrap()
                    .encode(view)
                    .unwrap()
            };
            assert_eq!(encode(banded.as_view()).data(), encode(contiguous).data());
        }
    }

    #[test]
    fn rgba8_push_rows() {
        let mut rgba = vec![0u8; 32 * 32 * 4];
        for i in 0..32 * 32 {
            rgba[i * 4] = 192; // R
            rgba[i * 4 + 1] = 128; // G
            rgba[i * 4 + 2] = 64; // B
            rgba[i * 4 + 3] = 255; // A
        }
        let config = MozjpegEncoderConfig::new().with_generic_effort(0);
        let declaration = EncodeDeclaration::new(32, 32, RGBA8.clone());
        let job = config.job().with_canvas_size(32, 32);
        let plan = job.plan_encode(&declaration).unwrap();
        let mut encoder = job.row_encoder(&declaration).unwrap();
        assert_eq!(encoder.plan(), &plan);

        for chunk_start in (0..32u32).step_by(16) {
            let rows = 16u32.min(32 - chunk_start);
            let start = chunk_start as usize * 32 * 4;
            let end = start + rows as usize * 32 * 4;
            let view = PixelView::new(&rgba[start..end], 32, rows, 32 * 4, &RGBA8).unwrap();
            encoder.push_rows(view).unwrap();
        }

        let output = encoder.finish().unwrap();
        assert!(!output.data().is_empty());
        assert_eq!(&output.data()[..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn supported_pixel_formats_include_rgba() {
        let formats = MozjpegEncoderConfig::supported_pixel_formats();
        assert!(
            formats.contains(&PixelFormat::RGBA8_SRGB),
            "RGBA8_SRGB must be in supported pixel formats"
        );
    }

    #[test]
    fn supported_pixel_formats_include_rgbx() {
        let formats = MozjpegEncoderConfig::supported_pixel_formats();
        assert!(
            formats.contains(&PixelFormat::RGBX8_SRGB),
            "RGBX8_SRGB must be in supported pixel formats"
        );
    }

    #[test]
    fn rgbx8_encode() {
        // RGBX8 pixel data: R=255, G=128, B=0, X=any (padding).
        let mut rgbx = vec![0u8; 16 * 16 * 4];
        for i in 0..16 * 16 {
            rgbx[i * 4] = 255; // R
            rgbx[i * 4 + 1] = 128; // G
            rgbx[i * 4 + 2] = 0; // B
            rgbx[i * 4 + 3] = 0x13; // padding — deliberately non-opaque
        }
        let config = MozjpegEncoderConfig::new();
        let view = PixelView::new(&rgbx, 16, 16, 16 * 4, &RGBX8).unwrap();

        let output = config.job().encoder().unwrap().encode(view).unwrap();
        assert!(!output.data().is_empty());
        // JPEG SOI marker.
        assert_eq!(&output.data()[..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn rgbx8_matches_rgba8_and_rgb8() {
        // RGBX and RGBA should produce byte-identical output because mozjpeg
        // ignores the 4th byte for both. RGB (3-byte) should match as well
        // when the three colour bytes are identical.
        let (r, g, b) = (200u8, 100, 50);
        let w: u32 = 32;
        let h: u32 = 32;
        let n = (w * h) as usize;

        let mut rgb = vec![0u8; n * 3];
        let mut rgba = vec![0u8; n * 4];
        let mut rgbx = vec![0u8; n * 4];
        for i in 0..n {
            rgb[i * 3] = r;
            rgb[i * 3 + 1] = g;
            rgb[i * 3 + 2] = b;
            rgba[i * 4] = r;
            rgba[i * 4 + 1] = g;
            rgba[i * 4 + 2] = b;
            rgba[i * 4 + 3] = 128;
            rgbx[i * 4] = r;
            rgbx[i * 4 + 1] = g;
            rgbx[i * 4 + 2] = b;
            rgbx[i * 4 + 3] = 0x55;
        }

        let config = MozjpegEncoderConfig::new().with_generic_effort(0);
        let rgb_view = PixelView::new(&rgb, w, h, w as usize * 3, &RGB8).unwrap();
        let rgba_view = PixelView::new(&rgba, w, h, w as usize * 4, &RGBA8).unwrap();
        let rgbx_view = PixelView::new(&rgbx, w, h, w as usize * 4, &RGBX8).unwrap();

        let rgb_out = config
            .clone()
            .job()
            .encoder()
            .unwrap()
            .encode(rgb_view)
            .unwrap();
        let rgba_out = config
            .clone()
            .job()
            .encoder()
            .unwrap()
            .encode(rgba_view)
            .unwrap();
        let rgbx_out = config.job().encoder().unwrap().encode(rgbx_view).unwrap();

        assert_eq!(
            rgbx_out.data(),
            rgba_out.data(),
            "RGBX must match RGBA (padding byte ignored)"
        );
        assert_eq!(
            rgbx_out.data(),
            rgb_out.data(),
            "RGBX must match RGB when colour bytes are identical"
        );
    }

    #[test]
    fn rgbx8_push_rows() {
        let mut rgbx = vec![0u8; 32 * 32 * 4];
        for i in 0..32 * 32 {
            rgbx[i * 4] = 192;
            rgbx[i * 4 + 1] = 128;
            rgbx[i * 4 + 2] = 64;
            rgbx[i * 4 + 3] = 0x42; // padding
        }
        let config = MozjpegEncoderConfig::new().with_generic_effort(0);
        let declaration = EncodeDeclaration::new(32, 32, RGBX8.clone());
        let job = config.job().with_canvas_size(32, 32);
        let plan = job.plan_encode(&declaration).unwrap();
        let mut encoder = job.row_encoder(&declaration).unwrap();
        assert_eq!(encoder.plan(), &plan);

        for chunk_start in (0..32u32).step_by(16) {
            let rows = 16u32.min(32 - chunk_start);
            let start = chunk_start as usize * 32 * 4;
            let end = start + rows as usize * 32 * 4;
            let view = PixelView::new(&rgbx[start..end], 32, rows, 32 * 4, &RGBX8).unwrap();
            encoder.push_rows(view).unwrap();
        }

        let output = encoder.finish().unwrap();
        assert!(!output.data().is_empty());
        assert_eq!(&output.data()[..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn bgra8_and_bgrx8_match_rgb8_byte_for_byte_contiguous_and_strided() {
        let (w, h) = (37u32, 29u32);
        let stride_bytes = (w as usize + 5) * 4;
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        let mut bgra_tight = Vec::with_capacity((w * h * 4) as usize);
        let mut bgrx_strided = vec![0xDEu8; stride_bytes * h as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let r = ((x * 7 + y * 3) & 0xFF) as u8;
                let g = ((x * 5 + y * 11) & 0xFF) as u8;
                let b = ((x * 13 + y * 17) & 0xFF) as u8;
                let a = ((x ^ y) & 0xFF) as u8;
                rgb.extend_from_slice(&[r, g, b]);
                bgra_tight.extend_from_slice(&[b, g, r, a]);
                let off = y * stride_bytes + x * 4;
                bgrx_strided[off..off + 4].copy_from_slice(&[b, g, r, a ^ 0x5A]);
            }
        }

        let bgrx_fmt = PixelFormat::BGRX8_SRGB;
        for (cs, sub) in [
            (JpegColorSpace::YCbCr, Subsampling::S420),
            (JpegColorSpace::Rgb, Subsampling::S444),
            (JpegColorSpace::YCbCr, Subsampling::Gray),
        ] {
            let make_cfg = || {
                MozjpegEncoderConfig::new()
                    .with_color_space(cs)
                    .with_subsampling(sub)
            };
            let rgb_view = PixelView::new(&rgb, w, h, w as usize * 3, &RGB8).unwrap();
            let bgra_view = PixelView::new(&bgra_tight, w, h, w as usize * 4, &BGRA8).unwrap();
            let bgrx_view = PixelView::new(&bgrx_strided, w, h, stride_bytes, &bgrx_fmt).unwrap();

            let out_rgb = make_cfg()
                .job()
                .encoder()
                .unwrap()
                .encode(rgb_view)
                .unwrap();
            let out_bgra = make_cfg()
                .job()
                .encoder()
                .unwrap()
                .encode(bgra_view)
                .unwrap();
            let out_bgrx = make_cfg()
                .job()
                .encoder()
                .unwrap()
                .encode(bgrx_view)
                .unwrap();

            assert_eq!(
                out_bgra.data(),
                out_rgb.data(),
                "BGRA8 mismatch for ({cs:?}, {sub:?})"
            );
            assert_eq!(
                out_bgrx.data(),
                out_rgb.data(),
                "BGRX8 strided mismatch for ({cs:?}, {sub:?})"
            );
        }
    }

    #[test]
    fn all_supported_layouts_strided_dirty_padding_and_odd_widths_match_tight() {
        for &(w, h) in &[(1u32, 1u32), (3, 2), (7, 5), (15, 3), (17, 9)] {
            let wu = w as usize;
            let hu = h as usize;
            let stride1 = wu + 5;
            let stride3 = wu * 3 + 7;
            let stride4 = (wu + 3) * 4 + 3;

            let mut rgb_tight = Vec::with_capacity(wu * hu * 3);
            let mut gray_tight = Vec::with_capacity(wu * hu);
            let mut rgb_strided = vec![0xA1u8; stride3 * hu];
            let mut gray_strided = vec![0xB2u8; stride1 * hu];
            let mut rgba_strided = vec![0xC3u8; stride4 * hu];
            let mut rgbx_strided = vec![0xD4u8; stride4 * hu];
            let mut bgra_strided = vec![0xE5u8; stride4 * hu];
            let mut bgrx_strided = vec![0xF6u8; stride4 * hu];

            for y in 0..hu {
                for x in 0..wu {
                    let r = ((x * 29 + y * 13 + 7) & 0xFF) as u8;
                    let g = ((x * 11 + y * 37 + 19) & 0xFF) as u8;
                    let b = ((x * 43 + y * 17 + 3) & 0xFF) as u8;
                    let dirty_a = ((x ^ y).wrapping_mul(53) & 0xFE) as u8;

                    rgb_tight.extend_from_slice(&[r, g, b]);
                    gray_tight.push(r);

                    let o3 = y * stride3 + x * 3;
                    rgb_strided[o3..o3 + 3].copy_from_slice(&[r, g, b]);
                    gray_strided[y * stride1 + x] = r;

                    let o4 = y * stride4 + x * 4;
                    rgba_strided[o4..o4 + 4].copy_from_slice(&[r, g, b, dirty_a]);
                    rgbx_strided[o4..o4 + 4].copy_from_slice(&[r, g, b, dirty_a ^ 0x33]);
                    bgra_strided[o4..o4 + 4].copy_from_slice(&[b, g, r, dirty_a ^ 0x55]);
                    bgrx_strided[o4..o4 + 4].copy_from_slice(&[b, g, r, dirty_a ^ 0xAA]);
                }
            }

            // Gray8 strided vs tight
            let gray_tight_out = MozjpegEncoderConfig::new()
                .job()
                .encoder()
                .unwrap()
                .encode(PixelView::new(&gray_tight, w, h, wu, &GRAY8).unwrap())
                .unwrap();
            let gray_strided_out = MozjpegEncoderConfig::new()
                .job()
                .encoder()
                .unwrap()
                .encode(PixelView::new(&gray_strided, w, h, stride1, &GRAY8).unwrap())
                .unwrap();
            assert_eq!(
                gray_strided_out.data(),
                gray_tight_out.data(),
                "strided GRAY8 mismatch for {w}x{h}"
            );

            let rgbx_fmt = PixelFormat::RGBX8_SRGB;
            let bgrx_fmt = PixelFormat::BGRX8_SRGB;
            for (cs, sub) in [
                (JpegColorSpace::YCbCr, Subsampling::S420),
                (JpegColorSpace::Rgb, Subsampling::S444),
                (JpegColorSpace::YCbCr, Subsampling::Gray),
            ] {
                let encode = |buf: &[u8], stride: usize, fmt: &PixelFormat| {
                    let view = PixelView::new(buf, w, h, stride, fmt).unwrap();
                    MozjpegEncoderConfig::new()
                        .with_color_space(cs)
                        .with_subsampling(sub)
                        .job()
                        .encoder()
                        .unwrap()
                        .encode(view)
                        .unwrap()
                        .into_vec()
                };

                let ref_rgb = encode(&rgb_tight, wu * 3, &RGB8);
                assert_eq!(
                    encode(&rgb_strided, stride3, &RGB8),
                    ref_rgb,
                    "strided RGB8 mismatch ({w}x{h}, {cs:?}, {sub:?})"
                );
                assert_eq!(
                    encode(&rgba_strided, stride4, &RGBA8),
                    ref_rgb,
                    "strided RGBA8 mismatch ({w}x{h}, {cs:?}, {sub:?})"
                );
                assert_eq!(
                    encode(&rgbx_strided, stride4, &rgbx_fmt),
                    ref_rgb,
                    "strided RGBX8 mismatch ({w}x{h}, {cs:?}, {sub:?})"
                );
                assert_eq!(
                    encode(&bgra_strided, stride4, &BGRA8),
                    ref_rgb,
                    "strided BGRA8 mismatch ({w}x{h}, {cs:?}, {sub:?})"
                );
                assert_eq!(
                    encode(&bgrx_strided, stride4, &bgrx_fmt),
                    ref_rgb,
                    "strided BGRX8 mismatch ({w}x{h}, {cs:?}, {sub:?})"
                );
            }
        }
    }

    #[test]
    fn unsupported_pixel_format_rejected() {
        let rgb16 = PixelFormat::RGB16_SRGB;
        let pixels = vec![0u8; 16 * 16 * 6];
        let view = PixelView::new(&pixels, 16, 16, 16 * 6, &rgb16).unwrap();
        let err = MozjpegEncoderConfig::new()
            .job()
            .encoder()
            .unwrap()
            .encode(view)
            .expect_err("RGB16_SRGB must be rejected");
        assert!(matches!(err, Error::UnsupportedFeature(_)));
    }

    #[test]
    fn estimate_encode_resources_returns_bounds() {
        use zencodec::estimate::{ComputeEnvironment, ImageCharacteristics};

        let config = MozjpegEncoderConfig::new();
        let chars = ImageCharacteristics::new(1024, 768, PixelFormat::RGB8_SRGB);
        let est = config.estimate_encode_resources(&chars, &ComputeEnvironment::conservative());
        assert!(est.peak_memory_bytes_est().unwrap() >= chars.uncompressed_frame_bytes());
        assert!(est.peak_memory_bytes_max().unwrap() >= est.peak_memory_bytes_est().unwrap());
    }

    #[test]
    fn short_rgb_writer_buffer_returns_error_not_panic() {
        let enc = crate::Encoder::new(crate::Preset::BaselineFastest)
            .color_space(crate::JpegColorSpace::Rgb)
            .subsampling(crate::Subsampling::S444);
        let mut out = Vec::new();
        let short_rgb = vec![0u8; 16 * 15 * 3];
        let err = enc
            .encode_rgb_to_writer(&short_rgb, 16, 16, &mut out)
            .expect_err("short RGB buffer must return Err");
        assert!(matches!(
            err,
            Error::BufferSizeMismatch {
                expected: 768,
                actual: 720
            }
        ));

        let short_rgba = vec![0u8; 16 * 15 * 4];
        let err = enc
            .encode_rgba_to_writer(&short_rgba, 16, 16, &mut out)
            .expect_err("short RGBA buffer must return Err");
        assert!(matches!(
            err,
            Error::BufferSizeMismatch {
                expected: 1024,
                actual: 960
            }
        ));
    }

    #[test]
    fn icc_profile_class_mismatch_rejected_for_gray_and_color() {
        fn make_icc_header(color_space: &[u8; 4]) -> Vec<u8> {
            let mut icc = vec![0u8; 128];
            icc[0..4].copy_from_slice(&128u32.to_be_bytes());
            icc[16..20].copy_from_slice(color_space);
            icc[36..40].copy_from_slice(b"acsp");
            icc
        }
        let rgb_icc = make_icc_header(b"RGB ");
        let gray_icc = make_icc_header(b"GRAY");
        let bgra = vec![10u8; 8 * 8 * 4];
        let gray = vec![10u8; 8 * 8];

        // Subsampling::Gray + RGB ICC under PreserveExact must be rejected.
        let meta_rgb = Metadata::default().with_icc(rgb_icc.clone());
        assert!(
            MozjpegEncoderConfig::new()
                .with_subsampling(crate::Subsampling::Gray)
                .job()
                .try_with_metadata_policy(meta_rgb.clone(), MetadataPolicy::PreserveExact)
                .is_err()
        );

        let gray_fmt = PixelFormat::GRAY8_SRGB;
        let bgra_fmt = PixelFormat::BGRA8_SRGB;

        // GRAY8 input + RGB ICC under PreserveExact must be rejected at encode time.
        let job = MozjpegEncoderConfig::new()
            .job()
            .try_with_metadata_policy(meta_rgb, MetadataPolicy::PreserveExact)
            .unwrap();
        let gray_view = PixelView::new(&gray, 8, 8, 8, &gray_fmt).unwrap();
        assert!(job.encoder().unwrap().encode(gray_view).is_err());

        // Subsampling::Gray + GRAY ICC succeeds.
        let meta_gray = Metadata::default().with_icc(gray_icc.clone());
        let bgra_view = PixelView::new(&bgra, 8, 8, 32, &bgra_fmt).unwrap();
        assert!(
            MozjpegEncoderConfig::new()
                .with_subsampling(crate::Subsampling::Gray)
                .job()
                .try_with_metadata_policy(meta_gray.clone(), MetadataPolicy::PreserveExact)
                .unwrap()
                .encoder()
                .unwrap()
                .encode(bgra_view)
                .is_ok()
        );

        // Conversely, 3-component color output + GRAY ICC must be rejected.
        let bgra_view = PixelView::new(&bgra, 8, 8, 32, &bgra_fmt).unwrap();
        let job = MozjpegEncoderConfig::new()
            .job()
            .try_with_metadata_policy(meta_gray, MetadataPolicy::PreserveExact)
            .unwrap();
        assert!(job.encoder().unwrap().encode(bgra_view).is_err());

        // Real ICC `YCbr` signature is accepted for 3-component color and rejected for gray;
        // invalid `YCbC` / `CMYK` signatures are rejected for both.
        let ycbr_icc = make_icc_header(b"YCbr");
        let meta_ycbr = Metadata::default().with_icc(ycbr_icc);
        let bgra_view = PixelView::new(&bgra, 8, 8, 32, &bgra_fmt).unwrap();
        assert!(
            MozjpegEncoderConfig::new()
                .job()
                .try_with_metadata_policy(meta_ycbr.clone(), MetadataPolicy::PreserveExact)
                .unwrap()
                .encoder()
                .unwrap()
                .encode(bgra_view)
                .is_ok()
        );
        assert!(
            MozjpegEncoderConfig::new()
                .with_subsampling(crate::Subsampling::Gray)
                .job()
                .try_with_metadata_policy(meta_ycbr, MetadataPolicy::PreserveExact)
                .is_err()
        );
        for bad_sig in [b"YCbC", b"CMYK"] {
            let meta_bad = Metadata::default().with_icc(make_icc_header(bad_sig));
            let bgra_view = PixelView::new(&bgra, 8, 8, 32, &bgra_fmt).unwrap();
            let job = MozjpegEncoderConfig::new()
                .job()
                .try_with_metadata_policy(meta_bad, MetadataPolicy::PreserveExact)
                .unwrap();
            assert!(job.encoder().unwrap().encode(bgra_view).is_err());
        }
    }

    #[test]
    fn grayscale_memory_limit_accounts_for_live_gray_plane_consistently() {
        let (w, h) = (64u32, 64u32);
        let rgb = vec![100u8; (w * h * 3) as usize];
        let bgra = vec![100u8; (w * h * 4) as usize];
        let gray = vec![100u8; (w * h) as usize];
        let mut banded_rgb = zenpixels::PixelBuf::new_banded(
            w,
            h,
            PixelFormat::RGB8_SRGB,
            zenpixels::BandSizing::RowsPerBand(7),
        )
        .unwrap();
        let mut banded_bgra = zenpixels::PixelBuf::new_banded(
            w,
            h,
            PixelFormat::BGRA8_SRGB,
            zenpixels::BandSizing::RowsPerBand(7),
        )
        .unwrap();
        let mut banded_gray = zenpixels::PixelBuf::new_banded(
            w,
            h,
            PixelFormat::GRAY8_SRGB,
            zenpixels::BandSizing::RowsPerBand(7),
        )
        .unwrap();
        for y in 0..h {
            banded_rgb.row_mut(y).fill(100);
            banded_bgra.row_mut(y).fill(100);
            banded_gray.row_mut(y).fill(100);
        }

        // At 64x64 quality 85 effort 0, two simultaneous 4,096-byte planes need
        // >= 8,192 bytes; a 6,144-byte cap must reject every path that holds a
        // live staging plane alongside the MCU buffer.
        let cfg = MozjpegEncoderConfig::new()
            .with_codec_quality(85.0)
            .with_generic_effort(0)
            .with_subsampling(crate::Subsampling::Gray);
        let tight_cap = ResourceLimits::none().with_max_memory(6_144);
        let rgb_fmt = PixelFormat::RGB8_SRGB;
        let bgra_fmt = PixelFormat::BGRA8_SRGB;
        let gray_fmt = PixelFormat::GRAY8_SRGB;

        for (label, view) in [
            (
                "tight RGB8",
                PixelView::new(&rgb, w, h, (w * 3) as usize, &rgb_fmt).unwrap(),
            ),
            ("banded RGB8", banded_rgb.as_view()),
            (
                "tight BGRA8",
                PixelView::new(&bgra, w, h, (w * 4) as usize, &bgra_fmt).unwrap(),
            ),
            ("banded BGRA8", banded_bgra.as_view()),
            ("banded GRAY8", banded_gray.as_view()),
        ] {
            let err = cfg
                .clone()
                .job()
                .with_limits(tight_cap)
                .encoder()
                .unwrap()
                .encode(view)
                .expect_err("6,144-byte cap must reject grayscale staging working set");
            assert!(
                matches!(err, Error::AllocationLimitExceeded { .. }),
                "{label}: expected AllocationLimitExceeded, got {err:?}"
            );
        }
        // Tight and banded RGB8 must use the same memory estimate under Subsampling::Gray.
        let ok_cap = ResourceLimits::none().with_max_memory(11_000);
        assert!(
            cfg.clone()
                .job()
                .with_limits(ok_cap)
                .encoder()
                .unwrap()
                .encode(PixelView::new(&rgb, w, h, (w * 3) as usize, &rgb_fmt).unwrap())
                .is_ok()
        );
        assert!(
            cfg.clone()
                .job()
                .with_limits(ok_cap)
                .encoder()
                .unwrap()
                .encode(banded_rgb.as_view())
                .is_ok()
        );
        // Contiguous GRAY8 does not allocate a staging copy and fits under 6,144.
        assert!(
            cfg.job()
                .with_limits(tight_cap)
                .encoder()
                .unwrap()
                .encode(PixelView::new(&gray, w, h, w as usize, &gray_fmt).unwrap())
                .is_ok()
        );

        // Native encode_rgb / encode_rgb_with_stop: 10,240 admits unsmoothed
        // grayscale RGB8, and rejects both optimized and MozjpegExact smoothed
        // encodes (which allocate live smoothing buffers).
        let base_native = crate::Encoder::new(crate::Preset::BaselineFastest)
            .quality(85)
            .subsampling(crate::Subsampling::Gray)
            .trellis(crate::TrellisConfig::disabled())
            .limits(crate::Limits::none().max_alloc_bytes(10_240));
        assert!(base_native.encode_rgb(&rgb, w, h).is_ok());
        assert!(
            base_native
                .encode_rgb_with_stop(&rgb, w, h, &enough::Unstoppable)
                .is_ok()
        );

        let opt_smoothed = base_native.clone().smoothing(50);
        assert!(matches!(
            opt_smoothed.encode_rgb(&rgb, w, h),
            Err(Error::AllocationLimitExceeded { .. })
        ));
        assert!(matches!(
            opt_smoothed.encode_rgb_with_stop(&rgb, w, h, &enough::Unstoppable),
            Err(Error::AllocationLimitExceeded { .. })
        ));

        let exact_smoothed = base_native
            .trellis(
                crate::TrellisConfig::disabled()
                    .mode(crate::TrellisMode::MozjpegExact { speed_level: 0 }),
            )
            .smoothing(50);
        assert!(matches!(
            exact_smoothed.encode_rgb(&rgb, w, h),
            Err(Error::AllocationLimitExceeded { .. })
        ));
        assert!(matches!(
            exact_smoothed.encode_rgb_with_stop(&rgb, w, h, &enough::Unstoppable),
            Err(Error::AllocationLimitExceeded { .. })
        ));
    }

    #[test]
    fn banded_view_respects_limits_before_allocating_and_matches_tight() {
        let (w, h) = (17u32, 18u32);
        let wu = w as usize;
        let hu = h as usize;
        let tight_bgra: Vec<u8> = (0..wu * hu * 4).map(|i| (i * 29 % 251) as u8).collect();
        let tight_rgb: Vec<u8> = (0..wu * hu * 3).map(|i| (i * 31 % 251) as u8).collect();
        let tight_gray: Vec<u8> = (0..wu * hu).map(|i| (i * 37 % 251) as u8).collect();

        // Build multi-band PixelBufs with 6 rows per band so `as_strided()` is None.
        for (tight, bpp, fmt) in [
            (&tight_bgra[..], 4usize, PixelFormat::BGRA8_SRGB),
            (&tight_bgra[..], 4usize, PixelFormat::BGRX8_SRGB),
            (&tight_rgb[..], 3usize, PixelFormat::RGB8_SRGB),
            (&tight_gray[..], 1usize, PixelFormat::GRAY8_SRGB),
        ] {
            let mut banded_buf = zenpixels::PixelBuf::new_banded(
                w,
                h,
                fmt.clone(),
                zenpixels::BandSizing::RowsPerBand(6),
            )
            .unwrap();
            for y in 0..h {
                let off = y as usize * wu * bpp;
                banded_buf.row_mut(y)[..wu * bpp].copy_from_slice(&tight[off..off + wu * bpp]);
            }
            let banded = banded_buf.as_view();
            assert!(banded.as_strided().is_none(), "must exercise banded path");

            let tight_view = PixelView::new(tight, w, h, wu * bpp, fmt.clone()).unwrap();
            let ref_out = MozjpegEncoderConfig::new()
                .job()
                .encoder()
                .unwrap()
                .encode(tight_view)
                .unwrap()
                .into_vec();
            let banded_out = MozjpegEncoderConfig::new()
                .job()
                .encoder()
                .unwrap()
                .encode(banded)
                .unwrap()
                .into_vec();
            assert_eq!(banded_out, ref_out, "banded != tight for {fmt:?}");

            // Tiny memory cap must reject banded view before full-frame copy.
            let limits = ResourceLimits::none().with_max_memory(64);
            assert!(
                MozjpegEncoderConfig::new()
                    .job()
                    .with_limits(limits)
                    .encoder()
                    .unwrap()
                    .encode(banded_buf.as_view())
                    .is_err(),
                "tiny memory cap must reject banded view"
            );
        }
    }

    #[test]
    fn supported_pixel_formats_include_opaque_rgba_and_bgra() {
        let srgb_opaque = zenpixels::ColorSpace::rgb(
            zenpixels::Primaries::Bt709,
            zenpixels::Transfer::Srgb,
            zenpixels::SignalRange::Full,
            zenpixels::AlphaMode::Opaque,
            None,
        );
        let rgba8_opaque =
            PixelFormat::new_const(zenpixels::SampleLayout::RGBA8, srgb_opaque.clone());
        let bgra8_opaque = PixelFormat::new_const(zenpixels::SampleLayout::BGRA8, srgb_opaque);
        let formats = MozjpegEncoderConfig::supported_pixel_formats();
        assert!(
            formats.contains(&rgba8_opaque),
            "RGBA8 with AlphaMode::Opaque must be in supported pixel formats"
        );
        assert!(
            formats.contains(&bgra8_opaque),
            "BGRA8 with AlphaMode::Opaque must be in supported pixel formats"
        );
    }

    #[test]
    fn rgba8_and_bgra8_opaque_encode_and_row_encoder_match_rgb8_and_decode() {
        use zune_jpeg::zune_core::bytestream::ZCursor;

        let srgb_opaque = zenpixels::ColorSpace::rgb(
            zenpixels::Primaries::Bt709,
            zenpixels::Transfer::Srgb,
            zenpixels::SignalRange::Full,
            zenpixels::AlphaMode::Opaque,
            None,
        );
        let rgba8_opaque =
            PixelFormat::new_const(zenpixels::SampleLayout::RGBA8, srgb_opaque.clone());
        let bgra8_opaque = PixelFormat::new_const(zenpixels::SampleLayout::BGRA8, srgb_opaque);

        let (w, h) = (32u32, 32u32);
        let n = (w * h) as usize;
        // Distinct R/G/B constants so any R/B channel swap is immediately caught on decode.
        let (r, g, b) = (210u8, 90u8, 35u8);
        let mut rgb = Vec::with_capacity(n * 3);
        let mut rgba = Vec::with_capacity(n * 4);
        let mut bgra = Vec::with_capacity(n * 4);
        for _ in 0..n {
            rgb.extend_from_slice(&[r, g, b]);
            rgba.extend_from_slice(&[r, g, b, 255]);
            bgra.extend_from_slice(&[b, g, r, 255]);
        }

        let config = MozjpegEncoderConfig::new()
            .with_generic_effort(0)
            .with_codec_quality(95.0);
        let ref_jpeg = config
            .clone()
            .job()
            .encoder()
            .unwrap()
            .encode(PixelView::new(&rgb, w, h, w as usize * 3, &RGB8).unwrap())
            .unwrap();

        for (label, bytes, fmt) in [
            ("RGBA8 Opaque", &rgba[..], &rgba8_opaque),
            ("BGRA8 Opaque", &bgra[..], &bgra8_opaque),
        ] {
            // One-shot encode
            let view = PixelView::new(bytes, w, h, w as usize * 4, fmt).unwrap();
            let oneshot = config
                .clone()
                .job()
                .encoder()
                .unwrap()
                .encode(view)
                .unwrap_or_else(|e| panic!("{label} one-shot encode failed: {e}"));
            assert_eq!(
                oneshot.data(),
                ref_jpeg.data(),
                "{label} one-shot JPEG must match RGB8 byte-for-byte"
            );

            // Streaming row_encoder
            let decl = EncodeDeclaration::new(w, h, fmt.clone());
            let job = config.clone().job().with_canvas_size(w, h);
            let plan = job
                .plan_encode(&decl)
                .unwrap_or_else(|e| panic!("{label} plan_encode failed: {e}"));
            let mut row_enc = job
                .row_encoder(&decl)
                .unwrap_or_else(|e| panic!("{label} row_encoder failed: {e}"));
            assert_eq!(row_enc.plan(), &plan);
            for y in (0..h).step_by(16) {
                let rows = 16u32.min(h - y);
                let start = y as usize * w as usize * 4;
                let end = start + rows as usize * w as usize * 4;
                let strip =
                    PixelView::new(&bytes[start..end], w, rows, w as usize * 4, fmt).unwrap();
                row_enc.push_rows(strip).unwrap();
            }
            let streamed = row_enc.finish().unwrap();
            assert_eq!(
                streamed.data(),
                ref_jpeg.data(),
                "{label} row_encoder JPEG must match RGB8 byte-for-byte"
            );

            // Independent decode check via zune-jpeg
            let mut dec = zune_jpeg::JpegDecoder::new(ZCursor::new(oneshot.data()));
            let decoded = dec.decode().expect("zune-jpeg decode must succeed");
            assert_eq!(decoded.len(), n * 3);
            for px in decoded.as_chunks::<3>().0 {
                assert!(
                    px[0].abs_diff(r) <= 3 && px[1].abs_diff(g) <= 3 && px[2].abs_diff(b) <= 3,
                    "{label}: decoded pixel {px:?} drifted from ({r}, {g}, {b})"
                );
            }
        }
    }
}
