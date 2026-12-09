# mozjpeg-rs

**100% safe Rust** JPEG encoder (`#![forbid(unsafe_code)]`) with **byte-identical output** to C mozjpeg in baseline and progressive modes (0.00% avg diff). Trellis modes produce **0.05-0.80% smaller files** than C mozjpeg while being **6% faster** at 2048×2048. Uses safe SIMD (archmage) on x86_64 (AVX2) and aarch64 (NEON).

[![Crates.io](https://img.shields.io/crates/v/mozjpeg-rs?style=flat-square)](https://crates.io/crates/mozjpeg-rs)
[![Documentation](https://img.shields.io/docsrs/mozjpeg-rs?style=flat-square)](https://docs.rs/mozjpeg-rs)
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/mozjpeg-rs/ci.yml?style=flat-square&label=CI)](https://github.com/imazen/mozjpeg-rs/actions/workflows/ci.yml)
[![codecov](https://img.shields.io/codecov/c/github/imazen/mozjpeg-rs?style=flat-square)](https://codecov.io/gh/imazen/mozjpeg-rs)
[![License](https://img.shields.io/crates/l/mozjpeg-rs?style=flat-square)](LICENSE)

## Encoder Only

**mozjpeg-rs is a JPEG encoder only.** It does not decode JPEG files.

### For Encoding & Decoding

**[zenjpeg](https://crates.io/crates/zenjpeg)** — Pure Rust encoder/decoder combining the best of mozjpeg and jpegli innovations with **far better size/quality balance** than either. Supports JPEG decoding, HDR, gain maps, f32 precision, and highly optimized integer paths. **Recommended for new projects.**

### For Decoding Only

| Crate | Type | Notes |
|-------|------|-------|
| **[jpeg-decoder](https://crates.io/crates/jpeg-decoder)** | Pure Rust | Most mature, widely deployed |
| **[zune-jpeg](https://crates.io/crates/zune-jpeg)** | Pure Rust | Fast, SIMD-optimized |
| **[mozjpeg](https://crates.io/crates/mozjpeg)** | C bindings | Wrapper over libjpeg-turbo (world's most widely deployed JPEG decoder) |

**Note on C mozjpeg bindings:** If using the `mozjpeg` crate, be careful with parameter setting order. Several methods internally call `jpeg_set_defaults()` which silently resets previously-set values:
- `set_scan_optimization_mode()`, `set_fastest_defaults()` reset: quality, smoothing, pixel density, subsampling, Huffman settings, quantization tables
- `set_color_space()` resets: sampling factors, quantization/Huffman table assignments (e.g., 4:2:2 subsampling reverts to 4:2:0)

Call these methods *first*, then set quality, subsampling, and other options.

## Why mozjpeg-rs?

| | mozjpeg-rs | C mozjpeg | libjpeg-turbo |
|--|---------------|-----------|---------------|
| **Language** | Pure Rust | C | C/asm |
| **Memory safety** | Compile-time guaranteed | Manual | Manual |
| **Trellis quantization** | Yes (6% faster than C) | Yes | No |
| **Build complexity** | `cargo add` | cmake + nasm + C toolchain | cmake + nasm |
| **Output parity** | Byte-exact with C mozjpeg | — | Different output |

**Choose mozjpeg-rs when you want:**
- Memory-safe JPEG encoding without C dependencies
- Byte-exact parity with C mozjpeg (or opt into faster color conversion)
- Smaller files than libjpeg-turbo via trellis quantization
- Simple integration via Cargo

**Choose C mozjpeg when you need:**
- Maximum baseline encoding speed (hand-tuned SIMD entropy coding)
- Established C ABI for FFI
- Arithmetic coding (rarely used)

## Compression Results vs C mozjpeg

Tested on CID22 corpus (validation subset), 4:2:0 subsampling, exact color match (default). Positive delta = Rust files are larger.

Reproduce with: `cargo run --release --example cid22_bench`

| Config | Q | Size Δ | Max Dev |
|--------|---|--------|---------|
| Baseline | 75 | **0.00%** | 0.00% |
| Baseline | 85 | **0.00%** | 0.00% |
| Baseline | 90 | **0.00%** | 0.00% |
| Baseline | 95 | **0.00%** | 0.00% |
| Progressive | 75 | **0.00%** | 0.00% |
| Progressive | 85 | **0.00%** | 0.00% |
| Progressive | 90 | **0.00%** | 0.00% |
| Progressive | 95 | **0.00%** | 0.00% |
| Baseline+Trellis | 75 | -0.47% | 1.26% |
| Baseline+Trellis | 85 | -0.22% | 0.74% |
| Baseline+Trellis | 90 | -0.12% | 0.75% |
| Baseline+Trellis | 95 | -0.05% | 0.64% |
| Progressive+Trellis | 75 | -0.41% | 1.10% |
| Progressive+Trellis | 85 | -0.21% | 0.76% |
| Progressive+Trellis | 90 | -0.15% | 0.48% |
| Progressive+Trellis | 95 | -0.08% | 0.61% |
| MaxCompression | 75 | +0.01% | 0.96% |
| MaxCompression | 85 | +0.15% | 1.24% |
| MaxCompression | 90 | +0.21% | 0.85% |
| MaxCompression | 95 | +0.17% | 1.15% |

**Configs:** Baseline = huffman opt only. +Trellis = AC+DC trellis + deringing. MaxCompression = Progressive + Trellis + optimize_scans.

**Highlights:**
- **Byte-exact parity** — Baseline and Progressive modes produce identical output to C mozjpeg
- **Smaller files with trellis** — Rust produces 0.05–0.47% smaller files than C mozjpeg
- **MaxCompression** — Within ±0.21% of C, with per-image variance due to different scan optimization choices

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmark/pareto_ssimulacra2.svg">
  <source media="(prefers-color-scheme: light)" srcset="benchmark/pareto_ssimulacra2.svg">
  <img alt="SSIMULACRA2 vs BPP Pareto curve" src="benchmark/pareto_ssimulacra2.svg">
</picture>

## Usage

```rust
use mozjpeg_rs::{Encoder, JpegColorSpace, Subsampling};

// Signatures:
//   fn quality(self, quality: u8) -> Encoder         // 1–100, higher = better quality (clamped)
//   fn encode_rgb(&self, rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>>
// `rgb` is tightly-packed 3-bytes-per-pixel, row-major; `rgb.len()` must equal width*height*3.

// Default: trellis quantization + Huffman optimization
let (width, height): (u32, u32) = (640, 480);
let jpeg = Encoder::default()
    .quality(85) // u8, 1–100, higher is better
    .encode_rgb(&pixels, width, height)?;

// Maximum compression: progressive + trellis + deringing
let jpeg = Encoder::max_compression()
    .quality(85)
    .encode_rgb(&pixels, width, height)?;

// Fastest: no optimizations (libjpeg-turbo compatible output)
let jpeg = Encoder::fastest()
    .quality(85)
    .encode_rgb(&pixels, width, height)?;

// Custom configuration
let jpeg = Encoder::default()
    .quality(75)
    .progressive(true)
    .subsampling(Subsampling::S420)
    .optimize_huffman(true)
    .encode_rgb(&pixels, width, height)?;

// Faster color conversion (trades exact C parity for ~40% faster RGB→YCbCr)
let jpeg = Encoder::default()
    .quality(85)
    .fast_color(true)  // Uses zenyuv, ±1 rounding difference
    .encode_rgb(&pixels, width, height)?;

// Encode 4-channel input directly (alpha ignored, no intermediate buffer)
let jpeg = Encoder::default()
    .quality(85)
    .encode_rgba(&rgba_pixels, width, height)?;

// Grayscale JPEG from color input (encodes the luma)
let jpeg = Encoder::default()
    .subsampling(Subsampling::Gray)
    .encode_rgb(&pixels, width, height)?;

// Keep R, G, B independent: no YCbCr transform, no subsampling
// (e.g. microscopy stain channels). Larger files; libjpeg's JCS_RGB layout.
let jpeg = Encoder::default()
    .quality(90)
    .color_space(JpegColorSpace::Rgb)
    .encode_rgb(&pixels, width, height)?;

// For BGRA input, swizzle to RGBA first with the `garb` crate:
//   garb::bytes::bgra_to_rgba_inplace(&mut bgra_buf).unwrap();
//   let jpeg = Encoder::default().encode_rgba(&bgra_buf, w, h)?;
```

### Type-Safe Encoding with imgref (default feature)

The `imgref` feature (enabled by default) provides type-safe encoding with automatic stride handling:

```rust
use mozjpeg_rs::Encoder;
use imgref::ImgVec;
use rgb::RGB8;

// Type-safe: dimensions baked in, can't mix up width/height
let pixels: Vec<RGB8> = vec![RGB8::new(128, 64, 32); 640 * 480];
let img = ImgVec::new(pixels, 640, 480);
let jpeg = Encoder::default().quality(85).encode_imgref(img.as_ref())?;

// Subimages work automatically (stride handled internally)
let crop = img.sub_image(100, 100, 200, 200);
let jpeg = encoder.encode_imgref(crop)?;
```

Supported pixel types: `RGB<u8>`, `RGBA<u8>` (alpha discarded), `Gray<u8>`, `[u8; 3]`, `[u8; 4]`, `u8`.

### Strided Encoding

For memory-aligned buffers or cropping without copy:

```rust
// Memory-aligned buffer (rows padded to 256 bytes)
let stride = 256;
let buffer: Vec<u8> = vec![128; stride * height];
let jpeg = encoder.encode_rgb_strided(&buffer, width, height, stride)?;

// Crop without copy - point into larger buffer
let crop_data = &full_image[crop_offset..];
let jpeg = encoder.encode_rgb_strided(crop_data, crop_w, crop_h, full_stride)?;
```

### Cancellation (servers)

For server use, every encode entry point has a `*_with_stop` variant that takes a
cooperative cancellation token as the **last** argument. The encoder checks it before,
during (per scan / per MCU row), and after encoding, so a long encode can be aborted
when a client disconnects or a deadline elapses:

```rust
fn encode_rgb_with_stop(
    &self,
    rgb: &[u8],
    width: u32,
    height: u32,
    stop: &dyn enough::Stop,
) -> Result<Vec<u8>>;
```

The `Stop` trait comes from the [`enough`](https://crates.io/crates/enough) crate and is
re-exported as `mozjpeg_rs::Stop`. On cancellation the call returns
`Err(Error::Cancelled)`; a deadline-based stop that has elapsed returns
`Err(Error::TimedOut)`.

**No-op (cancellation not needed).** `Unstoppable` is re-exported from this crate, so no
extra dependency is required:

```rust
use mozjpeg_rs::{Encoder, Unstoppable};

let jpeg = Encoder::default()
    .quality(85)
    .encode_rgb_with_stop(&pixels, width, height, &Unstoppable)?;
```

**Real cancel (timeout / client disconnect).** `enough` itself ships only the no-op
`Unstoppable`; for a triggerable token add the companion crate
[`almost-enough`](https://crates.io/crates/almost-enough), whose `Stopper` is a cheap
`Arc`-backed, `Clone`/`Send`/`Sync` flag that implements `Stop`:

```toml
[dependencies]
mozjpeg-rs = "0.10"
almost-enough = "0.4.4"
```

```rust
use mozjpeg_rs::{Encoder, Error};
use almost_enough::Stopper;

let stopper = Stopper::new();

// Hand a clone to a watchdog thread / request-cancellation handler:
let watch = stopper.clone();
// e.g. on client disconnect or after a deadline:  watch.cancel();

let result = Encoder::default()
    .quality(85)
    .encode_rgb_with_stop(&pixels, width, height, &stopper);

match result {
    Ok(jpeg) => { /* send it */ }
    Err(Error::Cancelled) | Err(Error::TimedOut) => { /* client gone / deadline hit */ }
    Err(e) => return Err(e),
}
```

Grayscale and other inputs have matching `*_with_stop` entry points (e.g.
`encode_gray_with_stop`). Any type implementing `enough::Stop` works, so you can wire in
your own deadline/atomic-flag token instead of pulling in `almost-enough`.

### Resource limits

Untrusted dimensions can be bounded before any pixel buffer is allocated. `Limits` is
**all-off by default** (every cap zero = unlimited); set only the caps you need and apply
them with `.limits(...)`. Oversized inputs are rejected up front with an error rather than
allocating:

```rust
use mozjpeg_rs::{Encoder, Limits};

let limits = Limits::default()
    .max_width(20_000)
    .max_height(20_000)
    .max_pixel_count(50_000_000)        // reject before allocating
    .max_alloc_bytes(512 * 1024 * 1024)
    // Metadata caps — attacker-supplied EXIF/markers inflate output for free
    .max_icc_profile_bytes(1024 * 1024)  // sRGB is ~3 KB
    .max_exif_bytes(64 * 1024)           // camera EXIF is 2-16 KB
    .max_marker_bytes(64 * 1024);        // custom APP markers + XMP, combined

let jpeg = Encoder::default()
    .quality(85)
    .limits(limits)
    .encode_rgb(&pixels, width, height)?;
```

Every cap is checked at the start of each `encode_*` call, before any color conversion,
DCT or trellis work, and reports a typed error (`Error::PixelCountExceeded`,
`Error::ExifDataTooLarge`, `Error::MarkerDataTooLarge`, …). The three metadata caps are
*policy* limits below the JPEG format's own 65533-byte per-segment maximum, which the
marker writer enforces whether or not you set them.

The streaming encoder takes the same `Limits` via the same `.limits(...)` builder, checked
in `start_rgb` / `start_gray` before the scanline buffer is allocated and before any marker
is written:

```rust
let mut stream = Encoder::streaming()
    .quality(85)
    .limits(limits)
    .start_rgb(width, height, output)?;
```

Every cap applies there too. `max_alloc_bytes` is the one whose magnitude differs: streaming
holds one MCU row rather than the whole image, so it is checked against
`mcu_height * width * components + 3 * mcu_width * mcu_height * 2` — see the
`StreamingEncoder::limits` docs for the details.

## Features

- **Trellis quantization** - Rate-distortion optimized coefficient selection (AC + DC)
- **Progressive JPEG** - Multi-scan encoding with spectral selection
- **Huffman optimization** - 2-pass encoding for optimal entropy coding
- **Overshoot deringing** - Reduces ringing artifacts at sharp edges
- **Chroma subsampling** - 4:4:4, 4:2:2, 4:2:0 modes
- **Type-safe imgref integration** - Encode `ImgRef<RGB8>` directly with automatic stride handling
- **Strided encoding** - Memory-aligned buffers, crop without copy
- **Metadata** - ICC profiles, EXIF, XMP (`xmp_data`), and custom APP markers
- **100% Safe Rust** - `#![forbid(unsafe_code)]` with zero exceptions (archmage + safe_unaligned_simd for SIMD)

### Encoder Settings Matrix

All combinations of settings are supported and tested:

| Setting | Baseline | Progressive | Notes |
|---------|:--------:|:-----------:|-------|
| **Subsampling** | | | |
| ├─ 4:4:4 | ✅ | ✅ | No chroma subsampling |
| ├─ 4:2:2 | ✅ | ✅ | Horizontal subsampling |
| └─ 4:2:0 | ✅ | ✅ | Full subsampling (default) |
| **Trellis Quantization** | | | |
| ├─ AC trellis | ✅ | ✅ | Rate-distortion optimized AC coefficients |
| └─ DC trellis | ✅ | ✅ | Cross-block DC optimization |
| **Huffman** | | | |
| ├─ Default tables | ✅ | ✅ | Fast, slightly larger files |
| └─ Optimized tables | ✅ | ✅ | 2-pass, smaller files |
| **Progressive-only** | | | |
| └─ optimize_scans | ❌ | ✅ | Per-scan Huffman tables |
| **Other** | | | |
| ├─ Deringing | ✅ | ✅ | Reduce overshoot artifacts |
| ├─ Grayscale | ✅ | ✅ | Single-component encoding (gray input, or color input with `Subsampling::Gray`) |
| ├─ RGB color space | ✅ | ✅ | `JpegColorSpace::Rgb`: channels stored untransformed, 4:4:4 |
| ├─ EOB optimization | ✅ | ✅ | Cross-block EOB runs (opt-in) |
| └─ Smoothing | ✅ | ✅ | Noise reduction filter (for dithered images) |

**Presets:**
- `Encoder::default()` - Trellis (AC+DC) + Huffman optimization + Deringing
- `Encoder::max_compression()` - Above + Progressive + optimize_scans
- `Encoder::fastest()` - No optimizations (libjpeg-turbo compatible)

### Quantization Tables

| Table | Description |
|-------|-------------|
| `Robidoux` | **Default.** Nicolas Robidoux's psychovisual tables (used by ImageMagick) |
| `JpegAnnexK` | Standard JPEG tables (libjpeg default) |
| `Flat` | Uniform quantization |
| `MssimTuned` | MSSIM-optimized quantization tables |
| `PsnrHvsM` | PSNR-HVS-M tuned |
| `Klein` | Klein, Silverstein, Carney (1992) |
| `Watson` | DCTune (Watson, Taylor, Borthwick 1997) |
| `Ahumada` | Ahumada, Watson, Peterson (1993) |
| `Peterson` | Peterson, Ahumada, Watson (1993) |

```rust
use mozjpeg_rs::{Encoder, QuantTableIdx};

let jpeg = Encoder::default()
    .qtable(QuantTableIdx::Robidoux)  // or .quant_tables()
    .encode_rgb(&pixels, width, height)?;
```

### Method Aliases

For CLI-style naming (compatible with rimage conventions):

| Alias | Equivalent |
|-------|------------|
| `.baseline(true)` | `.progressive(false)` |
| `.optimize_coding(true)` | `.optimize_huffman(true)` |
| `.chroma_subsampling(mode)` | `.subsampling(mode)` |
| `.qtable(idx)` | `.quant_tables(idx)` |

## Performance

Benchmarked on 2048x2048 image (4 megapixels), 30 iterations, release mode with AVX2/NEON:

| Configuration | Rust | C mozjpeg | |
|---------------|------|-----------|---|
| Trellis (AC + DC) | 197 ms | 210 ms | **6% faster** |
| Baseline (huffman opt) | 42 ms | 9 ms | 4.6x slower |

Reproduce: `cargo test --release --test bench_2k -- --nocapture`

**With trellis quantization (recommended for quality), Rust is faster than C mozjpeg.** Baseline-only encoding is slower due to entropy coding; future releases will address this gap.

### SIMD Support

mozjpeg-rs uses **archmage** for safe SIMD with runtime CPU detection:
- **x86_64**: AVX2 (automatic, no feature flag needed)
- **aarch64**: NEON (automatic, no feature flag needed)
- **Fallback**: `multiversion` autovectorization on other platforms

All SIMD code uses safe Rust intrinsics via archmage and safe_unaligned_simd — no `unsafe` blocks.

## Differences from C mozjpeg

mozjpeg-rs aims for compatibility with C mozjpeg but has some differences.
[DIVERGENCES.md](DIVERGENCES.md) is the full list: what is byte-identical
(and which test pins it), which C bugs are fixed rather than reproduced,
and every by-design difference.

| Feature | mozjpeg-rs | C mozjpeg |
|---------|---------------|-----------|
| **Progressive scan script** | 9-scan with successive approximation (or optimize_scans) | 9-scan with successive approximation |
| **optimize_scans** | Per-scan Huffman tables | Per-scan Huffman tables |
| **Trellis EOB optimization** | Available (opt-in) | Available (rarely used) |
| **Smoothing filter** | Available | Available |
| **Multipass trellis** | Not implemented (poor tradeoff) | Available |
| **Arithmetic coding** | Not implemented | Available (rarely used) |
| **Grayscale progressive** | Yes | Yes |


### Output Parity with C mozjpeg

**Baseline and Progressive modes**: Byte-identical output (0.00% difference) when using default color conversion.

**With trellis quantization**: Rust produces 0.05-0.80% smaller files than C mozjpeg due to slightly better rate-distortion optimization. For byte-exact C mozjpeg output, `TrellisMode::MozjpegExact` reproduces the C trellis pass structure bit-for-bit (slower; see `TrellisConfig::mode`).

**With `fast_color(true)`**: ±1 rounding difference in color conversion (uses `yuv` crate for ~40% faster RGB→YCbCr), producing slightly different but visually identical output.

The FFI comparison tests in `tests/ffi_validation.rs` verify component-level parity against C mozjpeg.

## Development

### Running CI Locally

```bash
# Format check
cargo fmt --all -- --check

# Clippy lints
cargo clippy --workspace --all-targets -- -D warnings

# Build
cargo build --workspace

# Unit tests
cargo test --lib

# Codec comparison tests
cargo test --test codec_comparison

# FFI validation tests (requires mozjpeg-sys from crates.io)
cargo test --test ffi_validation
```

### Reproduce Benchmarks

```bash
# Fetch test corpus (CID22, CLIC, and other images)
./scripts/fetch-corpus.sh

# CID22 benchmark (recommended)
cargo run --release --example cid22_bench

# Performance benchmark (2048×2048)
cargo test --release --test bench_2k -- --nocapture

# Full corpus comparison
cargo run --release --example comprehensive_comparison
```

### Test Coverage

```bash
# Install cargo-llvm-cov
cargo install cargo-llvm-cov

# Generate coverage report
cargo llvm-cov --lib --html

# Open report
open target/llvm-cov/html/index.html
```

## License

BSD-3-Clause - Same license as the original mozjpeg.

## Acknowledgments

Based on Mozilla's [mozjpeg](https://github.com/mozilla/mozjpeg), which builds on libjpeg-turbo and the Independent JPEG Group's libjpeg.

## AI-Generated Code Notice

This crate was developed with significant assistance from Claude (Anthropic). While the code has been tested against the C mozjpeg reference implementation and passes 300+ tests including FFI validation, **not all code has been manually reviewed or human-audited**.

Before using in production:
- Review critical code paths for your use case
- Run your own validation against expected outputs
- Consider the encoder's test suite coverage for your specific requirements

The FFI comparison tests in `crates/sys-local/tests/ffi_comparison.rs` and `tests/ffi_validation.rs` provide confidence in correctness by comparing outputs against C mozjpeg.
