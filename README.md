# mozjpeg-rs [![crates.io](https://img.shields.io/crates/v/mozjpeg-rs?style=flat-square)](https://crates.io/crates/mozjpeg-rs) [![docs.rs](https://img.shields.io/docsrs/mozjpeg-rs?style=flat-square)](https://docs.rs/mozjpeg-rs) [![Coverage](https://img.shields.io/codecov/c/github/imazen/mozjpeg-rs?style=flat-square)](https://app.codecov.io/gh/imazen/mozjpeg-rs)

mozjpeg-rs encodes 8-bit baseline and progressive JPEGs in safe Rust. It ports
Mozilla’s mozjpeg encoder and uses SIMD on x86-64 and AArch64.

- **Choose mozjpeg-rs** for compatibility with C mozjpeg, a BSD-3-Clause
  encoder, or a project that needs Rust 1.89.
- **Choose [zenjpeg](https://docs.rs/zenjpeg/0.9.0/zenjpeg/)** for perceptual
  optimization or JPEG encoding and decoding in one crate. Version 0.9.0
  requires Rust 1.93 and uses AGPL-3.0-only OR LicenseRef-Imazen-Commercial.

[Moving from mozjpeg-rs to zenjpeg](https://github.com/imazen/mozjpeg-rs/blob/main/docs/MIGRATING_TO_ZENJPEG.md)
covers quality settings, pixel formats, and row-by-row input.

<!-- crates.io:skip-start -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/mozjpeg-rs-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/mozjpeg-rs-light.svg">
  <img alt="Imazen Tier 3 best-effort support, unsafe forbidden, evolving API, x86 and ARM, BSD-3-Clause" src="assets/mozjpeg-rs.svg">
</picture>
<!-- crates.io:skip-end -->

## Quick start

This example uses the published mozjpeg-rs 0.9.2 release. It writes a 64 × 48
JPEG from tightly packed RGB pixels.

```toml
[dependencies]
mozjpeg-rs = "0.9.2"
```

```rust
use mozjpeg_rs::Encoder;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rgb = vec![128; 64 * 48 * 3];
    let jpeg = Encoder::default().quality(85).encode_rgb(&rgb, 64, 48)?;
    std::fs::write("image.jpg", jpeg)?;
    Ok(())
}
```

## Encoding with 0.9.2

`encode_rgb` takes three bytes per pixel in row order, with no padding.
The width and height are `u32` values. Quality ranges from 1 to 100.
Start with a preset and adjust the settings your application needs.

| Preset | What it does |
| --- | --- |
| `Encoder::fastest()` | Baseline with fixed Huffman tables and no trellis or deringing |
| `Encoder::baseline_optimized()` | Baseline with trellis, optimized Huffman tables, and overshoot deringing |
| `Encoder::default()` | Progressive with a fixed scan script and the same optimizations |
| `Encoder::max_compression()` | Tries alternative progressive scan scripts to reduce file size |

For example, this encodes a baseline JPEG while keeping full chroma
resolution (4:4:4). Use `S422` to halve horizontal chroma resolution or
`S420` to halve it in both directions.

```rust
use mozjpeg_rs::{Encoder, Subsampling};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rgb = vec![128; 64 * 48 * 3];
    let jpeg = Encoder::baseline_optimized()
        .quality(85)
        .subsampling(Subsampling::S444)
        .encode_rgb(&rgb, 64, 48)?;
    std::fs::write("baseline.jpg", jpeg)?;
    Ok(())
}
```

### Choosing an input method

| Input | [Encoder method](https://docs.rs/mozjpeg-rs/0.9.2/mozjpeg_rs/struct.Encoder.html) |
| --- | --- |
| Packed RGB or RGBA | `encode_rgb` or `encode_rgba`. Composite first if transparency matters. The encoder discards alpha. |
| One byte of gray per pixel | `encode_gray` |
| Padded RGB rows or a crop | `encode_rgb_strided`. Pass a slice starting at the first pixel and the original row stride in bytes. |
| Typed image or subimage | `encode_imgref` reads dimensions and stride from the view. The `imgref` feature is on by default. |

Pass ICC and EXIF bytes to `icc_profile` and `exif_data`. Use `add_marker`
for custom APP markers.
For cooperative cancellation, pass a `&dyn mozjpeg_rs::Stop` as the last
argument to `encode_rgb_with_stop` or `encode_gray_with_stop`. A request
handler can cancel a shared [Stopper](https://docs.rs/almost-enough/0.4.4/almost_enough/struct.Stopper.html)
when a client disconnects.

### Tuning the encoder

Trellis quantization weighs coefficient error against the bits needed to
encode each choice. Huffman optimization adapts the code tables to the
image. Overshoot deringing helps reduce halos along sharp edges.
The [Encoder API](https://docs.rs/mozjpeg-rs/0.9.2/mozjpeg_rs/struct.Encoder.html)
also covers smoothing, scan selection, and writing to a stream.

`quant_tables` selects a [QuantTableIdx](https://docs.rs/mozjpeg-rs/0.9.2/mozjpeg_rs/enum.QuantTableIdx.html).
The default is `Robidoux` (also called `ImageMagick`). Select `JpegAnnexK`
for the standard JPEG tables or `Flat` for uniform quantization.

| Short form | Equivalent setting |
| --- | --- |
| `.baseline(true)` | `.progressive(false)` |
| `.optimize_coding(true)` | `.optimize_huffman(true)` |
| `.chroma_subsampling(mode)` | `.subsampling(mode)` |
| `.qtable(idx)` | `.quant_tables(idx)` |

## Comparing output with C mozjpeg

For a byte comparison, match the C version, quantization tables, subsampling,
scan script, Huffman settings, trellis mode, and metadata. Even the JFIF
pixel density can change the bytes. See the
[parity tests and known differences](https://github.com/imazen/mozjpeg-rs/blob/main/DIVERGENCES.md)
for the exact configurations and exceptions.

Keep the default C-compatible color conversion for these comparisons.
The default `fast-yuv` Cargo feature makes `.fast_color(true)` available.
Calling it selects `zenyuv` conversion, which can round differently.

## Development version (0.10 on main)

**Preview · Tier 3 (best effort).** The [changelog](https://github.com/imazen/mozjpeg-rs/blob/main/CHANGELOG.md)
tracks changes since 0.9.2. Version 0.10 is unreleased.

- **Output and parity.** `JpegColorSpace::Rgb` keeps RGB channels separate
  at 4:4:4. `Subsampling::Gray` encodes luma from color input.
  `TrellisMode::MozjpegExact` follows the C trellis passes for parity tests.
  The default mode is `Optimized`. Use `xmp_data` for XMP.
- **Resource limits.** Set `Limits` on the encoder to cap dimensions, pixel
  count, allocation size, and metadata. Zero means unlimited. The streaming
  encoder checks limits when you start the image. For a fixed output buffer,
  `max_output_size` and `max_output_size_gray` give upper bounds including
  configured metadata.
- **Codec integration.** Enable `zencodec` for `MozjpegEncoderConfig` with
  zencodec 0.2 and zenpixels 0.6. The adapter accepts 8-bit sRGB RGB, RGBA,
  RGBX, and grayscale views. It packs banded inputs and buffers the full
  image for row encoding.

### Production dependencies on main

The encoder forbids unsafe code. It uses `archmage`, `magetypes`, and
`safe_unaligned_simd` for SIMD (AVX2 and NEON), `bytemuck` for byte casts,
and `enough` for cancellation. Portable Rust handles the fallback.
Default features include `zenyuv`, `imgref`, and `rgb`. The optional codec
adapter adds `zencodec`, `zenpixels`, `zenmeta`, and `garb`.

Rust 1.89 works without the `png` feature. Enabling `png` requires Rust 1.93
and adds `zenpng` 0.2 for loading corpus images. The helper takes 8-bit
grayscale or truecolor PNGs and drops alpha while preserving the other
samples. JPEG encoding runs independently of PNG loading and the C reference
encoder used for validation.

<!-- crates.io:skip-start -->
## Development

See the [validation tests](tests/ffi_validation.rs) for comparisons with
C mozjpeg and the [instrumented tests](crates/sys-local/tests/ffi_comparison.rs)
for individual encoder stages.

```bash
# Format check
cargo fmt --all -- --check

# Clippy lints
cargo clippy -p mozjpeg-rs --all-targets --all-features -- -D warnings

# Build
cargo build -p mozjpeg-rs

# Unit tests
cargo test --lib

# Codec comparison tests
cargo test --test codec_comparison

# FFI validation tests (requires mozjpeg-sys from crates.io)
cargo test --test ffi_validation
```

### Compare with C mozjpeg

Set `CODEC_CORPUS_DIR` to the corpus root containing
`CID22/CID22-512/training` for the CID22 comparison. See the
[parity notes](DIVERGENCES.md) for settings and exceptions. Equal file
sizes alone cannot establish byte equality.

```bash
# File sizes and quality on CID22
cargo run --release --example cid22_bench

# Encoding time on a 2048 × 2048 image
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

<!-- crates.io:skip-end -->

## License and acknowledgments

[BSD-3-Clause](https://github.com/imazen/mozjpeg-rs/blob/main/LICENSE) ·
[Third-party notices](https://github.com/imazen/mozjpeg-rs/blob/main/THIRD-PARTY-LICENSES)

Based on Mozilla’s [mozjpeg](https://github.com/mozilla/mozjpeg), which builds
on libjpeg-turbo and the Independent JPEG Group’s libjpeg.

### AI-generated code notice

Claude (Anthropic) assisted substantially with development. Some code has
yet to receive manual review. Review critical paths and validate outputs
against your application’s requirements.
