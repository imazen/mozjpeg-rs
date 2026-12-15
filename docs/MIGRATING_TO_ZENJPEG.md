# Moving from mozjpeg-rs 0.9.2 to zenjpeg 0.9.0

mozjpeg-rs 0.9.2 supports Rust 1.89. Version 0.10 raises the minimum to
Rust 1.90. Keep mozjpeg-rs if you need BSD-3-Clause or
[byte parity with a specific C mozjpeg configuration](https://github.com/imazen/mozjpeg-rs/blob/main/DIVERGENCES.md).
Choose zenjpeg for perceptual optimization or for encoding and decoding
in one crate. zenjpeg 0.9.0 requires Rust 1.93 and uses
AGPL-3.0-only OR LicenseRef-Imazen-Commercial.

For a typical RGB application, keep your pixel buffer and dimensions.
Replace `encode_rgb` with three steps. Start an encoder with the input
layout, submit the pixels, then call `finish` to get the JPEG bytes.
You can reuse the configuration across images.

## Before · mozjpeg-rs 0.9.2

```toml
[dependencies]
mozjpeg-rs = "0.9.2"
```

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (17u32, 19u32);
    let rgb = vec![128; (width * height * 3) as usize];
    let jpeg = mozjpeg_rs::Encoder::default()
        .quality(85)
        .subsampling(mozjpeg_rs::Subsampling::S420)
        .encode_rgb(&rgb, width, height)?;
    std::fs::write("before.jpg", jpeg)?;
    Ok(())
}
```

## After · zenjpeg 0.9.0

```toml
[dependencies]
zenjpeg = "0.9.0"
```

This keeps 4:2:0 sampling and progressive output. The decoder checks that
the odd dimensions survive the round trip.

```rust
use zenjpeg::decoder::Decoder;
use zenjpeg::encoder::{
    ChromaSubsampling, EncoderConfig, PixelLayout, ProgressiveScanMode, Quality, Unstoppable,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (17u32, 19u32);
    let rgb = vec![128; (width * height * 3) as usize];
    let config = EncoderConfig::ycbcr(Quality::ApproxMozjpeg(85), ChromaSubsampling::Quarter)
        .progressive(ProgressiveScanMode::Progressive)
        .optimize_huffman(true);

    let mut encoder = config.encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)?;
    encoder.push_packed(&rgb, Unstoppable)?;
    let jpeg = encoder.finish()?;

    let decoded = Decoder::new().decode(&jpeg, Unstoppable)?;
    assert_eq!(decoded.dimensions(), (width, height));
    assert_eq!(decoded.pixels_u8().unwrap().len(), rgb.len());
    std::fs::write("after.jpg", jpeg)?;
    Ok(())
}
```

The length check assumes the color JPEG created here. For arbitrary JPEGs,
check the decoded layout and handle `None` from `pixels_u8()`.

## Translate settings

Start with `Quality::ApproxMozjpeg(85)` when migrating an existing quality
value. To use zenjpeg’s own scale, pass `85.0` directly to
`EncoderConfig::ycbcr`. Either choice can change file size, decoded pixels,
and encoded bytes. Tune quality on images representative of your workload.

| mozjpeg-rs | zenjpeg |
| --- | --- |
| `Subsampling::S444` (4:4:4) | `ChromaSubsampling::None` |
| `Subsampling::S422` (4:2:2) | `ChromaSubsampling::HalfHorizontal` |
| `Subsampling::S440` (4:4:0) | `ChromaSubsampling::HalfVertical` |
| `Subsampling::S420` (4:2:0) | `ChromaSubsampling::Quarter` |
| `encode_gray` | `EncoderConfig::grayscale(85.0)` with `PixelLayout::Gray8Srgb` |
| `.progressive(false)` | `.progressive(ProgressiveScanMode::Baseline)` |
| `.progressive(true)` | `.progressive(ProgressiveScanMode::Progressive)` |
| `.optimize_huffman(true)` | `.optimize_huffman(true)` |

Choose `Baseline` explicitly for a consumer that requires sequential JPEG.
`ProgressiveMozjpeg` selects a mozjpeg-style scan script without guaranteeing
byte parity. If you used `Encoder::max_compression()`, try `ProgressiveSearch`
to compare alternative scripts. There is no exact preset mapping.
Evaluate `.auto_optimize(true)` separately to try adaptive quantization
with trellis.

## Match the input buffer to the JPEG

`PixelLayout` describes the bytes you supply. `EncoderConfig` determines
how the JPEG stores color. For example, `Rgb8Srgb` input with
`EncoderConfig::ycbcr` produces a conventional YCbCr JPEG. Use this for
broad decoder compatibility. Choose `EncoderConfig::rgb` only when the JPEG
must store R, G, and B as separate 4:4:4 components.

| Bytes per pixel in memory | `PixelLayout` |
| --- | --- |
| R G B | `Rgb8Srgb` |
| R G B A | `Rgba8Srgb` |
| B G R A | `Bgra8Srgb` |
| R G B plus a padding byte | `Rgbx8Srgb` |
| One grayscale sample | `Gray8Srgb` |

RGBA and BGRA input lose alpha. Composite onto the desired background
first if transparency affects the intended appearance. Grayscale uses a
separate encoder mode.

## Padded rows and crops

Use `push_packed` for contiguous pixels. For `encode_rgb_strided` callers,
`push` takes a byte slice, a row count, the distance in bytes between row
starts, and a cancellation token. For a crop, start the slice at its first
pixel and keep the parent image’s stride.

This example adds seven padding bytes between rows and leaves the last
row unpadded. It checks that the packed and strided paths produce
identical bytes under the same settings.

```rust
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout, Unstoppable};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (17u32, 19u32);
    let row_bytes = width as usize * 3;
    let rgb = vec![128; row_bytes * height as usize];
    let stride = row_bytes + 7;
    let mut padded = vec![0; stride * (height as usize - 1) + row_bytes];
    for (src, dst) in rgb.chunks_exact(row_bytes).zip(padded.chunks_mut(stride)) {
        dst[..row_bytes].copy_from_slice(src);
    }

    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    let mut packed = config.encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)?;
    packed.push_packed(&rgb, Unstoppable)?;
    let jpeg = packed.finish()?;

    let mut encoder = config
        .request()
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)?;
    encoder.push(&padded, height as usize, stride, Unstoppable)?;
    let output = encoder.finish()?;
    if output.len() > 1024 * 1024 {
        return Err("JPEG exceeds 1 MiB".into());
    }
    assert_eq!(output, jpeg);
    Ok(())
}
```

## Per-image metadata, limits, and cancellation

Use `config.request()` when settings vary by image. Chain the request
methods before `encode_from_bytes` as in the padded example.

- **Metadata.** Supply ICC bytes with `.icc_profile(profile)`, EXIF data
  convertible to `Exif` with `.exif(exif)`, and XMP bytes with `.xmp(packet)`.
  Check that the profile describes the pixels you actually encode.
- **Cancellation.** Replace `Unstoppable` on each `push` or `push_packed`
  with your cancellation token. For one-shot request methods, use
  `.stop(&token)` on the request.

**Check limits in your application.** In zenjpeg 0.9.0, `config.request()`
accepts `Limits` with `max_pixels`, `max_memory`, and `max_output`, but
`encode_from_bytes` does not forward those limits to the encoder. Check
dimensions before allocating input. The padded example checks the 1 MiB
output budget after `finish`, when the JPEG has already been allocated.
That check happens after allocation. See the [released request implementation](https://docs.rs/crate/zenjpeg/0.9.0/source/src/encode/request.rs) for the exact path.

## Row input and streaming output

You can submit rows in batches even when the encoder needs the whole image
before it can emit JPEG bytes. With the optional `zencodec` feature, sequential
encoding with fixed Huffman tables and no progressive script allows early
output. Huffman optimization and progressive scans can require full-image work.

zenjpeg 0.9.0 and mozjpeg-rs 0.10 use zencodec 0.2
and zenpixels 0.6. The published mozjpeg-rs 0.9.2 adapter uses older versions.
Check the [zenjpeg 0.9.0 README](https://github.com/imazen/zenjpeg/blob/zenjpeg-v0.9.0/zenjpeg/README.md)
before sharing adapter code.

## Validate the switch

1. Encode the same inputs with both crates. Include odd sizes, padded
   crops, grayscale, and any images with transparency or metadata you use.
2. Decode both outputs with your application’s decoders. Check dimensions,
   color, orientation, metadata, and baseline or progressive compatibility.
3. Compare file sizes and inspect fine detail, text edges, and gradients
   across several quality values. Keep byte comparisons for invariants
   such as packed versus padded input within one encoder.
4. Exercise cancellation and output limits with your production settings.

For more options, see the [0.9.0 API](https://docs.rs/zenjpeg/0.9.0/zenjpeg/)
and [release notes](https://github.com/imazen/zenjpeg/releases/tag/zenjpeg-v0.9.0).
