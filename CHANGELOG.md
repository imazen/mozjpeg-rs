# Changelog

[![Commits since latest release](https://img.shields.io/github/commits-since/imazen/mozjpeg-rs/latest?style=flat-square)](https://github.com/imazen/mozjpeg-rs/compare/v0.9.2...main)

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.10.0] - pending release

### Changed

- Portable integer SIMD uses `magetypes` with AVX2, NEON, WASM SIMD128, and
  scalar dispatch. Existing JPEG settings and standalone DCT entry points
  keep their signatures. The hand-written AVX2 and NEON kernels use
  `#[attune(wrap)]` for the existing capability-token boundaries.
- The opt-in fast color conversion uses zenyuv 0.2 with packed image views.
  The encoder continues to enforce its own resource limits.
- The opt-in `png` corpus feature uses `zenpng` and requires Rust 1.93.
  The minimum for the encoder and its other features is Rust 1.90.
- Perceptual-quality tests and benchmark examples use DSSIM 3.5.1.
- The optional zencodec adapter uses the published zencodec 0.2 and zenpixels
  0.6 releases. Packed, strided, and banded pixel views are supported.
  Row encoding declares the raster upfront and reports full-frame buffering.
  Use `Fidelity` for quality and `MetadataPolicy` for JPEG marker retention.

### Added

- `Encoder::max_output_size` and `Encoder::max_output_size_gray` bound JPEG
  output when the caller needs to allocate a fixed-size output buffer.

- **`DIVERGENCES.md`**: every known difference from C mozjpeg output: what
  is byte-identical and which test pins it, C bugs fixed rather than
  reproduced, and by-design differences (default JFIF density, progressive
  with standard tables, `optimize_scans` under RGB, `Optimized`-mode edge
  padding and smoothing, speed level vs upstream, presets).

- **`JpegColorSpace` / `Encoder::color_space`** — store RGB/RGBA input
  without a color transform (`JpegColorSpace::Rgb`), for data whose
  channels are independent measurements (e.g. microscopy stain channels)
  and must not bleed into each other through YCbCr conversion and chroma
  subsampling (#10). Matches C mozjpeg's `jpeg_set_colorspace(JCS_RGB)`:
  component IDs `'R','G','B'`, always 4:4:4, every component on
  quantization table 0 and Huffman slot 0 (optimized tables are built from
  the joint statistics), an Adobe APP14 marker with transform 0 in place
  of the JFIF APP0, and C's all-purpose progressive script (successive
  approximation on every channel). Output is byte-identical to upstream C
  mozjpeg for baseline and progressive, optimized and standard Huffman
  tables, and `TrellisMode::MozjpegExact { speed_level: 0 }`
  (`tests/ffi_validation.rs`). Also available as
  `MozjpegEncoderConfig::with_color_space` (zencodec) and through
  the internal `sys-config` test harness. `Subsampling::Gray` with RGB, and planar
  YCbCr input, are rejected with `Error::UnsupportedFeature`.

- **`TrellisMode`** and **`TrellisMode::MozjpegExact`** — a public opt-in
  trellis-quantization mode that reproduces the patched C mozjpeg
  encoder's output byte-exactly. Select it with
  `TrellisConfig::default().mode(TrellisMode::mozjpeg_exact())` (C default
  `trellis_speed_level` 7) or `TrellisMode::MozjpegExact { speed_level }`
  for the C 0–10 range. Verified bit-identical against the patched
  imazen/mozjpeg scalar oracle (`cjpeg-static` + `JSIMD_FORCENONE=1`)
  across baseline optimized and non-optimized Huffman coding, progressive
  color and grayscale with `optimize_scans`, restart intervals,
  non-MCU-aligned dimensions, 4:4:4/4:2:2/4:2:0 subsampling, and trellis
  speed levels (`tests/exact_trellis_parity.rs`; the non-optimized case is
  oracle'd by `tests/oracle/trellis_noopt_oracle.c`, since no cjpeg flag
  combination yields trellis + `optimize_coding=FALSE`). Coverage extends
  to `-restart N` MCU-row intervals (converted per scan as C does),
  `-restart NB` MCU intervals, `-smooth` input smoothing (C's
  `jcsample.c` plane-domain kernels, incl. grayscale and odd sizes), all
  nine `-quant-table` selections, `-tune-*` lambda variants, `-notrellis`,
  `-fastcrush`, `-quality luma,chroma`, overshoot deringing, EOB
  optimization, and multi-chunk ICC.
  `TrellisMode::Optimized` remains the default — it produces equal or
  smaller files on most inputs and is faster; the exact mode exists for
  compatibility and validation.

- **`Encoder::restart_interval_rows`** — row-unit restart intervals,
  matching C's `-restart N` (no `B` suffix) semantics: the value is a
  count of MCU *rows*, converted per scan via that scan's MCUs-per-row
  (single-component scans count blocks; interleaved scans count iMCUs),
  so the emitted DRI can differ across a progressive scan script — as it
  does in C. `Encoder::restart_interval` keeps the MCU-count semantic
  (C's `-restart NB`). Setting one clears the other, as in cjpeg.

- **`Encoder::xmp_data` / `StreamingEncoder::xmp_data`** — native XMP
  metadata support. Pass the raw XMP packet (XML/RDF); the
  `"http://ns.adobe.com/xap/1.0/\0"` identifier is added automatically and
  the packet is emitted in an APP1 marker after the EXIF APP1. Empty input
  omits the marker (same convention as `exif_data`/`icc_profile`).
  Extended XMP (multi-segment `xmpNote:`) is not supported — oversized
  packets are rejected at encode time. XMP counts against
  `Limits::max_marker_bytes`. The `zencodec` adapter now delegates to this
  setter, so `Metadata::with_xmp` produces byte-identical output through
  either API.

- **`mozjpeg_rs::progressive::ScanInfo`** is now nameable downstream —
  the `progressive` module re-exports the `ScanInfo` its generators
  return. The module remains `#[doc(hidden)]` unstable tooling surface.

### Fixed

- **Dimensions above 65535 were silently truncated.** `encode_rgb`,
  `encode_rgba`, `encode_gray`, the strided and planar entry points, and the
  streaming encoder cast width/height into the SOF marker's 2-byte fields
  without a range check, so e.g. 65537×1 produced a valid-looking 1×1 header
  and returned `Ok`. They now return `Error::InvalidDimensions`. The
  `imgref` path computed its buffer size with `u32` arithmetic that could
  overflow for large-but-in-range dimensions; it now validates and uses
  checked `usize` math.
- **Streaming accepted the wrong number of scanlines.** `EncodingStream` did
  not track rows against the declared height: writing fewer rows than the
  height still produced `Ok` with a truncated image, and writing more
  encoded past the SOF height. It now returns the new
  `Error::ScanlineCountMismatch` when more rows are written than the image
  has, or when `finish()` is reached with too few.
- **Undecodable files from `MozjpegExact` trellis with
  `optimize_huffman(false)`** (a C mozjpeg bug the exact mode reproduced):
  C emits Huffman tables gathered from component 0's single-component
  trellis scans, which can lack codes the real interleaved scan needs
  (4:2:0 dummy blocks and MCU-order DC deltas, or G/B sharing R's slot in
  RGB). C then writes zero-length codes, e.g. at 37×29 4:2:0. mozjpeg-rs now
  replaces such a table with the optimal table for the real scan, and stays
  byte-identical to C wherever C's file is valid. Documented in the new
  `DIVERGENCES.md`.
- **Duplicate DHT/DRI in `MozjpegExact` baseline with the trellis off and
  standard tables**: the color path wrote the Huffman tables (and restart
  interval) twice. It is now byte-identical to C's `-notrellis` output.
- **CI's byte-exact oracle suite never ran**: the imazen/mozjpeg fork's CMake
  takes `BUILD_SHARED_LIBS`, not `ENABLE_SHARED`/`ENABLE_STATIC`, so
  `cjpeg-static` and `libjpeg.a` were never built and every
  `exact_trellis_parity` test took its skip path. CI now builds them
  statically and fails if they're missing.

- **`Subsampling::Gray` with color input** (#9): `encode_rgb`,
  `encode_rgba` and their variants panicked with "index out of bounds" in
  the SOS writer for progressive presets, and baseline presets silently
  wrote a 1-component frame header over 3-component scan data (an
  undecodable file). Color input with `Subsampling::Gray` now encodes its
  luma (C's `rgb_gray_convert`) as a grayscale JPEG — byte-identical to
  C mozjpeg's RGB -> `JCS_GRAYSCALE` encode. `encode_ycbcr_planar` with
  `Subsampling::Gray` encodes the Y plane, `StreamingEncoder::start_rgb`
  honors `Subsampling::Gray` instead of writing 4:4:4 YCbCr, and
  `CMozjpeg` no longer makes libjpeg exit the process ("Unsupported color
  conversion request").

- **`CMozjpeg` EXIF marker** (`mozjpeg-sys-config`): the C-compat path
  wrote the raw TIFF payload as APP1 without the required `Exif\0\0`
  identifier, producing EXIF segments no decoder recognizes. Both
  `encode_rgb` and `encode_ycbcr_planar` now prepend the identifier.
  `CMozjpeg` also emits the XMP APP1 (same namespace+packet format as the
  Rust path) and reports it via `ConfigWarnings::has_xmp`.

### Changed

- **Third-party requirements written as full `x.y.z`**: `mozjpeg-sys` `"2.2"` → `"2.2.3"` and `rgb` `"0.8"` → `"0.8.53"`, in both the optional-dependency and dev-dependency positions (3775818). Every other direct third-party requirement was checked against the crates.io API and is already at its latest published version, so there was nothing to bump. `Cargo.lock` is byte-identical after the edit. Note `Cargo.lock` is gitignored here, so CI resolves fresh on every run and is always on latest-compatible by design — there is no lockfile refresh to commit.
- Verified that refreshing the local lock does not move emitted JPEG bytes. The refresh takes `wide` 1.5.0 → 1.7.0 and `safe_arch` 1.1.0 → 1.2.0, and `wide` is the portable-SIMD crate behind `dct.rs` and `color.rs`. An out-of-tree harness encoded 8,064 deterministic cases (4 content kinds × 7 sizes including odd/partial-MCU dimensions × 8 qualities from 5 to 100 × 5 subsamplings × 4 presets × trellis on/off) against the same source with only those dependency versions swapped: identical per-case hashes and identical 26,718,055-byte blob (`fnv1a64 5bcc210b64486620`) both ways. C-encoder parity is likewise unmoved — `preset_parity` and `ffi_validation` green either way, and `mozjpeg-sys` itself did not move.

- **`zencodec` / `zenpixels` requirements now span the published minor and the
  next one**: `zencodec >=0.1.25, <0.3.0` (was `"0.1.25"`), `zenpixels
  >=0.2.10, <0.4.0` (was `"0.2.10"`). For a `0.x` crate Cargo treats the minor
  as the major, so the plain requirement meant `^0.1.25` = `>=0.1.25, <0.2.0`
  and a `zencodec 0.2.0` release would have been invisible until this manifest
  was hand-edited. Floors are unchanged (this crate's own minimums), only the
  ceilings move, and at the time no newer series was published. `cargo metadata`
  resolved one `zencodec 0.1.26` and one `zenpixels 0.2.16` at that point. The standing
  current-plus-next rule is documented in the zencodec repo's `CLAUDE.md`.

### Breaking changes

Confirmed by `cargo semver-checks --baseline-version 0.9.2` — two major checks
failed, both `*_marked_non_exhaustive`, on three items (3907ec4):

- **The C mozjpeg compatibility layer left the published crate.** Removed:
  the `mozjpeg-sys-config` feature, `Encoder::to_c_mozjpeg()`, and
  `compat::{CMozjpeg, ConfigError, ConfigWarnings}` (and their top-level
  re-exports). It moved verbatim to a new unpublished workspace crate,
  `crates/sys-config` (`publish = false`), reachable as
  `sys_config::CMozjpeg::from_encoder(&encoder)`. The layer existed only for
  differential testing against C mozjpeg — no published crate that depends on
  `mozjpeg-rs` enabled the feature — and keeping it out means the published
  crate is `#![forbid(unsafe_code)]` with no C/FFI in it at all (the one
  `unsafe`-bearing module is gone). `Encoder` gains a `#[doc(hidden)]`
  `c_compat_config()` accessor that the new crate consumes; it is internal
  plumbing, not public API. Verified with `cargo test -p sys-config`.

- `struct_marked_non_exhaustive`: **`Limits`** (`src/types.rs`) is now
  `#[non_exhaustive]`. Struct literals and `..Default::default()` no longer
  construct it from outside the crate. Migration: use `Limits::default()` (or
  the `const` `Limits::none()`) plus the `const` builder methods —
  `Limits::default().max_width(8192).max_exif_bytes(65_536)`. Every field stays
  `pub`, readable, and assignable on an owned value; only the literal form goes
  away. Adding a cap is non-breaking from here on.
- `struct_marked_non_exhaustive`: **`ConfigWarnings`** was made
  `#[non_exhaustive]` earlier in this cycle, but is now removed from the
  published crate entirely (see the compat-layer move above); it lives in
  `crates/sys-config`. No longer part of the public surface.
- `enum_marked_non_exhaustive`: **`ConfigError`** was made `#[non_exhaustive]`
  earlier in this cycle, but is likewise now removed from the published crate
  (moved to `crates/sys-config`). No longer part of the public surface.

Not affected: `Error` (`src/error.rs`) was already `#[non_exhaustive]`, so the
two new variants below are additive. The input-shaped config structs callers
build with literals (`TrellisConfig`, `ScanInfo`, `ComponentInfo`, `QuantTable`,
`HuffmanTable`, `PixelDensity`, `ScanSearchConfig`, `TestEncoderConfig`) and the
result types (`ResourceEstimate`, `ScanSearchResult`) were deliberately left
constructible.

### Added
- Optional metadata size caps on `Limits`, closing the P2 item of the #5
  production-readiness audit (c5ccc39):
  - `Limits::max_exif_bytes` — caps the raw TIFF payload given to
    `Encoder::exif_data`, excluding the 6-byte `Exif\0\0` identifier and the
    2-byte segment length the encoder adds.
  - `Limits::max_marker_bytes` — caps the **sum** of every payload added with
    `Encoder::add_marker`. The sum, not each marker: any number of
    individually-legal markers can still bloat the output, and a single
    over-cap marker trips the sum anyway.
  - Both default to `0` (disabled), matching every existing cap, and both are
    checked in `Encoder::check_limits` — at the top of every `encode_*` entry
    point, before color conversion, DCT or trellis work and before the
    buffer-size check.
  - New `Error::ExifDataTooLarge { size, limit }` and
    `Error::MarkerDataTooLarge { size, limit }`.
  - These are *policy* limits **below** the JPEG format's own 65533-byte
    per-segment bound, which `src/marker.rs` enforces unconditionally either
    way. What they buy is refusing the request up front with a typed error
    rather than after the encode with an I/O error.
- `StreamingEncoder::limits(Limits)` — the streaming path previously had no
  limits builder at all, so **no** resource limit of any kind applied to it
  (1b2ec7f). Same type, same zero-sentinel semantics and the same
  typed errors as `Encoder::limits`, checked in `start_rgb` / `start_gray`
  before the scanline buffer is allocated and before a single marker byte is
  written. Purely additive — `cargo semver-checks --baseline-version 0.9.2`
  reports the same 2 failures on the same 3 items as before this change.
  - Every cap applies; none is structurally inapplicable to streaming.
    `max_width` / `max_height` / `max_pixel_count` / `max_icc_profile_bytes` /
    `max_exif_bytes` / `max_marker_bytes` behave identically to the batch path
    and produce byte-identical error payloads.
  - `max_alloc_bytes` applies too, but against a far smaller estimate:
    `mcu_height * width * components + 3 * mcu_width * mcu_height * 2`, which is
    the scanline buffer plus the three i16 MCU planes, and is independent of
    image height by construction. Output bytes are not counted — streaming hands
    those to the caller's `Write`. A limit sized against
    `Encoder::estimate_resources` will essentially never bind here; that is what
    the mode is for. The formula is documented on `StreamingEncoder::limits` and
    pinned by a test.
  - `Encoder::streaming()` is an associated function with no receiver, so it
    cannot carry limits over from an `Encoder` — set them on the returned
    `StreamingEncoder`.
- README and `Limits` docs now show the metadata caps in the server preset and
  state that all caps are checked before any pixel work (c5ccc39).
- vCPU-aware encode resource estimation via zencodec's unified `estimate` API:
  `MozjpegEncoderConfig::estimate_encode_resources(&ImageCharacteristics, &ComputeEnvironment)`
  (gated behind the `zencodec` feature) overrides the `zencodec::EncoderConfig`
  default, returning a core-adjusted `ResourceEstimate`. The estimate is an
  uncalibrated structural placeholder (serial encode; peak ≈ input + libjpeg
  working buffers), not a measured model.
- Versioned public-API surface snapshot at `docs/public-api/mozjpeg-rs.txt`,
  regenerated by `tests/public_api_doc.rs` on every `cargo test` run
  (`ZEN_API_DOC=check` verifies in CI, `=off` skips); API changes now show up
  as a reviewable diff next to the code change that caused them (TBD)

### Fixed
- `Error`'s Display test covered 20 of 23 variants; the `IccProfileTooLarge`
  and `PixelCountExceeded` arms were untested. All variants are covered now
  (c5ccc39).
- `cargo test -p sys-local` (the "Test FFI Comparison (Local mozjpeg)" CI job)
  links again: the `mozjpeg_test_dc_trellis_optimize` FFI symbol was declared
  on the Rust side (8c7f411) but never defined in the mozjpeg C fork. It is now
  compiled from `crates/sys-local/csrc/mozjpeg_test_dc_trellis.c`, a cinfo-free
  port of the DC branch of `quantize_trellis()` in jcdctmgr.c, so the DC trellis
  comparison test actually runs
- Cooperative cancellation (`encode_rgb_with_stop` / `encode_rgba_with_stop` /
  `encode_gray_with_stop`) now fires inside every long encode loop, not only the
  `BaselineFastest` streaming path. The `Stop` token is checked once per MCU row
  in `collect_blocks` (the forward-DCT + trellis loop used by `BaselineBalanced`,
  `ProgressiveBalanced` and `ProgressiveSmallest`), once per progressive scan,
  once per MCU row in the baseline entropy-emission loop, and in all three
  grayscale paths (which previously never checked mid-encode). `Unstoppable`
  output is byte-identical (#5)
- docs(readme): state `encode_rgb` `u32` width/height + `quality` 0–100 range, document
  the `encode_rgb_with_stop` cancellation API — found by insulated-developer test. The
  untyped `encode_rgb` example let an external developer guess `usize` for the dimensions
  (compile error vs the actual `u32`); the README also surfaced no way to pass a
  cancellation token despite the `enough` dependency. Added explicit parameter signatures,
  a "Cancellation (servers)" subsection covering `Unstoppable` (no-op) and
  `almost-enough`'s `Stopper` (real cancel → `Error::Cancelled`/`Error::TimedOut`), and a
  "Resource limits" subsection documenting the existing `Limits` API (TBD)
- CI clippy break from `wide` 1.5.0 deprecating the `CmpEq` trait: dropped the
  now-unused trait imports in `entropy.rs`/`fast_entropy.rs` (`simd_eq` is an
  inherent method) and raised the `wide` minimum to 1.5.0 to match (TBD)

### Changed
- Version bumped 0.9.2 → 0.10.0 (the leading non-zero component, per the 0.x
  semver rule) because the `#[non_exhaustive]` additions above are genuine,
  unavoidable breaks. Release prep only — nothing published.
- deps: migrate to published zencodec 0.1.24 estimate API; drop the temporary
  `[patch.crates-io] zencodec = { git, rev = "0f71295" }` pin (the `estimate` API
  is now on crates.io). The `estimate_encode_resources` mapping in `src/codec.rs`
  follows the refined `ResourceEstimate` API: `ResourceEstimate::new(peak, wall_ms as u64)`
  (`wall_ms` is now `u64`, was `f32`), `.with_peak_max(max)` (replaces the dropped
  `.with_peak_range(min, max)`), and the `.with_output_bytes(..)` call is gone.
- Removed `tests/*.rs` and `benches/**` from the published crate `include` list — downstream consumers don't need test/bench source; local `cargo test`/`cargo bench` are unaffected (TBD)

## [0.9.2] - 2026-04-17

### Added
- **RGBX8 descriptor in zencodec dispatch** — `RGBX8_SRGB` added to `ENCODE_DESCRIPTORS` alongside `RGBA8_SRGB`, routing through `encode_rgba_with_stop` since mozjpeg reads 4 bytes per pixel and ignores byte 3 regardless of whether it's alpha or padding (ed47868)
  - Handled in both the one-shot encode path and the `push_rows` / `finish` streaming path
  - Tests confirm RGBX produces byte-identical output to RGBA and to RGB when colour bytes match

### Changed
- Routed all README badges through shields.io with `?style=flat-square` for consistent sizing (9f10ab2)
- Bump zencodec to 0.1.19

### Fixed
- `fast_color` doctest in `src/encode.rs` now passes `Preset::default()` to `Encoder::new()` to match the current API signature (9f10ab2)

## [0.9.1] - 2026-04-14

### Added
- **RGBA8 encoding** — Native 4-channel input support without intermediate RGB buffer (7a55b85, 6f0ffcc)
  - `Encoder::encode_rgba()`, `encode_rgba_with_stop()`, `encode_rgba_to_writer()`
  - `color::convert_rgba_to_ycbcr_c_compat()` — direct RGBA→YCbCr, alpha ignored
  - For BGRA input, swizzle to RGBA first with `garb::bytes::bgra_to_rgba_inplace`
- **zencodec RGBA8 support** — `RGBA8_SRGB` added to supported encode descriptors (d5d60ab, 06c5e4b)
  - `encode()` routes to native RGBA path based on pixel descriptor
  - `encode_srgba8()` uses native RGBA path for contiguous data, `garb::rgba_to_rgb_strided` for strided
  - `push_rows()` / `finish()` handle RGB8, RGBA8, and GRAY8
- **garb dependency** (optional, via `zencodec` feature) for SIMD-optimized pixel format conversions

### Changed
- Swapped `yuv` crate for `zenyuv` in the `fast-yuv` path (2667a98) — internal Imazen crate, same 15-bit fixed-point BT.601 output, enables future Sharp YUV opt-in
- Refactored `encode_rgb_to_writer` to share downsample+MCU+encode pipeline via `encode_ycbcr_planes_to_writer` helper (6f0ffcc)

## [0.8.0] - 2026-02-08

### Added
- **ARM NEON SIMD support** — Safe SIMD implementation for aarch64 using archmage
  - Automatic runtime detection and dispatch
  - Byte-identical output to scalar implementation
  - Zero unsafe code
- **100% safe Rust** — Achieved `#![forbid(unsafe_code)]` with no exceptions
  - Uses archmage 0.5 for safe SIMD intrinsics
  - Uses safe_unaligned_simd 0.2.4 for safe load/store operations
- **CI coverage for ARM platforms** — Tests on native arm64 runners plus QEMU for aarch64, armv7, and i686
- **WASM support** — Builds successfully for wasm32-wasip1 with SIMD128

### Changed
- Updated to archmage 0.5 (from 0.4)
- Updated to safe_unaligned_simd 0.2.4 (from 0.2.3)
- Trellis encoding is now **6% faster** than C mozjpeg (was 7%, updated measurements)
- CI now tests 15 platform configurations including ARM and WASM

### Fixed
- Conditional compilation for forbid(unsafe_code) when mozjpeg-sys-config feature is enabled
- wasm32 unused import warnings

## [0.7.0] - 2026-02-02

### Added
- **`fast_color(bool)`** - Ergonomic API for color conversion mode
  - `fast_color(true)` — ~40% faster RGB→YCbCr using `yuv` crate (±1 rounding vs C)
  - `fast_color(false)` — exact C mozjpeg parity, bytewise identical output (default)
- **Byte-exact C mozjpeg parity** — Baseline and Progressive modes now produce identical output to C mozjpeg (0.00% file size delta)
- **AVX2-accelerated C-compatible color conversion** — 3.6 Gpix/s, exact match to C mozjpeg's `jccolor.c`

### Changed
- Default color conversion now produces **byte-exact** output matching C mozjpeg
- `kodak_dir()` now returns the actual Kodak corpus directory (was aliasing `cid22_dir()`)
- With trellis enabled, Rust produces **smaller files** than C mozjpeg (-0.05% to -0.47%)
- Trellis encoding is now **7% faster** than C mozjpeg

### Deprecated
- `c_compat_color(bool)` — use `fast_color(bool)` instead (clearer semantics)

## [0.6.0] - 2026-02-02

### Added
- **`imgref` feature (default)** - Type-safe encoding with `encode_imgref()` accepting `ImgRef<P>` directly
  - Supports `RGB<u8>`, `RGBA<u8>` (alpha discarded), `Gray<u8>`, `[u8; 3]`, `[u8; 4]`, `u8`
  - Automatic stride handling for subimages
  - No dimension mix-ups (width/height baked into type)
- **Strided encoding** - `encode_rgb_strided()` and `encode_gray_strided()` for:
  - Memory-aligned buffers (e.g., 64-byte aligned rows)
  - Cropping without copy (point into larger buffer)
  - GPU texture formats with padding
- **`EncodeablePixel` trait** - Implement for custom pixel types
- **`Error::InvalidStride`** - New error variant for stride validation

### Changed
- `imgref` and `rgb` crates are now default dependencies (can be disabled with `default-features = false`)

## [0.5.5] - 2026-02-01

### Changed
- Recommend `mozjpeg` crate for users who need both encoding and decoding

## [0.5.4] - 2026-01-13

### Fixed
- Clippy warnings in benchmarks and examples

### Changed
- Removed all unsafe from SIMD modules (now uses safe wrappers)

## [0.5.3] - 2026-01-10

### Changed
- Migrated from archmage 0.1 to 0.4 with safe_unaligned_simd

## [0.5.1] - 2026-01-08

### Fixed
- Scan optimizer parity improvements with C mozjpeg

## [0.5.0] - 2026-01-05

### Added
- Improved scan optimization algorithm
- Better progressive scan selection

### Fixed
- optimize_scans parity with C mozjpeg (now within ±0.4%)

## [0.4.1] - 2025-01-03

### Added
- **`encode_ycbcr_planar_strided()`** - Encode strided YCbCr data without extra copies. Accepts separate stride for each plane.

## [0.4.0] - 2025-01-03

### Added
- **`encode_ycbcr_planar()`** - Encode pre-converted planar YCbCr data directly, bypassing RGB-to-YCbCr conversion. Supports all subsampling modes (4:4:4, 4:2:2, 4:2:0).
- **`CMozjpeg::encode_ycbcr_planar()`** - Same capability for C mozjpeg wrapper
- **Decoder round-trip validation** - CI now validates encoded JPEGs against multiple decoders

### Changed
- **`configure_sys()` renamed to `to_c_mozjpeg()`** - Clearer naming for C mozjpeg interop
- `sys-local` is now an optional dev dependency gated by feature flag

## [0.3.0] - 2025-01-02

### Breaking Changes
- **`Encoder::new()` now requires a `Preset` argument** - Explicit preset selection replaces the previous boolean progressive parameter
- Crate renamed from `mozjpeg-oxide` to `mozjpeg-rs`

### Added
- **Preset enum** with four encoding modes:
  - `BaselineFastest` - No optimizations, maximum speed
  - `BaselineBalanced` - Baseline with trellis + Huffman optimization
  - `ProgressiveBalanced` - Progressive with optimizations (default)
  - `ProgressiveSmallest` - Maximum compression with optimize_scans
- **`mozjpeg-sys-config` feature** - Configure a C mozjpeg encoder from Rust `Encoder` settings via `Encoder::configure_sys()`
- **Smoothing filter** - `.smoothing(0-100)` for noise reduction on dithered images
- **Robidoux quant table alias** - `QuantTableIdx::Robidoux` (alias for MssimTuned)
- **CLI-style method names** - `.quant_method()`, `.dct_method()` aliases
- **Grayscale progressive JPEG support**
- **Trellis speed optimization** - Adaptive search limiting for high-entropy blocks
- **EOB cross-block optimization** - Opt-in via `TrellisConfig::eob_optimization(true)`

### Fixed
- **AC refinement ZRL encoding** - Fixed decoder errors on 8/24 test corpus images with successive approximation
- Progressive encoding now works correctly for all image sizes including non-MCU-aligned dimensions

### Changed
- Public API cleanup: internal modules now hidden with `#[doc(hidden)]`
- SIMD: `multiversion` is now the default (safe autovectorization)
- SIMD: Hand-written AVX2 intrinsics available via `simd-intrinsics` feature
- Encoder settings matrix added to README

## [0.2.5] - 2024-12-30

### Fixed
- Example `test_refine.rs` used wrong crate name

## [0.2.4] - 2024-12-29

### Added
- Grayscale progressive JPEG support
- Trellis speed optimization (`speed_level`)

## [0.2.3] - 2024-12-28

### Fixed
- AC refinement ZRL loop must run for both `temp>1` and `temp==1` cases
- Bytewise parity analysis documentation

## [0.2.2] - 2024-12-27

### Fixed
- Match C mozjpeg progressive encoding defaults exactly
- Per-scan Huffman tables for all progressive modes

## [0.1.0] - 2024-12-27

### Added
- Initial release of mozjpeg-rs
- Pure Rust JPEG encoder based on Mozilla's mozjpeg
- **Trellis quantization** - Rate-distortion optimized AC and DC coefficient selection
- **Progressive JPEG encoding** - Multi-scan with DC-first, AC-band progression
- **Huffman optimization** - 2-pass encoding for optimal entropy coding
- **Overshoot deringing** - Reduces ringing artifacts near hard edges
- **Chroma subsampling** - 4:4:4, 4:2:2, 4:2:0, 4:4:0 modes
- **Quality presets** - `Encoder::new()`, `Encoder::max_compression()`, `Encoder::fastest()`
- **Optimize scans** - Tries multiple scan configurations for progressive mode
- SIMD acceleration via `multiversion` crate (AVX2, SSE4.1, NEON)
- Runtime CPU feature detection and dispatch
- Comprehensive test suite (177+ tests)
- FFI validation against C mozjpeg
- Multi-platform CI (Linux, macOS, Windows on x64 and ARM64)

### Performance
- Trellis mode: Rust is ~10% faster than C mozjpeg
- With matching settings, produces files 2% smaller than C mozjpeg
- AVX2 intrinsics provide additional ~15% DCT speedup (opt-in feature)

### Compatibility
- MSRV: Rust 1.89.0
- Platforms: Linux, macOS, Windows (x64 and ARM64)
- Output compatible with all standard JPEG decoders

[0.10.0]: https://github.com/imazen/mozjpeg-rs/compare/v0.9.2...v0.10.0
[0.9.2]: https://github.com/imazen/mozjpeg-rs/compare/v0.9.1...v0.9.2
[0.9.1]: https://github.com/imazen/mozjpeg-rs/compare/v0.9.0...v0.9.1
[0.6.0]: https://github.com/imazen/mozjpeg-rs/compare/v0.5.5...v0.6.0
[0.5.5]: https://github.com/imazen/mozjpeg-rs/compare/v0.5.4...v0.5.5
[0.5.4]: https://github.com/imazen/mozjpeg-rs/compare/v0.5.3...v0.5.4
[0.5.3]: https://github.com/imazen/mozjpeg-rs/compare/v0.5.1...v0.5.3
[0.5.1]: https://github.com/imazen/mozjpeg-rs/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/imazen/mozjpeg-rs/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/imazen/mozjpeg-rs/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/imazen/mozjpeg-rs/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/imazen/mozjpeg-rs/compare/v0.2.5...v0.3.0
[0.2.5]: https://github.com/imazen/mozjpeg-rs/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/imazen/mozjpeg-rs/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/imazen/mozjpeg-rs/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/imazen/mozjpeg-rs/compare/v0.1.0...v0.2.2
[0.1.0]: https://github.com/imazen/mozjpeg-rs/releases/tag/v0.1.0
