//! Hardware-accelerated video scrubbing for SoundKit.
//!
//! Keeps `soundkit-video` strictly `#![forbid(unsafe_code)]` by isolating
//! OS GPU driver boundaries here:
//! - [`scrub`]: 100% safe-Rust (`#![forbid(unsafe_code)]`) scrubbing planner,
//!   strict-FIFO GPU surface ring (`HwSurfacePool`), and `SeekPrerollFilter`
//!   integration that drops non-reference packets before they ever reach the GPU.
//! - [`videotoolbox`] (`macos`): direct pure-Rust Apple VideoToolbox FFI
//!   (`VTDecompressionSession` + `kVTDecodeFrame_DoNotOutputFrame` preroll).
//! - [`d3d11va`]: portable DXVA/D3D11VA ABI types + strict-FIFO `Texture2D`
//!   array surface ring + native Windows COM driver backend (`windows`).

pub mod d3d11va;
pub mod scrub;
#[cfg(target_os = "macos")]
pub mod videotoolbox;

pub use d3d11va::{D3D11SurfaceRing, DxvaProfileGuid};
pub use scrub::{
    HwCodec, HwDecodeRequest, HwDecodedSurface, HwDecoderBackend, HwPixelFormat, HwScrubSession,
    HwSessionConfig, HwSurfacePool, ScrubStats,
};
#[cfg(target_os = "macos")]
pub use videotoolbox::VideoToolboxBackend;
#[cfg(target_os = "windows")]
pub use d3d11va::D3D11VaBackend;
