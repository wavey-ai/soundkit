//! Typed high-performance image processing pipeline (replacing PIL/Pillow scripts).

use crate::ImageError;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use fast_image_resize::{FilterType as FirFilter, ResizeAlg, ResizeOptions, Resizer};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::{self, FilterType};
use image::{DynamicImage, GenericImageView, ImageFormat, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use std::io::Cursor;

/// Fit behavior for [`ImageOp::Resize`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageFit {
    #[default]
    Contain,
    Cover,
    Exact,
}

/// Output image encoding format.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageOutputFormat {
    #[default]
    Png,
    Jpeg,
    Webp,
    Tiff,
    Bmp,
}

/// Inspected metadata for an image buffer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageInfo {
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub color_type: String,
    pub aspect_ratio: f64,
    pub bytes: usize,
}

/// A single typed image transformation operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ImageOp {
    Info,
    Resize {
        width: u32,
        height: u32,
        #[serde(default)]
        fit: ImageFit,
    },
    Crop {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    Rotate {
        degrees: u16,
    },
    FlipHorizontal,
    FlipVertical,
    Grayscale,
    Brighten {
        value: i32,
    },
    Contrast {
        value: f32,
    },
    Convert {
        format: ImageOutputFormat,
        #[serde(default)]
        quality: Option<u8>,
    },
    Thumbnail {
        max_dim: u32,
    },
    Composite {
        #[serde(default)]
        overlay_bytes: Option<Vec<u8>>,
        #[serde(default)]
        overlay_base64: Option<String>,
        x: i64,
        y: i64,
    },
    ContactSheet {
        #[serde(default)]
        images: Vec<Vec<u8>>,
        #[serde(default)]
        images_base64: Vec<String>,
        cols: u32,
        thumb_w: u32,
        thumb_h: u32,
        #[serde(default = "default_padding")]
        padding: u32,
    },
    #[cfg(feature = "print-fx")]
    PrintFx {
        #[serde(default)]
        paper: Option<crate::print_fx::PaperPlan>,
        #[serde(default)]
        print: Option<crate::print_fx::PrintEffectPlan>,
        #[serde(default = "default_seed")]
        seed: u32,
    },
}

fn default_padding() -> u32 {
    8
}

#[cfg(feature = "print-fx")]
fn default_seed() -> u32 {
    1
}

/// Result returned by [`run_image_ops`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageOpResult {
    pub info: ImageInfo,
    pub bytes: Vec<u8>,
}

#[inline]
fn is_gif(input: &[u8]) -> bool {
    input.len() >= 6 && (&input[..6] == b"GIF87a" || &input[..6] == b"GIF89a")
}

/// Decode an image buffer, routing GIFs through our owned zero-`unsafe` `soundkit-gif`.
fn decode_image_from_memory(input: &[u8]) -> Result<DynamicImage, ImageError> {
    if is_gif(input) {
        let index = soundkit_gif::GifIndex::parse(input)
            .map_err(|e| ImageError::Image(format!("GIF parse failed: {e}")))?;
        let first = index
            .frames
            .first()
            .ok_or_else(|| ImageError::Image("GIF contains no frames".into()))?;
        let mut decoder = soundkit_gif::GifCanvasDecoder::new(index.width, index.height);
        decoder
            .decode_frame(&index, first)
            .map_err(|e| ImageError::Image(format!("GIF decode failed: {e}")))?;
        let bgra = decoder.canvas_bytes();
        let mut rgba = vec![0u8; bgra.len()];
        for (dst, src) in rgba.chunks_exact_mut(4).zip(bgra.chunks_exact(4)) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
            dst[3] = src[3];
        }
        let img = RgbaImage::from_raw(u32::from(index.width), u32::from(index.height), rgba)
            .ok_or_else(|| ImageError::Image("GIF buffer size mismatch".into()))?;
        return Ok(DynamicImage::ImageRgba8(img));
    }
    image::load_from_memory(input).map_err(|e| ImageError::Image(format!("decode failed: {e}")))
}

/// Inspect an image buffer without re-encoding.
pub fn image_info(input: &[u8]) -> Result<ImageInfo, ImageError> {
    if is_gif(input) {
        let index = soundkit_gif::GifIndex::parse(input)
            .map_err(|e| ImageError::Image(format!("GIF parse failed: {e}")))?;
        let w = u32::from(index.width);
        let h = u32::from(index.height);
        return Ok(ImageInfo {
            width: w,
            height: h,
            format: "gif".into(),
            color_type: "Rgba8".into(),
            aspect_ratio: if h > 0 {
                f64::from(w) / f64::from(h)
            } else {
                0.0
            },
            bytes: input.len(),
        });
    }
    let format = image::guess_format(input)
        .map(|f| format!("{f:?}").to_lowercase())
        .unwrap_or_else(|_| "unknown".into());
    let img = decode_image_from_memory(input)?;
    let (w, h) = img.dimensions();
    Ok(ImageInfo {
        width: w,
        height: h,
        format,
        color_type: format!("{:?}", img.color()),
        aspect_ratio: if h > 0 {
            f64::from(w) / f64::from(h)
        } else {
            0.0
        },
        bytes: input.len(),
    })
}

/// Execute an ordered pipeline of [`ImageOp`]s on an input image buffer.
pub fn run_image_ops(input: &[u8], ops: &[ImageOp]) -> Result<ImageOpResult, ImageError> {
    // Handle standalone ContactSheet even if input is empty
    if let [
        ImageOp::ContactSheet {
            images,
            images_base64,
            cols,
            thumb_w,
            thumb_h,
            padding,
        },
    ] = ops
    {
        let mut all_imgs = images.clone();
        for b64 in images_base64 {
            let decoded = BASE64
                .decode(b64.trim())
                .map_err(|e| ImageError::Image(format!("invalid base64: {e}")))?;
            all_imgs.push(decoded);
        }
        let sheet_bytes = build_contact_sheet(&all_imgs, *cols, *thumb_w, *thumb_h, *padding)?;
        let info = image_info(&sheet_bytes)?;
        return Ok(ImageOpResult {
            info,
            bytes: sheet_bytes,
        });
    }

    if ops.len() == 1 && matches!(ops[0], ImageOp::Info) {
        let info = image_info(input)?;
        return Ok(ImageOpResult {
            info,
            bytes: input.to_vec(),
        });
    }

    let guessed = image::guess_format(input).ok();
    let mut img = decode_image_from_memory(input)?;
    let mut out_format = match guessed {
        Some(ImageFormat::Jpeg) => ImageOutputFormat::Jpeg,
        Some(ImageFormat::WebP) => ImageOutputFormat::Webp,
        Some(ImageFormat::Tiff) => ImageOutputFormat::Tiff,
        Some(ImageFormat::Bmp) => ImageOutputFormat::Bmp,
        _ => ImageOutputFormat::Png,
    };
    let mut quality: Option<u8> = None;

    for op in ops {
        match op {
            ImageOp::Info => {}
            ImageOp::Resize { width, height, fit } => {
                if *width == 0 || *height == 0 {
                    return Err(ImageError::InvalidInput(
                        "resize width and height must be > 0".into(),
                    ));
                }
                img = resize_with_fit(img, *width, *height, *fit);
            }
            ImageOp::Crop {
                x,
                y,
                width,
                height,
            } => {
                let (iw, ih) = img.dimensions();
                if *width == 0 || *height == 0 || *x >= iw || *y >= ih {
                    return Err(ImageError::InvalidInput(format!(
                        "crop ({x},{y},{width},{height}) out of bounds for {iw}x{ih}"
                    )));
                }
                let cw = (*width).min(iw - *x);
                let ch = (*height).min(ih - *y);
                img = img.crop_imm(*x, *y, cw, ch);
            }
            ImageOp::Rotate { degrees } => {
                img = match degrees % 360 {
                    0 => img,
                    90 => img.rotate90(),
                    180 => img.rotate180(),
                    270 => img.rotate270(),
                    other => {
                        return Err(ImageError::InvalidInput(format!(
                            "rotate degrees must be 0, 90, 180, or 270 (got {other})"
                        )));
                    }
                };
            }
            ImageOp::FlipHorizontal => img = img.fliph(),
            ImageOp::FlipVertical => img = img.flipv(),
            ImageOp::Grayscale => img = linear_grayscale(&img),
            ImageOp::Brighten { value } => img = apply_linear_brighten(&img, *value),
            ImageOp::Contrast { value } => img = apply_linear_contrast(&img, *value),
            ImageOp::Convert { format, quality: q } => {
                out_format = *format;
                quality = *q;
            }
            ImageOp::Thumbnail { max_dim } => {
                if *max_dim == 0 {
                    return Err(ImageError::InvalidInput("max_dim must be > 0".into()));
                }
                let (w, h) = img.dimensions();
                if w > *max_dim || h > *max_dim {
                    img = resize_with_fit(img, *max_dim, *max_dim, ImageFit::Contain);
                }
            }
            ImageOp::Composite {
                overlay_bytes,
                overlay_base64,
                x,
                y,
            } => {
                let raw = if let Some(b) = overlay_bytes {
                    b.clone()
                } else if let Some(b64) = overlay_base64 {
                    BASE64
                        .decode(b64.trim())
                        .map_err(|e| ImageError::Image(format!("invalid overlay base64: {e}")))?
                } else {
                    return Err(ImageError::InvalidInput(
                        "composite requires overlay_bytes or overlay_base64".into(),
                    ));
                };
                let overlay = decode_image_from_memory(&raw)
                    .map_err(|e| ImageError::Image(format!("decode overlay failed: {e}")))?;
                let mut base = img.to_rgba8();
                imageops::overlay(&mut base, &overlay.to_rgba8(), *x, *y);
                img = DynamicImage::ImageRgba8(base);
            }
            ImageOp::ContactSheet {
                images,
                images_base64,
                cols,
                thumb_w,
                thumb_h,
                padding,
            } => {
                let mut all_imgs = images.clone();
                for b64 in images_base64 {
                    let decoded = BASE64
                        .decode(b64.trim())
                        .map_err(|e| ImageError::Image(format!("invalid base64: {e}")))?;
                    all_imgs.push(decoded);
                }
                let bytes = build_contact_sheet(&all_imgs, *cols, *thumb_w, *thumb_h, *padding)?;
                img = image::load_from_memory(&bytes)
                    .map_err(|e| ImageError::Image(e.to_string()))?;
            }
            #[cfg(feature = "print-fx")]
            ImageOp::PrintFx { paper, print, seed } => {
                let mut rgba = img.to_rgba8();
                let (w, h) = rgba.dimensions();
                let mut raster = crate::print_fx::Raster {
                    pixels: rgba.as_mut(),
                    width: w as usize,
                    height: h as usize,
                };
                crate::print_fx::apply_plans(&mut raster, paper.as_ref(), print.as_ref(), *seed);
                img = DynamicImage::ImageRgba8(rgba);
            }
        }
    }

    let encoded = encode_image(&img, out_format, quality)?;
    let (w, h) = img.dimensions();
    Ok(ImageOpResult {
        info: ImageInfo {
            width: w,
            height: h,
            format: format!("{out_format:?}").to_lowercase(),
            color_type: format!("{:?}", img.color()),
            aspect_ratio: if h > 0 {
                f64::from(w) / f64::from(h)
            } else {
                0.0
            },
            bytes: encoded.len(),
        },
        bytes: encoded,
    })
}

/// Build a grid contact sheet PNG from a slice of encoded image buffers.
pub fn build_contact_sheet(
    images: &[Vec<u8>],
    cols: u32,
    thumb_w: u32,
    thumb_h: u32,
    padding: u32,
) -> Result<Vec<u8>, ImageError> {
    if images.is_empty() {
        return Err(ImageError::InvalidInput(
            "contact sheet requires at least one image".into(),
        ));
    }
    if cols == 0 || thumb_w == 0 || thumb_h == 0 {
        return Err(ImageError::InvalidInput(
            "contact sheet cols, thumb_w, and thumb_h must be > 0".into(),
        ));
    }
    let rows = (images.len() as u32).div_ceil(cols);
    let sheet_w = cols * thumb_w + (cols + 1) * padding;
    let sheet_h = rows * thumb_h + (rows + 1) * padding;
    let mut canvas = RgbaImage::from_pixel(sheet_w, sheet_h, Rgba([255, 255, 255, 255]));

    for (idx, raw) in images.iter().enumerate() {
        let decoded = decode_image_from_memory(raw)
            .map_err(|e| ImageError::Image(format!("contact sheet image {idx}: {e}")))?;
        let fitted = resize_with_fit(decoded, thumb_w, thumb_h, ImageFit::Contain).to_rgba8();
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = padding + col * (thumb_w + padding) + (thumb_w - fitted.width()) / 2;
        let oy = padding + row * (thumb_h + padding) + (thumb_h - fitted.height()) / 2;
        imageops::overlay(&mut canvas, &fitted, i64::from(ox), i64::from(oy));
    }

    encode_image(
        &DynamicImage::ImageRgba8(canvas),
        ImageOutputFormat::Png,
        None,
    )
}

fn fast_resize_exact(img: DynamicImage, width: u32, height: u32) -> DynamicImage {
    if img.width() == width && img.height() == height {
        return img;
    }
    let mut target = DynamicImage::new(width, height, img.color());
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FirFilter::Lanczos3));
    match Resizer::new().resize(&img, &mut target, &options) {
        Ok(()) => target,
        Err(_) => img.resize_exact(width, height, FilterType::Lanczos3),
    }
}

fn resize_with_fit(img: DynamicImage, target_w: u32, target_h: u32, fit: ImageFit) -> DynamicImage {
    let (sw, sh) = img.dimensions();
    if sw == 0 || sh == 0 {
        return img;
    }
    match fit {
        ImageFit::Exact => fast_resize_exact(img, target_w, target_h),
        ImageFit::Contain => {
            let scale =
                (f64::from(target_w) / f64::from(sw)).min(f64::from(target_h) / f64::from(sh));
            let nw = (f64::from(sw) * scale).round().max(1.0) as u32;
            let nh = (f64::from(sh) * scale).round().max(1.0) as u32;
            fast_resize_exact(img, nw.min(target_w), nh.min(target_h))
        }
        ImageFit::Cover => {
            let scale =
                (f64::from(target_w) / f64::from(sw)).max(f64::from(target_h) / f64::from(sh));
            let nw = (f64::from(sw) * scale).round().max(f64::from(target_w)) as u32;
            let nh = (f64::from(sh) * scale).round().max(f64::from(target_h)) as u32;
            let resized = fast_resize_exact(img, nw, nh);
            let cx = (nw - target_w) / 2;
            let cy = (nh - target_h) / 2;
            resized.crop_imm(cx, cy, target_w, target_h)
        }
    }
}

fn encode_image(
    img: &DynamicImage,
    format: ImageOutputFormat,
    quality: Option<u8>,
) -> Result<Vec<u8>, ImageError> {
    let mut buf = Vec::new();
    match format {
        ImageOutputFormat::Png => {
            let rgba = img.to_rgba8();
            let mut encoder = png::Encoder::new(&mut buf, rgba.width(), rgba.height());
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder
                .write_header()
                .map_err(|e| ImageError::Image(format!("PNG header: {e}")))?;
            writer
                .write_image_data(rgba.as_raw())
                .map_err(|e| ImageError::Image(format!("PNG write: {e}")))?;
        }
        ImageOutputFormat::Jpeg => {
            let q = quality.unwrap_or(88).clamp(1, 100);
            let rgb = img.to_rgb8();
            let mut enc = JpegEncoder::new_with_quality(&mut buf, q);
            enc.encode_image(&rgb)
                .map_err(|e| ImageError::Image(format!("JPEG encode: {e}")))?;
        }
        ImageOutputFormat::Webp => {
            img.write_to(&mut Cursor::new(&mut buf), ImageFormat::WebP)
                .map_err(|e| ImageError::Image(format!("WebP encode: {e}")))?;
        }
        ImageOutputFormat::Tiff => {
            img.write_to(&mut Cursor::new(&mut buf), ImageFormat::Tiff)
                .map_err(|e| ImageError::Image(format!("TIFF encode: {e}")))?;
        }
        ImageOutputFormat::Bmp => {
            img.write_to(&mut Cursor::new(&mut buf), ImageFormat::Bmp)
                .map_err(|e| ImageError::Image(format!("BMP encode: {e}")))?;
        }
    }
    Ok(buf)
}

fn srgb_to_linear_table() -> [f64; 256] {
    let mut lut = [0.0; 256];
    for (i, entry) in lut.iter_mut().enumerate() {
        let s = i as f64 / 255.0;
        *entry = if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        };
    }
    lut
}

#[inline]
fn linear_to_srgb_byte(linear: f64) -> u8 {
    let l = linear.clamp(0.0, 1.0);
    let s = if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Convert an image to grayscale using exact linear-light Rec. 709 luminance while
/// preserving alpha.
fn linear_grayscale(img: &DynamicImage) -> DynamicImage {
    let lut = srgb_to_linear_table();
    let mut rgba = img.to_rgba8();
    for px in rgba.pixels_mut() {
        if px[3] == 0 {
            continue;
        }
        let lum = 0.2126 * lut[px[0] as usize]
            + 0.7152 * lut[px[1] as usize]
            + 0.0722 * lut[px[2] as usize];
        let g = linear_to_srgb_byte(lum);
        px[0] = g;
        px[1] = g;
        px[2] = g;
    }
    DynamicImage::ImageRgba8(rgba)
}

/// Adjust image brightness in linear light via a precomputed 256-entry LUT.
fn apply_linear_brighten(img: &DynamicImage, value: i32) -> DynamicImage {
    let lin = srgb_to_linear_table();
    let shift = f64::from(value) / 255.0;
    let mut lut = [0u8; 256];
    for i in 0..256 {
        lut[i] = linear_to_srgb_byte(lin[i] + shift);
    }
    apply_rgba_lut(img, &lut)
}

/// Adjust image contrast in linear light around perceptual middle gray (0.18) via a
/// precomputed 256-entry LUT.
fn apply_linear_contrast(img: &DynamicImage, value: f32) -> DynamicImage {
    let lin = srgb_to_linear_table();
    let factor = ((100.0 + f64::from(value)) / 100.0).max(0.0).powi(2);
    let mut lut = [0u8; 256];
    for i in 0..256 {
        let adjusted = 0.18 + (lin[i] - 0.18) * factor;
        lut[i] = linear_to_srgb_byte(adjusted);
    }
    apply_rgba_lut(img, &lut)
}

fn apply_rgba_lut(img: &DynamicImage, lut: &[u8; 256]) -> DynamicImage {
    let mut rgba = img.to_rgba8();
    for px in rgba.pixels_mut() {
        if px[3] == 0 {
            continue;
        }
        px[0] = lut[px[0] as usize];
        px[1] = lut[px[1] as usize];
        px[2] = lut[px[2] as usize];
    }
    DynamicImage::ImageRgba8(rgba)
}

/// Decode an encoded image buffer and extract its OKLab perceptual color reading.
#[cfg(feature = "tones")]
pub fn extract_tones(
    input: &[u8],
    settings: &crate::tones::ToneSettings,
) -> Result<crate::tones::RegionReading, ImageError> {
    let img = decode_image_from_memory(input)?;
    let (w, h) = img.dimensions();
    let side = w.min(h).clamp(1, crate::tones::TONE_SIDE);
    let square = if w == side && h == side {
        img.to_rgba8()
    } else {
        resize_with_fit(img, side, side, ImageFit::Cover).to_rgba8()
    };
    Ok(crate::tones::read_region(
        square.as_raw(),
        side,
        crate::tones::ToneRegion {
            inner: 0.0,
            outer: 1.0,
        },
        settings,
    ))
}
