//! Pure-Rust image processing pipeline, linear-light print/dither FX, and OKLab
//! perceptual palette extraction.

#[cfg(feature = "pipeline")]
pub mod image_ops;
#[cfg(feature = "print-fx")]
pub mod print_fx;
#[cfg(feature = "tones")]
pub mod tones;

#[cfg(all(feature = "pipeline", feature = "tones"))]
pub use image_ops::extract_tones;
#[cfg(feature = "pipeline")]
pub use image_ops::{
    ImageFit, ImageInfo, ImageOp, ImageOpResult, ImageOutputFormat, build_contact_sheet,
    image_info, run_image_ops,
};
#[cfg(feature = "print-fx")]
pub use print_fx::{
    GPU_MAX_INKS, PaperPlan, PrintEffectPlan, PrintInk, Raster, apply_channel_lut, apply_plans,
    gpu_params_from_plans, linear_to_srgb_u8, srgb_to_linear_lut,
};

use thiserror::Error;

/// Error returned by image decoding, transformation, or encoding operations.
#[derive(Debug, Error)]
pub enum ImageError {
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("image error: {0}")]
    Image(String),
}

/// Typed JSON-schema tool specification for AI agent tool callers.
#[cfg(feature = "pipeline")]
pub fn tool_spec() -> serde_json::Value {
    serde_json::json!({
        "name": "image_ops",
        "description": "Inspect, resize, crop, rotate, flip, linear-light color-adjust, apply print/dither FX, convert, composite, thumbnail, or build contact sheets from images natively in Rust.",
        "input_schema": {
            "type": "object",
            "required": ["ops"],
            "properties": {
                "path": { "type": "string" },
                "ops": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["op"],
                        "properties": {
                            "op": {
                                "type": "string",
                                "enum": [
                                    "info", "resize", "crop", "rotate",
                                    "flip_horizontal", "flip_vertical",
                                    "grayscale", "brighten", "contrast",
                                    "convert", "thumbnail", "composite", "contact_sheet",
                                    "print_fx"
                                ]
                            }
                        }
                    }
                }
            }
        }
    })
}

#[cfg(all(test, feature = "pipeline"))]
mod tests {
    use super::*;
    use image::{DynamicImage, Rgba, RgbaImage};

    fn sample_png(w: u32, h: u32, color: [u8; 4]) -> Vec<u8> {
        let img = RgbaImage::from_pixel(w, h, Rgba(color));
        let res = run_image_ops(
            &{
                let mut buf = Vec::new();
                let mut enc = png::Encoder::new(&mut buf, w, h);
                enc.set_color(png::ColorType::Rgba);
                enc.set_depth(png::BitDepth::Eight);
                enc.write_header()
                    .unwrap()
                    .write_image_data(img.as_raw())
                    .unwrap();
                buf
            },
            &[ImageOp::Info],
        )
        .unwrap();
        let _ = DynamicImage::ImageRgba8(img);
        res.bytes
    }

    #[test]
    fn image_ops_pipeline_and_contact_sheet() {
        let red = sample_png(120, 80, [220, 40, 40, 255]);
        let blue = sample_png(40, 40, [40, 80, 220, 200]);

        let out = run_image_ops(
            &red,
            &[
                ImageOp::Resize {
                    width: 100,
                    height: 100,
                    fit: ImageFit::Cover,
                },
                ImageOp::Rotate { degrees: 90 },
                ImageOp::FlipHorizontal,
                ImageOp::Brighten { value: 10 },
                ImageOp::Contrast { value: 5.0 },
                ImageOp::Composite {
                    overlay_bytes: Some(blue.clone()),
                    overlay_base64: None,
                    x: 10,
                    y: 10,
                },
                ImageOp::Crop {
                    x: 0,
                    y: 0,
                    width: 80,
                    height: 60,
                },
                ImageOp::Convert {
                    format: ImageOutputFormat::Jpeg,
                    quality: Some(85),
                },
            ],
        )
        .expect("pipeline");
        assert_eq!(out.info.width, 80);
        assert_eq!(out.info.height, 60);
        assert_eq!(out.info.format, "jpeg");
        assert_eq!(&out.bytes[..2], &[0xFF, 0xD8]);

        let sheet = build_contact_sheet(&[red, blue], 2, 64, 64, 8).expect("contact_sheet");
        let info = image_info(&sheet).expect("sheet info");
        assert_eq!(info.width, 2 * 64 + 3 * 8);
        assert_eq!(info.height, 64 + 2 * 8);
    }

    #[cfg(feature = "print-fx")]
    #[test]
    fn image_ops_print_fx_and_linear_grayscale() {
        let red = sample_png(32, 32, [220, 40, 40, 255]);
        let out = run_image_ops(
            &red,
            &[
                ImageOp::Grayscale,
                ImageOp::PrintFx {
                    paper: Some(PaperPlan {
                        amount: 0.6,
                        grain: 0.4,
                        variation: 0.2,
                        soften: 0.0,
                        brighten: 0.05,
                    }),
                    print: Some(PrintEffectPlan {
                        mode: std::borrow::Cow::Borrowed("dither"),
                        amount: 1.0,
                        contrast: 1.0,
                        ..Default::default()
                    }),
                    seed: 42,
                },
            ],
        )
        .expect("print_fx pipeline");
        assert_eq!(out.info.width, 32);
        assert_eq!(out.info.height, 32);
    }

    #[cfg(feature = "tones")]
    #[test]
    fn extract_tones_reads_oklab_palette_from_png() {
        let teal = sample_png(64, 64, [24, 168, 156, 255]);
        let reading = extract_tones(&teal, &tones::ToneSettings::default()).expect("extract_tones");
        assert!(
            !reading.tones.is_empty(),
            "expected at least one dominant tone"
        );
    }

    #[test]
    fn tool_spec_has_image_ops_name() {
        assert_eq!(tool_spec()["name"], "image_ops");
    }
}
