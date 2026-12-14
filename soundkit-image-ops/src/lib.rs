//! Pure-Rust typed image processing pipeline (replacing PIL/Pillow scripts).

pub mod image_ops;

pub use image_ops::{
    ImageFit, ImageInfo, ImageOp, ImageOpResult, ImageOutputFormat, build_contact_sheet,
    image_info, run_image_ops,
};

use serde_json::{Value, json};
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
pub fn tool_spec() -> Value {
    json!({
        "name": "image_ops",
        "description": "Inspect, resize, crop, rotate, flip, color-adjust, convert, composite, thumbnail, or build contact sheets from images natively in Rust.",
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
                                    "convert", "thumbnail", "composite", "contact_sheet"
                                ]
                            }
                        }
                    }
                }
            }
        }
    })
}

#[cfg(test)]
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

    #[test]
    fn tool_spec_has_image_ops_name() {
        assert_eq!(tool_spec()["name"], "image_ops");
    }
}
