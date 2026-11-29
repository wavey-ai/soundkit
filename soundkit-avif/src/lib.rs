//! Pure-Rust AVIF still-image encoder and decoder for native Rust and WebAssembly.
//!
//! Replaces Emscripten `jSquash` (`libaom`) and `libavif` + CMake with:
//! - `rav1e` (pure Rust, zero asm) for 8/10/12-bit AV1 still-image encoding
//! - `rusty_av1d` (pure Rust, zero asm) for 8/10/12-bit AV1 decoding
//! - SoundKit's own ISOBMFF/MIAF container muxer and bounded parser.

#[cfg(feature = "decode")]
pub mod decode;
#[cfg(feature = "encode")]
pub mod encode;
pub mod mux;

#[cfg(feature = "decode")]
pub use decode::{decode_avif, DecodedAvif};
#[cfg(feature = "encode")]
pub use encode::{
    avif_q63_to_rav1e, encode_avif_u16, encode_avif_u8, quality_to_rav1e_quantizer, EncodeOptions,
    Subsample,
};
#[cfg(feature = "decode")]
pub use soundkit_heif::color::PixelBuffer;

#[cfg(all(target_arch = "wasm32", feature = "encode"))]
mod wasm_encode {
    use super::{
        avif_q63_to_rav1e, encode_avif_u16, encode_avif_u8, quality_to_rav1e_quantizer,
        EncodeOptions, Subsample,
    };
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen(js_name = encodeAvifU8)]
    #[allow(clippy::too_many_arguments)]
    pub fn wasm_encode_avif_u8(
        rgba: &[u8],
        width: u32,
        height: u32,
        bit_depth: u8,
        subsample: u8,
        quality: f32,
        quality_alpha: f32,
        speed: u8,
        lossless: bool,
        primaries: u16,
        transfer: u16,
        matrix: u16,
    ) -> Result<Vec<u8>, JsValue> {
        let q = if lossless { 0 } else { quality_to_rav1e_quantizer(quality) };
        let qa = if lossless {
            0
        } else if quality_alpha >= 0.0 {
            quality_to_rav1e_quantizer(quality_alpha)
        } else {
            q
        };
        let opts = EncodeOptions {
            width: width as usize,
            height: height as usize,
            bit_depth,
            subsample: Subsample::from_code(subsample),
            quantizer: q,
            alpha_quantizer: qa,
            speed,
            encode_alpha: true,
            color_primaries: primaries,
            transfer,
            matrix,
        };
        encode_avif_u8(rgba, opts).map_err(|e| JsValue::from_str(&e))
    }

    #[wasm_bindgen(js_name = encodeAvifU16)]
    #[allow(clippy::too_many_arguments)]
    pub fn wasm_encode_avif_u16(
        rgba: &[u16],
        width: u32,
        height: u32,
        bit_depth: u8,
        subsample: u8,
        quality: f32,
        quality_alpha: f32,
        speed: u8,
        lossless: bool,
        primaries: u16,
        transfer: u16,
        matrix: u16,
    ) -> Result<Vec<u8>, JsValue> {
        let q = if lossless { 0 } else { quality_to_rav1e_quantizer(quality) };
        let qa = if lossless {
            0
        } else if quality_alpha >= 0.0 {
            quality_to_rav1e_quantizer(quality_alpha)
        } else {
            q
        };
        let opts = EncodeOptions {
            width: width as usize,
            height: height as usize,
            bit_depth,
            subsample: Subsample::from_code(subsample),
            quantizer: q,
            alpha_quantizer: qa,
            speed,
            encode_alpha: true,
            color_primaries: primaries,
            transfer,
            matrix,
        };
        encode_avif_u16(rgba, opts).map_err(|e| JsValue::from_str(&e))
    }

    #[wasm_bindgen(js_name = encodeAvifQuantizer)]
    #[allow(clippy::too_many_arguments)]
    pub fn wasm_encode_avif_quantizer(
        rgba: &[u8],
        width: u32,
        height: u32,
        quantizer: u8,
        speed: u8,
        monochrome: bool,
        bit_depth: u8,
    ) -> Result<Vec<u8>, JsValue> {
        let q = avif_q63_to_rav1e(quantizer);
        let opts = EncodeOptions {
            width: width as usize,
            height: height as usize,
            bit_depth,
            subsample: if monochrome {
                Subsample::Cs400
            } else {
                Subsample::Cs444
            },
            quantizer: q,
            alpha_quantizer: q,
            speed,
            encode_alpha: false,
            color_primaries: 1,
            transfer: 13,
            matrix: 6,
        };
        encode_avif_u8(rgba, opts).map_err(|e| JsValue::from_str(&e))
    }
}

#[cfg(all(target_arch = "wasm32", feature = "decode"))]
mod wasm_decode {
    use super::{decode_avif, PixelBuffer};
    use js_sys::{Object, Reflect, Uint16Array, Uint8ClampedArray};
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen(js_name = decodeAvif)]
    pub fn wasm_decode_avif(bytes: &[u8], bit_depth: u8) -> Result<JsValue, JsValue> {
        let decoded = decode_avif(bytes, Some(bit_depth)).map_err(|e| JsValue::from_str(&e))?;
        let obj = Object::new();
        let set = |k: &str, v: JsValue| -> Result<(), JsValue> {
            Reflect::set(&obj, &JsValue::from_str(k), &v).map(|_| ())
        };
        set("width", JsValue::from(decoded.width))?;
        set("height", JsValue::from(decoded.height))?;
        set("bitDepth", JsValue::from(decoded.bit_depth))?;
        let data_js: JsValue = match decoded.pixels {
            PixelBuffer::U8(v) => {
                let arr = Uint8ClampedArray::new_with_length(v.len() as u32);
                arr.copy_from(&v);
                arr.into()
            }
            PixelBuffer::U16(v) => {
                let arr = Uint16Array::new_with_length(v.len() as u32);
                arr.copy_from(&v);
                arr.into()
            }
        };
        set("data", data_js)?;
        Ok(obj.into())
    }
}

#[cfg(all(test, feature = "encode", feature = "decode"))]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_8bit_rgba_with_alpha() {
        let (w, h) = (32, 24);
        let mut rgba = vec![0u8; w * h * 4];
        for i in 0..w * h {
            let p = i * 4;
            rgba[p] = 153;
            rgba[p + 1] = 77;
            rgba[p + 2] = 38;
            rgba[p + 3] = if i % w < 8 { 0 } else { 255 };
        }
        let avif = encode_avif_u8(
            &rgba,
            EncodeOptions {
                width: w,
                height: h,
                bit_depth: 8,
                subsample: Subsample::Cs444,
                quantizer: quality_to_rav1e_quantizer(90.0),
                alpha_quantizer: quality_to_rav1e_quantizer(90.0),
                speed: 8,
                encode_alpha: true,
                color_primaries: 2,
                transfer: 2,
                matrix: 6,
            },
        )
        .expect("encode 8-bit AVIF");
        let dec = decode_avif(&avif, Some(8)).expect("decode 8-bit AVIF");
        assert_eq!((dec.width, dec.height, dec.bit_depth), (32, 24, 8));
        let PixelBuffer::U8(out) = dec.pixels else {
            panic!("expected u8 pixels");
        };
        assert_eq!(out[3], 0);
        let at = (12 * w + 20) * 4;
        assert_eq!(out[at + 3], 255);
        for c in 0..3 {
            assert!((out[at + c] as i32 - rgba[at + c] as i32).abs() < 8);
        }
    }

    #[test]
    fn roundtrips_10bit_444_srgb_and_monochrome() {
        let (w, h) = (32, 24);
        let mut rgba = vec![0u16; w * h * 4];
        for i in 0..w * h {
            let p = i * 4;
            rgba[p] = 614;
            rgba[p + 1] = 307;
            rgba[p + 2] = 153;
            rgba[p + 3] = if i % w < 8 { 0 } else { 1023 };
        }
        let avif = encode_avif_u16(
            &rgba,
            EncodeOptions {
                width: w,
                height: h,
                bit_depth: 10,
                subsample: Subsample::Cs444,
                quantizer: quality_to_rav1e_quantizer(90.0),
                alpha_quantizer: quality_to_rav1e_quantizer(90.0),
                speed: 8,
                encode_alpha: true,
                color_primaries: 1,
                transfer: 13,
                matrix: 6,
            },
        )
        .expect("encode 10-bit AVIF");
        let dec = decode_avif(&avif, Some(10)).expect("decode 10-bit AVIF");
        assert_eq!((dec.width, dec.height, dec.bit_depth), (32, 24, 10));
        let PixelBuffer::U16(out) = dec.pixels else {
            panic!("expected u16 pixels");
        };
        assert_eq!(out[3], 0);
        let at = (12 * w + 20) * 4;
        assert_eq!(out[at + 3], 1023);
        for c in 0..3 {
            assert!((out[at + c] as i32 - rgba[at + c] as i32).abs() < 32);
        }
    }
}
