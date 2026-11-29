//! Pure-Rust HEIC/HEIF still-image decoder for native Rust and WebAssembly.
//!
//! Replaces Emscripten `libheif` + `libde265` with SoundKit's own bounded ISOBMFF/MIAF
//! parser and `rust_h265` (with deblocking and SAO in-loop filters enabled).

pub mod color;
pub mod isobmff;

use color::{apply_transforms, yuv_to_rgba, PixelBuffer, PlanarYuv};
use isobmff::{parse_image_grid, HeifContainer, NclxColor, MAX_IMAGE_PIXELS};
use rust_h265::{parse_annex_b, Decoder as HevcDecoder, Frame as HevcFrame, PixelData};

pub use isobmff::is_heif;

#[derive(Debug, Clone)]
pub struct DecodedHeif {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub pixels: PixelBuffer,
    pub icc: Option<Vec<u8>>,
    pub nclx: Option<NclxColor>,
    pub has_alpha: bool,
    pub premultiplied: bool,
}

fn check_pixel_limit(width: u32, height: u32) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("Invalid input: image has zero dimension.".to_string());
    }
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| "This photograph exceeds the 80 megapixel browser limit.".to_string())?;
    if pixels > MAX_IMAGE_PIXELS {
        return Err("This photograph exceeds the 80 megapixel browser limit.".to_string());
    }
    Ok(())
}

/// Parses ISO/IEC 14496-15 `hvcC` into `(length_size, annex_b_param_sets)`.
fn parse_hvcc(data: &[u8]) -> Result<(u8, Vec<u8>), String> {
    if data.len() < 23 || data[0] != 1 {
        return Err("Invalid input: malformed hvcC configuration record.".to_string());
    }
    let length_size = (data[21] & 0x03) + 1;
    let num_arrays = data[22] as usize;
    let mut pos = 23usize;
    let mut annex_b = Vec::new();
    for _ in 0..num_arrays {
        if pos + 3 > data.len() {
            return Err("Invalid input: truncated hvcC array header.".to_string());
        }
        let nal_count = u16::from_be_bytes([data[pos + 1], data[pos + 2]]) as usize;
        pos += 3;
        for _ in 0..nal_count {
            if pos + 2 > data.len() {
                return Err("Invalid input: truncated hvcC NAL length.".to_string());
            }
            let nal_len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
            pos += 2;
            let end = pos
                .checked_add(nal_len)
                .ok_or_else(|| "Invalid input: hvcC NAL overflow.".to_string())?;
            let nal = data
                .get(pos..end)
                .ok_or_else(|| "Invalid input: truncated hvcC NAL data.".to_string())?;
            annex_b.extend_from_slice(&[0, 0, 0, 1]);
            annex_b.extend_from_slice(nal);
            pos = end;
        }
    }
    Ok((length_size, annex_b))
}

/// Converts length-prefixed HVCC sample NALUs into Annex-B format.
fn hvcc_sample_to_annex_b(sample: &[u8], length_size: u8, out: &mut Vec<u8>) -> Result<(), String> {
    if !(1..=4).contains(&length_size) {
        return Err(format!("Invalid NAL length size {length_size}."));
    }
    let mut pos = 0usize;
    while pos < sample.len() {
        let len_end = pos
            .checked_add(length_size as usize)
            .ok_or_else(|| "Invalid input: NAL offset overflow.".to_string())?;
        let hdr = sample
            .get(pos..len_end)
            .ok_or_else(|| "Invalid input: truncated NAL length.".to_string())?;
        let mut nal_len = 0usize;
        for &b in hdr {
            nal_len = (nal_len << 8) | usize::from(b);
        }
        if nal_len == 0 {
            return Err("Invalid input: empty NAL unit in HEVC item.".to_string());
        }
        let nal_end = len_end
            .checked_add(nal_len)
            .ok_or_else(|| "Invalid input: NAL size overflow.".to_string())?;
        let nal = sample
            .get(len_end..nal_end)
            .ok_or_else(|| "Invalid input: HEVC NAL extends past end of item.".to_string())?;
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
        pos = nal_end;
    }
    Ok(())
}

fn pixel_data_to_u16(data: PixelData) -> Vec<u16> {
    match data {
        PixelData::U8(v) => v.into_iter().map(u16::from).collect(),
        PixelData::U16(v) => v,
    }
}

fn hevc_frame_to_planar(frame: HevcFrame) -> Result<PlanarYuv, String> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let y = pixel_data_to_u16(frame.y);
    let cb = pixel_data_to_u16(frame.u);
    let cr = pixel_data_to_u16(frame.v);
    if y.len() < w.saturating_mul(h) {
        return Err("Decoded HEVC luma plane is smaller than frame dimensions.".to_string());
    }
    let monochrome = cb.is_empty() || cr.is_empty();
    Ok(PlanarYuv {
        width: w,
        height: h,
        bit_depth: frame.bit_depth,
        monochrome,
        y,
        cb,
        cr,
    })
}

fn decode_hevc_item(container: &HeifContainer<'_>, item_id: u32) -> Result<PlanarYuv, String> {
    let hvcc = container
        .item_hvcc(item_id)
        .ok_or_else(|| format!("Invalid input: missing hvcC property for item {item_id}."))?;
    let (length_size, mut bitstream) = parse_hvcc(hvcc)?;
    let sample = container.item_data(item_id)?;
    hvcc_sample_to_annex_b(&sample, length_size, &mut bitstream)?;

    let mut decoder = HevcDecoder::new();
    let mut decoded: Option<HevcFrame> = None;
    for nal in parse_annex_b(&bitstream) {
        match decoder.decode_nal(&nal) {
            Ok(Some(frame)) => {
                decoded = Some(frame);
            }
            Ok(None) => {}
            Err(e) => {
                return Err(format!("This photograph could not be decoded: {e:?}"));
            }
        }
    }
    if decoded.is_none() {
        decoded = decoder.flush();
    }
    let frame = decoded
        .ok_or_else(|| "This photograph could not be decoded: no HEVC frame emitted.".to_string())?;
    hevc_frame_to_planar(frame)
}

fn decode_item_planar(container: &HeifContainer<'_>, item_id: u32) -> Result<PlanarYuv, String> {
    let info = container
        .items
        .get(&item_id)
        .ok_or_else(|| format!("Invalid input: unknown item id {item_id}."))?;
    if let Some((w, h)) = container.item_ispe(item_id) {
        check_pixel_limit(w, h)?;
    }

    match &info.item_type {
        b"hvc1" => {
            let mut planar = decode_hevc_item(container, item_id)?;
            if let Some((ispe_w, ispe_h)) = container.item_ispe(item_id) {
                let iw = ispe_w as usize;
                let ih = ispe_h as usize;
                if iw > 0 && ih > 0 && (iw < planar.width || ih < planar.height) {
                    planar = crop_planar(&planar, iw.min(planar.width), ih.min(planar.height));
                }
            }
            check_pixel_limit(planar.width as u32, planar.height as u32)?;
            Ok(planar)
        }
        b"grid" => {
            let payload = container.item_data(item_id)?;
            let grid = parse_image_grid(&payload)?;
            check_pixel_limit(grid.output_width, grid.output_height)?;

            let tiles = container.dimg_sources(item_id);
            let expected_tiles = (grid.rows as usize)
                .checked_mul(grid.cols as usize)
                .ok_or_else(|| "Invalid input: grid tile count overflow.".to_string())?;
            if tiles.len() != expected_tiles || tiles.is_empty() {
                return Err(format!(
                    "Invalid input: grid expects {expected_tiles} tiles, found {}.",
                    tiles.len()
                ));
            }

            let first = decode_hevc_item(container, tiles[0])?;
            let tile_w = first.width;
            let tile_h = first.height;
            if tile_w == 0 || tile_h == 0 {
                return Err("Invalid input: grid tile has zero dimension.".to_string());
            }
            let out_w = grid.output_width as usize;
            let out_h = grid.output_height as usize;
            let monochrome = first.monochrome;
            let bit_depth = first.bit_depth;

            let mut out_y = vec![0u16; out_w * out_h];
            let out_cw = if monochrome { 0 } else { out_w.div_ceil(2) };
            let out_ch = if monochrome { 0 } else { out_h.div_ceil(2) };
            let mid = 1u16 << (bit_depth.saturating_sub(1));
            let mut out_cb = vec![mid; out_cw * out_ch];
            let mut out_cr = vec![mid; out_cw * out_ch];

            let mut blit_tile = |idx: usize, tile: &PlanarYuv| -> Result<(), String> {
                if tile.width != tile_w || tile.height != tile_h || tile.bit_depth != bit_depth {
                    return Err("Invalid input: grid tiles have mismatched dimensions or bit depth.".to_string());
                }
                let r = idx / (grid.cols as usize);
                let c = idx % (grid.cols as usize);
                let dst_x0 = c * tile_w;
                let dst_y0 = r * tile_h;
                if dst_x0 >= out_w || dst_y0 >= out_h {
                    return Ok(());
                }
                let copy_w = tile_w.min(out_w - dst_x0);
                let copy_h = tile_h.min(out_h - dst_y0);
                for y in 0..copy_h {
                    let s = y * tile_w;
                    let d = (dst_y0 + y) * out_w + dst_x0;
                    out_y[d..d + copy_w].copy_from_slice(&tile.y[s..s + copy_w]);
                }
                if !monochrome && !tile.monochrome {
                    let tile_cw = tile.chroma_width();
                    let dst_cx0 = dst_x0 / 2;
                    let dst_cy0 = dst_y0 / 2;
                    if dst_cx0 < out_cw && dst_cy0 < out_ch {
                        let copy_cw = tile_cw.min(out_cw - dst_cx0);
                        let copy_ch = tile.chroma_height().min(out_ch - dst_cy0);
                        for cy in 0..copy_ch {
                            let s = cy * tile_cw;
                            let d = (dst_cy0 + cy) * out_cw + dst_cx0;
                            out_cb[d..d + copy_cw].copy_from_slice(&tile.cb[s..s + copy_cw]);
                            out_cr[d..d + copy_cw].copy_from_slice(&tile.cr[s..s + copy_cw]);
                        }
                    }
                }
                Ok(())
            };

            blit_tile(0, &first)?;
            for (idx, &tile_id) in tiles.iter().enumerate().skip(1) {
                let tile = decode_hevc_item(container, tile_id)?;
                blit_tile(idx, &tile)?;
            }

            Ok(PlanarYuv {
                width: out_w,
                height: out_h,
                bit_depth,
                monochrome,
                y: out_y,
                cb: out_cb,
                cr: out_cr,
            })
        }
        other => Err(format!(
            "Unsupported HEIF image item type '{}'.",
            String::from_utf8_lossy(other)
        )),
    }
}

fn crop_planar(src: &PlanarYuv, new_w: usize, new_h: usize) -> PlanarYuv {
    let mut y = Vec::with_capacity(new_w * new_h);
    for row in 0..new_h {
        let s = row * src.width;
        y.extend_from_slice(&src.y[s..s + new_w]);
    }
    if src.monochrome {
        return PlanarYuv {
            width: new_w,
            height: new_h,
            bit_depth: src.bit_depth,
            monochrome: true,
            y,
            cb: Vec::new(),
            cr: Vec::new(),
        };
    }
    let old_cw = src.chroma_width();
    let new_cw = new_w.div_ceil(2).min(old_cw);
    let new_ch = new_h.div_ceil(2).min(src.chroma_height());
    let mut cb = Vec::with_capacity(new_cw * new_ch);
    let mut cr = Vec::with_capacity(new_cw * new_ch);
    for row in 0..new_ch {
        let s = row * old_cw;
        cb.extend_from_slice(&src.cb[s..s + new_cw]);
        cr.extend_from_slice(&src.cr[s..s + new_cw]);
    }
    PlanarYuv {
        width: new_w,
        height: new_h,
        bit_depth: src.bit_depth,
        monochrome: false,
        y,
        cb,
        cr,
    }
}

/// Decodes the primary HEVC image of a HEIF/HEIC file to interleaved RGBA
/// with `clap`, `irot`, and `imir` transforms applied.
pub fn decode_heif(bytes: &[u8]) -> Result<DecodedHeif, String> {
    let container = HeifContainer::parse(bytes)?;
    let primary_id = container.primary_item_id;

    let yuv = decode_item_planar(&container, primary_id)?;

    let alpha_id = container.find_alpha_aux(primary_id);
    let (alpha_plane, has_alpha, premultiplied) = if let Some(aid) = alpha_id {
        let plane = decode_item_planar(&container, aid)?;
        let prem = container.is_premultiplied(primary_id, aid);
        (Some(plane), true, prem)
    } else {
        (None, false, false)
    };

    let nclx = container.item_nclx(primary_id);
    let icc = container.item_icc(primary_id).map(|b| b.to_vec());
    let bit_depth = yuv.bit_depth;

    let rgba = yuv_to_rgba(&yuv, alpha_plane.as_ref(), nclx)?;
    let transforms = container.item_transforms(primary_id);
    let (pixels, final_w, final_h) = apply_transforms(rgba, yuv.width, yuv.height, &transforms)?;

    Ok(DecodedHeif {
        width: final_w as u32,
        height: final_h as u32,
        bit_depth,
        pixels,
        icc,
        nclx,
        has_alpha,
        premultiplied,
    })
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::{decode_heif, is_heif, PixelBuffer};
    use js_sys::{Object, Reflect, Uint16Array, Uint8Array, Uint8ClampedArray};
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen(js_name = isHeif)]
    pub fn wasm_is_heif(bytes: &[u8]) -> bool {
        is_heif(bytes)
    }

    #[wasm_bindgen(js_name = decodeHeif)]
    pub fn wasm_decode_heif(bytes: &[u8]) -> Result<JsValue, JsValue> {
        let decoded = decode_heif(bytes).map_err(|msg| JsValue::from_str(&msg))?;
        let obj = Object::new();
        let set = |k: &str, v: JsValue| -> Result<(), JsValue> {
            Reflect::set(&obj, &JsValue::from_str(k), &v).map(|_| ())
        };
        set("width", JsValue::from(decoded.width))?;
        set("height", JsValue::from(decoded.height))?;
        set("bitDepth", JsValue::from(decoded.bit_depth))?;
        set("hasAlpha", JsValue::from(decoded.has_alpha))?;
        set("premultiplied", JsValue::from(decoded.premultiplied))?;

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

        let icc_js: JsValue = match decoded.icc {
            Some(icc) => {
                let arr = Uint8Array::new_with_length(icc.len() as u32);
                arr.copy_from(&icc);
                arr.into()
            }
            None => JsValue::NULL,
        };
        set("icc", icc_js)?;

        let nclx_js: JsValue = match decoded.nclx {
            Some(n) => {
                let nobj = Object::new();
                Reflect::set(&nobj, &JsValue::from_str("primaries"), &JsValue::from(n.primaries))?;
                Reflect::set(&nobj, &JsValue::from_str("transfer"), &JsValue::from(n.transfer))?;
                Reflect::set(&nobj, &JsValue::from_str("matrix"), &JsValue::from(n.matrix))?;
                Reflect::set(&nobj, &JsValue::from_str("fullRange"), &JsValue::from(n.full_range))?;
                nobj.into()
            }
            None => JsValue::NULL,
        };
        set("nclx", nclx_js)?;

        Ok(obj.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture(name: &str) -> Vec<u8> {
        let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        p.push("test/fixtures");
        p.push(name);
        std::fs::read(&p).unwrap_or_else(|e| panic!("failed to read {}: {e}", p.display()))
    }

    #[test]
    fn decodes_all_heic_fixtures() {
        let card = decode_heif(&fixture("card.heic")).expect("card.heic");
        assert_eq!((card.width, card.height, card.bit_depth), (96, 64, 8));
        assert!(!card.has_alpha);
        assert!(card.icc.is_none());

        let rotated = decode_heif(&fixture("rotated.heic")).expect("rotated.heic");
        assert_eq!((rotated.width, rotated.height, rotated.bit_depth), (64, 96, 8));

        let alpha = decode_heif(&fixture("alpha.heic")).expect("alpha.heic");
        assert_eq!((alpha.width, alpha.height, alpha.bit_depth), (96, 64, 8));
        assert!(alpha.has_alpha);
        assert!(!alpha.premultiplied);

        let deep = decode_heif(&fixture("deep.heic")).expect("deep.heic");
        assert_eq!((deep.width, deep.height, deep.bit_depth), (96, 64, 10));

        let grid = decode_heif(&fixture("grid.heic")).expect("grid.heic");
        assert_eq!((grid.width, grid.height, grid.bit_depth), (1280, 960, 8));

        let p3 = decode_heif(&fixture("p3.heic")).expect("p3.heic");
        assert_eq!((p3.width, p3.height, p3.bit_depth), (96, 64, 8));
        let icc = p3.icc.as_ref().expect("Display P3 ICC profile");
        assert!(icc.len() > 128);
        assert_eq!(&icc[36..40], b"acsp");

        let tex = decode_heif(&fixture("texture.heic")).expect("texture.heic");
        assert_eq!((tex.width, tex.height, tex.bit_depth), (64, 48, 8));
    }

    #[test]
    fn rejects_invalid_and_truncated_inputs() {
        assert!(decode_heif(&[1, 2, 3]).is_err());
        let bytes = fixture("card.heic");
        assert!(decode_heif(&bytes[..600]).is_err());
    }
}
