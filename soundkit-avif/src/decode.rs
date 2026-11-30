//! Pure-Rust AVIF still-image decoder backed by `vendor/rusty_av1d` and `soundkit-heif`'s
//! bounded ISOBMFF/MIAF container parser.
//!
//! Supports 8-, 10-, and 12-bit AV1 still images, monochrome (4:0:0), 4:2:0, 4:2:2, and 4:4:4
//! chroma layouts, single and tiled `grid` items, auxiliary alpha channels, and `clap`/`irot`/`imir`
//! geometric transforms.

use rusty_av1d::{Decoder, PixelLayout, PlanarImageComponent, Rav1dError, Settings};
use soundkit_heif::color::{apply_transforms, PixelBuffer};
use soundkit_heif::isobmff::{parse_image_grid, HeifContainer, NclxColor, MAX_IMAGE_PIXELS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChromaLayout {
    Monochrome,
    Cs420,
    Cs422,
    Cs444,
}

struct AvifPlanar {
    width: usize,
    height: usize,
    bit_depth: u8,
    layout: ChromaLayout,
    y: Vec<u16>,
    cb: Vec<u16>,
    cr: Vec<u16>,
}

impl AvifPlanar {
    fn chroma_dims(&self) -> (usize, usize) {
        match self.layout {
            ChromaLayout::Monochrome => (0, 0),
            ChromaLayout::Cs420 => (self.width.div_ceil(2), self.height.div_ceil(2)),
            ChromaLayout::Cs422 => (self.width.div_ceil(2), self.height),
            ChromaLayout::Cs444 => (self.width, self.height),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DecodedAvif {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub pixels: PixelBuffer,
}

fn check_limit(width: u32, height: u32) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("Invalid AVIF: zero dimension.".to_string());
    }
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| "AVIF image exceeds 80 megapixel limit.".to_string())?;
    if pixels > MAX_IMAGE_PIXELS {
        return Err("AVIF image exceeds 80 megapixel limit.".to_string());
    }
    Ok(())
}

fn decode_av1_obus(obus: &[u8]) -> Result<AvifPlanar, String> {
    let mut settings = Settings::new();
    settings.set_n_threads(1);
    settings.set_max_frame_delay(1);
    settings.set_frame_size_limit(MAX_IMAGE_PIXELS as u32);
    settings.set_strict_std_compliance(false);

    let mut decoder = Decoder::with_settings(&settings)
        .map_err(|e| format!("Failed to initialize AV1 decoder: {e:?}"))?;

    match decoder.send_data(obus.into(), None, None, None) {
        Ok(()) | Err(Rav1dError::TryAgain) => {}
        Err(e) => return Err(format!("AV1 decode failed: {e:?}")),
    }

    let picture = match decoder.get_picture() {
        Ok(pic) => pic,
        Err(Rav1dError::TryAgain) => {
            // Drain with empty send / flush
            decoder.flush();
            decoder
                .get_picture()
                .map_err(|e| format!("AV1 decoder produced no picture: {e:?}"))?
        }
        Err(e) => return Err(format!("AV1 decoder output failed: {e:?}")),
    };

    let width = picture.width() as usize;
    let height = picture.height() as usize;
    check_limit(width as u32, height as u32)?;
    let bit_depth = picture.bits_per_component().map(|b| b.0).unwrap_or(8);

    let (layout, cw, ch) = match picture.pixel_layout() {
        PixelLayout::I400 => (ChromaLayout::Monochrome, 0, 0),
        PixelLayout::I420 => (ChromaLayout::Cs420, width.div_ceil(2), height.div_ceil(2)),
        PixelLayout::I422 => (ChromaLayout::Cs422, width.div_ceil(2), height),
        PixelLayout::I444 => (ChromaLayout::Cs444, width, height),
    };

    let copy_plane = |comp: PlanarImageComponent, pw: usize, ph: usize| -> Result<Vec<u16>, String> {
        let raw_stride = picture.stride(comp) as usize;
        let src = picture.plane(comp);
        let mut out = Vec::with_capacity(pw * ph);
        if bit_depth <= 8 {
            for row in 0..ph {
                let start = row * raw_stride;
                let end = start + pw;
                let slice = src
                    .get(start..end)
                    .ok_or_else(|| "AV1 plane out of bounds.".to_string())?;
                out.extend(slice.iter().map(|&v| u16::from(v)));
            }
        } else {
            // `vendor/rusty_av1d` reports `bit_depth() == 16` with pixel stride;
            // upstream crates.io `rusty_av1d` reports `bpc` (10/12) with byte stride.
            let byte_stride = if picture.bit_depth() == 16 {
                raw_stride * 2
            } else {
                raw_stride
            };
            let row_bytes = pw * 2;
            for row in 0..ph {
                let start = row * byte_stride;
                let end = start + row_bytes;
                let slice = src
                    .get(start..end)
                    .ok_or_else(|| "AV1 16-bit plane out of bounds.".to_string())?;
                for pair in slice.chunks_exact(2) {
                    out.push(u16::from_le_bytes([pair[0], pair[1]]));
                }
            }
        }
        Ok(out)
    };

    let y = copy_plane(PlanarImageComponent::Y, width, height)?;
    let (cb, cr) = if layout == ChromaLayout::Monochrome {
        (Vec::new(), Vec::new())
    } else {
        (
            copy_plane(PlanarImageComponent::U, cw, ch)?,
            copy_plane(PlanarImageComponent::V, cw, ch)?,
        )
    };

    Ok(AvifPlanar {
        width,
        height,
        bit_depth,
        layout,
        y,
        cb,
        cr,
    })
}

fn decode_item_planar(container: &HeifContainer<'_>, item_id: u32) -> Result<AvifPlanar, String> {
    let info = container
        .items
        .get(&item_id)
        .ok_or_else(|| format!("Invalid AVIF: unknown item id {item_id}."))?;
    if let Some((w, h)) = container.item_ispe(item_id) {
        check_limit(w, h)?;
    }
    match &info.item_type {
        b"av01" => {
            let obus = container.item_data(item_id)?;
            decode_av1_obus(&obus)
        }
        b"grid" => {
            let payload = container.item_data(item_id)?;
            let grid = parse_image_grid(&payload)?;
            check_limit(grid.output_width, grid.output_height)?;
            let tiles = container.dimg_sources(item_id);
            let expected = (grid.rows as usize)
                .checked_mul(grid.cols as usize)
                .ok_or("AVIF grid tile overflow")?;
            if tiles.len() != expected || tiles.is_empty() {
                return Err("Invalid AVIF grid tile count.".to_string());
            }
            let first = decode_item_planar(container, tiles[0])?;
            let tw = first.width;
            let th = first.height;
            let out_w = grid.output_width as usize;
            let out_h = grid.output_height as usize;
            let bit_depth = first.bit_depth;
            let layout = first.layout;
            let mid = 1u16 << (bit_depth.saturating_sub(1));

            let mut out_y = vec![0u16; out_w * out_h];
            let (out_cw, out_ch, sx, sy) = match layout {
                ChromaLayout::Monochrome => (0, 0, 1, 1),
                ChromaLayout::Cs420 => (out_w.div_ceil(2), out_h.div_ceil(2), 2, 2),
                ChromaLayout::Cs422 => (out_w.div_ceil(2), out_h, 2, 1),
                ChromaLayout::Cs444 => (out_w, out_h, 1, 1),
            };
            let mut out_cb = vec![mid; out_cw * out_ch];
            let mut out_cr = vec![mid; out_cw * out_ch];

            let mut blit = |idx: usize, tile: &AvifPlanar| -> Result<(), String> {
                let r = idx / (grid.cols as usize);
                let c = idx % (grid.cols as usize);
                let dx0 = c * tw;
                let dy0 = r * th;
                if dx0 >= out_w || dy0 >= out_h {
                    return Ok(());
                }
                let copy_w = tw.min(out_w - dx0);
                let copy_h = th.min(out_h - dy0);
                for y in 0..copy_h {
                    out_y[(dy0 + y) * out_w + dx0..(dy0 + y) * out_w + dx0 + copy_w]
                        .copy_from_slice(&tile.y[y * tw..y * tw + copy_w]);
                }
                if layout != ChromaLayout::Monochrome && tile.layout == layout {
                    let (tcw, tch) = tile.chroma_dims();
                    let dcx0 = dx0 / sx;
                    let dcy0 = dy0 / sy;
                    if dcx0 < out_cw && dcy0 < out_ch {
                        let ccw = tcw.min(out_cw - dcx0);
                        let cch = tch.min(out_ch - dcy0);
                        for cy in 0..cch {
                            let s = cy * tcw;
                            let d = (dcy0 + cy) * out_cw + dcx0;
                            out_cb[d..d + ccw].copy_from_slice(&tile.cb[s..s + ccw]);
                            out_cr[d..d + ccw].copy_from_slice(&tile.cr[s..s + ccw]);
                        }
                    }
                }
                Ok(())
            };
            blit(0, &first)?;
            for (idx, &tid) in tiles.iter().enumerate().skip(1) {
                let tile = decode_item_planar(container, tid)?;
                blit(idx, &tile)?;
            }
            Ok(AvifPlanar {
                width: out_w,
                height: out_h,
                bit_depth,
                layout,
                y: out_y,
                cb: out_cb,
                cr: out_cr,
            })
        }
        other => Err(format!(
            "Unsupported AVIF item type '{}'.",
            String::from_utf8_lossy(other)
        )),
    }
}

fn sample_chroma(plane: &[u16], layout: ChromaLayout, cw: usize, ch: usize, x: usize, y: usize) -> f64 {
    match layout {
        ChromaLayout::Monochrome => 0.0,
        ChromaLayout::Cs444 => plane[y * cw + x] as f64,
        ChromaLayout::Cs422 => {
            let fx = (((x as f64) - 0.5) * 0.5).clamp(0.0, (cw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(cw - 1);
            let tx = fx - x0 as f64;
            let row = y * cw;
            let c0 = plane[row + x0] as f64;
            let c1 = plane[row + x1] as f64;
            c0 + (c1 - c0) * tx
        }
        ChromaLayout::Cs420 => {
            let fx = (((x as f64) - 0.5) * 0.5).clamp(0.0, (cw - 1) as f64);
            let fy = (((y as f64) - 0.5) * 0.5).clamp(0.0, (ch - 1) as f64);
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(cw - 1);
            let y1 = (y0 + 1).min(ch - 1);
            let tx = fx - x0 as f64;
            let ty = fy - y0 as f64;
            let r0 = y0 * cw;
            let r1 = y1 * cw;
            let c00 = plane[r0 + x0] as f64;
            let c10 = plane[r0 + x1] as f64;
            let c01 = plane[r1 + x0] as f64;
            let c11 = plane[r1 + x1] as f64;
            let top = c00 + (c10 - c00) * tx;
            let bot = c01 + (c11 - c01) * tx;
            top + (bot - top) * ty
        }
    }
}

fn avif_planar_to_rgba(
    yuv: &AvifPlanar,
    alpha: Option<&AvifPlanar>,
    nclx: Option<NclxColor>,
    out_bit_depth: u8,
) -> Result<PixelBuffer, String> {
    if !matches!(out_bit_depth, 8 | 10 | 12) {
        return Err(format!("Unsupported output bit depth {out_bit_depth}."));
    }
    let w = yuv.width;
    let h = yuv.height;
    let src_bd = yuv.bit_depth;
    let src_max = ((1u32 << src_bd) - 1) as f64;
    let src_half = (1u32 << (src_bd - 1)) as f64;

    let out_max = ((1u32 << out_bit_depth) - 1) as f64;
    let out_max_u16 = ((1u32 << out_bit_depth) - 1) as u16;

    let matrix = nclx.map(|n| n.matrix).unwrap_or(6);
    let full_range = nclx.map(|n| n.full_range).unwrap_or(true);
    let identity = matrix == 0;
    let (kr, kb) = match matrix {
        1 => (0.2126, 0.0722),
        9 | 10 => (0.2627, 0.0593),
        _ => (0.299, 0.114),
    };
    let kg = 1.0 - kr - kb;
    let cr_to_r = 2.0 * (1.0 - kr);
    let cb_to_b = 2.0 * (1.0 - kb);
    let cb_to_g = -2.0 * kb * (1.0 - kb) / kg;
    let cr_to_g = -2.0 * kr * (1.0 - kr) / kg;

    let scale = (1u32 << (src_bd.saturating_sub(8))) as f64;
    let y_off = if full_range { 0.0 } else { 16.0 * scale };
    let y_div = if full_range { src_max } else { 219.0 * scale };
    let c_div = if full_range { src_max } else { 224.0 * scale };

    let (cw, ch) = yuv.chroma_dims();
    let has_chroma = yuv.layout != ChromaLayout::Monochrome && cw > 0 && ch > 0;
    let alpha_info = alpha.map(|a| (((1u32 << a.bit_depth) - 1) as f64, a.width, a.height));

    let total = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "RGBA buffer overflow.".to_string())?;

    let compute_pixel = |x: usize, y: usize| -> (f64, f64, f64, f64) {
        let luma = yuv.y[y * w + x] as f64;
        let (r, g, b) = if has_chroma {
            let cb = sample_chroma(&yuv.cb, yuv.layout, cw, ch, x, y);
            let cr = sample_chroma(&yuv.cr, yuv.layout, cw, ch, x, y);
            if identity {
                (
                    ((cr - y_off) / y_div).clamp(0.0, 1.0),
                    ((luma - y_off) / y_div).clamp(0.0, 1.0),
                    ((cb - y_off) / y_div).clamp(0.0, 1.0),
                )
            } else {
                let yn = (luma - y_off) / y_div;
                let cbn = (cb - src_half) / c_div;
                let crn = (cr - src_half) / c_div;
                (
                    (yn + cr_to_r * crn).clamp(0.0, 1.0),
                    (yn + cb_to_g * cbn + cr_to_g * crn).clamp(0.0, 1.0),
                    (yn + cb_to_b * cbn).clamp(0.0, 1.0),
                )
            }
        } else {
            let yn = ((luma - y_off) / y_div).clamp(0.0, 1.0);
            (yn, yn, yn)
        };
        let a = if let (Some(ap), Some((a_max, aw, ah))) = (alpha, alpha_info) {
            let ax = x.min(aw - 1);
            let ay = y.min(ah - 1);
            (ap.y[ay * aw + ax] as f64 / a_max).clamp(0.0, 1.0)
        } else {
            1.0
        };
        (r, g, b, a)
    };

    if out_bit_depth == 8 {
        let mut out = vec![0u8; total];
        for y in 0..h {
            for x in 0..w {
                let (r, g, b, a) = compute_pixel(x, y);
                let d = (y * w + x) * 4;
                out[d] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
                out[d + 1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
                out[d + 2] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
                out[d + 3] = (a * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        Ok(PixelBuffer::U8(out))
    } else {
        let mut out = vec![0u16; total];
        for y in 0..h {
            for x in 0..w {
                let (r, g, b, a) = compute_pixel(x, y);
                let d = (y * w + x) * 4;
                out[d] = (r * out_max).round().clamp(0.0, out_max) as u16;
                out[d + 1] = (g * out_max).round().clamp(0.0, out_max) as u16;
                out[d + 2] = (b * out_max).round().clamp(0.0, out_max) as u16;
                out[d + 3] = if alpha.is_some() {
                    (a * out_max).round().clamp(0.0, out_max) as u16
                } else {
                    out_max_u16
                };
            }
        }
        Ok(PixelBuffer::U16(out))
    }
}

/// Decodes an AVIF image to interleaved RGBA at the requested `out_bit_depth` (8, 10, or 12).
pub fn decode_avif(bytes: &[u8], out_bit_depth: Option<u8>) -> Result<DecodedAvif, String> {
    let container = HeifContainer::parse(bytes)?;
    let primary_id = container.primary_item_id;
    let yuv = decode_item_planar(&container, primary_id)?;
    let alpha = if let Some(aid) = container.find_alpha_aux(primary_id) {
        Some(decode_item_planar(&container, aid)?)
    } else {
        None
    };
    let nclx = container.item_nclx(primary_id);
    let bit_depth = out_bit_depth.unwrap_or(8);

    let rgba = avif_planar_to_rgba(&yuv, alpha.as_ref(), nclx, bit_depth)?;
    let transforms = container.item_transforms(primary_id);
    let (pixels, w, h) = apply_transforms(rgba, yuv.width, yuv.height, &transforms)?;

    Ok(DecodedAvif {
        width: w as u32,
        height: h as u32,
        bit_depth,
        pixels,
    })
}
