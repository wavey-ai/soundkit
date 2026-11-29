//! Minimal, zero-dependency ISO/IEC 23008-12 / AVIF v1.1 container serializer.
//!
//! Writes spec-compliant `ftyp`, `meta` (`hdlr`, `pitm`, `iinf`/`infe`, `iref`/`auxl`,
//! `iprp`/`ipco`/`ipma`, `iloc`), and `mdat` boxes with exact 19-byte `colr` (`nclx`)
//! and `av1C` boxes compatible with browsers, `rusty_av1d`, and `tagAvifSRGB`.

#[derive(Debug, Clone, Copy)]
pub struct Av1Config {
    pub seq_profile: u8,          // 0 = Main (4:2:0/mono 8/10b), 1 = High (4:4:4 8/10b), 2 = Prof (4:2:2 or 12b)
    pub seq_level_idx_0: u8,      // 0..31 (e.g., 4 = 3.0, 8 = 4.0, 13 = 5.1)
    pub bit_depth: u8,            // 8, 10, 12
    pub monochrome: bool,
    pub chroma_subsampling_x: u8, // 0 or 1
    pub chroma_subsampling_y: u8, // 0 or 1
    pub chroma_sample_position: u8,
}

impl Av1Config {
    pub fn to_av1c_bytes(&self, config_obus: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + config_obus.len());
        // Byte 0: marker(1)=1 | version(7)=1 -> 0x81
        out.push(0x81);
        // Byte 1: seq_profile(3) | seq_level_idx_0(5)
        out.push(((self.seq_profile & 0x07) << 5) | (self.seq_level_idx_0 & 0x1f));
        // Byte 2: seq_tier_0(1) | high_bitdepth(1) | twelve_bit(1) | monochrome(1)
        //       | chroma_subsampling_x(1) | chroma_subsampling_y(1) | chroma_sample_position(2)
        let high_bd = u8::from(self.bit_depth > 8);
        let twelve_bit = u8::from(self.bit_depth == 12);
        let mono = u8::from(self.monochrome);
        let b2 = (high_bd << 6)
            | (twelve_bit << 5)
            | (mono << 4)
            | ((self.chroma_subsampling_x & 1) << 3)
            | ((self.chroma_subsampling_y & 1) << 2)
            | (self.chroma_sample_position & 0x03);
        out.push(b2);
        // Byte 3: reserved(3)=0 | initial_presentation_delay_present(1)=0 | reserved(4)=0
        out.push(0x00);
        out.extend_from_slice(config_obus);
        out
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AvifColorMeta {
    pub primaries: u16,
    pub transfer: u16,
    pub matrix: u16,
    pub full_range: bool,
}

pub struct AvifMuxInput<'a> {
    pub width: u32,
    pub height: u32,
    pub color_obus: &'a [u8],
    pub color_seq_hdr: &'a [u8],
    pub color_config: Av1Config,
    pub color_meta: AvifColorMeta,
    pub alpha_obus: Option<&'a [u8]>,
    pub alpha_seq_hdr: Option<&'a [u8]>,
    pub alpha_config: Option<Av1Config>,
}

fn write_box(out: &mut Vec<u8>, box_type: &[u8; 4], body: &[u8]) {
    let size = (8 + body.len()) as u32;
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(box_type);
    out.extend_from_slice(body);
}

fn write_full_box(out: &mut Vec<u8>, box_type: &[u8; 4], version: u8, flags: u32, body: &[u8]) {
    let size = (12 + body.len()) as u32;
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(box_type);
    out.push(version);
    out.extend_from_slice(&flags.to_be_bytes()[1..4]);
    out.extend_from_slice(body);
}

fn build_ftyp(profile_brand: &[u8; 4]) -> Vec<u8> {
    let mut body = Vec::with_capacity(24);
    body.extend_from_slice(b"avif"); // major brand
    body.extend_from_slice(&0u32.to_be_bytes()); // minor version
    body.extend_from_slice(b"avif");
    body.extend_from_slice(b"mif1");
    body.extend_from_slice(b"miaf");
    body.extend_from_slice(profile_brand);
    let mut out = Vec::new();
    write_box(&mut out, b"ftyp", &body);
    out
}

fn build_hdlr() -> Vec<u8> {
    let mut body = Vec::with_capacity(24);
    body.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
    body.extend_from_slice(b"pict"); // handler_type
    body.extend_from_slice(&[0u8; 12]); // reserved
    body.push(0); // name (empty NUL-terminated)
    let mut out = Vec::new();
    write_full_box(&mut out, b"hdlr", 0, 0, &body);
    out
}

fn build_pitm(primary_id: u16) -> Vec<u8> {
    let mut out = Vec::new();
    write_full_box(&mut out, b"pitm", 0, 0, &primary_id.to_be_bytes());
    out
}

fn build_infe(item_id: u16, item_type: &[u8; 4], name: &[u8], hidden: bool) -> Vec<u8> {
    let mut body = Vec::with_capacity(8 + name.len() + 1);
    body.extend_from_slice(&item_id.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes()); // item_protection_index
    body.extend_from_slice(item_type);
    body.extend_from_slice(name);
    body.push(0);
    let mut out = Vec::new();
    write_full_box(&mut out, b"infe", 2, u32::from(hidden), &body);
    out
}

fn build_iinf(has_alpha: bool) -> Vec<u8> {
    let mut body = Vec::new();
    let count: u16 = if has_alpha { 2 } else { 1 };
    body.extend_from_slice(&count.to_be_bytes());
    body.extend_from_slice(&build_infe(1, b"av01", b"Color", false));
    if has_alpha {
        body.extend_from_slice(&build_infe(2, b"av01", b"Alpha", true));
    }
    let mut out = Vec::new();
    write_full_box(&mut out, b"iinf", 0, 0, &body);
    out
}

fn build_iref_auxl(alpha_id: u16, color_id: u16) -> Vec<u8> {
    let mut auxl_body = Vec::with_capacity(6);
    auxl_body.extend_from_slice(&alpha_id.to_be_bytes());
    auxl_body.extend_from_slice(&1u16.to_be_bytes());
    auxl_body.extend_from_slice(&color_id.to_be_bytes());
    let mut iref_body = Vec::new();
    write_box(&mut iref_body, b"auxl", &auxl_body);
    let mut out = Vec::new();
    write_full_box(&mut out, b"iref", 0, 0, &iref_body);
    out
}

fn build_ispe(width: u32, height: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(8);
    body.extend_from_slice(&width.to_be_bytes());
    body.extend_from_slice(&height.to_be_bytes());
    let mut out = Vec::new();
    write_full_box(&mut out, b"ispe", 0, 0, &body);
    out
}

fn build_pixi(channels: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(1 + channels.len());
    body.push(channels.len() as u8);
    body.extend_from_slice(channels);
    let mut out = Vec::new();
    write_full_box(&mut out, b"pixi", 0, 0, &body);
    out
}

fn build_colr_nclx(meta: AvifColorMeta) -> Vec<u8> {
    // 8-byte box header + 4-byte "nclx" + 2+2+2+1 = 19 bytes total.
    let mut body = Vec::with_capacity(11);
    body.extend_from_slice(b"nclx");
    body.extend_from_slice(&meta.primaries.to_be_bytes());
    body.extend_from_slice(&meta.transfer.to_be_bytes());
    body.extend_from_slice(&meta.matrix.to_be_bytes());
    body.push(if meta.full_range { 0x80 } else { 0x00 });
    let mut out = Vec::new();
    write_box(&mut out, b"colr", &body);
    out
}

fn build_auxc_alpha() -> Vec<u8> {
    let mut body = b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0".to_vec();
    let mut out = Vec::new();
    write_full_box(&mut out, b"auxC", 0, 0, &body);
    body.clear();
    out
}

fn build_iprp(input: &AvifMuxInput<'_>) -> Vec<u8> {
    let has_alpha = input.alpha_obus.is_some();
    let mut ipco_body = Vec::new();

    // 1: ispe
    ipco_body.extend_from_slice(&build_ispe(input.width, input.height));
    // 2: pixi (color)
    let color_pixi: Vec<u8> = if input.color_config.monochrome {
        vec![input.color_config.bit_depth]
    } else {
        vec![
            input.color_config.bit_depth,
            input.color_config.bit_depth,
            input.color_config.bit_depth,
        ]
    };
    ipco_body.extend_from_slice(&build_pixi(&color_pixi));
    // 3: av1C (color)
    let color_av1c = input.color_config.to_av1c_bytes(input.color_seq_hdr);
    write_box(&mut ipco_body, b"av1C", &color_av1c);
    // 4: colr (nclx)
    ipco_body.extend_from_slice(&build_colr_nclx(input.color_meta));

    if has_alpha {
        let alpha_cfg = input.alpha_config.unwrap();
        let alpha_seq = input.alpha_seq_hdr.unwrap_or(&[]);
        // 5: pixi (alpha)
        ipco_body.extend_from_slice(&build_pixi(&[alpha_cfg.bit_depth]));
        // 6: av1C (alpha)
        let alpha_av1c = alpha_cfg.to_av1c_bytes(alpha_seq);
        write_box(&mut ipco_body, b"av1C", &alpha_av1c);
        // 7: auxC (alpha)
        ipco_body.extend_from_slice(&build_auxc_alpha());
    }

    let mut ipma_body = Vec::new();
    let entry_count: u32 = if has_alpha { 2 } else { 1 };
    ipma_body.extend_from_slice(&entry_count.to_be_bytes());
    // Item 1 (Color): 1 (ispe), 2 (pixi), 3 (av1C, essential), 4 (colr)
    ipma_body.extend_from_slice(&1u16.to_be_bytes());
    ipma_body.push(4);
    ipma_body.push(1);
    ipma_body.push(2);
    ipma_body.push(0x80 | 3);
    ipma_body.push(4);
    if has_alpha {
        // Item 2 (Alpha): 1 (ispe), 5 (pixi), 6 (av1C, essential), 7 (auxC, essential)
        ipma_body.extend_from_slice(&2u16.to_be_bytes());
        ipma_body.push(4);
        ipma_body.push(1);
        ipma_body.push(5);
        ipma_body.push(0x80 | 6);
        ipma_body.push(0x80 | 7);
    }

    let mut iprp_body = Vec::new();
    write_box(&mut iprp_body, b"ipco", &ipco_body);
    write_full_box(&mut iprp_body, b"ipma", 0, 0, &ipma_body);

    let mut out = Vec::new();
    write_box(&mut out, b"iprp", &iprp_body);
    out
}

fn build_iloc(items: &[(u16, u32, u32)]) -> Vec<u8> {
    // version 0, offset_size=4, length_size=4, base_offset_size=0
    let mut body = Vec::with_capacity(4 + items.len() * 14);
    body.push(0x44); // offset_size=4, length_size=4
    body.push(0x00); // base_offset_size=0, reserved=0
    body.extend_from_slice(&(items.len() as u16).to_be_bytes());
    for &(id, offset, length) in items {
        body.extend_from_slice(&id.to_be_bytes());
        body.extend_from_slice(&0u16.to_be_bytes()); // data_reference_index
        body.extend_from_slice(&1u16.to_be_bytes()); // extent_count
        body.extend_from_slice(&offset.to_be_bytes());
        body.extend_from_slice(&length.to_be_bytes());
    }
    let mut out = Vec::new();
    write_full_box(&mut out, b"iloc", 0, 0, &body);
    out
}

/// Serializes encoded AV1 color (and optional alpha) OBU streams into a valid AVIF file.
pub fn mux_avif(input: &AvifMuxInput<'_>) -> Vec<u8> {
    let profile_brand = if input.color_config.seq_profile == 0 {
        b"MA1B"
    } else {
        b"MA1A"
    };
    let ftyp = build_ftyp(profile_brand);

    let mut meta_prefix = Vec::new();
    meta_prefix.extend_from_slice(&build_hdlr());
    meta_prefix.extend_from_slice(&build_pitm(1));
    meta_prefix.extend_from_slice(&build_iinf(input.alpha_obus.is_some()));
    if input.alpha_obus.is_some() {
        meta_prefix.extend_from_slice(&build_iref_auxl(2, 1));
    }
    meta_prefix.extend_from_slice(&build_iprp(input));

    let has_alpha = input.alpha_obus.is_some();
    let placeholder_iloc = if has_alpha {
        build_iloc(&[(1, 0, 0), (2, 0, 0)])
    } else {
        build_iloc(&[(1, 0, 0)])
    };

    // Total file offset where mdat payload begins:
    // ftyp.len() + 12 (meta FullBox header) + meta_prefix.len() + iloc.len() + 8 (mdat box header)
    let mdat_payload_offset = (ftyp.len() + 12 + meta_prefix.len() + placeholder_iloc.len() + 8) as u32;
    let color_len = input.color_obus.len() as u32;

    let iloc = if let Some(alpha) = input.alpha_obus {
        let alpha_offset = mdat_payload_offset + color_len;
        build_iloc(&[(1, mdat_payload_offset, color_len), (2, alpha_offset, alpha.len() as u32)])
    } else {
        build_iloc(&[(1, mdat_payload_offset, color_len)])
    };
    debug_assert_eq!(iloc.len(), placeholder_iloc.len());

    let mut meta_body = Vec::with_capacity(meta_prefix.len() + iloc.len());
    meta_body.extend_from_slice(&meta_prefix);
    meta_body.extend_from_slice(&iloc);

    let mut mdat_body = Vec::with_capacity(
        input.color_obus.len() + input.alpha_obus.map_or(0, |a| a.len()),
    );
    mdat_body.extend_from_slice(input.color_obus);
    if let Some(alpha) = input.alpha_obus {
        mdat_body.extend_from_slice(alpha);
    }

    let mut out = Vec::with_capacity(ftyp.len() + 12 + meta_body.len() + 8 + mdat_body.len());
    out.extend_from_slice(&ftyp);
    write_full_box(&mut out, b"meta", 0, 0, &meta_body);
    write_box(&mut out, b"mdat", &mdat_body);
    out
}
