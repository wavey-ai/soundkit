//! Minimal, bounded ISO/IEC 14496-12 / 23008-12 (HEIF / MIAF) container parser.
//!
//! Parses `ftyp`, `meta` (`pitm`, `iinf`/`infe`, `iloc`, `idat`, `iref`, `iprp`/`ipco`/`ipma`),
//! `grid` derived items, `hvcC` / `av1C` codec configurations, `colr` (`nclx` / ICC),
//! `auxC`, `ispe`, `pixi`, `irot`, `imir`, and `clap` properties with checked arithmetic.

use std::collections::HashMap;

pub const MAX_IMAGE_PIXELS: u64 = 80_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NclxColor {
    pub primaries: u16,
    pub transfer: u16,
    pub matrix: u16,
    pub full_range: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CleanAperture {
    pub width_n: u32,
    pub width_d: u32,
    pub height_n: u32,
    pub height_d: u32,
    pub horiz_off_n: i32,
    pub horiz_off_d: u32,
    pub vert_off_n: i32,
    pub vert_off_d: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ItemProperty {
    Ispe { width: u32, height: u32 },
    HvcC(Vec<u8>),
    Av1C(Vec<u8>),
    ColrNclx(NclxColor),
    ColrIcc(Vec<u8>),
    Irot(u16), // counter-clockwise degrees: 0, 90, 180, 270
    Imir(u8),  // 0 = horizontal axis (vertical flip), 1 = vertical axis (horizontal flip)
    Clap(CleanAperture),
    AuxC(String),
    Pixi(Vec<u8>),
    Unknown([u8; 4]),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransformOp {
    Clap(CleanAperture),
    Irot(u16),
    Imir(u8),
}

#[derive(Debug, Clone)]
pub struct ItemInfo {
    pub id: u32,
    pub item_type: [u8; 4],
    pub hidden: bool,
}

#[derive(Debug, Clone)]
pub struct ItemExtent {
    pub offset: u64,
    pub length: u64,
}

#[derive(Debug, Clone)]
pub struct ItemLocation {
    pub construction_method: u8, // 0 = file, 1 = idat, 2 = item
    pub data_reference_index: u16,
    pub base_offset: u64,
    pub extents: Vec<ItemExtent>,
}

#[derive(Debug, Clone)]
pub struct ItemReference {
    pub ref_type: [u8; 4],
    pub from_id: u32,
    pub to_ids: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct ImageGrid {
    pub rows: u32,
    pub cols: u32,
    pub output_width: u32,
    pub output_height: u32,
}

#[derive(Debug)]
pub struct HeifContainer<'a> {
    pub data: &'a [u8],
    pub brands: Vec<[u8; 4]>,
    pub primary_item_id: u32,
    pub items: HashMap<u32, ItemInfo>,
    pub locations: HashMap<u32, ItemLocation>,
    pub idat: Option<&'a [u8]>,
    pub properties: Vec<ItemProperty>, // 1-based in ipma -> index = prop_idx - 1
    pub item_properties: HashMap<u32, Vec<usize>>,
    pub references: Vec<ItemReference>,
}

#[derive(Debug, Clone, Copy)]
struct BoxSlice<'a> {
    box_type: [u8; 4],
    payload: &'a [u8],
}

fn read_u16(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off.checked_add(2)?)?;
    Some(u16::from_be_bytes([s[0], s[1]]))
}

fn read_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off.checked_add(4)?)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_i32(b: &[u8], off: usize) -> Option<i32> {
    let s = b.get(off..off.checked_add(4)?)?;
    Some(i32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off.checked_add(8)?)?;
    Some(u64::from_be_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn read_sized_uint(b: &[u8], off: &mut usize, size: u8) -> Result<u64, String> {
    let val = match size {
        0 => 0,
        4 => u64::from(read_u32(b, *off).ok_or("truncated iloc u32")?),
        8 => read_u64(b, *off).ok_or("truncated iloc u64")?,
        _ => return Err(format!("unsupported iloc field size {size}")),
    };
    *off = off.checked_add(size as usize).ok_or("iloc offset overflow")?;
    Ok(val)
}

fn iter_boxes<'a>(data: &'a [u8]) -> Result<Vec<BoxSlice<'a>>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        if data.len() - pos < 8 {
            return Err("Invalid input: truncated ISOBMFF box header".to_string());
        }
        let size32 = read_u32(data, pos).unwrap() as u64;
        let box_type: [u8; 4] = data[pos + 4..pos + 8].try_into().unwrap();
        let (hdr, size) = if size32 == 1 {
            let size64 = read_u64(data, pos + 8)
                .ok_or_else(|| "Invalid input: truncated 64-bit box header".to_string())?;
            (16usize, size64)
        } else if size32 == 0 {
            (8usize, (data.len() - pos) as u64)
        } else {
            (8usize, size32)
        };
        let size_usize = usize::try_from(size)
            .map_err(|_| "Invalid input: box size overflow".to_string())?;
        if size_usize < hdr {
            return Err("Invalid input: box smaller than header".to_string());
        }
        let end = pos
            .checked_add(size_usize)
            .ok_or_else(|| "Invalid input: box end overflow".to_string())?;
        if end > data.len() {
            return Err("Invalid input: unexpected end of file inside box".to_string());
        }
        out.push(BoxSlice {
            box_type,
            payload: &data[pos + hdr..end],
        });
        pos = end;
    }
    Ok(out)
}

/// Checks the `ftyp` box to determine whether `bytes` is a HEIF/HEIC container.
pub fn is_heif(bytes: &[u8]) -> bool {
    if bytes.len() < 16 || &bytes[4..8] != b"ftyp" {
        return false;
    }
    let size = (read_u32(bytes, 0).unwrap_or(0) as usize).min(bytes.len());
    if size < 16 {
        return false;
    }
    let mut brands: Vec<&[u8]> = vec![&bytes[8..12]];
    let mut at = 16;
    while at + 4 <= size {
        brands.push(&bytes[at..at + 4]);
        at += 4;
    }
    const HEVC_BRANDS: &[&[u8]] = &[
        b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs",
    ];
    const AV1_BRANDS: &[&[u8]] = &[b"avif", b"avis"];
    const GENERIC_BRANDS: &[&[u8]] = &[b"mif1", b"msf1"];

    if brands.iter().any(|b| HEVC_BRANDS.contains(b)) {
        return true;
    }
    brands.iter().any(|b| GENERIC_BRANDS.contains(b))
        && !brands.iter().any(|b| AV1_BRANDS.contains(b))
}

impl<'a> HeifContainer<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, String> {
        if data.len() < 16 {
            return Err("Invalid input: file is too small to be a HEIF image.".to_string());
        }
        let top = iter_boxes(data)?;
        let ftyp = top
            .iter()
            .find(|b| &b.box_type == b"ftyp")
            .ok_or_else(|| "Invalid input: missing ftyp box.".to_string())?;
        let mut brands = Vec::new();
        if ftyp.payload.len() >= 4 {
            brands.push(ftyp.payload[0..4].try_into().unwrap());
        }
        let mut at = 8usize;
        while at + 4 <= ftyp.payload.len() {
            brands.push(ftyp.payload[at..at + 4].try_into().unwrap());
            at += 4;
        }

        let meta = top
            .iter()
            .find(|b| &b.box_type == b"meta")
            .ok_or_else(|| "Invalid input: missing meta box.".to_string())?;
        if meta.payload.len() < 4 {
            return Err("Invalid input: truncated meta box.".to_string());
        }
        let meta_children = iter_boxes(&meta.payload[4..])?;

        let mut primary_item_id: Option<u32> = None;
        let mut items = HashMap::new();
        let mut locations = HashMap::new();
        let mut idat: Option<&'a [u8]> = None;
        let mut properties = Vec::new();
        let mut item_properties: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut references = Vec::new();

        for child in meta_children {
            match &child.box_type {
                b"pitm" => {
                    primary_item_id = Some(parse_pitm(child.payload)?);
                }
                b"iinf" => {
                    parse_iinf(child.payload, &mut items)?;
                }
                b"iloc" => {
                    parse_iloc(child.payload, &mut locations)?;
                }
                b"idat" => {
                    idat = Some(child.payload);
                }
                b"iref" => {
                    parse_iref(child.payload, &mut references)?;
                }
                b"iprp" => {
                    parse_iprp(child.payload, &mut properties, &mut item_properties)?;
                }
                _ => {}
            }
        }

        let primary_item_id = primary_item_id
            .ok_or_else(|| "Invalid input: missing pitm primary item box.".to_string())?;

        Ok(Self {
            data,
            brands,
            primary_item_id,
            items,
            locations,
            idat,
            properties,
            item_properties,
            references,
        })
    }

    pub fn item_data(&self, item_id: u32) -> Result<Vec<u8>, String> {
        let loc = self
            .locations
            .get(&item_id)
            .ok_or_else(|| format!("Invalid input: missing iloc entry for item {item_id}."))?;
        if loc.data_reference_index != 0 {
            return Err("External data references are not supported.".to_string());
        }
        let total_len: u64 = loc
            .extents
            .iter()
            .try_fold(0u64, |acc, ext| acc.checked_add(ext.length))
            .ok_or_else(|| "Invalid input: item extent size overflow.".to_string())?;
        if total_len > 256 * 1024 * 1024 {
            return Err("Item payload exceeds maximum allowed size.".to_string());
        }
        let mut out = Vec::with_capacity(total_len as usize);
        let source = match loc.construction_method {
            0 => self.data,
            1 => self
                .idat
                .ok_or_else(|| "Invalid input: iloc references missing idat box.".to_string())?,
            other => {
                return Err(format!(
                    "Unsupported iloc construction method {other} for item {item_id}."
                ))
            }
        };
        for ext in &loc.extents {
            let start = loc
                .base_offset
                .checked_add(ext.offset)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| "Invalid input: extent offset overflow.".to_string())?;
            let len = usize::try_from(ext.length)
                .map_err(|_| "Invalid input: extent length overflow.".to_string())?;
            let end = start
                .checked_add(len)
                .ok_or_else(|| "Invalid input: extent range overflow.".to_string())?;
            let slice = source
                .get(start..end)
                .ok_or_else(|| "Invalid input: item extent extends past end of file.".to_string())?;
            out.extend_from_slice(slice);
        }
        Ok(out)
    }

    pub fn properties_for(&self, item_id: u32) -> Vec<&ItemProperty> {
        self.item_properties
            .get(&item_id)
            .map(|indices| {
                indices
                    .iter()
                    .filter_map(|&idx| self.properties.get(idx))
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn item_ispe(&self, item_id: u32) -> Option<(u32, u32)> {
        self.properties_for(item_id).into_iter().find_map(|p| match p {
            ItemProperty::Ispe { width, height } => Some((*width, *height)),
            _ => None,
        })
    }

    pub fn item_hvcc(&self, item_id: u32) -> Option<&[u8]> {
        self.properties_for(item_id).into_iter().find_map(|p| match p {
            ItemProperty::HvcC(bytes) => Some(bytes.as_slice()),
            _ => None,
        })
    }

    pub fn item_nclx(&self, item_id: u32) -> Option<NclxColor> {
        self.properties_for(item_id).into_iter().find_map(|p| match p {
            ItemProperty::ColrNclx(nclx) => Some(*nclx),
            _ => None,
        })
    }

    pub fn item_icc(&self, item_id: u32) -> Option<&[u8]> {
        self.properties_for(item_id).into_iter().find_map(|p| match p {
            ItemProperty::ColrIcc(icc) => Some(icc.as_slice()),
            _ => None,
        })
    }

    pub fn item_transforms(&self, item_id: u32) -> Vec<TransformOp> {
        self.properties_for(item_id)
            .into_iter()
            .filter_map(|p| match p {
                ItemProperty::Clap(c) => Some(TransformOp::Clap(*c)),
                ItemProperty::Irot(a) => Some(TransformOp::Irot(*a)),
                ItemProperty::Imir(a) => Some(TransformOp::Imir(*a)),
                _ => None,
            })
            .collect()
    }

    pub fn dimg_sources(&self, derived_id: u32) -> Vec<u32> {
        let mut out = Vec::new();
        for r in &self.references {
            if &r.ref_type == b"dimg" && r.from_id == derived_id {
                out.extend_from_slice(&r.to_ids);
            }
        }
        out
    }

    pub fn find_alpha_aux(&self, target_item_id: u32) -> Option<u32> {
        for r in &self.references {
            if &r.ref_type == b"auxl" && r.to_ids.contains(&target_item_id) {
                let is_alpha = self.properties_for(r.from_id).into_iter().any(|p| match p {
                    ItemProperty::AuxC(urn) => {
                        urn == "urn:mpeg:hevc:2015:auxid:1"
                            || urn == "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha"
                    }
                    _ => false,
                });
                if is_alpha {
                    return Some(r.from_id);
                }
            }
        }
        None
    }

    pub fn is_premultiplied(&self, primary_id: u32, alpha_id: u32) -> bool {
        self.references.iter().any(|r| {
            &r.ref_type == b"prem" && r.from_id == primary_id && r.to_ids.contains(&alpha_id)
        })
    }
}

pub fn parse_image_grid(payload: &[u8]) -> Result<ImageGrid, String> {
    if payload.len() < 8 {
        return Err("Invalid input: truncated grid item payload.".to_string());
    }
    let version = payload[0];
    if version != 0 {
        return Err(format!("Unsupported ImageGrid version {version}."));
    }
    let flags = payload[1];
    let rows = u32::from(payload[2]) + 1;
    let cols = u32::from(payload[3]) + 1;
    let (output_width, output_height) = if (flags & 1) == 0 {
        let w = u32::from(read_u16(payload, 4).ok_or("truncated grid width")?);
        let h = u32::from(read_u16(payload, 6).ok_or("truncated grid height")?);
        (w, h)
    } else {
        if payload.len() < 12 {
            return Err("Invalid input: truncated 32-bit grid item payload.".to_string());
        }
        let w = read_u32(payload, 4).ok_or("truncated grid width")?;
        let h = read_u32(payload, 8).ok_or("truncated grid height")?;
        (w, h)
    };
    if output_width == 0 || output_height == 0 {
        return Err("Invalid input: empty grid output dimensions.".to_string());
    }
    Ok(ImageGrid {
        rows,
        cols,
        output_width,
        output_height,
    })
}

fn parse_pitm(payload: &[u8]) -> Result<u32, String> {
    if payload.len() < 6 {
        return Err("Invalid input: truncated pitm box.".to_string());
    }
    let version = payload[0];
    if version == 0 {
        Ok(u32::from(read_u16(payload, 4).ok_or("truncated pitm id")?))
    } else {
        read_u32(payload, 4).ok_or_else(|| "truncated pitm v1 id".to_string())
    }
}

fn parse_iinf(payload: &[u8], items: &mut HashMap<u32, ItemInfo>) -> Result<(), String> {
    if payload.len() < 6 {
        return Err("Invalid input: truncated iinf box.".to_string());
    }
    let version = payload[0];
    let child_off = if version == 0 { 6 } else { 8 };
    if payload.len() < child_off {
        return Err("Invalid input: truncated iinf header.".to_string());
    }
    for child in iter_boxes(&payload[child_off..])? {
        if &child.box_type != b"infe" || child.payload.len() < 12 {
            continue;
        }
        let iv = child.payload[0];
        let flags = u32::from_be_bytes([0, child.payload[1], child.payload[2], child.payload[3]]);
        let hidden = (flags & 1) != 0;
        if iv == 2 && child.payload.len() >= 12 {
            let id = u32::from(read_u16(child.payload, 4).unwrap());
            let item_type: [u8; 4] = child.payload[8..12].try_into().unwrap();
            items.insert(id, ItemInfo { id, item_type, hidden });
        } else if iv >= 3 && child.payload.len() >= 14 {
            let id = read_u32(child.payload, 4).unwrap();
            let item_type: [u8; 4] = child.payload[10..14].try_into().unwrap();
            items.insert(id, ItemInfo { id, item_type, hidden });
        }
    }
    Ok(())
}

fn parse_iloc(payload: &[u8], locations: &mut HashMap<u32, ItemLocation>) -> Result<(), String> {
    if payload.len() < 8 {
        return Err("Invalid input: truncated iloc box.".to_string());
    }
    let version = payload[0];
    let offset_size = payload[4] >> 4;
    let length_size = payload[4] & 0x0f;
    let base_offset_size = payload[5] >> 4;
    let index_size = if version == 1 || version == 2 {
        payload[5] & 0x0f
    } else {
        0
    };
    let mut off = 6usize;
    let item_count = if version < 2 {
        let c = u32::from(read_u16(payload, off).ok_or("truncated iloc count")?);
        off += 2;
        c
    } else {
        let c = read_u32(payload, off).ok_or("truncated iloc v2 count")?;
        off += 4;
        c
    };
    if item_count > 100_000 {
        return Err("Invalid input: excessive iloc item count.".to_string());
    }
    for _ in 0..item_count {
        let item_id = if version < 2 {
            let id = u32::from(read_u16(payload, off).ok_or("truncated iloc item_id")?);
            off += 2;
            id
        } else {
            let id = read_u32(payload, off).ok_or("truncated iloc v2 item_id")?;
            off += 4;
            id
        };
        let construction_method = if version == 1 || version == 2 {
            let cm = (read_u16(payload, off).ok_or("truncated iloc cm")? & 0x0f) as u8;
            off += 2;
            cm
        } else {
            0
        };
        let data_reference_index = read_u16(payload, off).ok_or("truncated iloc dri")?;
        off += 2;
        let base_offset = read_sized_uint(payload, &mut off, base_offset_size)?;
        let extent_count = read_u16(payload, off).ok_or("truncated iloc extent_count")? as usize;
        off += 2;
        let mut extents = Vec::with_capacity(extent_count.min(1024));
        for _ in 0..extent_count {
            if (version == 1 || version == 2) && index_size > 0 {
                let _ = read_sized_uint(payload, &mut off, index_size)?;
            }
            let offset = read_sized_uint(payload, &mut off, offset_size)?;
            let length = read_sized_uint(payload, &mut off, length_size)?;
            extents.push(ItemExtent { offset, length });
        }
        locations.insert(
            item_id,
            ItemLocation {
                construction_method,
                data_reference_index,
                base_offset,
                extents,
            },
        );
    }
    Ok(())
}

fn parse_iref(payload: &[u8], references: &mut Vec<ItemReference>) -> Result<(), String> {
    if payload.len() < 4 {
        return Err("Invalid input: truncated iref box.".to_string());
    }
    let version = payload[0];
    for child in iter_boxes(&payload[4..])? {
        let b = child.payload;
        let mut off = 0usize;
        let from_id = if version == 0 {
            let v = u32::from(read_u16(b, off).ok_or("truncated iref from_id")?);
            off += 2;
            v
        } else {
            let v = read_u32(b, off).ok_or("truncated iref v1 from_id")?;
            off += 4;
            v
        };
        let count = read_u16(b, off).ok_or("truncated iref count")? as usize;
        off += 2;
        let mut to_ids = Vec::with_capacity(count.min(4096));
        for _ in 0..count {
            let to_id = if version == 0 {
                let v = u32::from(read_u16(b, off).ok_or("truncated iref to_id")?);
                off += 2;
                v
            } else {
                let v = read_u32(b, off).ok_or("truncated iref v1 to_id")?;
                off += 4;
                v
            };
            to_ids.push(to_id);
        }
        references.push(ItemReference {
            ref_type: child.box_type,
            from_id,
            to_ids,
        });
    }
    Ok(())
}

fn parse_iprp(
    payload: &[u8],
    properties: &mut Vec<ItemProperty>,
    item_properties: &mut HashMap<u32, Vec<usize>>,
) -> Result<(), String> {
    for child in iter_boxes(payload)? {
        match &child.box_type {
            b"ipco" => {
                for prop in iter_boxes(child.payload)? {
                    properties.push(parse_property(prop)?);
                }
            }
            b"ipma" => {
                parse_ipma(child.payload, item_properties)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_property(prop: BoxSlice<'_>) -> Result<ItemProperty, String> {
    let p = prop.payload;
    match &prop.box_type {
        b"ispe" => {
            if p.len() < 12 {
                return Err("Invalid input: truncated ispe property.".to_string());
            }
            let width = read_u32(p, 4).unwrap();
            let height = read_u32(p, 8).unwrap();
            Ok(ItemProperty::Ispe { width, height })
        }
        b"hvcC" => Ok(ItemProperty::HvcC(p.to_vec())),
        b"av1C" => Ok(ItemProperty::Av1C(p.to_vec())),
        b"colr" => {
            if p.len() < 4 {
                return Ok(ItemProperty::Unknown(prop.box_type));
            }
            match &p[0..4] {
                b"nclx" if p.len() >= 11 => Ok(ItemProperty::ColrNclx(NclxColor {
                    primaries: read_u16(p, 4).unwrap(),
                    transfer: read_u16(p, 6).unwrap(),
                    matrix: read_u16(p, 8).unwrap(),
                    full_range: (p[10] & 0x80) != 0,
                })),
                b"prof" | b"rICC" => Ok(ItemProperty::ColrIcc(p[4..].to_vec())),
                _ => Ok(ItemProperty::Unknown(prop.box_type)),
            }
        }
        b"irot" => {
            if p.is_empty() {
                return Err("Invalid input: truncated irot property.".to_string());
            }
            let angle = u16::from(p[0] & 0x03) * 90;
            Ok(ItemProperty::Irot(angle))
        }
        b"imir" => {
            if p.is_empty() {
                return Err("Invalid input: truncated imir property.".to_string());
            }
            Ok(ItemProperty::Imir(p[0] & 0x01))
        }
        b"clap" => {
            if p.len() < 32 {
                return Err("Invalid input: truncated clap property.".to_string());
            }
            Ok(ItemProperty::Clap(CleanAperture {
                width_n: read_u32(p, 0).unwrap(),
                width_d: read_u32(p, 4).unwrap(),
                height_n: read_u32(p, 8).unwrap(),
                height_d: read_u32(p, 12).unwrap(),
                horiz_off_n: read_i32(p, 16).unwrap(),
                horiz_off_d: read_u32(p, 20).unwrap(),
                vert_off_n: read_i32(p, 24).unwrap(),
                vert_off_d: read_u32(p, 28).unwrap(),
            }))
        }
        b"auxC" => {
            if p.len() < 4 {
                return Err("Invalid input: truncated auxC property.".to_string());
            }
            let rest = &p[4..];
            let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
            let urn = String::from_utf8_lossy(&rest[..nul]).into_owned();
            Ok(ItemProperty::AuxC(urn))
        }
        b"pixi" => {
            if p.len() < 5 {
                return Ok(ItemProperty::Unknown(prop.box_type));
            }
            let count = p[4] as usize;
            let end = (5 + count).min(p.len());
            Ok(ItemProperty::Pixi(p[5..end].to_vec()))
        }
        other => Ok(ItemProperty::Unknown(*other)),
    }
}

fn parse_ipma(
    payload: &[u8],
    item_properties: &mut HashMap<u32, Vec<usize>>,
) -> Result<(), String> {
    if payload.len() < 8 {
        return Err("Invalid input: truncated ipma box.".to_string());
    }
    let version = payload[0];
    let flags = u32::from_be_bytes([0, payload[1], payload[2], payload[3]]);
    let entry_count = read_u32(payload, 4).unwrap();
    let mut off = 8usize;
    for _ in 0..entry_count {
        let item_id = if version < 1 {
            let id = u32::from(read_u16(payload, off).ok_or("truncated ipma item_id")?);
            off += 2;
            id
        } else {
            let id = read_u32(payload, off).ok_or("truncated ipma v1 item_id")?;
            off += 4;
            id
        };
        let assoc_count = *payload.get(off).ok_or("truncated ipma assoc_count")? as usize;
        off += 1;
        let list = item_properties.entry(item_id).or_default();
        for _ in 0..assoc_count {
            let prop_index = if (flags & 1) != 0 {
                let raw = read_u16(payload, off).ok_or("truncated ipma 16-bit prop")?;
                off += 2;
                (raw & 0x7fff) as usize
            } else {
                let raw = *payload.get(off).ok_or("truncated ipma 8-bit prop")?;
                off += 1;
                (raw & 0x7f) as usize
            };
            if prop_index > 0 {
                list.push(prop_index - 1);
            }
        }
    }
    Ok(())
}
