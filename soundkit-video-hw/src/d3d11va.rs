//! Pure-Rust Windows D3D11VA hardware video decoding & FIFO surface ring.
//!
//! Zero C source files and zero external COM crates:
//! - Portable DXVA / D3D11VA profile GUIDs, ABI-checked `#[repr(C)]` parameter
//!   structures, and strict-FIFO [`D3D11SurfaceRing`] compile and unit-test on
//!   every platform.
//! - On `#[cfg(target_os = "windows")]`, [`D3D11VaBackend`] binds directly to
//!   `d3d11.dll` (`D3D11CreateDevice`, `ID3D11VideoDevice`, `ID3D11VideoContext`,
//!   `ID3D11VideoDecoder`, `ID3D11Texture2D` array with `D3D11_BIND_DECODER`,
//!   and staging readback only when `output_frame == true`).

use crate::scrub::HwCodec;
use std::collections::VecDeque;

/// Windows COM `GUID` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DxvaProfileGuid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

/// `D3D11_DECODER_PROFILE_H264_VLD_NOFGT` (`{1b81be68-a0c7-11d3-b984-00c04f2e73c5}`).
pub const D3D11_DECODER_PROFILE_H264_VLD_NOFGT: DxvaProfileGuid = DxvaProfileGuid {
    data1: 0x1b81_be68,
    data2: 0xa0c7,
    data3: 0x11d3,
    data4: [0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5],
};

/// `D3D11_DECODER_PROFILE_HEVC_VLD_MAIN` (`{5b11d51b-2f4c-4452-bcc3-09f2a1160cc0}`).
pub const D3D11_DECODER_PROFILE_HEVC_VLD_MAIN: DxvaProfileGuid = DxvaProfileGuid {
    data1: 0x5b11_d51b,
    data2: 0x2f4c,
    data3: 0x4452,
    data4: [0xbc, 0xc3, 0x09, 0xf2, 0xa1, 0x16, 0x0c, 0xc0],
};

/// `D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10` (`{107af0e0-ef1a-4d19-aba8-67a163073d13}`).
pub const D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10: DxvaProfileGuid = DxvaProfileGuid {
    data1: 0x107a_f0e0,
    data2: 0xef1a,
    data3: 0x4d19,
    data4: [0xab, 0xa8, 0x67, 0xa1, 0x63, 0x07, 0x3d, 0x13],
};

/// `D3D11_DECODER_PROFILE_AV1_VLD_PROFILE0` (`{b8be4ccb-cf53-46ba-8d59-d6b8a6da5d2a}`).
pub const D3D11_DECODER_PROFILE_AV1_VLD_PROFILE0: DxvaProfileGuid = DxvaProfileGuid {
    data1: 0xb8be_4ccb,
    data2: 0xcf53,
    data3: 0x46ba,
    data4: [0x8d, 0x59, 0xd6, 0xb8, 0xa6, 0xda, 0x5d, 0x2a],
};

/// `D3D11_DECODER_PROFILE_VP9_VLD_PROFILE0` (`{463707f8-a1d0-4585-876d-83aa6d60b89e}`).
pub const D3D11_DECODER_PROFILE_VP9_VLD_PROFILE0: DxvaProfileGuid = DxvaProfileGuid {
    data1: 0x4637_07f8,
    data2: 0xa1d0,
    data3: 0x4585,
    data4: [0x87, 0x6d, 0x83, 0xaa, 0x6d, 0x60, 0xb8, 0x9e],
};

pub const DXGI_FORMAT_NV12: u32 = 103;
pub const DXGI_FORMAT_P010: u32 = 104;

/// Resolve the D3D11VA decoder profile GUID and DXGI output format for a codec + bit depth.
pub fn select_d3d11_profile(codec: HwCodec, bit_depth: u8) -> (DxvaProfileGuid, u32) {
    let dxgi_format = if bit_depth > 8 {
        DXGI_FORMAT_P010
    } else {
        DXGI_FORMAT_NV12
    };
    let guid = match (codec, bit_depth > 8) {
        (HwCodec::H264, _) => D3D11_DECODER_PROFILE_H264_VLD_NOFGT,
        (HwCodec::Hevc, false) => D3D11_DECODER_PROFILE_HEVC_VLD_MAIN,
        (HwCodec::Hevc, true) => D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10,
        (HwCodec::Av1, _) => D3D11_DECODER_PROFILE_AV1_VLD_PROFILE0,
        (HwCodec::Vp9, _) => D3D11_DECODER_PROFILE_VP9_VLD_PROFILE0,
    };
    (guid, dxgi_format)
}

/// `D3D11_VIDEO_DECODER_DESC` (`#[repr(C)]`, 28 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D11VideoDecoderDesc {
    pub guid: DxvaProfileGuid,
    pub sample_width: u32,
    pub sample_height: u32,
    pub output_format: u32,
}

/// `D3D11_VIDEO_DECODER_CONFIG` (`#[repr(C)]`, 100 bytes: 3 GUIDs + 12 `u32` + 2 `u16`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D11VideoDecoderConfig {
    pub guid_config_bitstream_encryption: DxvaProfileGuid,
    pub guid_config_mb_control_encryption: DxvaProfileGuid,
    pub guid_config_resid_diff_encryption: DxvaProfileGuid,
    pub config_bitstream_raw: u32,
    pub config_mb_control_raster_order: u32,
    pub config_resid_diff_host: u32,
    pub config_spatial_resid8: u32,
    pub config_resid8_subtraction: u32,
    pub config_spatial_host8_or9_clipping: u32,
    pub config_spatial_resid_interleaved: u32,
    pub config_intra_resid_unsigned: u32,
    pub config_resid_diff_accelerator: u32,
    pub config_host_inverse_scan: u32,
    pub config_specific_idct: u32,
    pub config_4_grouped_coefs: u32,
    pub config_min_render_target_buff_count: u16,
    pub config_decoder_specific: u16,
}

/// `D3D11_VIDEO_DECODER_BUFFER_DESC` (`#[repr(C)]`, 40 bytes on 64-bit Windows).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D11VideoDecoderBufferDesc {
    pub buffer_type: u32,
    pub buffer_index: u32,
    pub data_offset: u32,
    pub data_size: u32,
    pub first_mb_address: u32,
    pub num_mbs_in_buffer: u32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub reserved_bits: u32,
    pub iv: *mut std::ffi::c_void,
    pub iv_size: u32,
    pub partial_encryption: i32,
    pub encrypted_block_info: [u32; 3],
}

/// Strict-FIFO allocator for D3D11 `Texture2D` array slice indices (`0..array_size`).
///
/// Always reuses the *oldest* returned slice index instead of LIFO, preventing
/// Windows GPU drivers from stalling on an in-flight decode target during rapid
/// timeline scrubbing.
#[derive(Clone, Debug)]
pub struct D3D11SurfaceRing {
    array_size: u32,
    free_slices: VecDeque<u32>,
    in_use: Vec<bool>,
}

impl D3D11SurfaceRing {
    pub fn new(array_size: u32) -> Self {
        let size = array_size.max(4);
        let mut free_slices = VecDeque::with_capacity(size as usize);
        for i in 0..size {
            free_slices.push_back(i);
        }
        Self {
            array_size: size,
            free_slices,
            in_use: vec![false; size as usize],
        }
    }

    pub fn array_size(&self) -> u32 {
        self.array_size
    }

    /// Acquire the oldest free `Texture2D` array slice index in strict FIFO order.
    pub fn acquire_slice(&mut self) -> Option<u32> {
        let idx = self.free_slices.pop_front()?;
        self.in_use[idx as usize] = true;
        Some(idx)
    }

    /// Release a completed slice index back to the tail of the FIFO ring.
    pub fn release_slice(&mut self, slice_idx: u32) {
        let i = slice_idx as usize;
        if i < self.in_use.len() && self.in_use[i] {
            self.in_use[i] = false;
            self.free_slices.push_back(slice_idx);
        }
    }

    pub fn available_count(&self) -> usize {
        self.free_slices.len()
    }
}

#[cfg(target_os = "windows")]
mod win_impl {
    use super::*;
    use crate::scrub::{
        HwDecodeRequest, HwDecodedSurface, HwDecoderBackend, HwPixelFormat, HwPlane,
        HwSessionConfig,
    };
    use std::ffi::c_void;
    use std::ptr;

    type HRESULT = i32;

    const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;
    const D3D11_CREATE_DEVICE_VIDEO_SUPPORT: u32 = 0x800;
    const D3D11_SDK_VERSION: u32 = 7;
    const D3D11_USAGE_DEFAULT: u32 = 0;
    const D3D11_USAGE_STAGING: u32 = 3;
    const D3D11_BIND_DECODER: u32 = 0x200;
    const D3D11_CPU_ACCESS_READ: u32 = 0x20000;
    const D3D11_MAP_READ: u32 = 1;
    const D3D11_VDOV_DIMENSION_TEXTURE2D: u32 = 1;
    const D3D11_VIDEO_DECODER_BUFFER_BITSTREAM: u32 = 5;

    const IID_ID3D11_VIDEO_DEVICE: DxvaProfileGuid = DxvaProfileGuid {
        data1: 0x10ec_4d5b,
        data2: 0x975a,
        data3: 0x4689,
        data4: [0xb9, 0xe4, 0xd0, 0xaa, 0xc3, 0x0f, 0xe3, 0x33],
    };

    const IID_ID3D11_VIDEO_CONTEXT: DxvaProfileGuid = DxvaProfileGuid {
        data1: 0x61f2_1c45,
        data2: 0x3c0e,
        data3: 0x4a74,
        data4: [0x9c, 0xea, 0x67, 0x10, 0x0d, 0x9a, 0xbe, 0x5e],
    };

    #[repr(C)]
    struct DxgiSampleDesc {
        count: u32,
        quality: u32,
    }

    #[repr(C)]
    struct D3D11Texture2DDesc {
        width: u32,
        height: u32,
        mip_levels: u32,
        array_size: u32,
        format: u32,
        sample_desc: DxgiSampleDesc,
        usage: u32,
        bind_flags: u32,
        cpu_access_flags: u32,
        misc_flags: u32,
    }

    #[repr(C)]
    struct D3D11VideoDecoderOutputViewDesc {
        decode_profile: DxvaProfileGuid,
        view_dimension: u32,
        array_slice: u32,
    }

    #[repr(C)]
    struct D3D11MappedSubresource {
        p_data: *mut u8,
        row_pitch: u32,
        depth_pitch: u32,
    }

    #[repr(C)]
    struct ComObject {
        vtbl: *const *const c_void,
    }

    #[inline]
    unsafe fn com_release(obj: *mut c_void) {
        if !obj.is_null() {
            let vtbl = (*(obj as *const ComObject)).vtbl;
            let release: extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            release(obj);
        }
    }

    #[inline]
    unsafe fn com_query_interface(
        obj: *mut c_void,
        iid: &DxvaProfileGuid,
        out: *mut *mut c_void,
    ) -> HRESULT {
        let vtbl = (*(obj as *const ComObject)).vtbl;
        let qi: extern "system" fn(*mut c_void, *const DxvaProfileGuid, *mut *mut c_void) -> HRESULT =
            std::mem::transmute(*vtbl.add(0));
        qi(obj, iid, out)
    }

    #[link(name = "d3d11")]
    extern "system" {
        fn D3D11CreateDevice(
            adapter: *mut c_void,
            driver_type: u32,
            software: *mut c_void,
            flags: u32,
            feature_levels: *const u32,
            feature_level_count: u32,
            sdk_version: u32,
            device_out: *mut *mut c_void,
            feature_level_out: *mut u32,
            immediate_context_out: *mut *mut c_void,
        ) -> HRESULT;
    }

    /// Native Windows D3D11VA hardware decoder backend (pure Rust COM bindings to `d3d11.dll`).
    pub struct D3D11VaBackend {
        device: *mut c_void,
        context: *mut c_void,
        video_device: *mut c_void,
        video_context: *mut c_void,
        video_decoder: *mut c_void,
        decode_texture: *mut c_void,
        staging_texture: *mut c_void,
        output_views: Vec<*mut c_void>,
        ring: D3D11SurfaceRing,
        width: u32,
        height: u32,
        bit_depth: u8,
        dxgi_format: u32,
    }

    impl Drop for D3D11VaBackend {
        fn drop(&mut self) {
            unsafe {
                for &v in &self.output_views {
                    com_release(v);
                }
                com_release(self.staging_texture);
                com_release(self.decode_texture);
                com_release(self.video_decoder);
                com_release(self.video_context);
                com_release(self.video_device);
                com_release(self.context);
                com_release(self.device);
            }
        }
    }

    impl HwDecoderBackend for D3D11VaBackend {
        fn backend_name(&self) -> &'static str {
            "D3D11VA (Windows Direct3D 11 Video Acceleration)"
        }

        fn open(config: &HwSessionConfig) -> Result<Self, String> {
            let (profile_guid, dxgi_format) = select_d3d11_profile(config.codec, config.bit_depth);
            let array_size = (config.surface_pool_size as u32).max(16);

            let mut device: *mut c_void = ptr::null_mut();
            let mut context: *mut c_void = ptr::null_mut();
            let mut feature_level = 0u32;
            let hr = unsafe {
                D3D11CreateDevice(
                    ptr::null_mut(),
                    D3D_DRIVER_TYPE_HARDWARE,
                    ptr::null_mut(),
                    D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
                    ptr::null(),
                    0,
                    D3D11_SDK_VERSION,
                    &mut device,
                    &mut feature_level,
                    &mut context,
                )
            };
            if hr < 0 || device.is_null() || context.is_null() {
                return Err(format!("D3D11CreateDevice failed (HRESULT=0x{:08x})", hr as u32));
            }

            let mut video_device: *mut c_void = ptr::null_mut();
            let mut video_context: *mut c_void = ptr::null_mut();
            unsafe {
                let hr1 = com_query_interface(device, &IID_ID3D11_VIDEO_DEVICE, &mut video_device);
                let hr2 =
                    com_query_interface(context, &IID_ID3D11_VIDEO_CONTEXT, &mut video_context);
                if hr1 < 0 || hr2 < 0 || video_device.is_null() || video_context.is_null() {
                    com_release(video_context);
                    com_release(video_device);
                    com_release(context);
                    com_release(device);
                    return Err("ID3D11VideoDevice / ID3D11VideoContext unavailable".to_string());
                }
            }

            let desc = D3D11VideoDecoderDesc {
                guid: profile_guid,
                sample_width: config.width,
                sample_height: config.height,
                output_format: dxgi_format,
            };

            let mut cfg_count = 0u32;
            let mut decoder_cfg = unsafe { std::mem::zeroed::<D3D11VideoDecoderConfig>() };
            let mut video_decoder: *mut c_void = ptr::null_mut();
            let mut decode_texture: *mut c_void = ptr::null_mut();
            let mut staging_texture: *mut c_void = ptr::null_mut();
            let mut output_views = Vec::with_capacity(array_size as usize);

            unsafe {
                let vd_vtbl = (*(video_device as *const ComObject)).vtbl;
                // ID3D11VideoDevice vtable indices:
                // 3: CreateVideoDecoder, 4: CreateVideoProcessor,
                // 5: CreateAuthenticatedChannel, 6: CreateCryptoSession,
                // 7: CreateVideoDecoderOutputView, ...
                // 10: GetVideoDecoderProfileCount, 11: GetVideoDecoderProfile,
                // 12: CheckVideoDecoderFormat, 13: GetVideoDecoderConfigCount,
                // 14: GetVideoDecoderConfig
                let get_cfg_count: extern "system" fn(
                    *mut c_void,
                    *const D3D11VideoDecoderDesc,
                    *mut u32,
                ) -> HRESULT = std::mem::transmute(*vd_vtbl.add(13));
                let hr = get_cfg_count(video_device, &desc, &mut cfg_count);
                if hr < 0 || cfg_count == 0 {
                    com_release(video_context);
                    com_release(video_device);
                    com_release(context);
                    com_release(device);
                    return Err(format!(
                        "D3D11VA profile unsupported on GPU (HRESULT=0x{:08x}, configs={cfg_count})",
                        hr as u32
                    ));
                }

                let get_cfg: extern "system" fn(
                    *mut c_void,
                    *const D3D11VideoDecoderDesc,
                    u32,
                    *mut D3D11VideoDecoderConfig,
                ) -> HRESULT = std::mem::transmute(*vd_vtbl.add(14));
                let hr = get_cfg(video_device, &desc, 0, &mut decoder_cfg);
                if hr < 0 {
                    com_release(video_context);
                    com_release(video_device);
                    com_release(context);
                    com_release(device);
                    return Err(format!("GetVideoDecoderConfig failed (0x{:08x})", hr as u32));
                }

                let create_dec: extern "system" fn(
                    *mut c_void,
                    *const D3D11VideoDecoderDesc,
                    *const D3D11VideoDecoderConfig,
                    *mut *mut c_void,
                ) -> HRESULT = std::mem::transmute(*vd_vtbl.add(3));
                let hr = create_dec(video_device, &desc, &decoder_cfg, &mut video_decoder);
                if hr < 0 || video_decoder.is_null() {
                    com_release(video_context);
                    com_release(video_device);
                    com_release(context);
                    com_release(device);
                    return Err(format!("CreateVideoDecoder failed (0x{:08x})", hr as u32));
                }

                // Allocate Texture2D array for FIFO decode surfaces (D3D11_BIND_DECODER).
                let dev_vtbl = (*(device as *const ComObject)).vtbl;
                let create_tex2d: extern "system" fn(
                    *mut c_void,
                    *const D3D11Texture2DDesc,
                    *const c_void,
                    *mut *mut c_void,
                ) -> HRESULT = std::mem::transmute(*dev_vtbl.add(5));

                let tex_desc = D3D11Texture2DDesc {
                    width: config.width,
                    height: config.height,
                    mip_levels: 1,
                    array_size,
                    format: dxgi_format,
                    sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_DECODER,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                };
                let hr = create_tex2d(device, &tex_desc, ptr::null(), &mut decode_texture);
                if hr < 0 || decode_texture.is_null() {
                    com_release(video_decoder);
                    com_release(video_context);
                    com_release(video_device);
                    com_release(context);
                    com_release(device);
                    return Err(format!("CreateTexture2D(DECODER) failed (0x{:08x})", hr as u32));
                }

                // Staging Texture2D (array_size=1) for CPU readback ONLY on target frames.
                let staging_desc = D3D11Texture2DDesc {
                    width: config.width,
                    height: config.height,
                    mip_levels: 1,
                    array_size: 1,
                    format: dxgi_format,
                    sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                    usage: D3D11_USAGE_STAGING,
                    bind_flags: 0,
                    cpu_access_flags: D3D11_CPU_ACCESS_READ,
                    misc_flags: 0,
                };
                let hr = create_tex2d(device, &staging_desc, ptr::null(), &mut staging_texture);
                if hr < 0 || staging_texture.is_null() {
                    com_release(decode_texture);
                    com_release(video_decoder);
                    com_release(video_context);
                    com_release(video_device);
                    com_release(context);
                    com_release(device);
                    return Err(format!("CreateTexture2D(STAGING) failed (0x{:08x})", hr as u32));
                }

                let create_view: extern "system" fn(
                    *mut c_void,
                    *mut c_void,
                    *const D3D11VideoDecoderOutputViewDesc,
                    *mut *mut c_void,
                ) -> HRESULT = std::mem::transmute(*vd_vtbl.add(7));
                for slice_idx in 0..array_size {
                    let view_desc = D3D11VideoDecoderOutputViewDesc {
                        decode_profile: profile_guid,
                        view_dimension: D3D11_VDOV_DIMENSION_TEXTURE2D,
                        array_slice: slice_idx,
                    };
                    let mut view: *mut c_void = ptr::null_mut();
                    let hr = create_view(video_device, decode_texture, &view_desc, &mut view);
                    if hr < 0 || view.is_null() {
                        for &v in &output_views {
                            com_release(v);
                        }
                        com_release(staging_texture);
                        com_release(decode_texture);
                        com_release(video_decoder);
                        com_release(video_context);
                        com_release(video_device);
                        com_release(context);
                        com_release(device);
                        return Err(format!(
                            "CreateVideoDecoderOutputView[{slice_idx}] failed (0x{:08x})",
                            hr as u32
                        ));
                    }
                    output_views.push(view);
                }
            }

            Ok(Self {
                device,
                context,
                video_device,
                video_context,
                video_decoder,
                decode_texture,
                staging_texture,
                output_views,
                ring: D3D11SurfaceRing::new(array_size),
                width: config.width,
                height: config.height,
                bit_depth: config.bit_depth,
                dxgi_format,
            })
        }

        fn decode_unit(
            &mut self,
            request: HwDecodeRequest<'_>,
        ) -> Result<Option<HwDecodedSurface>, String> {
            let slice_idx = self
                .ring
                .acquire_slice()
                .ok_or_else(|| "D3D11VA FIFO surface ring exhausted".to_string())?;
            let view = self.output_views[slice_idx as usize];

            unsafe {
                let vc_vtbl = (*(self.video_context as *const ComObject)).vtbl;
                // ID3D11VideoContext vtable indices:
                // 7: GetDecoderBuffer, 8: ReleaseDecoderBuffer,
                // 9: DecoderBeginFrame, 10: DecoderEndFrame, 11: SubmitDecoderBuffers
                let begin_frame: extern "system" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    u32,
                    *const c_void,
                ) -> HRESULT = std::mem::transmute(*vc_vtbl.add(9));
                let hr = begin_frame(self.video_context, self.video_decoder, view, 0, ptr::null());
                if hr < 0 {
                    self.ring.release_slice(slice_idx);
                    return Err(format!("DecoderBeginFrame failed (0x{:08x})", hr as u32));
                }

                let get_buf: extern "system" fn(
                    *mut c_void,
                    *mut c_void,
                    u32,
                    *mut u32,
                    *mut *mut c_void,
                ) -> HRESULT = std::mem::transmute(*vc_vtbl.add(7));
                let mut buf_size = 0u32;
                let mut buf_ptr: *mut c_void = ptr::null_mut();
                let hr = get_buf(
                    self.video_context,
                    self.video_decoder,
                    D3D11_VIDEO_DECODER_BUFFER_BITSTREAM,
                    &mut buf_size,
                    &mut buf_ptr,
                );
                if hr >= 0 && !buf_ptr.is_null() {
                    let copy_len = request.sample_data.len().min(buf_size as usize);
                    ptr::copy_nonoverlapping(
                        request.sample_data.as_ptr(),
                        buf_ptr as *mut u8,
                        copy_len,
                    );
                    let release_buf: extern "system" fn(*mut c_void, *mut c_void, u32) -> HRESULT =
                        std::mem::transmute(*vc_vtbl.add(8));
                    let _ = release_buf(
                        self.video_context,
                        self.video_decoder,
                        D3D11_VIDEO_DECODER_BUFFER_BITSTREAM,
                    );

                    let desc = D3D11VideoDecoderBufferDesc {
                        buffer_type: D3D11_VIDEO_DECODER_BUFFER_BITSTREAM,
                        data_size: copy_len as u32,
                        ..Default::default()
                    };
                    let submit: extern "system" fn(
                        *mut c_void,
                        *mut c_void,
                        u32,
                        *const D3D11VideoDecoderBufferDesc,
                    ) -> HRESULT = std::mem::transmute(*vc_vtbl.add(11));
                    let _ = submit(self.video_context, self.video_decoder, 1, &desc);
                }

                let end_frame: extern "system" fn(*mut c_void, *mut c_void) -> HRESULT =
                    std::mem::transmute(*vc_vtbl.add(10));
                let _ = end_frame(self.video_context, self.video_decoder);

                if !request.output_frame {
                    self.ring.release_slice(slice_idx);
                    return Ok(None);
                }

                // Copy only the requested target frame slice into the CPU-readable staging surface.
                let ctx_vtbl = (*(self.context as *const ComObject)).vtbl;
                // ID3D11DeviceContext::CopySubresourceRegion = vtbl[46], Map = vtbl[14], Unmap = vtbl[15]
                let copy_sub: extern "system" fn(
                    *mut c_void,
                    *mut c_void,
                    u32,
                    u32,
                    u32,
                    u32,
                    *mut c_void,
                    u32,
                    *const c_void,
                ) = std::mem::transmute(*ctx_vtbl.add(46));
                copy_sub(
                    self.context,
                    self.staging_texture,
                    0,
                    0,
                    0,
                    0,
                    self.decode_texture,
                    slice_idx,
                    ptr::null(),
                );

                let map_fn: extern "system" fn(
                    *mut c_void,
                    *mut c_void,
                    u32,
                    u32,
                    u32,
                    *mut D3D11MappedSubresource,
                ) -> HRESULT = std::mem::transmute(*ctx_vtbl.add(14));
                let unmap_fn: extern "system" fn(*mut c_void, *mut c_void, u32) =
                    std::mem::transmute(*ctx_vtbl.add(15));
                let mut mapped = D3D11MappedSubresource {
                    p_data: ptr::null_mut(),
                    row_pitch: 0,
                    depth_pitch: 0,
                };
                let hr = map_fn(
                    self.context,
                    self.staging_texture,
                    0,
                    D3D11_MAP_READ,
                    0,
                    &mut mapped,
                );
                let result = if hr >= 0 && !mapped.p_data.is_null() {
                    let pitch = mapped.row_pitch as usize;
                    let y_bytes = pitch * (self.height as usize);
                    let uv_h = (self.height / 2) as usize;
                    let uv_bytes = pitch * uv_h;
                    let y_data = std::slice::from_raw_parts(mapped.p_data, y_bytes).to_vec();
                    let uv_data =
                        std::slice::from_raw_parts(mapped.p_data.add(y_bytes), uv_bytes).to_vec();
                    unmap_fn(self.context, self.staging_texture, 0);
                    let format = if self.dxgi_format == DXGI_FORMAT_P010 {
                        HwPixelFormat::P010
                    } else {
                        HwPixelFormat::Nv12
                    };
                    Ok(Some(HwDecodedSurface {
                        width: self.width,
                        height: self.height,
                        bit_depth: self.bit_depth,
                        format,
                        pts: request.pts,
                        planes: vec![
                            HwPlane {
                                width: self.width,
                                height: self.height,
                                stride: mapped.row_pitch,
                                data: y_data,
                            },
                            HwPlane {
                                width: self.width / 2,
                                height: self.height / 2,
                                stride: mapped.row_pitch,
                                data: uv_data,
                            },
                        ],
                    }))
                } else {
                    Err(format!("D3D11 staging Map failed (0x{:08x})", hr as u32))
                };
                self.ring.release_slice(slice_idx);
                result
            }
        }

        fn flush(&mut self) -> Result<Vec<HwDecodedSurface>, String> {
            Ok(Vec::new())
        }
    }
}

#[cfg(target_os = "windows")]
pub use win_impl::D3D11VaBackend;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d3d11_profile_selection_and_abi_sizes() {
        assert_eq!(std::mem::size_of::<DxvaProfileGuid>(), 16);
        assert_eq!(std::mem::size_of::<D3D11VideoDecoderDesc>(), 28);
        assert_eq!(std::mem::size_of::<D3D11VideoDecoderConfig>(), 100);

        let (g1, fmt1) = select_d3d11_profile(HwCodec::H264, 8);
        assert_eq!(g1, D3D11_DECODER_PROFILE_H264_VLD_NOFGT);
        assert_eq!(fmt1, DXGI_FORMAT_NV12);

        let (g2, fmt2) = select_d3d11_profile(HwCodec::Hevc, 10);
        assert_eq!(g2, D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10);
        assert_eq!(fmt2, DXGI_FORMAT_P010);

        let (g3, fmt3) = select_d3d11_profile(HwCodec::Av1, 10);
        assert_eq!(g3, D3D11_DECODER_PROFILE_AV1_VLD_PROFILE0);
        assert_eq!(fmt3, DXGI_FORMAT_P010);
    }

    #[test]
    fn d3d11_surface_ring_cycles_in_strict_fifo_order() {
        let mut ring = D3D11SurfaceRing::new(4);
        let s0 = ring.acquire_slice().unwrap();
        let s1 = ring.acquire_slice().unwrap();
        let s2 = ring.acquire_slice().unwrap();
        let s3 = ring.acquire_slice().unwrap();
        assert_eq!([s0, s1, s2, s3], [0, 1, 2, 3]);
        assert_eq!(ring.acquire_slice(), None);

        ring.release_slice(s2);
        ring.release_slice(s0);
        // Must hand back s2 BEFORE s0 (FIFO, not LIFO)
        assert_eq!(ring.acquire_slice(), Some(2));
        assert_eq!(ring.acquire_slice(), Some(0));
    }
}
