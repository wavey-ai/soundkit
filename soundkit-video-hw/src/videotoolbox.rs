//! Direct pure-Rust macOS VideoToolbox hardware decoder backend.
//!
//! Links directly to Apple's `VideoToolbox`, `CoreMedia`, `CoreVideo`, and
//! `CoreFoundation` frameworks with zero C source files and zero C codec libraries.
//! Uses `kVTDecodeFrame_DoNotOutputFrame` on preroll reference frames so the
//! Apple Silicon Media Engine decodes references without output/readback overhead.

use crate::scrub::{
    HwCodec, HwDecodeRequest, HwDecodedSurface, HwDecoderBackend, HwPixelFormat, HwPlane,
    HwSessionConfig,
};
use std::ffi::c_void;
use std::ptr;

type OSStatus = i32;
type CFIndex = isize;
type CFTypeRef = *const c_void;
type CFAllocatorRef = *const c_void;
type CFDictionaryRef = *const c_void;
type CFMutableDictionaryRef = *mut c_void;
type CFStringRef = *const c_void;
type CFNumberRef = *const c_void;
type CFBooleanRef = *const c_void;
type CMFormatDescriptionRef = *const c_void;
type CMBlockBufferRef = *mut c_void;
type CMSampleBufferRef = *mut c_void;
type CVPixelBufferRef = *mut c_void;
type CVImageBufferRef = *mut c_void;
type VTDecompressionSessionRef = *mut c_void;

const K_CF_NUMBER_SINT32_TYPE: CFIndex = 3;
const K_CV_PIXEL_BUFFER_LOCK_READ_ONLY: u64 = 1;
const K_VT_DECODE_FRAME_DO_NOT_OUTPUT_FRAME: u32 = 1 << 1;

// FourCC constants (big-endian packed u32)
const K_CV_PIXEL_FORMAT_420V: i32 = u32::from_be_bytes(*b"420v") as i32; // NV12 8-bit video range
const K_CV_PIXEL_FORMAT_X420: i32 = u32::from_be_bytes(*b"x420") as i32; // P010 10-bit video range

#[repr(C)]
#[derive(Clone, Copy)]
struct CMTime {
    value: i64,
    timescale: i32,
    flags: u32,
    epoch: i64,
}

const K_CM_TIME_INVALID: CMTime = CMTime {
    value: 0,
    timescale: 0,
    flags: 0,
    epoch: 0,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct CMSampleTimingInfo {
    duration: CMTime,
    presentation_time_stamp: CMTime,
    decode_time_stamp: CMTime,
}

#[repr(C)]
struct VTDecompressionOutputCallbackRecord {
    callback: extern "C" fn(
        decompression_output_ref_con: *mut c_void,
        source_frame_ref_con: *mut c_void,
        status: OSStatus,
        info_flags: u32,
        image_buffer: CVImageBufferRef,
        presentation_time_stamp: CMTime,
        presentation_duration: CMTime,
    ),
    ref_con: *mut c_void,
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    static kCFAllocatorDefault: CFAllocatorRef;
    static kCFAllocatorNull: CFAllocatorRef;
    static kCFBooleanTrue: CFBooleanRef;
    static kCFTypeDictionaryKeyCallBacks: c_void;
    static kCFTypeDictionaryValueCallBacks: c_void;

    fn CFRelease(cf: CFTypeRef);
    fn CFDictionaryCreateMutable(
        allocator: CFAllocatorRef,
        capacity: CFIndex,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> CFMutableDictionaryRef;
    fn CFDictionarySetValue(
        dict: CFMutableDictionaryRef,
        key: *const c_void,
        value: *const c_void,
    );
    fn CFNumberCreate(
        allocator: CFAllocatorRef,
        the_type: CFIndex,
        value_ptr: *const c_void,
    ) -> CFNumberRef;
}

#[link(name = "CoreVideo", kind = "framework")]
extern "C" {
    static kCVPixelBufferPixelFormatTypeKey: CFStringRef;

    fn CVPixelBufferLockBaseAddress(pixel_buffer: CVPixelBufferRef, lock_flags: u64) -> i32;
    fn CVPixelBufferUnlockBaseAddress(pixel_buffer: CVPixelBufferRef, unlock_flags: u64) -> i32;
    fn CVPixelBufferGetWidth(pixel_buffer: CVPixelBufferRef) -> usize;
    fn CVPixelBufferGetHeight(pixel_buffer: CVPixelBufferRef) -> usize;
    fn CVPixelBufferGetPlaneCount(pixel_buffer: CVPixelBufferRef) -> usize;
    fn CVPixelBufferGetWidthOfPlane(pixel_buffer: CVPixelBufferRef, plane_index: usize) -> usize;
    fn CVPixelBufferGetHeightOfPlane(pixel_buffer: CVPixelBufferRef, plane_index: usize) -> usize;
    fn CVPixelBufferGetBytesPerRowOfPlane(
        pixel_buffer: CVPixelBufferRef,
        plane_index: usize,
    ) -> usize;
    fn CVPixelBufferGetBaseAddressOfPlane(
        pixel_buffer: CVPixelBufferRef,
        plane_index: usize,
    ) -> *const u8;
    fn CVPixelBufferGetPixelFormatType(pixel_buffer: CVPixelBufferRef) -> u32;
}

#[link(name = "CoreMedia", kind = "framework")]
extern "C" {
    fn CMVideoFormatDescriptionCreateFromH264ParameterSets(
        allocator: CFAllocatorRef,
        parameter_set_count: usize,
        parameter_set_pointers: *const *const u8,
        parameter_set_sizes: *const usize,
        nal_unit_header_length: i32,
        format_description_out: *mut CMFormatDescriptionRef,
    ) -> OSStatus;

    fn CMVideoFormatDescriptionCreateFromHEVCParameterSets(
        allocator: CFAllocatorRef,
        parameter_set_count: usize,
        parameter_set_pointers: *const *const u8,
        parameter_set_sizes: *const usize,
        nal_unit_header_length: i32,
        extensions: CFDictionaryRef,
        format_description_out: *mut CMFormatDescriptionRef,
    ) -> OSStatus;

    fn CMBlockBufferCreateWithMemoryBlock(
        structure_allocator: CFAllocatorRef,
        memory_block: *mut c_void,
        block_length: usize,
        block_allocator: CFAllocatorRef,
        custom_block_source: *const c_void,
        offset_to_data: usize,
        data_length: usize,
        flags: u32,
        block_buffer_out: *mut CMBlockBufferRef,
    ) -> OSStatus;

    fn CMSampleBufferCreateReady(
        allocator: CFAllocatorRef,
        data_buffer: CMBlockBufferRef,
        format_description: CMFormatDescriptionRef,
        num_samples: CFIndex,
        num_sample_timing_entries: CFIndex,
        sample_timing_array: *const CMSampleTimingInfo,
        num_sample_size_entries: CFIndex,
        sample_size_array: *const usize,
        sample_buffer_out: *mut CMSampleBufferRef,
    ) -> OSStatus;
}

#[link(name = "VideoToolbox", kind = "framework")]
extern "C" {
    static kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: CFStringRef;

    fn VTDecompressionSessionCreate(
        allocator: CFAllocatorRef,
        video_format_description: CMFormatDescriptionRef,
        video_decoder_specification: CFDictionaryRef,
        destination_image_buffer_attributes: CFDictionaryRef,
        output_callback: *const VTDecompressionOutputCallbackRecord,
        decompression_session_out: *mut VTDecompressionSessionRef,
    ) -> OSStatus;

    fn VTDecompressionSessionDecodeFrame(
        session: VTDecompressionSessionRef,
        sample_buffer: CMSampleBufferRef,
        decode_flags: u32,
        source_frame_ref_con: *mut c_void,
        info_flags_out: *mut u32,
    ) -> OSStatus;

    fn VTDecompressionSessionWaitForAsynchronousFrames(
        session: VTDecompressionSessionRef,
    ) -> OSStatus;

    fn VTDecompressionSessionInvalidate(session: VTDecompressionSessionRef);
}

struct CallbackBox {
    last_surface: Option<HwDecodedSurface>,
    last_error: Option<String>,
    bit_depth: u8,
}

extern "C" fn vt_output_callback(
    decompression_output_ref_con: *mut c_void,
    _source_frame_ref_con: *mut c_void,
    status: OSStatus,
    _info_flags: u32,
    image_buffer: CVImageBufferRef,
    presentation_time_stamp: CMTime,
    _presentation_duration: CMTime,
) {
    if decompression_output_ref_con.is_null() {
        return;
    }
    let state = unsafe { &mut *(decompression_output_ref_con as *mut CallbackBox) };
    if status != 0 {
        state.last_error = Some(format!("VideoToolbox decode callback status {status}"));
        return;
    }
    if image_buffer.is_null() {
        return;
    }
    let pb = image_buffer as CVPixelBufferRef;
    unsafe {
        if CVPixelBufferLockBaseAddress(pb, K_CV_PIXEL_BUFFER_LOCK_READ_ONLY) != 0 {
            state.last_error = Some("CVPixelBufferLockBaseAddress failed".to_string());
            return;
        }
        let width = CVPixelBufferGetWidth(pb) as u32;
        let height = CVPixelBufferGetHeight(pb) as u32;
        let plane_count = CVPixelBufferGetPlaneCount(pb);
        let pix_fmt = CVPixelBufferGetPixelFormatType(pb);
        let format = if pix_fmt == K_CV_PIXEL_FORMAT_X420 as u32 {
            HwPixelFormat::P010
        } else {
            HwPixelFormat::Nv12
        };
        let mut planes = Vec::with_capacity(plane_count);
        for idx in 0..plane_count {
            let pw = CVPixelBufferGetWidthOfPlane(pb, idx) as u32;
            let ph = CVPixelBufferGetHeightOfPlane(pb, idx) as u32;
            let bpr = CVPixelBufferGetBytesPerRowOfPlane(pb, idx);
            let base = CVPixelBufferGetBaseAddressOfPlane(pb, idx);
            let total_bytes = bpr * (ph as usize);
            let data = if !base.is_null() && total_bytes > 0 {
                std::slice::from_raw_parts(base, total_bytes).to_vec()
            } else {
                Vec::new()
            };
            planes.push(HwPlane {
                width: pw,
                height: ph,
                stride: bpr as u32,
                data,
            });
        }
        CVPixelBufferUnlockBaseAddress(pb, K_CV_PIXEL_BUFFER_LOCK_READ_ONLY);
        state.last_surface = Some(HwDecodedSurface {
            width,
            height,
            bit_depth: state.bit_depth,
            format,
            pts: presentation_time_stamp.value,
            planes,
        });
    }
}

/// Extract raw parameter set slices from an ISO/IEC 14496-15 `avcC` record.
fn extract_avcc_parameter_sets(avcc: &[u8]) -> Result<(Vec<&[u8]>, i32), String> {
    if avcc.len() < 7 || avcc[0] != 1 {
        return Err("invalid avcC record".to_string());
    }
    let nal_len_size = i32::from((avcc[4] & 0x03) + 1);
    let mut pos = 6usize;
    let mut sets = Vec::new();
    let sps_count = usize::from(avcc[5] & 0x1f);
    for _ in 0..sps_count {
        if pos + 2 > avcc.len() {
            return Err("truncated avcC SPS".to_string());
        }
        let len = usize::from(u16::from_be_bytes([avcc[pos], avcc[pos + 1]]));
        pos += 2;
        if pos + len > avcc.len() {
            return Err("truncated avcC SPS payload".to_string());
        }
        sets.push(&avcc[pos..pos + len]);
        pos += len;
    }
    if pos >= avcc.len() {
        return Err("truncated avcC PPS count".to_string());
    }
    let pps_count = usize::from(avcc[pos]);
    pos += 1;
    for _ in 0..pps_count {
        if pos + 2 > avcc.len() {
            return Err("truncated avcC PPS".to_string());
        }
        let len = usize::from(u16::from_be_bytes([avcc[pos], avcc[pos + 1]]));
        pos += 2;
        if pos + len > avcc.len() {
            return Err("truncated avcC PPS payload".to_string());
        }
        sets.push(&avcc[pos..pos + len]);
        pos += len;
    }
    Ok((sets, nal_len_size))
}

/// Extract raw VPS/SPS/PPS parameter set slices from an ISO/IEC 14496-15 `hvcC` record.
fn extract_hvcc_parameter_sets(hvcc: &[u8]) -> Result<(Vec<&[u8]>, i32), String> {
    if hvcc.len() < 23 || hvcc[0] != 1 {
        return Err("invalid hvcC record".to_string());
    }
    let nal_len_size = i32::from((hvcc[21] & 0x03) + 1);
    let array_count = usize::from(hvcc[22]);
    let mut pos = 23usize;
    let mut sets = Vec::new();
    for _ in 0..array_count {
        if pos + 3 > hvcc.len() {
            return Err("truncated hvcC array header".to_string());
        }
        let nal_count = usize::from(u16::from_be_bytes([hvcc[pos + 1], hvcc[pos + 2]]));
        pos += 3;
        for _ in 0..nal_count {
            if pos + 2 > hvcc.len() {
                return Err("truncated hvcC NAL length".to_string());
            }
            let len = usize::from(u16::from_be_bytes([hvcc[pos], hvcc[pos + 1]]));
            pos += 2;
            if pos + len > hvcc.len() {
                return Err("truncated hvcC NAL payload".to_string());
            }
            sets.push(&hvcc[pos..pos + len]);
            pos += len;
        }
    }
    Ok((sets, nal_len_size))
}

/// Native macOS VideoToolbox hardware decoder backend.
pub struct VideoToolboxBackend {
    format_desc: CMFormatDescriptionRef,
    session: VTDecompressionSessionRef,
    cb_box: Box<CallbackBox>,
}

impl Drop for VideoToolboxBackend {
    fn drop(&mut self) {
        unsafe {
            if !self.session.is_null() {
                VTDecompressionSessionInvalidate(self.session);
                CFRelease(self.session as CFTypeRef);
            }
            if !self.format_desc.is_null() {
                CFRelease(self.format_desc as CFTypeRef);
            }
        }
    }
}

impl HwDecoderBackend for VideoToolboxBackend {
    fn backend_name(&self) -> &'static str {
        "VideoToolbox (Apple Silicon Media Engine)"
    }

    fn open(config: &HwSessionConfig) -> Result<Self, String> {
        let mut format_desc: CMFormatDescriptionRef = ptr::null();
        let status = match config.codec {
            HwCodec::H264 => {
                let (sets, nal_len) = extract_avcc_parameter_sets(&config.codec_config)?;
                let ptrs: Vec<*const u8> = sets.iter().map(|s| s.as_ptr()).collect();
                let sizes: Vec<usize> = sets.iter().map(|s| s.len()).collect();
                unsafe {
                    CMVideoFormatDescriptionCreateFromH264ParameterSets(
                        kCFAllocatorDefault,
                        sets.len(),
                        ptrs.as_ptr(),
                        sizes.as_ptr(),
                        nal_len,
                        &mut format_desc,
                    )
                }
            }
            HwCodec::Hevc => {
                let (sets, nal_len) = extract_hvcc_parameter_sets(&config.codec_config)?;
                let ptrs: Vec<*const u8> = sets.iter().map(|s| s.as_ptr()).collect();
                let sizes: Vec<usize> = sets.iter().map(|s| s.len()).collect();
                unsafe {
                    CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                        kCFAllocatorDefault,
                        sets.len(),
                        ptrs.as_ptr(),
                        sizes.as_ptr(),
                        nal_len,
                        ptr::null(),
                        &mut format_desc,
                    )
                }
            }
            other => {
                return Err(format!(
                    "VideoToolboxBackend currently supports H.264 and HEVC (got {})",
                    other.as_str()
                ));
            }
        };
        if status != 0 || format_desc.is_null() {
            return Err(format!(
                "CMVideoFormatDescription creation failed (OSStatus={status})"
            ));
        }

        let mut cb_box = Box::new(CallbackBox {
            last_surface: None,
            last_error: None,
            bit_depth: config.bit_depth,
        });
        let cb_record = VTDecompressionOutputCallbackRecord {
            callback: vt_output_callback,
            ref_con: (&mut *cb_box as *mut CallbackBox) as *mut c_void,
        };

        let mut session: VTDecompressionSessionRef = ptr::null_mut();
        unsafe {
            let dec_spec = CFDictionaryCreateMutable(
                kCFAllocatorDefault,
                1,
                &kCFTypeDictionaryKeyCallBacks,
                &kCFTypeDictionaryValueCallBacks,
            );
            CFDictionarySetValue(
                dec_spec,
                kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder as *const c_void,
                kCFBooleanTrue as *const c_void,
            );

            let dst_attrs = CFDictionaryCreateMutable(
                kCFAllocatorDefault,
                1,
                &kCFTypeDictionaryKeyCallBacks,
                &kCFTypeDictionaryValueCallBacks,
            );
            let pix_fmt = if config.bit_depth > 8 {
                K_CV_PIXEL_FORMAT_X420
            } else {
                K_CV_PIXEL_FORMAT_420V
            };
            let pix_num = CFNumberCreate(
                kCFAllocatorDefault,
                K_CF_NUMBER_SINT32_TYPE,
                (&pix_fmt as *const i32) as *const c_void,
            );
            CFDictionarySetValue(
                dst_attrs,
                kCVPixelBufferPixelFormatTypeKey as *const c_void,
                pix_num as *const c_void,
            );

            let create_status = VTDecompressionSessionCreate(
                kCFAllocatorDefault,
                format_desc,
                dec_spec as CFDictionaryRef,
                dst_attrs as CFDictionaryRef,
                &cb_record,
                &mut session,
            );
            CFRelease(pix_num as CFTypeRef);
            CFRelease(dst_attrs as CFTypeRef);
            CFRelease(dec_spec as CFTypeRef);

            if create_status != 0 || session.is_null() {
                CFRelease(format_desc as CFTypeRef);
                return Err(format!(
                    "VTDecompressionSessionCreate failed (OSStatus={create_status})"
                ));
            }
        }

        Ok(Self {
            format_desc,
            session,
            cb_box,
        })
    }

    fn decode_unit(
        &mut self,
        request: HwDecodeRequest<'_>,
    ) -> Result<Option<HwDecodedSurface>, String> {
        self.cb_box.last_surface = None;
        self.cb_box.last_error = None;

        let mut block_buf: CMBlockBufferRef = ptr::null_mut();
        let mut sample_buf: CMSampleBufferRef = ptr::null_mut();
        let timing = CMSampleTimingInfo {
            duration: CMTime {
                value: request.duration as i64,
                timescale: 90_000,
                flags: 1,
                epoch: 0,
            },
            presentation_time_stamp: CMTime {
                value: request.pts,
                timescale: 90_000,
                flags: 1,
                epoch: 0,
            },
            decode_time_stamp: K_CM_TIME_INVALID,
        };
        let sample_size = request.sample_data.len();

        unsafe {
            let st1 = CMBlockBufferCreateWithMemoryBlock(
                kCFAllocatorDefault,
                request.sample_data.as_ptr() as *mut c_void,
                sample_size,
                kCFAllocatorNull,
                ptr::null(),
                0,
                sample_size,
                0,
                &mut block_buf,
            );
            if st1 != 0 || block_buf.is_null() {
                return Err(format!("CMBlockBufferCreateWithMemoryBlock failed ({st1})"));
            }

            let st2 = CMSampleBufferCreateReady(
                kCFAllocatorDefault,
                block_buf,
                self.format_desc,
                1,
                1,
                &timing,
                1,
                &sample_size,
                &mut sample_buf,
            );
            CFRelease(block_buf as CFTypeRef);
            if st2 != 0 || sample_buf.is_null() {
                return Err(format!("CMSampleBufferCreateReady failed ({st2})"));
            }

            // Synchronous decode (no async flag) so `cb_box.last_surface` is populated
            // before returning, and `DoNotOutputFrame` skips output/readback on preroll refs.
            let decode_flags = if request.output_frame {
                0
            } else {
                K_VT_DECODE_FRAME_DO_NOT_OUTPUT_FRAME
            };
            let mut info_flags = 0u32;
            let st3 = VTDecompressionSessionDecodeFrame(
                self.session,
                sample_buf,
                decode_flags,
                ptr::null_mut(),
                &mut info_flags,
            );
            CFRelease(sample_buf as CFTypeRef);
            if st3 != 0 {
                return Err(format!(
                    "VTDecompressionSessionDecodeFrame failed (OSStatus={st3})"
                ));
            }
        }

        if let Some(err) = self.cb_box.last_error.take() {
            return Err(err);
        }
        Ok(self.cb_box.last_surface.take())
    }

    fn flush(&mut self) -> Result<Vec<HwDecodedSurface>, String> {
        unsafe {
            let _ = VTDecompressionSessionWaitForAsynchronousFrames(self.session);
        }
        Ok(self.cb_box.last_surface.take().into_iter().collect())
    }
}
