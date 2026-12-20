//! VirtIO-GPU 2D driver (`GET_DISPLAY_INFO`, `RESOURCE_CREATE_2D`, `RESOURCE_ATTACH_BACKING`,
//! `SET_SCANOUT`, `TRANSFER_TO_HOST_2D`, `RESOURCE_FLUSH`, `RESOURCE_UNREF`), implementing
//! `r20_core::dev_iface::GpuDevice` and the [`GpuDisplayBackend`] trait for DRM/KMS.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::mem::size_of;
use core::sync::atomic::{AtomicU32, Ordering};

use r20_core::addr::{align_up, PhysAddr, PAGE_SIZE};
use r20_core::dev_iface::{GpuDevice, GpuDisplayInfo};
use r20_core::errno::{Errno, SysResult};
use r20_core::sync::{IrqSpinLock, LockRank};

use crate::dma::{alloc_backing_pages, BackingPage, DmaBuffer};
use crate::virtio::queue::{DescBuf, VirtQueue};
use crate::virtio::transport::{VirtioTransport, VIRTIO_DEV_GPU};

/// VirtIO-GPU 2D control command types (VirtIO 1.0 §5.7.6).
pub const VIRTIO_GPU_CMD_GET_DISPLAY_INFO: u32 = 0x0100;
pub const VIRTIO_GPU_CMD_RESOURCE_CREATE_2D: u32 = 0x0101;
pub const VIRTIO_GPU_CMD_RESOURCE_UNREF: u32 = 0x0102;
pub const VIRTIO_GPU_CMD_SET_SCANOUT: u32 = 0x0103;
pub const VIRTIO_GPU_CMD_RESOURCE_FLUSH: u32 = 0x0104;
pub const VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D: u32 = 0x0105;
pub const VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING: u32 = 0x0106;
pub const VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING: u32 = 0x0107;
/// VirtIO-GPU hardware cursor commands sent on `cursorq` (VirtIO 1.0 §5.7.6.10).
pub const VIRTIO_GPU_CMD_UPDATE_CURSOR: u32 = 0x0300;
pub const VIRTIO_GPU_CMD_MOVE_CURSOR: u32 = 0x0301;
/// Standard VirtIO-GPU hardware cursor bitmap dimension (`64x64` BGRA/ARGB).
pub const VIRTIO_GPU_CURSOR_DIM: u32 = 64;

/// VirtIO-GPU response codes.
pub const VIRTIO_GPU_RESP_OK_NODATA: u32 = 0x1100;
pub const VIRTIO_GPU_RESP_OK_DISPLAY_INFO: u32 = 0x1101;
pub const VIRTIO_GPU_RESP_ERR_UNSPEC: u32 = 0x1200;

/// VirtIO-GPU 2D pixel formats.
pub const VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM: u32 = 1;
pub const VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM: u32 = 2;
pub const VIRTIO_GPU_FORMAT_A8R8G8B8_UNORM: u32 = 3;
pub const VIRTIO_GPU_FORMAT_X8R8G8B8_UNORM: u32 = 4;
pub const VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM: u32 = 67;
pub const VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM: u32 = 68;

pub const VIRTIO_GPU_MAX_SCANOUTS: usize = 16;

/// Default resolution fallback when VirtIO-GPU reports no enabled scanout (e.g. headless).
pub const DEFAULT_WIDTH: u32 = 1024;
pub const DEFAULT_HEIGHT: u32 = 768;

/// Common VirtIO-GPU control header (24 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VirtioGpuCtrlHdr {
    pub kind: u32,
    pub flags: u32,
    pub fence_id: u64,
    pub ctx_id: u32,
    pub ring_idx: u8,
    pub padding: [u8; 3],
}

const _: () = assert!(size_of::<VirtioGpuCtrlHdr>() == 24);

impl VirtioGpuCtrlHdr {
    #[inline]
    pub const fn new(kind: u32) -> Self {
        Self {
            kind,
            flags: 0,
            fence_id: 0,
            ctx_id: 0,
            ring_idx: 0,
            padding: [0; 3],
        }
    }
}

/// 2D rectangle (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VirtioGpuRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

const _: () = assert!(size_of::<VirtioGpuRect>() == 16);

/// Single scanout mode returned by `GET_DISPLAY_INFO` (24 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VirtioGpuDisplayOne {
    pub r: VirtioGpuRect,
    pub enabled: u32,
    pub flags: u32,
}

const _: () = assert!(size_of::<VirtioGpuDisplayOne>() == 24);

/// Response to `VIRTIO_GPU_CMD_GET_DISPLAY_INFO` (408 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct VirtioGpuRespDisplayInfo {
    pub hdr: VirtioGpuCtrlHdr,
    pub pmodes: [VirtioGpuDisplayOne; VIRTIO_GPU_MAX_SCANOUTS],
}

const _: () = assert!(size_of::<VirtioGpuRespDisplayInfo>() == 408);

/// `VIRTIO_GPU_CMD_RESOURCE_CREATE_2D` request (40 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct VirtioGpuResourceCreate2d {
    pub hdr: VirtioGpuCtrlHdr,
    pub resource_id: u32,
    pub format: u32,
    pub width: u32,
    pub height: u32,
}

const _: () = assert!(size_of::<VirtioGpuResourceCreate2d>() == 40);

/// `VIRTIO_GPU_CMD_RESOURCE_UNREF` request (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct VirtioGpuResourceUnref {
    pub hdr: VirtioGpuCtrlHdr,
    pub resource_id: u32,
    pub padding: u32,
}

const _: () = assert!(size_of::<VirtioGpuResourceUnref>() == 32);

/// `VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING` request header (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct VirtioGpuResourceAttachBacking {
    pub hdr: VirtioGpuCtrlHdr,
    pub resource_id: u32,
    pub nr_entries: u32,
}

const _: () = assert!(size_of::<VirtioGpuResourceAttachBacking>() == 32);

/// Scatter-gather backing memory descriptor for `RESOURCE_ATTACH_BACKING` (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VirtioGpuMemEntry {
    pub addr: u64,
    pub length: u32,
    pub padding: u32,
}

const _: () = assert!(size_of::<VirtioGpuMemEntry>() == 16);

/// `VIRTIO_GPU_CMD_SET_SCANOUT` request (48 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct VirtioGpuSetScanout {
    pub hdr: VirtioGpuCtrlHdr,
    pub r: VirtioGpuRect,
    pub scanout_id: u32,
    pub resource_id: u32,
}

const _: () = assert!(size_of::<VirtioGpuSetScanout>() == 48);

/// `VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D` request (56 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct VirtioGpuTransferToHost2d {
    pub hdr: VirtioGpuCtrlHdr,
    pub r: VirtioGpuRect,
    pub offset: u64,
    pub resource_id: u32,
    pub padding: u32,
}

const _: () = assert!(size_of::<VirtioGpuTransferToHost2d>() == 56);

/// `VIRTIO_GPU_CMD_RESOURCE_FLUSH` request (48 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct VirtioGpuResourceFlush {
    pub hdr: VirtioGpuCtrlHdr,
    pub r: VirtioGpuRect,
    pub resource_id: u32,
    pub padding: u32,
}

const _: () = assert!(size_of::<VirtioGpuResourceFlush>() == 48);

/// Cursor screen position for `UPDATE_CURSOR` / `MOVE_CURSOR` (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VirtioGpuCursorPos {
    pub scanout_id: u32,
    pub x: u32,
    pub y: u32,
    pub padding: u32,
}

const _: () = assert!(size_of::<VirtioGpuCursorPos>() == 16);

/// `VIRTIO_GPU_CMD_UPDATE_CURSOR` / `VIRTIO_GPU_CMD_MOVE_CURSOR` request (56 bytes, no response).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VirtioGpuUpdateCursor {
    pub hdr: VirtioGpuCtrlHdr,
    pub pos: VirtioGpuCursorPos,
    pub resource_id: u32,
    pub hot_x: u32,
    pub hot_y: u32,
    pub padding: u32,
}

const _: () = assert!(size_of::<VirtioGpuUpdateCursor>() == 56);

/// Outcome of [`GpuDisplayBackend::present_persistent_2d`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PersistentPresent {
    /// Backend does not support persistent scanout for this FB (fall back to per-FB `present_2d`).
    Unsupported,
    /// Persistent scanout already contained byte-identical pixels; zero VirtIO-GPU commands sent.
    Unchanged,
    /// Blitted, transferred, and flushed `pixels` pixels on the persistent scanout resource.
    Flushed(u64),
}

/// Display backend interface consumed by `drm.rs` (implemented by both [`VirtioGpu`]
/// and the headless [`crate::drm::SoftwareDisplayBackend`]).
pub trait GpuDisplayBackend: Send + Sync {
    fn driver_name(&self) -> &'static str;
    fn preferred_mode(&self) -> (u32, u32);
    fn alloc_resource_id(&self) -> u32;
    fn create_resource_2d(&self, res_id: u32, format: u32, width: u32, height: u32) -> SysResult<()>;
    fn attach_backing(&self, res_id: u32, entries: &[VirtioGpuMemEntry]) -> SysResult<()>;
    fn set_scanout(&self, scanout_id: u32, res_id: u32, width: u32, height: u32) -> SysResult<()>;
    fn transfer_to_host_2d(
        &self,
        res_id: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        offset: u64,
    ) -> SysResult<()>;
    fn resource_flush(&self, res_id: u32, x: u32, y: u32, w: u32, h: u32) -> SysResult<()>;
    fn resource_unref(&self, res_id: u32) -> SysResult<()>;

    /// Batched scanout presentation: optionally transfers `transfer_rect` (`(x, y, w, h, offset)`),
    /// switches scanout if `need_set_scanout` is true, and flushes `flush_rect` (`(x, y, w, h)`).
    /// Backends like [`VirtioGpu`] pack all commands into a single VirtIO doorbell kick.
    fn present_2d(
        &self,
        scanout_id: u32,
        res_id: u32,
        fb_w: u32,
        fb_h: u32,
        need_set_scanout: bool,
        transfer_rect: Option<(u32, u32, u32, u32, u64)>,
        flush_rect: Option<(u32, u32, u32, u32)>,
    ) -> SysResult<()> {
        if let Some((tx, ty, tw, th, off)) = transfer_rect {
            if tw > 0 && th > 0 {
                self.transfer_to_host_2d(res_id, tx, ty, tw, th, off)?;
            }
        }
        if need_set_scanout {
            self.set_scanout(scanout_id, res_id, fb_w, fb_h)?;
        }
        if let Some((fx, fy, fw, fh)) = flush_rect {
            if fw > 0 && fh > 0 {
                self.resource_flush(res_id, fx, fy, fw, fh)?;
            }
        }
        Ok(())
    }

    /// Fast persistent-scanout blit path (VirtIO-GPU 2D): copy `rects` `(x, y, w, h)` from a
    /// 32bpp dumb buffer's backing pages into the permanently-bound scanout resource, then
    /// transfer + flush ONLY those dirty rectangles in a single VirtIO doorbell kick — avoiding
    /// per-flip `SET_SCANOUT` host surface/texture destruction.
    ///
    /// When `need_full_bind == false` and `rects.is_empty()` (e.g. compositor flipped without
    /// `FB_DAMAGE_CLIPS` during a hardware-cursor move), compares `pages` against the persistent
    /// scanout buffer word-by-word and transfers ONLY the exact changed bounding box — returning
    /// [`PersistentPresent::Unchanged`] with zero VirtIO-GPU commands if pixels are identical.
    fn present_persistent_2d(
        &self,
        _scanout_id: u32,
        _fb_w: u32,
        _fb_h: u32,
        _pitch: u32,
        _virtio_fmt: u32,
        _pages: &[BackingPage],
        _rects: &[(u32, u32, u32, u32)],
        _need_full_bind: bool,
    ) -> SysResult<PersistentPresent> {
        Ok(PersistentPresent::Unsupported)
    }

    /// Upload/show a hardware cursor bitmap (up to 64x64 32bpp BGRA/ARGB) at `(x, y)` with
    /// hotspot `(hot_x, hot_y)`, or hide it when `img` is `None`. Returns `Ok(true)` if handled.
    fn update_cursor_2d(
        &self,
        _scanout_id: u32,
        _x: i32,
        _y: i32,
        _hot_x: i32,
        _hot_y: i32,
        _img: Option<(&[BackingPage], u32, u32, u32)>,
    ) -> SysResult<bool> {
        Ok(false)
    }

    /// Fast-path hardware cursor position update on `cursorq` when the cursor bitmap is unchanged.
    /// Returns `Ok(true)` if handled.
    fn move_cursor_2d(
        &self,
        _scanout_id: u32,
        _x: i32,
        _y: i32,
        _hot_x: i32,
        _hot_y: i32,
    ) -> SysResult<bool> {
        Ok(false)
    }
}

struct GpuCtrlState {
    ctrlq: VirtQueue,
    /// 2-page DMA scratch buffer: page 0 = request structs (up to 64 x 64B), page 1 = responses.
    dma: DmaBuffer,
}

struct GpuCursorState {
    cursorq: Option<VirtQueue>,
    /// 1-page DMA scratch buffer for 56-byte `VirtioGpuUpdateCursor` commands.
    dma: DmaBuffer,
    /// Lazily allocated 64x64x4 (16 KiB) contiguous `B8G8R8A8_UNORM` cursor surface.
    fb: Option<DmaBuffer>,
    res_id: u32,
    last_img_hash: u64,
    last_hot: (u32, u32),
    visible: bool,
}

impl GpuCursorState {
    fn submit_cursor_cmd(
        &mut self,
        transport: &dyn VirtioTransport,
        req: &VirtioGpuUpdateCursor,
    ) -> SysResult<bool> {
        let Some(cq) = self.cursorq.as_mut() else {
            return Ok(false);
        };
        // Drain any already-completed descriptors first.
        while cq.pop_used().is_some() {}
        unsafe {
            core::ptr::write_volatile(self.dma.as_mut_ptr() as *mut VirtioGpuUpdateCursor, *req);
        }
        let chain = [DescBuf::readable(
            self.dma.pa_at(0),
            size_of::<VirtioGpuUpdateCursor>() as u32,
        )];
        let head = cq.submit_and_notify(transport, &chain)?;
        // Bounded wait so cursorq completes cleanly on QEMU without stalling broken mock transports.
        for _ in 0..2_000_000u32 {
            while let Some((id, _len)) = cq.pop_used() {
                if id == head {
                    let _ = transport.ack_interrupt();
                    return Ok(true);
                }
            }
            if let Some(hal) = r20_core::services::KernelServices::hal() {
                hal.poll_tlb_shootdown();
            }
            core::hint::spin_loop();
        }
        Ok(true)
    }
}

const CTRL_REQ_OFF: usize = 0;
const CTRL_RESP_OFF: usize = PAGE_SIZE;
const ATTACH_INLINE_OFF: usize = 64;
const ATTACH_INLINE_MAX_BYTES: usize = PAGE_SIZE - ATTACH_INLINE_OFF;

/// Pre-allocate a DMA buffer for large `RESOURCE_ATTACH_BACKING` scatter-gather tables
/// BEFORE acquiring `LockRank::Driver` (`VirtioGpu.ctrl`), preserving strict lock ordering
/// (`FrameAlloc = 120 < Driver = 130`).
fn prepare_attach_entries_dma(entries: &[VirtioGpuMemEntry]) -> SysResult<Option<DmaBuffer>> {
    if entries.is_empty() {
        return Err(Errno::EINVAL);
    }
    let entries_bytes = entries
        .len()
        .checked_mul(size_of::<VirtioGpuMemEntry>())
        .ok_or(Errno::EOVERFLOW)?;
    if entries_bytes <= ATTACH_INLINE_MAX_BYTES {
        return Ok(None);
    }
    let buf = DmaBuffer::alloc_zeroed(entries_bytes)?;
    unsafe {
        let dst = buf.as_mut_ptr() as *mut VirtioGpuMemEntry;
        for (i, e) in entries.iter().enumerate() {
            core::ptr::write_volatile(dst.add(i), *e);
        }
    }
    Ok(Some(buf))
}

impl GpuCtrlState {
    fn exec_cmd<Req: Copy, Resp: Copy + Default>(
        &mut self,
        transport: &dyn VirtioTransport,
        req: &Req,
    ) -> SysResult<Resp> {
        debug_assert!(size_of::<Req>() <= PAGE_SIZE);
        debug_assert!(size_of::<Resp>() <= PAGE_SIZE);

        unsafe {
            core::ptr::write_volatile(self.dma.as_mut_ptr().add(CTRL_REQ_OFF) as *mut Req, *req);
            core::ptr::write_volatile(
                self.dma.as_mut_ptr().add(CTRL_RESP_OFF) as *mut Resp,
                Resp::default(),
            );
        }

        let chain = [
            DescBuf::readable(self.dma.pa_at(CTRL_REQ_OFF), size_of::<Req>() as u32),
            DescBuf::writable(self.dma.pa_at(CTRL_RESP_OFF), size_of::<Resp>() as u32),
        ];

        let head = self.ctrlq.submit_and_notify(transport, &chain)?;
        let _ = self.ctrlq.wait_for_used(transport, head)?;

        let resp = unsafe {
            core::ptr::read_volatile(self.dma.as_ptr().add(CTRL_RESP_OFF) as *const Resp)
        };
        Ok(resp)
    }

    fn exec_nodata<Req: Copy>(&mut self, transport: &dyn VirtioTransport, req: &Req) -> SysResult<()> {
        let resp: VirtioGpuCtrlHdr = self.exec_cmd(transport, req)?;
        if resp.kind == VIRTIO_GPU_RESP_OK_NODATA {
            Ok(())
        } else {
            Err(Errno::EIO)
        }
    }

    /// Submit up to 3 VirtIO-GPU 2D present commands (`TRANSFER_TO_HOST_2D`, optional
    /// `SET_SCANOUT`, and `RESOURCE_FLUSH`) in a single VirtIO doorbell kick and wait for
    /// all completions together, cutting per-frame VMEXIT roundtrips from 3 down to 1.
    fn exec_present_batch(
        &mut self,
        transport: &dyn VirtioTransport,
        scanout_id: u32,
        res_id: u32,
        fb_w: u32,
        fb_h: u32,
        need_set_scanout: bool,
        transfer_rect: Option<(u32, u32, u32, u32, u64)>,
        flush_rect: Option<(u32, u32, u32, u32)>,
    ) -> SysResult<()> {
        const SLOT_STRIDE: usize = 64; // >= max(48, 56, 48, 24)
        let mut heads = [0u16; 3];
        let mut resp_offs = [0usize; 3];
        let mut count = 0usize;

        if let Some((tx, ty, tw, th, offset)) = transfer_rect {
            if tw > 0 && th > 0 {
                let req = VirtioGpuTransferToHost2d {
                    hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D),
                    r: VirtioGpuRect {
                        x: tx,
                        y: ty,
                        width: tw,
                        height: th,
                    },
                    offset,
                    resource_id: res_id,
                    padding: 0,
                };
                let req_off = CTRL_REQ_OFF + count * SLOT_STRIDE;
                let resp_off = CTRL_RESP_OFF + count * SLOT_STRIDE;
                unsafe {
                    core::ptr::write_volatile(
                        self.dma.as_mut_ptr().add(req_off) as *mut VirtioGpuTransferToHost2d,
                        req,
                    );
                    core::ptr::write_volatile(
                        self.dma.as_mut_ptr().add(resp_off) as *mut VirtioGpuCtrlHdr,
                        VirtioGpuCtrlHdr::default(),
                    );
                }
                let chain = [
                    DescBuf::readable(
                        self.dma.pa_at(req_off),
                        size_of::<VirtioGpuTransferToHost2d>() as u32,
                    ),
                    DescBuf::writable(
                        self.dma.pa_at(resp_off),
                        size_of::<VirtioGpuCtrlHdr>() as u32,
                    ),
                ];
                heads[count] = self.ctrlq.submit_chain(&chain)?;
                resp_offs[count] = resp_off;
                count += 1;
            }
        }

        if need_set_scanout {
            let req = VirtioGpuSetScanout {
                hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_SET_SCANOUT),
                r: VirtioGpuRect {
                    x: 0,
                    y: 0,
                    width: fb_w,
                    height: fb_h,
                },
                scanout_id,
                resource_id: res_id,
            };
            let req_off = CTRL_REQ_OFF + count * SLOT_STRIDE;
            let resp_off = CTRL_RESP_OFF + count * SLOT_STRIDE;
            unsafe {
                core::ptr::write_volatile(
                    self.dma.as_mut_ptr().add(req_off) as *mut VirtioGpuSetScanout,
                    req,
                );
                core::ptr::write_volatile(
                    self.dma.as_mut_ptr().add(resp_off) as *mut VirtioGpuCtrlHdr,
                    VirtioGpuCtrlHdr::default(),
                );
            }
            let chain = [
                DescBuf::readable(
                    self.dma.pa_at(req_off),
                    size_of::<VirtioGpuSetScanout>() as u32,
                ),
                DescBuf::writable(
                    self.dma.pa_at(resp_off),
                    size_of::<VirtioGpuCtrlHdr>() as u32,
                ),
            ];
            heads[count] = self.ctrlq.submit_chain(&chain)?;
            resp_offs[count] = resp_off;
            count += 1;
        }

        if let Some((fx, fy, fw, fh)) = flush_rect {
            if fw > 0 && fh > 0 {
                let req = VirtioGpuResourceFlush {
                    hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_RESOURCE_FLUSH),
                    r: VirtioGpuRect {
                        x: fx,
                        y: fy,
                        width: fw,
                        height: fh,
                    },
                    resource_id: res_id,
                    padding: 0,
                };
                let req_off = CTRL_REQ_OFF + count * SLOT_STRIDE;
                let resp_off = CTRL_RESP_OFF + count * SLOT_STRIDE;
                unsafe {
                    core::ptr::write_volatile(
                        self.dma.as_mut_ptr().add(req_off) as *mut VirtioGpuResourceFlush,
                        req,
                    );
                    core::ptr::write_volatile(
                        self.dma.as_mut_ptr().add(resp_off) as *mut VirtioGpuCtrlHdr,
                        VirtioGpuCtrlHdr::default(),
                    );
                }
                let chain = [
                    DescBuf::readable(
                        self.dma.pa_at(req_off),
                        size_of::<VirtioGpuResourceFlush>() as u32,
                    ),
                    DescBuf::writable(
                        self.dma.pa_at(resp_off),
                        size_of::<VirtioGpuCtrlHdr>() as u32,
                    ),
                ];
                heads[count] = self.ctrlq.submit_chain(&chain)?;
                resp_offs[count] = resp_off;
                count += 1;
            }
        }

        if count == 0 {
            return Ok(());
        }

        // Single VirtIO doorbell kick for the entire present batch.
        transport.notify_queue(self.ctrlq.queue_idx());

        let mut remaining_mask: u8 = (1u8 << count) - 1;
        for _ in 0..50_000_000u32 {
            while let Some((id, _len)) = self.ctrlq.pop_used() {
                for i in 0..count {
                    if (remaining_mask & (1u8 << i)) != 0 && heads[i] == id {
                        remaining_mask &= !(1u8 << i);
                        break;
                    }
                }
            }
            if remaining_mask == 0 {
                let _ = transport.ack_interrupt();
                for i in 0..count {
                    let resp = unsafe {
                        core::ptr::read_volatile(
                            self.dma.as_ptr().add(resp_offs[i]) as *const VirtioGpuCtrlHdr
                        )
                    };
                    if resp.kind != VIRTIO_GPU_RESP_OK_NODATA {
                        return Err(Errno::EIO);
                    }
                }
                return Ok(());
            }
            if let Some(hal) = r20_core::services::KernelServices::hal() {
                hal.poll_tlb_shootdown();
            }
            core::hint::spin_loop();
        }
        Err(Errno::ETIMEDOUT)
    }

    /// Submit an optional `SET_SCANOUT` followed by up to 4 `(TRANSFER_TO_HOST_2D, RESOURCE_FLUSH)`
    /// pairs on a single persistent scanout resource in ONE VirtIO doorbell kick.
    fn exec_present_multi_rect(
        &mut self,
        transport: &dyn VirtioTransport,
        scanout_id: u32,
        res_id: u32,
        fb_w: u32,
        fb_h: u32,
        fb_pitch: u32,
        need_set_scanout: bool,
        rects: &[(u32, u32, u32, u32)],
    ) -> SysResult<()> {
        const SLOT_STRIDE: usize = 64;
        const MAX_CMDS: usize = 12; // 1 SET_SCANOUT + up to 4*(TRANSFER+FLUSH) = 9 <= 12
        let mut heads = [0u16; MAX_CMDS];
        let mut resp_offs = [0usize; MAX_CMDS];
        let mut count = 0usize;

        if need_set_scanout {
            let req = VirtioGpuSetScanout {
                hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_SET_SCANOUT),
                r: VirtioGpuRect {
                    x: 0,
                    y: 0,
                    width: fb_w,
                    height: fb_h,
                },
                scanout_id,
                resource_id: res_id,
            };
            let req_off = CTRL_REQ_OFF + count * SLOT_STRIDE;
            let resp_off = CTRL_RESP_OFF + count * SLOT_STRIDE;
            unsafe {
                core::ptr::write_volatile(
                    self.dma.as_mut_ptr().add(req_off) as *mut VirtioGpuSetScanout,
                    req,
                );
                core::ptr::write_volatile(
                    self.dma.as_mut_ptr().add(resp_off) as *mut VirtioGpuCtrlHdr,
                    VirtioGpuCtrlHdr::default(),
                );
            }
            let chain = [
                DescBuf::readable(
                    self.dma.pa_at(req_off),
                    size_of::<VirtioGpuSetScanout>() as u32,
                ),
                DescBuf::writable(
                    self.dma.pa_at(resp_off),
                    size_of::<VirtioGpuCtrlHdr>() as u32,
                ),
            ];
            heads[count] = self.ctrlq.submit_chain(&chain)?;
            resp_offs[count] = resp_off;
            count += 1;
        }

        for &(rx, ry, rw, rh) in rects.iter().take(4) {
            if rw == 0 || rh == 0 || count + 2 > MAX_CMDS {
                continue;
            }
            let offset = (ry as u64) * (fb_pitch as u64) + (rx as u64) * 4;
            let xfer = VirtioGpuTransferToHost2d {
                hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D),
                r: VirtioGpuRect {
                    x: rx,
                    y: ry,
                    width: rw,
                    height: rh,
                },
                offset,
                resource_id: res_id,
                padding: 0,
            };
            let req_off = CTRL_REQ_OFF + count * SLOT_STRIDE;
            let resp_off = CTRL_RESP_OFF + count * SLOT_STRIDE;
            unsafe {
                core::ptr::write_volatile(
                    self.dma.as_mut_ptr().add(req_off) as *mut VirtioGpuTransferToHost2d,
                    xfer,
                );
                core::ptr::write_volatile(
                    self.dma.as_mut_ptr().add(resp_off) as *mut VirtioGpuCtrlHdr,
                    VirtioGpuCtrlHdr::default(),
                );
            }
            let xfer_chain = [
                DescBuf::readable(
                    self.dma.pa_at(req_off),
                    size_of::<VirtioGpuTransferToHost2d>() as u32,
                ),
                DescBuf::writable(
                    self.dma.pa_at(resp_off),
                    size_of::<VirtioGpuCtrlHdr>() as u32,
                ),
            ];
            heads[count] = self.ctrlq.submit_chain(&xfer_chain)?;
            resp_offs[count] = resp_off;
            count += 1;

            let flush = VirtioGpuResourceFlush {
                hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_RESOURCE_FLUSH),
                r: VirtioGpuRect {
                    x: rx,
                    y: ry,
                    width: rw,
                    height: rh,
                },
                resource_id: res_id,
                padding: 0,
            };
            let req_off = CTRL_REQ_OFF + count * SLOT_STRIDE;
            let resp_off = CTRL_RESP_OFF + count * SLOT_STRIDE;
            unsafe {
                core::ptr::write_volatile(
                    self.dma.as_mut_ptr().add(req_off) as *mut VirtioGpuResourceFlush,
                    flush,
                );
                core::ptr::write_volatile(
                    self.dma.as_mut_ptr().add(resp_off) as *mut VirtioGpuCtrlHdr,
                    VirtioGpuCtrlHdr::default(),
                );
            }
            let flush_chain = [
                DescBuf::readable(
                    self.dma.pa_at(req_off),
                    size_of::<VirtioGpuResourceFlush>() as u32,
                ),
                DescBuf::writable(
                    self.dma.pa_at(resp_off),
                    size_of::<VirtioGpuCtrlHdr>() as u32,
                ),
            ];
            heads[count] = self.ctrlq.submit_chain(&flush_chain)?;
            resp_offs[count] = resp_off;
            count += 1;
        }

        if count == 0 {
            return Ok(());
        }

        transport.notify_queue(self.ctrlq.queue_idx());

        let mut remaining_mask: u16 = (1u16 << count) - 1;
        for _ in 0..50_000_000u32 {
            while let Some((id, _len)) = self.ctrlq.pop_used() {
                for i in 0..count {
                    if (remaining_mask & (1u16 << i)) != 0 && heads[i] == id {
                        remaining_mask &= !(1u16 << i);
                        break;
                    }
                }
            }
            if remaining_mask == 0 {
                let _ = transport.ack_interrupt();
                for i in 0..count {
                    let resp = unsafe {
                        core::ptr::read_volatile(
                            self.dma.as_ptr().add(resp_offs[i]) as *const VirtioGpuCtrlHdr
                        )
                    };
                    if resp.kind != VIRTIO_GPU_RESP_OK_NODATA {
                        return Err(Errno::EIO);
                    }
                }
                return Ok(());
            }
            if let Some(hal) = r20_core::services::KernelServices::hal() {
                hal.poll_tlb_shootdown();
            }
            core::hint::spin_loop();
        }
        Err(Errno::ETIMEDOUT)
    }

    fn exec_attach_backing(
        &mut self,
        transport: &dyn VirtioTransport,
        res_id: u32,
        entries: &[VirtioGpuMemEntry],
        external_entries_dma: Option<&DmaBuffer>,
    ) -> SysResult<()> {
        if entries.is_empty() {
            return Err(Errno::EINVAL);
        }
        let entries_bytes = entries
            .len()
            .checked_mul(size_of::<VirtioGpuMemEntry>())
            .ok_or(Errno::EOVERFLOW)?;
        let req = VirtioGpuResourceAttachBacking {
            hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING),
            resource_id: res_id,
            nr_entries: entries.len() as u32,
        };

        unsafe {
            core::ptr::write_volatile(
                self.dma.as_mut_ptr().add(CTRL_REQ_OFF) as *mut VirtioGpuResourceAttachBacking,
                req,
            );
            core::ptr::write_volatile(
                self.dma.as_mut_ptr().add(CTRL_RESP_OFF) as *mut VirtioGpuCtrlHdr,
                VirtioGpuCtrlHdr::default(),
            );
        }

        let entries_pa: PhysAddr = if let Some(ext) = external_entries_dma {
            ext.pa()
        } else if entries_bytes <= ATTACH_INLINE_MAX_BYTES {
            unsafe {
                let dst = self.dma.as_mut_ptr().add(ATTACH_INLINE_OFF) as *mut VirtioGpuMemEntry;
                for (i, e) in entries.iter().enumerate() {
                    core::ptr::write_volatile(dst.add(i), *e);
                }
            }
            self.dma.pa_at(ATTACH_INLINE_OFF)
        } else {
            return Err(Errno::EINVAL);
        };

        let chain = [
            DescBuf::readable(
                self.dma.pa_at(CTRL_REQ_OFF),
                size_of::<VirtioGpuResourceAttachBacking>() as u32,
            ),
            DescBuf::readable(entries_pa, entries_bytes as u32),
            DescBuf::writable(
                self.dma.pa_at(CTRL_RESP_OFF),
                size_of::<VirtioGpuCtrlHdr>() as u32,
            ),
        ];
        let head = self.ctrlq.submit_and_notify(transport, &chain)?;
        let _ = self.ctrlq.wait_for_used(transport, head)?;

        let resp = unsafe {
            core::ptr::read_volatile(
                self.dma.as_ptr().add(CTRL_RESP_OFF) as *const VirtioGpuCtrlHdr
            )
        };
        if resp.kind == VIRTIO_GPU_RESP_OK_NODATA {
            Ok(())
        } else {
            Err(Errno::EIO)
        }
    }
}

/// Maximum single buddy contiguous DMA chunk (order-10 = 4 MiB).
const PRIMARY_FB_CHUNK_BYTES: usize = 1024 * PAGE_SIZE;

enum PrimaryFbBacking {
    Contiguous(DmaBuffer),
    /// Multi-4 MiB contiguous chunks (e.g. 2 chunks for 1920x1080 = 2 VirtIO-GPU iovec entries
    /// instead of 2,025 scattered 4 KiB pages).
    Chunked {
        chunks: Vec<DmaBuffer>,
        chunk_bytes: usize,
        total_bytes: usize,
    },
    Scattered(Vec<BackingPage>),
}

impl PrimaryFbBacking {
    fn alloc(fb_bytes: usize) -> SysResult<(Self, Vec<VirtioGpuMemEntry>)> {
        if let Ok(dma) = DmaBuffer::alloc_zeroed(fb_bytes) {
            let entry = VirtioGpuMemEntry {
                addr: dma.pa().as_u64(),
                length: fb_bytes as u32,
                padding: 0,
            };
            return Ok((Self::Contiguous(dma), alloc::vec![entry]));
        }
        // Try 4 MiB buddy chunks (order-10) so 1080p uses just 2 DMA scatter-gather entries.
        let mut chunks = Vec::new();
        let mut entries = Vec::new();
        let mut rem = fb_bytes;
        let mut chunk_ok = true;
        while rem > 0 {
            let take = rem.min(PRIMARY_FB_CHUNK_BYTES);
            match DmaBuffer::alloc_zeroed(take) {
                Ok(dma) => {
                    entries.push(VirtioGpuMemEntry {
                        addr: dma.pa().as_u64(),
                        length: take as u32,
                        padding: 0,
                    });
                    chunks.push(dma);
                    rem -= take;
                }
                Err(_) => {
                    chunk_ok = false;
                    break;
                }
            }
        }
        if chunk_ok && !chunks.is_empty() {
            return Ok((
                Self::Chunked {
                    chunks,
                    chunk_bytes: PRIMARY_FB_CHUNK_BYTES,
                    total_bytes: fb_bytes,
                },
                entries,
            ));
        }
        drop(chunks);

        let num_pages = align_up(fb_bytes, PAGE_SIZE) / PAGE_SIZE;
        let pages = alloc_backing_pages(num_pages)?;
        let entries = pages
            .iter()
            .map(|p| VirtioGpuMemEntry {
                addr: p.pa().as_u64(),
                length: PAGE_SIZE as u32,
                padding: 0,
            })
            .collect();
        Ok((Self::Scattered(pages), entries))
    }

    fn pa(&self) -> PhysAddr {
        match self {
            Self::Contiguous(d) => d.pa(),
            Self::Chunked { chunks, .. } => chunks.first().map(|c| c.pa()).unwrap_or(PhysAddr::ZERO),
            Self::Scattered(p) => p.first().map(|f| f.pa()).unwrap_or(PhysAddr::ZERO),
        }
    }

    fn ptr(&self) -> Option<*mut u8> {
        match self {
            Self::Contiguous(d) => Some(d.as_mut_ptr()),
            Self::Chunked { .. } | Self::Scattered(_) => None,
        }
    }

    #[inline]
    fn total_bytes(&self) -> usize {
        match self {
            Self::Contiguous(d) => d.len(),
            Self::Chunked { total_bytes, .. } => *total_bytes,
            Self::Scattered(p) => p.len() * PAGE_SIZE,
        }
    }

    /// Return raw mutable pointer and contiguous remaining byte count starting at `dst_off`.
    #[inline]
    fn slice_ptr_at(&self, dst_off: usize) -> Option<(*mut u8, usize)> {
        match self {
            Self::Contiguous(d) => {
                if dst_off >= d.len() {
                    return None;
                }
                Some((unsafe { d.as_mut_ptr().add(dst_off) }, d.len() - dst_off))
            }
            Self::Chunked {
                chunks,
                chunk_bytes,
                total_bytes,
            } => {
                if dst_off >= *total_bytes {
                    return None;
                }
                let ci = dst_off / *chunk_bytes;
                let co = dst_off % *chunk_bytes;
                let c = chunks.get(ci)?;
                let avail = (*chunk_bytes - co).min(*total_bytes - dst_off);
                Some((unsafe { c.as_mut_ptr().add(co) }, avail))
            }
            Self::Scattered(pages) => {
                let pi = dst_off / PAGE_SIZE;
                let po = dst_off % PAGE_SIZE;
                let p = pages.get(pi)?;
                Some((unsafe { p.as_mut_ptr().add(po) }, PAGE_SIZE - po))
            }
        }
    }

    /// Copy a 32bpp dirty rectangle `(x, y, w, h)` from scattered `src_pages` into `self`.
    /// Caller must serialize mutation (e.g. under `VirtioGpu.ctrl` lock).
    fn blit_rect_from_pages(
        &self,
        dst_pitch: usize,
        src_pages: &[BackingPage],
        src_pitch: usize,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
    ) {
        if w == 0 || h == 0 {
            return;
        }
        let row_bytes = (w as usize).saturating_mul(4);
        let x_bytes = (x as usize).saturating_mul(4);
        let src_total = src_pages.len().saturating_mul(PAGE_SIZE);
        let dst_total = self.total_bytes();
        let y_start = y as usize;
        let y_end = y_start.saturating_add(h as usize);

        for ry in y_start..y_end {
            let mut src_off = ry.saturating_mul(src_pitch).saturating_add(x_bytes);
            let mut dst_off = ry.saturating_mul(dst_pitch).saturating_add(x_bytes);
            if src_off.saturating_add(row_bytes) > src_total
                || dst_off.saturating_add(row_bytes) > dst_total
            {
                break;
            }
            let mut rem = row_bytes;
            while rem > 0 {
                let s_idx = src_off / PAGE_SIZE;
                let s_off = src_off % PAGE_SIZE;
                let s_avail = PAGE_SIZE - s_off;
                let Some((dst_ptr, d_avail)) = self.slice_ptr_at(dst_off) else {
                    return;
                };
                let n = rem.min(s_avail).min(d_avail);
                unsafe {
                    let src_ptr = src_pages[s_idx].as_ptr().add(s_off);
                    core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, n);
                }
                src_off += n;
                dst_off += n;
                rem -= n;
            }
        }
    }

    /// Compare full `width x height` 32bpp frame in `src_pages` against `self` in 64-bit chunks,
    /// copying ONLY differing spans into `self` and returning the exact changed bounding box
    /// `Some((x, y, w, h))`, or `None` when the frame is byte-for-byte identical.
    fn diff_and_blit_full_from_pages(
        &self,
        width: u32,
        height: u32,
        dst_pitch: usize,
        src_pages: &[BackingPage],
        src_pitch: usize,
    ) -> Option<(u32, u32, u32, u32)> {
        if width == 0 || height == 0 {
            return None;
        }
        let row_bytes = (width as usize).saturating_mul(4);
        let src_total = src_pages.len().saturating_mul(PAGE_SIZE);
        let dst_total = self.total_bytes();
        let mut min_x = width;
        let mut min_y = height;
        let mut max_x = 0u32;
        let mut max_y = 0u32;

        for ry in 0..(height as usize) {
            let mut src_off = ry.saturating_mul(src_pitch);
            let mut dst_off = ry.saturating_mul(dst_pitch);
            if src_off.saturating_add(row_bytes) > src_total
                || dst_off.saturating_add(row_bytes) > dst_total
            {
                break;
            }
            let mut col_bytes = 0usize;
            while col_bytes < row_bytes {
                let s_idx = src_off / PAGE_SIZE;
                let s_off = src_off % PAGE_SIZE;
                let s_avail = PAGE_SIZE - s_off;
                let Some((dst_ptr, d_avail)) = self.slice_ptr_at(dst_off) else {
                    break;
                };
                let n = (row_bytes - col_bytes).min(s_avail).min(d_avail);
                let src_ptr = unsafe { src_pages[s_idx].as_ptr().add(s_off) };

                // Compare in 64-bit words when 8-byte aligned (fast sequential read on identical frames).
                let mut first_diff = usize::MAX;
                let mut last_diff = 0usize;
                if (src_ptr as usize) & 7 == 0 && (dst_ptr as usize) & 7 == 0 && n >= 8 {
                    let words = n / 8;
                    let s64 = unsafe { core::slice::from_raw_parts(src_ptr as *const u64, words) };
                    let d64 = unsafe { core::slice::from_raw_parts_mut(dst_ptr as *mut u64, words) };
                    for i in 0..words {
                        if s64[i] != d64[i] {
                            first_diff = i * 8;
                            break;
                        }
                    }
                    if first_diff != usize::MAX {
                        let mut j = words;
                        while j > first_diff / 8 {
                            j -= 1;
                            if s64[j] != d64[j] {
                                last_diff = (j + 1) * 8;
                                break;
                            }
                        }
                        let start_w = first_diff / 8;
                        let end_w = last_diff / 8;
                        d64[start_w..end_w].copy_from_slice(&s64[start_w..end_w]);
                    }
                    // Tail bytes (< 8 bytes, e.g. odd pixel width).
                    let tail_off = words * 8;
                    if tail_off < n {
                        let sb = unsafe { core::slice::from_raw_parts(src_ptr.add(tail_off), n - tail_off) };
                        let db = unsafe { core::slice::from_raw_parts_mut(dst_ptr.add(tail_off), n - tail_off) };
                        if sb != db {
                            db.copy_from_slice(sb);
                            if first_diff == usize::MAX {
                                first_diff = tail_off;
                            }
                            last_diff = n;
                        }
                    }
                } else {
                    let sb = unsafe { core::slice::from_raw_parts(src_ptr, n) };
                    let db = unsafe { core::slice::from_raw_parts_mut(dst_ptr, n) };
                    if sb != db {
                        db.copy_from_slice(sb);
                        first_diff = 0;
                        last_diff = n;
                    }
                }

                if first_diff != usize::MAX {
                    let px0 = ((col_bytes + first_diff) / 4) as u32;
                    let px1 = ((col_bytes + last_diff + 3) / 4).min(width as usize) as u32;
                    if px0 < min_x {
                        min_x = px0;
                    }
                    if px1 > max_x {
                        max_x = px1;
                    }
                    let y32 = ry as u32;
                    if y32 < min_y {
                        min_y = y32;
                    }
                    if y32 + 1 > max_y {
                        max_y = y32 + 1;
                    }
                }

                src_off += n;
                dst_off += n;
                col_bytes += n;
            }
        }

        if max_x > min_x && max_y > min_y {
            Some((min_x, min_y, max_x - min_x, max_y - min_y))
        } else {
            None
        }
    }
}

/// VirtIO-GPU 2D hardware driver.
pub struct VirtioGpu {
    name: String,
    transport: Arc<dyn VirtioTransport>,
    ctrl: IrqSpinLock<GpuCtrlState>,
    cursor: IrqSpinLock<GpuCursorState>,
    next_res_id: AtomicU32,
    width: u32,
    height: u32,
    primary_res_id: u32,
    primary_fb: PrimaryFbBacking,
}

impl VirtioGpu {
    /// Initialize a VirtIO-GPU 2D device over `transport`, query display geometry, and
    /// configure a primary scanout 0 framebuffer for kernel console / [`GpuDevice`] callers.
    pub fn new(name: impl Into<String>, transport: Arc<dyn VirtioTransport>) -> SysResult<Self> {
        if transport.device_id() != VIRTIO_DEV_GPU {
            return Err(Errno::ENODEV);
        }

        let _features = transport.negotiate_features(0)?;
        let ctrlq = VirtQueue::new(transport.as_ref(), 0, 64)?;
        let cursorq = VirtQueue::new(transport.as_ref(), 1, 16).ok();
        let dma = DmaBuffer::alloc_zeroed(2 * PAGE_SIZE)?;
        let cursor_dma = DmaBuffer::alloc_zeroed(PAGE_SIZE)?;

        transport.driver_ok();

        let mut state = GpuCtrlState { ctrlq, dma };
        let cursor_state = GpuCursorState {
            cursorq,
            dma: cursor_dma,
            fb: None,
            res_id: 0,
            last_img_hash: 0,
            last_hot: (0, 0),
            visible: false,
        };

        // Query host display geometry via GET_DISPLAY_INFO.
        let disp_req = VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_GET_DISPLAY_INFO);
        let (width, height) = match state.exec_cmd::<VirtioGpuCtrlHdr, VirtioGpuRespDisplayInfo>(
            transport.as_ref(),
            &disp_req,
        ) {
            Ok(resp) if resp.hdr.kind == VIRTIO_GPU_RESP_OK_DISPLAY_INFO => {
                let mut found = None;
                for pmode in resp.pmodes.iter() {
                    if pmode.enabled != 0 && pmode.r.width > 0 && pmode.r.height > 0 {
                        found = Some((pmode.r.width, pmode.r.height));
                        break;
                    }
                }
                found.unwrap_or((DEFAULT_WIDTH, DEFAULT_HEIGHT))
            }
            _ => (DEFAULT_WIDTH, DEFAULT_HEIGHT),
        };

        // Allocate a primary scanout 0 framebuffer (contiguous when possible, scatter-gather fallback).
        let fb_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or(Errno::ENOMEM)?;
        let (primary_fb, backing_entries) = PrimaryFbBacking::alloc(fb_bytes)?;
        let primary_res_id = 1u32;

        // Create primary 2D resource, attach backing, set scanout, and initial flush.
        let create_req = VirtioGpuResourceCreate2d {
            hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_RESOURCE_CREATE_2D),
            resource_id: primary_res_id,
            format: VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM,
            width,
            height,
        };
        state.exec_nodata(transport.as_ref(), &create_req)?;

        let ext_dma = prepare_attach_entries_dma(&backing_entries)?;
        state.exec_attach_backing(
            transport.as_ref(),
            primary_res_id,
            &backing_entries,
            ext_dma.as_ref(),
        )?;

        let scanout_req = VirtioGpuSetScanout {
            hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_SET_SCANOUT),
            r: VirtioGpuRect {
                x: 0,
                y: 0,
                width,
                height,
            },
            scanout_id: 0,
            resource_id: primary_res_id,
        };
        state.exec_nodata(transport.as_ref(), &scanout_req)?;

        let xfer_req = VirtioGpuTransferToHost2d {
            hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D),
            r: VirtioGpuRect {
                x: 0,
                y: 0,
                width,
                height,
            },
            offset: 0,
            resource_id: primary_res_id,
            padding: 0,
        };
        let _ = state.exec_nodata(transport.as_ref(), &xfer_req);

        let flush_req = VirtioGpuResourceFlush {
            hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_RESOURCE_FLUSH),
            r: VirtioGpuRect {
                x: 0,
                y: 0,
                width,
                height,
            },
            resource_id: primary_res_id,
            padding: 0,
        };
        let _ = state.exec_nodata(transport.as_ref(), &flush_req);

        Ok(Self {
            name: name.into(),
            transport,
            ctrl: IrqSpinLock::with_rank(state, LockRank::Driver),
            cursor: IrqSpinLock::with_rank(cursor_state, LockRank::Driver),
            next_res_id: AtomicU32::new(primary_res_id + 1),
            width,
            height,
            primary_res_id,
            primary_fb,
        })
    }

    /// Re-query `GET_DISPLAY_INFO` from the VirtIO-GPU device.
    pub fn get_display_info(&self) -> SysResult<VirtioGpuRespDisplayInfo> {
        let req = VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_GET_DISPLAY_INFO);
        let resp: VirtioGpuRespDisplayInfo = self.ctrl.lock().exec_cmd(self.transport.as_ref(), &req)?;
        if resp.hdr.kind == VIRTIO_GPU_RESP_OK_DISPLAY_INFO {
            Ok(resp)
        } else {
            Err(Errno::EIO)
        }
    }
}

impl GpuDisplayBackend for VirtioGpu {
    fn driver_name(&self) -> &'static str {
        "virtio_gpu"
    }

    fn preferred_mode(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn alloc_resource_id(&self) -> u32 {
        self.next_res_id.fetch_add(1, Ordering::Relaxed)
    }

    fn create_resource_2d(&self, res_id: u32, format: u32, width: u32, height: u32) -> SysResult<()> {
        let req = VirtioGpuResourceCreate2d {
            hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_RESOURCE_CREATE_2D),
            resource_id: res_id,
            format,
            width,
            height,
        };
        self.ctrl.lock().exec_nodata(self.transport.as_ref(), &req)
    }

    fn attach_backing(&self, res_id: u32, entries: &[VirtioGpuMemEntry]) -> SysResult<()> {
        // Allocate overflow scatter-gather DMA outside `self.ctrl` (`LockRank::Driver`)
        // to strictly respect `LockRank::FrameAlloc < LockRank::Driver`.
        let ext_dma = prepare_attach_entries_dma(entries)?;
        self.ctrl.lock().exec_attach_backing(
            self.transport.as_ref(),
            res_id,
            entries,
            ext_dma.as_ref(),
        )
    }

    fn set_scanout(&self, scanout_id: u32, res_id: u32, width: u32, height: u32) -> SysResult<()> {
        let req = VirtioGpuSetScanout {
            hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_SET_SCANOUT),
            r: VirtioGpuRect {
                x: 0,
                y: 0,
                width,
                height,
            },
            scanout_id,
            resource_id: res_id,
        };
        self.ctrl.lock().exec_nodata(self.transport.as_ref(), &req)
    }

    fn transfer_to_host_2d(
        &self,
        res_id: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        offset: u64,
    ) -> SysResult<()> {
        let req = VirtioGpuTransferToHost2d {
            hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D),
            r: VirtioGpuRect {
                x,
                y,
                width: w,
                height: h,
            },
            offset,
            resource_id: res_id,
            padding: 0,
        };
        self.ctrl.lock().exec_nodata(self.transport.as_ref(), &req)
    }

    fn resource_flush(&self, res_id: u32, x: u32, y: u32, w: u32, h: u32) -> SysResult<()> {
        let req = VirtioGpuResourceFlush {
            hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_RESOURCE_FLUSH),
            r: VirtioGpuRect {
                x,
                y,
                width: w,
                height: h,
            },
            resource_id: res_id,
            padding: 0,
        };
        self.ctrl.lock().exec_nodata(self.transport.as_ref(), &req)
    }

    fn resource_unref(&self, res_id: u32) -> SysResult<()> {
        let req = VirtioGpuResourceUnref {
            hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_RESOURCE_UNREF),
            resource_id: res_id,
            padding: 0,
        };
        self.ctrl.lock().exec_nodata(self.transport.as_ref(), &req)
    }

    fn present_2d(
        &self,
        scanout_id: u32,
        res_id: u32,
        fb_w: u32,
        fb_h: u32,
        need_set_scanout: bool,
        transfer_rect: Option<(u32, u32, u32, u32, u64)>,
        flush_rect: Option<(u32, u32, u32, u32)>,
    ) -> SysResult<()> {
        self.ctrl.lock().exec_present_batch(
            self.transport.as_ref(),
            scanout_id,
            res_id,
            fb_w,
            fb_h,
            need_set_scanout,
            transfer_rect,
            flush_rect,
        )
    }

    fn present_persistent_2d(
        &self,
        scanout_id: u32,
        fb_w: u32,
        fb_h: u32,
        pitch: u32,
        virtio_fmt: u32,
        pages: &[BackingPage],
        rects: &[(u32, u32, u32, u32)],
        need_full_bind: bool,
    ) -> SysResult<PersistentPresent> {
        if scanout_id != 0
            || fb_w != self.width
            || fb_h != self.height
            || !matches!(
                virtio_fmt,
                VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM | VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM
            )
        {
            return Ok(PersistentPresent::Unsupported);
        }
        let dst_pitch = (self.width as usize) * 4;
        let mut ctrl = self.ctrl.lock();
        if need_full_bind {
            let full = [(0u32, 0u32, self.width, self.height)];
            self.primary_fb.blit_rect_from_pages(
                dst_pitch,
                pages,
                pitch as usize,
                0,
                0,
                self.width,
                self.height,
            );
            ctrl.exec_present_multi_rect(
                self.transport.as_ref(),
                0,
                self.primary_res_id,
                self.width,
                self.height,
                dst_pitch as u32,
                true,
                &full,
            )?;
            return Ok(PersistentPresent::Flushed(
                (self.width as u64) * (self.height as u64),
            ));
        }

        if rects.is_empty() {
            // No explicit `FB_DAMAGE_CLIPS` supplied (e.g. wlroots hardware-cursor move swapping
            // identical buffers, or legacy compositor without damage clips): diff against
            // `primary_fb` in 64-bit words and skip host VirtIO-GPU flush completely if unchanged!
            let Some(dirty) = self.primary_fb.diff_and_blit_full_from_pages(
                self.width,
                self.height,
                dst_pitch,
                pages,
                pitch as usize,
            ) else {
                return Ok(PersistentPresent::Unchanged);
            };
            let one = [dirty];
            ctrl.exec_present_multi_rect(
                self.transport.as_ref(),
                0,
                self.primary_res_id,
                self.width,
                self.height,
                dst_pitch as u32,
                false,
                &one,
            )?;
            return Ok(PersistentPresent::Flushed(
                (dirty.2 as u64) * (dirty.3 as u64),
            ));
        }

        let mut px = 0u64;
        for &(rx, ry, rw, rh) in rects.iter().take(4) {
            self.primary_fb
                .blit_rect_from_pages(dst_pitch, pages, pitch as usize, rx, ry, rw, rh);
            px += (rw as u64) * (rh as u64);
        }
        ctrl.exec_present_multi_rect(
            self.transport.as_ref(),
            0,
            self.primary_res_id,
            self.width,
            self.height,
            dst_pitch as u32,
            false,
            rects,
        )?;
        Ok(PersistentPresent::Flushed(px))
    }

    fn update_cursor_2d(
        &self,
        scanout_id: u32,
        x: i32,
        y: i32,
        hot_x: i32,
        hot_y: i32,
        img: Option<(&[BackingPage], u32, u32, u32)>,
    ) -> SysResult<bool> {
        // Hide hardware cursor when no FB is attached.
        let Some((src_pages, src_w, src_h, src_pitch)) = img else {
            let mut cur = self.cursor.lock();
            if cur.cursorq.is_none() {
                return Ok(false);
            }
            if !cur.visible {
                return Ok(true);
            }
            let req = VirtioGpuUpdateCursor {
                hdr: VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_UPDATE_CURSOR),
                pos: VirtioGpuCursorPos {
                    scanout_id,
                    x: 0,
                    y: 0,
                    padding: 0,
                },
                resource_id: 0,
                hot_x: 0,
                hot_y: 0,
                padding: 0,
            };
            cur.visible = false;
            return cur.submit_cursor_cmd(self.transport.as_ref(), &req);
        };

        // Ensure cursorq exists and lazily create the persistent 64x64 BGRA8888 cursor resource
        // outside `self.cursor` to strictly respect `FrameAlloc < Driver` and avoid nested Driver locks.
        let (has_cq, existing_res) = {
            let cur = self.cursor.lock();
            (cur.cursorq.is_some(), cur.res_id)
        };
        if !has_cq {
            return Ok(false);
        }
        if existing_res == 0 {
            let cursor_bytes =
                (VIRTIO_GPU_CURSOR_DIM as usize) * (VIRTIO_GPU_CURSOR_DIM as usize) * 4;
            let fb = DmaBuffer::alloc_zeroed(cursor_bytes)?;
            let res_id = self.alloc_resource_id();
            self.create_resource_2d(
                res_id,
                VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM,
                VIRTIO_GPU_CURSOR_DIM,
                VIRTIO_GPU_CURSOR_DIM,
            )?;
            let entry = VirtioGpuMemEntry {
                addr: fb.pa().as_u64(),
                length: cursor_bytes as u32,
                padding: 0,
            };
            if let Err(e) = self.attach_backing(res_id, &[entry]) {
                let _ = self.resource_unref(res_id);
                return Err(e);
            }
            let mut stale_res = 0u32;
            {
                let mut cur = self.cursor.lock();
                if cur.res_id == 0 {
                    cur.fb = Some(fb);
                    cur.res_id = res_id;
                } else {
                    stale_res = res_id;
                }
            }
            if stale_res != 0 {
                let _ = self.resource_unref(stale_res);
            }
        }

        // Copy up to 64x64 pixels into the contiguous cursor DMA buffer and compute FNV-1a hash
        // to skip redundant host transfers when only cursor position changed.
        let hx = hot_x.clamp(0, VIRTIO_GPU_CURSOR_DIM as i32 - 1) as u32;
        let hy = hot_y.clamp(0, VIRTIO_GPU_CURSOR_DIM as i32 - 1) as u32;
        let (res_id, img_changed, need_update_cmd) = {
            let mut cur = self.cursor.lock();
            let res_id = cur.res_id;
            let Some(fb) = cur.fb.as_mut() else {
                return Ok(false);
            };
            let dst = fb.as_mut_slice();
            dst.fill(0);
            let copy_w = (src_w.min(VIRTIO_GPU_CURSOR_DIM)) as usize;
            let copy_h = (src_h.min(VIRTIO_GPU_CURSOR_DIM)) as usize;
            let row_bytes = copy_w * 4;
            let dst_pitch = (VIRTIO_GPU_CURSOR_DIM as usize) * 4;
            let src_total = src_pages.len() * PAGE_SIZE;

            let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
            for ry in 0..copy_h {
                let mut src_off = ry.saturating_mul(src_pitch as usize);
                if src_off.saturating_add(row_bytes) > src_total {
                    break;
                }
                let dst_row = &mut dst[ry * dst_pitch..ry * dst_pitch + row_bytes];
                let mut done = 0usize;
                while done < row_bytes {
                    let s_idx = src_off / PAGE_SIZE;
                    let s_off = src_off % PAGE_SIZE;
                    let n = (row_bytes - done).min(PAGE_SIZE - s_off);
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            src_pages[s_idx].as_ptr().add(s_off),
                            dst_row.as_mut_ptr().add(done),
                            n,
                        );
                    }
                    src_off += n;
                    done += n;
                }
                // Hash row in 64-bit chunks for speed (only 512 u64 reads for full 64x64 cursor).
                for chunk in dst_row.chunks_exact(8) {
                    let w = u64::from_ne_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    hash ^= w;
                    hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
                }
            }
            let img_changed = !cur.visible || hash != cur.last_img_hash;
            let hot_changed = cur.last_hot != (hx, hy);
            cur.last_img_hash = hash;
            cur.last_hot = (hx, hy);
            (res_id, img_changed, img_changed || hot_changed || !cur.visible)
        };

        if img_changed {
            self.transfer_to_host_2d(
                res_id,
                0,
                0,
                VIRTIO_GPU_CURSOR_DIM,
                VIRTIO_GPU_CURSOR_DIM,
                0,
            )?;
        }

        let mut cur = self.cursor.lock();
        cur.visible = true;
        let cmd = if need_update_cmd {
            VIRTIO_GPU_CMD_UPDATE_CURSOR
        } else {
            VIRTIO_GPU_CMD_MOVE_CURSOR
        };
        let req = VirtioGpuUpdateCursor {
            hdr: VirtioGpuCtrlHdr::new(cmd),
            pos: VirtioGpuCursorPos {
                scanout_id,
                x: x as u32,
                y: y as u32,
                padding: 0,
            },
            resource_id: res_id,
            hot_x: hx,
            hot_y: hy,
            padding: 0,
        };
        cur.submit_cursor_cmd(self.transport.as_ref(), &req)
    }

    fn move_cursor_2d(
        &self,
        scanout_id: u32,
        x: i32,
        y: i32,
        hot_x: i32,
        hot_y: i32,
    ) -> SysResult<bool> {
        let mut cur = self.cursor.lock();
        if cur.cursorq.is_none() || !cur.visible || cur.res_id == 0 {
            return Ok(false);
        }
        let hx = hot_x.clamp(0, VIRTIO_GPU_CURSOR_DIM as i32 - 1) as u32;
        let hy = hot_y.clamp(0, VIRTIO_GPU_CURSOR_DIM as i32 - 1) as u32;
        let cmd = if cur.last_hot != (hx, hy) {
            cur.last_hot = (hx, hy);
            VIRTIO_GPU_CMD_UPDATE_CURSOR
        } else {
            VIRTIO_GPU_CMD_MOVE_CURSOR
        };
        let req = VirtioGpuUpdateCursor {
            hdr: VirtioGpuCtrlHdr::new(cmd),
            pos: VirtioGpuCursorPos {
                scanout_id,
                x: x as u32,
                y: y as u32,
                padding: 0,
            },
            resource_id: cur.res_id,
            hot_x: hx,
            hot_y: hy,
            padding: 0,
        };
        cur.submit_cursor_cmd(self.transport.as_ref(), &req)
    }
}

impl GpuDevice for VirtioGpu {
    fn display_info(&self) -> GpuDisplayInfo {
        GpuDisplayInfo {
            width: self.width,
            height: self.height,
            stride: self.width * 4,
            bpp: 32,
            fb_pa: self.primary_fb.pa(),
            fb_size: (self.width as usize) * (self.height as usize) * 4,
        }
    }

    fn flush_rect(&self, x: u32, y: u32, w: u32, h: u32) -> SysResult<()> {
        if w == 0 || h == 0 {
            return Ok(());
        }
        let clamped_w = w.min(self.width.saturating_sub(x));
        let clamped_h = h.min(self.height.saturating_sub(y));
        if clamped_w == 0 || clamped_h == 0 {
            return Ok(());
        }
        let offset = ((y as u64) * (self.width as u64) + (x as u64)) * 4;
        self.transfer_to_host_2d(self.primary_res_id, x, y, clamped_w, clamped_h, offset)?;
        self.resource_flush(self.primary_res_id, x, y, clamped_w, clamped_h)
    }

    fn fb_ptr(&self) -> Option<(*mut u8, usize)> {
        self.primary_fb
            .ptr()
            .map(|p| (p, (self.width as usize) * (self.height as usize) * 4))
    }

    fn name(&self) -> &str {
        &self.name
    }
}
