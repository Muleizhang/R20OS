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
}

struct GpuCtrlState {
    ctrlq: VirtQueue,
    _cursorq: Option<VirtQueue>,
    /// 2-page DMA scratch buffer: page 0 = request struct, page 1 = response struct.
    dma: DmaBuffer,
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

enum PrimaryFbBacking {
    Contiguous(DmaBuffer),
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
            Self::Scattered(p) => p.first().map(|f| f.pa()).unwrap_or(PhysAddr::ZERO),
        }
    }

    fn ptr(&self) -> Option<*mut u8> {
        match self {
            Self::Contiguous(d) => Some(d.as_mut_ptr()),
            Self::Scattered(_) => None,
        }
    }
}

/// VirtIO-GPU 2D hardware driver.
pub struct VirtioGpu {
    name: String,
    transport: Arc<dyn VirtioTransport>,
    ctrl: IrqSpinLock<GpuCtrlState>,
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

        transport.driver_ok();

        let mut state = GpuCtrlState {
            ctrlq,
            _cursorq: cursorq,
            dma,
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
