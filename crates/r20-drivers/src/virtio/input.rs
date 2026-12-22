//! VirtIO-Input 1.0 keyboard/mouse driver (VirtIO 1.0 §5.8), feeding 24-byte Linux
//! `InputEvent`s into an attached [`EvdevDevice`] (`/dev/input/eventN`) and implementing
//! `r20_core::dev_iface::InputDevice`.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;
use core::sync::atomic::{fence, AtomicU16, Ordering};

use r20_core::dev_iface::{
    InputDevice, InputEvent, InputSysfsCaps, EV_ABS, EV_KEY, EV_REL, EV_SYN,
};
use r20_core::errno::{Errno, SysResult};
use r20_core::sync::{IrqSpinLock, LockRank};

use crate::dma::DmaBuffer;
use crate::evdev::{
    current_timeval_for_clock, EvdevCaps, EvdevDevice, InputAbsInfo, InputHardwarePoller, InputId,
    BUS_VIRTIO, EV_LED, EV_MSC, EV_REP, EV_SW,
};
use crate::virtio::queue::{DescBuf, VirtQueue};
use crate::virtio::transport::{VirtioTransport, VIRTIO_DEV_INPUT};

/// VirtIO-Input config `select` values (VirtIO 1.0 §5.8.2).
pub const VIRTIO_INPUT_CFG_UNSET: u8 = 0x00;
pub const VIRTIO_INPUT_CFG_ID_NAME: u8 = 0x01;
pub const VIRTIO_INPUT_CFG_ID_SERIAL: u8 = 0x02;
pub const VIRTIO_INPUT_CFG_ID_DEVIDS: u8 = 0x03;
pub const VIRTIO_INPUT_CFG_PROP_BITS: u8 = 0x10;
pub const VIRTIO_INPUT_CFG_EV_BITS: u8 = 0x11;
pub const VIRTIO_INPUT_CFG_ABS_INFO: u8 = 0x12;

/// Config space offsets for `struct virtio_input_config`.
const CFG_SELECT: usize = 0;
const CFG_SUBSEL: usize = 1;
const CFG_SIZE: usize = 2;
const CFG_PAYLOAD: usize = 8;

/// Wire-format VirtIO-Input event written by the device into `eventq` (8 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VirtioInputEvent {
    pub kind: u16,
    pub code: u16,
    pub value: u32,
}

const _: () = assert!(size_of::<VirtioInputEvent>() == 8);

const EVENT_QUEUE_SIZE: u16 = 256;
const EVENT_STRIDE: usize = 16; // 16-byte aligned slot per 8-byte VirtioInputEvent

const INPUT_POLL_STACK_CAP: usize = 64;

struct InputEventQueue {
    vq: VirtQueue,
    dma: DmaBuffer,
    num_slots: usize,
    head_to_slot: Vec<u16>,
}

impl InputEventQueue {
    fn new(transport: &dyn VirtioTransport) -> SysResult<Self> {
        let vq = VirtQueue::new(transport, 0, EVENT_QUEUE_SIZE)?;
        let qsize = vq.size() as usize;
        let num_slots = qsize.min(EVENT_QUEUE_SIZE as usize);
        let dma = DmaBuffer::alloc_zeroed(num_slots * EVENT_STRIDE)?;
        let mut eq = Self {
            vq,
            dma,
            num_slots,
            head_to_slot: vec![0u16; qsize],
        };
        for slot in 0..num_slots {
            eq.post_slot(slot)?;
        }
        Ok(eq)
    }

    fn post_slot(&mut self, slot: usize) -> SysResult<()> {
        let pa = self.dma.pa_at(slot * EVENT_STRIDE);
        let head = self
            .vq
            .submit_chain(&[DescBuf::writable(pa, size_of::<VirtioInputEvent>() as u32)])?;
        self.head_to_slot[head as usize] = slot as u16;
        Ok(())
    }

    fn poll_batch(
        &mut self,
        transport: &dyn VirtioTransport,
        budget: usize,
        out: &mut [VirtioInputEvent; INPUT_POLL_STACK_CAP],
    ) -> usize {
        let max_ev = budget.min(INPUT_POLL_STACK_CAP);
        let mut out_len = 0usize;
        let mut repost = [0usize; INPUT_POLL_STACK_CAP];
        let mut repost_len = 0usize;
        let dma_ptr = self.dma.as_ptr();
        let head_to_slot = &self.head_to_slot;

        let res = self.vq.poll_used_napi(transport, max_ev, |head, _len| {
            let slot = head_to_slot[head as usize] as usize;
            let ev = unsafe {
                core::ptr::read_volatile(
                    dma_ptr.add(slot * EVENT_STRIDE) as *const VirtioInputEvent
                )
            };
            if out_len < INPUT_POLL_STACK_CAP {
                out[out_len] = ev;
                out_len += 1;
            }
            if repost_len < INPUT_POLL_STACK_CAP {
                repost[repost_len] = slot;
                repost_len += 1;
            }
        });

        if repost_len > 0 {
            for &slot in &repost[..repost_len] {
                let _ = self.post_slot(slot);
            }
            transport.notify_queue(self.vq.queue_idx());
        }
        debug_assert_eq!(out_len, res.processed);
        out_len
    }
}

/// VirtIO-Input hardware driver owning `eventq`/`statusq` and feeding an [`EvdevDevice`].
pub struct VirtioInput {
    transport: Arc<dyn VirtioTransport>,
    eventq: IrqSpinLock<InputEventQueue>,
    used_idx_ptr: *const u16,
    last_used_shadow: AtomicU16,
    _statusq: Option<IrqSpinLock<VirtQueue>>,
    evdev: Arc<EvdevDevice>,
}

// SAFETY: `used_idx_ptr` points into the pinned DMA ring owned by `eventq` for the full lifetime of `VirtioInput`.
unsafe impl Send for VirtioInput {}
unsafe impl Sync for VirtioInput {}

impl VirtioInput {
    /// Query `virtio_input_config` for `(select, subsel)` and return the raw payload bytes.
    fn query_config(transport: &dyn VirtioTransport, select: u8, subsel: u8) -> Vec<u8> {
        transport.write_config_u8(CFG_SELECT, select);
        transport.write_config_u8(CFG_SUBSEL, subsel);
        fence(Ordering::SeqCst);
        let size = (transport.read_config_u8(CFG_SIZE) as usize).min(128);
        let mut data = vec![0u8; size];
        if size > 0 {
            transport.read_config_bytes(CFG_PAYLOAD, &mut data);
        }
        transport.write_config_u8(CFG_SELECT, VIRTIO_INPUT_CFG_UNSET);
        transport.write_config_u8(CFG_SUBSEL, 0);
        data
    }

    fn probe_caps(transport: &dyn VirtioTransport, minor: u32) -> EvdevCaps {
        let name_bytes = Self::query_config(transport, VIRTIO_INPUT_CFG_ID_NAME, 0);
        let name_end = name_bytes
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(name_bytes.len());
        let name = core::str::from_utf8(&name_bytes[..name_end])
            .ok()
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| alloc::format!("virtio-input{}", minor));

        let devids = Self::query_config(transport, VIRTIO_INPUT_CFG_ID_DEVIDS, 0);
        let id = if devids.len() >= 8 {
            InputId {
                bustype: u16::from_le_bytes([devids[0], devids[1]]),
                vendor: u16::from_le_bytes([devids[2], devids[3]]),
                product: u16::from_le_bytes([devids[4], devids[5]]),
                version: u16::from_le_bytes([devids[6], devids[7]]),
            }
        } else {
            InputId {
                bustype: BUS_VIRTIO,
                vendor: 0x1AF4,
                product: 0x0012,
                version: 0x0001,
            }
        };

        let mut ev_bits = vec![0u8; 4];
        EvdevCaps::set_bit(&mut ev_bits, EV_SYN);

        let mut type_bits = BTreeMap::new();
        for &ev_type in &[EV_KEY, EV_REL, EV_ABS, EV_MSC, EV_SW, EV_LED, EV_REP] {
            let bits = Self::query_config(transport, VIRTIO_INPUT_CFG_EV_BITS, ev_type as u8);
            if !bits.is_empty() && bits.iter().any(|&b| b != 0) {
                EvdevCaps::set_bit(&mut ev_bits, ev_type);
                type_bits.insert(ev_type, bits);
            }
        }

        let prop_bits = Self::query_config(transport, VIRTIO_INPUT_CFG_PROP_BITS, 0);

        let mut abs_info = BTreeMap::new();
        if let Some(abs_bits) = type_bits.get(&EV_ABS) {
            // Probe `VIRTIO_INPUT_CFG_ABS_INFO` for every set bit across `EV_ABS` (`0..64`,
            // covering `ABS_X`, `ABS_Y`, `ABS_Z`, `ABS_WHEEL`, `ABS_MT_*`, etc.).
            let max_axis = (abs_bits.len() * 8).min(64);
            for axis in 0..max_axis {
                if (abs_bits[axis / 8] & (1u8 << (axis % 8))) != 0 {
                    let raw = Self::query_config(transport, VIRTIO_INPUT_CFG_ABS_INFO, axis as u8);
                    if raw.len() >= 20 {
                        let min = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                        let max = i32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
                        let fuzz = i32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
                        let flat = i32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
                        let res = i32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
                        abs_info.insert(
                            axis as u16,
                            InputAbsInfo {
                                value: 0,
                                minimum: min,
                                maximum: max,
                                fuzz,
                                flat,
                                resolution: res,
                            },
                        );
                    }
                }
            }
        }

        EvdevCaps {
            name,
            phys: alloc::format!("virtio/input{}", minor),
            id,
            ev_bits,
            type_bits,
            abs_info,
            prop_bits,
        }
    }

    /// Initialize a VirtIO-Input device over `transport` and bind it to an [`EvdevDevice`].
    pub fn new(minor: u32, transport: Arc<dyn VirtioTransport>) -> SysResult<Arc<Self>> {
        if transport.device_id() != VIRTIO_DEV_INPUT {
            return Err(Errno::ENODEV);
        }

        let _features = transport.negotiate_features(0)?;
        let caps = Self::probe_caps(transport.as_ref(), minor);
        let eventq = InputEventQueue::new(transport.as_ref())?;
        let used_idx_ptr = eventq.vq.used_idx_ptr_raw();
        let last_used_init = eventq.vq.last_used_idx();
        let statusq = VirtQueue::new(transport.as_ref(), 1, 16)
            .ok()
            .map(|q| IrqSpinLock::with_rank(q, LockRank::Driver));

        transport.driver_ok();
        transport.notify_queue(0);

        let evdev = Arc::new(EvdevDevice::new(minor, caps));
        let dev = Arc::new(Self {
            transport,
            eventq: IrqSpinLock::with_rank(eventq, LockRank::Driver),
            used_idx_ptr,
            last_used_shadow: AtomicU16::new(last_used_init),
            _statusq: statusq,
            evdev: evdev.clone(),
        });
        evdev.attach_poller(dev.clone());
        Ok(dev)
    }

    #[inline]
    pub fn evdev(&self) -> Arc<EvdevDevice> {
        self.evdev.clone()
    }

    /// Number of pre-posted VirtIO `eventq` descriptor slots (up to `EVENT_QUEUE_SIZE` = 256).
    #[inline]
    pub fn event_queue_slots(&self) -> usize {
        self.eventq.lock().num_slots
    }

    /// Drain up to `budget` completed events from the VirtIO `eventq` into the attached `EvdevDevice`.
    pub fn poll_events(&self, budget: usize) -> usize {
        // Lock-free fast check: skip `IrqSpinLock` completely when the hardware Used ring is idle.
        let used_idx = unsafe { core::ptr::read_volatile(self.used_idx_ptr) };
        if used_idx == self.last_used_shadow.load(Ordering::Relaxed) {
            return 0;
        }
        let t0 = r20_core::perf::ticks_if_enabled();
        r20_core::perf::inc(&r20_core::perf::PERF.input_poll_calls);
        let mut total = 0usize;
        let mut raw_buf = [VirtioInputEvent::default(); INPUT_POLL_STACK_CAP];
        while total < budget {
            let want = (budget - total).min(INPUT_POLL_STACK_CAP);
            let n = {
                let mut eq = self.eventq.lock();
                if !eq.vq.has_used() {
                    self.last_used_shadow
                        .store(eq.vq.last_used_idx(), Ordering::Release);
                    break;
                }
                let count = eq.poll_batch(self.transport.as_ref(), want, &mut raw_buf);
                self.last_used_shadow
                    .store(eq.vq.last_used_idx(), Ordering::Release);
                count
            };
            if n == 0 {
                break;
            }
            r20_core::perf::add(&r20_core::perf::PERF.input_events, n as u64);
            let (tv_sec, tv_usec) = current_timeval_for_clock(self.evdev.clock_id());
            for &raw in &raw_buf[..n] {
                self.evdev.push_event(InputEvent {
                    tv_sec,
                    tv_usec,
                    kind: raw.kind,
                    code: raw.code,
                    value: raw.value as i32,
                });
            }
            total += n;
            if n < want {
                break;
            }
        }
        if total > 0 {
            r20_core::services::KernelServices::notify_io_event();
        }
        r20_core::perf::add_ticks(&r20_core::perf::PERF.input_poll_ticks, t0);
        total
    }
}

impl InputHardwarePoller for VirtioInput {
    fn poll_hardware(&self) -> usize {
        self.poll_events(128)
    }
}

impl InputDevice for VirtioInput {
    fn poll_event(&self) -> Option<InputEvent> {
        self.evdev.poll_event()
    }

    fn has_events(&self) -> bool {
        self.evdev.has_events()
    }

    fn name(&self) -> &str {
        self.evdev.name()
    }

    fn sysfs_caps(&self) -> Option<InputSysfsCaps> {
        self.evdev.sysfs_caps()
    }
}
