//! CUDA virtual ranges for parallel attention caches. All slots draw physical
//! pages from the same device. Kernels keep their contiguous, stable addresses.
use super::{Buf, CudaContext, Gpu, sys};
use crate::backend::Backend;
use anyhow::{Result, ensure};
use std::sync::{Arc, Mutex};

struct Range {
    ctx: Arc<CudaContext>,
    addr: u64,
    reserved: usize,
    page: usize,
    // Each mapping must be unmapped as a whole. Growth appends one extent.
    ends: Mutex<Vec<usize>>,
}

fn properties(ctx: &CudaContext) -> sys::CUmemAllocationProp {
    // CUDA requires all unused allocation flags and metadata to be zero.
    let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = ctx.ordinal() as i32;
    prop
}

impl Range {
    fn reserve(ctx: Arc<CudaContext>, bytes: usize) -> Result<Self> {
        ctx.bind_to_thread()?;
        let mut page = 0;
        let mut addr = 0;
        let mode = sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM;
        unsafe { sys::cuMemGetAllocationGranularity(&mut page, &properties(&ctx), mode) }.result()?;
        let reserved = bytes.next_multiple_of(page);
        unsafe { sys::cuMemAddressReserve(&mut addr, reserved, 0, 0, 0) }.result()?;
        Ok(Self { ctx, addr, reserved, page, ends: Mutex::new(Vec::new()) })
    }

    fn extend(&self, bytes: usize) -> Result<()> {
        let end = bytes.next_multiple_of(self.page);
        ensure!(end <= self.reserved, "KV exceeds reserved address space");
        let mut ends = self.ends.lock().unwrap();
        let start = ends.last().copied().unwrap_or(0);
        if end <= start { return Ok(()) }
        let addr = self.addr + start as u64;
        let size = end - start;
        let prop = properties(&self.ctx);
        let access = sys::CUmemAccessDesc {
            location: prop.location,
            flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        // Map only the unused suffix. The mapping retains the allocation after release.
        unsafe {
            let mut handle = 0;
            sys::cuMemCreate(&mut handle, size, &prop, 0).result()?;
            let mapped = sys::cuMemMap(addr, size, 0, handle, 0).result();
            let released = sys::cuMemRelease(handle).result();
            mapped?;
            ends.push(end);
            released?;
            sys::cuMemSetAccess(addr, size, &access, 1).result()?;
        }
        Ok(())
    }

    // Only after every stream using the suffix has completed.
    fn trim(&self, bytes: usize) -> Result<()> {
        let mut ends = self.ends.lock().unwrap();
        while let Some(&end) = ends.last() {
            let start = ends.iter().rev().nth(1).copied().unwrap_or(0);
            if start < bytes { break }
            unsafe { sys::cuMemUnmap(self.addr + start as u64, end - start) }.result()?;
            ends.pop();
        }
        Ok(())
    }
}

impl Drop for Range {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_ok() {
            let _ = self.ctx.synchronize();
            let _ = self.trim(0);
            unsafe { sys::cuMemAddressFree(self.addr, self.reserved); }
        }
    }
}

pub(super) fn allocate(g: &Gpu, initial: usize, max: usize) -> Result<Buf> {
    let range = Range::reserve(g.ctx.clone(), max)?;
    g.check_floor(initial.next_multiple_of(range.page))?;
    range.extend(initial)?;
    let buf = Buf::new(range.addr, initial, range);
    g.memset(&buf)?;
    Ok(buf)
}

pub(crate) fn paged(b: &Buf) -> bool { b.owner::<Range>().is_some() }

pub(crate) fn resize(g: &dyn Backend, buffers: &[&Buf], old: usize, new: usize, margin: usize) -> Result<()> {
    g.sync_freed()?;
    if new > old {
        let additional: usize = buffers.iter().map(|b| {
            let page = b.owner::<Range>().unwrap().page;
            (b.len() / old * new).next_multiple_of(page) - b.len().next_multiple_of(page)
        }).sum();
        ensure!(additional <= g.mem_info()?.0.saturating_sub(margin), "insufficient VRAM for {additional} more KV bytes");
        for b in buffers {
            if let Err(e) = b.owner::<Range>().unwrap().extend(b.len() / old * new) {
                for prior in buffers { prior.owner::<Range>().unwrap().trim(prior.len())?; }
                return Err(e);
            }
        }
    } else {
        for b in buffers {
            b.owner::<Range>().unwrap().trim(b.len() / old * new)?;
        }
    }
    Ok(())
}
