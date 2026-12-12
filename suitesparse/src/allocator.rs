//! Thread-local large-block recycler for `SuiteSparse` workspace allocations.
//!
//! Repeated numeric factorizations (such as `umfpack_di_numeric`) allocate and
//! free multi-megabyte workspace buffers on every call, triggering repeated
//! `mmap`/`munmap` syscalls, page faults, and kernel `mmap_lock` contention
//! across worker threads. Installing this hook once at program startup recycles
//! already-faulted blocks per thread while bounding cached memory per thread.

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr::{copy_nonoverlapping, null_mut, write_bytes};
use std::sync::Once;

use suitesparse_sys::{
    SuiteSparse_config_calloc_func_set, SuiteSparse_config_free_func_set,
    SuiteSparse_config_malloc_func_set, SuiteSparse_config_realloc_func_set,
};

unsafe extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

const MAGIC: usize = 0x5353_504F_4F4C_424C;
const HEADER_BYTES: usize = std::mem::size_of::<Header>();
const MIN_POOL_BYTES: usize = 16 * 1024;
const MAX_BLOCKS: usize = 32;
const MAX_POOL_BYTES: usize = 128 * 1024 * 1024;

#[repr(C, align(16))]
struct Header {
    cap: usize,
    magic: usize,
}

struct TlsPool {
    blocks: Vec<(*mut Header, usize)>,
    total_bytes: usize,
}

impl TlsPool {
    fn new() -> Self {
        Self {
            blocks: Vec::with_capacity(MAX_BLOCKS),
            total_bytes: 0,
        }
    }

    fn take(&mut self, req: usize) -> *mut c_void {
        let max_cap = req.saturating_mul(2).max(req.saturating_add(512 * 1024));
        let mut best_idx: Option<usize> = None;
        let mut best_cap = usize::MAX;
        for (i, &(_, cap)) in self.blocks.iter().enumerate() {
            if cap >= req && cap <= max_cap && cap < best_cap {
                best_cap = cap;
                best_idx = Some(i);
            }
        }
        if let Some(idx) = best_idx {
            let (hdr, cap) = self.blocks.remove(idx);
            self.total_bytes -= cap;
            return unsafe { hdr.add(1).cast::<c_void>() };
        }
        null_mut()
    }

    fn put(&mut self, hdr: *mut Header, cap: usize) -> bool {
        if cap > MAX_POOL_BYTES {
            return false;
        }
        while self.blocks.len() >= MAX_BLOCKS || self.total_bytes + cap > MAX_POOL_BYTES {
            let (old_hdr, old_cap) = self.blocks.remove(0);
            self.total_bytes -= old_cap;
            unsafe { free(old_hdr.cast::<c_void>()) };
        }
        self.blocks.push((hdr, cap));
        self.total_bytes += cap;
        true
    }
}

impl Drop for TlsPool {
    fn drop(&mut self) {
        for (hdr, _) in self.blocks.drain(..) {
            unsafe { free(hdr.cast::<c_void>()) };
        }
        self.total_bytes = 0;
    }
}

thread_local! {
    static POOL: RefCell<TlsPool> = RefCell::new(TlsPool::new());
}

unsafe extern "C" fn ss_malloc(size: usize) -> *mut c_void {
    let req = size.max(1);
    if req >= MIN_POOL_BYTES {
        let cached = POOL
            .try_with(|p| p.borrow_mut().take(req))
            .unwrap_or(null_mut());
        if !cached.is_null() {
            return cached;
        }
    }
    let Some(total) = req.checked_add(HEADER_BYTES) else {
        return null_mut();
    };
    let raw = unsafe { malloc(total) };
    if raw.is_null() {
        return null_mut();
    }
    let hdr = raw.cast::<Header>();
    unsafe {
        (*hdr).cap = req;
        (*hdr).magic = MAGIC;
        hdr.add(1).cast::<c_void>()
    }
}

unsafe extern "C" fn ss_calloc(nmemb: usize, size: usize) -> *mut c_void {
    let Some(total) = nmemb.checked_mul(size) else {
        return null_mut();
    };
    let ptr = unsafe { ss_malloc(total) };
    if !ptr.is_null() && total > 0 {
        unsafe { write_bytes(ptr.cast::<u8>(), 0, total) };
    }
    ptr
}

unsafe extern "C" fn ss_free(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    let hdr = unsafe { ptr.cast::<Header>().sub(1) };
    let cap = unsafe {
        debug_assert_eq!((*hdr).magic, MAGIC);
        (*hdr).cap
    };
    if cap >= MIN_POOL_BYTES {
        let stored = POOL
            .try_with(|p| p.borrow_mut().put(hdr, cap))
            .unwrap_or(false);
        if stored {
            return;
        }
    }
    unsafe { free(hdr.cast::<c_void>()) };
}

unsafe extern "C" fn ss_realloc(ptr: *mut c_void, new_size: usize) -> *mut c_void {
    if ptr.is_null() {
        return unsafe { ss_malloc(new_size) };
    }
    if new_size == 0 {
        unsafe { ss_free(ptr) };
        return null_mut();
    }
    let hdr = unsafe { ptr.cast::<Header>().sub(1) };
    let old_cap = unsafe {
        debug_assert_eq!((*hdr).magic, MAGIC);
        (*hdr).cap
    };
    if new_size <= old_cap {
        return ptr;
    }
    let new_ptr = unsafe { ss_malloc(new_size) };
    if new_ptr.is_null() {
        return null_mut();
    }
    unsafe {
        copy_nonoverlapping(ptr.cast::<u8>(), new_ptr.cast::<u8>(), old_cap);
        ss_free(ptr);
    }
    new_ptr
}

static INSTALL_ONCE: Once = Once::new();

/// Install the thread-local large-block recycler for all `SuiteSparse`
/// allocations.
///
/// Call this once at program startup before constructing any `SuiteSparse`
/// objects so that every allocation and deallocation uses the same allocator
/// hooks. Subsequent calls are no-ops.
pub fn install_tls_pool() {
    INSTALL_ONCE.call_once(|| unsafe {
        SuiteSparse_config_malloc_func_set(Some(ss_malloc));
        SuiteSparse_config_calloc_func_set(Some(ss_calloc));
        SuiteSparse_config_realloc_func_set(Some(ss_realloc));
        SuiteSparse_config_free_func_set(Some(ss_free));
    });
}

#[cfg(test)]
mod tests {
    use super::{MAX_POOL_BYTES, MIN_POOL_BYTES};
    use super::{ss_calloc, ss_free, ss_malloc, ss_realloc};

    #[test]
    fn recycles_large_blocks_and_zeroes_calloc() {
        let size = MIN_POOL_BYTES * 2;
        unsafe {
            let p1 = ss_malloc(size);
            assert!(!p1.is_null());
            std::slice::from_raw_parts_mut(p1.cast::<u8>(), size).fill(0xAB);
            ss_free(p1);

            let p2 = ss_calloc(1, size);
            assert_eq!(p2, p1);
            let bytes = std::slice::from_raw_parts(p2.cast::<u8>(), size);
            assert!(bytes.iter().all(|&b| b == 0));

            let grown = ss_realloc(p2, size * 4);
            assert!(!grown.is_null());
            let shrunk = ss_realloc(grown, size);
            assert_eq!(shrunk, grown);
            ss_free(shrunk);
        }
    }

    #[test]
    fn evicts_oldest_block_to_retain_new_larger_block() {
        let old_size = MAX_POOL_BYTES / 2;
        let new_size = MAX_POOL_BYTES - old_size + MIN_POOL_BYTES;
        unsafe {
            let p_old = ss_malloc(old_size);
            let p_new = ss_malloc(new_size);
            assert!(!p_old.is_null() && !p_new.is_null());
            ss_free(p_old);
            ss_free(p_new);

            let reused = ss_malloc(new_size);
            assert_eq!(reused, p_new);
            ss_free(reused);
        }
    }
}
