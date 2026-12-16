//! Lock-free double-precision Fortran BLAS routines for `UMFPACK` (`umfpack_di_*`).
//!
//! Implements the six 32-bit-index real double-precision BLAS symbols that
//! `UMFPACK` calls (`dgemm_`, `dtrsm_`, `dger_`, `dgemv_`, `dtrsv_`, `dscal_`).
//! `dgemm_` delegates to `matrixmultiply::dgemm` (runtime-dispatched SIMD with
//! per-thread stack packing buffers and no global locks), avoiding the lock and
//! `mmap` contention of multithreaded system BLAS libraries under thread pools
//! such as Rayon. Not sufficient for complex (`umfpack_zi_*`), 64-bit-index, or
//! LAPACK-dependent `SuiteSparse` packages (`CHOLMOD`, `SPQR`, `ParU`).

#![cfg_attr(all(feature = "blas", not(test)), allow(dead_code))]
#![allow(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::ffi::c_char;

#[inline]
fn is_no_trans(c: c_char) -> bool {
    matches!(c as u8, b'N' | b'n')
}

#[inline]
fn is_left(c: c_char) -> bool {
    matches!(c as u8, b'L' | b'l')
}

#[inline]
fn is_lower(c: c_char) -> bool {
    matches!(c as u8, b'L' | b'l')
}

#[inline]
fn is_unit(c: c_char) -> bool {
    matches!(c as u8, b'U' | b'u')
}

#[inline]
fn vec_index(i: usize, inc: i32, len: usize) -> isize {
    if inc >= 0 {
        i as isize * inc as isize
    } else {
        (len as isize - 1 - i as isize) * (-inc as isize)
    }
}

unsafe fn dgemm_impl(
    transa: *const c_char,
    transb: *const c_char,
    m: *const i32,
    n: *const i32,
    k: *const i32,
    alpha: *const f64,
    a: *const f64,
    lda: *const i32,
    b: *const f64,
    ldb: *const i32,
    beta: *const f64,
    c: *mut f64,
    ldc: *const i32,
) {
    let m = unsafe { *m };
    let n = unsafe { *n };
    let k = unsafe { *k };
    if m <= 0 || n <= 0 {
        return;
    }
    let m = m as usize;
    let n = n as usize;
    let alpha = unsafe { *alpha };
    let beta = unsafe { *beta };
    let ldc = unsafe { *ldc } as isize;

    if k <= 0 || alpha == 0.0 {
        for j in 0..n {
            let col = unsafe { c.offset(j as isize * ldc) };
            if beta == 0.0 {
                for i in 0..m {
                    unsafe { *col.add(i) = 0.0 };
                }
            } else if (beta - 1.0).abs() > 0.0 {
                for i in 0..m {
                    unsafe { *col.add(i) *= beta };
                }
            }
        }
        return;
    }

    let k = k as usize;
    let lda = unsafe { *lda } as isize;
    let ldb = unsafe { *ldb } as isize;
    let (rsa, csa) = if is_no_trans(unsafe { *transa }) {
        (1, lda)
    } else {
        (lda, 1)
    };
    let (rsb, csb) = if is_no_trans(unsafe { *transb }) {
        (1, ldb)
    } else {
        (ldb, 1)
    };

    unsafe {
        matrixmultiply::dgemm(m, k, n, alpha, a, rsa, csa, b, rsb, csb, beta, c, 1, ldc);
    }
}

unsafe fn dtrsm_impl(
    side: *const c_char,
    uplo: *const c_char,
    transa: *const c_char,
    diag: *const c_char,
    m: *const i32,
    n: *const i32,
    alpha: *const f64,
    a: *const f64,
    lda: *const i32,
    b: *mut f64,
    ldb: *const i32,
) {
    let m = unsafe { *m };
    let n = unsafe { *n };
    if m <= 0 || n <= 0 {
        return;
    }
    let m = m as usize;
    let n = n as usize;
    let alpha = unsafe { *alpha };
    let lda = unsafe { *lda } as usize;
    let ldb = unsafe { *ldb } as usize;

    if alpha == 0.0 {
        for j in 0..n {
            for i in 0..m {
                unsafe { *b.add(i + j * ldb) = 0.0 };
            }
        }
        return;
    }

    let left = is_left(unsafe { *side });
    let lower = is_lower(unsafe { *uplo });
    let no_trans = is_no_trans(unsafe { *transa });
    let unit = is_unit(unsafe { *diag });

    if left {
        for j in 0..n {
            let b_j = unsafe { b.add(j * ldb) };
            if (alpha - 1.0).abs() > 0.0 {
                for i in 0..m {
                    unsafe { *b_j.add(i) *= alpha };
                }
            }
            if no_trans {
                if lower {
                    for k in 0..m {
                        let x_k = unsafe { *b_j.add(k) };
                        if x_k != 0.0 {
                            let x_k = if unit {
                                x_k
                            } else {
                                let v = x_k / unsafe { *a.add(k + k * lda) };
                                unsafe { *b_j.add(k) = v };
                                v
                            };
                            for i in (k + 1)..m {
                                unsafe { *b_j.add(i) -= x_k * *a.add(i + k * lda) };
                            }
                        }
                    }
                } else {
                    for k in (0..m).rev() {
                        let x_k = unsafe { *b_j.add(k) };
                        if x_k != 0.0 {
                            let x_k = if unit {
                                x_k
                            } else {
                                let v = x_k / unsafe { *a.add(k + k * lda) };
                                unsafe { *b_j.add(k) = v };
                                v
                            };
                            for i in 0..k {
                                unsafe { *b_j.add(i) -= x_k * *a.add(i + k * lda) };
                            }
                        }
                    }
                }
            } else if lower {
                for i in (0..m).rev() {
                    let mut sum = unsafe { *b_j.add(i) };
                    for k in (i + 1)..m {
                        sum -= unsafe { *a.add(k + i * lda) * *b_j.add(k) };
                    }
                    if !unit {
                        sum /= unsafe { *a.add(i + i * lda) };
                    }
                    unsafe { *b_j.add(i) = sum };
                }
            } else {
                for i in 0..m {
                    let mut sum = unsafe { *b_j.add(i) };
                    for k in 0..i {
                        sum -= unsafe { *a.add(k + i * lda) * *b_j.add(k) };
                    }
                    if !unit {
                        sum /= unsafe { *a.add(i + i * lda) };
                    }
                    unsafe { *b_j.add(i) = sum };
                }
            }
        }
    } else {
        if (alpha - 1.0).abs() > 0.0 {
            for j in 0..n {
                let col = unsafe { b.add(j * ldb) };
                for i in 0..m {
                    unsafe { *col.add(i) *= alpha };
                }
            }
        }
        if no_trans {
            if lower {
                for j in (0..n).rev() {
                    let b_j = unsafe { b.add(j * ldb) };
                    for k in (j + 1)..n {
                        let a_kj = unsafe { *a.add(k + j * lda) };
                        if a_kj != 0.0 {
                            let b_k = unsafe { b.add(k * ldb) };
                            for i in 0..m {
                                unsafe { *b_j.add(i) -= a_kj * *b_k.add(i) };
                            }
                        }
                    }
                    if !unit {
                        let inv = 1.0 / unsafe { *a.add(j + j * lda) };
                        for i in 0..m {
                            unsafe { *b_j.add(i) *= inv };
                        }
                    }
                }
            } else {
                for j in 0..n {
                    let b_j = unsafe { b.add(j * ldb) };
                    for k in 0..j {
                        let a_kj = unsafe { *a.add(k + j * lda) };
                        if a_kj != 0.0 {
                            let b_k = unsafe { b.add(k * ldb) };
                            for i in 0..m {
                                unsafe { *b_j.add(i) -= a_kj * *b_k.add(i) };
                            }
                        }
                    }
                    if !unit {
                        let inv = 1.0 / unsafe { *a.add(j + j * lda) };
                        for i in 0..m {
                            unsafe { *b_j.add(i) *= inv };
                        }
                    }
                }
            }
        } else if lower {
            for k in 0..n {
                let b_k = unsafe { b.add(k * ldb) };
                if !unit {
                    let inv = 1.0 / unsafe { *a.add(k + k * lda) };
                    for i in 0..m {
                        unsafe { *b_k.add(i) *= inv };
                    }
                }
                for j in (k + 1)..n {
                    let a_jk = unsafe { *a.add(j + k * lda) };
                    if a_jk != 0.0 {
                        let b_j = unsafe { b.add(j * ldb) };
                        for i in 0..m {
                            unsafe { *b_j.add(i) -= a_jk * *b_k.add(i) };
                        }
                    }
                }
            }
        } else {
            for k in (0..n).rev() {
                let b_k = unsafe { b.add(k * ldb) };
                if !unit {
                    let inv = 1.0 / unsafe { *a.add(k + k * lda) };
                    for i in 0..m {
                        unsafe { *b_k.add(i) *= inv };
                    }
                }
                for j in 0..k {
                    let a_jk = unsafe { *a.add(j + k * lda) };
                    if a_jk != 0.0 {
                        let b_j = unsafe { b.add(j * ldb) };
                        for i in 0..m {
                            unsafe { *b_j.add(i) -= a_jk * *b_k.add(i) };
                        }
                    }
                }
            }
        }
    }
}

unsafe fn dger_impl(
    m: *const i32,
    n: *const i32,
    alpha: *const f64,
    x: *const f64,
    incx: *const i32,
    y: *const f64,
    incy: *const i32,
    a: *mut f64,
    lda: *const i32,
) {
    let m = unsafe { *m };
    let n = unsafe { *n };
    let alpha = unsafe { *alpha };
    if m <= 0 || n <= 0 || alpha == 0.0 {
        return;
    }
    let m = m as usize;
    let n = n as usize;
    let incx = unsafe { *incx };
    let incy = unsafe { *incy };
    let lda = unsafe { *lda } as usize;

    if incx == 1 && incy == 1 {
        for j in 0..n {
            let yj = unsafe { *y.add(j) };
            if yj != 0.0 {
                let s = alpha * yj;
                let col = unsafe { a.add(j * lda) };
                for i in 0..m {
                    unsafe { *col.add(i) += s * *x.add(i) };
                }
            }
        }
    } else {
        for j in 0..n {
            let yj = unsafe { *y.offset(vec_index(j, incy, n)) };
            if yj != 0.0 {
                let s = alpha * yj;
                let col = unsafe { a.add(j * lda) };
                for i in 0..m {
                    unsafe { *col.add(i) += s * *x.offset(vec_index(i, incx, m)) };
                }
            }
        }
    }
}

unsafe fn dgemv_impl(
    trans: *const c_char,
    m: *const i32,
    n: *const i32,
    alpha: *const f64,
    a: *const f64,
    lda: *const i32,
    x: *const f64,
    incx: *const i32,
    beta: *const f64,
    y: *mut f64,
    incy: *const i32,
) {
    let m = unsafe { *m };
    let n = unsafe { *n };
    if m <= 0 || n <= 0 {
        return;
    }
    let m = m as usize;
    let n = n as usize;
    let alpha = unsafe { *alpha };
    let beta = unsafe { *beta };
    let lda = unsafe { *lda } as usize;
    let incx = unsafe { *incx };
    let incy = unsafe { *incy };
    let no_trans = is_no_trans(unsafe { *trans });

    let len_y = if no_trans { m } else { n };
    if beta == 0.0 {
        for i in 0..len_y {
            unsafe { *y.offset(vec_index(i, incy, len_y)) = 0.0 };
        }
    } else if (beta - 1.0).abs() > 0.0 {
        for i in 0..len_y {
            unsafe { *y.offset(vec_index(i, incy, len_y)) *= beta };
        }
    }
    if alpha == 0.0 {
        return;
    }

    if no_trans {
        if incx == 1 && incy == 1 {
            for j in 0..n {
                let xj = unsafe { *x.add(j) };
                if xj != 0.0 {
                    let s = alpha * xj;
                    let col = unsafe { a.add(j * lda) };
                    for i in 0..m {
                        unsafe { *y.add(i) += s * *col.add(i) };
                    }
                }
            }
        } else {
            for j in 0..n {
                let xj = unsafe { *x.offset(vec_index(j, incx, n)) };
                if xj != 0.0 {
                    let s = alpha * xj;
                    let col = unsafe { a.add(j * lda) };
                    for i in 0..m {
                        unsafe { *y.offset(vec_index(i, incy, m)) += s * *col.add(i) };
                    }
                }
            }
        }
    } else if incx == 1 && incy == 1 {
        for j in 0..n {
            let col = unsafe { a.add(j * lda) };
            let mut sum = 0.0;
            for i in 0..m {
                sum += unsafe { *col.add(i) * *x.add(i) };
            }
            unsafe { *y.add(j) += alpha * sum };
        }
    } else {
        for j in 0..n {
            let col = unsafe { a.add(j * lda) };
            let mut sum = 0.0;
            for i in 0..m {
                sum += unsafe { *col.add(i) * *x.offset(vec_index(i, incx, m)) };
            }
            unsafe { *y.offset(vec_index(j, incy, n)) += alpha * sum };
        }
    }
}

unsafe fn dtrsv_impl(
    uplo: *const c_char,
    trans: *const c_char,
    diag: *const c_char,
    n: *const i32,
    a: *const f64,
    lda: *const i32,
    x: *mut f64,
    incx: *const i32,
) {
    let n = unsafe { *n };
    if n <= 0 {
        return;
    }
    let n = n as usize;
    let lda = unsafe { *lda } as usize;
    let incx = unsafe { *incx };
    let lower = is_lower(unsafe { *uplo });
    let no_trans = is_no_trans(unsafe { *trans });
    let unit = is_unit(unsafe { *diag });

    if no_trans {
        if lower {
            for j in 0..n {
                let xj_ptr = unsafe { x.offset(vec_index(j, incx, n)) };
                let xj = unsafe { *xj_ptr };
                if xj != 0.0 {
                    let xj = if unit {
                        xj
                    } else {
                        let v = xj / unsafe { *a.add(j + j * lda) };
                        unsafe { *xj_ptr = v };
                        v
                    };
                    let col = unsafe { a.add(j * lda) };
                    if incx == 1 {
                        for i in (j + 1)..n {
                            unsafe { *x.add(i) -= xj * *col.add(i) };
                        }
                    } else {
                        for i in (j + 1)..n {
                            unsafe { *x.offset(vec_index(i, incx, n)) -= xj * *col.add(i) };
                        }
                    }
                }
            }
        } else {
            for j in (0..n).rev() {
                let xj_ptr = unsafe { x.offset(vec_index(j, incx, n)) };
                let xj = unsafe { *xj_ptr };
                if xj != 0.0 {
                    let xj = if unit {
                        xj
                    } else {
                        let v = xj / unsafe { *a.add(j + j * lda) };
                        unsafe { *xj_ptr = v };
                        v
                    };
                    let col = unsafe { a.add(j * lda) };
                    for i in 0..j {
                        unsafe { *x.offset(vec_index(i, incx, n)) -= xj * *col.add(i) };
                    }
                }
            }
        }
    } else if lower {
        for j in (0..n).rev() {
            let xj_ptr = unsafe { x.offset(vec_index(j, incx, n)) };
            let mut sum = unsafe { *xj_ptr };
            let col = unsafe { a.add(j * lda) };
            for i in (j + 1)..n {
                sum -= unsafe { *col.add(i) * *x.offset(vec_index(i, incx, n)) };
            }
            if !unit {
                sum /= unsafe { *a.add(j + j * lda) };
            }
            unsafe { *xj_ptr = sum };
        }
    } else {
        for j in 0..n {
            let xj_ptr = unsafe { x.offset(vec_index(j, incx, n)) };
            let mut sum = unsafe { *xj_ptr };
            let col = unsafe { a.add(j * lda) };
            for i in 0..j {
                sum -= unsafe { *col.add(i) * *x.offset(vec_index(i, incx, n)) };
            }
            if !unit {
                sum /= unsafe { *a.add(j + j * lda) };
            }
            unsafe { *xj_ptr = sum };
        }
    }
}

unsafe fn dscal_impl(n: *const i32, alpha: *const f64, x: *mut f64, incx: *const i32) {
    let n = unsafe { *n };
    let incx = unsafe { *incx };
    if n <= 0 || incx <= 0 {
        return;
    }
    let n = n as usize;
    let alpha = unsafe { *alpha };
    if incx == 1 {
        for i in 0..n {
            unsafe { *x.add(i) *= alpha };
        }
    } else {
        let step = incx as usize;
        for i in 0..n {
            unsafe { *x.add(i * step) *= alpha };
        }
    }
}

#[cfg(not(feature = "blas"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dgemm_(
    transa: *const c_char,
    transb: *const c_char,
    m: *const i32,
    n: *const i32,
    k: *const i32,
    alpha: *const f64,
    a: *const f64,
    lda: *const i32,
    b: *const f64,
    ldb: *const i32,
    beta: *const f64,
    c: *mut f64,
    ldc: *const i32,
) {
    unsafe { dgemm_impl(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) };
}

#[cfg(not(feature = "blas"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dtrsm_(
    side: *const c_char,
    uplo: *const c_char,
    transa: *const c_char,
    diag: *const c_char,
    m: *const i32,
    n: *const i32,
    alpha: *const f64,
    a: *const f64,
    lda: *const i32,
    b: *mut f64,
    ldb: *const i32,
) {
    unsafe { dtrsm_impl(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb) };
}

#[cfg(not(feature = "blas"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dger_(
    m: *const i32,
    n: *const i32,
    alpha: *const f64,
    x: *const f64,
    incx: *const i32,
    y: *const f64,
    incy: *const i32,
    a: *mut f64,
    lda: *const i32,
) {
    unsafe { dger_impl(m, n, alpha, x, incx, y, incy, a, lda) };
}

#[cfg(not(feature = "blas"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dgemv_(
    trans: *const c_char,
    m: *const i32,
    n: *const i32,
    alpha: *const f64,
    a: *const f64,
    lda: *const i32,
    x: *const f64,
    incx: *const i32,
    beta: *const f64,
    y: *mut f64,
    incy: *const i32,
) {
    unsafe { dgemv_impl(trans, m, n, alpha, a, lda, x, incx, beta, y, incy) };
}

#[cfg(not(feature = "blas"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dtrsv_(
    uplo: *const c_char,
    trans: *const c_char,
    diag: *const c_char,
    n: *const i32,
    a: *const f64,
    lda: *const i32,
    x: *mut f64,
    incx: *const i32,
) {
    unsafe { dtrsv_impl(uplo, trans, diag, n, a, lda, x, incx) };
}

#[cfg(not(feature = "blas"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dscal_(n: *const i32, alpha: *const f64, x: *mut f64, incx: *const i32) {
    unsafe { dscal_impl(n, alpha, x, incx) };
}

#[cfg(not(feature = "blas"))]
#[repr(transparent)]
struct Symbol(*const ());

#[cfg(not(feature = "blas"))]
unsafe impl Sync for Symbol {}

#[cfg(not(feature = "blas"))]
#[used]
static KEEP_BLAS_SYMBOLS: [Symbol; 6] = [
    Symbol(dgemm_ as *const ()),
    Symbol(dtrsm_ as *const ()),
    Symbol(dger_ as *const ()),
    Symbol(dgemv_ as *const ()),
    Symbol(dtrsv_ as *const ()),
    Symbol(dscal_ as *const ()),
];

/// Keeps the Rust BLAS object file linked into downstream binaries under LTO.
#[cfg(all(feature = "umfpack", not(feature = "blas")))]
#[inline]
pub(crate) fn ensure_linked() {
    std::hint::black_box(&KEEP_BLAS_SYMBOLS);
}

#[cfg(test)]
mod tests {
    use std::ffi::c_char;

    use super::{dgemm_impl, dgemv_impl, dger_impl, dscal_impl, dtrsm_impl, dtrsv_impl};

    fn pseudo(len: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
                u * 2.0 - 1.0
            })
            .collect()
    }

    fn max_rel_err(a: &[f64], b: &[f64]) -> f64 {
        let scale = a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs() / scale)
            .fold(0.0_f64, f64::max)
    }

    fn tri_entry(a: &[f64], lda: usize, row: usize, col: usize, lower: bool, unit: bool) -> f64 {
        if row == col {
            if unit { 1.0 } else { a[row + col * lda] }
        } else if (lower && row > col) || (!lower && row < col) {
            a[row + col * lda]
        } else {
            0.0
        }
    }

    #[test]
    fn dgemm_matches_direct_product() {
        for &ta in b"NT" {
            for &tb in b"NT" {
                let (m, n, k) = (17i32, 13i32, 11i32);
                let lda = if ta == b'N' { m + 2 } else { k + 2 };
                let ldb = if tb == b'N' { k + 3 } else { n + 3 };
                let ldc = m + 4;
                let a = pseudo((lda * if ta == b'N' { k } else { m }) as usize, 1);
                let b = pseudo((ldb * if tb == b'N' { n } else { k }) as usize, 2);
                let c0 = pseudo((ldc * n) as usize, 3);
                let ta_c = ta as c_char;
                let tb_c = tb as c_char;
                for &(alpha, beta) in &[(-1.0, 1.0), (1.3, 0.0), (0.5, -0.7)] {
                    let mut c_got = c0.clone();
                    let mut c_ref = c0.clone();
                    unsafe {
                        dgemm_impl(
                            &raw const ta_c,
                            &raw const tb_c,
                            &raw const m,
                            &raw const n,
                            &raw const k,
                            &raw const alpha,
                            a.as_ptr(),
                            &raw const lda,
                            b.as_ptr(),
                            &raw const ldb,
                            &raw const beta,
                            c_got.as_mut_ptr(),
                            &raw const ldc,
                        );
                    }
                    for j in 0..n as usize {
                        for i in 0..m as usize {
                            let mut sum = 0.0;
                            for p in 0..k as usize {
                                let a_ip = if ta == b'N' {
                                    a[i + p * lda as usize]
                                } else {
                                    a[p + i * lda as usize]
                                };
                                let b_pj = if tb == b'N' {
                                    b[p + j * ldb as usize]
                                } else {
                                    b[j + p * ldb as usize]
                                };
                                sum += a_ip * b_pj;
                            }
                            let idx = i + j * ldc as usize;
                            c_ref[idx] = if beta == 0.0 {
                                alpha * sum
                            } else {
                                alpha * sum + beta * c_ref[idx]
                            };
                        }
                    }
                    assert!(max_rel_err(&c_ref, &c_got) < 1e-13);
                }
            }
        }
    }

    #[test]
    fn dtrsm_inverts_triangular_product_all_16_modes() {
        for &side in b"LR" {
            for &uplo in b"LU" {
                for &trans in b"NT" {
                    for &diag in b"NU" {
                        let (m, n) = (13i32, 11i32);
                        let dim = if side == b'L' { m } else { n };
                        let lda = dim + 3;
                        let ldb = m + 2;
                        let mut a = pseudo((lda * dim) as usize, 11);
                        for i in 0..dim as usize {
                            a[i + i * lda as usize] = 4.0 + i as f64 * 0.1;
                        }
                        let b0 = pseudo((ldb * n) as usize, 12);
                        let alpha = -0.75;
                        let mut x = b0.clone();
                        let side_c = side as c_char;
                        let uplo_c = uplo as c_char;
                        let trans_c = trans as c_char;
                        let diag_c = diag as c_char;
                        unsafe {
                            dtrsm_impl(
                                &raw const side_c,
                                &raw const uplo_c,
                                &raw const trans_c,
                                &raw const diag_c,
                                &raw const m,
                                &raw const n,
                                &raw const alpha,
                                a.as_ptr(),
                                &raw const lda,
                                x.as_mut_ptr(),
                                &raw const ldb,
                            );
                        }
                        let lower = uplo == b'L';
                        let unit = diag == b'U';
                        let mut residual = 0.0_f64;
                        for j in 0..n as usize {
                            for i in 0..m as usize {
                                let mut prod = 0.0;
                                if side == b'L' {
                                    for p in 0..m as usize {
                                        let a_ip = if trans == b'N' {
                                            tri_entry(&a, lda as usize, i, p, lower, unit)
                                        } else {
                                            tri_entry(&a, lda as usize, p, i, lower, unit)
                                        };
                                        prod += a_ip * x[p + j * ldb as usize];
                                    }
                                } else {
                                    for p in 0..n as usize {
                                        let a_pj = if trans == b'N' {
                                            tri_entry(&a, lda as usize, p, j, lower, unit)
                                        } else {
                                            tri_entry(&a, lda as usize, j, p, lower, unit)
                                        };
                                        prod += x[i + p * ldb as usize] * a_pj;
                                    }
                                }
                                residual =
                                    residual.max((prod - alpha * b0[i + j * ldb as usize]).abs());
                            }
                        }
                        assert!(residual < 1e-12, "dtrsm residual={residual}");
                    }
                }
            }
        }
    }

    #[test]
    fn dger_dgemv_dtrsv_dscal_match_reference() {
        let (m, n) = (11i32, 9i32);
        let lda = m + 2;
        let a0 = pseudo((lda * n) as usize, 21);
        let x = pseudo((m.max(n) * 2) as usize, 22);
        let y0 = pseudo((m.max(n) * 2) as usize, 23);

        // dger
        let mut a_got = a0.clone();
        let mut a_ref = a0.clone();
        let (alpha, one) = (-1.25, 1i32);
        unsafe {
            dger_impl(
                &raw const m,
                &raw const n,
                &raw const alpha,
                x.as_ptr(),
                &raw const one,
                y0.as_ptr(),
                &raw const one,
                a_got.as_mut_ptr(),
                &raw const lda,
            );
        }
        for j in 0..n as usize {
            for i in 0..m as usize {
                a_ref[i + j * lda as usize] += alpha * x[i] * y0[j];
            }
        }
        assert!(max_rel_err(&a_ref, &a_got) < 1e-13);

        // dgemv
        for &tr in b"NT" {
            let mut y_got = y0.clone();
            let mut y_ref = y0.clone();
            let beta = 0.7;
            let tr_c = tr as c_char;
            unsafe {
                dgemv_impl(
                    &raw const tr_c,
                    &raw const m,
                    &raw const n,
                    &raw const alpha,
                    a0.as_ptr(),
                    &raw const lda,
                    x.as_ptr(),
                    &raw const one,
                    &raw const beta,
                    y_got.as_mut_ptr(),
                    &raw const one,
                );
            }
            let len_y = if tr == b'N' { m as usize } else { n as usize };
            let len_x = if tr == b'N' { n as usize } else { m as usize };
            for (i, y_slot) in y_ref.iter_mut().enumerate().take(len_y) {
                let mut sum = 0.0;
                for (j, &xj) in x.iter().enumerate().take(len_x) {
                    let a_ij = if tr == b'N' {
                        a0[i + j * lda as usize]
                    } else {
                        a0[j + i * lda as usize]
                    };
                    sum += a_ij * xj;
                }
                *y_slot = alpha * sum + beta * *y_slot;
            }
            assert!(max_rel_err(&y_ref[..len_y], &y_got[..len_y]) < 1e-13);
        }

        // dtrsv
        let dim = 11i32;
        let lda_t = dim + 2;
        let mut a_t = pseudo((lda_t * dim) as usize, 31);
        for i in 0..dim as usize {
            a_t[i + i * lda_t as usize] = 5.0 + i as f64 * 0.2;
        }
        for &uplo in b"LU" {
            for &tr in b"NT" {
                for &diag in b"NU" {
                    let mut sol = x[..dim as usize].to_vec();
                    let uplo_c = uplo as c_char;
                    let tr_c = tr as c_char;
                    let diag_c = diag as c_char;
                    unsafe {
                        dtrsv_impl(
                            &raw const uplo_c,
                            &raw const tr_c,
                            &raw const diag_c,
                            &raw const dim,
                            a_t.as_ptr(),
                            &raw const lda_t,
                            sol.as_mut_ptr(),
                            &raw const one,
                        );
                    }
                    let lower = uplo == b'L';
                    let unit = diag == b'U';
                    let mut residual = 0.0_f64;
                    for (i, &xi) in x.iter().enumerate().take(dim as usize) {
                        let mut sum = 0.0;
                        for (j, &sol_j) in sol.iter().enumerate().take(dim as usize) {
                            let a_ij = if tr == b'N' {
                                tri_entry(&a_t, lda_t as usize, i, j, lower, unit)
                            } else {
                                tri_entry(&a_t, lda_t as usize, j, i, lower, unit)
                            };
                            sum += a_ij * sol_j;
                        }
                        residual = residual.max((sum - xi).abs());
                    }
                    assert!(residual < 1e-12);
                }
            }
        }

        // dscal
        let mut s_got = x[..dim as usize].to_vec();
        let s_ref: Vec<f64> = s_got.iter().map(|v| v * -0.37).collect();
        let sc = -0.37;
        unsafe {
            dscal_impl(
                &raw const dim,
                &raw const sc,
                s_got.as_mut_ptr(),
                &raw const one,
            );
        }
        assert!(max_rel_err(&s_ref, &s_got) < 1e-14);
    }
}
