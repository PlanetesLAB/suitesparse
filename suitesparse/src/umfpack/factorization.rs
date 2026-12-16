use std::ffi::c_void;

use suitesparse_sys::{UMFPACK_A, UMFPACK_OK};
use suitesparse_sys::{
    umfpack_di_free_numeric, umfpack_di_free_symbolic, umfpack_di_numeric, umfpack_di_symbolic,
    umfpack_di_wsolve,
};

use super::{UmfpackControl, UmfpackInfo};
use crate::sparse::SparseError;
use crate::sparse::{CscMatrix, SparseTriplet};

/// Owns a UMFPACK symbolic analysis, its numeric factorization, the matrix
/// used to build them, and preallocated `wsolve` workspace buffers.
///
/// Keeping the matrix and symbolic analysis here allows repeated
/// [`refactor`](Self::refactor) calls on a fixed sparsity pattern without
/// re-running symbolic ordering, and keeps `umfpack_di_wsolve` allocation-free.
#[derive(Debug)]
pub struct UmfpackLU {
    symbolic: *mut c_void,
    numeric: *mut c_void,
    matrix: Option<CscMatrix>,
    wi: Vec<i32>,
    w: Vec<f64>,
}

impl Default for UmfpackLU {
    fn default() -> Self {
        Self::new()
    }
}

impl UmfpackLU {
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        #[cfg(all(feature = "rust-blas", not(feature = "blas")))]
        crate::blas::ensure_linked();
        Self {
            symbolic: std::ptr::null_mut(),
            numeric: std::ptr::null_mut(),
            matrix: None,
            wi: Vec::new(),
            w: Vec::new(),
        }
    }

    /// Assemble and factorize triplets, reusing CSC and workspace storage
    /// across calls.
    ///
    /// # Errors
    /// Returns the UMFPACK status from symbolic or numeric factorization.
    ///
    /// # Panics
    /// Panics if the CSC matrix is missing right after its allocation, which
    /// cannot happen.
    pub fn factorize(
        &mut self,
        n: usize,
        triplet: &SparseTriplet,
        control: &UmfpackControl,
        info: &mut UmfpackInfo,
    ) -> Result<(), UmfpackError> {
        self.clear();
        if self
            .matrix
            .as_ref()
            .is_none_or(|matrix| matrix.dimension() != n)
        {
            self.matrix = Some(CscMatrix::new(n, triplet.len())?);
        }
        let matrix = self.matrix.as_mut().expect("matrix was just initialized");
        matrix.assemble(triplet)?;
        let n_i32 = i32::try_from(n).map_err(|_| UmfpackError::DimensionOutOfRange)?;
        let (ap, ai, ax) = matrix.raw_parts();

        let symbolic_status = unsafe {
            umfpack_di_symbolic(
                n_i32,
                n_i32,
                ap,
                ai,
                ax,
                &raw mut self.symbolic,
                control.as_ptr(),
                info.as_mut_ptr(),
            )
        };
        if symbolic_status != UMFPACK_OK as i32 || self.symbolic.is_null() {
            self.clear();
            return Err(UmfpackError::UmfpackStatus {
                operation: "symbolic factorization",
                code: symbolic_status,
            });
        }

        let numeric_status = unsafe {
            umfpack_di_numeric(
                ap,
                ai,
                ax,
                self.symbolic,
                &raw mut self.numeric,
                control.as_ptr(),
                info.as_mut_ptr(),
            )
        };
        if numeric_status != UMFPACK_OK as i32 || self.numeric.is_null() {
            self.clear();
            return Err(UmfpackError::UmfpackStatus {
                operation: "numeric factorization",
                code: numeric_status,
            });
        }

        self.wi.resize(n, 0);
        self.w.resize(5 * n, 0.0);
        Ok(())
    }

    /// The analyzed matrix, if a symbolic factorization is active.
    #[must_use]
    pub fn matrix(&self) -> Option<&CscMatrix> {
        if self.symbolic.is_null() {
            None
        } else {
            self.matrix.as_ref()
        }
    }

    /// Values of the analyzed matrix in CSC order, to be updated before
    /// [`refactor`](Self::refactor). The sparsity pattern cannot change.
    pub fn values_mut(&mut self) -> Option<&mut [f64]> {
        if self.symbolic.is_null() {
            None
        } else {
            self.matrix.as_mut().map(CscMatrix::values_mut)
        }
    }

    /// Re-run numeric factorization reusing the existing symbolic analysis and
    /// CSC matrix storage. A failure releases only the numeric factorization so
    /// subsequent calls can still reuse the symbolic analysis.
    ///
    /// # Errors
    /// Returns an error if no symbolic analysis exists or UMFPACK reports a
    /// numeric factorization failure.
    pub fn refactor(
        &mut self,
        control: &UmfpackControl,
        info: &mut UmfpackInfo,
    ) -> Result<(), UmfpackError> {
        if self.symbolic.is_null() {
            return Err(UmfpackError::NotFactorized);
        }
        let matrix = self.matrix.as_ref().ok_or(UmfpackError::NotFactorized)?;
        if !self.numeric.is_null() {
            unsafe { umfpack_di_free_numeric(&raw mut self.numeric) };
        }
        let (ap, ai, ax) = matrix.raw_parts();
        let status = unsafe {
            umfpack_di_numeric(
                ap,
                ai,
                ax,
                self.symbolic,
                &raw mut self.numeric,
                control.as_ptr(),
                info.as_mut_ptr(),
            )
        };
        if status == UMFPACK_OK as i32 && !self.numeric.is_null() {
            Ok(())
        } else {
            if !self.numeric.is_null() {
                unsafe { umfpack_di_free_numeric(&raw mut self.numeric) };
            }
            Err(UmfpackError::UmfpackStatus {
                operation: "numeric factorization",
                code: status,
            })
        }
    }

    /// Solve $A x = b$ into `solution` using the preallocated `wsolve`
    /// workspace; `rhs` is not modified.
    ///
    /// # Errors
    /// Returns an error if not factorized, vector lengths are wrong, or
    /// UMFPACK reports a solve failure.
    pub fn solve(
        &mut self,
        rhs: &[f64],
        solution: &mut [f64],
        control: &UmfpackControl,
        info: &mut UmfpackInfo,
    ) -> Result<(), UmfpackError> {
        if self.numeric.is_null() {
            return Err(UmfpackError::NotFactorized);
        }
        let matrix = self.matrix.as_ref().ok_or(UmfpackError::NotFactorized)?;
        let n = matrix.dimension();
        if rhs.len() != n {
            return Err(UmfpackError::InvalidVectorLength {
                vector: "rhs",
                expected: n,
                actual: rhs.len(),
            });
        }
        if solution.len() != n {
            return Err(UmfpackError::InvalidVectorLength {
                vector: "solution",
                expected: n,
                actual: solution.len(),
            });
        }
        let (ap, ai, ax) = matrix.raw_parts();
        let status = unsafe {
            umfpack_di_wsolve(
                UMFPACK_A as i32,
                ap,
                ai,
                ax,
                solution.as_mut_ptr(),
                rhs.as_ptr(),
                self.numeric,
                control.as_ptr(),
                info.as_mut_ptr(),
                self.wi.as_mut_ptr(),
                self.w.as_mut_ptr(),
            )
        };
        if status == UMFPACK_OK as i32 {
            Ok(())
        } else {
            Err(UmfpackError::UmfpackStatus {
                operation: "solve",
                code: status,
            })
        }
    }

    /// Release the symbolic and numeric factorizations while retaining CSC and
    /// solve workspace buffer capacities for reuse.
    pub fn clear(&mut self) {
        if !self.numeric.is_null() {
            unsafe { umfpack_di_free_numeric(&raw mut self.numeric) };
        }
        if !self.symbolic.is_null() {
            unsafe { umfpack_di_free_symbolic(&raw mut self.symbolic) };
        }
    }
}

impl Drop for UmfpackLU {
    fn drop(&mut self) {
        self.clear();
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UmfpackError {
    DimensionOutOfRange,
    Sparse(SparseError),
    NotFactorized,
    InvalidVectorLength {
        vector: &'static str,
        expected: usize,
        actual: usize,
    },
    UmfpackStatus {
        operation: &'static str,
        code: i32,
    },
}

impl std::fmt::Display for UmfpackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for UmfpackError {}

impl From<SparseError> for UmfpackError {
    fn from(value: SparseError) -> Self {
        Self::Sparse(value)
    }
}
