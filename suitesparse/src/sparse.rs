/// A validated square compressed-sparse-column matrix using 32-bit indices.
#[derive(Debug, Clone)]
pub struct CscMatrix {
    n: usize,
    col_ptr: Vec<i32>,
    row_ind: Vec<i32>,
    values: Vec<f64>,
    cursor: Vec<usize>,
    col_scratch: Vec<(i32, f64)>,
}

impl CscMatrix {
    /// Reserve CSC buffers for a square matrix. Repeated assembly reuses them.
    ///
    /// # Errors
    /// Returns an error for a zero or unrepresentable dimension.
    pub fn new(n: usize, capacity: usize) -> Result<Self, SparseError> {
        if n == 0 {
            return Err(SparseError::EmptyMatrix);
        }
        i32::try_from(n).map_err(|_| SparseError::DimensionOutOfRange)?;
        i32::try_from(capacity).map_err(|_| SparseError::DimensionOutOfRange)?;
        Ok(Self {
            n,
            col_ptr: vec![0; n + 1],
            row_ind: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
            cursor: vec![0; n],
            col_scratch: Vec::new(),
        })
    }

    /// Convert a triplet matrix to CSC, coalescing duplicate entries.
    ///
    /// # Errors
    /// Returns an error for an invalid size or out-of-bounds index.
    pub fn from_triplet(n: usize, triplet: &SparseTriplet) -> Result<Self, SparseError> {
        let mut matrix = Self::new(n, triplet.len())?;
        matrix.assemble(triplet)?;
        Ok(matrix)
    }

    /// Rebuild this matrix from triplets, reusing allocated buffers.
    ///
    /// Entries in each column are sorted by ascending row index and duplicate
    /// `(row, col)` entries are summed.
    ///
    /// # Errors
    /// Returns an error for an invalid size or out-of-bounds index.
    pub fn assemble(&mut self, triplet: &SparseTriplet) -> Result<(), SparseError> {
        let n = self.n;
        let nnz = triplet.len();
        if triplet.rows.len() != nnz || triplet.cols.len() != nnz {
            return Err(SparseError::InvalidTriplet);
        }
        i32::try_from(n).map_err(|_| SparseError::DimensionOutOfRange)?;
        i32::try_from(nnz).map_err(|_| SparseError::DimensionOutOfRange)?;

        self.col_ptr.resize(n + 1, 0);
        self.col_ptr.fill(0);
        for (entry, (&row, &col)) in triplet.rows.iter().zip(&triplet.cols).enumerate() {
            if row >= n || col >= n {
                return Err(SparseError::IndexOutOfBounds {
                    entry,
                    row,
                    col,
                    n,
                });
            }
            self.col_ptr[col + 1] += 1;
        }

        // Prefix sum to obtain column start offsets.
        self.cursor.resize(n, 0);
        let mut offset = 0usize;
        for j in 0..n {
            let count = usize::try_from(self.col_ptr[j + 1])
                .map_err(|_| SparseError::DimensionOutOfRange)?;
            self.col_ptr[j] =
                i32::try_from(offset).map_err(|_| SparseError::DimensionOutOfRange)?;
            self.cursor[j] = offset;
            offset += count;
        }
        self.col_ptr[n] = i32::try_from(offset).map_err(|_| SparseError::DimensionOutOfRange)?;

        self.row_ind.resize(nnz, 0);
        self.values.resize(nnz, 0.0);
        for ((&row, &col), &val) in triplet.rows.iter().zip(&triplet.cols).zip(&triplet.vals) {
            let dst = self.cursor[col];
            self.row_ind[dst] =
                i32::try_from(row).map_err(|_| SparseError::DimensionOutOfRange)?;
            self.values[dst] = val;
            self.cursor[col] = dst + 1;
        }

        // Sort each column by ascending row index and coalesce duplicates in place.
        let mut write_pos = 0usize;
        for j in 0..n {
            let start = usize::try_from(self.col_ptr[j])
                .map_err(|_| SparseError::DimensionOutOfRange)?;
            let end = usize::try_from(self.col_ptr[j + 1])
                .map_err(|_| SparseError::DimensionOutOfRange)?;
            self.col_ptr[j] =
                i32::try_from(write_pos).map_err(|_| SparseError::DimensionOutOfRange)?;
            if start == end {
                continue;
            }
            let len = end - start;
            if self.row_ind[start..end].windows(2).all(|w| w[0] < w[1]) {
                if write_pos != start {
                    self.row_ind.copy_within(start..end, write_pos);
                    self.values.copy_within(start..end, write_pos);
                }
                write_pos += len;
                continue;
            }
            self.col_scratch.clear();
            self.col_scratch.reserve(len);
            for p in start..end {
                self.col_scratch.push((self.row_ind[p], self.values[p]));
            }
            self.col_scratch.sort_unstable_by_key(|&(row, _)| row);
            let mut prev_row = self.col_scratch[0].0;
            let mut acc_val = self.col_scratch[0].1;
            for &(row, val) in &self.col_scratch[1..] {
                if row == prev_row {
                    acc_val += val;
                } else {
                    self.row_ind[write_pos] = prev_row;
                    self.values[write_pos] = acc_val;
                    write_pos += 1;
                    prev_row = row;
                    acc_val = val;
                }
            }
            self.row_ind[write_pos] = prev_row;
            self.values[write_pos] = acc_val;
            write_pos += 1;
        }
        self.col_ptr[n] =
            i32::try_from(write_pos).map_err(|_| SparseError::DimensionOutOfRange)?;
        self.row_ind.truncate(write_pos);
        self.values.truncate(write_pos);
        Ok(())
    }

    #[must_use]
    pub fn dimension(&self) -> usize {
        self.n
    }

    #[must_use]
    pub fn nonzeros(&self) -> usize {
        self.values.len()
    }

    #[must_use]
    pub fn column_pointers(&self) -> &[i32] {
        &self.col_ptr
    }

    #[must_use]
    pub fn row_indices(&self) -> &[i32] {
        &self.row_ind
    }

    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    #[cfg(any(feature = "klu", feature = "umfpack"))]
    pub(crate) fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    #[cfg(any(feature = "klu", feature = "umfpack"))]
    pub(crate) fn raw_parts(&self) -> (*const i32, *const i32, *const f64) {
        (
            self.col_ptr.as_ptr(),
            self.row_ind.as_ptr(),
            self.values.as_ptr(),
        )
    }
}

#[derive(Debug, Default, Clone)]
pub struct SparseTriplet {
    rows: Vec<usize>,
    cols: Vec<usize>,
    vals: Vec<f64>,
}

impl SparseTriplet {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.vals.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vals.is_empty()
    }

    pub fn clear(&mut self) {
        self.rows.clear();
        self.cols.clear();
        self.vals.clear();
    }

    /// Add an entry. Matrix bounds are checked during CSC conversion.
    pub fn add(&mut self, row: usize, col: usize, val: f64) {
        self.rows.push(row);
        self.cols.push(col);
        self.vals.push(val);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SparseError {
    EmptyMatrix,
    DimensionOutOfRange,
    IndexOutOfBounds {
        entry: usize,
        row: usize,
        col: usize,
        n: usize,
    },
    InvalidTriplet,
}

impl std::fmt::Display for SparseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for SparseError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reassembly_reuses_csc_buffers() {
        let mut triplet = SparseTriplet::new();
        triplet.add(0, 0, 1.0);
        triplet.add(1, 1, 2.0);
        let mut matrix = CscMatrix::new(2, 2).unwrap();
        let row_buffer = matrix.row_ind.as_ptr();
        let value_buffer = matrix.values.as_ptr();
        matrix.assemble(&triplet).unwrap();

        triplet.clear();
        triplet.add(0, 1, 3.0);
        matrix.assemble(&triplet).unwrap();
        assert_eq!(matrix.row_ind.as_ptr(), row_buffer);
        assert_eq!(matrix.values.as_ptr(), value_buffer);
        assert_eq!(matrix.nonzeros(), 1);
    }

    #[test]
    fn validates_indices_and_coalesces_duplicates() {
        let mut triplet = SparseTriplet::new();
        triplet.add(1, 0, 4.0);
        triplet.add(0, 0, 1.0);
        triplet.add(0, 0, 2.0);
        let matrix = CscMatrix::from_triplet(2, &triplet).unwrap();
        assert_eq!(matrix.nonzeros(), 2);
        assert_eq!(matrix.column_pointers(), &[0, 2, 2]);
        assert_eq!(matrix.row_indices(), &[0, 1]);
        assert_eq!(matrix.values(), &[3.0, 4.0]);

        triplet.add(2, 0, 1.0);
        assert_eq!(
            CscMatrix::from_triplet(2, &triplet).unwrap_err(),
            SparseError::IndexOutOfBounds {
                entry: 3,
                row: 2,
                col: 0,
                n: 2,
            }
        );
        assert_eq!(
            CscMatrix::from_triplet(0, &SparseTriplet::new()).unwrap_err(),
            SparseError::EmptyMatrix
        );
    }
}
