mod control;
mod factorization;

pub use control::{UmfpackControl, UmfpackInfo};
pub use factorization::{UmfpackError, UmfpackLU};

#[cfg(test)]
mod tests {
    use super::UmfpackError;
    use super::{UmfpackControl, UmfpackInfo, UmfpackLU};
    use crate::sparse::SparseTriplet;

    #[test]
    fn factorizes_and_solves_sparse_matrix() {
        let n = 5;
        let mut triplet = SparseTriplet::new();
        let entries = [
            (0, 0, 2.),
            (0, 1, 3.),
            (1, 0, 3.),
            (1, 2, 4.),
            (1, 4, 6.),
            (2, 1, -1.),
            (2, 2, -3.),
            (2, 3, 2.),
            (3, 2, 1.),
            (4, 1, 4.),
            (4, 2, 2.),
            (4, 4, 1.),
        ];
        for (row, col, value) in entries {
            triplet.add(row, col, value);
        }

        let mut lu = UmfpackLU::new();
        let control = UmfpackControl::new();
        let mut info = UmfpackInfo::default();
        lu.factorize(n, &triplet, &control, &mut info).unwrap();

        let rhs = [8., 45., -3., 3., 19.];
        let mut solution = [0.0; 5];
        lu.solve(&rhs, &mut solution, &control, &mut info).unwrap();
        let expected = [1., 2., 3., 4., 5.];
        for (actual, wanted) in solution.iter().zip(expected.iter()) {
            assert!((actual - wanted).abs() < 1e-9);
        }

        assert_eq!(
            lu.solve(&rhs[..4], &mut solution, &control, &mut info),
            Err(UmfpackError::InvalidVectorLength {
                vector: "rhs",
                expected: 5,
                actual: 4,
            })
        );
        lu.clear();
        assert_eq!(
            lu.solve(&rhs, &mut solution, &control, &mut info),
            Err(UmfpackError::NotFactorized)
        );
        lu.factorize(n, &triplet, &control, &mut info).unwrap();
        lu.solve(&rhs, &mut solution, &control, &mut info).unwrap();
    }

    #[test]
    fn refactors_new_values() {
        let mut triplet = SparseTriplet::new();
        for (row, col, value) in [(0, 0, 4.0), (1, 0, 1.0), (0, 1, 2.0), (1, 1, 3.0)] {
            triplet.add(row, col, value);
        }
        let mut lu = UmfpackLU::new();
        let control = UmfpackControl::new();
        let mut info = UmfpackInfo::default();
        assert_eq!(
            lu.refactor(&control, &mut info),
            Err(UmfpackError::NotFactorized)
        );
        lu.factorize(2, &triplet, &control, &mut info).unwrap();

        for value in lu.values_mut().unwrap() {
            *value *= 2.0;
        }
        lu.refactor(&control, &mut info).unwrap();
        let mut solution = [0.0; 2];
        lu.solve(&[12.0, 8.0], &mut solution, &control, &mut info)
            .unwrap();
        assert!((solution[0] - 1.0).abs() < 1e-12);
        assert!((solution[1] - 1.0).abs() < 1e-12);

        lu.clear();
        assert!(lu.values_mut().is_none());
        assert_eq!(
            lu.refactor(&control, &mut info),
            Err(UmfpackError::NotFactorized)
        );
    }
}
