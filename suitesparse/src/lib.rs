#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::inline_always)]

pub mod allocator;
#[cfg(feature = "rust-blas")]
mod blas;
pub mod sparse;

#[cfg(feature = "umfpack")]
pub mod umfpack;

#[cfg(feature = "klu")]
pub mod klu;
