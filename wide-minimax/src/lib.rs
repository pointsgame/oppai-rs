#[macro_use]
extern crate log;

pub mod evaluation;
#[cfg(test)]
mod evaluation_test;
pub mod wide_minimax;
#[cfg(test)]
mod wide_minimax_test;
