//! The size of every parameter tensor of the networks, read straight from their
//! files: where a network's weights grow over a run, and by how much from one
//! model to the next.
//!
//! The size is the root mean square of a tensor's values, which unlike the L2
//! norm compares tensors of different shapes. Tensors are listed by name, so
//! the models compared have to share an architecture to line up; a tensor one
//! of them lacks shows `-`.

use crate::{
  common::{Table, label},
  weights::values,
};
use anyhow::{Context, Result};
use burn_pack::Reader;
use std::{collections::BTreeMap, path::PathBuf};

/// The root mean square of the values and their L2 norm.
fn sizes(values: &[f32]) -> (f64, f64) {
  let sum_sq = values.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>();
  ((sum_sq / values.len().max(1) as f64).sqrt(), sum_sq.sqrt())
}

/// Lists the tensors whose name contains `filter`, or all of them.
pub fn run(models: &[PathBuf], filter: Option<&str>) -> Result<()> {
  // Per tensor name, its shape and the root mean square in every model.
  let mut tensors: BTreeMap<String, (String, Vec<Option<f64>>)> = BTreeMap::new();
  // The L2 norm of all the parameters of every model, as training logs it.
  let mut totals = Vec::with_capacity(models.len());
  for (i, path) in models.iter().enumerate() {
    let read = Reader::from_file(path)
      .and_then(|reader| reader.into_tensors())
      .with_context(|| format!("reading {}", path.display()))?;
    let mut total_sq = 0.0;
    for tensor in &read {
      let (rms, l2) = sizes(&values(tensor)?);
      total_sq += l2 * l2;
      if filter.is_some_and(|filter| !tensor.name.contains(filter)) {
        continue;
      }
      let shape = tensor.shape.iter().map(usize::to_string).collect::<Vec<_>>().join("x");
      let entry = tensors
        .entry(tensor.name.clone())
        .or_insert_with(|| (shape, vec![None; models.len()]));
      entry.1[i] = Some(rms);
    }
    totals.push(total_sq.sqrt());
  }

  let labels = models.iter().map(|path| label(path)).collect::<Vec<_>>();
  let mut header = vec!["tensor", "shape"];
  header.extend(labels.iter().map(String::as_str));
  let mut table = Table::new("Root mean square of every parameter tensor", &header);
  for (name, (shape, sizes)) in &tensors {
    let mut row = vec![name.clone(), shape.clone()];
    row.extend(
      sizes
        .iter()
        .map(|size| size.map_or_else(|| "-".to_string(), |s| format!("{s:.4}"))),
    );
    table.row(row);
  }
  let mut row = vec!["all parameters (L2 norm)".to_string(), String::new()];
  row.extend(totals.iter().map(|total| format!("{total:.2}")));
  table.row(row);
  table.print();
  Ok(())
}
