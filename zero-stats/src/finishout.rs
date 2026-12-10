//! Two sets of games played out from the same positions (`play
//! --start-games`), compared pair by pair: how many moves each variant took to
//! finish a game, and whether it kept the result of the game the position came
//! from.

use crate::common::{Game, Table, fmt, mean, percent, read_games};
use anyhow::Result;
use oppai_field::player::Player;
use std::{collections::HashMap, path::Path};

/// The moves a game shares with every game played out from the same starting
/// position, enough of them to tell the starting positions apart: openings
/// and board sizes are random, so the first moves already differ.
const KEY_MOVES: usize = 16;

type Key = (u32, u32, Vec<(u32, bool)>);

fn key(game: &Game) -> Key {
  let moves = game
    .moves
    .iter()
    .take(KEY_MOVES)
    .map(|&(pos, player)| (pos as u32, player == Player::Red))
    .collect();
  (game.width, game.height, moves)
}

/// The result from Red's side, komi included, doubled: positive for a win.
fn result_x_2(game: &Game) -> i32 {
  game.final_field().score(Player::Red) * 2 + game.komi_x_2
}

#[derive(Default)]
struct Pairs {
  /// The moves each variant played from the start, by pair.
  moves: Vec<(f64, f64)>,
  /// The pairs where each variant kept the original result: the winner for a
  /// decided game, the draw for a drawn one.
  kept: (usize, usize),
  /// The final score's magnitude, by variant.
  margins: (Vec<f64>, Vec<f64>),
}

pub fn run(original: &Path, a: &Path, b: &Path) -> Result<()> {
  let mut originals = HashMap::new();
  for game in read_games(original, None)? {
    originals
      .entry(key(&game))
      .or_insert_with(|| result_x_2(&game).signum());
  }
  let mut played_b = HashMap::new();
  for game in read_games(b, None)? {
    played_b.entry(key(&game)).or_insert(game);
  }

  let mut decided = Pairs::default();
  let mut drawn = Pairs::default();
  let mut unmatched = 0;
  for game_a in read_games(a, None)? {
    let key = key(&game_a);
    let (Some(&original), Some(game_b)) = (originals.get(&key), played_b.remove(&key)) else {
      unmatched += 1;
      continue;
    };
    let pairs = if original == 0 { &mut drawn } else { &mut decided };
    // The moves before the first searched one are the starting position.
    pairs
      .moves
      .push((game_a.red_values.len() as f64, game_b.red_values.len() as f64));
    let (result_a, result_b) = (result_x_2(&game_a), result_x_2(&game_b));
    pairs.kept.0 += usize::from(result_a.signum() == original);
    pairs.kept.1 += usize::from(result_b.signum() == original);
    pairs.margins.0.push(f64::from(result_a.abs()) / 2.0);
    pairs.margins.1.push(f64::from(result_b.abs()) / 2.0);
  }

  let mut table = Table::new(
    &format!(
      "Games played out from the same positions: {} (a) against {} (b), paired by position ({} of a unmatched); moves from the start to the end of the game, the paired difference b - a with its standard error, and the share of the games that kept the original result",
      a.display(),
      b.display(),
      unmatched
    ),
    &[
      "original",
      "pairs",
      "moves a",
      "moves b",
      "b - a",
      "SE",
      "z",
      "b shorter / longer",
      "kept a",
      "kept b",
      "|score| a",
      "|score| b",
    ],
  );
  for (name, pairs) in [("decided", &decided), ("drawn", &drawn)] {
    let n = pairs.moves.len();
    let diffs: Vec<f64> = pairs.moves.iter().map(|(a, b)| b - a).collect();
    let diff = mean(&diffs);
    let se = diff
      .filter(|_| n > 1)
      .map(|diff| (diffs.iter().map(|d| (d - diff).powi(2)).sum::<f64>() / (n - 1) as f64 / n as f64).sqrt());
    table.row(vec![
      name.to_string(),
      n.to_string(),
      fmt(mean(&pairs.moves.iter().map(|m| m.0).collect::<Vec<_>>()), 1),
      fmt(mean(&pairs.moves.iter().map(|m| m.1).collect::<Vec<_>>()), 1),
      fmt(diff, 1),
      fmt(se, 1),
      fmt(diff.zip(se).filter(|&(_, se)| se > 0.0).map(|(d, se)| d / se), 2),
      format!(
        "{} / {}",
        diffs.iter().filter(|&&d| d < 0.0).count(),
        diffs.iter().filter(|&&d| d > 0.0).count()
      ),
      percent(pairs.kept.0, n),
      percent(pairs.kept.1, n),
      fmt(mean(&pairs.margins.0), 1),
      fmt(mean(&pairs.margins.1), 1),
    ]);
  }
  table.print();
  Ok(())
}
