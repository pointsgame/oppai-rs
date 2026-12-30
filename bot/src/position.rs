//! Positions to start games from.

use anyhow::{Context, Result};
use oppai_field::field::Field;
use oppai_sgf::from_sgf;
use rand::{make_rng, rngs::SmallRng};
use sgf_parse::{GameTree, unknown_game::Prop};
use std::{fs, path::Path};

use crate::message::{Coordinate, FieldSize, Move};

/// The field sides the server allows.
pub const SIDES: std::ops::RangeInclusive<u32> = 10..=50;

/// Reads the last position of the main variation of an SGF file as the moves
/// leading to it. Fails if the server wouldn't start a game from it.
pub fn load(path: &Path) -> Result<(FieldSize, Vec<Move>)> {
  parse(&fs::read_to_string(path)?)
}

fn parse(sgf: &str) -> Result<(FieldSize, Vec<Move>)> {
  let trees = sgf_parse::parse(sgf)?;
  let node = trees
    .iter()
    .find_map(|tree| match tree {
      GameTree::Unknown(node) => Some(node),
      GameTree::GoGame(_) => None,
    })
    .context("no game of dots in the file")?;
  let rng = &mut make_rng::<SmallRng>();
  let source = from_sgf::<Field, _>(node, rng).context("not a game of dots or its field size is missing")?;

  let size = FieldSize {
    width: source.width(),
    height: source.height(),
  };
  if !SIDES.contains(&size.width) || !SIDES.contains(&size.height) {
    anyhow::bail!(
      "the field is {}x{}, but its sides must be from {} to {}",
      size.width,
      size.height,
      SIDES.start(),
      SIDES.end()
    );
  }

  // Reading stops at the first move that can't be made. Playing from there
  // would be a surprise, unless it's a pass at the end.
  let points = node
    .main_variation()
    .flat_map(|node| node.properties())
    .map(|prop| match prop {
      Prop::B(point) | Prop::W(point) => usize::from(!point.is_empty()),
      Prop::AB(points) | Prop::AW(points) => points.len(),
      _ => 0,
    })
    .sum::<usize>();
  if source.moves_count() < points {
    anyhow::bail!("move {} of {} can't be made", source.moves_count() + 1, points);
  }

  // Grounding is tracked incrementally, so it must follow every move.
  let mut field = Field::new_from_rng(size.width, size.height, rng);
  for (pos, player) in source.colored_moves() {
    field.put_point(pos, player);
    field.update_grounded();
  }
  if field.is_game_over(0) {
    anyhow::bail!("the game is already over in this position");
  }

  let moves = field
    .colored_moves()
    .map(|(pos, player)| Move {
      coordinate: Coordinate {
        x: field.to_x(pos),
        y: field.to_y(pos),
      },
      player,
    })
    .collect();
  Ok((size, moves))
}

#[cfg(test)]
mod tests {
  use super::*;
  use oppai_field::player::Player;

  #[test]
  fn reads_moves_and_setup_points_in_order() {
    let (size, moves) = parse("(;GM[40]SZ[12:10]AW[fe][ff]AB[ee];W[aa];W[lj](;B[bb];W[])(;B[cc]))").unwrap();
    assert_eq!(size, FieldSize { width: 12, height: 10 });
    let moves = moves
      .into_iter()
      .map(|m| (m.coordinate.x, m.coordinate.y, m.player))
      .collect::<Vec<_>>();
    // The order within a set of points is up to the parser.
    let (setup, rest) = moves.split_at(3);
    for point in [(5, 4, Player::Red), (5, 5, Player::Red), (4, 4, Player::Black)] {
      assert!(setup.contains(&point));
    }
    assert_eq!(rest, [(0, 0, Player::Red), (11, 9, Player::Red), (1, 1, Player::Black)]);
  }

  #[test]
  fn rejects_positions_no_game_can_start_from() {
    for (sgf, message) in [
      ("(;GM[1]SZ[19];B[aa])", "no game of dots"),
      ("(;GM[40]SZ[9:12];B[ee])", "9x12"),
      ("(;GM[40]SZ[12:12];B[ee];W[ee])", "move 2 of 2"),
      ("(;GM[40]SZ[12:12];B[ee];W[];W[ff])", "move 2 of 2"),
      ("(;GM[40]SZ[12:12];B[aa];W[ll])", "already over"),
    ] {
      let error = format!("{:#}", parse(sgf).unwrap_err());
      assert!(error.contains(message), "{sgf}: {error}");
    }
  }
}
