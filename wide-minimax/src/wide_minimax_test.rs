use crate::wide_minimax::{WideMinimax, WideMinimaxConfig};
use oppai_field::construct_field::construct_field;
use oppai_field::player::Player;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

const SEED: u64 = 7;

fn best_move(image: &str, player: Player, depth: u32) -> Option<(u32, u32)> {
  env_logger::try_init().ok();
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(&mut rng, image);
  let moves_count = field.moves_count();
  let mut wide_minimax = WideMinimax::new(WideMinimaxConfig {
    hash_table_size: 1 << 12,
  });
  let (pos, _, completed_depth) = wide_minimax.search(&mut field, player, Some(depth), &|| false);
  assert_eq!(field.moves_count(), moves_count);
  assert_eq!(completed_depth, depth);
  pos.map(|pos| field.to_xy(pos.get()))
}

#[test]
fn captures() {
  let image = "
    .......
    ...a...
    ..aAa..
    .......
    .......
    ";
  for depth in 1..=3 {
    assert_eq!(best_move(image, Player::Red, depth), Some((3, 3)));
  }
}

#[test]
fn saves_from_capture() {
  let image = "
    ........
    ........
    ...a....
    ..aAa...
    ........
    ........
    ";
  for depth in 2..=3 {
    assert_eq!(best_move(image, Player::Black, depth), Some((3, 4)));
  }
}

#[test]
fn prefers_bigger_capture() {
  let image = "
    ..........
    ....a.....
    ...aAa....
    ..........
    ......aa..
    .....aAAa.
    ......a...
    ..........
    ";
  assert_eq!(best_move(image, Player::Red, 2), Some((7, 6)));
}

#[test]
fn stops_on_request() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ..........
    ...aA.....
    ..Aaa.b...
    ...AAB.c..
    ...C......
    ..........
    ",
  );
  let mut wide_minimax = WideMinimax::new(WideMinimaxConfig::default());
  let (pos, _, depth) = wide_minimax.search(&mut field, Player::Red, None, &|| true);
  // the most promising move is still returned
  assert!(pos.is_some());
  assert_eq!(depth, 0);
}
