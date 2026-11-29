use crate::evaluation::{Evaluator, MAX_RING_COST, group_value};
use oppai_field::construct_field::construct_field;
use oppai_field::player::Player;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

const SEED: u64 = 7;

fn ring_costs(image: &str, player: Player) -> Vec<((u32, u32), u32)> {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let field = construct_field(&mut rng, image);
  let mut evaluator = Evaluator::new(&field);
  let mut costs = evaluator
    .ring_costs(&field, player)
    .into_iter()
    .map(|(pos, cost)| (field.to_xy(pos), cost))
    .collect::<Vec<_>>();
  costs.sort();
  costs
}

#[test]
fn single_dot() {
  let costs = ring_costs(
    "
    .......
    .......
    .......
    ...a...
    .......
    .......
    .......
    ",
    Player::Red,
  );
  assert_eq!(costs, vec![((3, 3), 4)]);
}

#[test]
fn single_dot_almost_surrounded() {
  let costs = ring_costs(
    "
    .......
    .......
    ...A...
    ..AaA..
    .......
    .......
    .......
    ",
    Player::Red,
  );
  assert_eq!(costs, vec![((3, 3), 1)]);
}

#[test]
fn dot_on_edge_is_safe() {
  let costs = ring_costs(
    "
    ...a...
    .......
    .......
    .......
    ",
    Player::Red,
  );
  assert_eq!(costs, vec![]);
}

#[test]
fn dot_near_edge_with_two_escapes_is_safe() {
  let costs = ring_costs(
    "
    .......
    .a.....
    .......
    .......
    .......
    ",
    Player::Red,
  );
  assert_eq!(costs, vec![]);
}

#[test]
fn dot_near_edge_with_one_escape_is_not_safe() {
  let costs = ring_costs(
    "
    .......
    ...a...
    .......
    .......
    .......
    ",
    Player::Red,
  );
  assert_eq!(costs.len(), 1);
}

#[test]
fn diagonal_dots_with_empty_cross_are_one_group() {
  let costs = ring_costs(
    "
    ........
    ........
    ...a....
    ....a...
    ........
    ........
    ",
    Player::Red,
  );
  assert_eq!(costs.len(), 1);
  assert_eq!(costs[0].0, (4, 3));
}

#[test]
fn diagonal_dots_with_enemy_in_cross_are_two_groups() {
  let costs = ring_costs(
    "
    ........
    ........
    ...aA...
    ....a...
    ........
    ........
    ",
    Player::Red,
  );
  assert_eq!(costs.len(), 2);
}

#[test]
fn walls_with_a_wide_gap_are_one_group() {
  let costs = ring_costs(
    "
    ..........
    ..........
    ...aa.....
    ..........
    ...aa.....
    ..........
    ..........
    ",
    Player::Red,
  );
  assert_eq!(costs.len(), 1);
}

#[test]
fn surrounded_group_is_cheaper() {
  let open = ring_costs(
    "
    ..........
    ..........
    ...aa.....
    ..........
    ..........
    ..........
    ",
    Player::Red,
  );
  let pressed = ring_costs(
    "
    ..........
    ...AA.....
    ..Aaa.....
    ...AA.....
    ..........
    ..........
    ",
    Player::Red,
  );
  assert_eq!(open.len(), 1);
  assert_eq!(pressed.len(), 1);
  assert!(pressed[0].1 < open[0].1);
  assert!(pressed[0].1 <= 2);
}

#[test]
fn group_value_decreases_with_risk() {
  for stake in [5, 10, 50] {
    for cost in 0..MAX_RING_COST {
      assert!(group_value(stake, cost) < group_value(stake, cost + 1));
    }
  }
  assert!(group_value(5, 1) < 0);
}

#[test]
fn evaluation_is_antisymmetric() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let field = construct_field(
    &mut rng,
    "
    ..........
    ...AA.....
    ..Aaa.b...
    ...AAB.c..
    ...C......
    ..........
    ",
  );
  let mut evaluator = Evaluator::new(&field);
  assert_eq!(
    evaluator.evaluate(&field, Player::Red),
    -evaluator.evaluate(&field, Player::Black)
  );
  assert!(evaluator.evaluate(&field, Player::Black) > 0);
}
