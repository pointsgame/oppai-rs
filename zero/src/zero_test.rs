use std::cell::Cell;

use oppai_field::construct_field::construct_field;
use oppai_field::player::Player;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::random_model::RandomModel;
use crate::zero::Zero;

const SEED: u64 = 7;

/// The search on the opponent's turn keeps each side's draw contempt with the
/// side, and our next search goes on with the graph below the opponent's move.
#[test]
fn best_moves_reuses_pondering() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ........
    ........
    ...aA...
    ...Aa...
    ........
    ........
    ",
  );
  let model = RandomModel::new(Xoshiro256PlusPlus::seed_from_u64(SEED));
  let mut zero = Zero::<f64, _>::new(model, 0, 0.1);

  let left = Cell::new(200);
  let should_stop = || {
    left.set(left.get() - 1);
    left.get() < 0
  };
  futures::executor::block_on(zero.ponder(&field, Player::Black, &mut rng, &should_stop)).unwrap();
  assert_eq!(zero.search.params.draw_contempt, 0.0);
  assert_eq!(zero.search.params.opponent_draw_contempt, 0.1);

  let root = &zero.search.nodes[zero.search.root_idx];
  let reply = root.children.iter().max_by_key(|edge| edge.visits).unwrap();
  let (pos, hash) = (reply.pos(), reply.hash);
  let visits = zero.search.nodes[zero.search.map[&hash]].visits;
  assert!(visits > 1);

  assert!(field.put_point(pos, Player::Black));
  futures::executor::block_on(zero.best_moves(&field, Player::Red, &mut rng, &|| true, u32::MAX)).unwrap();
  assert_eq!(zero.search.root_visits(), visits);
  assert_eq!(zero.search.params.draw_contempt, 0.1);
  assert_eq!(zero.search.params.opponent_draw_contempt, 0.0);
}

/// Changing the komi drops the graph, and setting the same one keeps it.
#[test]
fn set_komi_drops_graph_on_change() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let field = construct_field(
    &mut rng,
    "
    ......
    ..aA..
    ..Aa..
    ......
    ",
  );
  let model = RandomModel::new(Xoshiro256PlusPlus::seed_from_u64(SEED));
  let mut zero = Zero::<f64, _>::new(model, -1, 0.0);

  futures::executor::block_on(zero.best_moves(&field, Player::Red, &mut rng, &|| false, 50)).unwrap();
  let visits = zero.search.root_visits();
  assert!(visits > 1);

  zero.set_komi_x_2(-1);
  assert_eq!(zero.search.root_visits(), visits);

  zero.set_komi_x_2(1);
  assert_eq!(zero.search.root_visits(), 0);
}
