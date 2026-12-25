use std::collections::HashSet;

use crate::ladders::Search;
use oppai_common::trajectory::{Trajectory, build_trajectories};
use oppai_field::construct_field::construct_field;
use oppai_field::field::{Field, Pos};
use oppai_field::player::Player;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

const SEED: u64 = 7;

fn ladder_moves_with(search: &mut Search, field: &mut Field, player: Player) -> HashSet<Pos> {
  let mut empty_board = vec![0; field.length()];
  let trajectories: Vec<Trajectory<2>> = build_trajectories(field, player, 2, &mut empty_board, &|| false);
  let enemy_trajectories: Vec<Trajectory<2>> = build_trajectories(field, player.next(), 2, &mut empty_board, &|| false);
  let mut moves = HashSet::new();
  search.ladders(
    field,
    player,
    &trajectories,
    &enemy_trajectories,
    &|| false,
    |pos, _| {
      moves.insert(pos);
    },
  );
  moves
}

fn ladder_moves(field: &mut Field, player: Player) -> HashSet<Pos> {
  ladder_moves_with(&mut Search::new(field.length()), field, player)
}

#[test]
fn ladders_escape() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .........
    .........
    .........
    .........
    ..aA.....
    .aAAa....
    ..aa.....
    .........
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::new());
}

#[test]
fn ladders_capture_1() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .........
    ......a..
    .........
    .........
    ..aA.....
    .aAAa....
    ..aa.....
    .........
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::from([field.to_pos(3, 3)]));
}

#[test]
fn ladders_capture_2() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .........
    ......a..
    .........
    .........
    .........
    .aAAa....
    ..aa.....
    .........
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::from([field.to_pos(2, 4)]));
}

#[test]
fn ladders_capture_3() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .........
    .......a.
    .........
    .........
    .........
    .aAAa....
    ..aa.....
    .........
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::from([field.to_pos(2, 4)]));
}

#[test]
fn ladders_capture_4() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .........
    .........
    ........a
    ........a
    .........
    .aAAa....
    ..aa.....
    .........
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::from([field.to_pos(2, 4)]));
}

#[test]
fn ladders_side_capture_1() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ..............
    ...........aa.
    .............a
    .............a
    ...........Aa.
    .......a..AAa.
    ........aaaa..
    .aAAa.........
    ..aa..........
    ..............
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::from([field.to_pos(2, 6)]));
}

#[test]
fn ladders_shift() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ...........
    .........a.
    ...........
    .......a...
    ...........
    .aAAa......
    ..aa.......
    ...........
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::from([field.to_pos(2, 4)]));
}

#[test]
fn ladders_rotate() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ............
    .........a..
    .......a....
    ............
    .aAAa.......
    ..aa......a.
    ............
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::from([field.to_pos(2, 3)]));
}

// The ladder rotates around the black group, but near the end black 5:4
// captures the red point at 5:3 which is a part of the red ring.
#[test]
fn ladders_fake_rotate() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ............
    ............
    .......a....
    ............
    .aAAa.......
    ..aa......a.
    ............
    ............
    ............
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::new());
}

#[test]
fn ladders_fork_stupid() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .......
    .aa.aa.
    .AA.AA.
    .aaAaa.
    .......
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::new());
}

#[test]
fn ladders_stupid() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ..........
    ........a.
    ..........
    .Aaa......
    ..AAAa....
    .Aaaa.....
    ..........
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::new());
}

#[test]
fn ladders_not_viable_1() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ..........
    ........a.
    ..........
    .AaaA.....
    .aAAAa....
    .Aaaa.....
    ..........
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::new());
}

// After red 5:5 black 1:6 captures the red point at 2:6 which is a part of
// the red ring instead of blocking.
#[test]
fn ladders_not_viable_3() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .........
    ......a..
    .........
    .........
    ..aa.....
    .aAAA....
    ..aAAa...
    .aAAa....
    ..aa.....
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::new());
}

#[test]
fn ladders_not_viable_2() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ..........
    .......a..
    ..........
    ..........
    ...aa.....
    .AaAAA....
    ...aAAa...
    .AaAAa....
    ...aa.....
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::new());
}

// After red 4:4 black 12:4 captures the red point at 13:4 which is a part of
// the big red ring instead of blocking.
#[test]
fn ladders_not_viable_multi() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .................
    .......aaaa......
    ......a....aAA...
    .....aA.....aAA..
    .....AA......aAA.
    .....AA.....aAA..
    .....aa....aAA...
    .a.....aaaa......
    .................
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::new());
}

#[test]
fn ladders_viable_complex() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .........
    ...AA.a..
    ..A.a....
    .Aaa.....
    .aA..Aa..
    .aA..aA..
    .aA..A...
    .aAAAaa..
    ..aaa....
    .........
    ",
  );

  // Red can win after 5:3, 7:5 and 6:6, but black 4:5 captures the red point
  // at 5:5 which is a part of every red ring, and red has to answer it: after
  // 6:6 with 7:5, which with 5:3 surrounds the whole black group. A capture
  // breaking the ring counts as an escape, so none of them is a ladder.
  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::new());
}

#[test]
fn ladders_depth_choice() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .............
    .............
    .............
    .............
    .............
    .a.aaa.......
    ...AAA.......
    ..aaaaa......
    .............
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::from([field.to_pos(6, 6)]));
}

#[test]
fn ladders_two() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ..................
    ......a........a..
    ..................
    ..................
    ..aA.......aA.....
    .aAAa.....aAAa....
    ..aa.......aa.....
    ..................
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::from([field.to_pos(3, 3), field.to_pos(12, 3)]));
}

// Black chases the red chain 6:13, 7:14, 8:13 with 5:13, 6:14 and 7:13, and
// 8:14 would threaten 7:15 capturing 7:14. But red 7:12 captures 7:13 which
// is a part of the black ring, so the ladder loses a point instead.
#[test]
fn ladders_counter_capture_deep() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .................
    .................
    ....BBBBBB.......
    ...bbbBbbB..b....
    ..bbAbBbbBbbB.b..
    ....bbBbbbbAbb...
    ..B..BbBBbBb.....
    ....BBb.BBBBB....
    ....Bbb..........
    ....BbAbB........
    ....Bbb..B.......
    ....BbAb.........
    ....Bbb..........
    .....BbBb........
    ......Bb.........
    .................
    .................
    ",
  );
  let moves = ladder_moves(&mut field, Player::Black);
  assert_eq!(moves, HashSet::new());
}

// Every black ladder here meets a red capture breaking its ring, e.g. 11:4
// with 11:7 captures 11:5 and 10:6, but red 9:5 captures the black point 10:5.
// Black can answer it with 10:3 and a wide net at 11:7, but a capture breaking
// the ring counts as an escape, so none of them is a ladder.
#[test]
fn ladders_wide_net() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .............
    .............
    ...........A.
    ...........a.
    .........Aa.A
    ........A.AaA
    .........Aa.A
    .........A...
    ..........A..
    .............
    .............
    .............
    ",
  );

  let moves = ladder_moves(&mut field, Player::Black);
  assert_eq!(moves, HashSet::new());
}

// Red closes the gap of 5:3 and 5:4 in several ways, so black can't save 3:3
// even moving first. Every point starting a capture still counts as a ladder.
#[test]
fn ladders_unavoidable() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ........
    .aaaaa..
    .a...a..
    .a.A....
    .a......
    .aaaaa..
    ........
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(
    moves,
    HashSet::from([
      field.to_pos(4, 3),
      field.to_pos(5, 3),
      field.to_pos(6, 3),
      field.to_pos(3, 4),
      field.to_pos(4, 4),
      field.to_pos(5, 4),
      field.to_pos(6, 4),
    ])
  );
}

// Red 3:2 threatens both 2:3 and 3:3 capturing 2:2, so black can't block both.
#[test]
fn ladders_fork_point() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ......
    ..a...
    .aA...
    .a....
    ..a...
    ......
    ",
  );

  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(moves, HashSet::from([field.to_pos(3, 2)]));
}

// Red 4:5 alone captures the cell of 3:4, so the trajectory of both can't be
// put in the reverse order, and the field must stay as it was.
#[test]
fn ladders_second_point_captures_first() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .........
    ...AAA...
    ..AAaa...
    .AaaA.aA.
    ..a.A.a..
    ..a..Aa..
    ..aa.aA..
    ..aA.....
    .........
    ",
  );

  let moves_count = field.moves_count();
  let hash = field.hash();
  let moves = ladder_moves(&mut field, Player::Red);
  assert_eq!(field.moves_count(), moves_count);
  assert_eq!(field.hash(), hash);
  assert_eq!(ladder_moves(&mut field, Player::Red), moves);
}

// One solver gives the same answers as fresh ones for different fields and
// players in any order.
#[test]
fn ladders_reuse() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut ladder = construct_field(
    &mut rng,
    "
    .........
    ......a..
    .........
    .........
    ..aA.....
    .aAAa....
    ..aa.....
    .........
    ",
  );
  let mut escape = construct_field(
    &mut rng,
    "
    .........
    .........
    .........
    .........
    ..aA.....
    .aAAa....
    ..aa.....
    .........
    ",
  );

  let mut search = Search::new(ladder.length());
  for (use_ladder, player) in [
    (true, Player::Red),
    (false, Player::Red),
    (true, Player::Black),
    (true, Player::Red),
    (false, Player::Black),
  ] {
    let field = if use_ladder { &mut ladder } else { &mut escape };
    let expected = ladder_moves(field, player);
    assert_eq!(ladder_moves_with(&mut search, field, player), expected);
  }
  assert_eq!(
    ladder_moves_with(&mut search, &mut ladder, Player::Red),
    HashSet::from([ladder.to_pos(3, 3)])
  );
}

fn chase_moves(field: &mut Field, player: Player) -> HashSet<(Pos, Vec<Pos>)> {
  let mut empty_board = vec![0; field.length()];
  let trajectories: Vec<Trajectory<2>> = build_trajectories(field, player, 2, &mut empty_board, &|| false);
  let enemy_trajectories: Vec<Trajectory<2>> = build_trajectories(field, player.next(), 2, &mut empty_board, &|| false);
  let mut moves = HashSet::new();
  Search::new(field.length()).chases(
    field,
    player,
    &trajectories,
    &enemy_trajectories,
    &|| false,
    |pos, chased| {
      moves.insert((pos, chased.to_vec()));
    },
  );
  moves
}

// Red's first move of the ladder of `ladders_capture_2` is already played:
// Black escaping at 3:4 is still caught.
#[test]
fn chases_under_way() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .........
    ......a..
    .........
    .........
    ..a......
    .aAAa....
    ..aa.....
    .........
    ",
  );

  let moves_count = field.moves_count();
  let hash = field.hash();
  let chases = chase_moves(&mut field, Player::Red);
  assert_eq!(field.moves_count(), moves_count);
  assert_eq!(field.hash(), hash);
  let mut chased = vec![field.to_pos(2, 5), field.to_pos(3, 5)];
  chased.sort_unstable();
  assert_eq!(chases, HashSet::from([(field.to_pos(3, 4), chased)]));
  assert_eq!(chase_moves(&mut field, Player::Black), HashSet::new());
}

// The same as `chases_under_way` with one more move played on both sides.
#[test]
fn chases_under_way_later() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .........
    ......a..
    .........
    ...a.....
    ..aA.....
    .aAAa....
    ..aa.....
    .........
    ",
  );

  let chases = chase_moves(&mut field, Player::Red);
  assert_eq!(
    chases.iter().map(|&(pos, _)| pos).collect::<HashSet<_>>(),
    HashSet::from([field.to_pos(4, 4)])
  );
}

// Without the red dot at 6:1 the escape runs out of the chase, as in
// `ladders_escape`.
#[test]
fn chases_escape() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .........
    .........
    .........
    .........
    ..a......
    .aAAa....
    ..aa.....
    .........
    ",
  );

  assert_eq!(chase_moves(&mut field, Player::Red), HashSet::new());
}

// Black can capture the red dot at 1:5 of the ring right away, at 1:4, which
// is an escape too. Without the black dot at 1:6 there is no such capture.
#[test]
fn chases_counter_capture() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .........
    ......a..
    .........
    .........
    ..a......
    AaAAa....
    .Aaa.....
    .........
    ",
  );
  assert_eq!(chase_moves(&mut field, Player::Red), HashSet::new());

  let mut field = construct_field(
    &mut rng,
    "
    .........
    ......a..
    .........
    .........
    ..a......
    AaAAa....
    ..aa.....
    .........
    ",
  );
  assert_eq!(
    chase_moves(&mut field, Player::Red)
      .iter()
      .map(|&(pos, _)| pos)
      .collect::<HashSet<_>>(),
    HashSet::from([field.to_pos(3, 4)])
  );
}
