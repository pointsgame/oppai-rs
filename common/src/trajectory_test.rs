use crate::trajectory::{build_trajectories, build_trajectories_from};
use oppai_field::construct_field::construct_field;
use oppai_field::player::Player;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use smallvec::SmallVec;
use std::iter;

const SEED: u64 = 7;

#[test]
fn build_trajectories_1() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .......
    ..a.a..
    .a...a.
    .a.A.a.
    ..aaa..
    .......
    ",
  );

  let mut empty_board = iter::repeat_n(0u32, field.length()).collect::<Vec<_>>();

  let trajectories =
    build_trajectories::<1, _, SmallVec<[_; 3]>>(&mut field, Player::Red, 1, &mut empty_board, &|| false);

  assert_eq!(trajectories.len(), 3);
}

#[test]
fn build_trajectories_2() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ........
    ..a..a..
    .a....a.
    .a.AA.a.
    ..aaaa..
    ........
    ",
  );

  let mut empty_board = iter::repeat_n(0u32, field.length()).collect::<Vec<_>>();

  let trajectories =
    build_trajectories::<2, _, SmallVec<[_; 7]>>(&mut field, Player::Red, 2, &mut empty_board, &|| false);

  assert_eq!(trajectories.len(), 7);
}

#[test]
fn build_trajectories_3() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .........
    .........
    ..a...a..
    .a.....a.
    .a.....a.
    .a.AAA.a.
    ..aaaaa..
    .........
    ",
  );

  let mut empty_board = iter::repeat_n(0u32, field.length()).collect::<Vec<_>>();

  let trajectories =
    build_trajectories::<3, _, SmallVec<[_; 19]>>(&mut field, Player::Red, 3, &mut empty_board, &|| false);

  assert_eq!(trajectories.len(), 19);
}

#[test]
fn build_trajectories_with_no_extra_points() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .......
    .a.....
    .a.....
    .a.aa..
    .aAAAa.
    .aAAAa.
    ..aaa..
    .......
    ",
  );

  let mut empty_board = iter::repeat_n(0u32, field.length()).collect::<Vec<_>>();

  let trajectories =
    build_trajectories::<2, _, SmallVec<[_; 3]>>(&mut field, Player::Red, 2, &mut empty_board, &|| false);

  assert_eq!(trajectories.len(), 3);
}

#[test]
fn build_trajectories_through_empty_base() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ........
    ....aa..
    ..A...a.
    .A.A..a.
    .aA...a.
    .a....a.
    ..aaaa..
    ........
    ",
  );

  let mut empty_board = iter::repeat_n(0u32, field.length()).collect::<Vec<_>>();

  let trajectories =
    build_trajectories::<2, _, SmallVec<[_; 1]>>(&mut field, Player::Red, 2, &mut empty_board, &|| false);

  assert_eq!(trajectories.len(), 1);
}

#[test]
fn build_trajectories_crankle_1() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .A.AAA.AAA.AAA.
    ...............
    aAAA.AAA.AAA.A.
    .A.AAA.AAA.AAA.
    ...............
    ",
  );

  let mut empty_board = iter::repeat_n(0u32, field.length()).collect::<Vec<_>>();

  let trajectories =
    build_trajectories::<0, _, SmallVec<[_; 512]>>(&mut field, Player::Red, 29, &mut empty_board, &|| false);

  assert_eq!(trajectories.len(), 512);
}

#[test]
fn build_trajectories_crankle_2() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .AAAAAAAAAAAAA.
    .A...A...A...A.
    .A.A.A.A.A.A.A.
    ...A...A...A...
    aAAAAAAAAAAAAA.
    ...............
    ",
  );

  let mut empty_board = iter::repeat_n(0u32, field.length()).collect::<Vec<_>>();

  let trajectories =
    build_trajectories::<0, _, SmallVec<[_; 1]>>(&mut field, Player::Red, 27, &mut empty_board, &|| false);

  assert_eq!(trajectories.len(), 1);
}

#[test]
fn build_trajectories_crankle_3() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    aAAAAAAAAAAA.
    a..........A.
    aAAAAAAAAA.A.
    .Aa........A.
    .AaAAAAAAAAA.
    .Aa.......aA.
    .AAAAAAAAAaA.
    .A........aA.
    .A.AAAAAAAAA.
    .A...........
    .AAAAAAAAAAA.
    .............
    ",
  );

  let mut empty_board = iter::repeat_n(0u32, field.length()).collect::<Vec<_>>();

  let trajectories =
    build_trajectories::<0, _, SmallVec<[_; 1]>>(&mut field, Player::Red, 61, &mut empty_board, &|| false);

  assert_eq!(trajectories.len(), 1);
}

#[test]
fn build_trajectories_maze_1() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    aAAAAAAAAAAAAAAAAAAAAAa
    a....A...A.A.A.A...A.Aa
    aAAA.A.A.A.A.A.AAA.A.Aa
    aA.A.A.A.....A.....A.Aa
    aA.A.A.AAA.AAAAA.AAA.Aa
    aA...A.A.A.....A.A...Aa
    aAAA.AAA.AAA.A.A.A.AAAa
    aA...A.A.....A.......Aa
    aA.AAA.A.AAA.AAAAA.AAAa
    aA.A.....A.A.A.......Aa
    aA.A.AAA.A.A.AAA.A.A.Aa
    aA.....A...A.A...A.A.Aa
    aAAAAAAA.AAA.A.AAA.AAAa
    aA.A...A.A.A.A.A.A...Aa
    aA.A.AAA.A.AAAAA.AAA.Aa
    aA.....A.A.....A.A.A.Aa
    aA.AAAAAAA.AAAAA.A.A.Aa
    aA.....A...A...A.....Aa
    aAAA.A.A.AAA.A.A.AAA.Aa
    aA...A.......A...A....a
    aAAAAAAAAAAAAAAAAAAAAAa
    aaaaaaaaaaaaaaaaaaaaaaa
    ",
  );

  let mut empty_board = iter::repeat_n(0u32, field.length()).collect::<Vec<_>>();

  let trajectories =
    build_trajectories::<0, _, SmallVec<[_; 1]>>(&mut field, Player::Red, 39, &mut empty_board, &|| false);

  assert!(!trajectories.is_empty());
}

#[test]
fn build_trajectories_maze_2() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    aAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAa
    a....A.......A...A.............Aa
    aAAA.A.AAAAAAAAA.AAAAAAAAA.AAA.Aa
    aA...A...A.....A...A.A.....A...Aa
    aA.AAA.A.AAAAA.A.AAA.A.AAA.A.A.Aa
    aA.....A.........A.....A.A.A.A.Aa
    aA.AAA.A.AAAAAAAAAAAAA.A.A.AAA.Aa
    aA...A.A.A.A...........A...A...Aa
    aAAA.A.A.A.A.AAA.AAAAAAAAAAAAAAAa
    aA...A.A...A.A.A...A.......A...Aa
    aA.AAAAA.A.A.A.AAA.AAA.AAAAAAA.Aa
    aA...A...A.A.A...A.A...........Aa
    aAAAAAAA.A.A.A.AAA.AAAAA.A.AAAAAa
    aA.A...A.A.......A.A.A...A.A...Aa
    aA.A.AAAAAAA.A.A.A.A.AAAAA.A.AAAa
    aA.A.....A...A.A.A.............Aa
    aA.A.A.AAAAAAAAA.A.A.A.A.A.AAA.Aa
    aA...A.A.........A.A.A.A.A.A.A.Aa
    aA.AAA.AAAAA.A.A.AAAAAAA.A.A.AAAa
    aA...A.A.A.A.A.A...A.A.A.A.....Aa
    aAAA.AAA.A.AAA.A.AAA.A.A.A.AAA.Aa
    aA...........A.A...A.....A.A...Aa
    aA.AAAAA.AAAAA.A.A.A.A.A.A.A.A.Aa
    aA.A...........A.A.A.A.A.A.A.A.Aa
    aA.A.AAAAA.A.AAAAAAAAAAAAAAA.AAAa
    aA.A...A...A...A...A.A.A.......Aa
    aA.AAA.AAAAAAA.AAA.A.A.A.A.AAAAAa
    aA.A.A.......A...A.......A.A.A.Aa
    aA.A.AAAAA.A.AAA.AAA.AAA.AAA.A.Aa
    aA.....A...A...A.A.....A........a
    aAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAa
    aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
    ",
  );

  let mut empty_board = iter::repeat_n(0u32, field.length()).collect::<Vec<_>>();

  let trajectories =
    build_trajectories::<0, _, SmallVec<[_; 1]>>(&mut field, Player::Red, 67, &mut empty_board, &|| false);

  assert!(!trajectories.is_empty());
}

#[test]
#[ignore]
fn build_trajectories_maze_3() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    aAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
    a..A.A.....A.......A.......A...A...A.A...A
    aA.A.A.AAA.A.AAA.AAA.AAAAA.A.AAA.AAA.A.AAA
    aA.......A.....A...A.A.A.A.....A...A.A.A.A
    aA.AAA.AAA.AAA.A.A.AAA.A.A.AAAAA.A.A.A.A.A
    aA.A.A...A...A.A.A...A.......A...A...A...A
    aAAA.AAA.AAA.AAA.AAA.A.A.AAA.AAA.AAA.A.AAA
    aA.....A.A.A...A...A.A.A.A...A.A...A.A...A
    aAAA.A.A.A.A.A.A.A.A.A.AAAAA.A.A.AAAAAAA.A
    aA.A.A.A.A...A.A.A.A.A...A.............A.A
    aA.A.AAA.A.AAA.AAAAAAA.AAA.A.AAA.AAAAAAA.A
    aA.....A.A.A.....A.A.A.A...A.A...A.A.....A
    aAAA.AAAAAAAAA.AAA.A.AAAAAAA.AAA.A.A.AAAAA
    aA...A...A.....A...A...A.......A.......A.A
    aA.AAAAA.A.AAA.AAA.A.AAA.A.A.AAA.A.A.AAA.A
    aA.......A.A.A.A.A.A.A...A.A.A.A.A.A.A.A.A
    aA.AAA.AAAAA.A.A.A.A.AAA.A.AAA.AAAAA.A.A.A
    aA...A.A.....A...........A.......A...A...A
    aAAAAA.A.AAA.A.A.AAAAAAAAA.AAAAAAA.AAA.AAA
    aA.A.....A.A...A.......A.......A.A.A.A.A.A
    aA.A.A.AAA.AAAAA.AAAAAAA.AAAAAAA.A.A.A.A.A
    aA.A.A.....A.A.A.....A.A.A.....A.....A.A.A
    aA.AAAAAAA.A.A.AAA.AAA.AAAAA.AAA.AAAAA.A.A
    aA.A...A.A.....A.A...A.A...A...A.A.A.....A
    aA.A.AAA.AAAAA.A.A.AAA.AAA.AAA.A.A.AAA.AAA
    aA...A.....A.....A.A.A.......A...........A
    aAAA.AAA.AAA.AAA.A.A.A.AAA.A.AAAAA.A.AAAAA
    aA.............A.A...A...A.A.A.....A.....A
    aA.AAAAA.AAAAA.AAA.AAAAAAA.AAAAAAAAAAA.AAA
    aA...A...A.A.....A.A.......A...A.A...A.A.A
    aAAAAA.AAA.A.AAA.AAA.AAA.AAAAA.A.AAA.A.A.A
    aA.A...A.......A.A...A.....A.A.A.....A...A
    aA.A.A.AAAAAAAAA.A.A.A.A.A.A.A.AAA.AAAAAAA
    aA...A.........A...A.A.A.A.........A.A...A
    aAAA.A.AAA.AAAAAAA.AAAAAAAAA.AAA.AAA.AAA.A
    aA...A.A.A.A.......A.A.A.A...A.A.A.......A
    aAAAAAAA.AAA.A.AAAAA.A.A.A.AAA.A.AAA.AAA.A
    aA.........A.A.....A.A.A.....A.A.....A...A
    aA.A.AAAAA.A.AAAAA.A.A.AAAAA.A.A.A.AAA.A.A
    aA.A...A.....A.............A...A.A...A.A.A
    aAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA.A
    aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
    ",
  );

  let mut empty_board = iter::repeat_n(0u32, field.length()).collect::<Vec<_>>();

  let trajectories =
    build_trajectories::<0, _, SmallVec<[_; 1]>>(&mut field, Player::Red, 80, &mut empty_board, &|| false);

  assert!(!trajectories.is_empty());
}

#[test]
fn build_trajectories_from_1() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ........
    ..a..a..
    .AAaaAA.
    .aa..aa.
    ........
    ",
  );

  let mut empty_board = iter::repeat_n(0u32, field.length()).collect::<Vec<_>>();
  let mut marks = Vec::new();

  // the red dots are one group, so every black pair can be captured from any of them
  for (x, y) in [(2, 1), (3, 2), (5, 1), (4, 2)] {
    let pos = field.to_pos(x, y);
    for (inner, ring) in [
      (field.to_pos(1, 2), [field.to_pos(1, 1), field.to_pos(0, 2)]),
      (field.to_pos(6, 2), [field.to_pos(6, 1), field.to_pos(7, 2)]),
    ] {
      let trajectories = build_trajectories_from::<2, _, SmallVec<[_; 1]>>(
        &mut field,
        pos,
        &[inner],
        Player::Red,
        2,
        &mut empty_board,
        &mut marks,
        &|| false,
      );
      assert_eq!(trajectories.len(), 1);
      let mut points = trajectories[0].points.to_vec();
      points.sort();
      assert_eq!(points, ring);
      // the group stays marked
      assert_eq!(marks.len(), 8);
      for pos in marks.drain(..) {
        assert_eq!(empty_board[pos], 1);
        empty_board[pos] = 0;
      }
      assert!(empty_board.iter().all(|&mark| mark == 0));
    }
  }
}
