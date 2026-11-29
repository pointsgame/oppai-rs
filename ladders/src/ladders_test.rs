use std::collections::HashSet;

use crate::ladders::{ladder_starts, ladders};
use oppai_common::trajectory::{Trajectory, build_trajectories};
use oppai_field::construct_field::construct_field;
use oppai_field::field::{Field, NonZeroPos, Pos};
use oppai_field::player::Player;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

const SEED: u64 = 7;

/// The inputs of [`ladder_starts`] for `player`: its trajectories of one and
/// two points and the defender's immediate captures.
fn root(field: &mut Field, player: Player) -> (Vec<Trajectory<2>>, Vec<Pos>) {
  let mut empty_board = vec![0; field.length()];
  let trajectories = build_trajectories(field, player, 2, &mut empty_board, &|| false);
  let counters = build_trajectories::<1, _, Vec<_>>(field, player.next(), 1, &mut empty_board, &|| false)
    .into_iter()
    .map(|trajectory| trajectory.points[0])
    .collect();
  (trajectories, counters)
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, None);
  assert_eq!(score, 0);
  assert_eq!(depth, 0);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, NonZeroPos::new(field.to_pos(3, 3)));
  assert_eq!(score, 3);
  assert_eq!(depth, 5);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(
    starts.into_iter().collect::<HashSet<_>>(),
    HashSet::from([field.to_pos(3, 3)])
  );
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, NonZeroPos::new(field.to_pos(2, 4)));
  assert_eq!(score, 2);
  assert_eq!(depth, 6);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(
    starts.into_iter().collect::<HashSet<_>>(),
    HashSet::from([field.to_pos(2, 4)])
  );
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, NonZeroPos::new(field.to_pos(2, 4)));
  assert_eq!(score, 2);
  assert_eq!(depth, 7);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(
    starts.into_iter().collect::<HashSet<_>>(),
    HashSet::from([field.to_pos(2, 4)])
  );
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, NonZeroPos::new(field.to_pos(2, 4)));
  assert_eq!(score, 2);
  assert_eq!(depth, 8);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(
    starts.into_iter().collect::<HashSet<_>>(),
    HashSet::from([field.to_pos(2, 4)])
  );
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, NonZeroPos::new(field.to_pos(2, 6)));
  assert_eq!(score, 2);
  // the longest line the defender can force for the same score
  assert_eq!(depth, 9);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(
    starts.into_iter().collect::<HashSet<_>>(),
    HashSet::from([field.to_pos(2, 6)])
  );
}

#[test]
fn ladders_side_capture_2() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ..............
    ..............
    ............a.
    ..............
    ..............
    ..............
    .....aa.......
    .aa.aAAA......
    .AA..AAa......
    .aa.aAa.......
    .....a........
    ..............
    ",
  );

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, NonZeroPos::new(field.to_pos(3, 8)));
  assert_eq!(score, 2);
  assert_eq!(depth, 10);

  // The attacked points escape to the edge at 0:8 where they can't be
  // enclosed; the long line captures other points, so it isn't a ladder.
  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, NonZeroPos::new(field.to_pos(2, 4)));
  assert_eq!(score, 2);
  assert_eq!(depth, 9);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(
    starts.into_iter().collect::<HashSet<_>>(),
    HashSet::from([field.to_pos(2, 4)])
  );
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, NonZeroPos::new(field.to_pos(2, 3)));
  assert_eq!(score, 2);
  assert_eq!(depth, 13);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(
    starts.into_iter().collect::<HashSet<_>>(),
    HashSet::from([field.to_pos(2, 3)])
  );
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, None);
  assert_eq!(score, 0);
  assert_eq!(depth, 0);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
}

#[test]
fn ladders_fork() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ......
    .aa...
    .AA...
    .aaAa.
    ......
    ",
  );

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, NonZeroPos::new(field.to_pos(3, 2)));
  assert_eq!(score, 1);
  assert_eq!(depth, 1);

  // A fork isn't a ladder: black saves the group of its choice by blocking its
  // threat, so neither group is captured whatever black does.
  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
}

#[test]
fn ladders_fork_deep() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ..a...
    ..A...
    .a....
    .aAAa.
    ..aa..
    ",
  );

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, NonZeroPos::new(field.to_pos(2, 2)));
  assert_eq!(score, 1);
  assert_eq!(depth, 2);

  // The line captures the lone black point at 2:1 rather than the attacked
  // ones, which escape, so it isn't a ladder of them.
  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, None);
  assert_eq!(score, 0);
  assert_eq!(depth, 0);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, None);
  assert_eq!(score, 0);
  assert_eq!(depth, 0);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);
  assert_eq!(pos, None);
  assert_eq!(score, 0);
  assert_eq!(depth, 0);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);
  assert_eq!(pos, None);
  assert_eq!(score, 0);
  assert_eq!(depth, 0);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);
  assert_eq!(pos, None);
  assert_eq!(score, 0);
  assert_eq!(depth, 0);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, None);
  assert_eq!(score, 0);
  assert_eq!(depth, 0);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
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

  let (_, score, _) = ladders(&mut field, Player::Red, &|| false);
  assert_eq!(score, 7);

  // 4:4, 4:6 and 6:6 also start capturing trajectories, but black 4:5
  // captures the red point at 5:5 which is a part of the red ring. 5:3 and
  // 7:5 capture their targets only with nets closing away from the escaped
  // black points, which the solver doesn't search.
  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);
  assert_eq!(pos, NonZeroPos::new(field.to_pos(6, 6)));
  assert_eq!(score, 3);
  assert_eq!(depth, 2);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(
    starts.into_iter().collect::<HashSet<_>>(),
    HashSet::from([field.to_pos(6, 6)])
  );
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

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, NonZeroPos::new(field.to_pos(3, 3)));
  assert_eq!(score, 3);
  assert_eq!(depth, 5);

  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(
    starts.into_iter().collect::<HashSet<_>>(),
    HashSet::from([field.to_pos(3, 3), field.to_pos(12, 3)])
  );
}

// Red threatens 6:9 or 7:9 capturing 5:9 and 5:10. Black 3:9 captures 4:9 and
// 4:10 right away and removes the threat since they are a part of the red
// ring. Black 2:9 starts a ladder that needs red to block at 2:8, but red
// captures with 6:9 instead, breaking the black ring.
#[test]
fn ladders_counter_capture() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    ............
    ............
    ....b.......
    ..bbbB......
    ..BbBB......
    ...Ba.B.....
    ...BaBaB....
    ...BBbBbb...
    ....Bbbb.b..
    ....bB..b...
    ...BbBbBB...
    ....Bb......
    ............
    ............
    ",
  );
  let current = field.score(Player::Black);

  let (pos, score, depth) = ladders(&mut field, Player::Black, &|| false);
  assert_eq!(pos, NonZeroPos::new(field.to_pos(3, 9)));
  assert_eq!(score, current + 2);
  assert_eq!(depth, 0);

  // 3:9 captures at once, so it doesn't start a ladder.
  let (trajectories, counters) = root(&mut field, Player::Black);
  let starts = ladder_starts(&mut field, Player::Black, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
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
  let current = field.score(Player::Black);

  let (pos, score, depth) = ladders(&mut field, Player::Black, &|| false);
  assert_eq!(pos, None);
  assert_eq!(score, current);
  assert_eq!(depth, 0);

  let (trajectories, counters) = root(&mut field, Player::Black);
  let starts = ladder_starts(&mut field, Player::Black, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
}

// Red 3:2 threatens two captures at once. Black can capture the unrelated
// red points at 9:2 and 10:2 with 10:3 instead of answering, but that doesn't
// disturb the red capture, so the ladder still works.
#[test]
fn ladders_unrelated_counter_capture() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .............
    .aa......AA..
    .AA.....AaaA.
    .aaAa....A...
    .............
    ",
  );

  let (pos, score, depth) = ladders(&mut field, Player::Red, &|| false);

  assert_eq!(pos, NonZeroPos::new(field.to_pos(3, 2)));
  assert_eq!(score, 1);
  assert_eq!(depth, 1);

  // The double threat is a fork, which isn't a ladder of either group.
  let (trajectories, counters) = root(&mut field, Player::Red);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
}

// Black le threatens three captures, and red jf captures a black point
// removing all of them. Then black kd threatens both md and a wide net at lh
// around the whole red chain, so le starts a working ladder, and so do kd and
// lh. But every one of them goes on with a wide net closing away from the
// escaped red point, and the solver continues a chase only next to the
// escape, so it misses them. Searching the nets would mean walking the whole
// wall at every step of long ladders.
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

  let (trajectories, counters) = root(&mut field, Player::Black);
  let starts = ladder_starts(&mut field, Player::Black, &trajectories, &counters, &|| false);
  assert_eq!(starts.into_iter().collect::<HashSet<_>>(), HashSet::new());
}

// The ladder of `ladders_capture_1` with black able to capture the red points
// at 11:5 and 12:5 with 12:6. The capture is far from the chase and doesn't
// disturb any of the red threats, so it doesn't save the chased points.
#[test]
fn ladders_unrelated_counter_capture_ladder() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let mut field = construct_field(
    &mut rng,
    "
    .................
    ......a..........
    .................
    .................
    ..aA.......AA....
    .aAAa.....AaaA...
    ..aa.......A.....
    .................
    ",
  );

  let (trajectories, counters) = root(&mut field, Player::Red);
  assert_eq!(counters, vec![field.to_pos(12, 6)]);
  let starts = ladder_starts(&mut field, Player::Red, &trajectories, &counters, &|| false);
  assert_eq!(
    starts.into_iter().collect::<HashSet<_>>(),
    HashSet::from([field.to_pos(3, 3)])
  );
}
