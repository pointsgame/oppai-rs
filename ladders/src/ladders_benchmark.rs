#[macro_use]
extern crate criterion;

use criterion::Criterion;
use oppai_common::trajectory::{Trajectory, build_trajectories};
use oppai_field::construct_field::{construct_field, construct_moves};
use oppai_field::field::{Field, to_xy};
use oppai_field::player::Player;
use oppai_ladders::ladders::Search;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::hint::black_box;

const SEED: u64 = 7;

fn trajectories(field: &mut Field, player: Player) -> (Vec<Trajectory<2>>, Vec<Trajectory<2>>) {
  let mut empty_board = vec![0; field.length()];
  let trajectories = build_trajectories(field, player, 2, &mut empty_board, &|| false);
  let enemy_trajectories = build_trajectories(field, player.next(), 2, &mut empty_board, &|| false);
  (trajectories, enemy_trajectories)
}

fn ladders_long(c: &mut Criterion) {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let (width, _, moves) = construct_moves(
    "
    ..aa..
    .aAAa.
    ..aA..
    ......
    ",
  );
  let mut field = Field::new_from_rng(256, 256, &mut rng);
  for (player, pos) in moves {
    let (x, y) = to_xy(width + 1, pos);
    let pos = field.to_pos(x, y);
    field.put_point(pos, player);
  }
  field.put_point(field.to_pos(252, 252), Player::Red);

  let (trajectories, enemy_trajectories) = trajectories(&mut field, Player::Red);

  let mut search = Search::new(field.length());

  c.bench_function("ladders_long", |bencher| {
    bencher.iter(|| {
      let mut count = 0;
      search.ladders(
        black_box(&mut field),
        Player::Red,
        &trajectories,
        &enemy_trajectories,
        &|| false,
        |pos, _| {
          black_box(pos);
          count += 1;
        },
      );
      count
    })
  });
}

fn ladders_rotate(c: &mut Criterion) {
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

  let (trajectories, enemy_trajectories) = trajectories(&mut field, Player::Red);

  let mut search = Search::new(field.length());

  c.bench_function("ladders_rotate", |bencher| {
    bencher.iter(|| {
      let mut count = 0;
      search.ladders(
        black_box(&mut field),
        Player::Red,
        &trajectories,
        &enemy_trajectories,
        &|| false,
        |pos, _| {
          black_box(pos);
          count += 1;
        },
      );
      count
    })
  });
}

criterion_group!(bench, ladders_rotate, ladders_long);
criterion_main!(bench);
