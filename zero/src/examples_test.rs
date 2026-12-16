use crate::episode::{SidePosition, Visits};
use crate::examples::{
  ExampleGame, Examples, FUTURE_POSITION_MOVES, FUTURE_POSITIONS, TD_GAME_FRACTIONS, TD_SHORT_LOOKAHEAD, TD_VALUES,
  td_lookaheads, value_surprise,
};
use crate::field_features::SCORE_ONE_HOT_SIZE;
use crate::game_length::typical_game_length;
use ndarray::Axis;
use oppai_field::{
  construct_field::construct_field,
  field::{Field, length},
  player::Player,
  zobrist::Zobrist,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::sync::Arc;

fn game(values: [f64; 2]) -> ExampleGame {
  ExampleGame {
    width: 20,
    height: 20,
    moves: vec![(0, Player::Red), (1, Player::Black)],
    komi_x_2: 0,
    score: 1,
    visits: vec![
      Visits(Vec::new(), 1.0, 0.0, values[0], 0.0, Vec::new()),
      Visits(Vec::new(), 1.0, 0.0, values[1], 0.0, Vec::new()),
    ],
    played_out: true,
  }
}

// Each TD horizon blends the future turns' search values geometrically, with
// the remaining weight on the final result. The stored values are in the
// mover's perspective, so the second turn's value flips sign for Red.
#[test]
fn td_values_blend_search_values() {
  let game = game([0.5, -0.25]);
  let mut td_values = Vec::<f64>::new();
  Examples::td_values_to_vec(&game, 0, Player::Red, 1.0, &mut td_values);
  assert_eq!(td_values.len(), TD_VALUES * 2);

  for (i, lookahead) in td_lookaheads(400.0).into_iter().enumerate() {
    let now_factor = 1.0 / (1.0 + lookahead);
    let expected =
      now_factor * 0.5 + (1.0 - now_factor) * now_factor * 0.25 + (1.0 - now_factor) * (1.0 - now_factor) * 1.0;
    let expected_win = (1.0 + expected) / 2.0;
    assert!((td_values[2 * i] - expected_win).abs() < 1e-12);
    assert!((td_values[2 * i] + td_values[2 * i + 1] - 1.0).abs() < 1e-12);
  }

  // Shorter horizons weigh the near-term search value more, so with a current
  // value below the final result they sit further from the final result.
  assert!(td_values[0] > td_values[2 * (TD_VALUES - 1)]);
}

// The TD score horizons blend the score the game stood at on the coming turns
// the same way, with the remaining weight on the final score - so the shortest
// horizon says where the score is heading next while the longest is nearly the
// score the game ended at.
#[test]
fn td_scores_blend_the_coming_turns() {
  let area = 400.0;
  // Two points behind now, level next turn, and the game ends four points up.
  let turn_scores = [-2.0, 0.0];
  let final_score = 4.0;
  let mut td_scores = Vec::<f64>::new();
  Examples::td_scores_to_vec(area, &turn_scores, final_score, &mut td_scores);
  assert_eq!(td_scores.len(), TD_VALUES);

  for (i, lookahead) in td_lookaheads(area).into_iter().enumerate() {
    let now_factor = 1.0 / (1.0 + lookahead);
    let expected =
      now_factor * -2.0 + (1.0 - now_factor) * now_factor * 0.0 + (1.0 - now_factor) * (1.0 - now_factor) * final_score;
    assert!((td_scores[i] - expected).abs() < 1e-12);
  }

  // The shortest horizon leans on the turns at hand, so it sits furthest from
  // the final score; every horizon stays between the two.
  assert!(td_scores[TD_VALUES - 1] < td_scores[0]);
  assert!(td_scores.iter().all(|&score| (-2.0..=final_score).contains(&score)));
}

// The TD score target of a training row has to describe that row's own game,
// from the perspective of the player to move there and with the komi that player
// gets: a row of the winning side must see the score it is about to win by, and
// its opponent's rows the same score negated.
#[test]
fn batch_td_scores_follow_the_game_score() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  // Red closes a diamond around the black dot with its last move, so the score
  // stands at zero all game and only moves at the very end.
  let field = construct_field(
    &mut rng,
    "
    .a..
    bAcB
    .d.C
    ",
  );
  assert_eq!(field.score(Player::Red), 1, "the fixture should end in a capture");
  let (width, height) = (field.width(), field.height());
  // Red is a point up and gets one and a half more from the komi.
  let komi_x_2 = 3;
  let final_red_score = 2.5;

  let mut examples = Examples::default();
  let visits = (0..field.moves_count())
    .map(|_| Visits(Vec::new(), 1.0, 0.0, 0.0, 0.0, Vec::new()))
    .collect();
  examples.add(komi_x_2, visits, &field, false, false, &mut rng);

  let zobrist = Arc::new(Zobrist::new(length(width, height) * 3, &mut rng));
  let rows = examples.len();
  let batch = examples.batches::<f64>(zobrist.clone(), rows).next().unwrap();
  assert_eq!(batch.td_scores.dim(), (rows, TD_VALUES));

  for (row, example) in examples.examples.iter().enumerate() {
    let game = &examples.games[example.game];
    let player = game.moves[example.position].1;
    let komi = f64::from(if player == Player::Red { komi_x_2 } else { -komi_x_2 }) / 2.0;

    // The score the game stood at on this row's turn and on every turn after
    // it, in this row's perspective, derived from the moves rather than from
    // what the batch did with them.
    let mut replay = Field::new(game.width, game.height, zobrist.clone());
    let mut turn_scores = Vec::new();
    for (i, &(pos, move_player)) in game.moves.iter().enumerate() {
      if i >= example.position {
        turn_scores.push(f64::from(replay.score(player)) + komi);
      }
      assert!(replay.put_point(pos, move_player));
    }
    let final_score = f64::from(replay.score(player)) + komi;

    let mut expected = Vec::<f64>::new();
    Examples::td_scores_to_vec(
      f64::from(game.width * game.height),
      &turn_scores,
      final_score,
      &mut expected,
    );
    for (horizon, expected) in expected.into_iter().enumerate() {
      assert!((batch.td_scores[(row, horizon)] - expected).abs() < 1e-12);
      // The score never dips below the komi and ends at the final score, so
      // every horizon of every row sits between the two - positive for Red,
      // negated for Black.
      let score = batch.td_scores[(row, horizon)] * if player == Player::Red { 1.0 } else { -1.0 };
      assert!(
        score > 1.5 && score < final_red_score,
        "row {row} horizon {horizon}: got {score}"
      );
    }
  }
}

// Each future position is the board the given number of moves after the row's
// position, from the perspective of the player to move there, and the final
// board once that is past the end of the game.
#[test]
fn batch_future_positions_follow_the_game() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  let field = construct_field(
    &mut rng,
    "
    ..........
    .a........
    ..A.......
    ...b......
    ....B.....
    .....c....
    ......C...
    ..........
    ..........
    ..........
    ",
  );
  let (width, height) = (field.width(), field.height());

  let mut examples = Examples::default();
  let visits = (0..field.moves_count())
    .map(|_| Visits(Vec::new(), 1.0, 0.0, 0.0, 0.0, Vec::new()))
    .collect();
  examples.add(0, visits, &field, false, false, &mut rng);
  // Unrotated, so the expected planes can be read off the field directly.
  for example in &mut examples.examples {
    example.rotation = 0;
  }

  let zobrist = Arc::new(Zobrist::new(length(width, height) * 3, &mut rng));
  let rows = examples.len();
  let batch = examples.batches::<f64>(zobrist.clone(), rows).next().unwrap();
  assert_eq!(
    batch.future.dim(),
    (rows, FUTURE_POSITIONS, height as usize, width as usize)
  );

  let mut past_the_end = false;
  for (row, example) in examples.examples.iter().enumerate() {
    let game = &examples.games[example.game];
    let player = game.moves[example.position].1;
    for (horizon, &moves) in FUTURE_POSITION_MOVES.iter().enumerate() {
      let end = (example.position + moves).min(game.moves.len());
      past_the_end |= example.position + moves > game.moves.len();
      let mut replay = Field::new(game.width, game.height, zobrist.clone());
      for &(pos, move_player) in &game.moves[..end] {
        assert!(replay.put_point(pos, move_player));
      }
      for y in 0..height {
        for x in 0..width {
          let expected = match replay.cell(replay.to_pos(x, y)).get_players_point() {
            Some(p) if p == player => 1.0,
            Some(_) => -1.0,
            None => 0.0,
          };
          assert_eq!(
            batch.future[(row, horizon, y as usize, x as usize)],
            expected,
            "row {row} horizon {horizon} at ({x}, {y})"
          );
        }
      }
    }
  }
  assert!(past_the_end, "some future position should be past the end of the game");
}

// The grounded target is the grounded dots of the game's final position, by
// who owns them, from the perspective of the player to move. The last move
// grounds a red chain that is loose until then, so the target has to come
// from a replay that keeps grounding up to date, not from the dots grounded
// at the row's own position.
#[test]
fn batch_grounded_is_the_final_grounded_dots() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  let field = construct_field(
    &mut rng,
    "
    .......
    .A...B.
    ...a...
    .C.b.D.
    ...c...
    ...d.E.
    ...e...
    ",
  );
  let (width, height) = (field.width(), field.height());
  assert_eq!(field.non_grounded_red, 0);
  assert_eq!(field.non_grounded_black, 5);

  let mut examples = Examples::default();
  let visits = (0..field.moves_count())
    .map(|_| Visits(Vec::new(), 1.0, 0.0, 0.0, 0.0, Vec::new()))
    .collect();
  examples.add(0, visits, &field, false, false, &mut rng);
  // Unrotated, so the expected planes can be read off the field directly.
  for example in &mut examples.examples {
    example.rotation = 0;
  }

  let zobrist = Arc::new(Zobrist::new(length(width, height) * 3, &mut rng));
  let rows = examples.len();
  let batch = examples.batches::<f64>(zobrist, rows).next().unwrap();
  assert_eq!(batch.grounded.dim(), (rows, 2, height as usize, width as usize));

  for (row, example) in examples.examples.iter().enumerate() {
    let player = examples.games[example.game].moves[example.position].1;
    for (channel, owner) in [player, player.next()].into_iter().enumerate() {
      for y in 0..height {
        for x in 0..width {
          let cell = field.cell(field.to_pos(x, y));
          let expected = if cell.is_put() && cell.get_player() == owner {
            // Red's chain reaches the bottom edge with the last move, the
            // black dots never do.
            if owner == Player::Red { 1.0 } else { 0.0 }
          } else {
            0.0
          };
          assert_eq!(
            batch.grounded[(row, channel, y as usize, x as usize)],
            expected,
            "row {row} channel {channel} at ({x}, {y})"
          );
        }
      }
    }
  }
}

// The moves left target is the moves from the row's position to the end of
// the game, in typical games on the board.
#[test]
fn batch_moves_left_count_to_the_end() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  let field = construct_field(
    &mut rng,
    "
    .......
    .A...B.
    ...a...
    .C.b.D.
    ...c...
    ...d.E.
    ...e...
    ",
  );
  let (width, height) = (field.width(), field.height());
  let moves = field.moves_count();
  let mut examples = Examples::default();
  let visits = (0..moves)
    .map(|_| Visits(Vec::new(), 1.0, 0.0, 0.0, 0.0, Vec::new()))
    .collect();
  examples.add(0, visits, &field, false, false, &mut rng);

  let zobrist = Arc::new(Zobrist::new(length(width, height) * 3, &mut rng));
  let rows = examples.len();
  let batch = examples.batches::<f64>(zobrist, rows).next().unwrap();
  assert_eq!(batch.moves_left.dim(), rows);
  let typical = typical_game_length(f64::from(width * height));
  for (row, example) in examples.examples.iter().enumerate() {
    let expected = (moves - example.position) as f64 / typical;
    assert!((batch.moves_left[row] - expected).abs() < 1e-12, "row {row}");
    assert_eq!(batch.outcome_weights[row], 1.0);
  }
}

// The longer TD horizons are fractions of a typical game, the shortest a fixed
// number of turns, and they stay ordered longest first however small the
// board.
#[test]
fn td_lookaheads_scale_but_the_shortest() {
  // A typical game on 20x20 is a hundred moves.
  assert_eq!(typical_game_length(400.0), 100.0);
  assert_eq!(
    td_lookaheads(400.0),
    [
      TD_GAME_FRACTIONS[0] * 100.0,
      TD_GAME_FRACTIONS[1] * 100.0,
      TD_SHORT_LOOKAHEAD
    ]
  );
  let big = td_lookaheads(39.0 * 32.0);
  assert_eq!(big[0], TD_GAME_FRACTIONS[0] * typical_game_length(39.0 * 32.0));
  assert_eq!(big[TD_VALUES - 1], TD_SHORT_LOOKAHEAD);
  for area in [16.0, 100.0, 256.0, 400.0, 1600.0] {
    let lookaheads = td_lookaheads(area);
    assert!(lookaheads.windows(2).all(|w| w[0] >= w[1]), "{area}: {lookaheads:?}");
  }
}

// A position at the very end of a game has no coming turns to blend, so every
// horizon is the final score.
#[test]
fn td_scores_of_the_last_position_are_the_final_score() {
  let mut td_scores = Vec::<f64>::new();
  Examples::td_scores_to_vec(16.0, &[], -1.5, &mut td_scores);
  assert_eq!(td_scores, vec![-1.5; TD_VALUES]);
}

// The last position of a game has no reply, so its opponent policy target is
// all zeros - a zero target contributes no cross-entropy loss. Every other
// row's opponent target is the next turn's search distribution. A uniform
// fallback on the last row would train the opponent heads towards noise once
// per game.
#[test]
fn opponent_policy_of_the_last_position_is_zero() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  let field = construct_field(
    &mut rng,
    "
    aA..
    ....
    ",
  );
  let (width, height) = (field.width(), field.height());

  let mut examples = Examples::default();
  // Every recorded search put all of its weight on the move that was played.
  let visits = field
    .moves
    .iter()
    .map(|&pos| Visits(vec![(pos, 1.0)], 1.0, 0.0, 0.0, 0.0, Vec::new()))
    .collect();
  examples.add(0, visits, &field, false, false, &mut rng);

  let zobrist = Arc::new(Zobrist::new(length(width, height) * 3, &mut rng));
  let rows = examples.len();
  let batch = examples.batches::<f64>(zobrist, rows).next().unwrap();

  for (row, example) in examples.examples.iter().enumerate() {
    let sum = batch.opponent_policies.index_axis(Axis(0), row).sum();
    if example.position == examples.games[example.game].moves.len() - 1 {
      assert_eq!(sum, 0.0, "row {row}: the last position must have a zero target");
    } else {
      assert!((sum - 1.0).abs() < 1e-12, "row {row}: got {sum}");
    }
  }
}

// A row's q target carries, for every explored child of its position, the
// value and score the search settled on and the weight behind them - and
// nothing else: rows recorded without q values (old data) stay all zero
// weight and so out of the loss. Rotation moves the entries around, so the
// planes are checked through their rotation-invariant sums.
#[test]
fn batch_q_values_follow_the_search() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  let field = construct_field(
    &mut rng,
    "
    aA..
    ....
    ",
  );
  let (width, height) = (field.width(), field.height());

  let mut examples = Examples::default();
  // The first search explored two replies; the second recorded no q values.
  let visits = vec![
    Visits(
      vec![(field.moves[0], 1.0)],
      1.0,
      0.0,
      0.0,
      0.0,
      vec![(field.moves[0], 2.0, 0.5, 1.5), (field.moves[1], 1.0, -0.25, -3.0)],
    ),
    Visits(vec![(field.moves[1], 1.0)], 1.0, 0.0, 0.0, 0.0, Vec::new()),
  ];
  examples.add(0, visits, &field, false, false, &mut rng);

  let zobrist = Arc::new(Zobrist::new(length(width, height) * 3, &mut rng));
  let rows = examples.len();
  let batch = examples.batches::<f64>(zobrist, rows).next().unwrap();
  assert_eq!(batch.q_values.dim(), (rows, 3, height as usize, width as usize));

  for (row, example) in examples.examples.iter().enumerate() {
    let qs = batch.q_values.index_axis(Axis(0), row);
    let q_sum = qs.index_axis(Axis(0), 0).sum();
    let score_sum = qs.index_axis(Axis(0), 1).sum();
    let weight_sum = qs.index_axis(Axis(0), 2).sum();
    if example.position == 0 {
      assert!((q_sum - 0.25).abs() < 1e-12, "row {row}: got {q_sum}");
      assert!((score_sum + 1.5).abs() < 1e-12, "row {row}: got {score_sum}");
      assert!((weight_sum - 3.0).abs() < 1e-12, "row {row}: got {weight_sum}");
    } else {
      assert_eq!(q_sum, 0.0, "row {row}");
      assert_eq!(score_sum, 0.0, "row {row}");
      assert_eq!(weight_sum, 0.0, "row {row}");
    }
  }
}

// Every copy of a position is written once, under a random symmetry, instead of
// once under each of them; the symmetries a rectangle cannot fit transposed are
// never drawn for it.
#[test]
fn each_copy_goes_under_one_random_symmetry() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  let field = construct_field(
    &mut rng,
    "
    aA..
    ....
    ",
  );

  let mut examples = Examples::default();
  let games = 64;
  for _ in 0..games {
    let visits = field
      .moves
      .iter()
      .map(|&pos| Visits(vec![(pos, 1.0)], 1.0, 0.0, 0.0, 0.0, Vec::new()))
      .collect();
    examples.add(0, visits, &field, false, false, &mut rng);
  }

  assert_eq!(examples.len(), games * field.moves.len());
  let rotations = examples
    .examples
    .iter()
    .map(|example| example.rotation)
    .collect::<std::collections::HashSet<_>>();
  assert_eq!(rotations, (0..oppai_rotate::rotate::MIRRORS).collect());
}

// The validation set is a fixed part of the games: a game falls on the same side
// every time it is asked about, and about the asked fraction of games is held
// out.
#[test]
fn validation_games_are_a_stable_fraction() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  let mut field = Field::new_from_rng(8, 8, &mut rng);
  let mut held_out = 0;
  let games = 2000;
  for game in 0..games as u32 {
    field.clear();
    // Different games: no two place the same pair of dots.
    let red = game % 64;
    let black = (red + 1 + game / 64) % 64;
    assert!(field.put_point(field.to_pos(red % 8, red / 8), Player::Red));
    assert!(field.put_point(field.to_pos(black % 8, black / 8), Player::Black));
    let komi_x_2 = (game % 3) as i32 - 1;
    let validation = crate::examples::is_validation_game(&field, komi_x_2, 0.05);
    assert_eq!(validation, crate::examples::is_validation_game(&field, komi_x_2, 0.05));
    assert!(!crate::examples::is_validation_game(&field, komi_x_2, 0.0));
    assert!(crate::examples::is_validation_game(&field, komi_x_2, 1.0));
    held_out += usize::from(validation);
  }
  assert!((50..=150).contains(&held_out), "held out {held_out} of {games}");
}

// Grouped by size, every batch holds boards of one size and is padded to
// nothing larger, while no example is lost or repeated.
#[test]
fn grouped_batches_hold_one_board_size() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  let small = construct_field(
    &mut rng,
    "
    .a..
    bAcB
    .d.C
    ",
  );
  let large = construct_field(
    &mut rng,
    "
    .a....
    bAcB..
    .d.C..
    ......
    ",
  );
  let mut examples = Examples::default();
  for field in [&small, &large, &small, &large, &small, &large] {
    let visits = (0..field.moves_count())
      .map(|_| Visits(Vec::new(), 1.0, 0.0, 0.0, 0.0, Vec::new()))
      .collect();
    // Mirrors only, so that each board keeps its sides.
    examples.add(0, visits, field, false, false, &mut rng);
  }
  // Every game makes one example per move, so each board size fills whole
  // batches of a game's length.
  let size = small.moves_count();
  let key = |examples: &Examples| {
    let mut key = examples
      .examples
      .iter()
      .map(|example| (example.game, example.position, example.rotation))
      .collect::<Vec<_>>();
    key.sort();
    key
  };
  let before = key(&examples);

  examples.shuffle(&mut rng);
  examples.group_by_size(size, &mut rng);

  assert_eq!(key(&examples), before);
  let zobrist = Arc::new(Zobrist::new(length(6, 4) * 3, &mut rng));
  let mut canvases = Vec::new();
  for (batch, chunk) in examples
    .batches::<f64>(zobrist, size)
    .zip(examples.examples.chunks(size))
  {
    let (_, _, height, width) = batch.inputs.dim();
    for example in chunk {
      let game = &examples.games[example.game];
      assert_eq!((game.width, game.height), (width as u32, height as u32));
    }
    canvases.push((width, height));
  }
  canvases.sort();
  assert_eq!(canvases, vec![(4, 3), (4, 3), (4, 3), (6, 4), (6, 4), (6, 4)]);
}

// A side position's row is the position before the last move of its side line,
// reached through the game's moves up to the branch. Nothing was played out
// from it, so its value and every TD horizon are the value of its search, and
// the targets of the game's end are zero and weigh nothing - while the rows of
// the game itself keep their full weight.
#[test]
fn side_positions_learn_from_their_own_search() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  let field = construct_field(
    &mut rng,
    "
    aA..
    ....
    ",
  );
  let (width, height) = (field.width(), field.height());
  let main_moves = field.colored_moves().collect::<Vec<_>>();
  let (first, side_player) = (main_moves[0], main_moves[1].1);

  let mut examples = Examples::default();
  let visits = field
    .moves
    .iter()
    .map(|&pos| Visits(vec![(pos, 1.0)], 1.0, 0.0, 0.0, 0.0, Vec::new()))
    .collect();
  examples.add(0, visits, &field, false, false, &mut rng);
  let game_rows = examples.len();

  // After the first move, the side line answers with a move of its own, and
  // the search of the position after it chose the reply.
  let side_move = field.to_pos(1, 1);
  let reply = field.to_pos(2, 1);
  let side = SidePosition {
    branch: 1,
    player: side_player,
    moves: vec![side_move, reply],
    visits: Visits(
      vec![(reply, 3.0), (field.to_pos(3, 1), 1.0)],
      1.0,
      0.0,
      0.5,
      0.0,
      Vec::new(),
    ),
  };
  examples.add_side_position(0, side, &field, false, &mut rng);
  assert_eq!(examples.len(), game_rows + 1);
  let side_game = examples.games.last().unwrap();
  assert!(!side_game.played_out);
  assert_eq!(
    side_game.moves,
    vec![first, (side_move, side_player), (reply, side_player.next())]
  );
  let side_example = examples.examples.last().unwrap();
  assert_eq!(side_example.position, 2);

  let zobrist = Arc::new(Zobrist::new(length(width, height) * 3, &mut rng));
  let rows = examples.len();
  let batch = examples.batches::<f64>(zobrist, rows).next().unwrap();
  for row in 0..game_rows {
    assert_eq!(batch.outcome_weights[row], 1.0);
  }
  let row = rows - 1;
  assert_eq!(batch.outcome_weights[row], 0.0);
  assert_eq!(batch.values.index_axis(Axis(0), row).to_vec(), vec![0.75, 0.25]);
  for horizon in 0..TD_VALUES {
    assert!((batch.td_values[(row, horizon, 0)] - 0.75).abs() < 1e-12);
    assert!((batch.td_values[(row, horizon, 1)] - 0.25).abs() < 1e-12);
    assert_eq!(batch.td_scores[(row, horizon)], 0.0);
  }
  assert_eq!(batch.scores.index_axis(Axis(0), row).len(), SCORE_ONE_HOT_SIZE);
  assert!(batch.scores.index_axis(Axis(0), row).iter().all(|&v| v == 0.0));
  assert!(batch.captured.index_axis(Axis(0), row).iter().all(|&v| v == 0.0));
  assert!(batch.grounded.index_axis(Axis(0), row).iter().all(|&v| v == 0.0));
  assert!(batch.future.index_axis(Axis(0), row).iter().all(|&v| v == 0.0));
  assert_eq!(batch.moves_left[row], 0.0);
  assert_eq!(batch.opponent_policies.index_axis(Axis(0), row).sum(), 0.0);
  assert!((batch.policies.index_axis(Axis(0), row).sum() - 1.0).abs() < 1e-12);
  assert!(
    (batch
      .policies
      .index_axis(Axis(0), row)
      .iter()
      .fold(0.0f64, |a, &b| a.max(b))
      - 0.75)
      .abs()
      < 1e-12
  );
}

// A raw value rounded a hair past a certain result is read as that result:
// the surprise stays a number, and the one of a certain result is the same as
// it would be at exactly that result.
#[test]
fn value_surprise_of_a_value_past_the_range() {
  for (target, predicted) in [(0.5, 1.0 + 1e-7), (0.5, -1.0 - 1e-7), (1.0 + 1e-7, 0.3)] {
    let surprise = value_surprise(target, predicted);
    assert!(surprise.is_finite(), "{target} {predicted}");
    assert_eq!(
      surprise,
      value_surprise(target.clamp(-1.0, 1.0), predicted.clamp(-1.0, 1.0))
    );
  }
  assert_eq!(value_surprise(1.0 + 1e-7, 1.0 + 1e-7), 0.0);
}
