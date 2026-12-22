use crate::construct_field::construct_field;
use crate::field::{self, Field, Hash, Pos};
use crate::player::Player;
use crate::zobrist::Zobrist;
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::sync::Arc;

const SEED: u64 = 7;

/// The hash of the field computed from scratch, by the definition in the docs
/// of [`Field::hash`].
fn expected_hash(field: &Field) -> Hash {
  let length = field.length();
  let keys = &field.zobrist().hashes;
  let dot_key = |player: Player, pos: Pos| keys[length * player as usize + pos];
  let mut hash = field::score_hash(field.score(Player::Red));
  for pos in 0..length {
    let cell = field.cell(pos);
    if cell.is_put() && !cell.is_captured() {
      hash ^= dot_key(cell.get_player(), pos);
    }
  }
  let mut seen = vec![false; length];
  for start in 0..length {
    let Some(owner) = field.cell(start).get_owner() else {
      continue;
    };
    if seen[start] {
      continue;
    }
    seen[start] = true;
    let mut stack = vec![start];
    let (mut cells_hash, mut free, mut territory, mut buried_hash) = (0, 0, 0, 0);
    while let Some(pos) = stack.pop() {
      let cell = field.cell(pos);
      cells_hash ^= keys[length * 2 + pos];
      free += !cell.is_put() as u32;
      if cell.is_captured() {
        territory += 1;
      } else if field
        .directions(pos)
        .into_iter()
        .all(|neighbor| field.cell(neighbor).is_owner(owner))
      {
        // a buried dot
        territory += 1;
        buried_hash ^= dot_key(owner, pos);
      }
      for neighbor in field.directions(pos) {
        if !seen[neighbor] && field.cell(neighbor).is_owner(owner) {
          seen[neighbor] = true;
          stack.push(neighbor);
        }
      }
    }
    if territory > 0 {
      hash ^= field::area_term(cells_hash, free, owner, buried_hash);
    }
  }
  hash
}

/// Checks the hash kept by the field against the one computed from scratch.
fn check_hash(field: &Field) {
  assert_eq!(field.hash(), expected_hash(field));
}

/// Checks that the fields given by images in one class have the same hash, and
/// the ones in different classes have different hashes.
fn assert_hash_classes(classes: &[&[&str]]) {
  let hashes = classes
    .iter()
    .map(|class| {
      class
        .iter()
        .map(|image| {
          let field = construct_field(&mut Xoshiro256PlusPlus::seed_from_u64(SEED), image);
          check_hash(&field);
          field.hash()
        })
        .collect::<Vec<_>>()
    })
    .collect::<Vec<_>>();
  for (i, class) in hashes.iter().enumerate() {
    for (j, &hash) in class.iter().enumerate() {
      assert_eq!(hash, class[0], "class {i}, image {j}");
    }
    for (k, other) in hashes[..i].iter().enumerate() {
      assert_ne!(class[0], other[0], "classes {k} and {i}");
    }
  }
}

/// Inside a capture only the number of empty cells matters, not where the
/// captured and the own dots are.
#[test]
fn zobrist_positions_inside_capture() {
  assert_hash_classes(&[
    &[
      "
      .bbbbb.
      b.....b
      b.A.a.b
      b.....b
      .bbbbb.
      ",
      "
      .bbbbb.
      b...A.b
      b.....b
      ba....b
      .bbbbb.
      ",
    ],
    // two captured dots: a different score
    &["
      .bbbbb.
      b.....b
      b.A.A.b
      b.....b
      .bbbbb.
      "],
    // a captured dot instead of an empty cell: a different score
    &["
      .bbbbb.
      b.....b
      bAA.a.b
      b.....b
      .bbbbb.
      "],
    // an own dot instead of an empty cell: fewer empty cells
    &["
      .bbbbb.
      b.....b
      b.Aaa.b
      b.....b
      .bbbbb.
      "],
  ]);
}

/// An own dot next to the captured one is buried, so its position doesn't
/// matter even when it changes the shape of the ring.
#[test]
fn zobrist_own_dot_inside_capture() {
  assert_hash_classes(&[&[
    "
    .ab.
    aaAa
    .aa.
    ",
    "
    .ba.
    aAaa
    .aa.
    ",
  ]]);
}

/// The position of a nested capture inside a capture doesn't matter: its
/// chain is buried too.
#[test]
fn zobrist_nested_capture() {
  assert_hash_classes(&[&[
    "
    .bbbbbbb.
    b.......b
    b..a....b
    b.aAa.B.b
    b..a....b
    b.......b
    .bbbbbbb.
    ",
    "
    .bbbbbbb.
    b.......b
    b.......b
    b.B..a..b
    b...aAa.b
    b....a..b
    .bbbbbbb.
    ",
  ]]);
}

/// Captures of both players inside a capture don't matter either.
#[test]
fn zobrist_captures_inside_capture() {
  assert_hash_classes(&[&[
    "
    ..aaaaaa..
    .a......a.
    a..a..A..a
    a.aAaAaA.a
    a..b..C..a
    .a......a.
    ..aaadaa..
    ",
    "
    ..aaaaaa..
    .a......a.
    a..A..a..a
    a.AaAaAa.a
    a..B..c..a
    .a......a.
    ..aaadaa..
    ",
  ]]);
}

/// Capturing by closing a ring and by putting a dot into an empty base give
/// the same hash, and an own dot inside is buried either way.
#[test]
fn zobrist_empty_base_capture() {
  assert_hash_classes(&[
    &[
      // the black dot captured when the ring is closed
      "
      .bb.
      bAab
      .bb.
      ",
      // the black dot put into an empty base
      "
      .bb.
      bCab
      .bb.
      ",
    ],
    // an empty base is not a capture
    &["
      .bb.
      b.ab
      .bb.
      "],
  ]);
}

/// A recapture takes the captured area as a whole: where the recaptured dots
/// and the freed ones were doesn't matter, only the number of empty cells.
#[test]
fn zobrist_recapture() {
  assert_hash_classes(&[
    &[
      "
      .BBBBBBB.
      B.......B
      B..a....B
      B.aAa...B
      B..a....B
      B.......B
      .BBBBBBB.
      ",
      "
      .BBBBBBB.
      B.......B
      B.......B
      B....a..B
      B...aAa.B
      B....a..B
      .BBBBBBB.
      ",
    ],
    // one more recaptured dot instead of an empty cell
    &["
      .BBBBBBB.
      B.....a.B
      B..a....B
      B.aAa...B
      B..a....B
      B.......B
      .BBBBBBB.
      "],
  ]);
}

/// Two captures, one with an empty cell. Which one has it matters until they
/// are connected orthogonally.
#[test]
fn zobrist_bridge_merges_areas() {
  assert_hash_classes(&[
    // separated
    &["
      .aa...aa.
      aA.a.aAAa
      .aa...aa.
      "],
    &["
      .aa...aa.
      aAAa.a.Aa
      .aa...aa.
      "],
    // a diagonal connection doesn't merge
    &["
      .aa.a.aa.
      aA.a.aAAa
      .aa...aa.
      "],
    &["
      .aa.a.aa.
      aAAa.aA.a
      .aa...aa.
      "],
    &[
      // bridged before the captures
      "
      .aa...aa.
      aA.aaaAAa
      .aa...aa.
      ",
      "
      .aa...aa.
      aAAaaa.Aa
      .aa...aa.
      ",
      // bridged after the captures
      "
      .aa...aa.
      aA.abaAAa
      .aa...aa.
      ",
      "
      .aa...aa.
      aAAabaA.a
      .aa...aa.
      ",
    ],
  ]);
}

/// An area grown by a dot stays separate until the dot connects it.
#[test]
fn zobrist_grown_area_merges() {
  assert_hash_classes(&[
    &[
      // the left area grown by a dot, still separated
      "
      .aa....aa.
      aA.aa.aAAa
      .aa....aa.
      ",
      // grown by a dot after the capture
      "
      .aa....aa.
      aA.ab.aAAa
      .aa....aa.
      ",
    ],
    &["
      .aa....aa.
      aAAaa.a.Aa
      .aa....aa.
      "],
    &[
      // the grown area connected
      "
      .aa....aa.
      aA.aaaaAAa
      .aa....aa.
      ",
      "
      .aa....aa.
      aAAaaaa.Aa
      .aa....aa.
      ",
      // grown and connected after the captures, from either side
      "
      .aa....aa.
      aA.abcaAAa
      .aa....aa.
      ",
      "
      .aa....aa.
      aAAacbaA.a
      .aa....aa.
      ",
    ],
  ]);
}

/// The areas and the hash kept by the field match the ones computed from
/// scratch after every move and every undo of random games, with many
/// captures and recaptures.
#[test]
fn zobrist_random_games() {
  let width = 16;
  let height = 16;
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
  let zobrist = Arc::new(Zobrist::new(field::length(width, height) * 3, &mut rng));
  let mut moves = (0..field::length(width, height)).collect::<Vec<Pos>>();
  for _ in 0..50 {
    let mut field = Field::new(width, height, zobrist.clone());
    moves.shuffle(&mut rng);
    let mut player = Player::Red;
    for &pos in &moves {
      if field.is_putting_allowed(pos) {
        let hash = field.hash();
        field.put_point(pos, player);
        field.update_grounded();
        check_hash(&field);
        field.undo();
        check_hash(&field);
        assert_eq!(field.hash(), hash);
        field.put_point(pos, player);
        field.update_grounded();
        player = player.next();
      }
    }
    while field.undo() {
      check_hash(&field);
    }
    assert_eq!(field.hash(), 0);
  }
}
