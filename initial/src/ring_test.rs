use crate::ring::{RING_MIN_SIDE, max_radius, ring, ring_fits};
use oppai_field::field::Field;
use oppai_field::player::Player;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

const SIZES: [(u32, u32); 6] = [(16, 16), (17, 17), (16, 30), (20, 20), (39, 32), (30, 40)];

/// The number of base moves: a cross starts with its 4 points making a 2x2
/// square, while the first 4 points of a triple cross lie on a line.
fn base_len(moves: &[(u32, u32)]) -> usize {
  let xs = moves[..4].iter().map(|&(x, _)| x);
  let ys = moves[..4].iter().map(|&(_, y)| y);
  let x_span = xs.clone().max().unwrap() - xs.min().unwrap();
  let y_span = ys.clone().max().unwrap() - ys.min().unwrap();
  if x_span == 1 && y_span == 1 { 4 } else { 8 }
}

struct Checked {
  ring_dots: usize,
  /// The average distance of the ring dots from the base center.
  ring_radius: f64,
  base_dot_captured: bool,
}

/// Replays the opening checking the rules that must always hold, and reports
/// the ones that only hold most of the time.
fn check(width: u32, height: u32, moves: &[(u32, u32)]) -> Checked {
  assert!(moves.len().is_multiple_of(2), "{width}x{height}: odd number of moves");
  let base_len = base_len(moves);
  assert!(moves.len() >= base_len);

  let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
  let mut field = Field::new_from_rng(width, height, &mut rng);
  let mut player = Player::Red;
  for &(x, y) in moves {
    assert!(x < width && y < height, "{width}x{height}: ({x}, {y}) is off the field");
    assert!(
      field.put_point(field.to_pos(x, y), player),
      "{width}x{height}: ({x}, {y}) is illegal"
    );
    player = player.next();
  }

  let cx = moves[..base_len].iter().map(|&(x, _)| f64::from(x)).sum::<f64>() / base_len as f64;
  let cy = moves[..base_len].iter().map(|&(_, y)| f64::from(y)).sum::<f64>() / base_len as f64;
  let distance = |(x, y): (u32, u32)| ((f64::from(x) - cx).powi(2) + (f64::from(y) - cy).powi(2)).sqrt();

  if moves.len() == base_len {
    return Checked {
      ring_dots: 0,
      ring_radius: 0.0,
      base_dot_captured: false,
    };
  }

  // The encircler puts its first ring dot as Red when its ring dot is the
  // farther one of the first pair.
  let first_pair = (moves[base_len], moves[base_len + 1]);
  let encircler_parity = if distance(first_pair.0) > distance(first_pair.1) {
    0
  } else {
    1
  };
  let ring = moves[base_len..]
    .iter()
    .skip(encircler_parity)
    .step_by(2)
    .copied()
    .collect::<Vec<_>>();
  let inner = moves[base_len..]
    .iter()
    .skip(1 - encircler_parity)
    .step_by(2)
    .copied()
    .collect::<Vec<_>>();

  for (i, &(x1, y1)) in ring.iter().enumerate() {
    for &(x2, y2) in &ring[i + 1..] {
      assert!(
        x1.abs_diff(x2) > 1 || y1.abs_diff(y2) > 1,
        "{width}x{height}: ring dots ({x1}, {y1}) and ({x2}, {y2}) touch"
      );
    }
  }

  // The capturer's dots stay well inside the ring, so it can't reach it.
  let min_ring = ring.iter().copied().map(distance).fold(f64::INFINITY, f64::min);
  let max_inner = inner.iter().copied().map(distance).fold(0.0, f64::max);
  assert!(
    min_ring - max_inner > 1.0,
    "{width}x{height}: the capturer comes {} close to the ring",
    min_ring - max_inner
  );

  // Nothing of the ring is captured.
  for &(x, y) in &ring {
    assert!(!field.cell(field.to_pos(x, y)).is_captured());
  }

  // The encircler's base dots are those of the player making the even moves
  // when the encircler moves first in a pair.
  let base_dot_captured = moves[..base_len]
    .iter()
    .skip(encircler_parity)
    .step_by(2)
    .any(|&(x, y)| field.cell(field.to_pos(x, y)).is_captured());

  Checked {
    ring_dots: ring.len(),
    ring_radius: ring.iter().copied().map(distance).sum::<f64>() / ring.len() as f64,
    base_dot_captured,
  }
}

#[test]
fn fits() {
  assert!(!ring_fits(RING_MIN_SIDE - 1, 40));
  assert!(!ring_fits(40, RING_MIN_SIDE - 1));
  for width in RING_MIN_SIDE..=64 {
    for height in RING_MIN_SIDE..=64 {
      assert!(ring_fits(width, height));
      assert!(max_radius(width, height) >= 6.0, "{width}x{height}");
    }
  }
  // A base at the center of 39x32 is 15.5 lines from the top and the bottom.
  assert_eq!(max_radius(39, 32), 14.5);
}

#[test]
fn rules() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  for (width, height) in SIZES {
    let games = 300;
    let mut captured = 0;
    let mut min_dots = usize::MAX;
    let mut max_dots = 0;
    let mut min_radius = f64::INFINITY;
    let mut max_radius_seen = 0.0f64;
    for _ in 0..games {
      let moves = ring(width, height, &mut rng);
      let checked = check(width, height, &moves);
      captured += usize::from(checked.base_dot_captured);
      min_dots = min_dots.min(checked.ring_dots);
      max_dots = max_dots.max(checked.ring_dots);
      min_radius = min_radius.min(checked.ring_radius);
      max_radius_seen = max_radius_seen.max(checked.ring_radius);
    }
    // The smallest ring of radius 6 at the widest spacing has 5 dots, and at
    // least half of them are put.
    assert!(min_dots >= 3, "{width}x{height}: a ring of {min_dots} dots");
    assert!(
      captured == games,
      "{width}x{height}: a base dot is captured in only {captured} of {games} openings"
    );
    // Radii cover the whole range, from the smallest to the largest the
    // field allows.
    let largest = max_radius(width, height);
    assert!(min_radius < 7.0, "{width}x{height}: the smallest ring is {min_radius}");
    assert!(
      max_radius_seen > largest - 1.0,
      "{width}x{height}: the largest ring is {max_radius_seen} of {largest}"
    );
    // Ring sizes vary a lot.
    assert!(
      max_dots >= 3 * min_dots,
      "{width}x{height}: rings of {min_dots} to {max_dots} dots"
    );
  }
}
