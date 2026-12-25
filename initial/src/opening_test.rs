use crate::opening::{
  Distance, SHORTEST_OPENING_MOVES, centered, cross, opening, quadruple_cross, quadruple_cross_fits, triple_cross,
  try_quadruple_cross, two_dots,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::collections::HashSet;

type Pattern = fn(u32, u32, &mut Xoshiro256PlusPlus) -> Vec<(u32, u32)>;

/// All the cells the pattern can occupy on a field of the given size.
fn occupied(width: u32, height: u32, pattern: Pattern) -> HashSet<(u32, u32)> {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  let mut result = HashSet::new();

  for _ in 0..100_000 {
    let moves = pattern(width, height, &mut rng);
    assert!(!moves.is_empty());
    for (x, y) in moves {
      assert!(x < width && y < height);
      result.insert((x, y));
    }
  }

  result
}

#[test]
fn symmetrical() {
  for (width, height) in [(10, 10), (11, 11), (10, 11), (39, 32), (30, 40)] {
    let cells = occupied(width, height, opening);
    for &(x, y) in &cells {
      assert!(
        cells.contains(&(width - 1 - x, y)),
        "{width}x{height}: ({x}, {y}) has no horizontal mirror"
      );
      assert!(
        cells.contains(&(x, height - 1 - y)),
        "{width}x{height}: ({x}, {y}) has no vertical mirror"
      );
    }
  }
}

#[test]
fn deviation() {
  for ((width, height), pattern) in [(10, 10), (11, 11), (10, 11), (39, 32), (30, 40)]
    .into_iter()
    .flat_map(|size| {
      [
        (size, cross as Pattern),
        (size, triple_cross as Pattern),
        (size, two_dots as Pattern),
      ]
    })
  {
    let cells = occupied(width, height, pattern);
    // A sixth of the field size in either direction from the center, the size
    // of the biggest pattern (4) and one more cell for the odd free space.
    let x_spread = 2 * (width / 6) + 4 + 1;
    let y_spread = 2 * (height / 6) + 4 + 1;
    let min_x = cells.iter().map(|&(x, _)| x).min().unwrap();
    let max_x = cells.iter().map(|&(x, _)| x).max().unwrap();
    let min_y = cells.iter().map(|&(_, y)| y).min().unwrap();
    let max_y = cells.iter().map(|&(_, y)| y).max().unwrap();
    assert!(max_x - min_x + 1 <= x_spread, "{width}x{height}: {min_x}..={max_x}");
    assert!(max_y - min_y + 1 <= y_spread, "{width}x{height}: {min_y}..={max_y}");
  }
}

const DISTANCES: [Distance; 2] = [Distance::KingSteps, Distance::Manhattan];

fn king_steps_quadruple_cross(width: u32, height: u32, rng: &mut Xoshiro256PlusPlus) -> Vec<(u32, u32)> {
  quadruple_cross(width, height, Distance::KingSteps, rng)
}

fn manhattan_quadruple_cross(width: u32, height: u32, rng: &mut Xoshiro256PlusPlus) -> Vec<(u32, u32)> {
  quadruple_cross(width, height, Distance::Manhattan, rng)
}

#[test]
fn quadruple_cross_symmetrical() {
  for (width, height, pattern) in [
    (18, 18, king_steps_quadruple_cross as Pattern),
    (19, 18, king_steps_quadruple_cross as Pattern),
    (39, 32, king_steps_quadruple_cross as Pattern),
    (30, 40, king_steps_quadruple_cross as Pattern),
    (29, 29, manhattan_quadruple_cross as Pattern),
    (30, 29, manhattan_quadruple_cross as Pattern),
    (39, 32, manhattan_quadruple_cross as Pattern),
  ] {
    let cells = occupied(width, height, pattern);
    for &(x, y) in &cells {
      assert!(
        cells.contains(&(width - 1 - x, y)),
        "{width}x{height}: ({x}, {y}) has no horizontal mirror"
      );
      assert!(
        cells.contains(&(x, height - 1 - y)),
        "{width}x{height}: ({x}, {y}) has no vertical mirror"
      );
    }
  }
}

#[test]
fn quadruple_cross_size_limits() {
  for distance in DISTANCES {
    let min = distance.min_side();
    assert!(!quadruple_cross_fits(min - 1, min - 1, distance), "{distance:?}");
    assert!(!quadruple_cross_fits(min - 1, min + 10, distance), "{distance:?}");
    assert!(quadruple_cross_fits(min, min, distance), "{distance:?}");
    assert!(quadruple_cross_fits(min, 2 * min, distance), "{distance:?}");
    assert!(!quadruple_cross_fits(min, 2 * min + 1, distance), "{distance:?}");
    assert!(quadruple_cross_fits(39, 32, distance), "{distance:?}");
  }

  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  for _ in 0..10_000 {
    assert!(opening(17, 17, &mut rng).len() < 16);
  }
}

/// Checks the rules from the `quadruple_cross` documentation directly, in
/// floating point and on cross centers, independently of the integer
/// arithmetic used for sampling.
fn check_quadruple_cross(width: u32, height: u32, distance: Distance, moves: &[(u32, u32)]) {
  assert_eq!(moves.len(), 16);
  assert_eq!(moves.iter().collect::<HashSet<_>>().len(), 16);

  let (w, h) = (width as f64, height as f64);
  let scale = (w * h).sqrt();
  let mut centers = Vec::new();
  for cross in moves.chunks(4) {
    let min_x = cross.iter().map(|&(x, _)| x).min().unwrap();
    let min_y = cross.iter().map(|&(_, y)| y).min().unwrap();
    // A 2x2 square with the first player on one diagonal and the second on the
    // other one. Moves alternate between the players.
    for (i, &(x, y)) in cross.iter().enumerate() {
      assert!(x - min_x <= 1 && y - min_y <= 1, "{cross:?}");
      let diagonal = (x - min_x) == (y - min_y);
      let first_diagonal = (cross[0].0 - min_x) == (cross[0].1 - min_y);
      assert_eq!(diagonal == first_diagonal, i % 2 == 0, "{cross:?}");
      // Edge margin.
      assert!(
        x >= width / 4 && x <= width - 1 - width / 4,
        "{width}x{height}: {cross:?}"
      );
      assert!(
        y >= height / 4 && y <= height - 1 - height / 4,
        "{width}x{height}: {cross:?}"
      );
    }
    centers.push((min_x as f64 + 0.5, min_y as f64 + 0.5));
  }

  // Center.
  let mean_x = centers.iter().map(|c| c.0).sum::<f64>() / 4.0;
  let mean_y = centers.iter().map(|c| c.1).sum::<f64>() / 4.0;
  assert!(
    (mean_x - (w - 1.0) / 2.0).abs() <= 0.08 * w + 1e-9,
    "{width}x{height}: {centers:?}"
  );
  assert!(
    (mean_y - (h - 1.0) / 2.0).abs() <= 0.08 * h + 1e-9,
    "{width}x{height}: {centers:?}"
  );

  // Separation and spread.
  let (separation, min_spread, max_spread) = match distance {
    Distance::KingSteps => (0.225, 0.36, 0.54),
    Distance::Manhattan => (0.28, 0.58, 0.78),
  };
  let mut max_distance: f64 = 0.0;
  for i in 0..4 {
    for j in i + 1..4 {
      let dx = (centers[i].0 - centers[j].0).abs();
      let dy = (centers[i].1 - centers[j].1).abs();
      let d = match distance {
        Distance::KingSteps => dx.max(dy),
        Distance::Manhattan => dx + dy,
      };
      assert!(d >= separation * scale - 1e-9, "{width}x{height}: {centers:?}");
      max_distance = max_distance.max(d);
    }
  }
  assert!(
    max_distance >= min_spread * scale - 1e-9,
    "{width}x{height}: {centers:?}"
  );
  assert!(
    max_distance <= max_spread * scale + 1e-9,
    "{width}x{height}: {centers:?}"
  );
}

#[test]
fn quadruple_cross_rules() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  for (width, height) in [
    (18, 18),
    (19, 23),
    (20, 20),
    (24, 18),
    (36, 18),
    (39, 32),
    (32, 39),
    (50, 50),
    (60, 30),
  ] {
    for _ in 0..1000 {
      check_quadruple_cross(
        width,
        height,
        Distance::KingSteps,
        &quadruple_cross(width, height, Distance::KingSteps, &mut rng),
      );
    }
  }
}

#[test]
fn quadruple_cross_manhattan_rules() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  for (width, height) in [(29, 29), (30, 35), (39, 32), (32, 39), (40, 40), (58, 29), (64, 64)] {
    for _ in 0..1000 {
      check_quadruple_cross(
        width,
        height,
        Distance::Manhattan,
        &quadruple_cross(width, height, Distance::Manhattan, &mut rng),
      );
    }
  }
}

/// On 39x32 the Manhattan quadruple cross has exactly the tournament
/// distances: a separation of 10 and a spread of 21 to 27, and the closest
/// crosses are 5 king steps apart diagonally.
#[test]
fn quadruple_cross_manhattan_tournament_distances() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  let mut closest = u32::MAX;
  let mut closest_king_steps = u32::MAX;
  let mut min_spread = u32::MAX;
  let mut max_spread = 0;
  for _ in 0..100_000 {
    let moves = quadruple_cross(39, 32, Distance::Manhattan, &mut rng);
    let corners = moves
      .chunks(4)
      .map(|cross| {
        (
          cross.iter().map(|&(x, _)| x).min().unwrap(),
          cross.iter().map(|&(_, y)| y).min().unwrap(),
        )
      })
      .collect::<Vec<_>>();
    let mut spread = 0;
    for i in 0..4 {
      for j in i + 1..4 {
        let dx = corners[i].0.abs_diff(corners[j].0);
        let dy = corners[i].1.abs_diff(corners[j].1);
        closest = closest.min(dx + dy);
        closest_king_steps = closest_king_steps.min(dx.max(dy));
        spread = spread.max(dx + dy);
      }
    }
    min_spread = min_spread.min(spread);
    max_spread = max_spread.max(spread);
  }
  assert_eq!(closest, 10);
  assert_eq!(closest_king_steps, 5);
  assert_eq!((min_spread, max_spread), (21, 27));
}

/// The closest crosses on 39x32 are exactly 8 king steps apart, and that
/// happens both orthogonally and diagonally.
#[test]
fn quadruple_cross_separation() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  let mut closest = u32::MAX;
  let mut closest_orthogonal = false;
  let mut closest_diagonal = false;
  for _ in 0..100_000 {
    let moves = quadruple_cross(39, 32, Distance::KingSteps, &mut rng);
    let corners = moves
      .chunks(4)
      .map(|cross| {
        (
          cross.iter().map(|&(x, _)| x).min().unwrap(),
          cross.iter().map(|&(_, y)| y).min().unwrap(),
        )
      })
      .collect::<Vec<_>>();
    for i in 0..4 {
      for j in i + 1..4 {
        let dx = corners[i].0.abs_diff(corners[j].0);
        let dy = corners[i].1.abs_diff(corners[j].1);
        let distance = dx.max(dy);
        closest = closest.min(distance);
        if distance == 8 {
          closest_orthogonal |= dx == 0 || dy == 0;
          closest_diagonal |= dx == dy;
        }
      }
    }
  }
  assert_eq!(closest, 8);
  assert!(closest_orthogonal && closest_diagonal);
}

/// Valid placements exist on every field the quadruple cross is played on, so
/// the sampling always finishes, and they are found quickly.
#[test]
fn quadruple_cross_feasible() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  // Not hard bounds, but with the acceptance rate of at least 0.08% with king
  // steps and 0.4% with Manhattan distance even the worst size out of ~1700
  // shouldn't take more than ~20000 and ~3000 attempts.
  for (distance, max_attempts) in [(Distance::KingSteps, 30_000), (Distance::Manhattan, 5_000)] {
    for width in distance.min_side()..=64 {
      for height in distance.min_side()..=64 {
        if !quadruple_cross_fits(width, height, distance) {
          continue;
        }
        let attempts = (1..=1_000_000)
          .find(|_| try_quadruple_cross(width, height, distance, &mut rng).is_some())
          .unwrap_or_else(|| panic!("{distance:?} {width}x{height}: no placement found"));
        assert!(
          attempts <= max_attempts,
          "{distance:?} {width}x{height}: {attempts} attempts"
        );
      }
    }
  }
}

/// The example from the `cross` documentation.
#[test]
fn cross_range() {
  let cells = occupied(39, 32, cross);
  assert_eq!(cells.iter().map(|&(x, _)| x).min(), Some(12));
  assert_eq!(cells.iter().map(|&(x, _)| x).max(), Some(26));
  assert_eq!(cells.iter().map(|&(_, y)| y).min(), Some(10));
  assert_eq!(cells.iter().map(|&(_, y)| y).max(), Some(21));
}

/// No opening is shorter than [`SHORTEST_OPENING_MOVES`], and the two dots
/// that every field can be dealt are exactly that long.
#[test]
fn shortest_opening() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  assert_eq!(two_dots(20, 20, &mut rng).len(), SHORTEST_OPENING_MOVES);
  for width in [2, 5, 12, 20, 30, 40] {
    for height in [2, 5, 12, 20, 30, 40] {
      for _ in 0..50 {
        let moves = opening(width, height, &mut rng);
        assert!(moves.len() >= SHORTEST_OPENING_MOVES, "{width}x{height}: {moves:?}");
      }
    }
  }
}

/// The two dots are on different cells, within the cells the cross can cover,
/// and every cell of that area is used.
#[test]
fn two_dots_area() {
  for (width, height) in [(2, 2), (3, 3), (5, 5), (10, 11), (39, 32), (30, 40)] {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    for _ in 0..1000 {
      let moves = two_dots(width, height, &mut rng);
      assert_eq!(moves.len(), 2);
      assert_ne!(moves[0], moves[1]);
    }
    assert_eq!(
      occupied(width, height, two_dots),
      occupied(width, height, cross),
      "{width}x{height}"
    );
  }
}

/// `centered` gives the triangular weights from its documentation: the ends
/// weigh 1 and every step towards the middle adds 1.
#[test]
fn centered_weights() {
  let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
  for n in 1..=16u32 {
    let start = 3;
    let weights = (0..n).map(|i| (i + 1).min(n - i)).collect::<Vec<_>>();
    let total = weights.iter().sum::<u32>();
    let draws = 200_000;
    let mut counts = vec![0u32; n as usize];
    for _ in 0..draws {
      let value = centered(start..=start + n - 1, &mut rng);
      assert!((start..start + n).contains(&value), "n = {n}: {value}");
      counts[(value - start) as usize] += 1;
    }
    for (i, (&count, &weight)) in counts.iter().zip(&weights).enumerate() {
      let expected = draws as f64 * weight as f64 / total as f64;
      assert!(
        (count as f64 - expected).abs() < 5.0 * expected.sqrt() + 1.0,
        "n = {n}, value {i}: {count} draws, {expected} expected"
      );
    }
  }
}
