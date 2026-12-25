use crate::initial::InitialPosition;
use rand::{Rng, RngExt};
use rand_distr::{Distribution, weighted::WeightedIndex};
use std::ops::RangeInclusive;

/// Picks a random offset for a pattern of the given size placed on a field of
/// the given size.
///
/// The pattern is kept around the center of the field: the offset deviates from
/// it by at most a sixth of the field size, see [`offsets`], and is drawn from
/// them leaning to the center, see [`centered`].
fn offset<R: Rng>(field_size: u32, size: u32, rng: &mut R) -> u32 {
  centered(offsets(field_size, size), rng)
}

/// Picks a value from the range with a triangular distribution: the weight of a
/// value falls linearly with its distance from the middle of the range, and the
/// values at its ends weigh 1. For 14 values the weights are 1, 2, ..., 7, 7,
/// ..., 2, 1, so the middle is 7 times as likely as the ends.
///
/// The weights are symmetrical, so there is no skew towards either end: when
/// the range has no single middle value the two values closest to it weigh the
/// same.
pub(crate) fn centered<R: Rng>(range: RangeInclusive<u32>, rng: &mut R) -> u32 {
  let n = range.end() - range.start() + 1;
  // The sum of two uniform values has a triangular distribution. Ranges of
  // `n / 2 + 1` and `(n - 1) / 2 + 1` values give `n` sums, with one top weight
  // for odd `n` and two equal top weights for even `n`.
  range.start() + rng.random_range(0..=(n - 1) / 2) + rng.random_range(0..=n / 2)
}

/// The offsets [`offset`] can pick: they deviate from the center by at most a
/// sixth of the field size. The deviation is symmetrical, so there is no skew
/// towards either side regardless of the parity of the sizes - when the free
/// space can't be split evenly the two offsets closest to the center are both
/// allowed instead of preferring one of them.
fn offsets(field_size: u32, size: u32) -> RangeInclusive<u32> {
  let free = field_size.saturating_sub(size);
  let deviation = field_size / 6;
  // Both bounds are clamped by the same condition (`deviation > free / 2`),
  // hence clamping can't make the range asymmetrical.
  let min = (free / 2).saturating_sub(deviation);
  let max = (free / 2 + free % 2 + deviation).min(free);

  min..=max
}

/// Places two dots, one of each player, on different cells near the center of
/// the field.
///
/// Coordinates are counted from 0, so a point has `0 <= x < width` and
/// `0 <= y < height`. The dots are placed by the rules below:
///
/// 1. Area. Each dot lies within the cells a [`cross`] can cover, so on 39x32
///    in columns 12 to 26 and rows 10 to 21. The area is at least 2x2, so the
///    dots always fit.
/// 2. Placement. Each coordinate of a dot is drawn independently from the
///    area's columns or rows leaning to the center, see [`centered`]. The dots
///    are placed independently of each other, apart from not sharing a cell,
///    so they are also more often close to each other.
///
/// The distribution turns into itself when the field is mirrored and the dots
/// are drawn the same way, so swapping the colors maps every placement to an
/// equally likely one and neither player is favored apart from the right to
/// move.
pub fn two_dots<R: Rng>(width: u32, height: u32, rng: &mut R) -> Vec<(u32, u32)> {
  let xs = offsets(width, 2);
  let ys = offsets(height, 2);
  let xs = *xs.start()..=*xs.end() + 1;
  let ys = *ys.start()..=*ys.end() + 1;

  let x_point = (centered(xs.clone(), rng), centered(ys.clone(), rng));
  loop {
    let o_point = (centered(xs.clone(), rng), centered(ys.clone(), rng));
    if o_point != x_point {
      return vec![x_point, o_point];
    }
  }
}

/// Places a single cross: a 2x2 square with each player's points on one of its
/// diagonals.
///
/// Coordinates are counted from 0, so a point has `0 <= x < width` and
/// `0 <= y < height`. The cross is placed by the rules below:
///
/// 1. Direction. The cross takes one of its two directions with equal
///    probability.
/// 2. Placement. The cross's position is chosen independently along each axis,
///    as described in [`offset`]: its center deviates from the field center by
///    at most `width / 6` lines horizontally and `height / 6` lines vertically,
///    with division rounded down, plus half a line on the sides where it can't
///    be centered exactly. Positions closer to the center are more likely, see
///    [`centered`].
///
/// On 39x32 that puts the cross's points in columns 12 to 26 and rows 10 to 21.
///
/// The cross turns into itself when the field is mirrored and the colors are
/// swapped, so neither player is favored apart from the right to move. Off the
/// center lines the position is mirrored to a different one, but both are
/// equally likely.
pub fn cross<R: Rng>(width: u32, height: u32, rng: &mut R) -> Vec<(u32, u32)> {
  let rotation = rng.random();
  let x_points;
  let o_points;

  if rotation {
    // XO
    // OX
    x_points = [(0, 0), (1, 1)];
    o_points = [(0, 1), (1, 0)];
  } else {
    // OX
    // XO
    x_points = [(0, 1), (1, 0)];
    o_points = [(0, 0), (1, 1)];
  }

  let x_offset = offset(width, 2, rng);
  let y_offset = offset(height, 2, rng);

  let mut result = Vec::new();
  for i in 0..2 {
    result.push((x_offset + x_points[i].0, y_offset + x_points[i].1));
    result.push((x_offset + o_points[i].0, y_offset + o_points[i].1));
  }

  result
}

/// Places a triple cross: three crosses sharing points, which makes a 3x4 (or
/// 4x3) pattern of 8 points:
///
/// ```text
/// .X.
/// OXO
/// XOX
/// .O.
/// ```
///
/// Coordinates are counted from 0, so a point has `0 <= x < width` and
/// `0 <= y < height`. The pattern is placed by the rules below:
///
/// 1. Orientation. The pattern takes one of its four distinct orientations
///    with equal probability: the one above, its vertical mirror, and both of
///    them transposed. Mirroring the pattern across its long axis keeps it the
///    same, while mirroring it across its short axis swaps the colors, so these
///    four cover all its rotations and reflections.
/// 2. Placement. The same as for [`cross`], applied to the pattern's bounding
///    box: its center deviates from the field center by at most `width / 6`
///    lines horizontally and `height / 6` lines vertically, plus half a line on
///    the sides where it can't be centered exactly, leaning to the center.
///
/// The pattern turns into itself when it's mirrored across its short axis and
/// the colors are swapped, so neither player is favored apart from the right to
/// move.
pub fn triple_cross<R: Rng>(width: u32, height: u32, rng: &mut R) -> Vec<(u32, u32)> {
  let rotation = rng.random_range(0..4);
  let x_points;
  let o_points;

  match rotation {
    0 => {
      // .X.
      // OXO
      // XOX
      // .O.
      x_points = [(1, 0), (1, 1), (0, 2), (2, 2)];
      o_points = [(1, 3), (1, 2), (0, 1), (2, 1)];
    }
    1 => {
      // .O.
      // XOX
      // OXO
      // .X.
      x_points = [(1, 3), (1, 2), (0, 1), (2, 1)];
      o_points = [(1, 0), (1, 1), (0, 2), (2, 2)];
    }
    2 => {
      // .OX.
      // XXOO
      // .OX.
      x_points = [(0, 1), (1, 1), (2, 0), (2, 2)];
      o_points = [(3, 1), (2, 1), (1, 0), (1, 2)];
    }
    3 => {
      // .XO.
      // OOXX
      // .XO.
      x_points = [(3, 1), (2, 1), (1, 0), (1, 2)];
      o_points = [(0, 1), (1, 1), (2, 0), (2, 2)];
    }
    _ => unreachable!(),
  }

  let (w, h) = if rotation < 2 { (3, 4) } else { (4, 3) };

  let x_offset = offset(width, w, rng);
  let y_offset = offset(height, h, rng);

  let mut result = Vec::new();
  for i in 0..4 {
    result.push((x_offset + x_points[i].0, y_offset + x_points[i].1));
    result.push((x_offset + o_points[i].0, y_offset + o_points[i].1));
  }

  result
}

/// How the distance between two crosses of a quadruple cross is measured. It
/// decides the distance rules and the smallest field the quadruple cross is
/// played on, see [`quadruple_cross`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Distance {
  /// Chebyshev distance `max(|dx|, |dy|)`, i.e. the number of king steps.
  KingSteps,
  /// Manhattan distance `|dx| + |dy|`, as in the tournament rules for 39x32.
  Manhattan,
}

impl Distance {
  /// The smallest field side the quadruple cross is played on. Placements
  /// exist on smaller fields too, but there the closest crosses can be just 4
  /// king steps apart, so they make a single cluster instead of four separate
  /// fights. On this side and above they are at least 5 apart, as on 39x32
  /// with the tournament rules:
  ///
  /// - With king steps the closest crosses are `ceil(0.225 * L)` apart, which
  ///   is 5 from 18x18 on.
  /// - With Manhattan distance diagonal neighbours can be half as many king
  ///   steps apart as the separation `ceil(0.28 * L)`, which is 9 from 29x29
  ///   on.
  pub const fn min_side(self) -> u32 {
    match self {
      Distance::KingSteps => 18,
      Distance::Manhattan => 29,
    }
  }

  fn between(self, a: (i64, i64), b: (i64, i64)) -> i64 {
    let dx = (a.0 - b.0).abs();
    let dy = (a.1 - b.1).abs();
    match self {
      Distance::KingSteps => dx.max(dy),
      Distance::Manhattan => dx + dy,
    }
  }

  /// The squared factors of the separation and of the lower and the upper
  /// spread bounds as `(numerator, denominator)`.
  fn bounds(self) -> [(i64, i64); 3] {
    match self {
      // `0.225^2`, `0.36^2`, `0.54^2`.
      Distance::KingSteps => [(81, 1600), (81, 625), (729, 2500)],
      // `0.28^2`, `0.58^2`, `0.78^2`.
      Distance::Manhattan => [(196, 2500), (841, 2500), (1521, 2500)],
    }
  }
}

/// Whether the quadruple cross with the given distance can be played on a field
/// of the given size: the shorter side is at least [`Distance::min_side`] and
/// the longer one is at most twice the shorter one.
///
/// The longer side is limited to twice the shorter one: valid placements are
/// verified to exist for all such sizes, while on more elongated fields they
/// might not, and then the sampling would never finish.
pub fn quadruple_cross_fits(width: u32, height: u32, distance: Distance) -> bool {
  let min = width.min(height);
  let max = width.max(height);
  min >= distance.min_side() && max <= 2 * min
}

/// Makes one attempt to place a quadruple cross, see [`quadruple_cross`] for
/// the rules. Returns `None` if the attempt violates them.
///
/// The rules are checked with integer arithmetic: every inequality is
/// multiplied by a common denominator so that no rounding is involved and the
/// mirrored placements are accepted or rejected exactly alike.
pub(crate) fn try_quadruple_cross<R: Rng>(
  width: u32,
  height: u32,
  distance: Distance,
  rng: &mut R,
) -> Option<Vec<(u32, u32)>> {
  // Top left points of the crosses. Each cross spans two lines in both
  // directions, so the edge margin rule leaves
  // `[side / 4, side - 2 - side / 4]`.
  let x_margin = width / 4;
  let y_margin = height / 4;
  let mut crosses = [(0i64, 0i64); 4];
  for cross in &mut crosses {
    *cross = (
      rng.random_range(x_margin..=width - 2 - x_margin) as i64,
      rng.random_range(y_margin..=height - 2 - y_margin) as i64,
    );
  }

  let w = width as i64;
  let h = height as i64;

  // Center rule: `|sum / 4 - (side - 2) / 2| <= 2 / 25 * side`, multiplied by
  // 100. Top left points are used instead of the centers, both sides of the
  // inequality are shifted by the same half a line.
  let sum_x = crosses.iter().map(|&(x, _)| x).sum::<i64>();
  let sum_y = crosses.iter().map(|&(_, y)| y).sum::<i64>();
  if (25 * sum_x - 50 * (w - 2)).abs() > 8 * w || (25 * sum_y - 50 * (h - 2)).abs() > 8 * h {
    return None;
  }

  // Distance rules compare `distance^2` with `k^2 * width * height`, multiplied
  // by the denominator of `k^2`.
  let [
    (separation_n, separation_d),
    (min_spread_n, min_spread_d),
    (max_spread_n, max_spread_d),
  ] = distance.bounds();
  let area = w * h;
  let mut max_distance_2 = 0;
  for i in 0..4 {
    for j in i + 1..4 {
      let distance = distance.between(crosses[i], crosses[j]);
      let distance_2 = distance * distance;
      if separation_d * distance_2 < separation_n * area {
        return None;
      }
      max_distance_2 = max_distance_2.max(distance_2);
    }
  }
  if min_spread_d * max_distance_2 < min_spread_n * area || max_spread_d * max_distance_2 > max_spread_n * area {
    return None;
  }

  let mut result = Vec::with_capacity(16);
  for (x, y) in crosses {
    let (x, y) = (x as u32, y as u32);
    if rng.random() {
      // XO
      // OX
      result.extend([(x, y), (x, y + 1), (x + 1, y + 1), (x + 1, y)]);
    } else {
      // OX
      // XO
      result.extend([(x, y + 1), (x, y), (x + 1, y), (x + 1, y + 1)]);
    }
  }

  Some(result)
}

/// Places four crosses spread over the central part of the field.
///
/// Coordinates are counted from 0, so a point has `0 <= x < width` and
/// `0 <= y < height`. The position of a cross is its center, which lies
/// between the points. The distance between two crosses is measured between
/// their centers as set by `distance`: the number of king steps
/// `max(|dx|, |dy|)` or the Manhattan distance `|dx| + |dy|`.
/// `L = sqrt(width * height)` is the field's scale. All placements satisfying
/// the rules below are equally likely:
///
/// 1. Direction. Each cross takes one of its two directions with equal
///    probability, independently of the other crosses.
/// 2. Edge margin. Every point of every cross satisfies
///    `width / 4 <= x <= width - 1 - width / 4` and
///    `height / 4 <= y <= height - 1 - height / 4`, with division rounded
///    down.
/// 3. Center. The average of the four cross centers deviates from the field
///    center `((width - 1) / 2, (height - 1) / 2)` by at most `0.08 * width`
///    horizontally and `0.08 * height` vertically.
/// 4. Separation. The distance between any two crosses is at least
///    `0.225 * L` in king steps or `0.28 * L` in Manhattan distance.
/// 5. Spread. The largest distance between two crosses lies within
///    `[0.36 * L, 0.54 * L]` in king steps or `[0.58 * L, 0.78 * L]` in
///    Manhattan distance.
///
/// On 39x32 that's an edge margin of 9 columns and 8 rows, a center tolerance
/// of 3.12 horizontally and 2.56 vertically, and a separation of 8 and a spread
/// of 13 to 19 king steps, or a separation of 10 and a spread of 21 to 27 in
/// Manhattan distance.
///
/// The rules generalize the tournament rules for the 39x32 field. Those used
/// absolute numbers fitted to that size, which leave no valid placements on
/// square fields below 30x30. So here:
///
/// - The edge margin is a fraction of its own side, so the allowed area keeps
///   the field's proportions and the crosses cover the same share of the field
///   on every size. Rounding it down keeps the allowed area from shrinking when
///   the field grows, which with rounding up leaves some sizes (13x13, 14x14,
///   17x17) without valid placements.
/// - The other distances scale with `L`. In Manhattan distance they are the
///   tournament numbers.
/// - The center box is symmetric around the field center: the vertical range
///   in the original rules was shifted by one line. Together with the edge
///   margin of 8 rows instead of 9 it's the only difference from the
///   tournament rules on 39x32 with Manhattan distance.
///
/// King steps are the better distance, Manhattan distance only reproduces the
/// tournament conditions. Points connect diagonally, so both connecting two
/// crosses and walling them off from each other take as many moves as their
/// distance in king steps. With king steps the closest crosses are equally far
/// apart in moves in any direction, while other metrics let diagonal
/// neighbours come closer in moves than orthogonal ones:
///
/// - Manhattan distance by up to a factor of 2: with a Manhattan separation of
///   10, diagonal crosses can be just 5 king steps apart, while orthogonal ones
///   have to be 10 apart. No Manhattan separation avoids that: keeping the
///   diagonal neighbours 8 king steps apart on 39x32 takes a separation of 16,
///   which leaves only 90 placements against almost 5 million with king steps.
/// - Euclidean distance by up to a factor of `sqrt(2)`: with a Euclidean
///   separation fitted to 39x32 (8.5), the closest crosses are 9 king steps
///   apart orthogonally but 7 diagonally.
///
/// The cost is that with king steps the two closest crosses are rarely diagonal
/// neighbours: they are roughly diagonal in about 0-15% of the placements,
/// depending on the field size, against 15-45% with Euclidean distance. The
/// overall layouts are almost the same: on 39x32 the directions between all
/// pairs of crosses are distributed nearly identically with both metrics.
/// Neither player is favored either way.
///
/// The placement is sampled by drawing the crosses uniformly within the edge
/// margin until all the rules hold, which keeps all valid placements equally
/// likely. On fields up to 64x64, 0.08-2% of the draws are accepted with king
/// steps, the fewest on elongated fields, and 0.4-2% with Manhattan distance.
///
/// Must only be called when [`quadruple_cross_fits`] holds.
pub fn quadruple_cross<R: Rng>(width: u32, height: u32, distance: Distance, rng: &mut R) -> Vec<(u32, u32)> {
  debug_assert!(quadruple_cross_fits(width, height, distance));
  loop {
    if let Some(result) = try_quadruple_cross(width, height, distance, rng) {
      return result;
    }
  }
}

/// The fewest moves an opening drawn by [`opening`] can have: the two dots',
/// which fit every field.
pub const SHORTEST_OPENING_MOVES: usize = 2;

/// Picks a random opening for a field of the given size. Moves alternate
/// between the players starting with the first one, and every opening has an
/// even number of moves, so the first player moves next.
///
/// The opening is picked with the weights below among the ones that fit the
/// field, see [`InitialPosition::fits`].
pub fn opening<R: Rng>(width: u32, height: u32, rng: &mut R) -> Vec<(u32, u32)> {
  const WEIGHTS: [(InitialPosition, u32); 5] = [
    (InitialPosition::TwoDots, 1),
    (InitialPosition::Cross, 8),
    (InitialPosition::TripleCross, 2),
    (InitialPosition::QuadrupleCross, 5),
    (InitialPosition::QuadrupleCrossManhattan, 3),
  ];

  let weights = WEIGHTS.map(|(position, weight)| if position.fits(width, height) { weight } else { 0 });
  let index = WeightedIndex::new(weights).unwrap().sample(rng);
  WEIGHTS[index].0.moves(width, height, rng)
}
