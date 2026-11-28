use oppai_field::{field::Field, player::Player};
use rand::{Rng, RngExt, seq::SliceRandom};
use rand_distr::{Distribution, weighted::WeightedIndex};
use std::collections::HashSet;

/// Picks a random offset for a pattern of the given size placed on a field of
/// the given size.
///
/// The pattern is kept around the center of the field: the offset deviates from
/// it by at most a sixth of the field size. The deviation is symmetrical, so
/// there is no skew towards either side regardless of the parity of the sizes -
/// when the free space can't be split evenly the two offsets closest to the
/// center are both allowed instead of preferring one of them.
fn offset<R: Rng>(field_size: u32, size: u32, rng: &mut R) -> u32 {
  let free = field_size.saturating_sub(size);
  let deviation = field_size / 6;
  // Both bounds are clamped by the same condition (`deviation > free / 2`),
  // hence clamping can't make the range asymmetrical.
  let min = (free / 2).saturating_sub(deviation);
  let max = (free / 2 + free % 2 + deviation).min(free);

  rng.random_range(min..=max)
}

/// Places a single cross: a 2x2 square with each player's points on one of its
/// diagonals.
///
/// Coordinates are counted from 0, so a point has `0 <= x < width` and
/// `0 <= y < height`. All placements satisfying the rules below are equally
/// likely:
///
/// 1. Direction. The cross takes one of its two directions with equal
///    probability.
/// 2. Placement. The cross's position is chosen independently along each axis,
///    as described in [`offset`]: its center deviates from the field center by
///    at most `width / 6` lines horizontally and `height / 6` lines vertically,
///    with division rounded down, plus half a line on the sides where it can't
///    be centered exactly.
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
/// `0 <= y < height`. All placements satisfying the rules below are equally
/// likely:
///
/// 1. Orientation. The pattern takes one of its four distinct orientations
///    with equal probability: the one above, its vertical mirror, and both of
///    them transposed. Mirroring the pattern across its long axis keeps it the
///    same, while mirroring it across its short axis swaps the colors, so these
///    four cover all its rotations and reflections.
/// 2. Placement. The same as for [`cross`], applied to the pattern's bounding
///    box: its center deviates from the field center by at most `width / 6`
///    lines horizontally and `height / 6` lines vertically, plus half a line on
///    the sides where it can't be centered exactly.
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

/// The smallest field side the quadruple cross is played on. Placements exist
/// on smaller fields too, but there the crosses end up only a few king steps
/// apart, so they make a single cluster instead of four separate fights.
pub const QUADRUPLE_CROSS_MIN_SIDE: u32 = 18;

/// Whether the quadruple cross can be played on a field of the given size.
///
/// The longer side is limited to twice the shorter one: valid placements are
/// verified to exist for all such sizes, while on more elongated fields they
/// might not, and then the sampling would never finish.
pub fn quadruple_cross_fits(width: u32, height: u32) -> bool {
  let min = width.min(height);
  let max = width.max(height);
  min >= QUADRUPLE_CROSS_MIN_SIDE && max <= 2 * min
}

/// Makes one attempt to place a quadruple cross, see [`quadruple_cross`] for
/// the rules. Returns `None` if the attempt violates them.
///
/// The rules are checked with integer arithmetic: every inequality is
/// multiplied by a common denominator so that no rounding is involved and the
/// mirrored placements are accepted or rejected exactly alike.
pub(crate) fn try_quadruple_cross<R: Rng>(width: u32, height: u32, rng: &mut R) -> Option<Vec<(u32, u32)>> {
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
  // by the denominator of `k^2`: `0.225^2 = 81 / 1600`, `0.36^2 = 81 / 625`,
  // `0.54^2 = 729 / 2500`.
  let area = w * h;
  let mut max_distance_2 = 0;
  for i in 0..4 {
    for j in i + 1..4 {
      let distance = (crosses[i].0 - crosses[j].0)
        .abs()
        .max((crosses[i].1 - crosses[j].1).abs());
      let distance_2 = distance * distance;
      if 1600 * distance_2 < 81 * area {
        return None;
      }
      max_distance_2 = max_distance_2.max(distance_2);
    }
  }
  if 625 * max_distance_2 < 81 * area || 2500 * max_distance_2 > 729 * area {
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
/// between the points. The distance between two crosses is the Chebyshev
/// distance `max(|dx|, |dy|)` between their centers, i.e. the number of king
/// steps. `L = sqrt(width * height)` is the field's scale. All placements
/// satisfying the rules below are equally likely:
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
///    `0.225 * L`.
/// 5. Spread. The largest distance between two crosses lies within
///    `[0.36 * L, 0.54 * L]`.
///
/// On 39x32 that's an edge margin of 9 columns and 8 rows, a center tolerance
/// of 3.12 horizontally and 2.56 vertically, a separation of 8 and a spread of
/// 13 to 19.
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
/// - The other distances scale with `L`.
/// - Distances are Chebyshev rather than Manhattan or Euclidean. Points connect
///   diagonally, so both connecting two crosses and walling them off from each
///   other take as many moves as their Chebyshev distance. With Chebyshev
///   distance the closest crosses are equally far apart in moves in any
///   direction, while the other metrics let diagonal neighbours come closer
///   in moves than orthogonal ones:
///   - Manhattan distance by up to a factor of 2: with a Manhattan separation
///     of 10, diagonal crosses could be just 5 king steps apart, while
///     orthogonal ones had to be 10 apart.
///   - Euclidean distance by up to a factor of `sqrt(2)`: with a Euclidean
///     separation fitted to 39x32 (8.5), the closest crosses are 9 king steps
///     apart orthogonally but 7 diagonally.
///
///   The cost is that the two closest crosses are rarely diagonal neighbours:
///   they are roughly diagonal in about 0-15% of the placements, depending on
///   the field size, against 15-45% with Euclidean distance. The overall
///   layouts are almost the same: on 39x32 the directions between all pairs of
///   crosses are distributed nearly identically with both metrics. Neither
///   player is favored either way.
/// - The center box is symmetric around the field center: the vertical range
///   in the original rules was shifted by one line.
///
/// The placement is sampled by drawing the crosses uniformly within the edge
/// margin until all the rules hold, which keeps all valid placements equally
/// likely. On fields up to 64x64, 0.08-2% of the draws are accepted, the
/// fewest on elongated fields.
///
/// Must only be called when [`quadruple_cross_fits`] holds.
pub fn quadruple_cross<R: Rng>(width: u32, height: u32, rng: &mut R) -> Vec<(u32, u32)> {
  debug_assert!(quadruple_cross_fits(width, height));
  loop {
    if let Some(result) = try_quadruple_cross(width, height, rng) {
      return result;
    }
  }
}

/// The weight of the [`ring`] among the openings, against 8 for the cross: 0
/// for now, so that it is never played.
pub const RING_WEIGHT: u32 = 0;

/// Picks a random opening for a field of the given size. Moves alternate
/// between the players starting with the first one, and every opening has an
/// even number of moves, so the first player moves next.
///
/// The opening is a `cross`, a `triple_cross`, a `quadruple_cross` or a
/// `ring` with weights 8 : 1 : 4 : [`RING_WEIGHT`]. The quadruple cross is only played on
/// fields where [`quadruple_cross_fits`] holds, and the ring only where
/// [`ring_fits`] does; elsewhere their weights are 0.
pub fn opening<R: Rng>(width: u32, height: u32, rng: &mut R) -> Vec<(u32, u32)> {
  let quadruple_weight = if quadruple_cross_fits(width, height) { 4 } else { 0 };
  let ring_weight = if ring_fits(width, height) { RING_WEIGHT } else { 0 };
  let weigths = WeightedIndex::new([8, 1, quadruple_weight, ring_weight]).unwrap();

  match weigths.sample(rng) {
    0 => cross(width, height, rng),
    1 => triple_cross(width, height, rng),
    2 => quadruple_cross(width, height, rng),
    3 => ring(width, height, rng),
    _ => unreachable!(),
  }
}

/// The smallest field side a [`ring`] is played on, the same as for the
/// [`quadruple_cross`]: below it the loop gets too tight to hold anything worth
/// enclosing.
pub const RING_MIN_SIDE: u32 = QUADRUPLE_CROSS_MIN_SIDE;

/// Whether a [`ring`] can be played on a field of the given size.
pub fn ring_fits(width: u32, height: u32) -> bool {
  width.min(height) >= RING_MIN_SIDE
}

/// The king steps of a closed loop around the center of the field: an ellipse
/// with semi-axes of 22-46% of the field's sides, tilted by any angle, its
/// center up to a twelfth of the sides off the field center, bent by the
/// second and third harmonics.
/// The loop keeps a line clear of every edge. Returns `None` when the drawn
/// shape does not fit or its cells do not make a simple loop.
fn ring_loop<R: Rng>(width: u32, height: u32, rng: &mut R) -> Option<Vec<(i32, i32)>> {
  let (w, h) = (width as f64, height as f64);
  let rx = w * rng.random_range(0.22..0.46);
  let ry = h * rng.random_range(0.22..0.46);
  let cx = (w - 1.0) / 2.0 + rng.random_range(-1.0..=1.0) * w / 12.0;
  let cy = (h - 1.0) / 2.0 + rng.random_range(-1.0..=1.0) * h / 12.0;
  let (sin, cos) = rng.random_range(0.0..std::f64::consts::PI).sin_cos();
  // Every harmonic is drawn with a phase of its own, so a shape and its
  // mirror images are equally likely. Amplitudes below 1/4 together keep the
  // radius positive, so the curve is star-shaped around its center and never
  // crosses itself.
  let harmonics: Vec<(f64, f64, f64)> = [2.0, 3.0]
    .into_iter()
    .map(|k| {
      (
        k,
        rng.random_range(0.0..0.12),
        rng.random_range(0.0..std::f64::consts::TAU),
      )
    })
    .collect();

  // Sample the curve densely enough that consecutive samples are at most a
  // cell apart, then round them to cells.
  let samples = (16.0 * (rx + ry) * std::f64::consts::PI).ceil() as usize;
  let mut cells: Vec<(i32, i32)> = Vec::with_capacity(samples);
  for i in 0..samples {
    let t = std::f64::consts::TAU * i as f64 / samples as f64;
    let r = 1.0 + harmonics.iter().map(|&(k, a, p)| a * (k * t + p).cos()).sum::<f64>();
    let (u, v) = (rx * r * t.cos(), ry * r * t.sin());
    let x = (cx + u * cos - v * sin).round();
    let y = (cy + u * sin + v * cos).round();
    if x < 1.0 || y < 1.0 || x > w - 2.0 || y > h - 2.0 {
      return None;
    }
    let cell = (x as i32, y as i32);
    let last = cells.last().copied();
    if last == Some(cell) {
      continue;
    }
    // Fill in the rare jump of more than a cell with king steps.
    if let Some((mut px, mut py)) = last {
      while (cell.0 - px).abs() > 1 || (cell.1 - py).abs() > 1 {
        px += (cell.0 - px).signum();
        py += (cell.1 - py).signum();
        cells.push((px, py));
      }
    }
    cells.push(cell);
  }
  while cells.len() > 1 && cells.first() == cells.last() {
    cells.pop();
  }

  // Cut the corners: a cell whose neighbours along the loop are king
  // neighbours themselves is not needed to keep it connected. Without it, cells
  // two steps apart along the loop are never neighbours on the field, so the
  // steps between two dots along the loop are the moves it takes to join them.
  let adjacent = |a: (i32, i32), b: (i32, i32)| (a.0 - b.0).abs() <= 1 && (a.1 - b.1).abs() <= 1;
  loop {
    let len = cells.len();
    if len < 16 {
      return None;
    }
    let redundant = (0..len).find(|&i| adjacent(cells[(i + len - 1) % len], cells[(i + 1) % len]));
    match redundant {
      Some(i) => {
        cells.remove(i);
      }
      None => break,
    }
  }

  // Rounding can still make the loop touch itself in a tight bend.
  let mut seen = HashSet::with_capacity(cells.len());
  if !cells.iter().all(|&cell| seen.insert(cell)) {
    return None;
  }
  Some(cells)
}

/// The cells of the field not reachable from its edge by orthogonal steps that
/// avoid the `walls`: the ones a closed chain of the walls would enclose.
pub(crate) fn enclosed(width: u32, height: u32, walls: &[(i32, i32)]) -> Vec<bool> {
  let (w, h) = (width as i32, height as i32);
  let index = |(x, y): (i32, i32)| (y * w + x) as usize;
  let mut wall = vec![false; (width * height) as usize];
  for &cell in walls {
    wall[index(cell)] = true;
  }
  let mut reached = vec![false; wall.len()];
  let mut stack = Vec::new();
  for y in 0..h {
    for x in 0..w {
      if (x == 0 || y == 0 || x == w - 1 || y == h - 1) && !wall[index((x, y))] {
        reached[index((x, y))] = true;
        stack.push((x, y));
      }
    }
  }
  while let Some((x, y)) = stack.pop() {
    for next in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] {
      if next.0 >= 0 && next.1 >= 0 && next.0 < w && next.1 < h && !wall[index(next)] && !reached[index(next)] {
        reached[index(next)] = true;
        stack.push(next);
      }
    }
  }
  reached.iter().zip(&wall).map(|(&r, &wall)| !r && !wall).collect()
}

/// The shapes of the pockets, see [`try_ring_parts`]: a cell, the two
/// dominoes and the six trominoes.
const POCKETS: [&[(i32, i32)]; 9] = [
  &[(0, 0)],
  &[(0, 0), (1, 0)],
  &[(0, 0), (0, 1)],
  &[(0, 0), (1, 0), (2, 0)],
  &[(0, 0), (0, 1), (0, 2)],
  &[(0, 0), (1, 0), (0, 1)],
  &[(0, 0), (1, 0), (1, 1)],
  &[(0, 0), (0, 1), (1, 1)],
  &[(1, 0), (0, 1), (1, 1)],
];

/// A drawn ring: its loop, the dots along it, the ring side's dots to be
/// captured and the other side's group inside.
pub(crate) struct RingParts {
  /// Read only by the tests.
  #[cfg_attr(not(test), allow(dead_code))]
  pub(crate) lp: Vec<(i32, i32)>,
  pub(crate) ring_dots: Vec<(i32, i32)>,
  /// The ring side's dots inside the group, in pockets of 1 to 3 with the
  /// group's dots on every side of them.
  pub(crate) pockets: Vec<(i32, i32)>,
  /// The ring side's dots of the opening pattern in the middle still live,
  /// the ones not in pockets.
  pub(crate) middle: Vec<(i32, i32)>,
  pub(crate) group: Vec<(i32, i32)>,
}

/// Makes one attempt to draw the parts of a ring, see [`ring`] for the rules.
/// Returns `None` if the attempt violates them.
pub(crate) fn try_ring_parts<R: Rng>(width: u32, height: u32, rng: &mut R) -> Option<RingParts> {
  let lp = ring_loop(width, height, rng)?;
  let len = lp.len();

  // Holes: stretches of the loop left without dots. Half of the rings have
  // none: a ring is usually built all around, its holes the exception.
  let mut hole = vec![false; len];
  let holes = WeightedIndex::new([4, 2, 1, 1]).unwrap().sample(rng);
  for _ in 0..holes {
    let length = rng.random_range(3..=(len / 4).max(3));
    let start = rng.random_range(0..len);
    for i in 0..length {
      hole[(start + i) % len] = true;
    }
  }

  // Dots along the rest of the loop, evenly spaced, the way rings get
  // built: a spacing for the whole ring drawn from 2, 3, 4, 4, 4, 5, 5, 5 and
  // 6 king steps, every step off it by one either way with a chance of 15%.
  // Two steps leave one cell between two dots, which the other side can no
  // longer hold with a single dot, as the cells beside it on either side of
  // the loop join them as well; the wider spacings are rings early in their
  // building.
  let spacing = [2, 3, 4, 4, 4, 5, 5, 5, 6][rng.random_range(0..9)];
  let start = rng.random_range(0..len);
  let mut ring_dots = Vec::new();
  let mut i = 0;
  while i < len {
    let cell = lp[(start + i) % len];
    if hole[(start + i) % len] {
      i += 1;
    } else {
      ring_dots.push(cell);
      i += if rng.random_bool(0.15) {
        if rng.random() { spacing + 1 } else { spacing - 1 }
      } else {
        spacing
      };
    }
  }
  if ring_dots.len() < 4 {
    return None;
  }

  // Raggedness: every dot moves to a random free neighbouring cell with a
  // chance drawn for the whole ring, from none for a ring exactly on its
  // loop to half of its dots a cell off it.
  let (w, h) = (width as i32, height as i32);
  let ragged = rng.random_range(0.0..0.5);
  let mut placed: HashSet<(i32, i32)> = ring_dots.iter().copied().collect();
  for dot in &mut ring_dots {
    if !rng.random_bool(ragged) {
      continue;
    }
    let (x, y) = *dot;
    let options: Vec<(i32, i32)> = (-1..=1)
      .flat_map(|dy| (-1..=1).map(move |dx| (x + dx, y + dy)))
      .filter(|&(nx, ny)| nx >= 0 && ny >= 0 && nx < w && ny < h && !placed.contains(&(nx, ny)))
      .collect();
    if !options.is_empty() {
      placed.remove(dot);
      *dot = options[rng.random_range(0..options.len())];
      placed.insert(*dot);
    }
  }
  // The dots must not enclose anything yet: the ring is to be closed in the
  // game, not handed over captured.
  if enclosed(width, height, &ring_dots).iter().any(|&e| e) {
    return None;
  }

  // The defender's cells: inside the loop, off the ring's dots, and at least
  // `margin` king steps from the loop - mostly two, so that the group does not
  // reach the ring yet, sometimes one, right next to it, sometimes three.
  let inside = enclosed(width, height, &lp);
  let index = |(x, y): (i32, i32)| (y * w + x) as usize;
  let margin = WeightedIndex::new([1, 3, 1]).unwrap().sample(rng) as i32 + 1;
  let loop_distance = |(x, y): (i32, i32)| {
    lp.iter()
      .map(|&(lx, ly)| (lx - x).abs().max((ly - y).abs()))
      .min()
      .unwrap()
  };
  let free: Vec<(i32, i32)> = (0..h)
    .flat_map(|y| (0..w).map(move |x| (x, y)))
    .filter(|&cell| inside[index(cell)] && !placed.contains(&cell) && loop_distance(cell) >= margin)
    .collect();
  let free_set: HashSet<(i32, i32)> = free.iter().copied().collect();
  let (sx, sy) = lp.iter().fold((0, 0), |(sx, sy), &(x, y)| (sx + x, sy + y));
  let center = (sx as f64 / len as f64, sy as f64 / len as f64);
  let near = |group: &[(i32, i32)], (x, y): (i32, i32), d: i32| {
    group.iter().any(|&(gx, gy)| (gx - x).abs() <= d && (gy - y).abs() <= d)
  };

  // Pockets: 1 to 3 dots of the ring's side inside the group, each pocket
  // with the group's dots on every side of its cells, so that they are
  // captured once the last of them is placed. The side inside starts a few
  // points ahead, as it gets when the ring builder gives up the local fight
  // for the loop, and has something to lose.
  let pockets_count = rng.random_range(1..=3);
  let pocket_sizes = WeightedIndex::new([3, 2, 1]).unwrap();
  let mut group: Vec<(i32, i32)> = Vec::new();
  let mut pockets: Vec<(i32, i32)> = Vec::new();
  let mut taken: HashSet<(i32, i32)> = HashSet::new();

  // The middle starts from a usual opening, a cross or a triple cross with
  // weights 8 : 1, moved to the center of the loop: a local fight with dots of
  // both sides in it, the group's side of it the seed of the group. The move
  // is rounded randomly, half a line either way, so that a pattern with an
  // even side lands on either side of the center alike.
  let pattern = if WeightedIndex::new([8, 1]).unwrap().sample(rng) == 0 {
    cross(width, height, rng)
  } else {
    triple_cross(width, height, rng)
  };
  let span = |coords: &mut dyn Iterator<Item = u32>| {
    let (min, max) = coords.fold((u32::MAX, 0), |(min, max), c| (min.min(c), max.max(c)));
    (min + max) as f64 / 2.0
  };
  let shift_x = (center.0 - span(&mut pattern.iter().map(|&(x, _)| x)) + rng.random_range(-0.5..0.5)).round() as i32;
  let shift_y = (center.1 - span(&mut pattern.iter().map(|&(_, y)| y)) + rng.random_range(-0.5..0.5)).round() as i32;
  // The pattern alternates the sides; either of them goes to the ring's.
  let ring_parity = rng.random_range(0..2);
  let mut middle = Vec::new();
  for (i, &(x, y)) in pattern.iter().enumerate() {
    let cell = (x as i32 + shift_x, y as i32 + shift_y);
    if !free_set.contains(&cell) {
      return None;
    }
    taken.insert(cell);
    if i % 2 == ring_parity {
      middle.push(cell);
    } else {
      group.push(cell);
    }
  }
  for _ in 0..pockets_count {
    let pocket_size = pocket_sizes.sample(rng) + 1;
    let shapes: Vec<&[(i32, i32)]> = POCKETS
      .iter()
      .copied()
      .filter(|shape| shape.len() == pocket_size)
      .collect();
    let shape = shapes[rng.random_range(0..shapes.len())];
    let cells = |(x, y): (i32, i32)| shape.iter().map(move |&(dx, dy)| (x + dx, y + dy));
    let sides = |anchor: (i32, i32)| {
      let inner: HashSet<(i32, i32)> = cells(anchor).collect();
      let mut sides: Vec<(i32, i32)> = cells(anchor)
        .flat_map(|(x, y)| [(x, y - 1), (x + 1, y), (x, y + 1), (x - 1, y)])
        .filter(|c| !inner.contains(c))
        .collect();
      sides.sort();
      sides.dedup();
      sides
    };
    let open = |c: &(i32, i32)| free_set.contains(c) && !taken.contains(c);

    // The ring side's dots in the middle are what the local fight is about,
    // so a pocket goes around one of them with a chance of 3/4, if one fits:
    // the group's dots of the pattern already stand on some of its sides.
    let mut target = None;
    if !middle.is_empty() && rng.random_bool(0.75) {
      let mut options = Vec::new();
      for (index, &dot) in middle.iter().enumerate() {
        for &(dx, dy) in shape {
          let anchor = (dot.0 - dx, dot.1 - dy);
          let fits =
            cells(anchor).all(|c| c == dot || open(&c)) && sides(anchor).iter().all(|c| group.contains(c) || open(c));
          if fits {
            options.push((index, anchor));
          }
        }
      }
      if !options.is_empty() {
        target = Some(options[rng.random_range(0..options.len())]);
      }
    }
    let anchor = match target {
      Some((index, anchor)) => {
        middle.swap_remove(index);
        anchor
      }
      None => {
        let candidates: Vec<(i32, i32)> = free
          .iter()
          .copied()
          .filter(|&anchor| cells(anchor).chain(sides(anchor)).all(|c| open(&c)))
          .filter(|&c| near(&group, c, 3))
          .collect();
        if candidates.is_empty() {
          return None;
        }
        candidates[rng.random_range(0..candidates.len())]
      }
    };
    for cell in cells(anchor) {
      taken.insert(cell);
      pockets.push(cell);
    }
    for side in sides(anchor) {
      if !group.contains(&side) {
        taken.insert(side);
        group.push(side);
      }
    }
  }
  // The group has as many dots as the ring side's: on the ring, in the
  // middle and in the pockets.
  let size = ring_dots.len() + middle.len() + pockets.len();
  if group.len() > size {
    return None;
  }

  // Up to two more clusters away from the middle, so that the group is not
  // always a single one around the center.
  let clusters = WeightedIndex::new([6, 3, 1]).unwrap().sample(rng);
  for _ in 0..clusters {
    if group.len() >= size {
      break;
    }
    let seeds: Vec<(i32, i32)> = free
      .iter()
      .copied()
      .filter(|&c| !taken.contains(&c) && !near(&group, c, 3))
      .collect();
    if seeds.is_empty() {
      break;
    }
    let seed = seeds[rng.random_range(0..seeds.len())];
    taken.insert(seed);
    group.push(seed);
  }

  // The rest of the group grows from its dots, every new one within two king
  // steps of an earlier one.
  while group.len() < size {
    let rest: Vec<(i32, i32)> = free.iter().copied().filter(|c| !taken.contains(c)).collect();
    if rest.is_empty() {
      return None;
    }
    let candidates: Vec<(i32, i32)> = rest.iter().copied().filter(|&c| near(&group, c, 2)).collect();
    let next = if candidates.is_empty() {
      rest[rng.random_range(0..rest.len())]
    } else {
      candidates[rng.random_range(0..candidates.len())]
    };
    taken.insert(next);
    group.push(next);
  }
  Some(RingParts {
    lp,
    ring_dots,
    pockets,
    middle,
    group,
  })
}

/// Makes one attempt to place a ring, see [`ring`] for the rules. Returns
/// `None` if the attempt violates them.
pub(crate) fn try_ring<R: Rng>(width: u32, height: u32, rng: &mut R) -> Option<Vec<(u32, u32)>> {
  let RingParts {
    ring_dots,
    pockets,
    middle,
    mut group,
    ..
  } = try_ring_parts(width, height, rng)?;

  // The moves come in a random order within each side: the history planes of
  // the first positions show the last few of them, and the order the ring was
  // traced in should not leak into those. Only the pockets go first, so that
  // the group closes around them rather than the other way round.
  let captured = pockets.len() as i32;
  let mut rest: Vec<(i32, i32)> = middle.into_iter().chain(ring_dots).collect();
  rest.shuffle(rng);
  group.shuffle(rng);
  let ring_side: Vec<(i32, i32)> = pockets.into_iter().chain(rest).collect();
  let ring_first = rng.random();
  let (first, second) = if ring_first {
    (ring_side, group)
  } else {
    (group, ring_side)
  };
  let moves: Vec<(u32, u32)> = first
    .into_iter()
    .zip(second)
    .flat_map(|(a, b)| [a, b])
    .map(|(x, y)| (x as u32, y as u32))
    .collect();

  // Play it out: the group's dots may also close around a pocket together
  // with empty cells, and a later dot falling into them could not be put.
  // Whatever happens, the opening must be legal and capture exactly the
  // pockets.
  let mut field = Field::new_from_rng(width, height, rng);
  let mut player = Player::Red;
  for &(x, y) in &moves {
    if !field.put_point(field.to_pos(x, y), player) {
      return None;
    }
    player = player.next();
  }
  let (ring_player, group_player) = if ring_first {
    (Player::Red, Player::Black)
  } else {
    (Player::Black, Player::Red)
  };
  if field.captured_count(ring_player) != 0 || field.captured_count(group_player) != captured {
    return None;
  }
  Some(moves)
}

/// Places a ring: one player's dots spread along a big loop around the
/// center of the field, a few cells apart and with some longer stretches left
/// open, and as many dots of the other player in a loose group inside it,
/// grown from a cross in the middle, which has captured a few dots of the
/// first one.
///
/// Self-play on its own never plays this: both sides fight where the other
/// one is, and a loop of distant dots growing far from the fight is invisible
/// to a network whose layers see only a dozen lines around every cell. The
/// side inside then never learns to break out while it still can, and the
/// side outside never learns that it may close the loop. Starting some games
/// from rings, both learn it from what follows.
///
/// Coordinates are counted from 0, so a point has `0 <= x < width` and
/// `0 <= y < height`. The rules:
///
/// 1. Loop. An ellipse with semi-axes of 22-46% of the width and the height,
///    tilted by an angle drawn uniformly, its center deviating from the field
///    center by at most a twelfth of the width and the height, its radius
///    bent by the second and third harmonics with amplitudes below 0.12 each.
///    Its cells are joined by king steps, every one needed, number at least
///    16, and stay a line clear of every edge.
/// 2. Holes. Up to 3 stretches of the loop, each 3 to a quarter of its
///    length, get no dots, with weights 4 : 2 : 1 : 1 for 0 to 3 of them, so
///    half of the rings go all around and the rest come down to a quarter
///    built.
/// 3. Ring. The rest of the loop gets evenly spaced dots, the spacing along
///    it for the whole ring drawn from 2, 3, 4, 4, 4, 5, 5, 5 and 6 king
///    steps, every step off it by one either way with a chance of 15%. Then every dot moves to a random free
///    neighbouring cell with a chance drawn for the ring from 0 to 1/2. The
///    dots never enclose anything already.
/// 4. Middle. A [`cross`] or a [`triple_cross`], with weights 8 : 1, moved to
///    the center of the loop, the rounding of the move drawn half a line
///    either way. Either of its sides goes to the ring's player.
/// 5. Pockets. 1 to 3 pockets of the ring's player's dots, each a cell, a
///    domino or a tromino with weights 3 : 2 : 1 for the sizes, with the
///    other player's dots on every side of its cells, so that it is
///    captured: 1 to 9 dots in all. With a chance of 3/4 a pocket goes around
///    one of the ring's player's dots of the middle, the main target of the
///    local fight, if one fits; otherwise it lies within three king steps of
///    the other player's dots placed before it. It leaves the side inside
///    ahead, as it gets when the ring builder gives up the local fight for the
///    loop.
/// 6. Group. The other player's dots, as many as the ring's player's on the
///    ring, in the middle and in the pockets together. They keep 1, 2 or 3
///    king steps from the loop, with weights 1 : 3 : 1, and so do the middle
///    and the pockets. They are its side of the middle, the ones around the
///    pockets, up to two more seeds of clusters at least four king steps away
///    from them, with weights 6 : 3 : 1 for 0 to 2 of them, and the rest grown
///    from all of these, each within two king steps of an earlier one.
/// 7. Sides. The ring goes to either player with equal probability. The
///    pockets are the first moves of the ring's player, the other moves of
///    each side come in a random order. The moves are played out, and must be
///    legal and capture the pockets and nothing else.
///
/// A drawn ring that breaks the rules is drawn again. Placements are not
/// equally likely, but every shape is as likely as its mirror images.
///
/// Must only be called when [`ring_fits`] holds.
pub fn ring<R: Rng>(width: u32, height: u32, rng: &mut R) -> Vec<(u32, u32)> {
  debug_assert!(ring_fits(width, height));
  loop {
    if let Some(result) = try_ring(width, height, rng) {
      return result;
    }
  }
}
