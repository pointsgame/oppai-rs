use crate::opening::{cross, offset_range, triple_cross};
use oppai_field::field::{Field, Pos};
use oppai_field::player::Player;
use rand::{Rng, RngExt, seq::SliceRandom};
use std::f64::consts::PI;

/// The smallest field side the ring opening is played on: from 16 on, a base
/// placed at the center leaves room for a ring of [`MIN_RADIUS`] with
/// [`EDGE_MARGIN`] to the edges.
pub const RING_MIN_SIDE: u32 = 16;

/// The smallest ring radius. Smaller rings are local fights rather than wide
/// captures.
const MIN_RADIUS: f64 = 6.0;

/// How far the ring radius stays from the field edges, so that the shifted and
/// rounded ring dots never leave the field.
const EDGE_MARGIN: f64 = 1.0;

/// The range of the distance between neighbouring ring dots along the circle.
const MIN_SPACING: f64 = 2.0;
const MAX_SPACING: f64 = 7.0;

/// The smallest fraction of the ring dots that is put. The rest is left out,
/// which makes some gaps of the ring wider than others.
const MIN_PLACED: f64 = 0.5;

/// How far a ring dot is shifted along the circle, as a fraction of the angle
/// between neighbouring dots.
const ANGLE_SHIFT: f64 = 0.25;

/// How far a ring dot is shifted across the circle.
const RADIUS_SHIFT: f64 = 0.7;

/// How far inside the ring radius the capturer's disk ends. Ring dots lie at
/// least `RADIUS_SHIFT + sqrt(0.5)` (the shift and the rounding) inside the
/// radius, so a margin of 2.5 keeps the capturer's dots from being orthogonal
/// neighbours of them. Since the disk is convex, the capturer can never
/// enclose a ring dot either.
const INNER_MARGIN: f64 = 2.5;

/// The range of how far from its own dots the capturer grows its group, in
/// king steps: from a compact group to one spread over the inside of the ring.
const MIN_GROWTH_DISTANCE: i64 = 1;
const MAX_GROWTH_DISTANCE: i64 = 4;

/// The sizes of the bases: the cross and both orientations of the triple
/// cross.
const BASE_SIZES: [(u32, u32); 3] = [(2, 2), (3, 4), (4, 3)];

/// The center of a base of `size` lines placed at `offset`.
fn base_center(offset: u32, size: u32) -> f64 {
  f64::from(offset) + f64::from(size - 1) / 2.0
}

/// The distance from `center` to the nearer edge of a side of `field_size`.
fn room(field_size: u32, center: f64) -> f64 {
  center.min(f64::from(field_size - 1) - center)
}

/// The largest ring radius any base placement allows on a field of the given
/// size.
pub(crate) fn max_radius(width: u32, height: u32) -> f64 {
  let best = |field_size: u32, size: u32| {
    offset_range(field_size, size)
      .map(|offset| room(field_size, base_center(offset, size)))
      .fold(f64::NEG_INFINITY, f64::max)
  };
  BASE_SIZES
    .iter()
    .map(|&(w, h)| best(width, w).min(best(height, h)))
    .fold(f64::NEG_INFINITY, f64::max)
    - EDGE_MARGIN
}

/// Whether the ring opening can be played on a field of the given size.
pub fn ring_fits(width: u32, height: u32) -> bool {
  width.min(height) >= RING_MIN_SIDE
}

/// Picks the ring dots: `count` dots spread uniformly along the circle with a
/// random phase, each shifted a little along and across it, then rounded to
/// the field. Dots that coincide with or touch (also diagonally) an earlier
/// one are dropped, so the ring can't form a closed chain by itself. The
/// result is shuffled.
fn ring_points<R: Rng>(
  width: u32,
  height: u32,
  cx: f64,
  cy: f64,
  radius: f64,
  count: usize,
  rng: &mut R,
) -> Vec<(u32, u32)> {
  let phase = rng.random_range(0.0..2.0 * PI);

  let mut result: Vec<(u32, u32)> = Vec::with_capacity(count);
  for i in 0..count {
    let angle = phase + 2.0 * PI * (i as f64 + rng.random_range(-ANGLE_SHIFT..=ANGLE_SHIFT)) / count as f64;
    let r = radius + rng.random_range(-RADIUS_SHIFT..=RADIUS_SHIFT);
    let x = (cx + r * angle.cos()).round();
    let y = (cy + r * angle.sin()).round();
    if x < 0.0 || y < 0.0 || x > f64::from(width - 1) || y > f64::from(height - 1) {
      continue;
    }
    let (x, y) = (x as u32, y as u32);
    if result
      .iter()
      .any(|&(rx, ry)| rx.abs_diff(x) <= 1 && ry.abs_diff(y) <= 1)
    {
      continue;
    }
    result.push((x, y));
  }

  result.shuffle(rng);
  result
}

/// Whether the capturer may put a dot at `pos`: it's free and not inside an
/// empty base, where a dot would be pointless.
fn is_free(field: &Field, pos: Pos) -> bool {
  field.is_putting_allowed(pos) && field.cell(pos).get_empty_base_player().is_none()
}

/// The next move of the capturer, see [`ring`].
fn capturer_move<R: Rng>(
  field: &Field,
  capturer: Player,
  targets: &[Pos],
  disk: &[Pos],
  growth_distance: i64,
  rng: &mut R,
) -> Option<Pos> {
  let encircler = capturer.next();

  // A live base dot of the encircler with no live encircler dot next to it is
  // captured once its free orthogonal neighbours are taken. The capturer goes
  // for the one with the fewest of them, so that a dot is captured early.
  let free_neighbours = |target: Pos| {
    field
      .directions(target)
      .into_iter()
      .filter(|&n| is_free(field, n) && disk.contains(&n))
  };
  let closest = targets
    .iter()
    .copied()
    .filter(|&target| {
      field.cell(target).is_live_players_point(encircler)
        && field
          .directions(target)
          .iter()
          .all(|&n| !field.cell(n).is_live_players_point(encircler))
    })
    .map(|target| (free_neighbours(target).count(), target))
    .filter(|&(count, _)| count > 0)
    .min_by_key(|&(count, _)| count);
  if let Some((_, target)) = closest {
    let attacks = free_neighbours(target).collect::<Vec<_>>();
    return Some(attacks[rng.random_range(0..attacks.len())]);
  }

  // Dots connected to each other are enclosed together: taking all the free
  // orthogonal neighbours of a group encloses it.
  let attacks = disk
    .iter()
    .copied()
    .filter(|&pos| {
      is_free(field, pos)
        && field
          .directions(pos)
          .iter()
          .any(|&n| targets.contains(&n) && field.cell(n).is_live_players_point(encircler))
    })
    .collect::<Vec<_>>();
  if !attacks.is_empty() {
    return Some(attacks[rng.random_range(0..attacks.len())]);
  }

  // Nothing left to capture: grow the group.
  let width = i64::from(field.width());
  let height = i64::from(field.height());
  let growth = disk
    .iter()
    .copied()
    .filter(|&pos| {
      if !is_free(field, pos) {
        return false;
      }
      let (x, y) = field.to_xy(pos);
      let (x, y) = (i64::from(x), i64::from(y));
      (-growth_distance..=growth_distance).any(|dx| {
        (-growth_distance..=growth_distance).any(|dy| {
          let (nx, ny) = (x + dx, y + dy);
          (0..width).contains(&nx)
            && (0..height).contains(&ny)
            && field
              .cell(field.to_pos(nx as u32, ny as u32))
              .is_live_players_point(capturer)
        })
      })
    })
    .collect::<Vec<_>>();
  if growth.is_empty() {
    None
  } else {
    Some(growth[rng.random_range(0..growth.len())])
  }
}

/// Places a wide ring opening, meant to train against wide captures, which
/// self-play rarely makes on its own.
///
/// Coordinates are counted from 0, so a point has `0 <= x < width` and
/// `0 <= y < height`. Moves alternate between the players starting with the
/// first one, and there is an even number of them, so the first player moves
/// next. The opening is built as follows:
///
/// 1. Radius. Uniform from [`MIN_RADIUS`] to the largest radius any base
///    placement allows with [`EDGE_MARGIN`] to the edges, see [`max_radius`].
/// 2. Base. A [`cross`] or a [`triple_cross`] with equal probability, redrawn
///    until the ring fits around its center. Large rings thus only go with
///    bases near the field center.
/// 3. Roles. One player, chosen at random, is the encircler, and the other is
///    the capturer.
/// 4. Ring. `round(2 * PI * radius / spacing)` dots, with the spacing uniform
///    from [`MIN_SPACING`] to [`MAX_SPACING`], are placed around the base
///    center as described in [`ring_points`], with no two of them touching.
///    Only a random part of them is put: a fraction uniform from
///    [`MIN_PLACED`] to 1, rounded up, or more if the capturer needs more
///    moves to capture a base dot.
/// 5. Moves. The players move in turns, the encircler putting the ring dots
///    and the capturer moving within the disk of the ring radius minus
///    [`INNER_MARGIN`]. The capturer first takes free orthogonal neighbours of
///    the encircler's base dots, which encloses and captures them, going for
///    the dot closest to being captured first, and then
///    grows its group with dots within a distance of its own, uniform from
///    [`MIN_GROWTH_DISTANCE`] to [`MAX_GROWTH_DISTANCE`] king steps for the
///    whole opening. The capturer can neither reach nor enclose the ring, so the ring is
///    never broken, and since no two ring dots touch, it's never closed either.
///    The opening ends when the placed part of the ring is put and at least
///    one base dot is captured, or when either player runs out of moves,
///    dropping an unfinished pair of moves.
///
/// Since the roles are random, the side to move after the opening is either
/// the encircler, who may try to close the ring, or the capturer, who has to
/// break out of it.
///
/// Must only be called when [`ring_fits`] holds.
pub fn ring<R: Rng>(width: u32, height: u32, rng: &mut R) -> Vec<(u32, u32)> {
  debug_assert!(ring_fits(width, height));

  let radius = rng.random_range(MIN_RADIUS..=max_radius(width, height));

  // Terminates since the placement giving the largest radius is among the
  // drawn ones. The base center is the average of its points.
  let (base, cx, cy) = loop {
    let base = if rng.random() {
      cross(width, height, rng)
    } else {
      triple_cross(width, height, rng)
    };
    let len = base.len() as f64;
    let cx = base.iter().map(|&(x, _)| f64::from(x)).sum::<f64>() / len;
    let cy = base.iter().map(|&(_, y)| f64::from(y)).sum::<f64>() / len;
    if room(width, cx).min(room(height, cy)) - EDGE_MARGIN >= radius {
      break (base, cx, cy);
    }
  };

  let spacing = rng.random_range(MIN_SPACING..=MAX_SPACING);
  let count = ((2.0 * PI * radius / spacing).round() as usize).max(3);
  let ring = ring_points(width, height, cx, cy, radius, count, rng);
  // The ring dots are shuffled, so the first ones are a random part of them.
  let placed = (count as f64 * rng.random_range(MIN_PLACED..=1.0)).ceil() as usize;
  let growth_distance = rng.random_range(MIN_GROWTH_DISTANCE..=MAX_GROWTH_DISTANCE);

  let mut field = Field::new_from_rng(width, height, rng);
  let encircler = if rng.random() { Player::Red } else { Player::Black };
  let capturer = encircler.next();

  let mut player = Player::Red;
  let mut targets = Vec::new();
  for &(x, y) in &base {
    let pos = field.to_pos(x, y);
    assert!(field.put_point(pos, player));
    if player == encircler {
      targets.push(pos);
    }
    player = player.next();
  }

  let disk_radius = radius - INNER_MARGIN;
  let disk = (0..height)
    .flat_map(|y| (0..width).map(move |x| (x, y)))
    .filter(|&(x, y)| {
      let dx = f64::from(x) - cx;
      let dy = f64::from(y) - cy;
      dx * dx + dy * dy <= disk_radius * disk_radius
    })
    .map(|(x, y)| field.to_pos(x, y))
    .collect::<Vec<_>>();

  let mut ring = ring
    .into_iter()
    .map(|(x, y)| field.to_pos(x, y))
    .collect::<Vec<_>>()
    .into_iter();
  let mut next_move = |field: &Field, player: Player, rng: &mut R| {
    if player == encircler {
      ring.find(|&pos| field.is_putting_allowed(pos))
    } else {
      capturer_move(field, capturer, &targets, &disk, growth_distance, rng)
    }
  };

  let mut moves = base;
  // The base has an even number of moves, so every pair starts with Red.
  // The ring goes on past the placed part until the capturer captures one of
  // the encircler's base dots.
  let mut pairs = 0;
  while pairs < placed || targets.iter().all(|&pos| !field.cell(pos).is_captured()) {
    let Some(first) = next_move(&field, Player::Red, rng) else {
      break;
    };
    assert!(field.put_point(first, Player::Red));
    let Some(second) = next_move(&field, Player::Black, rng) else {
      break;
    };
    assert!(field.put_point(second, Player::Black));
    moves.push(field.to_xy(first));
    moves.push(field.to_xy(second));
    pairs += 1;
  }

  moves
}
