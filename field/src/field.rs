use rand::Rng;

use crate::cell::Cell;
use crate::player::Player;
use crate::points_vec::PointsVec;
use crate::zobrist::Zobrist;
use std::{collections::VecDeque, fmt, num::NonZeroUsize, ops::Index, sync::Arc};

pub type Pos = usize;
pub type NonZeroPos = NonZeroUsize;
pub type Hash = u64;

#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Neighbor(usize);

impl Neighbor {
  const N: Self = Self(0);
  const E: Self = Self(2);
  const S: Self = Self(4);
  const W: Self = Self(6);

  //  * . .   x . *   . x x   . . .
  //  . o .   x o .   . o .   . o x
  //  x x .   . . .   . . *   * . x
  //  o - center pos
  //  x - pos
  //  * - result
  #[inline(always)]
  fn first_next(self) -> Self {
    Self(((self.0 + 6) | 1) & 7)
  }

  #[inline(always)]
  fn apply(self, neighbor_offsets: &[isize; 8], pos: Pos) -> Pos {
    pos.wrapping_add_signed(neighbor_offsets[self.0])
  }
}

const SWAR_ONES: u64 = 0x0101_0101_0101_0101;
const SWAR_LOWS: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const SWAR_HIGHS: u64 = 0x8080_8080_8080_8080;

/// Cells of all 8 neighbors packed into a u64, byte `i` is the cell in the
/// direction `Neighbor(i)`. All neighbors of `pos` must be within the field.
#[inline(always)]
fn neighbor_cells(points: &PointsVec<Cell>, stride: u32, pos: Pos) -> u64 {
  let stride = stride as Pos;
  let pos_n = pos - stride;
  let pos_s = pos + stride;
  (points[pos_n].0 as u64)
    | (points[pos_n + 1].0 as u64) << 8
    | (points[pos + 1].0 as u64) << 16
    | (points[pos_s + 1].0 as u64) << 24
    | (points[pos_s].0 as u64) << 32
    | (points[pos_s - 1].0 as u64) << 40
    | (points[pos - 1].0 as u64) << 48
    | (points[pos_n - 1].0 as u64) << 56
}

/// The highest bit of byte `i` of the result is set if byte `i` of `cells`
/// masked with `mask` equals `pattern`. `mask` must not include the highest bit.
#[inline(always)]
fn masked_eq(cells: u64, mask: u8, pattern: u8) -> u64 {
  let t = (cells ^ (pattern as u64 * SWAR_ONES)) & (mask as u64 * SWAR_ONES);
  // bytes of t are below 0x80 so the per-byte additions don't carry over
  !((t + SWAR_LOWS) | t) & SWAR_HIGHS
}

/// The highest bit of byte `i` of the result is set if the neighbor in the
/// direction `Neighbor(i)` is a live point of `player`.
#[inline(always)]
fn live_players_mask(cells: u64, player: Player) -> u64 {
  masked_eq(
    cells,
    Cell::PUT_BIT | Cell::CAPTURED_BIT | Cell::PLAYER_BIT,
    Cell::PUT_BIT | player.to_bool() as u8,
  )
}

/// The orthogonal neighbors in a ring of 8 as [`Field::live_ring`] returns
/// them: north, east, south and west.
pub const ORTHOGONAL: u8 = 0b0101_0101;

/// A ring of 8 bits from a mask with the highest bit of byte `i` set for the
/// neighbor in the direction `Neighbor(i)`, see [`masked_eq`].
#[inline(always)]
fn ring_bits(mask: u64) -> u8 {
  // Shifted down to the low bit of its byte, the multiplication adds every
  // byte into the highest one, each at its own bit.
  ((mask >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

/// The number of separate runs of dots in a ring of 8 neighbors as
/// [`Field::live_ring`] returns them: of the 4 orthogonal neighbors that are
/// not dots, the ones followed clockwise by a dot, diagonal or orthogonal.
/// Diagonal dots connect, so a run is broken only by a missing orthogonal
/// neighbor.
#[inline]
pub const fn ring_groups(ring: u8) -> u32 {
  (!ring & (ring.rotate_right(1) | ring.rotate_right(2)) & ORTHOGONAL).count_ones()
}

/// Selects the value belonging to `player`.
#[inline(always)]
fn by_player<T>(player: Player, red: T, black: T) -> T {
  match player {
    Player::Red => red,
    Player::Black => black,
  }
}

/// The splitmix64 finalizer, a bijective mix of all 64 bits.
#[cfg(feature = "areas-hash")]
#[inline]
fn mix64(mut z: u64) -> u64 {
  z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
  z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
  z ^ (z >> 31)
}

/// The part of the hash that depends on the score. Equivalent territories can
/// hold different numbers of captured dots, so the score isn't implied by the
/// rest of the hash.
#[cfg(feature = "areas-hash")]
#[inline]
pub(crate) fn score_hash(red_score: i32) -> Hash {
  if red_score == 0 {
    0
  } else {
    mix64(red_score as u64 ^ 0x2545_F491_4F6C_DD1D)
  }
}

/// The part of the hash that an area with territory adds, see
/// [`Field::hash`].
#[cfg(feature = "areas-hash")]
#[inline]
pub(crate) fn area_term(cells_hash: Hash, free: u32, owner: Player, buried_hash: Hash) -> Hash {
  mix64(
    cells_hash
      ^ (free as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
      ^ (owner.to_bool() as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93),
  ) ^ buried_hash
}

/// A node of the union-find over areas: orthogonally connected cells with the
/// same owner, that is the owner's uncaptured dots and the cells the owner
/// captured. An area can grow and merge, and it can be captured only as a
/// whole: a ring is diagonally connected, so it can't cut an orthogonally
/// connected area. So the union-find never has to split.
///
/// Inside captures only the number of empty cells matters: the score already
/// counts the captured dots, and a recapture or a grounding takes the area as
/// a whole. So the hash of an area with territory replaces the positions of
/// the dots in it with the area's cells and the number of its empty cells.
///
/// The fields other than `parent` are valid only at a root.
#[cfg(feature = "areas-hash")]
#[derive(Clone, Copy, PartialEq, Debug)]
struct AreaNode {
  parent: u32,
  size: u32,
  /// The number of empty cells, all of them captured.
  free: u32,
  /// The number of captured cells and of buried dots, the owner's dots with
  /// all orthogonal neighbors owned. If it's 0 the dots describe the area.
  territory: u32,
  /// XOR of the area keys of all cells.
  cells_hash: Hash,
  /// XOR of the dot keys of the owner's buried dots, that cancels them in the
  /// hash: their positions don't matter.
  buried_hash: Hash,
}

#[cfg(feature = "areas-hash")]
impl AreaNode {
  #[inline]
  fn new(pos: Pos, cells_hash: Hash) -> Self {
    Self {
      parent: pos as u32,
      size: 1,
      free: 0,
      territory: 0,
      cells_hash,
      buried_hash: 0,
    }
  }

  /// The part of the hash that this area adds when it's the root of an area
  /// of `owner`.
  #[inline]
  fn hash(&self, owner: Player) -> Hash {
    if self.territory == 0 {
      0
    } else {
      area_term(self.cells_hash, self.free, owner, self.buried_hash)
    }
  }

  #[inline]
  fn absorb(&mut self, other: &AreaNode) {
    self.size += other.size;
    self.free += other.free;
    self.territory += other.territory;
    self.cells_hash ^= other.cells_hash;
    self.buried_hash ^= other.buried_hash;
  }
}

#[derive(Clone, PartialEq)]
struct FieldChange {
  score_red: i32,
  score_black: i32,
  non_grounded_red: u32,
  non_grounded_black: u32,
  hash: Hash,
  cell_changes: usize,
  #[cfg(feature = "areas-hash")]
  area_changes: usize,
  #[cfg(feature = "dsu")]
  dsu_changes: usize,
  #[cfg(feature = "dsu")]
  dsu_size_change: Option<(Pos, u32)>,
}

impl FieldChange {
  #[inline]
  fn red_score(&self) -> i32 {
    self.score_red - self.score_black
  }
}

#[derive(Clone, Copy, PartialEq)]
enum IntersectionState {
  None,
  Up,
  Target,
  Down,
}

#[derive(Clone)]
pub struct Field {
  pub stride: u32,
  pub score_red: i32,
  pub score_black: i32,
  pub non_grounded_red: u32,
  pub non_grounded_black: u32,
  pub moves: Vec<Pos>,
  pub points: PointsVec<Cell>,
  neighbor_offsets: [isize; 8],
  #[cfg(feature = "dsu")]
  dsu: PointsVec<Pos>,
  #[cfg(feature = "dsu")]
  dsu_size: PointsVec<u32>,
  cell_changes: Vec<(Pos, Cell)>,
  #[cfg(feature = "dsu")]
  dsu_changes: Vec<(Pos, Pos)>,
  changes: Vec<FieldChange>,
  #[cfg(feature = "areas-hash")]
  areas: PointsVec<AreaNode>,
  #[cfg(feature = "areas-hash")]
  area_changes: Vec<(u32, AreaNode)>,
  #[cfg(feature = "areas-hash")]
  area_buried: Vec<Pos>,
  zobrist: Arc<Zobrist<Hash>>,
  hash: Hash,
  chains: [(Vec<Pos>, Pos); 3],
  buffer: Vec<Pos>,
  pub q: VecDeque<Pos>,
}

impl PartialEq for Field {
  fn eq(&self, other: &Self) -> bool {
    self.hash == other.hash
      && self.stride == other.stride
      && self.length() == other.length()
      && self.moves == other.moves
  }
}

#[inline]
pub fn length(width: u32, height: u32) -> Pos {
  (width as Pos + 1) * (height as Pos + 2) + 1
}

#[inline]
pub fn to_pos(stride: u32, x: u32, y: u32) -> Pos {
  (y as Pos + 1) * stride as Pos + x as Pos + 1
}

#[inline]
pub fn to_x(stride: u32, pos: Pos) -> u32 {
  (pos % stride as Pos - 1) as u32
}

#[inline]
pub fn to_xy(stride: u32, pos: Pos) -> (u32, u32) {
  (to_x(stride, pos), to_y(stride, pos))
}

#[inline]
pub fn to_y(stride: u32, pos: Pos) -> u32 {
  (pos / stride as Pos - 1) as u32
}

#[inline]
pub fn n(stride: u32, pos: Pos) -> Pos {
  pos - stride as Pos
}

#[inline]
pub fn s(stride: u32, pos: Pos) -> Pos {
  pos + stride as Pos
}

#[inline]
pub fn w(pos: Pos) -> Pos {
  pos - 1
}

#[inline]
pub fn e(pos: Pos) -> Pos {
  pos + 1
}

#[inline]
pub fn nw(stride: u32, pos: Pos) -> Pos {
  n(stride, w(pos))
}

#[inline]
pub fn ne(stride: u32, pos: Pos) -> Pos {
  n(stride, e(pos))
}

#[inline]
pub fn sw(stride: u32, pos: Pos) -> Pos {
  s(stride, w(pos))
}

#[inline]
pub fn se(stride: u32, pos: Pos) -> Pos {
  s(stride, e(pos))
}

pub fn is_near(stride: u32, pos1: Pos, pos2: Pos) -> bool {
  n(stride, pos1) == pos2
    || s(stride, pos1) == pos2
    || w(pos1) == pos2
    || e(pos1) == pos2
    || nw(stride, pos1) == pos2
    || ne(stride, pos1) == pos2
    || sw(stride, pos1) == pos2
    || se(stride, pos1) == pos2
}

pub fn is_corner(width: u32, height: u32, pos: Pos) -> bool {
  let stride = width + 1;
  pos == to_pos(stride, 0, 0)
    || pos == to_pos(stride, width - 1, 0)
    || pos == to_pos(stride, 0, height - 1)
    || pos == to_pos(stride, width - 1, height - 1)
}

/// (dx, dy) of a step between two adjacent positions
#[inline(always)]
fn delta_to_direction(delta: isize, stride: u32) -> (i32, i32) {
  let dy = (delta > 1) as i32 - (delta < -1) as i32;
  let dx = (delta - dy as isize * stride as isize) as i32;
  (dx, dy)
}

#[inline]
fn get_intersection_state(rel_x: i32, rel_y: i32) -> IntersectionState {
  if rel_x <= 0 {
    match rel_y {
      1 => IntersectionState::Up,
      0 => IntersectionState::Target,
      -1 => IntersectionState::Down,
      _ => IntersectionState::None,
    }
  } else {
    IntersectionState::None
  }
}

/// `ring` must be a closed chain of adjacent positions
pub fn is_point_inside_ring(stride: u32, pos: Pos, ring: &[Pos]) -> bool {
  let (pos_x, pos_y) = to_xy(stride, pos);
  let (begin_x, begin_y) = to_xy(stride, ring[0]);
  // coordinates of ring points relative to pos are tracked incrementally
  let rel_begin_x = begin_x as i32 - pos_x as i32;
  let rel_begin_y = begin_y as i32 - pos_y as i32;
  let mut rel_x = rel_begin_x;
  let mut rel_y = rel_begin_y;
  let mut prev_pos = ring[0];
  let mut intersections = 0u32;
  let mut state = IntersectionState::None;
  for &next_pos in ring {
    let (dx, dy) = delta_to_direction(next_pos as isize - prev_pos as isize, stride);
    rel_x += dx;
    rel_y += dy;
    prev_pos = next_pos;
    match get_intersection_state(rel_x, rel_y) {
      IntersectionState::None => {
        state = IntersectionState::None;
      }
      IntersectionState::Up => {
        if state == IntersectionState::Down {
          intersections += 1;
        }
        state = IntersectionState::Up;
      }
      IntersectionState::Down => {
        if state == IntersectionState::Up {
          intersections += 1;
        }
        state = IntersectionState::Down;
      }
      IntersectionState::Target => {}
    }
  }
  if state == IntersectionState::Up || state == IntersectionState::Down {
    let mut rel_x = rel_begin_x;
    let mut rel_y = rel_begin_y;
    let mut iter = ring.iter();
    let mut prev_pos = *iter.next().unwrap();
    let mut begin_state = get_intersection_state(rel_x, rel_y);
    while begin_state == IntersectionState::Target {
      let next_pos = *iter.next().unwrap();
      let (dx, dy) = delta_to_direction(next_pos as isize - prev_pos as isize, stride);
      rel_x += dx;
      rel_y += dy;
      prev_pos = next_pos;
      begin_state = get_intersection_state(rel_x, rel_y);
    }
    if state == IntersectionState::Up && begin_state == IntersectionState::Down
      || state == IntersectionState::Down && begin_state == IntersectionState::Up
    {
      intersections += 1;
    }
  }
  intersections % 2 == 1
}

pub fn directions(stride: u32, pos: Pos) -> [Pos; 4] {
  [n(stride, pos), s(stride, pos), w(pos), e(pos)]
}

pub fn directions_diag(stride: u32, pos: Pos) -> [Pos; 8] {
  [
    n(stride, pos),
    s(stride, pos),
    w(pos),
    e(pos),
    nw(stride, pos),
    ne(stride, pos),
    sw(stride, pos),
    se(stride, pos),
  ]
}

pub fn wave_loop<F: FnMut(Pos) -> bool>(q: &mut VecDeque<Pos>, stride: u32, mut cond: F) {
  while let Some(pos) = q.pop_front() {
    q.extend(directions(stride, pos).into_iter().filter(|&pos| cond(pos)))
  }
}

pub fn wave<F: FnMut(Pos) -> bool>(q: &mut VecDeque<Pos>, stride: u32, start_pos: Pos, mut cond: F) {
  if !cond(start_pos) {
    return;
  }
  q.clear();
  q.push_back(start_pos);
  wave_loop(q, stride, cond);
}

pub fn wave_diag_loop<F: FnMut(Pos) -> bool>(q: &mut VecDeque<Pos>, stride: u32, mut cond: F) {
  while let Some(pos) = q.pop_front() {
    q.extend(directions_diag(stride, pos).into_iter().filter(|&pos| cond(pos)))
  }
}

pub fn wave_diag<F: FnMut(Pos) -> bool>(q: &mut VecDeque<Pos>, stride: u32, start_pos: Pos, mut cond: F) {
  if !cond(start_pos) {
    return;
  }
  q.clear();
  q.push_back(start_pos);
  wave_diag_loop(q, stride, cond);
}

#[inline]
pub fn manhattan(stride: u32, pos1: Pos, pos2: Pos) -> u32 {
  (i32::abs(to_x(stride, pos1) as i32 - to_x(stride, pos2) as i32)
    + i32::abs(to_y(stride, pos1) as i32 - to_y(stride, pos2) as i32)) as u32
}

#[inline]
pub fn euclidean(stride: u32, pos1: Pos, pos2: Pos) -> u32 {
  let a = to_x(stride, pos1) as i32 - to_x(stride, pos2) as i32;
  let b = to_y(stride, pos1) as i32 - to_y(stride, pos2) as i32;
  (a * a + b * b) as u32
}

struct InputPoints {
  points: [(Neighbor, Pos); 4],
  len: u8,
}

impl InputPoints {
  #[inline(always)]
  fn new() -> Self {
    Self {
      points: [(Neighbor::N, 0); 4],
      len: 0,
    }
  }

  #[cfg(feature = "dsu")]
  #[inline(always)]
  fn push(&mut self, item: (Neighbor, Pos)) {
    self.points[self.len as usize] = item;
    self.len += 1;
  }

  #[inline(always)]
  fn len(&self) -> usize {
    self.len as usize
  }

  #[cfg(feature = "dsu")]
  #[inline(always)]
  fn first(&self) -> Option<&(Neighbor, Pos)> {
    if self.len > 0 { Some(&self.points[0]) } else { None }
  }

  #[inline(always)]
  fn as_slice(&self) -> &[(Neighbor, Pos)] {
    &self.points[..self.len as usize]
  }
}

impl Index<usize> for InputPoints {
  type Output = (Neighbor, Pos);
  #[inline(always)]
  fn index(&self, index: usize) -> &Self::Output {
    &self.points[index]
  }
}

/// Direction of the first neighbor of `center_pos`, starting from `direction`
/// clockwise, that is a live point of `player`. Returns None if a bad point is
/// encountered first. There must be such a live or bad neighbor.
#[inline(always)]
fn first_live_neighbor(
  points: &PointsVec<Cell>,
  stride: u32,
  center_pos: Pos,
  player: Player,
  direction: Neighbor,
) -> Option<Neighbor> {
  let cells = neighbor_cells(points, stride, center_pos);
  // the highest bit of a byte marks a live point, the bit of BAD_BIT a bad one
  let live_or_bad = live_players_mask(cells, player) | cells & (Cell::BAD_BIT as u64 * SWAR_ONES);
  let rotated = live_or_bad.rotate_right(8 * direction.0 as u32);
  debug_assert!(rotated != 0);
  let index = rotated.trailing_zeros();
  if index & 7 != 7 {
    // the first suitable neighbor is a bad one
    None
  } else {
    Some(Neighbor((direction.0 + index as usize / 8) & 7))
  }
}

/// Direction of the first neighbor of `center_pos`, starting from `direction`
/// clockwise, that is a live bound point of `player`. There must be such a
/// neighbor.
#[inline(always)]
fn first_bound_neighbor(
  points: &PointsVec<Cell>,
  stride: u32,
  center_pos: Pos,
  player: Player,
  direction: Neighbor,
) -> Neighbor {
  let cells = neighbor_cells(points, stride, center_pos);
  let bound = masked_eq(
    cells,
    Cell::PUT_BIT | Cell::CAPTURED_BIT | Cell::PLAYER_BIT | Cell::BOUND_BIT,
    Cell::PUT_BIT | Cell::BOUND_BIT | player.to_bool() as u8,
  );
  let rotated = bound.rotate_right(8 * direction.0 as u32);
  debug_assert!(rotated != 0);
  Neighbor((direction.0 + rotated.trailing_zeros() as usize / 8) & 7)
}

fn get_input_points(stride: u32, points: &PointsVec<Cell>, center_pos: Pos, player: Player) -> InputPoints {
  let mut inp_points = InputPoints::new();

  let live = live_players_mask(neighbor_cells(points, stride, center_pos), player);
  let has = |direction: Neighbor| live & 1 << (direction.0 * 8 + 7) != 0;

  // a group is pushed if the cardinal direction is empty but one of the two
  // directions clockwise from it is live, the first of them being the
  // direction to start the chain search from
  for (cardinal, pos) in [
    (Neighbor::W, center_pos - 1),
    (Neighbor::S, center_pos + stride as Pos),
    (Neighbor::E, center_pos + 1),
    (Neighbor::N, center_pos - stride as Pos),
  ] {
    let diag = Neighbor((cardinal.0 + 1) & 7);
    let next = Neighbor((cardinal.0 + 2) & 7);
    let has_diag = has(diag);
    let direction = if has_diag { diag } else { next };
    inp_points.points[inp_points.len as usize] = (direction, pos);
    inp_points.len += (!has(cardinal) & (has_diag | has(next))) as u8;
  }

  inp_points
}

fn build_chain(
  neighbor_offsets: &[isize; 8],
  stride: u32,
  points: &mut PointsVec<Cell>,
  chain: &mut Vec<Pos>,
  start_pos: Pos,
  player: Player,
  mut direction: Neighbor,
) -> bool {
  let mut center_pos = direction.apply(neighbor_offsets, start_pos);
  chain.clear();
  chain.push(start_pos);
  chain.push(center_pos);
  points[center_pos].set_tag();
  loop {
    direction = match first_live_neighbor(points, stride, center_pos, player, direction.first_next()) {
      Some(direction) => direction,
      None => {
        for &pos in &*chain {
          points[pos].clear_tag();
        }
        chain.clear(); // used as a mark for reaching border
        return false;
      }
    };
    let pos = direction.apply(neighbor_offsets, center_pos);
    if pos == start_pos {
      break;
    }
    if points[pos].is_tagged() {
      while *chain.last().unwrap() != pos {
        points[*chain.last().unwrap()].clear_tag();
        chain.pop();
      }
    } else {
      points[pos].set_tag();
      chain.push(pos);
    }
    center_pos = pos;
  }
  let mut x = 0i32;
  let mut y = 0i32;
  let mut base_area = 0i32;
  let mut prev_pos = start_pos;
  for &pos in chain.iter().skip(1) {
    let (dx, dy) = delta_to_direction(pos as isize - prev_pos as isize, stride);
    base_area += x * dy - y * dx;
    x += dx;
    y += dy;
    prev_pos = pos;
    points[pos].clear_tag();
  }
  let (dx, dy) = delta_to_direction(start_pos as isize - prev_pos as isize, stride);
  base_area += x * dy - y * dx;
  base_area < 0
}

fn find_chain(
  neighbor_offsets: &[isize; 8],
  stride: u32,
  points: &mut PointsVec<Cell>,
  chain: &mut Vec<Pos>,
  start_pos: Pos,
  player: Player,
  mut direction: Neighbor,
) -> bool {
  let mut center_pos = direction.apply(neighbor_offsets, start_pos);
  let (mut x, mut y) = delta_to_direction(center_pos as isize - start_pos as isize, stride);
  let mut base_area = 0i32;
  chain.clear();
  chain.push(start_pos);
  loop {
    chain.push(center_pos);
    direction = first_bound_neighbor(points, stride, center_pos, player, direction.first_next());
    let pos = direction.apply(neighbor_offsets, center_pos);
    let (dx, dy) = delta_to_direction(pos as isize - center_pos as isize, stride);
    base_area += x * dy - y * dx;
    if pos == start_pos {
      break;
    }
    x += dx;
    y += dy;
    center_pos = pos;
  }
  base_area < 0 && chain.len() > 2
}

impl Field {
  #[inline]
  pub fn width(&self) -> u32 {
    self.stride - 1
  }

  pub fn height(&self) -> u32 {
    self.length() as u32 / self.stride - 2
  }

  #[inline]
  pub fn to_pos(&self, x: u32, y: u32) -> Pos {
    to_pos(self.stride, x, y)
  }

  #[inline]
  pub fn to_x(&self, pos: Pos) -> u32 {
    to_x(self.stride, pos)
  }

  #[inline]
  pub fn to_xy(&self, pos: Pos) -> (u32, u32) {
    to_xy(self.stride, pos)
  }

  #[inline]
  pub fn to_y(&self, pos: Pos) -> u32 {
    to_y(self.stride, pos)
  }

  #[inline]
  pub fn n(&self, pos: Pos) -> Pos {
    n(self.stride, pos)
  }

  #[inline]
  pub fn s(&self, pos: Pos) -> Pos {
    s(self.stride, pos)
  }

  #[inline]
  pub fn w(&self, pos: Pos) -> Pos {
    w(pos)
  }

  #[inline]
  pub fn e(&self, pos: Pos) -> Pos {
    e(pos)
  }

  #[inline]
  pub fn nw(&self, pos: Pos) -> Pos {
    nw(self.stride, pos)
  }

  #[inline]
  pub fn ne(&self, pos: Pos) -> Pos {
    ne(self.stride, pos)
  }

  #[inline]
  pub fn sw(&self, pos: Pos) -> Pos {
    sw(self.stride, pos)
  }

  #[inline]
  pub fn se(&self, pos: Pos) -> Pos {
    se(self.stride, pos)
  }

  #[inline]
  pub fn directions(&self, pos: Pos) -> [Pos; 4] {
    directions(self.stride, pos)
  }

  #[inline]
  pub fn directions_diag(&self, pos: Pos) -> [Pos; 8] {
    directions_diag(self.stride, pos)
  }

  #[inline]
  pub fn min_pos(&self) -> Pos {
    self.stride as usize + 1
  }

  #[inline]
  pub fn max_pos(&self) -> Pos {
    self.length() - self.stride as usize - 2
  }

  #[inline]
  pub fn min_to_max(&self) -> &[Cell] {
    let min_pos = self.min_pos();
    let max_pos = self.max_pos();
    &self.points.0[min_pos..=max_pos]
  }

  #[inline]
  pub fn min_to_max_mut(&mut self) -> &mut [Cell] {
    let min_pos = self.min_pos();
    let max_pos = self.max_pos();
    &mut self.points.0[min_pos..=max_pos]
  }

  #[inline]
  pub fn is_near(&self, pos1: Pos, pos2: Pos) -> bool {
    is_near(self.stride, pos1, pos2)
  }

  #[inline]
  pub fn cell(&self, pos: Pos) -> Cell {
    self.points[pos]
  }

  #[inline]
  pub fn length(&self) -> usize {
    self.points.0.len()
  }

  #[inline]
  pub fn is_putting_allowed(&self, pos: Pos) -> bool {
    pos < self.length() && self.cell(pos).is_putting_allowed()
  }

  /// Whether one of the 4 orthogonal neighbors of `center_pos` is a live dot
  /// of `player`. Read cell by cell: for 4 neighbors that is cheaper than
  /// building the ring of all 8.
  pub fn has_near_points(&self, center_pos: Pos, player: Player) -> bool {
    self
      .directions(center_pos)
      .into_iter()
      .any(|pos| self.cell(pos).is_live_players_point(player))
  }

  /// Whether one of the 8 neighbors of `center_pos` is a live dot of `player`.
  #[inline]
  pub fn has_near_points_diag(&self, center_pos: Pos, player: Player) -> bool {
    self.live_ring(center_pos, player) != 0
  }

  /// The number of live dots of `player` among the 4 orthogonal neighbors of
  /// `center_pos`. Read cell by cell: for 4 neighbors that is cheaper than
  /// building the ring of all 8.
  pub fn number_near_points(&self, center_pos: Pos, player: Player) -> u32 {
    self
      .directions(center_pos)
      .into_iter()
      .filter(|&pos| self.cell(pos).is_live_players_point(player))
      .count() as u32
  }

  /// The number of live dots of `player` among the 8 neighbors of
  /// `center_pos`.
  #[inline]
  pub fn number_near_points_diag(&self, center_pos: Pos, player: Player) -> u32 {
    self.live_ring(center_pos, player).count_ones()
  }

  /// The number of separate runs of live dots of `player` around
  /// `center_pos`, see [`ring_groups`].
  #[inline]
  pub fn number_near_groups(&self, center_pos: Pos, player: Player) -> u32 {
    ring_groups(self.live_ring(center_pos, player))
  }

  /// The live dots of `player` among the 8 neighbors of `pos`, as bits: bit `i`
  /// is the neighbor in the `i`-th direction clockwise from north, see
  /// [`Self::ring_pos`]. All neighbors of `pos` must be within the field.
  #[inline]
  pub fn live_ring(&self, pos: Pos, player: Player) -> u8 {
    ring_bits(live_players_mask(
      neighbor_cells(&self.points, self.stride, pos),
      player,
    ))
  }

  /// The captured dots of `player` among the 8 neighbors of `pos`, as bits in
  /// the order of [`Self::live_ring`]. All neighbors of `pos` must be within
  /// the field.
  #[inline]
  pub fn captured_ring(&self, pos: Pos, player: Player) -> u8 {
    ring_bits(masked_eq(
      neighbor_cells(&self.points, self.stride, pos),
      Cell::PUT_BIT | Cell::CAPTURED_BIT | Cell::PLAYER_BIT,
      Cell::PUT_BIT | Cell::CAPTURED_BIT | player.to_bool() as u8,
    ))
  }

  /// The neighbor of `pos` in the `direction`-th direction clockwise from
  /// north: north, north-east, east, south-east, south, south-west, west,
  /// north-west.
  #[inline]
  pub fn ring_pos(&self, pos: Pos, direction: usize) -> Pos {
    Neighbor(direction).apply(&self.neighbor_offsets, pos)
  }

  fn set_padding(&mut self) {
    let height = self.height();
    let last = self.length() - 2;
    self.points[last + 1].set_bad();
    for x in 0..self.stride as Pos {
      self.points[x].set_bad();
      self.points[last - x].set_bad();
    }
    for y in 1..=height as Pos {
      self.points[y * (self.stride as Pos)].set_bad();
    }
  }

  pub fn new(width: u32, height: u32, zobrist: Arc<Zobrist<Hash>>) -> Field {
    let length = length(width, height);
    debug_assert!(zobrist.hashes.0.len() >= 3 * length);
    let stride = width + 1;
    let s = stride as isize;
    let neighbor_offsets = [
      -s,     // N
      -s + 1, // NE
      1,      // E
      s + 1,  // SE
      s,      // S
      s - 1,  // SW
      -1,     // W
      -s - 1, // NW
    ];
    let mut field = Field {
      stride,
      score_red: 0,
      score_black: 0,
      non_grounded_red: 0,
      non_grounded_black: 0,
      moves: Vec::with_capacity(length),
      points: vec![Cell::new(false); length].into(),
      neighbor_offsets,
      #[cfg(feature = "dsu")]
      dsu: PointsVec((0..length).collect()),
      #[cfg(feature = "dsu")]
      dsu_size: vec![1; length].into(),
      cell_changes: Vec::with_capacity(length * 8),
      #[cfg(feature = "dsu")]
      dsu_changes: Vec::with_capacity(length * 4),
      changes: Vec::with_capacity(length),
      #[cfg(feature = "areas-hash")]
      areas: PointsVec((0..length).map(|pos| AreaNode::new(pos, 0)).collect()),
      #[cfg(feature = "areas-hash")]
      area_changes: Vec::with_capacity(length),
      #[cfg(feature = "areas-hash")]
      area_buried: Vec::with_capacity(length),
      zobrist,
      hash: 0,
      chains: [
        (Vec::with_capacity(length), 0),
        (Vec::with_capacity(length), 0),
        (Vec::with_capacity(length), 0),
      ],
      buffer: Vec::with_capacity(length),
      q: VecDeque::with_capacity(length),
    };
    field.set_padding();
    field
  }

  #[inline]
  pub fn new_from_rng<R: Rng>(width: u32, height: u32, rng: &mut R) -> Field {
    let zobrist = Arc::new(Zobrist::new(length(width, height) * 3, rng));
    Field::new(width, height, zobrist)
  }

  #[inline]
  fn save_pos_value(&mut self, pos: Pos) {
    let cell = self.cell(pos);
    self.cell_changes.push((pos, cell));
  }

  #[inline]
  fn dot_key(&self, player: Player, pos: Pos) -> Hash {
    self.zobrist.hashes[self.length() * player as usize + pos]
  }

  #[inline]
  fn area_key(&self, pos: Pos) -> Hash {
    self.zobrist.hashes[self.length() * 2 + pos]
  }

  #[cfg(feature = "areas-hash")]
  #[inline]
  fn set_area(&mut self, pos: Pos, node: AreaNode) {
    self.area_changes.push((pos as u32, self.areas[pos]));
    self.areas[pos] = node;
  }

  #[cfg(feature = "areas-hash")]
  #[inline]
  fn find_area(&self, mut pos: Pos) -> Pos {
    while self.areas[pos].parent as Pos != pos {
      pos = self.areas[pos].parent as Pos;
    }
    pos
  }

  /// Whether a dot of `player` at `pos` is buried: all its orthogonal
  /// neighbors are owned by `player`, the ones for which `owned` returns true.
  /// It can't be needed for a chain since its neighbors are connected
  /// diagonally, so its position doesn't matter.
  #[cfg(feature = "areas-hash")]
  #[inline]
  fn is_buried(&self, pos: Pos, owned: impl Fn(Cell) -> bool) -> bool {
    self
      .directions(pos)
      .into_iter()
      .all(|neighbor| owned(self.cell(neighbor)))
  }

  /// Makes a just put dot `pos` of `player` an area joined with the
  /// orthogonally adjacent areas of `player`.
  #[cfg(feature = "areas-hash")]
  fn join_areas(&mut self, pos: Pos, player: Player) {
    let owned = |cell: Cell| cell.is_owner(player);
    let mut roots = [0; 4];
    let mut roots_count = 0;
    let mut owned_count = 0;
    let mut node = AreaNode::new(pos, self.area_key(pos));
    for neighbor in self.directions(pos) {
      let cell = self.cell(neighbor);
      if !cell.is_owner(player) {
        continue;
      }
      owned_count += 1;
      let root = self.find_area(neighbor);
      if !roots[..roots_count].contains(&root) {
        roots[roots_count] = root;
        roots_count += 1;
      }
      // it wasn't buried before since `pos` was not owned
      if cell.is_put() && !cell.is_captured() && self.is_buried(neighbor, owned) {
        node.territory += 1;
        node.buried_hash ^= self.dot_key(player, neighbor);
      }
    }
    // `pos` was not owned, so its node isn't read after an undo and needs no
    // saving
    if roots_count == 0 {
      self.areas[pos] = node;
      return;
    }
    if owned_count == 4 {
      node.territory += 1;
      node.buried_hash ^= self.dot_key(player, pos);
    }
    let roots = &roots[..roots_count];
    let mut root = roots[0];
    for &other in &roots[1..] {
      if self.areas[other].size > self.areas[root].size {
        root = other;
      }
    }
    for &other in roots {
      let other_node = self.areas[other];
      self.hash ^= other_node.hash(player);
      node.absorb(&other_node);
      if other != root {
        self.set_area(
          other,
          AreaNode {
            parent: root as u32,
            ..other_node
          },
        );
      }
    }
    node.parent = root as u32;
    self.hash ^= node.hash(player);
    self.set_area(root, node);
    self.areas[pos] = AreaNode::new(root, 0);
  }

  /// Turns the cells in `buffer` into one area of `player` with the areas of
  /// `player` around it. Must be called before the cells are captured, while
  /// the captured cells and the chain are tagged.
  ///
  /// The areas of the opponent inside are captured as a whole: a ring is
  /// diagonally connected, so it can't cut an orthogonally connected area. So
  /// their roots are among the captured cells.
  #[cfg(feature = "areas-hash")]
  fn capture_areas(&mut self, player: Player) {
    // newly buried dots
    self.area_buried.clear();
    // the aggregates of the new area, its root is set at the end
    let mut node = AreaNode::new(0, 0);
    node.size = 0;
    // the root of the areas of player merged so far, with the size of its tree
    let mut root = None;
    let mut root_size = 0;
    let buried_after = |cell: Cell| cell.is_owner(player) || cell.is_tagged();
    for i in 0..self.buffer.len() {
      let pos = self.buffer[i];
      let cell = self.cell(pos);
      match cell.get_owner() {
        Some(owner) if owner == player => {
          // an uncaptured dot of player, it's checked as a neighbor below
          continue;
        }
        Some(_) if self.areas[pos].parent as Pos == pos => {
          self.hash ^= self.areas[pos].hash(player.next());
        }
        _ => {}
      }
      node.size += 1;
      node.cells_hash ^= self.area_key(pos);
      if cell.is_put() && cell.get_player() == player {
        // a dot of player captured by the opponent, it's freed
        if self.is_buried(pos, buried_after) {
          node.territory += 1;
          node.buried_hash ^= self.dot_key(player, pos);
        }
      } else {
        node.territory += 1;
        node.free += !cell.is_put() as u32;
      }
    }
    // The cells next to the captured ones, and the uncaptured dots of player
    // among them, are dots of player: the ones of the chain and the bound
    // ones inside it. Their areas are merged with the captured cells, and
    // they can become buried when the captured cells, which are tagged,
    // become owned.
    for i in 0..self.buffer.len() {
      for neighbor in self.directions(self.buffer[i]) {
        if !self.cell(neighbor).is_owner(player) {
          continue;
        }
        let other = self.find_area(neighbor);
        if root != Some(other) {
          let other_node = self.areas[other];
          self.hash ^= other_node.hash(player);
          node.absorb(&other_node);
          match root {
            None => {
              root = Some(other);
              root_size = other_node.size;
            }
            Some(current) => {
              let (parent, child) = if other_node.size > root_size {
                (other, current)
              } else {
                (current, other)
              };
              let child_node = self.areas[child];
              self.set_area(
                child,
                AreaNode {
                  parent: parent as u32,
                  ..child_node
                },
              );
              root = Some(parent);
              root_size += other_node.size;
            }
          }
        }
        if self.is_buried(neighbor, buried_after)
          && !self.is_buried(neighbor, |cell| cell.is_owner(player))
          && !self.area_buried.contains(&neighbor)
        {
          self.area_buried.push(neighbor);
          node.territory += 1;
          node.buried_hash ^= self.dot_key(player, neighbor);
        }
      }
    }
    // the chain is next to the captured cells
    let root = root.unwrap_or(self.buffer[0]);
    node.parent = root as u32;
    self.hash ^= node.hash(player);
    self.set_area(root, node);
    // The trees of the captured areas are kept, only their roots are moved.
    for i in 0..self.buffer.len() {
      let pos = self.buffer[i];
      if pos == root {
        continue;
      }
      match self.cell(pos).get_owner() {
        // a node of a cell that was not owned isn't read after an undo
        None => self.areas[pos] = AreaNode::new(root, 0),
        Some(owner) if owner != player && self.areas[pos].parent as Pos == pos => {
          let pos_node = self.areas[pos];
          self.set_area(
            pos,
            AreaNode {
              parent: root as u32,
              ..pos_node
            },
          );
        }
        _ => {}
      }
    }
  }

  #[cfg(feature = "dsu")]
  #[inline]
  fn save_dsu_value(&mut self, pos: Pos) {
    self.dsu_changes.push((pos, self.dsu[pos]));
  }

  #[cfg(feature = "dsu")]
  #[inline]
  fn save_dsu_size_value(&mut self, pos: Pos) {
    self.changes.last_mut().unwrap().dsu_size_change = Some((pos, self.dsu_size[pos]));
  }

  /// The value a capture XORs the hash with for a dot of `dot_player` at
  /// `pos` that it captures or frees.
  #[inline]
  fn capture_key(&self, pos: Pos, dot_player: Player) -> Hash {
    if cfg!(feature = "areas-hash") {
      // only the uncaptured dots are hashed by their positions, the captured
      // cells are hashed by their area
      self.dot_key(dot_player, pos)
    } else {
      self.area_key(pos)
    }
  }

  fn capture(&mut self, chain_index: usize, inside_pos: Pos, player: Player) -> bool {
    let mut captured_count = 0i32;
    let mut freed_count = 0i32;
    self.buffer.clear();
    for &pos in &self.chains[chain_index].0 {
      self.points[pos].set_tag();
    }
    // buffer serves both as the wave front and as the list of visited points,
    // the tag bit doesn't affect the counted bits
    self.points[inside_pos].set_tag();
    self.buffer.push(inside_pos);
    let mut front = 0;
    while let Some(&center_pos) = self.buffer.get(front) {
      front += 1;
      let cell = self.points[center_pos];
      if cell.is_put() {
        if cell.get_player() != player {
          captured_count += 1;
        } else if cell.is_captured() {
          freed_count += 1;
        }
      }
      for pos in directions(self.stride, center_pos) {
        let cell = self.points[pos];
        if !cell.is_tagged() && !cell.is_bound_player(player) {
          self.points[pos].set_tag();
          self.buffer.push(pos);
        }
      }
    }
    if captured_count > 0 {
      #[cfg(feature = "areas-hash")]
      let red_score = self.score(Player::Red);
      *self.captured_count_mut(player) += captured_count;
      *self.captured_count_mut(player.next()) -= freed_count;
      #[cfg(feature = "areas-hash")]
      {
        self.hash ^= score_hash(red_score) ^ score_hash(self.score(Player::Red));
        self.capture_areas(player);
      }
      for &pos in self.chains[chain_index].0.iter() {
        self.points[pos].clear_tag();
        self.cell_changes.push((pos, self.cell(pos)));
        self.points[pos].set_bound();
      }
      for &pos in &self.buffer {
        self.points[pos].clear_tag();
        let cell = self.cell(pos);
        self.cell_changes.push((pos, cell));
        if !cell.is_put() {
          self.points[pos].capture_empty(player);
        } else if cell.get_player() != player {
          self.points[pos].capture_point();
          self.hash ^= self.capture_key(pos, cell.get_player());
        } else if cell.is_captured() {
          self.points[pos].clear_captured();
          self.hash ^= self.capture_key(pos, player);
        }
      }
      true
    } else {
      for &pos in self.chains[chain_index].0.iter() {
        self.points[pos].clear_tag();
      }
      for &pos in &self.buffer {
        self.points[pos].clear_tag();
        if !self.points[pos].is_put() {
          let cell = self.cell(pos);
          self.cell_changes.push((pos, cell));
          self.points[pos].set_empty_base_player(player);
        }
      }
      false
    }
  }

  #[cfg(feature = "dsu")]
  fn find_dsu_set(&self, mut pos: Pos) -> Pos {
    while self.dsu[pos] != pos {
      pos = self.dsu[pos];
    }
    pos
  }

  #[cfg(feature = "dsu")]
  fn union_dsu_sets(&mut self, sets: &[Pos]) -> Pos {
    let mut max_dsu_size = 0;
    let mut parent = 0;
    for &set in sets.iter() {
      if self.dsu_size[set] > max_dsu_size {
        max_dsu_size = self.dsu_size[set];
        parent = set;
      }
    }
    self.save_dsu_size_value(parent);
    for &set in sets {
      if self.dsu[set] != parent {
        self.save_dsu_value(set);
        self.dsu[set] = parent;
        self.dsu_size[parent] += self.dsu_size[set];
      }
    }
    parent
  }

  #[cfg(feature = "dsu")]
  fn find_captures(&mut self, pos: Pos, player: Player) -> bool {
    let input_points = get_input_points(self.stride, &self.points, pos, player);
    let input_points_count = input_points.len();
    if input_points_count > 1 {
      let mut total_chains_count = 0;
      let mut sets = [0usize; 4];
      for i in 0..input_points_count {
        let (chain_neighbor, _) = input_points[i];
        sets[i] = self.find_dsu_set(chain_neighbor.apply(&self.neighbor_offsets, pos));
      }
      let mut result = false;
      for i in 0..input_points_count {
        let set = sets[i];
        let mut group = InputPoints::new();
        for j in i..input_points_count {
          if sets[j] == set {
            group.push(input_points[j]);
          }
        }
        let mut group_points_count = group.len().saturating_sub(1);
        if group_points_count > 0 {
          let mut chains_count = 0usize;
          for &(chain_neighbor, captured_pos) in group.as_slice() {
            if build_chain(
              &self.neighbor_offsets,
              self.stride,
              &mut self.points,
              &mut self.chains[total_chains_count].0,
              pos,
              player,
              chain_neighbor,
            ) {
              self.chains[total_chains_count].1 = captured_pos;
              chains_count += 1;
              total_chains_count += 1;
              if chains_count == group_points_count {
                break;
              }
            } else {
              let len = self.chains[total_chains_count].0.len();
              if len > 0 && len < 4 {
                // If a chain is short it can't form a valid chain when followed in reverse direction
                group_points_count -= 1;
                if chains_count == group_points_count {
                  break;
                }
              }
            }
          }
          if chains_count > 0 {
            result = true;
          }
          if group.len() >= 3 {
            break;
          }
        }
      }
      self.chains[0..total_chains_count].sort_unstable_by_key(|(chain, _)| chain.len());
      for chain_index in 0..total_chains_count {
        self.capture(chain_index, self.chains[chain_index].1, player);
      }
      let parent = self.union_dsu_sets(&sets[..input_points_count]);
      self.save_dsu_value(pos);
      self.dsu[pos] = parent;
      self.dsu_size[parent] += 1;
      result
    } else {
      if let Some(&(chain_neighbor, _)) = input_points.first() {
        let parent = self.find_dsu_set(chain_neighbor.apply(&self.neighbor_offsets, pos));
        self.save_dsu_value(pos);
        self.dsu[pos] = parent;
        self.save_dsu_size_value(parent);
        self.dsu_size[parent] += 1;
      }
      false
    }
  }

  #[cfg(not(feature = "dsu"))]
  fn find_captures(&mut self, pos: Pos, player: Player) -> bool {
    let input_points = get_input_points(self.stride, &self.points, pos, player);
    let mut input_points_count = input_points.len().saturating_sub(1);
    if input_points_count > 0 {
      let mut chains_count = 0;
      for &(chain_neighbor, captured_pos) in input_points.as_slice() {
        if build_chain(
          &self.neighbor_offsets,
          self.stride,
          &mut self.points,
          &mut self.chains[chains_count].0,
          pos,
          player,
          chain_neighbor,
        ) {
          self.chains[chains_count].1 = captured_pos;
          chains_count += 1;
          if chains_count == input_points_count {
            break;
          }
        } else {
          let len = self.chains[chains_count].0.len();
          if len > 0 && len < 4 {
            // If a chain is short it can't form a valid chain when followed in reverse direction
            input_points_count -= 1;
            if chains_count == input_points_count {
              break;
            }
          }
        }
      }
      self.chains[0..chains_count].sort_unstable_by_key(|(chain, _)| chain.len());
      for chain_index in 0..chains_count {
        self.capture(chain_index, self.chains[chain_index].1, player);
      }
      chains_count > 0
    } else {
      false
    }
  }

  #[inline]
  fn remove_empty_base(&mut self, start_pos: Pos) {
    wave(&mut self.q, self.stride, start_pos, |pos| {
      if self.points[pos].is_empty_base() {
        self.cell_changes.push((pos, self.points[pos]));
        self.points[pos].clear_empty_base();
        true
      } else {
        false
      }
    })
  }

  pub fn put_point(&mut self, pos: Pos, player: Player) -> bool {
    if self.is_putting_allowed(pos) {
      let change = FieldChange {
        score_red: self.score_red,
        score_black: self.score_black,
        non_grounded_red: self.non_grounded_red,
        non_grounded_black: self.non_grounded_black,
        hash: self.hash,
        cell_changes: self.cell_changes.len(),
        #[cfg(feature = "areas-hash")]
        area_changes: self.area_changes.len(),
        #[cfg(feature = "dsu")]
        dsu_changes: self.dsu_changes.len(),
        #[cfg(feature = "dsu")]
        dsu_size_change: None,
      };
      self.changes.push(change);
      self.save_pos_value(pos);
      self.hash ^= self.dot_key(player, pos);
      match self.cell(pos).get_empty_base_player() {
        Some(empty_base_player) => {
          self.points[pos].put_point(player);
          // An empty base has no dots of player, so if it captures `pos` the
          // area of `pos` is just `pos`.
          #[cfg(feature = "areas-hash")]
          self.join_areas(pos, player);
          if empty_base_player == player {
            self.points[pos].clear_empty_base();

            #[cfg(feature = "dsu")]
            if let Some(direction_pos) = self
              .directions_diag(pos)
              .into_iter()
              .find(|&pos| self.points[pos].is_live_players_point(player))
            {
              let parent = self.find_dsu_set(direction_pos);
              self.save_dsu_value(pos);
              self.dsu[pos] = parent;
              self.save_dsu_size_value(parent);
              self.dsu_size[parent] += 1;
            }
          } else if self.find_captures(pos, player) {
            self.remove_empty_base(pos);
          } else {
            let next_player = player.next();
            let mut bound_pos = pos;
            'outer: loop {
              bound_pos = self.w(bound_pos);
              while !self.cell(bound_pos).is_players_point(next_player) {
                bound_pos = self.w(bound_pos);
              }
              let input_points = get_input_points(self.stride, &self.points, bound_pos, next_player);
              for &(chain_pos, captured_pos) in input_points.as_slice() {
                if build_chain(
                  &self.neighbor_offsets,
                  self.stride,
                  &mut self.points,
                  &mut self.chains[0].0,
                  bound_pos,
                  next_player,
                  chain_pos,
                ) && is_point_inside_ring(self.stride, pos, &self.chains[0].0)
                {
                  self.capture(0, captured_pos, next_player);
                  break 'outer;
                }
              }
            }
          }
        }
        None => {
          self.points[pos].put_point(player);
          #[cfg(feature = "areas-hash")]
          self.join_areas(pos, player);
          self.find_captures(pos, player);
        }
      }
      self.moves.push(pos);
      true
    } else {
      false
    }
  }

  #[inline]
  fn non_grounded_mut(&mut self, player: Player) -> &mut u32 {
    by_player(player, &mut self.non_grounded_red, &mut self.non_grounded_black)
  }

  pub fn update_grounded(&mut self) {
    let Some(&pos) = self.moves.last() else {
      return;
    };

    let player = self.cell(pos).get_player();
    let delta_score = self.get_delta_score(player);
    let non_grounded = self.non_grounded_mut(player);
    *non_grounded = non_grounded.wrapping_add_signed(delta_score + 1);
    let non_grounded = self.non_grounded_mut(player.next());
    *non_grounded = non_grounded.wrapping_add_signed(-delta_score);

    let player = self.cell(pos).get_owner().unwrap();

    // buffer holds all tagged points: first the ones changed by the last move,
    // then the ones reached by the wave
    self.buffer.clear();
    let changes_start = self.changes.last().map_or(0, |change| change.cell_changes);
    for &(pos, _) in &self.cell_changes[changes_start..] {
      let cell = self.points[pos];
      if !cell.is_tagged() && cell.is_owner(player) && !cell.is_grounded() {
        self.points[pos].set_tag();
        self.buffer.push(pos);
      }
    }
    let changed_count = self.buffer.len();
    self.q.extend(&self.buffer);

    let mut grounded = false;
    wave_loop(&mut self.q, self.stride, |pos| {
      let cell = self.points[pos];
      if cell.is_tagged() {
        return false;
      }

      if cell.is_owner(player) {
        if cell.is_grounded() {
          grounded = true;
          false
        } else {
          self.buffer.push(pos);
          self.points[pos].set_tag();
          true
        }
      } else {
        if cell.is_bad() {
          grounded = true;
        }
        false
      }
    });

    if grounded {
      let mut grounded_points = 0;
      for (i, &pos) in self.buffer.iter().enumerate() {
        let cell = &mut self.points[pos];
        cell.clear_tag();
        // changed points are already saved for undo
        if i >= changed_count {
          self.cell_changes.push((pos, *cell));
        }
        cell.set_grounded();
        grounded_points += cell.is_put() as u32;
      }
      *self.non_grounded_mut(player) -= grounded_points;
    } else {
      for &pos in &self.buffer {
        self.points[pos].clear_tag();
      }
    }
  }

  pub fn undo(&mut self) -> bool {
    if let Some(change) = self.changes.pop() {
      self.moves.pop();
      self.score_red = change.score_red;
      self.score_black = change.score_black;
      self.non_grounded_red = change.non_grounded_red;
      self.non_grounded_black = change.non_grounded_black;
      self.hash = change.hash;
      for &(pos, cell) in self.cell_changes[change.cell_changes..].iter().rev() {
        self.points[pos] = cell;
      }
      self.cell_changes.truncate(change.cell_changes);
      #[cfg(feature = "areas-hash")]
      {
        for &(pos, node) in self.area_changes[change.area_changes..].iter().rev() {
          self.areas[pos as Pos] = node;
        }
        self.area_changes.truncate(change.area_changes);
      }
      #[cfg(feature = "dsu")]
      {
        for &(pos, dsu_value) in self.dsu_changes[change.dsu_changes..].iter().rev() {
          self.dsu[pos] = dsu_value;
        }
        self.dsu_changes.truncate(change.dsu_changes);
        if let Some((pos, dsu_size)) = change.dsu_size_change {
          self.dsu_size[pos] = dsu_size;
        }
      }
      true
    } else {
      false
    }
  }

  /// The cells the last move changed with their values before it. A cell can
  /// be listed several times, the first time with its value before the move.
  pub fn last_changes(&self) -> &[(Pos, Cell)] {
    self
      .changes
      .last()
      .map_or(&[], |change| &self.cell_changes[change.cell_changes..])
  }

  pub fn get_last_chain(&mut self) -> Vec<Pos> {
    use std::cmp::Ordering;
    let pos = if let Some(&pos) = self.moves.last() {
      pos
    } else {
      return Vec::new();
    };
    let player = self.cell(pos).get_player();
    let delta_score = self.get_delta_score(player);
    match delta_score.cmp(&0) {
      Ordering::Greater => {
        let mut result = Vec::new();
        let input_points = get_input_points(self.stride, &self.points, pos, player);
        let input_points_count = input_points.len().saturating_sub(1);
        let mut chains_count = 0;
        for &(chain_neighbor, captured_pos) in input_points.as_slice() {
          if !(self.cell(captured_pos).is_captured()
            && self.cell(chain_neighbor.apply(&self.neighbor_offsets, pos)).is_bound())
          {
            continue;
          }
          if find_chain(
            &self.neighbor_offsets,
            self.stride,
            &mut self.points,
            &mut self.chains[chains_count].0,
            pos,
            player,
            chain_neighbor,
          ) {
            result.append(&mut self.chains[chains_count].0);
            chains_count += 1;
            if chains_count == input_points_count {
              break;
            }
          }
        }
        result
      }
      Ordering::Less => {
        let next_player = player.next();
        let mut bound_pos = pos;
        loop {
          bound_pos = self.w(bound_pos);
          while !self.cell(bound_pos).is_bound() {
            bound_pos = self.w(bound_pos);
          }
          let input_points = get_input_points(self.stride, &self.points, bound_pos, next_player);
          for &(chain_neighbor, _) in input_points.as_slice() {
            if !self
              .cell(chain_neighbor.apply(&self.neighbor_offsets, bound_pos))
              .is_bound()
            {
              continue;
            }
            if find_chain(
              &self.neighbor_offsets,
              self.stride,
              &mut self.points,
              &mut self.chains[0].0,
              bound_pos,
              next_player,
              chain_neighbor,
            ) && is_point_inside_ring(self.stride, pos, &self.chains[0].0)
            {
              return self.chains[0].0.clone();
            }
          }
        }
      }
      Ordering::Equal => Vec::new(),
    }
  }

  #[inline]
  pub fn moves_count(&self) -> usize {
    self.moves.len()
  }

  #[inline]
  pub fn is_empty(&self) -> bool {
    self.moves.is_empty()
  }

  #[inline]
  pub fn colored_moves(&self) -> impl ExactSizeIterator<Item = (Pos, Player)> + '_ {
    self.moves.iter().map(|&pos| (pos, self.cell(pos).get_player()))
  }

  /// The zobrist hash of the position. The zobrist keys have three parts:
  /// `Kdot[red]`, `Kdot[black]` and `Kcell`.
  ///
  /// By default it hashes the dots by their positions and owners, and the
  /// captured dots by their positions:
  ///
  /// ```text
  /// hash = XOR over all dots d:      Kdot[player(d)][pos(d)]
  ///      ⊕ XOR over captured dots d: Kcell[pos(d)]
  /// ```
  ///
  /// It tells apart positions that differ only inside captures.
  ///
  /// With the `areas-hash` feature it hashes positions that are the same for
  /// the rest of the game equally: inside captures only the number of empty
  /// cells matters, not where the dots and the empty cells are or whose the
  /// dots are. It keeps a union-find over areas, so moves are slower.
  ///
  /// - The owner of a cell: a live (uncaptured) dot is owned by its player, a
  ///   captured dot or a captured empty cell by the player who captured it.
  ///   Other cells have no owner.
  /// - An area is a maximal set of orthogonally connected cells with the same
  ///   owner.
  /// - A buried dot is a live dot with all 4 orthogonal neighbors owned by its
  ///   owner. It can't be needed for a chain since its neighbors are connected
  ///   diagonally. All own dots inside a capture are buried, and so are the
  ///   inner dots of thick walls.
  /// - The territory of an area is the number of its captured cells plus the
  ///   number of its buried dots.
  ///
  /// ```text
  /// hash = score_hash(red_score)
  ///      ⊕ XOR over live dots d: Kdot[owner(d)][pos(d)]
  ///      ⊕ XOR over areas A with territory > 0:
  ///          mix64(cells(A) ⊕ (free(A) + 1)·C1 ⊕ owner(A)·C2) ⊕ buried(A)
  /// ```
  ///
  /// - `cells(A)` is XOR of `Kcell[pos]` over the cells of `A`, it identifies
  ///   the set of cells.
  /// - `free(A)` is the number of empty cells of `A`, all of them captured.
  /// - `buried(A)` is XOR of `Kdot[owner][pos]` over the buried dots of `A`.
  ///   They are also XORed as live dots, so their positions cancel out.
  /// - `score_hash` mixes the score of red and is 0 for 0. It's needed since
  ///   the number of empty cells doesn't tell how many cells of an area are
  ///   own dots and how many are captured dots.
  /// - `mix64` is the splitmix64 finalizer. Without it the terms of different
  ///   areas would be linear in the keys and could cancel each other, with it
  ///   each area adds a pseudo-random function of its cells, its number of
  ///   empty cells and its owner.
  /// - An area with territory 0 is just a group of live dots, its dots already
  ///   describe it, so it adds nothing. The empty field has hash 0.
  ///
  /// So inside an area nothing but the number of empty cells matters: the
  /// captured dots aren't hashed by positions and the buried own dots cancel.
  /// What's left is the set of cells of the area, its number of empty cells,
  /// its owner, and the score of the whole field.
  ///
  /// For example, in
  ///
  /// ```text
  /// .a.
  /// aBa
  /// .a.
  /// ```
  ///
  /// the 4 red dots are hashed by their positions, the captured black dot
  /// isn't. The red dots and the captured cell form an area with 5 cells, 0
  /// empty cells and territory 1, which adds `mix64(cells ⊕ 1·C1 ⊕ red·C2)`,
  /// and the score of red 1 adds `score_hash(1)`.
  ///
  /// It's updated incrementally by a union-find over areas, see `AreaNode`.
  #[inline]
  pub fn hash(&self) -> Hash {
    self.hash
  }

  #[inline]
  pub fn colored_hash(&self, player: Player) -> Hash {
    self.hash() ^ player as Hash
  }

  #[inline]
  pub fn hash_at(&self, move_number: usize) -> Option<Hash> {
    use std::cmp::Ordering;
    let moves_count = self.moves_count();
    match move_number.cmp(&moves_count) {
      Ordering::Less => Some(self.changes[move_number].hash),
      Ordering::Equal => Some(self.hash),
      Ordering::Greater => None,
    }
  }

  #[inline]
  pub fn last_player(&self) -> Option<Player> {
    self.moves.last().map(|&pos| self.cell(pos).get_player())
  }

  #[inline]
  pub fn cur_player(&self) -> Player {
    self.last_player().unwrap_or(Player::Black).next()
  }

  #[inline]
  pub fn captured_count(&self, player: Player) -> i32 {
    by_player(player, self.score_red, self.score_black)
  }

  #[inline]
  fn captured_count_mut(&mut self, player: Player) -> &mut i32 {
    by_player(player, &mut self.score_red, &mut self.score_black)
  }

  #[inline]
  pub fn score(&self, player: Player) -> i32 {
    self.captured_count(player) - self.captured_count(player.next())
  }

  #[inline]
  pub fn get_delta_score(&self, player: Player) -> i32 {
    let red_delta = self.score(Player::Red) - self.changes.last().map_or(0, FieldChange::red_score);
    by_player(player, red_delta, -red_delta)
  }

  #[inline]
  pub fn zobrist(&self) -> &Zobrist<Hash> {
    &self.zobrist
  }

  #[inline]
  pub fn zobrist_arc(&self) -> Arc<Zobrist<Hash>> {
    self.zobrist.clone()
  }

  pub fn last_changed_cells(&self) -> impl Iterator<Item = Pos> + '_ {
    self.last_cell_changes().map(|(pos, _)| pos)
  }

  /// The cells the last move changed, each with its value before the change.
  /// A cell changed several times by the move is listed once per change, in
  /// order, so its first entry holds its value from before the move.
  pub fn last_cell_changes(&self) -> impl Iterator<Item = (Pos, Cell)> + '_ {
    self
      .changes
      .last()
      .into_iter()
      .flat_map(|change| self.cell_changes[change.cell_changes..].iter().copied())
  }

  pub fn is_corner(&self, pos: Pos) -> bool {
    is_corner(self.width(), self.height(), pos)
  }

  pub fn is_game_over(&self, komi_x_2: i32) -> bool {
    let score_x_2 = self.score(Player::Red) * 2 + komi_x_2;
    self.non_grounded_red == 0 && self.non_grounded_black == 0 && self.moves_count() > 0
      || score_x_2 > self.non_grounded_red as i32 * 2
      || score_x_2 < -(self.non_grounded_black as i32 * 2)
  }

  pub fn clear(&mut self) {
    if self.moves_count() > self.width() as usize * self.height() as usize / 8 {
      self.min_to_max_mut().fill(Cell::new(false));
      self.set_padding();
      self.cell_changes.clear();
      self.changes.clear();
      self.moves.clear();
      self.score_red = 0;
      self.score_black = 0;
      self.non_grounded_red = 0;
      self.non_grounded_black = 0;
      self.hash = 0;
      #[cfg(feature = "areas-hash")]
      {
        for (pos, node) in self.areas.0.iter_mut().enumerate() {
          *node = AreaNode::new(pos, 0);
        }
        self.area_changes.clear();
      }
      #[cfg(feature = "dsu")]
      {
        self.dsu_changes.clear();
        for (i, dsu) in self.dsu.0.iter_mut().enumerate() {
          *dsu = i;
        }
        self.dsu_size.0.fill(1);
      }
    } else {
      while self.undo() {}
    }
  }

  pub fn winner(&self) -> Option<Player> {
    use std::cmp::Ordering;
    match self.score(Player::Red).cmp(&0) {
      Ordering::Greater => Some(Player::Red),
      Ordering::Less => Some(Player::Black),
      Ordering::Equal => None,
    }
  }
}

impl fmt::Display for Field {
  fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
    for y in 0..self.height() {
      for x in 0..self.width() {
        let pos = self.to_pos(x, y);
        let cell = self.cell(pos);
        match cell.get_players_point() {
          Some(Player::Red) if cell.is_captured() => write!(f, "x")?,
          Some(Player::Red) => write!(f, "X")?,
          Some(Player::Black) if cell.is_captured() => write!(f, "o")?,
          Some(Player::Black) => write!(f, "O")?,
          None => {
            if cell.is_captured() {
              write!(f, ",")?
            } else {
              write!(f, ".")?
            }
          }
        }
      }
      writeln!(f)?;
    }
    Ok(())
  }
}

impl fmt::Debug for Field {
  fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
    write!(f, "{}", self)
  }
}
