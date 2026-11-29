//! Positional evaluation of a dots position.
//!
//! Besides the captured dots, every group of dots that isn't safe at the edge
//! is valued by how cheap it is for the opponent to surround it: the cost of
//! the cheapest ring of empty cells and opponent's dots around the group,
//! weighed against the number of dots the group would lose.
//!
//! A group is a set of dots connected orthogonally, merged with the groups it
//! can always join: two groups that share two adjacent empty cells, each
//! touching both of them orthogonally, will be connected by the answer to
//! whichever cell the opponent takes. The ring may not pass between such
//! cells, nor between two diagonal dots of the group when the other two cells
//! of the square are empty.
//!
//! Empty cells next to a dot that isn't alone are contested - the owner can
//! answer there - so they cost twice for the ring, and a ring may not cut the
//! corner of such a dot when the cell in that corner is empty.

use oppai_field::{
  cell::Cell,
  field::{Field, Pos},
  player::Player,
};

/// How much a dot weighs in the stake of its group.
pub const DOT_WEIGHT: i32 = 5;
/// Weight of the group values in the evaluation.
pub const GROUP_WEIGHT: i32 = 12;
/// Weight of a captured dot in the evaluation.
pub const CAPTURE_WEIGHT: i32 = 768 * DOT_WEIGHT;

/// Rings costing more are not searched for, the group is valued as if its ring
/// cost exactly this.
pub const MAX_RING_COST: u32 = 20;

const IMPASSABLE: u8 = u8::MAX;

// Directions clockwise from north, the order of `Field::ring_pos`.
const N: usize = 0;
const NE: usize = 1;
const E: usize = 2;
const SE: usize = 3;
const S: usize = 4;
const SW: usize = 5;
const W: usize = 6;
const NW: usize = 7;

#[inline]
const fn opposite(direction: usize) -> usize {
  (direction + 4) & 7
}

/// Value of a group with `stake` (the weight of its dots) that the opponent
/// can surround with a ring of cost `ring_cost`. It's negative for groups in
/// danger and grows with the ring cost.
pub fn group_value(stake: i32, ring_cost: u32) -> i32 {
  const MULTIPLIERS: [i32; 13] = [80, 62, 52, 44, 37, 31, 25, 20, 15, 11, 8, 6, 5];
  let cost = ring_cost as i32;
  let risk = MULTIPLIERS
    .get(ring_cost as usize)
    .map_or_else(|| (stake << 7) / (2 * cost + 1), |&multiplier| stake * multiplier);
  4 * cost - stake - 4 - risk / 2
}

#[inline]
fn is_free(cell: Cell) -> bool {
  cell.is_putting_allowed() && !cell.is_empty_base()
}

#[derive(Clone, Copy, Debug)]
struct Worm {
  /// Weight of the dots in the worm.
  stake: i32,
  /// The lowest live dot, the one the ring has to go around.
  pole: Pos,
  /// Whether a dot of the worm is on the edge.
  grounded: bool,
  /// Up to two empty edge cells the worm can reach in one move.
  escapes: [Pos; 2],
}

impl Worm {
  fn add_escape(&mut self, pos: Pos) {
    if self.escapes[0] == 0 {
      self.escapes[0] = pos;
    } else if self.escapes[0] != pos && self.escapes[1] == 0 {
      self.escapes[1] = pos;
    }
  }

  /// The opponent can't block two escapes with one move.
  fn is_safe(&self) -> bool {
    self.grounded || self.escapes[1] != 0
  }
}

/// Values of a player's groups in some position, to be judged in a later one.
#[derive(Clone, Debug)]
pub struct Snapshot {
  player: Player,
  groups: Vec<(Pos, i32)>,
}

impl Snapshot {
  /// The total value of the groups that are still not captured in `field`.
  pub fn value(&self, field: &Field) -> i32 {
    self
      .groups
      .iter()
      .filter(|&&(pole, _)| field.cell(pole).is_live_players_point(self.player))
      .map(|&(_, value)| value)
      .sum()
  }
}

pub struct Evaluator {
  stride: Pos,
  width: i32,
  height: i32,
  offsets: [isize; 8],
  xs: Vec<i32>,
  ys: Vec<i32>,
  /// Bounds of the area around all dots: min x, min y, max x, max y.
  region: (i32, i32, i32, i32),
  /// Cost of a cell for the ring.
  cost: Vec<u8>,
  /// Bits of the directions the ring can't step to from a cell.
  forbidden: Vec<u8>,
  /// Index of the worm of a cell plus one, zero if there is none.
  worm: Vec<u32>,
  worms: Vec<Worm>,
  parent: Vec<u32>,
  stack: Vec<Pos>,
  /// Values of the groups found by the last analysis: their poles and values.
  groups: Vec<(Pos, i32)>,
  // Ring search state: states are cells twice, with the parity of crossings of
  // the ray from the pole.
  dist: Vec<u16>,
  visited: Vec<u32>,
  stamp: u32,
  buckets: Vec<Vec<u32>>,
}

impl Evaluator {
  pub fn new(field: &Field) -> Self {
    let length = field.length();
    let stride = field.stride as Pos;
    let s = stride as isize;
    Self {
      stride,
      width: field.width() as i32,
      height: field.height() as i32,
      offsets: [-s, -s + 1, 1, s + 1, s, s - 1, -1, -s - 1],
      xs: (0..length).map(|pos| (pos % stride) as i32 - 1).collect(),
      ys: (0..length).map(|pos| (pos / stride) as i32 - 1).collect(),
      region: (0, 0, -1, -1),
      cost: vec![IMPASSABLE; length],
      forbidden: vec![0; length],
      worm: vec![0; length],
      worms: Vec::new(),
      parent: Vec::new(),
      stack: Vec::new(),
      groups: Vec::new(),
      dist: vec![0; length * 2],
      visited: vec![0; length * 2],
      stamp: 0,
      buckets: vec![Vec::new(); MAX_RING_COST as usize + 3],
    }
  }

  #[inline]
  fn neighbor(&self, pos: Pos, direction: usize) -> Pos {
    pos.wrapping_add_signed(self.offsets[direction])
  }

  #[inline]
  fn is_on_edge(&self, pos: Pos) -> bool {
    let (x, y) = (self.xs[pos], self.ys[pos]);
    x == 0 || y == 0 || x == self.width - 1 || y == self.height - 1
  }

  fn region_positions(&self) -> impl Iterator<Item = Pos> + use<> {
    let (x0, y0, x1, y1) = self.region;
    let stride = self.stride;
    (y0..=y1).flat_map(move |y| (x0..=x1).map(move |x| (y as Pos + 1) * stride + x as Pos + 1))
  }

  fn forbid(&mut self, pos: Pos, direction: usize) {
    self.forbidden[pos] |= 1 << direction;
    let neighbor = self.neighbor(pos, direction);
    self.forbidden[neighbor] |= 1 << opposite(direction);
  }

  fn penalize(&mut self, pos: Pos) {
    if self.cost[pos] == 1 {
      self.cost[pos] = 2;
    }
  }

  fn find(&mut self, mut worm: u32) -> u32 {
    while self.parent[worm as usize] != worm {
      let grandparent = self.parent[self.parent[worm as usize] as usize];
      self.parent[worm as usize] = grandparent;
      worm = grandparent;
    }
    worm
  }

  fn union(&mut self, worm1: u32, worm2: u32) {
    let root1 = self.find(worm1);
    let root2 = self.find(worm2);
    if root1 != root2 {
      self.parent[root2 as usize] = root1;
    }
  }

  /// Distinct worms orthogonally adjacent to `pos`.
  fn adjacent_worms(&self, pos: Pos) -> ([u32; 4], usize) {
    let mut result = [0; 4];
    let mut count = 0;
    for direction in [N, E, S, W] {
      let worm = self.worm[self.neighbor(pos, direction)];
      if worm != 0 && !result[..count].contains(&worm) {
        result[count] = worm;
        count += 1;
      }
    }
    (result, count)
  }

  fn set_region(&mut self, field: &Field) -> bool {
    let mut region = (self.width, self.height, -1, -1);
    for &pos in &field.moves {
      let (x, y) = (self.xs[pos], self.ys[pos]);
      region.0 = region.0.min(x);
      region.1 = region.1.min(y);
      region.2 = region.2.max(x);
      region.3 = region.3.max(y);
    }
    self.region = (
      (region.0 - 1).max(0),
      (region.1 - 1).max(0),
      (region.2 + 1).min(self.width - 1),
      (region.3 + 1).min(self.height - 1),
    );
    region.2 >= 0
  }

  fn find_worms(&mut self, field: &Field, player: Player) {
    for pos in self.region_positions() {
      if self.worm[pos] != 0 || !field.cell(pos).is_owner(player) {
        continue;
      }
      self.worms.push(Worm {
        stake: 0,
        pole: 0,
        grounded: false,
        escapes: [0; 2],
      });
      let index = self.worms.len() as u32;
      let mut worm = self.worms[index as usize - 1];
      self.worm[pos] = index;
      self.stack.push(pos);
      while let Some(pos) = self.stack.pop() {
        let cell = field.cell(pos);
        if cell.is_put() {
          worm.stake += DOT_WEIGHT;
        }
        if cell.is_live_players_point(player) {
          if worm.pole == 0
            || self.ys[pos] > self.ys[worm.pole]
            || self.ys[pos] == self.ys[worm.pole] && self.xs[pos] < self.xs[worm.pole]
          {
            worm.pole = pos;
          }
          if self.is_on_edge(pos) {
            worm.grounded = true;
          }
        }
        for direction in [N, E, S, W] {
          let neighbor = self.neighbor(pos, direction);
          let neighbor_cell = field.cell(neighbor);
          if cell.is_live_players_point(player) && self.is_on_edge(neighbor) && is_free(neighbor_cell) {
            worm.add_escape(neighbor);
          }
          if self.worm[neighbor] == 0 && neighbor_cell.is_owner(player) {
            self.worm[neighbor] = index;
            self.stack.push(neighbor);
          }
        }
      }
      self.worms[index as usize - 1] = worm;
    }
  }

  /// Merges worms that can always be joined, forbids the ring to pass between
  /// them.
  fn link_worms(&mut self, field: &Field) {
    for pos in self.region_positions() {
      if !is_free(field.cell(pos)) {
        continue;
      }
      let (worms, count) = self.adjacent_worms(pos);
      if count < 2 {
        continue;
      }
      for direction in [E, SE, S, SW] {
        let neighbor = self.neighbor(pos, direction);
        if self.cost[neighbor] == IMPASSABLE || !is_free(field.cell(neighbor)) {
          continue;
        }
        let (neighbor_worms, neighbor_count) = self.adjacent_worms(neighbor);
        let mut common = worms[..count]
          .iter()
          .copied()
          .filter(|worm| neighbor_worms[..neighbor_count].contains(worm));
        if let (Some(first), Some(second)) = (common.next(), common.next()) {
          self.union(first, second);
          for other in common {
            self.union(first, other);
          }
          self.forbid(pos, direction);
        }
      }
    }
  }

  /// Forbids the ring to cross between two diagonal dots of `player` when the
  /// other two cells of the square are empty.
  fn forbid_diagonals(&mut self, field: &Field, player: Player) {
    for pos in self.region_positions() {
      let east = self.neighbor(pos, E);
      let south = self.neighbor(pos, S);
      let south_east = self.neighbor(pos, SE);
      let live = |pos: Pos| field.cell(pos).is_live_players_point(player);
      let free = |pos: Pos| is_free(field.cell(pos));
      if live(pos) && live(south_east) && free(east) && free(south) {
        self.forbid(east, SW);
      } else if live(east) && live(south) && free(pos) && free(south_east) {
        self.forbid(pos, SE);
      }
    }
  }

  /// Penalizes the empty cells next to the dots of `player` that aren't alone,
  /// and forbids the ring to cut their empty corners.
  fn penalize_contested(&mut self, field: &Field, player: Player) {
    // A corner: two sides, the diagonal between them, the other two diagonals
    // and the direction from the first side to the second one.
    const CORNERS: [(usize, usize, usize, usize, usize, usize); 4] = [
      (S, E, SE, SW, NE, NE),
      (S, W, SW, NW, SE, NW),
      (N, E, NE, NW, SE, SE),
      (N, W, NW, NE, SW, SW),
    ];
    let enemy = player.next();
    for pos in self.region_positions() {
      if !field.cell(pos).is_live_players_point(player) || self.is_on_edge(pos) || field.live_ring(pos, player) == 0 {
        continue;
      }
      let free = |direction: usize| is_free(field.cell(self.neighbor(pos, direction)));
      let enemy_at = |direction: usize| field.cell(self.neighbor(pos, direction)).is_owner(enemy);
      // the corner can be cut unless both the other diagonals are the enemy's
      let corners = CORNERS.map(|(side1, side2, diagonal, other1, other2, _)| {
        free(side1) && free(side2) && free(diagonal) && !(enemy_at(other1) && enemy_at(other2))
      });
      let sides = [N, E, S, W].map(free);
      for (&(side1, _, diagonal, _, _, direction), _) in CORNERS.iter().zip(corners).filter(|&(_, cut)| cut) {
        let corner = self.neighbor(pos, diagonal);
        self.penalize(corner);
        let side = self.neighbor(pos, side1);
        self.forbid(side, direction);
      }
      for (direction, _) in [N, E, S, W].into_iter().zip(sides).filter(|&(_, free)| free) {
        let neighbor = self.neighbor(pos, direction);
        self.penalize(neighbor);
      }
    }
  }

  /// Whether the step between `pos1` and `pos2` crosses the ray going right
  /// half a cell from the pole and then down.
  #[inline]
  fn crosses(&self, pole: Pos, pos1: Pos, pos2: Pos) -> bool {
    let (px, py) = (self.xs[pole], self.ys[pole]);
    let (x1, x2) = (self.xs[pos1], self.xs[pos2]);
    (x1 == px && x2 == px + 1 || x1 == px + 1 && x2 == px) && self.ys[pos1] + self.ys[pos2] > 2 * py
  }

  /// Cost of the cheapest ring around the pole that passes through the first
  /// passable cell under it.
  fn ring_cost(&mut self, pole: Pos) -> u32 {
    let mut source = pole + self.stride;
    while self.cost[source] == IMPASSABLE {
      if self.ys[source] >= self.region.3 {
        return MAX_RING_COST;
      }
      source += self.stride;
    }

    self.stamp = self.stamp.wrapping_add(1);
    if self.stamp == 0 {
      self.visited.fill(0);
      self.stamp = 1;
    }
    for bucket in &mut self.buckets {
      bucket.clear();
    }

    let source_cost = self.cost[source] as u32;
    let start = source as u32 * 2;
    self.visited[start as usize] = self.stamp;
    self.dist[start as usize] = source_cost as u16;
    self.buckets[source_cost as usize].push(start);

    for dist in 0..=MAX_RING_COST {
      while let Some(state) = self.buckets[dist as usize].pop() {
        if self.dist[state as usize] < dist as u16 {
          continue;
        }
        let pos = (state >> 1) as Pos;
        let parity = state & 1;
        let forbidden = self.forbidden[pos];
        for direction in 0..8 {
          if forbidden & (1 << direction) != 0 {
            continue;
          }
          let neighbor = self.neighbor(pos, direction);
          let cost = self.cost[neighbor];
          if cost == IMPASSABLE {
            continue;
          }
          let neighbor_parity = parity ^ self.crosses(pole, pos, neighbor) as u32;
          if neighbor == source && neighbor_parity == 1 {
            // the ring is closed, the source is counted once
            return dist;
          }
          let neighbor_dist = dist + cost as u32;
          if neighbor_dist > MAX_RING_COST {
            continue;
          }
          let neighbor_state = neighbor as u32 * 2 + neighbor_parity;
          if self.visited[neighbor_state as usize] != self.stamp
            || self.dist[neighbor_state as usize] > neighbor_dist as u16
          {
            self.visited[neighbor_state as usize] = self.stamp;
            self.dist[neighbor_state as usize] = neighbor_dist as u16;
            self.buckets[neighbor_dist as usize].push(neighbor_state);
          }
        }
      }
    }

    MAX_RING_COST
  }

  /// Finds the groups of `player` and their values.
  fn analyze(&mut self, field: &Field, player: Player) {
    self.groups.clear();
    if !self.set_region(field) {
      return;
    }

    self.cost.fill(IMPASSABLE);
    self.forbidden.fill(0);
    self.worm.fill(0);
    self.worms.clear();

    let enemy = player.next();
    for pos in self.region_positions() {
      let cell = field.cell(pos);
      if cell.is_live_players_point(enemy) {
        self.cost[pos] = 0;
      } else if is_free(cell) {
        self.cost[pos] = 1;
      }
    }

    self.find_worms(field, player);
    if self.worms.is_empty() {
      return;
    }
    self.parent.clear();
    self.parent.extend(0..=self.worms.len() as u32);

    self.link_worms(field);
    self.forbid_diagonals(field, player);
    self.penalize_contested(field, player);

    // merge the worms into their groups, kept at the roots
    for index in 1..=self.worms.len() as u32 {
      let root = self.find(index);
      if root == index {
        continue;
      }
      let worm = self.worms[index as usize - 1];
      let group = &mut self.worms[root as usize - 1];
      group.stake += worm.stake;
      group.grounded |= worm.grounded;
      for escape in worm.escapes.into_iter().filter(|&escape| escape != 0) {
        group.add_escape(escape);
      }
      if worm.pole != 0
        && (group.pole == 0
          || self.ys[worm.pole] > self.ys[group.pole]
          || self.ys[worm.pole] == self.ys[group.pole] && self.xs[worm.pole] < self.xs[group.pole])
      {
        group.pole = worm.pole;
      }
    }

    for index in 1..=self.worms.len() as u32 {
      if self.find(index) != index {
        continue;
      }
      let group = self.worms[index as usize - 1];
      if group.pole == 0 || group.is_safe() {
        continue;
      }
      let ring_cost = self.ring_cost(group.pole);
      self.groups.push((group.pole, group_value(group.stake, ring_cost)));
    }
  }

  /// Total value of the groups of `player`.
  pub fn groups_value(&mut self, field: &Field, player: Player) -> i32 {
    self.analyze(field, player);
    self.groups.iter().map(|&(_, value)| value).sum()
  }

  /// Values of the groups of `player`, to be judged after more moves.
  pub fn snapshot(&mut self, field: &Field, player: Player) -> Snapshot {
    self.analyze(field, player);
    Snapshot {
      player,
      groups: self.groups.clone(),
    }
  }

  /// Ring costs of the groups of `player` that are not safe, by their lowest
  /// dot. For tests and debugging.
  pub fn ring_costs(&mut self, field: &Field, player: Player) -> Vec<(Pos, u32)> {
    self.analyze(field, player);
    let poles = self.groups.iter().map(|&(pole, _)| pole).collect::<Vec<_>>();
    // the cost and forbidden tables are still those of the analysis
    poles.into_iter().map(|pole| (pole, self.ring_cost(pole))).collect()
  }

  /// Evaluation of the position for `player`, both sides' groups valued as
  /// they are now.
  pub fn evaluate(&mut self, field: &Field, player: Player) -> i32 {
    let ours = self.groups_value(field, player);
    let theirs = self.groups_value(field, player.next());
    CAPTURE_WEIGHT * field.score(player) + GROUP_WEIGHT * (ours - theirs)
  }

  /// Evaluation of the position for the player who just moved. The opponent
  /// is about to answer that move, so its groups are valued as they were
  /// before it, by `before`, except for the ones the move captured.
  pub fn evaluate_after_move(&mut self, field: &Field, last: Player, before: &Snapshot) -> i32 {
    debug_assert_eq!(before.player, last.next());
    let ours = self.groups_value(field, last);
    let theirs = before.value(field);
    CAPTURE_WEIGHT * field.score(last) + GROUP_WEIGHT * (ours - theirs)
  }
}
