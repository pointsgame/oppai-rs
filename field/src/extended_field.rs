use rand::Rng;

use crate::{
  field::{Field, Hash, Pos, is_point_inside_ring},
  player::Player,
  zobrist::Zobrist,
};
use std::sync::Arc;

/// Field that stores additional information useful for rendering purposes.
#[derive(Clone, PartialEq)]
pub struct ExtendedField {
  /// The player for the next turn.
  pub player: Player,
  /// The game field.
  pub field: Field,
  /// A list of surrounding chains with the turn number when the capturing took place.
  pub captures: Vec<(Vec<Pos>, Player, usize)>,
  /// Contains the turn number when a cell was captured.
  pub captured: Vec<usize>,
}

impl From<Field> for ExtendedField {
  fn from(mut field: Field) -> Self {
    let points = field
      .moves
      .iter()
      .map(|&pos| (pos, field.cell(pos).get_player()))
      .collect::<Vec<_>>();
    let captured = vec![0; field.length()];
    field.clear();
    let mut result = ExtendedField {
      player: Player::Red,
      field,
      captures: Vec::new(),
      captured,
    };
    result.put_points(points);
    result
  }
}

impl ExtendedField {
  pub fn new(width: u32, height: u32, zobrist: Arc<Zobrist<Hash>>) -> Self {
    let field = Field::new(width, height, zobrist);
    let length = field.length();
    Self {
      player: Player::Red,
      field,
      captures: Vec::new(),
      captured: vec![0; length],
    }
  }

  pub fn new_from_rng<R: Rng>(width: u32, height: u32, rng: &mut R) -> Self {
    let field = Field::new_from_rng(width, height, rng);
    let length = field.length();
    Self {
      player: Player::Red,
      field,
      captures: Vec::new(),
      captured: vec![0; length],
    }
  }

  pub fn put_points<I>(&mut self, points: I) -> bool
  where
    I: IntoIterator<Item = (Pos, Player)>,
  {
    for (pos, player) in points {
      if !self.put_players_point(pos, player) {
        return false;
      }
    }
    true
  }

  pub fn put_players_point(&mut self, pos: Pos, player: Player) -> bool {
    if self.field.put_point(pos, player) {
      let last_chain = self.field.get_last_chain();
      if let Some(&pos) = last_chain.first() {
        let player = self.field.cell(pos).get_player();
        self.captures.push((last_chain, player, self.field.moves_count()));
        for pos in self.field.last_changed_cells() {
          if self.captured[pos] == 0 && self.field.cell(pos).is_captured() {
            self.captured[pos] = self.field.moves_count();
          }
        }
      }

      let n = self.field.n(pos);
      let s = self.field.s(pos);
      let w = self.field.w(pos);
      let e = self.field.e(pos);
      let nw = self.field.nw(pos);
      let ne = self.field.ne(pos);
      let sw = self.field.sw(pos);
      let se = self.field.se(pos);

      let mut check = |pos1: Pos, pos2: Pos| {
        if self.field.cell(pos1).get_players_point() == Some(player)
          && self.field.cell(pos2).get_players_point() == Some(player)
        {
          self
            .captures
            .push((vec![pos, pos1, pos2], player, self.field.moves_count()));
          true
        } else {
          false
        }
      };

      // Triangles have the same orientation as surrounding chains, so that
      // overlapping areas can be filled once with the nonzero fill rule.
      let _ = !check(s, e) && (check(s, se) || check(se, e));
      let _ = !check(e, n) && (check(e, ne) || check(ne, n));
      let _ = !check(n, w) && (check(n, nw) || check(nw, w));
      let _ = !check(w, s) && (check(w, sw) || check(sw, s));

      self.player = player.next();

      true
    } else {
      false
    }
  }

  /// Nesting depth of every capture: the number of times players alternate
  /// in surroundings around it. Captures of different players either don't
  /// overlap or are nested, and the outer one is never older, so drawing them
  /// from the deepest level keeps inner surroundings under outer ones, while
  /// captures of the same player at one level can be filled together.
  fn captures_depths(&self) -> Vec<u32> {
    let doubled_area = |chain: &[Pos]| -> i64 {
      let xy = |pos: Pos| (self.field.to_x(pos) as i64, self.field.to_y(pos) as i64);
      let mut area = 0;
      for (i, &pos) in chain.iter().enumerate() {
        let (x1, y1) = xy(pos);
        let (x2, y2) = xy(chain[(i + 1) % chain.len()]);
        area += x1 * y2 - y1 * x2;
      }
      area.abs()
    };

    // A surrounding has a larger area than everything inside it, so
    // containers are processed first.
    let mut order = (0..self.captures.len()).collect::<Vec<_>>();
    order.sort_by_cached_key(|&i| std::cmp::Reverse(doubled_area(&self.captures[i].0)));

    let mut depths = vec![0; self.captures.len()];
    for (k, &i) in order.iter().enumerate() {
      let (chain, player, moves_count) = &self.captures[i];
      depths[i] = order[..k]
        .iter()
        .filter(|&&j| {
          let (outer, outer_player, outer_moves_count) = &self.captures[j];
          outer_player != player
            && outer.len() > 3
            && outer_moves_count >= moves_count
            && is_point_inside_ring(self.field.stride, chain[0], outer)
        })
        .map(|&j| depths[j] + 1)
        .max()
        .unwrap_or(0);
    }
    depths
  }

  /// Captures grouped by nesting level and player in drawing order, from the
  /// deepest level, so that inner surroundings are under outer ones. Chains of
  /// a group touch or overlap and have the same orientation, so every group
  /// should be filled as a single path with the nonzero fill rule: then shared
  /// edges leave no antialiasing gaps and overlapping areas are filled only
  /// once. Triangles connecting adjacent points are included if `triangles`
  /// is set.
  pub fn capture_layers(&self, triangles: bool) -> Vec<(Player, Vec<&[Pos]>)> {
    let depths = self.captures_depths();
    let max_depth = depths.iter().copied().max().unwrap_or(0);
    (0..=max_depth)
      .rev()
      .flat_map(|depth| [Player::Red, Player::Black].map(|player| (depth, player)))
      .map(|(depth, player)| {
        let chains = self
          .captures
          .iter()
          .zip(&depths)
          .filter(|&(&(ref chain, p, _), &d)| d == depth && p == player && (triangles || chain.len() > 3))
          .map(|((chain, _, _), _)| chain.as_slice())
          .collect::<Vec<_>>();
        (player, chains)
      })
      .filter(|(_, chains)| !chains.is_empty())
      .collect()
  }

  /// Strips of the extended filling, which make lines of adjacent points of
  /// the player visible: quadrilaterals of the point radius width along the
  /// sides of lines that don't border the player's area. Every vertex is a
  /// position shifted by an offset measured in point radii. All strips have
  /// the same orientation, so they can be filled as a single path with the
  /// nonzero fill rule, filling overlaps only once.
  pub fn extended_strips(&self, player: Player) -> Vec<[(Pos, (f32, f32)); 4]> {
    let field = &self.field;
    let diag = std::f32::consts::FRAC_1_SQRT_2;
    let mut strips = Vec::new();
    for &pos in field
      .moves
      .iter()
      .filter(|&&pos| field.cell(pos).get_player() == player)
    {
      let captured = self.captured[pos];
      let is_point = |pos: Pos| field.cell(pos).is_players_point(player);
      let is_owner =
        |pos: Pos| is_point(pos) || self.captured[pos] > 0 && (captured == 0 || self.captured[pos] < captured);
      let mut add = |to: Pos, offset: (f32, f32)| {
        let dx = field.to_x(to) as f32 - field.to_x(pos) as f32;
        let dy = field.to_y(to) as f32 - field.to_y(pos) as f32;
        let (from, to) = if offset.0 * dy - offset.1 * dx > 0.0 {
          (pos, to)
        } else {
          (to, pos)
        };
        strips.push([(from, (0.0, 0.0)), (from, offset), (to, offset), (to, (0.0, 0.0))]);
      };

      let (n, s, w, e) = (field.n(pos), field.s(pos), field.w(pos), field.e(pos));
      let (ne, sw, se) = (field.ne(pos), field.sw(pos), field.se(pos));

      if is_point(s) {
        if !is_owner(w) && !is_owner(sw) {
          add(s, (-1.0, 0.0));
        }
        if !is_owner(e) && !is_owner(se) {
          add(s, (1.0, 0.0));
        }
      }

      if is_point(e) {
        if !is_owner(n) && !is_owner(ne) {
          add(e, (0.0, -1.0));
        }
        if !is_owner(s) && !is_owner(se) {
          add(e, (0.0, 1.0));
        }
      }

      if is_point(se) {
        if is_owner(e) && !is_owner(s) {
          add(se, (-diag, diag));
        }
        if is_owner(s) && !is_owner(e) {
          add(se, (diag, -diag));
        }
      }

      if is_point(ne) {
        if is_owner(e) && !is_owner(n) {
          add(ne, (-diag, -diag));
        }
        if is_owner(n) && !is_owner(e) {
          add(ne, (diag, diag));
        }
      }
    }
    strips
  }

  pub fn put_point(&mut self, pos: Pos) -> bool {
    self.put_players_point(pos, self.player)
  }

  pub fn undo(&mut self) -> bool {
    if let Some(player) = self.field.last_player() {
      let moves_count = self.field.moves_count();
      for pos in self.field.last_changed_cells() {
        if self.captured[pos] == moves_count {
          self.captured[pos] = 0;
        }
      }

      self.field.undo();
      self.player = player;

      while self
        .captures
        .last()
        .is_some_and(|&(_, _, c)| c > self.field.moves_count())
      {
        self.captures.pop();
      }

      true
    } else {
      false
    }
  }

  pub fn clear(&mut self) {
    while self.undo() {}
  }
}
