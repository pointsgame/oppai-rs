//! Alpha-beta search with a positional evaluation.
//!
//! An iterative deepening principal variation search over the moves near the
//! existing dots, with a transposition table, killer moves and the history
//! heuristic for move ordering. The leaves are judged by
//! [`Evaluator::evaluate_after_move`], so the side to move has its groups
//! valued as they were before the last move - it gets to answer that move.

use crate::evaluation::{Evaluator, Snapshot};
use oppai_common::common::is_last_move_stupid;
use oppai_field::{
  field::{Field, NonZeroPos, Pos},
  player::Player,
};
use std::cmp::Reverse;

const INFINITY: i32 = i32::MAX / 2;

/// Plies the killer moves are kept for.
const MAX_PLY: usize = 128;

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WideMinimaxConfig {
  /// Number of entries of the transposition table.
  pub hash_table_size: usize,
}

impl Default for WideMinimaxConfig {
  fn default() -> Self {
    Self {
      hash_table_size: 1 << 20,
    }
  }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Bound {
  #[default]
  Empty,
  Exact,
  Lower,
  Upper,
}

#[derive(Clone, Copy, Debug, Default)]
struct Entry {
  hash: u64,
  value: i32,
  pos: u32,
  depth: u8,
  bound: Bound,
}

pub struct WideMinimax {
  config: WideMinimaxConfig,
  table: Vec<Entry>,
}

impl WideMinimax {
  pub fn new(config: WideMinimaxConfig) -> Self {
    let table = vec![Entry::default(); config.hash_table_size.max(1)];
    Self { config, table }
  }

  pub fn config(&self) -> &WideMinimaxConfig {
    &self.config
  }

  pub fn clear(&mut self) {
    self.table.fill(Entry::default());
  }

  /// Searches for the best move of `player`, deepening until `max_depth` is
  /// reached or `should_stop` returns true. Returns the best move, its
  /// estimation and the depth of the last completed iteration.
  pub fn search<SS: Fn() -> bool>(
    &mut self,
    field: &mut Field,
    player: Player,
    max_depth: Option<u32>,
    should_stop: &SS,
  ) -> (Option<NonZeroPos>, i32, u32) {
    let mut searcher = Searcher::new(field, &mut self.table, should_stop);
    searcher.search_root(player, max_depth.unwrap_or(u32::MAX))
  }
}

/// Counts of dots of each player around every cell, at distance 1 and 2.
struct Proximity {
  width: i32,
  height: i32,
  stride: Pos,
  near1: [Vec<u16>; 2],
  near2: [Vec<u16>; 2],
}

impl Proximity {
  fn new(field: &Field) -> Self {
    let length = field.length();
    let mut proximity = Self {
      width: field.width() as i32,
      height: field.height() as i32,
      stride: field.stride as Pos,
      near1: [vec![0; length], vec![0; length]],
      near2: [vec![0; length], vec![0; length]],
    };
    for (pos, player) in field.colored_moves() {
      proximity.update(pos, player, true);
    }
    proximity
  }

  fn update(&mut self, pos: Pos, player: Player, add: bool) {
    let x = (pos % self.stride) as i32 - 1;
    let y = (pos / self.stride) as i32 - 1;
    let index = player as usize;
    for ny in (y - 2).max(0)..=(y + 2).min(self.height - 1) {
      for nx in (x - 2).max(0)..=(x + 2).min(self.width - 1) {
        let neighbor = (ny as Pos + 1) * self.stride + nx as Pos + 1;
        let near1 = (nx - x).abs() <= 1 && (ny - y).abs() <= 1;
        if add {
          self.near2[index][neighbor] += 1;
          if near1 {
            self.near1[index][neighbor] += 1;
          }
        } else {
          self.near2[index][neighbor] -= 1;
          if near1 {
            self.near1[index][neighbor] -= 1;
          }
        }
      }
    }
  }

  #[inline]
  fn near1(&self, pos: Pos, player: Player) -> bool {
    self.near1[player as usize][pos] > 0
  }

  #[inline]
  fn near2(&self, pos: Pos, player: Player) -> bool {
    self.near2[player as usize][pos] > 0
  }
}

/// Which moves are considered at a node.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MovesKind {
  /// Near any dot.
  Root,
  /// Near our dots or right next to the enemy's ones.
  Inner,
  /// Right next to our dots, for the last move before the evaluation.
  Last,
}

struct Searcher<'a, SS: Fn() -> bool> {
  field: &'a mut Field,
  table: &'a mut [Entry],
  evaluator: Evaluator,
  proximity: Proximity,
  history: [Vec<u32>; 2],
  killers: Vec<[Pos; 2]>,
  should_stop: &'a SS,
  stopped: bool,
  nodes: u64,
}

impl<'a, SS: Fn() -> bool> Searcher<'a, SS> {
  fn new(field: &'a mut Field, table: &'a mut [Entry], should_stop: &'a SS) -> Self {
    let length = field.length();
    Self {
      evaluator: Evaluator::new(field),
      proximity: Proximity::new(field),
      history: [vec![0; length], vec![0; length]],
      killers: vec![[0; 2]; MAX_PLY + 1],
      field,
      table,
      should_stop,
      stopped: false,
      nodes: 0,
    }
  }

  fn check_stop(&mut self) -> bool {
    if !self.stopped && (self.should_stop)() {
      self.stopped = true;
    }
    self.stopped
  }

  /// Puts a point unless the move is pointless: the point gets captured right
  /// away, stands in a trap or in a corner.
  fn make_move(&mut self, pos: Pos, player: Player) -> bool {
    if !self.field.put_point(pos, player) {
      return false;
    }
    if is_last_move_stupid(self.field, pos, player) {
      self.field.undo();
      return false;
    }
    self.proximity.update(pos, player, true);
    self.nodes += 1;
    true
  }

  fn unmake_move(&mut self, pos: Pos, player: Player) {
    self.proximity.update(pos, player, false);
    self.field.undo();
  }

  fn candidates(&self, player: Player, kind: MovesKind) -> Vec<Pos> {
    let enemy = player.next();
    let filter = |pos: Pos| match kind {
      MovesKind::Root => self.proximity.near2(pos, player) || self.proximity.near2(pos, enemy),
      MovesKind::Inner => self.proximity.near2(pos, player) || self.proximity.near1(pos, enemy),
      MovesKind::Last => self.proximity.near1(pos, player),
    };
    let moves = (self.field.min_pos()..=self.field.max_pos())
      .filter(|&pos| self.field.cell(pos).is_putting_allowed() && filter(pos))
      .collect::<Vec<_>>();
    if moves.is_empty() && kind == MovesKind::Last {
      self.candidates(player, MovesKind::Inner)
    } else {
      moves
    }
  }

  fn order_moves(&self, moves: &mut [Pos], player: Player, ply: usize, best: Pos) {
    let enemy = player.next();
    let killers = self.killers[ply.min(MAX_PLY)];
    let history = &self.history[player as usize];
    moves.sort_by_cached_key(|&pos| {
      let mut key = history[pos] as u64;
      if pos == best {
        key += 1 << 40;
      } else if pos == killers[0] {
        key += 1 << 39;
      } else if pos == killers[1] {
        key += 1 << 38;
      }
      // the move might capture or prevent a capture
      if self.field.number_near_groups(pos, player) >= 2 {
        key += 1 << 36;
      }
      if self.field.number_near_groups(pos, enemy) >= 2 {
        key += 1 << 35;
      }
      Reverse(key)
    });
  }

  fn probe(&self, hash: u64) -> Option<Entry> {
    let entry = self.table[(hash % self.table.len() as u64) as usize];
    (entry.bound != Bound::Empty && entry.hash == hash).then_some(entry)
  }

  fn store(&mut self, hash: u64, depth: u32, value: i32, bound: Bound, pos: Pos) {
    let index = (hash % self.table.len() as u64) as usize;
    let entry = &mut self.table[index];
    if entry.hash != hash || depth as u8 >= entry.depth || entry.bound == Bound::Empty {
      *entry = Entry {
        hash,
        value,
        pos: pos as u32,
        depth: depth.min(u8::MAX as u32) as u8,
        bound,
      };
    }
  }

  fn reward(&mut self, pos: Pos, player: Player, depth: u32, ply: usize) {
    let history = &mut self.history[player as usize][pos];
    *history = history.saturating_add(depth * depth);
    let killers = &mut self.killers[ply.min(MAX_PLY)];
    if killers[0] != pos {
      killers[1] = killers[0];
      killers[0] = pos;
    }
  }

  /// Evaluation for `player` to move right after the enemy's move.
  fn evaluate_leaf(&mut self, player: Player, before: Option<&Snapshot>) -> i32 {
    match before {
      Some(before) => -self.evaluator.evaluate_after_move(self.field, player.next(), before),
      None => self.evaluator.evaluate(self.field, player),
    }
  }

  fn alpha_beta(
    &mut self,
    player: Player,
    depth: u32,
    ply: usize,
    mut alpha: i32,
    beta: i32,
    before: Option<&Snapshot>,
  ) -> i32 {
    if self.check_stop() {
      return 0;
    }
    if depth == 0 {
      return self.evaluate_leaf(player, before);
    }

    let hash = self.field.colored_hash(player);
    let mut best_pos = 0;
    if let Some(entry) = self.probe(hash) {
      best_pos = entry.pos as Pos;
      if entry.depth as u32 >= depth {
        match entry.bound {
          Bound::Exact => return entry.value,
          Bound::Lower if entry.value >= beta => return entry.value,
          Bound::Upper if entry.value <= alpha => return entry.value,
          _ => {}
        }
      }
    }

    let kind = if depth == 1 { MovesKind::Last } else { MovesKind::Inner };
    let mut moves = self.candidates(player, kind);
    self.order_moves(&mut moves, player, ply, best_pos);

    // the children are leaves, they need the enemy's groups as they are now
    let snapshot = (depth == 1).then(|| self.evaluator.snapshot(self.field, player.next()));
    let enemy = player.next();
    let alpha_original = alpha;
    let mut best = -INFINITY;
    let mut searched = 0;
    for pos in moves {
      if !self.make_move(pos, player) {
        continue;
      }
      let value = if searched == 0 {
        -self.alpha_beta(enemy, depth - 1, ply + 1, -beta, -alpha, snapshot.as_ref())
      } else {
        let value = -self.alpha_beta(enemy, depth - 1, ply + 1, -alpha - 1, -alpha, snapshot.as_ref());
        if value > alpha && value < beta {
          -self.alpha_beta(enemy, depth - 1, ply + 1, -beta, -alpha, snapshot.as_ref())
        } else {
          value
        }
      };
      self.unmake_move(pos, player);
      if self.stopped {
        return 0;
      }
      searched += 1;
      if value > best {
        best = value;
        best_pos = pos;
      }
      if value > alpha {
        alpha = value;
        if alpha >= beta {
          self.reward(pos, player, depth, ply);
          break;
        }
      }
    }

    if searched == 0 {
      // nothing sensible to play, the position stays as it is
      return self.evaluator.evaluate(self.field, player);
    }

    let bound = if best <= alpha_original {
      Bound::Upper
    } else if best >= beta {
      Bound::Lower
    } else {
      Bound::Exact
    };
    self.store(hash, depth, best, bound, best_pos);
    best
  }

  fn search_root(&mut self, player: Player, max_depth: u32) -> (Option<NonZeroPos>, i32, u32) {
    let mut moves = self.candidates(player, MovesKind::Root);
    moves.retain(|&pos| {
      // can't borrow self mutably in the closure, so check by hand
      let field = &mut *self.field;
      if !field.put_point(pos, player) {
        return false;
      }
      let stupid = is_last_move_stupid(field, pos, player);
      field.undo();
      !stupid
    });

    if moves.is_empty() {
      info!("No moves to analyze.");
      return (None, self.evaluator.evaluate(self.field, player), 0);
    }
    if let [pos] = moves[..] {
      info!("The only move is ({}, {}).", self.field.to_x(pos), self.field.to_y(pos));
      return (NonZeroPos::new(pos), self.evaluator.evaluate(self.field, player), 0);
    }

    let hash = self.field.colored_hash(player);
    let best_pos = self.probe(hash).map_or(0, |entry| entry.pos as Pos);
    self.order_moves(&mut moves, player, 0, best_pos);
    let mut moves = moves.into_iter().map(|pos| (pos, -INFINITY)).collect::<Vec<_>>();

    // the root's children are leaves on the first iteration
    let snapshot = self.evaluator.snapshot(self.field, player.next());
    let enemy = player.next();
    let mut best_move = None;
    let mut best_value = -INFINITY;
    let mut completed_depth = 0;
    let max_depth = max_depth.min(self.field.width() * self.field.height());

    for depth in 1..=max_depth {
      let mut alpha = -INFINITY;
      let mut iteration_best = None;
      for (i, (pos, value)) in moves.iter_mut().enumerate() {
        let pos = *pos;
        if !self.make_move(pos, player) {
          continue;
        }
        let before = (depth == 1).then_some(&snapshot);
        let mut result = if i == 0 {
          -self.alpha_beta(enemy, depth - 1, 1, -INFINITY, INFINITY, before)
        } else {
          -self.alpha_beta(enemy, depth - 1, 1, -alpha - 1, -alpha, before)
        };
        if i > 0 && result > alpha && !self.stopped {
          result = -self.alpha_beta(enemy, depth - 1, 1, -INFINITY, -alpha, before);
        }
        self.unmake_move(pos, player);
        if self.stopped {
          break;
        }
        *value = result;
        if result > alpha {
          alpha = result;
          iteration_best = Some(pos);
        }
      }

      if self.stopped {
        // a move that was fully searched and beat the first one is better
        // than the previous iteration's choice
        if let Some(pos) = iteration_best {
          best_move = Some(pos);
          best_value = alpha;
        }
        break;
      }

      best_move = iteration_best;
      best_value = alpha;
      completed_depth = depth;
      info!(
        "Depth {}: best move ({}, {}) with estimation {}, {} nodes.",
        depth,
        best_move.map_or(0, |pos| self.field.to_x(pos)),
        best_move.map_or(0, |pos| self.field.to_y(pos)),
        best_value,
        self.nodes
      );
      // the best move first, the rest by their (bounds of) values
      moves.sort_by_key(|&(pos, value)| (Some(pos) != best_move, Reverse(value)));
    }

    if best_move.is_none() {
      // stopped before the first move was searched, take the most promising one
      best_move = Some(moves[0].0);
      best_value = self.evaluator.evaluate(self.field, player);
    }
    (best_move.and_then(NonZeroPos::new), best_value, completed_depth)
  }
}
