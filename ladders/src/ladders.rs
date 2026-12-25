//! Ladders solver.
//!
//! A ladder is a sequence of moves where every move of the attacker threatens
//! an immediate capture: the attacker puts one point of a two-point capturing
//! trajectory, so the other point captures with the next move. A pending
//! capture can be prevented either by occupying the cell that closes the ring
//! or by capturing a point of the ring. Any other move lets the attacker
//! capture `inner` with it.
//!
//! The defender occupies the other point of the trajectory, and the ladder
//! counts only if the defender had no capture breaking the ring at any of its
//! turns: answering such captures is costly, so the solver treats them as
//! escapes. The attacker is restricted to trajectories continuing from its last
//! move. So the solver can miss some ladders, but never accepts one the
//! defender can escape.
//!
//! A ladder can also be already under way: the attacker threatens to capture
//! with a single dot, and the defender occupying that cell is chased by a
//! ladder anyway. `Search::chases` finds those: the same search, started with
//! the defender's escape instead of the attacker's first move.
//!
//! A ladder chases the dots of the defender, `inner`, that the trajectory it
//! starts with captures only with both of its dots, and wins only by
//! capturing all of them. Every trajectory and threat of the attacker has to
//! capture them all, so the chase can't drift to capturing something else,
//! nor to a smaller ring cutting a diagonal link between them off. Other
//! captures don't count for either side: a capture of the defender matters
//! only if it breaks the attacker's capture of `inner`.

use oppai_common::common::is_last_move_stupid;
use oppai_common::trajectory::{Trajectory, build_trajectories_from};
use oppai_field::field::wave_diag;
use oppai_field::field::{Field, Pos};
use oppai_field::player::Player;
use smallvec::SmallVec;
use std::collections::HashSet;

/// The dots of the defender a ladder chases, sorted, see `chased_dots`.
type Chased = SmallVec<[Pos; 8]>;

fn mark_group(field: &mut Field, start_pos: Pos, player: Player, empty_board: &mut [u32], marks: &mut Vec<Pos>) {
  wave_diag(&mut field.q, field.stride, start_pos, |pos| {
    if empty_board[pos] != 0 {
      return false;
    }
    let cell = field.points[pos];
    if cell.is_live_players_point(player) {
      empty_board[pos] = 1;
      marks.push(pos);
      true
    } else {
      false
    }
  });
}

/// Whether all of the chased dots `inner` are captured.
fn all_captured(field: &Field, inner: &[Pos]) -> bool {
  inner.iter().all(|&pos| field.cell(pos).is_captured())
}

/// The dots of the defender a ladder starting with the trajectory `pos1`,
/// `pos2` of the attacker `player` chases: the ones it captures only with both
/// of its dots, sorted so that trajectories capturing the same dots compare
/// equal. `pos1` captures nothing alone, see `build_trajectories`, but `pos2`
/// can, so `pos2` is put first and the dots `pos1` captures after it are the
/// ones that need both. Unless `pos2` is captured itself, which happens in the
/// defender's empty base when it captures nothing alone, so then they are put
/// in the trajectory's order.
fn chased_dots(field: &mut Field, player: Player, pos1: Pos, pos2: Pos) -> Chased {
  let enemy = player.next();
  field.put_point(pos2, player);
  // `pos2` is captured itself if the defender's score grows
  let last = if field.get_delta_score(player) < 0 {
    field.undo();
    field.put_point(pos1, player);
    pos2
  } else {
    pos1
  };
  // The second point alone can capture the cell of the first one, then the
  // pair captures nothing more than the second point alone.
  if !field.put_point(last, player) {
    field.undo();
    return Chased::new();
  }
  let mut inner: Chased = field
    .last_changes()
    .iter()
    .filter(|&&(pos, cell)| cell.is_live_players_point(enemy) && field.cell(pos).is_captured())
    .map(|&(pos, _)| pos)
    .collect();
  field.undo();
  field.undo();
  inner.sort_unstable();
  inner
}

/// The live dots of the enemy of `player` that its dot at `pos` captures,
/// sorted.
fn captured_dots(field: &mut Field, player: Player, pos: Pos) -> Chased {
  let enemy = player.next();
  if !field.put_point(pos, player) {
    return Chased::new();
  }
  let mut inner: Chased = field
    .last_changes()
    .iter()
    .filter(|&&(pos, cell)| cell.is_live_players_point(enemy) && field.cell(pos).is_captured())
    .map(|&(pos, _)| pos)
    .collect();
  field.undo();
  inner.sort_unstable();
  inner
}

/// Puts the attacker's point that starts or continues a ladder, returning
/// false if it's not worth it. A point in the defender's empty base is
/// worth it only if it captures, otherwise it's captured itself, which
/// `is_last_move_stupid` rules out.
fn put_attacker_point(field: &mut Field, player: Player, pos: Pos) -> bool {
  if !field.put_point(pos, player) {
    return false;
  }
  if is_last_move_stupid(field, pos, player) {
    field.undo();
    return false;
  }
  true
}

/// The ladders solver. It keeps its buffers between the calls of
/// `ladders`, so it's worth reusing for the positions of one field.
pub struct Search {
  /// The starts tried in the current call, see `ladders`.
  tried: HashSet<(Pos, Chased)>,
  buffers: Buffers,
}

/// The buffers of a call of `Search::ladders`, kept to be reused.
struct Buffers {
  /// The immediate captures of the defender before the ladder.
  counters: Vec<Pos>,
  /// Marks the attacker's groups the chase has already passed so that
  /// trajectories are searched only around the new points. The trajectories
  /// search adds the group it walks and clears its other, temporary marks.
  empty_board: Vec<u32>,
  marks: Vec<Pos>,
  /// The buffers of `Chase::holds`: the moves of the ladder, the cells where
  /// the defender captures, the cells to test and the cells marked to find
  /// them.
  line: Vec<Pos>,
  captures: Vec<Pos>,
  fresh: Vec<Pos>,
  marked: Vec<Pos>,
}

impl Search {
  /// A solver for the positions of fields of the given `length`, see
  /// `Field::length`.
  pub fn new(length: usize) -> Self {
    Search {
      tried: HashSet::new(),
      buffers: Buffers {
        counters: Vec::new(),
        empty_board: vec![0; length],
        marks: Vec::new(),
        line: Vec::new(),
        captures: Vec::new(),
        fresh: Vec::new(),
        marked: Vec::new(),
      },
    }
  }

  /// Calls `on_ladder` for every ladder of `player` found, with the move
  /// starting it and the dots of the enemy it's guaranteed to capture. A move
  /// can start several ladders chasing different dots, and a set of dots can
  /// be chased by ladders starting with different moves. `trajectories` and
  /// `enemy_trajectories` are the trajectories of `player` and of the enemy
  /// built with depth 2. If `should_stop` interrupts the search, only the
  /// ladders proven so far are reported.
  pub fn ladders<SS: Fn() -> bool, F: FnMut(Pos, &[Pos])>(
    &mut self,
    field: &mut Field,
    player: Player,
    trajectories: &[Trajectory<2>],
    enemy_trajectories: &[Trajectory<2>],
    should_stop: &SS,
    mut on_ladder: F,
  ) {
    let mut chase = Chase::new(&mut self.buffers, field, player, enemy_trajectories, false);
    // a point is evaluated once per set of chased dots even if it belongs to
    // several trajectories
    self.tried.clear();

    for trajectory in trajectories {
      if should_stop() {
        break;
      }

      let [pos1, pos2] = *trajectory.points.as_slice() else {
        continue;
      };
      chase.inner = chased_dots(field, player, pos1, pos2);
      if chase.inner.is_empty() {
        continue;
      }
      for (our_pos, other_pos) in [(pos1, pos2), (pos2, pos1)] {
        if self.tried.insert((our_pos, chase.inner.clone())) && chase.begin(field, our_pos, other_pos, should_stop) {
          on_ladder(our_pos, &chase.inner);
        }
      }
    }
  }

  /// Calls `on_chase` for every ladder of `player` already under way: a cell
  /// where `player` captures with a single dot such that the enemy occupying
  /// it is still chased down by a ladder, with that cell and the dots of the
  /// enemy the ladder is guaranteed to capture, the ones the single dot
  /// captures. The ladder is searched for from every group of `player` next to
  /// the cell. `trajectories`, `enemy_trajectories` and `should_stop` are as
  /// in `ladders`.
  pub fn chases<SS: Fn() -> bool, F: FnMut(Pos, &[Pos])>(
    &mut self,
    field: &mut Field,
    player: Player,
    trajectories: &[Trajectory<2>],
    enemy_trajectories: &[Trajectory<2>],
    should_stop: &SS,
    mut on_chase: F,
  ) {
    self.tried.clear();
    let mut chase = Chase::new(&mut self.buffers, field, player, enemy_trajectories, true);

    for trajectory in trajectories {
      if should_stop() {
        break;
      }

      let [pos] = *trajectory.points.as_slice() else {
        continue;
      };
      chase.inner = captured_dots(field, player, pos);
      if !chase.inner.is_empty()
        && self.tried.insert((pos, chase.inner.clone()))
        && chase.escape_fails(field, pos, should_stop)
      {
        on_chase(pos, &chase.inner);
      }
    }
  }
}

/// The state of one call of `Search::ladders` or `Search::chases`.
struct Chase<'a> {
  /// The attacker.
  player: Player,
  /// The dots of the defender the current ladder chases.
  inner: Chased,
  /// The number of moves before the current ladder.
  start: usize,
  /// Whether the ladder is already under way, so that its moves start with
  /// the defender's escape rather than with the attacker's threat, see
  /// `Search::chases`.
  escape: bool,
  buffers: &'a mut Buffers,
}

/// The outcome of a line of a ladder.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Outcome {
  Win,
  Loss,
  /// Lost: the defender could escape with a capture after the attacker's move
  /// following this number of moves, the earliest such move of the line, see
  /// `Chase::holds`. Every line through that move fails, so only the
  /// alternatives to it are searched.
  Refuted(usize),
}

impl<'a> Chase<'a> {
  /// The state of a call of `Search::ladders` or, with `escape`, of
  /// `Search::chases` for the attacker `player`.
  fn new(
    buffers: &'a mut Buffers,
    field: &Field,
    player: Player,
    enemy_trajectories: &[Trajectory<2>],
    escape: bool,
  ) -> Self {
    debug_assert_eq!(buffers.empty_board.len(), field.length());
    buffers.counters.clear();
    buffers.counters.extend(
      enemy_trajectories
        .iter()
        .filter_map(|trajectory| match *trajectory.points.as_slice() {
          [pos] => Some(pos),
          _ => None,
        }),
    );
    Chase {
      player,
      inner: Chased::new(),
      start: field.moves_count(),
      escape,
      buffers,
    }
  }

  fn clear_marks(&mut self, len: usize) {
    for &pos in &self.buffers.marks[len..] {
      self.buffers.empty_board[pos] = 0;
    }
    self.buffers.marks.truncate(len);
  }

  /// Whether the ladder starting with the attacker's move `our_pos`,
  /// threatening to capture `inner` at `other_pos`, wins.
  fn begin<SS: Fn() -> bool>(&mut self, field: &mut Field, our_pos: Pos, other_pos: Pos, should_stop: &SS) -> bool {
    if !put_attacker_point(field, self.player, our_pos) {
      return false;
    }
    // A new ring goes through the first move, so it has a new point next to
    // the move or, if the move joins several groups, next to all but one of
    // them. So the largest group is marked like the wall of a longer ladder.
    self.buffers.empty_board[our_pos] = 1;
    let mut largest = 0..0;
    for pos in field.directions_diag(our_pos) {
      let len = self.buffers.marks.len();
      mark_group(
        field,
        pos,
        self.player,
        &mut self.buffers.empty_board,
        &mut self.buffers.marks,
      );
      if self.buffers.marks.len() - len > largest.len() {
        largest = len..self.buffers.marks.len();
      }
    }
    self.buffers.empty_board[our_pos] = 0;
    // only the largest group stays marked
    self.clear_marks(largest.end);
    for pos in self.buffers.marks.drain(..largest.start) {
      self.buffers.empty_board[pos] = 0;
    }
    let outcome = self.threaten(field, our_pos, other_pos, should_stop);
    self.clear_marks(0);
    field.undo();
    outcome == Outcome::Win
  }

  /// Whether the defender occupying `pos`, where the attacker captures
  /// `inner` with a single dot, is chased down by a ladder of one of the
  /// attacker's groups next to `pos`.
  fn escape_fails<SS: Fn() -> bool>(&mut self, field: &mut Field, pos: Pos, should_stop: &SS) -> bool {
    if !field.put_point(pos, self.player.next()) {
      return false;
    }
    // one dot of every group next to the escape, found by marking the groups
    let mut groups = SmallVec::<[Pos; 4]>::new();
    for next in field.directions_diag(pos) {
      if self.buffers.empty_board[next] == 0 && field.cell(next).is_live_players_point(self.player) {
        groups.push(next);
        mark_group(
          field,
          next,
          self.player,
          &mut self.buffers.empty_board,
          &mut self.buffers.marks,
        );
      }
    }
    self.clear_marks(0);
    let mut fails = false;
    for last in groups {
      if should_stop() {
        break;
      }
      if self.attack(field, last, should_stop) == Outcome::Win {
        fails = true;
        break;
      }
    }
    field.undo();
    fails
  }

  /// The attacker's turn after its move `last` and the defender's reply.
  fn attack<SS: Fn() -> bool>(&mut self, field: &mut Field, last: Pos, should_stop: &SS) -> Outcome {
    // The trajectories are searched only next to the part of the group the
    // chase hasn't marked yet, so that long ladders don't walk their whole wall
    // at every step. That misses a wide net whose ring closes next to the
    // marked part. The search leaves the part it walked marked.
    let marks_len = self.buffers.marks.len();
    let trajectories: SmallVec<[Trajectory<2>; 4]> = build_trajectories_from(
      field,
      last,
      &self.inner,
      self.player,
      2,
      &mut self.buffers.empty_board,
      &mut self.buffers.marks,
      should_stop,
    );
    // a single point capturing `inner` is an immediate capture the defender's
    // reply left
    if trajectories.iter().any(|trajectory| trajectory.points.len() == 1) {
      self.clear_marks(marks_len);
      return self.holds(field);
    }

    // A point can belong to several trajectories. Its evaluation depends on
    // the cell the defender occupies: with two threats, a capture of the
    // defender can break one but not the other. So it's evaluated once per
    // such cell.
    let mut tried = SmallVec::<[(Pos, Pos); 8]>::new();
    let mut outcome = Outcome::Loss;
    'outer: for trajectory in trajectories {
      let [pos1, pos2] = *trajectory.points.as_slice() else {
        continue;
      };
      for (our_pos, other_pos) in [(pos1, pos2), (pos2, pos1)] {
        if tried.contains(&(our_pos, other_pos)) {
          continue;
        }
        tried.push((our_pos, other_pos));
        if !put_attacker_point(field, self.player, our_pos) {
          continue;
        }
        outcome = self.threaten(field, our_pos, other_pos, should_stop);
        field.undo();
        if outcome == Outcome::Win || should_stop() {
          break 'outer;
        }
        // a refutation before this move fails every alternative to it
        if let Outcome::Refuted(refuted) = outcome
          && refuted < field.moves_count()
        {
          break 'outer;
        }
      }
    }

    self.clear_marks(marks_len);

    outcome
  }

  /// The outcome of the attacker's move `last` that was just put, threatening
  /// to capture `inner` at `other`. The defender occupies `other`, its
  /// captures are checked once the ladder is built, see `holds`.
  fn threaten<SS: Fn() -> bool>(&mut self, field: &mut Field, last: Pos, other: Pos, should_stop: &SS) -> Outcome {
    // the move alone can capture `inner` when the trajectory search reached it
    // only as the second point of a trajectory
    if all_captured(field, &self.inner) {
      return self.holds(field);
    }
    if !field.put_point(other, self.player.next()) {
      return Outcome::Loss;
    }
    let outcome = self.attack(field, last, should_stop);
    field.undo();
    outcome
  }

  /// Wins if the defender had no capture breaking the attacker's threat at any
  /// of its turns of the ladder played so far. Such a capture is an escape, so
  /// a ladder answering it isn't searched for, and the earliest turn it's
  /// found at is the refuted one. A ladder already under way starts with the
  /// defender's turn of its escape.
  ///
  /// The ladder is taken back turn by turn and then played again. While no
  /// move captures, the groups only lose points on the way back, so a cell
  /// where the defender captures at some turn is a capture at every later
  /// turn it's empty at as well: the ring and the points inside it are still
  /// there. So a cell is tested once, when it's first seen empty, and only the
  /// captures found are checked at the earlier turns.
  ///
  /// A capture the defender didn't have before the ladder goes through one of
  /// its moves or encloses one of the attacker's moves, and its closing cell
  /// can be next to any part of the ring. So the cells to test are the ones
  /// next to these groups and the ones the ladder occupies, in addition to the
  /// captures it had before the ladder.
  fn holds(&mut self, field: &mut Field) -> Outcome {
    let enemy = self.player.next();
    self.buffers.line.clear();
    self.buffers.line.extend_from_slice(&field.moves[self.start..]);
    // the moves of the attacker are the ones at the indices of this parity
    let attacker = self.escape as usize;
    let len = self.buffers.line.len();
    // the last move of the attacker has no reply if it captures `inner`
    let replies_end = if len % 2 != attacker {
      field.undo();
      len - 1
    } else {
      len
    };
    // a move that captures changes the groups, so the cells found after it
    // don't fit the turns before it and are collected anew
    let mut collect = true;
    let mut refuted = None;
    // the defender's replies, the latest first
    for k in (1 - attacker..replies_end).step_by(2).rev() {
      let other = self.buffers.line[k];
      collect |= field.get_delta_score(enemy) != 0;
      field.undo();
      if collect {
        collect = false;
        self.buffers.captures.clear();
        self.buffers.fresh.extend_from_slice(&self.buffers.counters);
        self.buffers.fresh.extend_from_slice(&self.buffers.line[k + 1..]);
        // so that the walks don't add these cells again; the taken back moves
        // of the attacker are still marked, and the occupied cells aren't
        // marked to let the walks start from the defender's moves
        for &pos in &self.buffers.fresh {
          if self.buffers.empty_board[pos] == 0 && field.cell(pos).is_putting_allowed() {
            self.buffers.empty_board[pos] = 1;
            self.buffers.marked.push(pos);
          }
        }
        let len = self.buffers.fresh.len();
        for (j, &pos) in self.buffers.line[..k].iter().enumerate() {
          let starts: &[Pos] = if j % 2 == attacker {
            &field.directions_diag(pos)
          } else {
            &[pos]
          };
          for &start in starts {
            wave_diag(&mut field.q, field.stride, start, |pos| {
              if self.buffers.empty_board[pos] != 0 {
                return false;
              }
              let cell = field.points[pos];
              if cell.is_live_players_point(enemy) {
                self.buffers.empty_board[pos] = 1;
                self.buffers.marked.push(pos);
                true
              } else {
                if cell.is_putting_allowed() {
                  self.buffers.empty_board[pos] = 1;
                  self.buffers.fresh.push(pos);
                }
                false
              }
            });
          }
        }
        for pos in self
          .buffers
          .marked
          .drain(..)
          .chain(self.buffers.fresh[len..].iter().copied())
        {
          self.buffers.empty_board[pos] = 0;
        }
      } else {
        // the cells of the turn that was just taken back
        self.buffers.fresh.extend_from_slice(&self.buffers.line[k + 1..k + 3]);
      }
      for pos in self.buffers.fresh.drain(..) {
        if field.number_near_groups(pos, enemy) >= 2 && field.put_point(pos, enemy) {
          if field.get_delta_score(enemy) > 0 {
            self.buffers.captures.push(pos);
          }
          field.undo();
        }
      }
      if self
        .buffers
        .captures
        .iter()
        .any(|&pos| pos != other && self.breaks(field, pos, other))
      {
        // the earliest turn is the last one found; it follows the attacker's
        // move before the reply, or the moves before the escape
        refuted = Some((self.start + k).saturating_sub(1));
      }
      // the escape has no attacker's move before it in the line
      if k > 0 {
        collect |= field.get_delta_score(self.player) != 0;
        field.undo();
      }
    }
    for (i, &pos) in self.buffers.line.iter().enumerate() {
      field.put_point(pos, if i % 2 == attacker { self.player } else { enemy });
    }
    refuted.map_or(Outcome::Win, Outcome::Refuted)
  }

  /// Whether a capture of the defender at `pos` stops the attacker from
  /// capturing `inner` at `other`: it can break the ring, or occupy or
  /// surround `other`.
  fn breaks(&self, field: &mut Field, pos: Pos, other: Pos) -> bool {
    let enemy = self.player.next();
    // a capture joins two separate runs of points, and a candidate can be
    // occupied since it was found
    if field.number_near_groups(pos, enemy) < 2 || !field.put_point(pos, enemy) {
      return false;
    }
    let result = field.get_delta_score(enemy) > 0
      && !(field.put_point(other, self.player) && {
        let captured = all_captured(field, &self.inner);
        field.undo();
        captured
      });
    field.undo();
    result
  }
}
