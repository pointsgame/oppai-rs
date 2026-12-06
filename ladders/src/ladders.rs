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

struct Search {
  player: Player,
  /// The dots of the defender the current ladder chases.
  inner: Chased,
  /// The number of moves before the current ladder.
  start: usize,
  /// The immediate captures of the defender before the ladder.
  counters: SmallVec<[Pos; 8]>,
  /// The number of moves before the attacker's move after which the defender
  /// could escape with a capture, see `holds`. Every line through that move
  /// fails, so only the alternatives to it are searched.
  refuted: usize,
  /// Marks the attacker's groups the chase has already passed so that
  /// trajectories are searched only around the new points. The trajectories
  /// search adds the group it walks and clears its other, temporary marks.
  empty_board: Vec<u32>,
  marks: Vec<Pos>,
}

impl Search {
  fn clear_marks(&mut self, len: usize) {
    for &pos in &self.marks[len..] {
      self.empty_board[pos] = 0;
    }
    self.marks.truncate(len);
  }

  /// The attacker's turn after its move `last` and the defender's reply.
  fn attack<SS: Fn() -> bool>(&mut self, field: &mut Field, last: Pos, should_stop: &SS) -> bool {
    // The trajectories are searched only next to the part of the group the
    // chase hasn't marked yet, so that long ladders don't walk their whole wall
    // at every step. That misses a wide net whose ring closes next to the
    // marked part. The search leaves the part it walked marked.
    let marks_len = self.marks.len();
    let trajectories: SmallVec<[Trajectory<2>; 4]> = build_trajectories_from(
      field,
      last,
      &self.inner,
      self.player,
      2,
      &mut self.empty_board,
      &mut self.marks,
      should_stop,
    );
    // a single point capturing `inner` is an immediate capture the defender's
    // reply left
    if trajectories.iter().any(|trajectory| trajectory.points.len() == 1) {
      self.clear_marks(marks_len);
      return self.holds(field);
    }

    // A point can belong to several trajectories, but its evaluation doesn't
    // depend on the trajectory, so it's evaluated once.
    let mut tried = SmallVec::<[Pos; 8]>::new();
    let mut win = false;
    'outer: for trajectory in trajectories {
      let [pos1, pos2] = *trajectory.points.as_slice() else {
        continue;
      };
      for (our_pos, other_pos) in [(pos1, pos2), (pos2, pos1)] {
        if tried.contains(&our_pos) {
          continue;
        }
        tried.push(our_pos);
        if !put_attacker_point(field, self.player, our_pos) {
          continue;
        }
        self.refuted = usize::MAX;
        win = self.threaten(field, our_pos, other_pos, should_stop);
        field.undo();
        if win || should_stop() || self.refuted < field.moves_count() {
          break 'outer;
        }
      }
    }

    self.clear_marks(marks_len);

    win
  }

  /// Whether the attacker's move `last` that was just put, threatening to
  /// capture `inner` at `other`, wins. The defender occupies `other`, its
  /// captures are checked once the ladder is built, see `holds`.
  fn threaten<SS: Fn() -> bool>(&mut self, field: &mut Field, last: Pos, other: Pos, should_stop: &SS) -> bool {
    // the move alone can capture `inner` when the trajectory search reached it
    // only as the second point of a trajectory
    if all_captured(field, &self.inner) {
      return self.holds(field);
    }
    if !field.put_point(other, self.player.next()) {
      return false;
    }
    let win = self.attack(field, last, should_stop);
    field.undo();
    win
  }

  /// Whether the defender had no capture breaking the attacker's threat at
  /// any of its turns of the ladder played so far. Such a capture is an escape,
  /// so a ladder answering it isn't searched for.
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
  fn holds(&mut self, field: &mut Field) -> bool {
    let enemy = self.player.next();
    let line: SmallVec<[Pos; 16]> = SmallVec::from_slice(&field.moves[self.start..]);
    // the last move of the attacker has no reply if it captures `inner`
    if line.len() % 2 == 1 {
      field.undo();
    }
    // the cells where the defender captures
    let mut captures = SmallVec::<[Pos; 8]>::new();
    // the cells to test and the defender's points walked to find them
    let mut fresh = SmallVec::<[Pos; 64]>::new();
    let mut seen = SmallVec::<[Pos; 64]>::new();
    // a move that captures changes the groups, so the cells found after it
    // don't fit the turns before it and are collected anew
    let mut collect = true;
    let mut holds = true;
    for i in (0..line.len() - 1).step_by(2).rev() {
      let other = line[i + 1];
      collect |= field.get_delta_score(enemy) != 0;
      field.undo();
      if collect {
        collect = false;
        captures.clear();
        fresh.extend_from_slice(&self.counters);
        fresh.extend_from_slice(&line[i + 2..]);
        let len = fresh.len();
        for (j, &pos) in line[..=i].iter().enumerate() {
          let starts: &[Pos] = if j % 2 == 0 {
            &field.directions_diag(pos)
          } else {
            &[pos]
          };
          for &start in starts {
            // the cells of the taken back moves of the attacker are still
            // marked, they are among the cells to test already
            wave_diag(&mut field.q, field.stride, start, |pos| {
              if self.empty_board[pos] != 0 {
                return false;
              }
              let cell = field.points[pos];
              if cell.is_live_players_point(enemy) {
                self.empty_board[pos] = 1;
                seen.push(pos);
                true
              } else {
                if cell.is_putting_allowed() {
                  self.empty_board[pos] = 1;
                  fresh.push(pos);
                }
                false
              }
            });
          }
        }
        for pos in seen.drain(..).chain(fresh[len..].iter().copied()) {
          self.empty_board[pos] = 0;
        }
      } else {
        // the cells of the turn that was just taken back
        fresh.extend_from_slice(&line[i + 2..i + 4]);
      }
      for pos in fresh.drain(..) {
        if field.number_near_groups(pos, enemy) >= 2 && field.put_point(pos, enemy) {
          if field.get_delta_score(enemy) > 0 {
            captures.push(pos);
          }
          field.undo();
        }
      }
      if captures
        .iter()
        .any(|&pos| pos != other && breaks(field, self.player, &self.inner, pos, other))
      {
        holds = false;
        self.refuted = self.start + i;
      }
      collect |= field.get_delta_score(self.player) != 0;
      field.undo();
    }
    for (i, &pos) in line.iter().enumerate() {
      field.put_point(pos, if i % 2 == 0 { self.player } else { enemy });
    }
    holds
  }
}

/// Whether a capture of the defender at `pos` stops the attacker `player`
/// from capturing `inner` at `other`: it can break the ring, or occupy or
/// surround `other`.
fn breaks(field: &mut Field, player: Player, inner: &[Pos], pos: Pos, other: Pos) -> bool {
  let enemy = player.next();
  // a capture joins two separate runs of points, and a candidate can be
  // occupied since it was found
  if field.number_near_groups(pos, enemy) < 2 || !field.put_point(pos, enemy) {
    return false;
  }
  let result = field.get_delta_score(enemy) > 0
    && !(field.put_point(other, player) && {
      let captured = all_captured(field, inner);
      field.undo();
      captured
    });
  field.undo();
  result
}

/// The moves of `player` starting a ladder. `trajectories` and
/// `enemy_trajectories` are the trajectories of `player` and of the enemy
/// built with depth 2. If `should_stop` interrupts the search, the ladders
/// proven so far are returned.
pub fn ladder_moves<SS: Fn() -> bool>(
  field: &mut Field,
  player: Player,
  trajectories: &[Trajectory<2>],
  enemy_trajectories: &[Trajectory<2>],
  should_stop: &SS,
) -> HashSet<Pos> {
  let mut search = Search {
    player,
    inner: Chased::new(),
    start: field.moves_count(),
    counters: enemy_trajectories
      .iter()
      .filter_map(|trajectory| match *trajectory.points.as_slice() {
        [pos] => Some(pos),
        _ => None,
      })
      .collect(),
    refuted: usize::MAX,
    empty_board: vec![0; field.length()],
    marks: Vec::with_capacity(field.moves_count()),
  };
  // a point is evaluated once per set of chased dots even if it belongs to
  // several trajectories
  let mut tried = HashSet::with_capacity(2 * trajectories.len());
  let mut moves = HashSet::new();

  for trajectory in trajectories {
    if should_stop() {
      break;
    }

    let [pos1, pos2] = *trajectory.points.as_slice() else {
      continue;
    };
    search.inner = chased_dots(field, player, pos1, pos2);
    if search.inner.is_empty() {
      continue;
    }
    for (our_pos, other_pos) in [(pos1, pos2), (pos2, pos1)] {
      if !tried.insert((our_pos, search.inner.clone())) || !put_attacker_point(field, player, our_pos) {
        continue;
      }
      // A new ring goes through the first move, so it has a new point next to
      // the move or, if the move joins several groups, next to all but one of
      // them. So the largest group is marked like the wall of a longer ladder.
      search.empty_board[our_pos] = 1;
      let mut largest = 0..0;
      for pos in field.directions_diag(our_pos) {
        let len = search.marks.len();
        mark_group(field, pos, player, &mut search.empty_board, &mut search.marks);
        if search.marks.len() - len > largest.len() {
          largest = len..search.marks.len();
        }
      }
      search.empty_board[our_pos] = 0;
      // only the largest group stays marked
      search.clear_marks(largest.end);
      for pos in search.marks.drain(..largest.start) {
        search.empty_board[pos] = 0;
      }
      let win = search.threaten(field, our_pos, other_pos, should_stop);
      search.clear_marks(0);
      field.undo();
      if win {
        moves.insert(our_pos);
      }
    }
  }

  moves
}
