//! Ladders solver.
//!
//! A ladder is a sequence of moves where every move of the attacker threatens
//! an immediate capture: the attacker puts one point of a two-point capturing
//! trajectory, so the other point captures with the next move. The attacker is
//! restricted to trajectories continuing from its last move, so the solver can
//! miss some ladders, but the defender is not restricted. A pending capture
//! can be prevented either by occupying the cell that closes the ring or by
//! capturing a point of the ring, so the defender tries occupying the other
//! point of the trajectory and every capture breaking its ring. Any other
//! move lets the attacker capture `inner` with it.
//!
//! A ladder chases the dots of the defender, `inner`, that the trajectory it
//! starts with captures only with both of its dots, and wins only by
//! capturing all of them. Every trajectory and threat of the attacker has to
//! capture them all, so the chase can't drift to capturing something else,
//! nor to a smaller ring cutting a diagonal link between them off. Other
//! captures don't count for either side: a counter capture of the defender
//! matters only if it breaks the attacker's capture of `inner`.

use oppai_common::common::is_last_move_stupid;
use oppai_common::trajectory::{Trajectory, build_trajectories_from};
use oppai_field::field::wave_diag;
use oppai_field::field::{Field, Pos};
use oppai_field::player::Player;
use smallvec::SmallVec;
use std::collections::HashSet;
use std::iter;

/// Positions where a player captures with the next move. They are checked
/// again before use since later moves can spoil them.
type Captures = SmallVec<[Pos; 8]>;

/// The dots of the defender a ladder chases, sorted, see `chased_dots`.
type Chased = SmallVec<[Pos; 8]>;

fn mark_group(field: &mut Field, start_pos: Pos, player: Player, empty_board: &mut [u32], marks: &mut Vec<Pos>) {
  wave_diag(&mut field.q, field.stride, start_pos, |pos| {
    if empty_board[pos] != 0 {
      return false;
    }
    let cell = field.points[pos];
    if cell.is_players_point(player) {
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

/// Whether putting a point of the player at `pos` captures all of `inner`.
fn captures_inner(field: &mut Field, player: Player, pos: Pos, inner: &[Pos]) -> bool {
  if !field.put_point(pos, player) {
    return false;
  }
  let result = all_captured(field, inner);
  field.undo();
  result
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

/// Whether putting a point of the player at the empty `pos` can capture:
/// it has to join two separate runs of the player's points around it unless
/// captured points inside the ring come back to life.
fn is_candidate(field: &Field, pos: Pos, player: Player) -> bool {
  field.number_near_groups(pos, player) >= 2
    || field.captured_count(player.next()) != 0 && field.captured_ring(pos, player) != 0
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
  /// Marks the attacker's groups the chase has already passed so that
  /// trajectories are searched only around the new points, and the
  /// defender's groups whose neighbors are already checked for candidates.
  /// The marks don't interfere: a search for one player's trajectories or
  /// groups never walks through the other player's points, and the
  /// trajectories search clears its own temporary marks.
  empty_board: Vec<u32>,
  marks: Vec<Pos>,
  /// Empty cells next to the marked defender's points that can close a ring
  /// of the defender, see `is_candidate`: a new point of the defender can
  /// close a ring at any of them, not only next to itself. Only new points of
  /// the defender change that.
  candidates: Vec<Pos>,
  candidates_board: Vec<bool>,
}

#[allow(clippy::too_many_arguments)]
impl Search {
  fn new(length: usize) -> Self {
    Search {
      empty_board: iter::repeat_n(0, length).collect(),
      marks: Vec::with_capacity(length),
      candidates: Vec::new(),
      candidates_board: iter::repeat_n(false, length).collect(),
    }
  }

  fn clear_marks(&mut self, len: usize) {
    for &pos in &self.marks[len..] {
      self.empty_board[pos] = 0;
    }
    self.marks.truncate(len);
  }

  /// Marks the `enemy`'s groups containing `starts` and adds the candidates
  /// next to them.
  fn extend_candidates(&mut self, field: &mut Field, enemy: Player, starts: &[Pos]) {
    let board = &mut self.empty_board;
    let marks = &mut self.marks;
    let mut cells = SmallVec::<[Pos; 16]>::new();
    for &start in starts {
      wave_diag(&mut field.q, field.stride, start, |pos| {
        if board[pos] != 0 {
          return false;
        }
        let cell = field.points[pos];
        if cell.is_live_players_point(enemy) {
          board[pos] = 1;
          marks.push(pos);
          true
        } else {
          if cell.is_putting_allowed() && !cell.is_players_empty_base(enemy) {
            cells.push(pos);
          }
          false
        }
      });
    }
    for pos in cells {
      if !self.candidates_board[pos] && is_candidate(field, pos, enemy) {
        self.candidates_board[pos] = true;
        self.candidates.push(pos);
      }
    }
  }

  fn truncate_candidates(&mut self, marks_len: usize, candidates_len: usize) {
    for &pos in &self.candidates[candidates_len..] {
      self.candidates_board[pos] = false;
    }
    self.candidates.truncate(candidates_len);
    self.clear_marks(marks_len);
  }

  /// Adds the candidates where the `enemy` might capture now.
  fn add_candidates(&self, field: &Field, enemy: Player, captures: &mut Captures) {
    for &pos in &self.candidates {
      if !captures.contains(&pos) && field.cell(pos).is_putting_allowed() && is_candidate(field, pos, enemy) {
        captures.push(pos);
      }
    }
  }

  /// The attacker's turn after its move `last` and the defender's reply, see
  /// `defend`.
  fn attack<SS: Fn() -> bool>(
    &mut self,
    field: &mut Field,
    player: Player,
    inner: &[Pos],
    last: Pos,
    counters: &Captures,
    should_stop: &SS,
  ) -> bool {
    // The trajectories are searched only next to the part of the group the
    // chase hasn't marked yet, so that long ladders don't walk their whole wall
    // at every step. That misses a wide net whose ring closes next to the
    // marked part.
    let trajectories: SmallVec<[Trajectory<2>; 4]> =
      build_trajectories_from(field, last, inner, player, 2, &mut self.empty_board, should_stop);
    // a single point capturing `inner` is an immediate capture the defender's
    // reply left
    if trajectories.iter().any(|trajectory| trajectory.points.len() == 1) {
      return true;
    }

    let marks_len = self.marks.len();
    mark_group(field, last, player, &mut self.empty_board, &mut self.marks);

    // A point can belong to several trajectories, but its evaluation doesn't
    // depend on the trajectory, so it's evaluated once.
    let mut tried = SmallVec::<[Pos; 8]>::new();
    let mut win = false;
    'outer: for trajectory in trajectories {
      if should_stop() {
        break;
      }
      let [pos1, pos2] = *trajectory.points.as_slice() else {
        continue;
      };
      for (our_pos, other_pos) in [(pos1, pos2), (pos2, pos1)] {
        if tried.contains(&our_pos) {
          continue;
        }
        tried.push(our_pos);
        if !put_attacker_point(field, player, our_pos) {
          continue;
        }
        win = self.defend(field, player, inner, our_pos, other_pos, counters, should_stop);
        field.undo();
        if win || should_stop() {
          break 'outer;
        }
      }
    }

    self.clear_marks(marks_len);

    win
  }

  /// Whether the move `last` of the attacker `player` that was just put wins as
  /// a part of a trajectory capturing all of `inner` with the other point
  /// `other`. A line wins once all of `inner` is captured. `counters` are the
  /// known immediate captures of the defender.
  fn defend<SS: Fn() -> bool>(
    &mut self,
    field: &mut Field,
    player: Player,
    inner: &[Pos],
    last: Pos,
    other: Pos,
    counters: &Captures,
    should_stop: &SS,
  ) -> bool {
    // `last` alone can capture `inner` when the trajectory search reached it
    // only as the second point of a trajectory
    if all_captured(field, inner) {
      return true;
    }

    let enemy = player.next();

    // a new capture of the defender goes through its last move or encloses
    // the attacker's last move, and its closing cell can be next to any part
    // of the ring, so the candidates are searched next to the whole groups
    let (marks_len, candidates_len) = (self.marks.len(), self.candidates.len());
    let mut starts = SmallVec::<[Pos; 9]>::new();
    if let Some(&prev) = field.moves.get(field.moves_count().wrapping_sub(2))
      && field.cell(prev).is_live_players_point(enemy)
    {
      starts.push(prev);
    }
    for pos in field.directions_diag(last) {
      if field.cell(pos).is_live_players_point(enemy) {
        starts.push(pos);
      }
    }
    self.extend_candidates(field, enemy, &starts);
    let mut candidates = counters.clone();
    self.add_candidates(field, enemy, &mut candidates);

    // The other point of the trajectory captures `inner` with the next move.
    // The defender can stop it only by occupying it or by a capture breaking
    // its ring: any other move, including blocking another immediate capture,
    // leaves it. The defender's captures are ignored otherwise, so only the
    // ones breaking it are searched, first since they are the most likely
    // refutations.
    let mut counters = Captures::new();
    let mut replies = Captures::new();
    for pos in candidates {
      if !field.put_point(pos, enemy) {
        continue;
      }
      if field.get_delta_score(enemy) > 0 {
        counters.push(pos);
        if !captures_inner(field, player, other, inner) {
          replies.push(pos);
        }
      }
      field.undo();
    }
    if !replies.contains(&other) {
      replies.push(other);
    }

    let mut win = true;
    for pos in replies {
      if should_stop() {
        win = false;
        break;
      }
      if !field.put_point(pos, enemy) {
        continue;
      }
      win = self.attack(field, player, inner, last, &counters, should_stop);
      field.undo();
      if !win {
        break;
      }
    }

    self.truncate_candidates(marks_len, candidates_len);

    win
  }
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
  let mut search = Search::new(field.length());
  // immediate captures of the defender
  let counters = enemy_trajectories
    .iter()
    .filter_map(|trajectory| match *trajectory.points.as_slice() {
      [pos] => Some(pos),
      _ => None,
    })
    .collect();
  // a point is evaluated once per set of chased dots even if it belongs to
  // several trajectories
  let mut tried = HashSet::new();
  let mut moves = HashSet::new();

  for trajectory in trajectories {
    if should_stop() {
      break;
    }

    let [pos1, pos2] = *trajectory.points.as_slice() else {
      continue;
    };
    let inner = chased_dots(field, player, pos1, pos2);
    if inner.is_empty() {
      continue;
    }
    for (our_pos, other_pos) in [(pos1, pos2), (pos2, pos1)] {
      if !tried.insert((our_pos, inner.clone())) || !put_attacker_point(field, player, our_pos) {
        continue;
      }
      let win = search.defend(field, player, &inner, our_pos, other_pos, &counters, should_stop);
      field.undo();
      if win {
        moves.insert(our_pos);
      }
    }
  }

  moves
}
