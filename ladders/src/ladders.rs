//! Ladders solver.
//!
//! A ladder is a sequence of moves where every move of the attacker threatens
//! an immediate capture: the attacker puts one point of a two-point capturing
//! trajectory, so the other point captures with the next move. The attacker is
//! restricted to trajectories continuing from its last move, so the solver can
//! miss some ladders, but the defender is not restricted. A pending capture
//! can be prevented either by occupying the cell that closes the ring or by
//! capturing a point of the ring, so the defender tries blocking every
//! immediate capture of the attacker and every move that captures something.
//! Any other move lets the attacker capture `inner` with one of its immediate
//! captures.
//!
//! A ladder chases the dots of the defender, `inner`, that the trajectory it
//! starts with captures only with both of its dots, and wins only by
//! capturing all of them. Every trajectory and threat of the attacker has to
//! capture them all, so the chase can't drift to capturing something else,
//! nor to a smaller ring cutting a diagonal link between them off. Other
//! captures don't count for either side: a counter capture of the defender
//! matters only if it disturbs the attacker's captures of `inner`.

use oppai_common::common::is_last_move_stupid;
use oppai_common::trajectory::{Trajectory, build_trajectories, build_trajectories_from};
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

/// Keeps the positions where the player still captures all of `inner`,
/// returning whether any is left.
fn check_captures(field: &mut Field, player: Player, captures: &mut Captures, inner: &[Pos]) -> bool {
  captures.retain(|&mut pos| captures_inner(field, player, pos, inner));
  !captures.is_empty()
}

/// The dots of the defender a ladder starting with the trajectory `pos1`,
/// `pos2` of the attacker `player` chases: the ones it captures only with both
/// of its dots, sorted so that trajectories capturing the same dots compare
/// equal. `pos1` captures nothing alone, see `build_trajectories`, but `pos2`
/// can, so `pos2` is put first and the dots `pos1` captures after it are the
/// ones that need both. Unless `pos2` is in the defender's empty base, where
/// it would be captured itself if it captures nothing alone, so then they are
/// put in the trajectory's order.
fn chased_dots(field: &mut Field, player: Player, pos1: Pos, pos2: Pos) -> Chased {
  let enemy = player.next();
  let (first, last) = if field.cell(pos2).is_players_empty_base(enemy) {
    (pos1, pos2)
  } else {
    (pos2, pos1)
  };
  field.put_point(first, player);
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

  /// Whether the move `pos` of the attacker `player` that was just put wins as
  /// a part of a trajectory capturing all of `inner` with the other point
  /// `other`. A line wins once all of `inner` is captured. `threats` and
  /// `counters` are the known immediate captures of the attacker and the
  /// defender.
  fn evaluate<SS: Fn() -> bool>(
    &mut self,
    field: &mut Field,
    player: Player,
    inner: &[Pos],
    pos: Pos,
    other: Pos,
    threats: &Captures,
    counters: &Captures,
    should_stop: &SS,
  ) -> bool {
    if all_captured(field, inner) {
      true
    } else {
      self.defend(field, player, inner, pos, other, threats, counters, should_stop)
    }
  }

  /// The attacker's turn after its move `last` and the defender's reply, see
  /// `evaluate`.
  fn attack<SS: Fn() -> bool>(
    &mut self,
    field: &mut Field,
    player: Player,
    inner: &[Pos],
    last: Pos,
    threats: &Captures,
    counters: &Captures,
    should_stop: &SS,
  ) -> bool {
    let mut threats = threats.clone();
    let mut win = check_captures(field, player, &mut threats, inner);
    if win || should_stop() {
      return win;
    }

    let trajectories: SmallVec<[Trajectory<2>; 4]> =
      build_trajectories_from(field, last, inner, player, 2, &mut self.empty_board, should_stop);

    let marks_len = self.marks.len();
    mark_group(field, last, player, &mut self.empty_board, &mut self.marks);

    // A point can belong to several trajectories, but its evaluation doesn't
    // depend on the trajectory, so it's evaluated once. A single point
    // capturing `inner` is already among the threats: the defender's reply
    // can't create one.
    let mut tried = SmallVec::<[Pos; 8]>::new();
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
        win = self.evaluate(
          field,
          player,
          inner,
          our_pos,
          other_pos,
          &threats,
          counters,
          should_stop,
        );
        field.undo();
        if win || should_stop() {
          break 'outer;
        }
      }
    }

    self.clear_marks(marks_len);

    win
  }

  /// The defender's turn after the attacker's move `last`, see `evaluate`.
  fn defend<SS: Fn() -> bool>(
    &mut self,
    field: &mut Field,
    player: Player,
    inner: &[Pos],
    last: Pos,
    other: Pos,
    threats: &Captures,
    counters: &Captures,
    should_stop: &SS,
  ) -> bool {
    let enemy = player.next();

    // The attacker's immediate captures of `inner`: the known ones and the new
    // ones next to its last move. The other point of the trajectory captures
    // it by construction, so it's not put again, which is costly with a long
    // chased chain. The new ones are searched only next to the part of the
    // group the chase hasn't marked yet, so that long ladders don't walk their
    // whole wall at every step. That misses a wide net whose ring closes next
    // to the marked part.
    let mut threats = threats.clone();
    threats.retain(|&mut pos| pos != other);
    check_captures(field, player, &mut threats, inner);
    threats.push(other);
    self.empty_board[other] += 1;
    let new_threats: SmallVec<[Trajectory<1>; 4]> =
      build_trajectories_from(field, last, inner, player, 1, &mut self.empty_board, should_stop);
    self.empty_board[other] -= 1;
    for trajectory in new_threats {
      let pos = trajectory.points[0];
      if !threats.contains(&pos) {
        threats.push(pos);
      }
    }

    // `inner` is threatened at least by the other point, so any move other
    // than blocking a threat or capturing lets the attacker win
    if should_stop() {
      return true;
    }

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

    // A counter capture matters only if it disturbs the attacker's captures:
    // if the attacker can still capture all of `inner`, it wins, since the
    // defender's captures are ignored. Only the disturbing counter captures
    // are searched.
    let mut counters = Captures::new();
    let mut disturbing = Captures::new();
    for pos in candidates {
      if !field.put_point(pos, enemy) {
        continue;
      }
      if field.get_delta_score(enemy) > 0 {
        counters.push(pos);
        let undisturbed = threats
          .iter()
          .any(|&threat| captures_inner(field, player, threat, inner));
        if !undisturbed {
          disturbing.push(pos);
        }
      }
      field.undo();
    }

    // the disturbing counter captures first since they are the most likely
    // refutations, then blocking the threats
    for &pos in &threats {
      if !disturbing.contains(&pos) {
        disturbing.push(pos);
      }
    }
    let mut win = true;
    for pos in disturbing {
      if should_stop() {
        break;
      }
      if !field.put_point(pos, enemy) {
        continue;
      }
      win = self.attack(field, player, inner, last, &threats, &counters, should_stop);
      field.undo();
      if !win {
        break;
      }
    }

    self.truncate_candidates(marks_len, candidates_len);

    win
  }
}

pub fn ladder_moves<SS: Fn() -> bool>(field: &mut Field, player: Player, should_stop: &SS) -> HashSet<Pos> {
  let mut search = Search::new(field.length());
  let trajectories: SmallVec<[Trajectory<2>; 8]> =
    build_trajectories(field, player, 2, &mut search.empty_board, should_stop);
  // immediate captures of the defender
  let counters =
    build_trajectories::<1, _, SmallVec<[_; 8]>>(field, player.next(), 1, &mut search.empty_board, should_stop)
      .into_iter()
      .map(|trajectory| trajectory.points[0])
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
      if moves.contains(&our_pos)
        || !tried.insert((our_pos, inner.clone()))
        || !put_attacker_point(field, player, our_pos)
      {
        continue;
      }
      let win = search.evaluate(
        field,
        player,
        &inner,
        our_pos,
        other_pos,
        &Captures::new(),
        &counters,
        should_stop,
      );
      field.undo();
      if win && !should_stop() {
        moves.insert(our_pos);
      }
    }
  }

  moves
}
