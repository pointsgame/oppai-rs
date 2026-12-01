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
//! Any other move lets the attacker capture the best of its immediate captures.
//!
//! A ladder has to capture regardless of the defender capturing something
//! else, so the defender's captures don't count: a counter capture matters
//! only if it disturbs the attacker's captures. The search only decides
//! whether the attacker captures something, so it compares scores with the
//! current one.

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

/// The number of the opponent's points the player has captured.
fn own_captures(field: &Field, player: Player) -> i32 {
  match player {
    Player::Red => field.score_red,
    Player::Black => field.score_black,
  }
}

/// Keeps the positions where the player still captures, calling `f` with the
/// score after each capture.
fn check_captures<F: FnMut(i32)>(field: &mut Field, player: Player, captures: &mut Captures, mut f: F) {
  captures.retain(|&mut pos| {
    if !field.put_point(pos, player) {
      return false;
    }
    let result = field.get_delta_score(player) > 0;
    if result {
      f(field.score(player));
    }
    field.undo();
    result
  });
}

struct Search<'a, SS: Fn() -> bool> {
  player: Player,
  /// The attacker's score before the ladder: a line wins if it ends above it.
  current: i32,
  /// Marks groups the chase has already passed so that trajectories are
  /// searched only around the new points.
  empty_board: Vec<u32>,
  marks: Vec<Pos>,
  /// A clean board for searching captures at the root.
  captures_board: Vec<u32>,
  /// Marks the defender's points whose neighbors are in the frontier.
  defender_board: Vec<u32>,
  defender_marks: Vec<Pos>,
  /// Empty cells next to the marked defender's points: a new point of the
  /// defender can close a ring at any of them, not only next to itself.
  /// `frontier_board` is 1 for cells in the frontier and 2 for candidates.
  frontier: Vec<Pos>,
  frontier_board: Vec<u8>,
  /// Cells of the frontier that can close a ring of the defender, see
  /// `is_candidate`. Only new points of the defender change that.
  candidates: Vec<Pos>,
  should_stop: &'a SS,
}

impl<'a, SS: Fn() -> bool> Search<'a, SS> {
  fn new(field: &Field, player: Player, should_stop: &'a SS) -> Self {
    Search {
      player,
      current: field.score(player),
      empty_board: iter::repeat_n(0, field.length()).collect(),
      marks: Vec::with_capacity(field.length()),
      captures_board: iter::repeat_n(0, field.length()).collect(),
      defender_board: iter::repeat_n(0, field.length()).collect(),
      defender_marks: Vec::new(),
      frontier: Vec::new(),
      frontier_board: iter::repeat_n(0, field.length()).collect(),
      candidates: Vec::new(),
      should_stop,
    }
  }

  fn clear_marks(&mut self, len: usize) {
    for &pos in &self.marks[len..] {
      self.empty_board[pos] = 0;
    }
    self.marks.truncate(len);
  }

  fn root_trajectories(&mut self, field: &mut Field) -> SmallVec<[Trajectory<2>; 8]> {
    let mut trajectories: SmallVec<[Trajectory<2>; 8]> =
      build_trajectories(field, self.player, 2, &mut self.empty_board, self.should_stop);
    trajectories.sort_unstable_by_key(|trajectory| -trajectory.score);
    trajectories
  }

  /// Immediate captures of the defender at the root.
  fn root_counters(&mut self, field: &mut Field) -> Captures {
    build_trajectories::<1, _, SmallVec<[_; 8]>>(
      field,
      self.player.next(),
      1,
      &mut self.captures_board,
      self.should_stop,
    )
    .into_iter()
    .map(|trajectory| trajectory.points[0])
    .collect()
  }

  /// Whether putting a point of the player at the empty `pos` can capture:
  /// it has to join two separate runs of the player's points around it unless
  /// captured points inside the ring come back to life.
  fn is_candidate(field: &Field, pos: Pos, player: Player) -> bool {
    field.number_near_groups(pos, player) >= 2
      || field.captured_count(player.next()) != 0 && field.captured_ring(pos, player) != 0
  }

  /// Marks the defender's groups containing `starts` and extends the frontier
  /// with the empty cells next to them.
  fn extend_frontier(&mut self, field: &mut Field, starts: &[Pos]) {
    let enemy = self.player.next();
    let board = &mut self.defender_board;
    let marks = &mut self.defender_marks;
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
      if self.frontier_board[pos] == 0 {
        self.frontier_board[pos] = 1;
        self.frontier.push(pos);
      }
      if self.frontier_board[pos] == 1 && Search::<SS>::is_candidate(field, pos, enemy) {
        self.frontier_board[pos] = 2;
        self.candidates.push(pos);
      }
    }
  }

  fn truncate_frontier(&mut self, marks_len: usize, frontier_len: usize, candidates_len: usize) {
    for &pos in &self.candidates[candidates_len..] {
      self.frontier_board[pos] = 1;
    }
    self.candidates.truncate(candidates_len);
    for &pos in &self.frontier[frontier_len..] {
      self.frontier_board[pos] = 0;
    }
    self.frontier.truncate(frontier_len);
    for &pos in &self.defender_marks[marks_len..] {
      self.defender_board[pos] = 0;
    }
    self.defender_marks.truncate(marks_len);
  }

  /// Adds the candidates where the defender might capture now.
  fn add_candidates(&self, field: &Field, captures: &mut Captures) {
    let enemy = self.player.next();
    for &pos in &self.candidates {
      if !captures.contains(&pos)
        && field.cell(pos).is_putting_allowed()
        && Search::<SS>::is_candidate(field, pos, enemy)
      {
        captures.push(pos);
      }
    }
  }

  /// Puts the attacker's point that starts or continues a ladder, returning
  /// false if it's not worth it. A point in the defender's empty base is
  /// worth it only if it captures, otherwise it's captured itself, which
  /// `is_last_move_stupid` rules out.
  fn put_attacker_point(&self, field: &mut Field, pos: Pos) -> bool {
    if !field.put_point(pos, self.player) {
      return false;
    }
    if is_last_move_stupid(field, pos, self.player) {
      field.undo();
      return false;
    }
    true
  }

  /// Whether the attacker's move `pos` that was just put wins as a part of a
  /// trajectory with the other point `other` and the score after capturing
  /// with it. A ladder has to capture regardless of the defender capturing
  /// something else, so scores ignore the defender's captures: `ignored` is
  /// what it captured along the line, added back to the field score.
  /// `threats` and `counters` are the known immediate captures of the
  /// attacker and the defender.
  fn evaluate(
    &mut self,
    field: &mut Field,
    pos: Pos,
    other: (Pos, i32),
    threats: &Captures,
    counters: &Captures,
    ignored: i32,
  ) -> bool {
    if field.get_delta_score(self.player) > 0 {
      field.score(self.player) + ignored > self.current
    } else {
      self.defend(field, pos, other, threats, counters, ignored)
    }
  }

  /// The attacker's turn after its move `last` and the defender's reply, see
  /// `evaluate`.
  fn attack(&mut self, field: &mut Field, last: Pos, threats: &Captures, counters: &Captures, ignored: i32) -> bool {
    let player = self.player;
    let current = self.current;

    let mut win = field.score(player) + ignored > current;
    let mut threats = threats.clone();
    check_captures(field, player, &mut threats, |score| win |= score + ignored > current);
    if win || (self.should_stop)() {
      return win;
    }

    let mut trajectories: SmallVec<[Trajectory<2>; 4]> =
      build_trajectories_from(field, last, player, 2, &mut self.empty_board, self.should_stop);
    trajectories.sort_unstable_by_key(|trajectory| -trajectory.score);

    let marks_len = self.marks.len();
    mark_group(field, last, player, &mut self.empty_board, &mut self.marks);

    // A point can belong to several trajectories, but its evaluation doesn't
    // depend on the trajectory, so it's evaluated once.
    let mut tried = SmallVec::<[Pos; 8]>::new();
    'outer: for trajectory in trajectories {
      if (self.should_stop)() {
        break;
      }
      match *trajectory.points.as_slice() {
        [pos] => {
          if self.put_attacker_point(field, pos) {
            win = field.score(player) + ignored > current;
            field.undo();
            if win {
              break;
            }
          }
        }
        [pos1, pos2] => {
          for (our_pos, other_pos) in [(pos1, pos2), (pos2, pos1)] {
            if tried.contains(&our_pos) {
              continue;
            }
            tried.push(our_pos);
            if !self.put_attacker_point(field, our_pos) {
              continue;
            }
            win = self.evaluate(
              field,
              our_pos,
              (other_pos, trajectory.score),
              &threats,
              counters,
              ignored,
            );
            field.undo();
            if win || (self.should_stop)() {
              break 'outer;
            }
          }
        }
        _ => unreachable!("Trajectory with {} points", trajectory.points.len()),
      }
    }

    self.clear_marks(marks_len);

    win
  }

  /// The defender's turn after the attacker's move `last`, see `evaluate`.
  fn defend(
    &mut self,
    field: &mut Field,
    last: Pos,
    (other, other_score): (Pos, i32),
    threats: &Captures,
    counters: &Captures,
    ignored: i32,
  ) -> bool {
    let player = self.player;
    let enemy = player.next();

    // The attacker's immediate captures: the known ones and the new ones whose
    // rings go through its last move. The other point of the trajectory
    // captures with the trajectory score, so it's not put again, which is
    // costly with a long chased chain. The new ones are searched only next to
    // the part of the group the chase hasn't marked yet, so that long ladders
    // don't walk their whole wall at every step. That misses a wide net whose
    // ring closes next to the marked part, see `ladders_wide_net` in the tests.
    let mut threats = threats.clone();
    threats.retain(|&mut pos| pos != other);
    let mut best_threat = other_score;
    check_captures(field, player, &mut threats, |score| {
      best_threat = best_threat.max(score)
    });
    threats.push(other);
    self.empty_board[other] += 1;
    let new_threats: SmallVec<[Trajectory<1>; 4]> =
      build_trajectories_from(field, last, player, 1, &mut self.empty_board, self.should_stop);
    self.empty_board[other] -= 1;
    for trajectory in new_threats {
      let pos = trajectory.points[0];
      if !threats.contains(&pos) {
        threats.push(pos);
        best_threat = best_threat.max(trajectory.score);
      }
    }

    // the line loses if no threat captures anything, otherwise any move other
    // than blocking a threat or capturing lets the attacker win
    if best_threat + ignored <= self.current {
      return false;
    }
    if (self.should_stop)() {
      return true;
    }

    // a new capture of the defender goes through its last move or encloses
    // the attacker's last move, and its closing cell can be next to any part
    // of the ring, so the whole groups are added to the frontier
    let (marks_len, frontier_len, candidates_len) =
      (self.defender_marks.len(), self.frontier.len(), self.candidates.len());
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
    self.extend_frontier(field, &starts);
    let mut candidates = counters.clone();
    self.add_candidates(field, &mut candidates);

    // A counter capture matters only if it disturbs the attacker's captures:
    // if the attacker can still capture something, it wins, since the
    // defender's captures are ignored. Only the disturbing counter captures
    // are searched.
    let mut counters = Captures::new();
    let mut disturbing = Captures::new();
    for pos in candidates {
      let before = own_captures(field, enemy);
      if !field.put_point(pos, enemy) {
        continue;
      }
      if field.get_delta_score(enemy) > 0 {
        counters.push(pos);
        let gain = own_captures(field, enemy) - before;
        let undisturbed = threats.iter().any(|&threat| {
          field.put_point(threat, player) && {
            let result = field.get_delta_score(player) > 0 && field.score(player) + ignored + gain > self.current;
            field.undo();
            result
          }
        });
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
      if (self.should_stop)() {
        break;
      }
      let before = own_captures(field, enemy);
      if !field.put_point(pos, enemy) {
        continue;
      }
      let gain = own_captures(field, enemy) - before;
      win = self.attack(field, last, &threats, &counters, ignored + gain);
      field.undo();
      if !win {
        break;
      }
    }

    self.truncate_frontier(marks_len, frontier_len, candidates_len);

    win
  }
}

pub fn ladder_moves<SS: Fn() -> bool>(field: &mut Field, player: Player, should_stop: &SS) -> HashSet<Pos> {
  let mut search = Search::new(field, player, should_stop);
  let trajectories = search.root_trajectories(field);
  let counters = search.root_counters(field);
  // a point is evaluated once even if it belongs to several trajectories
  let mut tried = HashSet::new();

  let mut moves = HashSet::new();

  for trajectory in trajectories {
    if should_stop() {
      break;
    }

    match *trajectory.points.as_slice() {
      [pos] => {
        moves.insert(pos);
      }
      [pos1, pos2] => {
        for (our_pos, other_pos) in [(pos1, pos2), (pos2, pos1)] {
          if moves.contains(&our_pos) || !tried.insert(our_pos) || !search.put_attacker_point(field, our_pos) {
            continue;
          }
          let win = search.evaluate(
            field,
            our_pos,
            (other_pos, trajectory.score),
            &Captures::new(),
            &counters,
            0,
          );
          field.undo();
          if win && !should_stop() {
            moves.insert(our_pos);
          }
        }
      }
      _ => unreachable!("Trajectory with {} points", trajectory.points.len()),
    }
  }

  moves
}
