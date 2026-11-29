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
//! only if it disturbs the attacker's captures. The returned scores are the
//! current score plus what the ladder captures.
//!
//! [`ladder_starts`] asks a narrower question: whether the attacker captures
//! the very dots its first threat encloses. That's a search of a yes or no
//! answer in which only the threats to capture these dots count, and the
//! chase goes on only around the defender's escapes, so it's much cheaper.
//! The defender's moves are restricted there in the same way as above, so it
//! never accepts a ladder the defender can escape.

use oppai_common::common::is_last_move_stupid;
use oppai_common::trajectory::{Trajectory, build_trajectories, build_trajectories_from};
use oppai_field::field::{Field, NonZeroPos, Pos, wave_diag};
use oppai_field::player::Player;
use smallvec::{SmallVec, smallvec};
use std::iter;

/// The score reached by a line together with the number of the attacker's
/// moves before the capture. The search compares only scores, the depth is
/// kept for reporting: the attacker keeps the first line found with the best
/// score, the defender prefers longer lines among equal scores.
#[derive(Clone, Copy, Debug)]
struct Outcome {
  score: i32,
  depth: u32,
}

impl Outcome {
  fn new(score: i32, depth: u32) -> Self {
    Outcome { score, depth }
  }

  fn max(self, other: Outcome) -> Outcome {
    if other.score > self.score { other } else { self }
  }

  fn min(self, other: Outcome) -> Outcome {
    if other.score < self.score || other.score == self.score && other.depth > self.depth {
      other
    } else {
      self
    }
  }
}

/// Positions where a player captures with the next move. They are checked
/// again before use since later moves can spoil them.
type Captures = SmallVec<[Pos; 8]>;

fn mark_group(field: &mut Field, start_pos: Pos, player: Player, board: &mut [u32], marks: &mut Vec<Pos>) {
  wave_diag(&mut field.q, field.stride, start_pos, |pos| {
    if board[pos] != 0 {
      return false;
    }
    let cell = field.points[pos];
    if cell.is_players_point(player) {
      board[pos] = 1;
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

/// Whether putting a point of the player at the empty `pos` can capture:
/// it has to join two separate runs of the player's points around it unless
/// captured points inside the ring come back to life.
fn is_candidate(field: &Field, pos: Pos, player: Player) -> bool {
  field.number_near_groups(pos, player) >= 2
    || field.captured_count(player.next()) != 0 && field.captured_ring(pos, player) != 0
}

/// Puts the attacker's point that starts or continues a ladder, returning
/// false if it's not worth it. A point in the defender's empty base is worth
/// it only if it captures, otherwise it's captured itself, which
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

const DEFENDER: u8 = 1;
const CANDIDATE: u8 = 2;

/// The cells where the defender can have a new capture. Its frontier is the
/// empty cells next to the marked groups of the defender: a new point of the
/// defender can close a ring at any of them, not only next to itself. Only
/// the frontier's candidates are kept, see `is_candidate`.
struct Frontier {
  /// Bit flags: `DEFENDER` for `marks` and `CANDIDATE` for `candidates`. A
  /// candidate can get a point of the defender later, so the flags can be set
  /// together.
  board: Vec<u8>,
  /// The marked points of the defender.
  marks: Vec<Pos>,
  /// The cells of the frontier that can close a ring of the defender. Only
  /// new points of the defender make new candidates.
  candidates: Vec<Pos>,
}

impl Frontier {
  fn new(field: &Field) -> Self {
    Frontier {
      board: iter::repeat_n(0, field.length()).collect(),
      marks: Vec::new(),
      candidates: Vec::new(),
    }
  }

  /// The state to `truncate` back to.
  fn checkpoint(&self) -> (usize, usize) {
    (self.marks.len(), self.candidates.len())
  }

  /// Marks the groups of the defender `enemy` containing `starts` and adds the
  /// candidates among the empty cells next to them.
  fn extend(&mut self, field: &mut Field, enemy: Player, starts: &[Pos]) {
    let board = &mut self.board;
    let marks = &mut self.marks;
    let mut cells = SmallVec::<[Pos; 16]>::new();
    for &start in starts {
      wave_diag(&mut field.q, field.stride, start, |pos| {
        if board[pos] & DEFENDER != 0 {
          return false;
        }
        let cell = field.points[pos];
        if cell.is_live_players_point(enemy) {
          board[pos] |= DEFENDER;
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
      if self.board[pos] & CANDIDATE == 0 && is_candidate(field, pos, enemy) {
        self.board[pos] |= CANDIDATE;
        self.candidates.push(pos);
      }
    }
  }

  fn truncate(&mut self, (marks_len, candidates_len): (usize, usize)) {
    for &pos in &self.candidates[candidates_len..] {
      self.board[pos] &= !CANDIDATE;
    }
    self.candidates.truncate(candidates_len);
    for &pos in &self.marks[marks_len..] {
      self.board[pos] &= !DEFENDER;
    }
    self.marks.truncate(marks_len);
  }

  /// Adds the candidates where the defender `enemy` might capture now.
  fn add_candidates(&self, field: &Field, enemy: Player, captures: &mut Captures) {
    for &pos in &self.candidates {
      if !captures.contains(&pos) && field.cell(pos).is_putting_allowed() && is_candidate(field, pos, enemy) {
        captures.push(pos);
      }
    }
  }
}

struct Search<'a, SS: Fn() -> bool> {
  player: Player,
  /// Marks the attacker's groups the chase has already passed so that
  /// trajectories are searched only around the new points. It's also the
  /// scratch board of the trajectory search, which skips any nonzero cell, so
  /// a cell is blocked there by incrementing it.
  attacker_board: Vec<u32>,
  /// The points marked in `attacker_board`, to unmark them on undo.
  attacker_marks: Vec<Pos>,
  frontier: Frontier,
  should_stop: &'a SS,
}

impl<'a, SS: Fn() -> bool> Search<'a, SS> {
  fn new(field: &Field, player: Player, should_stop: &'a SS) -> Self {
    Search {
      player,
      attacker_board: iter::repeat_n(0, field.length()).collect(),
      attacker_marks: Vec::new(),
      frontier: Frontier::new(field),
      should_stop,
    }
  }

  fn clear_attacker_marks(&mut self, len: usize) {
    for &pos in &self.attacker_marks[len..] {
      self.attacker_board[pos] = 0;
    }
    self.attacker_marks.truncate(len);
  }

  fn root_trajectories(&mut self, field: &mut Field) -> SmallVec<[Trajectory<2>; 8]> {
    let mut trajectories: SmallVec<[Trajectory<2>; 8]> =
      build_trajectories(field, self.player, 2, &mut self.attacker_board, self.should_stop);
    trajectories.sort_unstable_by_key(|trajectory| -trajectory.score);
    trajectories
  }

  /// Immediate captures of the defender at the root. Nothing is marked at
  /// the root, so the trajectories are searched on a clean `attacker_board`.
  fn root_counters(&mut self, field: &mut Field) -> Captures {
    build_trajectories::<1, _, SmallVec<[_; 8]>>(
      field,
      self.player.next(),
      1,
      &mut self.attacker_board,
      self.should_stop,
    )
    .into_iter()
    .map(|trajectory| trajectory.points[0])
    .collect()
  }

  /// Evaluates the attacker's move `pos` that was just put at `depth` as a
  /// part of a trajectory with the other point `other` and the score after
  /// capturing with it. A ladder has to capture regardless of the defender
  /// capturing something else, so scores ignore the defender's captures:
  /// `ignored` is what it captured along the line, added back to the field
  /// score. `cap` is the minimum of the best immediate captures of the
  /// attacker at the defender's turns along the line: the score never exceeds
  /// it since the defender could concede any of them. `threats` and
  /// `counters` are the known immediate captures of the attacker and the
  /// defender. Alpha-beta on scores: the result is exact if it's strictly
  /// between `alpha` and `beta`.
  fn evaluate(
    &mut self,
    field: &mut Field,
    pos: Pos,
    other: (Pos, i32),
    threats: &Captures,
    counters: &Captures,
    cap: i32,
    ignored: i32,
    depth: u32,
    alpha: i32,
    beta: i32,
  ) -> Outcome {
    if field.get_delta_score(self.player) > 0 {
      Outcome::new((field.score(self.player) + ignored).min(cap), depth)
    } else {
      self.defend(field, pos, other, threats, counters, cap, ignored, depth, alpha, beta)
    }
  }

  /// The attacker's turn after its move `last` at `depth - 1` and the
  /// defender's reply, see `evaluate` for the rest.
  fn attack(
    &mut self,
    field: &mut Field,
    last: Pos,
    threats: &Captures,
    counters: &Captures,
    cap: i32,
    ignored: i32,
    depth: u32,
    alpha: i32,
    beta: i32,
  ) -> Outcome {
    let player = self.player;

    let mut best = Outcome::new((field.score(player) + ignored).min(cap), depth);
    let mut threats = threats.clone();
    check_captures(field, player, &mut threats, |score| {
      best = best.max(Outcome::new((score + ignored).min(cap), depth));
    });
    if best.score >= beta || (self.should_stop)() {
      return best;
    }

    let mut trajectories: SmallVec<[Trajectory<2>; 4]> =
      build_trajectories_from(field, last, player, 2, &mut self.attacker_board, self.should_stop);
    trajectories.sort_unstable_by_key(|trajectory| -trajectory.score);

    let attacker_marks_len = self.attacker_marks.len();
    mark_group(field, last, player, &mut self.attacker_board, &mut self.attacker_marks);

    // A point can belong to several trajectories, but its evaluation doesn't
    // depend on the trajectory, so it's evaluated once.
    let mut tried = SmallVec::<[Pos; 8]>::new();
    // The value of a line never exceeds the cap. A trajectory score doesn't
    // limit it since the move can create other threats as well.
    'outer: for trajectory in trajectories {
      if cap <= best.score.max(alpha) || (self.should_stop)() {
        break;
      }
      match *trajectory.points.as_slice() {
        [pos] => {
          if put_attacker_point(field, player, pos) {
            best = best.max(Outcome::new((field.score(player) + ignored).min(cap), depth));
            field.undo();
          }
        }
        [pos1, pos2] => {
          for (our_pos, other_pos) in [(pos1, pos2), (pos2, pos1)] {
            if tried.contains(&our_pos) {
              continue;
            }
            tried.push(our_pos);
            if !put_attacker_point(field, player, our_pos) {
              continue;
            }
            let outcome = self.evaluate(
              field,
              our_pos,
              (other_pos, trajectory.score),
              &threats,
              counters,
              cap,
              ignored,
              depth,
              best.score.max(alpha),
              beta,
            );
            field.undo();
            best = best.max(outcome);
            if best.score >= beta || (self.should_stop)() {
              break 'outer;
            }
          }
        }
        _ => unreachable!("Trajectory with {} points", trajectory.points.len()),
      }
    }

    self.clear_attacker_marks(attacker_marks_len);

    best
  }

  /// The defender's turn after the attacker's move `last` at `depth`, see
  /// `evaluate`.
  fn defend(
    &mut self,
    field: &mut Field,
    last: Pos,
    (other, other_score): (Pos, i32),
    threats: &Captures,
    counters: &Captures,
    cap: i32,
    ignored: i32,
    depth: u32,
    alpha: i32,
    beta: i32,
  ) -> Outcome {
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
    self.attacker_board[other] += 1;
    let new_threats: SmallVec<[Trajectory<1>; 4]> =
      build_trajectories_from(field, last, player, 1, &mut self.attacker_board, self.should_stop);
    self.attacker_board[other] -= 1;
    for trajectory in new_threats {
      let pos = trajectory.points[0];
      if !threats.contains(&pos) {
        threats.push(pos);
        best_threat = best_threat.max(trajectory.score);
      }
    }
    let cap = cap.min(best_threat + ignored);

    // any move other than blocking a threat or capturing lets the attacker
    // capture the best of them
    let mut worst = Outcome::new(cap, depth + 1);
    if worst.score <= alpha || (self.should_stop)() {
      return worst;
    }

    // a new capture of the defender goes through its last move or encloses
    // the attacker's last move, and its closing cell can be next to any part
    // of the ring, so the whole groups are added to the frontier
    let frontier_checkpoint = self.frontier.checkpoint();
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
    self.frontier.extend(field, enemy, &starts);
    let mut candidates = counters.clone();
    self.frontier.add_candidates(field, enemy, &mut candidates);

    // A counter capture matters only if it disturbs the attacker's captures:
    // if the attacker can still capture as much as the cap, nothing can be
    // better for it, since the defender's captures are ignored. Only the
    // disturbing counter captures are searched.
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
            let result = field.get_delta_score(player) > 0 && field.score(player) + ignored + gain >= cap;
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
    if !(self.should_stop)() {
      for pos in disturbing {
        let before = own_captures(field, enemy);
        if !field.put_point(pos, enemy) {
          continue;
        }
        let gain = own_captures(field, enemy) - before;
        let outcome = self.attack(
          field,
          last,
          &threats,
          &counters,
          cap,
          ignored + gain,
          depth + 1,
          alpha,
          worst.score.min(beta),
        );
        field.undo();
        worst = worst.min(outcome);
        if worst.score <= alpha || (self.should_stop)() {
          break;
        }
      }
    }

    self.frontier.truncate(frontier_checkpoint);

    worst
  }
}

pub fn ladders<SS: Fn() -> bool>(
  field: &mut Field,
  player: Player,
  should_stop: &SS,
) -> (Option<NonZeroPos>, i32, u32) {
  let mut search = Search::new(field, player, should_stop);
  let trajectories = search.root_trajectories(field);
  let counters = search.root_counters(field);
  // a point is evaluated once even if it belongs to several trajectories
  let mut tried = SmallVec::<[Pos; 16]>::new();

  info!("Solving ladders for {} trajectories.", trajectories.len());

  let mut best = Outcome::new(field.score(player), 0);
  let mut best_move = None;

  for trajectory in trajectories {
    if should_stop() {
      break;
    }

    match *trajectory.points.as_slice() {
      [pos] => {
        if trajectory.score > best.score {
          best = Outcome::new(trajectory.score, 0);
          best_move = NonZeroPos::new(pos);
        }
      }
      [pos1, pos2] => {
        for (our_pos, other_pos) in [(pos1, pos2), (pos2, pos1)] {
          if tried.contains(&our_pos) {
            continue;
          }
          tried.push(our_pos);
          if !put_attacker_point(field, player, our_pos) {
            continue;
          }
          let outcome = search.evaluate(
            field,
            our_pos,
            (other_pos, trajectory.score),
            &Captures::new(),
            &counters,
            i32::MAX,
            0,
            0,
            best.score,
            i32::MAX,
          );
          field.undo();
          if outcome.score > best.score && !should_stop() {
            best = outcome;
            best_move = NonZeroPos::new(our_pos);
          }
        }
      }
      _ => unreachable!("Trajectory with {} points", trajectory.points.len()),
    }
  }

  (best_move, best.score, best.depth)
}

/// The dots a ladder has to capture: the defender's dots the starting pair
/// encloses.
type Target = SmallVec<[Pos; 16]>;

/// Fills `target` with the defender's dots that putting the dots of `player`
/// at `pos1` and `pos2` captures.
fn find_target(field: &mut Field, player: Player, pos1: Pos, pos2: Pos, target: &mut Target) {
  let enemy = player.next();
  target.clear();
  let mut put = 0;
  for pos in [pos1, pos2] {
    if !field.put_point(pos, player) {
      break;
    }
    put += 1;
    for (changed, old) in field.last_cell_changes() {
      if old.is_live_players_point(enemy) && field.cell(changed).is_captured() && !target.contains(&changed) {
        target.push(changed);
      }
    }
  }
  for _ in 0..put {
    field.undo();
  }
}

/// The search of a ladder against a fixed target: whether the attacker can
/// force the capture of all of it. Unlike [`Search::evaluate`] it ignores
/// everything else either side captures, so it answers yes or no, and only
/// the threats to capture the target count.
struct TargetSearch<'a, SS: Fn() -> bool> {
  player: Player,
  frontier: Frontier,
  target: Target,
  /// The number of moves of the line the frontier has been extended with.
  extended: usize,
  should_stop: &'a SS,
}

impl<SS: Fn() -> bool> TargetSearch<'_, SS> {
  /// Whether all of the target is captured.
  fn captured(&self, field: &Field) -> bool {
    self.target.iter().all(|&pos| field.cell(pos).is_captured())
  }

  /// Whether a dot of the attacker at `pos` captures all of the target.
  fn is_threat(&self, field: &mut Field, pos: Pos) -> bool {
    // a dot closes a ring only joining two runs of the player's dots
    if !is_candidate(field, pos, self.player) || !field.put_point(pos, self.player) {
      return false;
    }
    let result = self.captured(field);
    field.undo();
    result
  }

  /// The defender's turn after a move of the attacker that threatens to
  /// capture the target at every cell of `threats`. `counters` are the known
  /// immediate captures of the defender. Whether the defender can't save the
  /// target.
  ///
  /// A pending capture is prevented only by occupying the cell that closes
  /// the ring or by a capture that breaks it, so the defender tries every
  /// threat and every capture after which no threat captures the target. Any
  /// other move leaves the threats as they are.
  fn defend(&mut self, field: &mut Field, threats: &Captures, counters: &Captures) -> bool {
    let enemy = self.player.next();

    // The blocks first: most lines end with one the attacker can't answer,
    // which makes looking for the defender's captures unnecessary.
    if threats.iter().any(|&pos| self.escapes(field, pos, threats, counters)) {
      return false;
    }

    // Then the defender's captures that leave no threat.
    let (frontier_checkpoint, extended) = (self.frontier.checkpoint(), self.extended);
    self.extend_frontier(field);
    let mut candidates = counters.clone();
    self.frontier.add_candidates(field, enemy, &mut candidates);
    let mut found = Captures::new();
    let mut escapes = Captures::new();
    for pos in candidates {
      if !field.put_point(pos, enemy) {
        continue;
      }
      // a block that captures was tried already, but stays a known capture
      if field.get_delta_score(enemy) > 0 {
        found.push(pos);
        if !threats.contains(&pos) && !threats.iter().any(|&threat| self.is_threat(field, threat)) {
          escapes.push(pos);
        }
      }
      field.undo();
    }
    let result = !escapes.into_iter().any(|pos| self.escapes(field, pos, threats, &found));

    self.frontier.truncate(frontier_checkpoint);
    self.extended = extended;

    result
  }

  /// Extends the frontier with the moves of the line not yet in it, so that
  /// it holds the cells where the defender can have a new capture, see
  /// [`Search::defend`]: a new capture goes through a move of the defender or
  /// encloses a move of the attacker, and its closing cell can be next to any
  /// part of the ring, so the defender's groups containing its moves and the
  /// ones next to the attacker's moves are added. Done only when the
  /// defender's captures are needed, which most lines never reach.
  fn extend_frontier(&mut self, field: &mut Field) {
    let player = self.player;
    let enemy = player.next();
    let mut starts = SmallVec::<[Pos; 16]>::new();
    for &pos in &field.moves[self.extended..] {
      let cell = field.cell(pos);
      if cell.is_live_players_point(enemy) {
        starts.push(pos);
      } else if cell.is_players_point(player) {
        for near in field.directions_diag(pos) {
          if field.cell(near).is_live_players_point(enemy) {
            starts.push(near);
          }
        }
      }
    }
    self.extended = field.moves_count();
    self.frontier.extend(field, enemy, &starts);
  }

  /// Whether the defender's move `pos` saves the target: it leaves no threat
  /// of `threats` and the attacker can't renew them.
  fn escapes(&mut self, field: &mut Field, pos: Pos, threats: &Captures, counters: &Captures) -> bool {
    if !field.put_point(pos, self.player.next()) {
      return false;
    }
    let saved =
      !threats.iter().any(|&threat| self.is_threat(field, threat)) && !self.attack(field, pos, threats, counters);
    field.undo();
    saved
  }

  /// The attacker's turn after the defender's reply `reply`, which left no
  /// threat of `threats` capturing the target. Whether the attacker can still
  /// force the capture: by capturing at once or by a move that threatens to.
  ///
  /// The chase goes on around the escape: the defender's new dot is enclosed
  /// only if every empty orthogonal neighbor of it is filled, so the threats
  /// are those cells, and the attacker's moves are the empty cells next to
  /// the escape. Wider nets around it aren't searched, and neither is a chase
  /// after a capture of the defender: the solver can miss such ladders, but
  /// never accepts a wrong one since the defender's moves are not restricted.
  fn attack(&mut self, field: &mut Field, reply: Pos, threats: &Captures, counters: &Captures) -> bool {
    if field.get_delta_score(self.player.next()) != 0 {
      return false;
    }
    let mut gaps = SmallVec::<[Pos; 4]>::new();
    for pos in field.directions(reply) {
      if field.cell(pos).is_putting_allowed() {
        if self.is_threat(field, pos) {
          return true;
        }
        gaps.push(pos);
      }
    }
    // a single gap that doesn't capture leaves nothing to threaten
    if gaps.len() < 2 {
      return false;
    }
    let mut moves = gaps.clone();
    for pos in field.directions_diag(reply) {
      if !moves.contains(&pos) && field.cell(pos).is_putting_allowed() {
        moves.push(pos);
      }
    }
    for our_pos in moves {
      if (self.should_stop)() {
        return false;
      }
      if !put_attacker_point(field, self.player, our_pos) {
        continue;
      }
      if self.captured(field) {
        field.undo();
        return true;
      }
      // the gaps, and the threats the defender blocked or broke, which can
      // come back
      let mut new_threats = Captures::new();
      for &pos in gaps.iter().chain(threats.iter()) {
        if pos != our_pos && !new_threats.contains(&pos) && self.is_threat(field, pos) {
          new_threats.push(pos);
        }
      }
      let forced = !new_threats.is_empty() && self.defend(field, &new_threats, counters);
      field.undo();
      if forced {
        return true;
      }
    }
    false
  }
}

/// The moves of `player` that start a ladder: the points of its trajectories
/// of two points after which it captures the dots the trajectory encloses
/// whatever the defender does. Only these dots count: a chase that captures
/// something else, or a part of them, isn't a ladder of them, so a fork, a
/// move threatening two groups at once, isn't one either. A move that
/// captures at once, the point of a trajectory of one point, is not a start.
///
/// `trajectories` are the trajectories of `player` of one and two points and
/// `counters` the defender's immediate captures, the points of its
/// trajectories of one point, both as [`build_trajectories`] builds them, so
/// that a caller that has them already doesn't build them again.
pub fn ladder_starts<SS: Fn() -> bool>(
  field: &mut Field,
  player: Player,
  trajectories: &[Trajectory<2>],
  counters: &[Pos],
  should_stop: &SS,
) -> Vec<Pos> {
  let mut target_search = TargetSearch {
    player,
    frontier: Frontier::new(field),
    target: Target::new(),
    // the last move before the ladder can give the defender captures too
    extended: field.moves_count().saturating_sub(1),
    should_stop,
  };
  let counters: Captures = counters.iter().copied().collect();
  let captures: SmallVec<[Pos; 8]> = trajectories
    .iter()
    .filter(|trajectory| trajectory.points.len() == 1)
    .map(|trajectory| trajectory.points[0])
    .collect();
  let mut starts = Vec::new();
  let is_known = |starts: &[Pos], pos: Pos| captures.contains(&pos) || starts.contains(&pos);

  for trajectory in trajectories {
    if should_stop() {
      break;
    }
    let [pos1, pos2] = *trajectory.points.as_slice() else {
      continue;
    };
    if is_known(&starts, pos1) && is_known(&starts, pos2) {
      continue;
    }
    find_target(field, player, pos1, pos2, &mut target_search.target);
    if target_search.target.is_empty() {
      continue;
    }
    for (our_pos, other_pos) in [(pos1, pos2), (pos2, pos1)] {
      if is_known(&starts, our_pos) || !put_attacker_point(field, player, our_pos) {
        continue;
      }
      let forced = !target_search.captured(field)
        && target_search.is_threat(field, other_pos)
        && target_search.defend(field, &smallvec![other_pos], &counters);
      field.undo();
      if forced && !should_stop() {
        starts.push(our_pos);
      }
    }
  }

  starts
}
