use crate::wave_pruning::WavePruning;
use oppai_common::common;
use oppai_field::field::{Field, Hash, Pos};
use oppai_field::player::Player;
use rand::distr::{Distribution, StandardUniform};
use rand::seq::SliceRandom;
use rand::{Rng, RngExt, SeedableRng};
use std::{
  iter,
  sync::{
    OnceLock,
    atomic::{AtomicI32, AtomicU32, Ordering},
  },
};
use strum::{EnumString, VariantNames};

/// Value stored in `visits`/`wins` to mark a node as decided (lost or won).
/// Sits below `u32::MAX` so concurrent additions on an already-decided
/// node can't wrap around to a small number.
const VISITS_LIMIT: u32 = u32::MAX - 64;

/// How many children a node gets at first. Every next batch doubles their
/// number.
const BATCH_SIZE: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug, EnumString, VariantNames)]
#[strum(ascii_case_insensitive)]
pub enum UcbType {
  Winrate,
  Ucb1,
  Ucb1Tuned,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, EnumString, VariantNames)]
#[strum(ascii_case_insensitive)]
pub enum UctKomiType {
  None,
  Static,
  Dynamic,
}

#[derive(Clone, PartialEq, Debug)]
pub struct UctConfig {
  pub threads_count: usize,
  pub radius: u32,
  pub ucb_type: UcbType,
  pub draw_weight: f64,
  pub uctk: f64,
  pub when_create_children: u32,
  pub depth: u32,
  pub komi_type: UctKomiType,
  pub red: f64,
  pub green: f64,
  pub komi_min_iterations: u32,
  pub fpu: f64,
}

impl Default for UctConfig {
  fn default() -> Self {
    Self {
      #[cfg(not(target_arch = "wasm32"))]
      threads_count: num_cpus::get(),
      #[cfg(target_arch = "wasm32")]
      threads_count: 1,
      radius: 3,
      ucb_type: UcbType::Ucb1Tuned,
      draw_weight: 0.4,
      uctk: 1.0,
      when_create_children: 2,
      depth: 8,
      komi_type: UctKomiType::Dynamic,
      red: 0.45,
      green: 0.5,
      komi_min_iterations: 3000,
      fpu: 1.1,
    }
  }
}

/// A part of a node's children.
///
/// Nearly all nodes are visited only a few times, so creating a child for every
/// possible move at once would leave nearly all of them unused. Instead they are
/// created in batches of random moves, a new one only when the search is about to
/// try a move that has no child yet, see [`UctRoot::uct_select`]. Since unvisited
/// children differ by nothing but their random order, the search is the same as
/// if all of them existed from the beginning.
///
/// Batches are linked rather than kept in one growing list because other threads
/// may be using the nodes, so they can't be moved.
#[derive(Clone)]
struct Batch {
  /// Empty in the last batch when there are no possible moves left.
  nodes: Box<[UctNode]>,
  next: OnceLock<Box<Batch>>,
}

pub(crate) struct UctNode {
  wins: AtomicU32,
  draws: AtomicU32,
  visits: AtomicU32,
  pos: u32,
  children: OnceLock<Box<Batch>>,
}

impl Clone for UctNode {
  fn clone(&self) -> Self {
    Self {
      wins: AtomicU32::new(self.wins.load(Ordering::SeqCst)),
      draws: AtomicU32::new(self.draws.load(Ordering::SeqCst)),
      visits: AtomicU32::new(self.visits.load(Ordering::SeqCst)),
      pos: self.pos,
      children: self.children.clone(),
    }
  }
}

impl UctNode {
  pub fn new(pos: Pos) -> UctNode {
    UctNode {
      wins: AtomicU32::new(0),
      draws: AtomicU32::new(0),
      visits: AtomicU32::new(0),
      pos: pos as u32,
      children: OnceLock::new(),
    }
  }

  pub fn get_pos(&self) -> Pos {
    self.pos as Pos
  }

  fn batches(&self) -> impl Iterator<Item = &Batch> {
    iter::successors(self.children.get(), |batch| batch.next.get()).map(Box::as_ref)
  }

  /// The children created so far.
  pub fn children(&self) -> impl Iterator<Item = &UctNode> {
    self.batches().flat_map(|batch| batch.nodes.iter())
  }

  /// Takes the child with the given move out of the node.
  fn into_child(mut self, pos: Pos) -> Option<UctNode> {
    let mut batch = self.children.take();
    while let Some(Batch { nodes, mut next }) = batch.map(|batch| *batch) {
      if let Some(node) = nodes.into_iter().find(|node| node.get_pos() == pos) {
        return Some(node);
      }
      batch = next.take();
    }
    None
  }

  pub fn get_visits(&self) -> u32 {
    self.visits.load(Ordering::Relaxed)
  }

  pub fn get_wins(&self) -> u32 {
    self.wins.load(Ordering::Relaxed)
  }

  pub fn get_draws(&self) -> u32 {
    self.draws.load(Ordering::Relaxed)
  }

  pub fn add_visits(&self) {
    self.visits.fetch_add(1, Ordering::Relaxed);
  }

  pub fn add_win(&self) {
    self.wins.fetch_add(1, Ordering::Relaxed);
  }

  pub fn add_draw(&self) {
    self.draws.fetch_add(1, Ordering::Relaxed);
  }

  pub fn lose_node(&self) {
    self.wins.store(0, Ordering::Relaxed);
    self.draws.store(0, Ordering::Relaxed);
    self.visits.store(VISITS_LIMIT as u32, Ordering::Relaxed);
  }

  pub fn clear_stats(&self) {
    self.wins.store(0, Ordering::Relaxed);
    self.draws.store(0, Ordering::Relaxed);
    self.visits.store(0, Ordering::Relaxed);
  }
}

pub struct UctRoot {
  config: UctConfig,
  pub(crate) node: Option<UctNode>,
  player: Player,
  moves_count: usize,
  hash: Hash,
  wave_pruning: WavePruning,
  komi: AtomicI32,
  komi_visits: AtomicU32,
  komi_wins: AtomicU32,
  komi_draws: AtomicU32,
}

impl Clone for UctRoot {
  fn clone(&self) -> Self {
    Self {
      config: self.config.clone(),
      node: self.node.clone(),
      player: self.player,
      moves_count: self.moves_count,
      hash: self.hash,
      wave_pruning: self.wave_pruning.clone(),
      komi: AtomicI32::new(self.komi.load(Ordering::SeqCst)),
      komi_visits: AtomicU32::new(self.komi_visits.load(Ordering::SeqCst)),
      komi_wins: AtomicU32::new(self.komi_wins.load(Ordering::SeqCst)),
      komi_draws: AtomicU32::new(self.komi_draws.load(Ordering::SeqCst)),
    }
  }
}

impl UctRoot {
  pub fn clear(&mut self) {
    self.node = None;
    self.wave_pruning.clear();
    self.player = Player::Red;
    self.moves_count = 0;
    self.hash = 0;
    self.komi = AtomicI32::new(0);
    self.komi_visits = AtomicU32::new(0);
    self.komi_wins = AtomicU32::new(0);
    self.komi_draws = AtomicU32::new(0);
  }

  fn init(&mut self, field: &mut Field, player: Player) {
    debug!("Initialization.");
    self.node = Some(UctNode::new(0));
    self.player = player;
    self.moves_count = field.moves_count();
    self.hash = field.hash();
    if self.config.komi_type != UctKomiType::None {
      self.komi = AtomicI32::new(field.score(player));
    }
    self.wave_pruning.init(field, self.config.radius);
  }

  /// Prepares a reused tree for the moves that have become possible since it was
  /// built: nodes that had a child for every possible move may get more.
  fn reopen_node(node: &mut UctNode) {
    let mut link = &mut node.children;
    while link.get().is_some_and(|batch| !batch.nodes.is_empty()) {
      let batch = link.get_mut().unwrap();
      batch.nodes.iter_mut().for_each(UctRoot::reopen_node);
      link = &mut batch.next;
    }
    link.take();
    if node.children.get().is_none() && node.get_visits() >= VISITS_LIMIT {
      node.clear_stats();
    }
  }

  fn update(&mut self, field: &mut Field, player: Player) {
    if self.node.is_some() && field.hash_at(self.moves_count) != Some(self.hash) {
      self.clear();
    }
    if self.node.is_none() {
      self.init(field, player);
    } else {
      let moves = &field.moves;
      let moves_count = field.moves_count();
      let last_moves_count = self.moves_count;
      loop {
        if self.moves_count == moves_count {
          if self.player != player {
            self.clear();
            self.init(field, player);
          } else if let Some(node) = self.node.as_mut() {
            let added_moves = self.wave_pruning.update(field, last_moves_count, self.config.radius);
            debug!(
              "Added into consideration moves: {:?}.",
              added_moves
                .iter()
                .map(|&pos| (field.to_x(pos), field.to_y(pos)))
                .collect::<Vec<(u32, u32)>>()
            );
            UctRoot::reopen_node(node);
            match self.config.komi_type {
              UctKomiType::Static => self.komi = AtomicI32::new(field.score(self.player)),
              UctKomiType::Dynamic => {
                self.komi_visits = AtomicU32::new(node.get_visits());
                self.komi_wins = AtomicU32::new(node.get_wins());
                self.komi_draws = AtomicU32::new(node.get_draws());
              }
              UctKomiType::None => {}
            }
          }
          break;
        }
        let next_pos = moves[self.moves_count];
        debug!(
          "Next move is ({}, {}), player {}.",
          field.to_x(next_pos),
          field.to_y(next_pos),
          self.player
        );
        if !field.cell(next_pos).is_players_point(self.player) {
          self.clear();
          self.init(field, player);
          break;
        }
        if let Some(node) = self.node.take().and_then(|node| node.into_child(next_pos)) {
          debug!(
            "Node found for move ({}, {}).",
            field.to_x(node.get_pos()),
            field.to_y(node.get_pos())
          );
          self.node = Some(node);
          self.moves_count += 1;
          self.player = self.player.next();
          self.hash = field.hash();
          if self.config.komi_type == UctKomiType::Dynamic {
            self.komi = AtomicI32::new(-self.komi.load(Ordering::Relaxed));
          }
        } else {
          self.clear();
          self.init(field, player);
          break;
        }
      }
    }
  }

  pub fn new(config: UctConfig, length: Pos) -> UctRoot {
    UctRoot {
      config,
      node: None,
      player: Player::Red,
      moves_count: 0,
      hash: 0,
      wave_pruning: WavePruning::new(length),
      komi: AtomicI32::new(0),
      komi_visits: AtomicU32::new(0),
      komi_wins: AtomicU32::new(0),
      komi_draws: AtomicU32::new(0),
    }
  }

  fn random_result(field: &Field, player: Player, komi: i32) -> Option<Player> {
    use std::cmp::Ordering;
    let red_komi = if player == Player::Red { komi } else { -komi };
    let red_score = field.score(Player::Red);
    match red_score.cmp(&red_komi) {
      Ordering::Greater => Some(Player::Red),
      Ordering::Less => Some(Player::Black),
      Ordering::Equal => None,
    }
  }

  fn play_random_game<R: Rng>(
    field: &mut Field,
    player: Player,
    rng: &mut R,
    possible_moves: &mut [Pos],
    komi: i32,
  ) -> Option<Player> {
    possible_moves.shuffle(rng);
    let mut cur_player = player;
    for &pos in possible_moves.iter() {
      if field.put_point(pos, cur_player) {
        // Don't fill in moves that immediately lose points (self-captures):
        // keeping these out of the rollout makes the playout result better
        // correlated with real play.
        if field.get_delta_score(cur_player) < 0 {
          field.undo();
        } else {
          cur_player = cur_player.next();
        }
      }
    }
    UctRoot::random_result(field, player, komi)
  }

  fn ucb(&self, parent_visits_ln: f64, node: &UctNode, ucb_type: UcbType) -> f64 {
    let wins = node.get_wins() as f64;
    let draws = node.get_draws() as f64;
    let visits = node.get_visits() as f64;
    let win_rate = (wins + draws * self.config.draw_weight) / visits;
    let uct = match ucb_type {
      UcbType::Winrate => 0f64,
      UcbType::Ucb1 => self.config.uctk * (2.0 * parent_visits_ln / visits).sqrt(),
      UcbType::Ucb1Tuned => {
        let exploration = 2.0 * parent_visits_ln / visits;
        // the variance is non-negative, so when the exploration term alone
        // reaches 0.25 the min always picks 0.25 and the variance together
        // with its square root doesn't have to be computed
        let v = if exploration >= 0.0625 {
          0.25
        } else {
          let variance =
            (wins + draws * self.config.draw_weight * self.config.draw_weight) / visits - win_rate * win_rate;
          (variance + exploration.sqrt()).min(0.25)
        };
        self.config.uctk * (v * parent_visits_ln / visits).sqrt()
      }
    };
    win_rate + uct
  }

  /// Creates one more batch of children for random possible moves that don't have
  /// them yet, an empty one if there are no such moves.
  fn add_children<R: Rng>(field: &Field, possible_moves: &mut [Pos], node: &UctNode, rng: &mut R) {
    let mut link = &node.children;
    let mut present = Vec::new();
    while let Some(batch) = link.get() {
      present.extend(batch.nodes.iter().map(|child| child.pos));
      link = &batch.next;
    }
    present.sort_unstable();
    let size = present.len().max(BATCH_SIZE);
    let mut nodes = Vec::with_capacity(size.min(possible_moves.len()));
    // Shuffle only as many moves as it takes to fill the batch.
    for i in 0..possible_moves.len() {
      if nodes.len() == size {
        break;
      }
      possible_moves.swap(i, rng.random_range(i..possible_moves.len()));
      let pos = possible_moves[i];
      if field.cell(pos).is_putting_allowed() && present.binary_search(&(pos as u32)).is_err() {
        nodes.push(UctNode::new(pos));
      }
    }
    // If another thread has added a batch in the meantime, this one is dropped.
    let _ = link.set(Box::new(Batch {
      nodes: nodes.into_boxed_slice(),
      next: OnceLock::new(),
    }));
  }

  /// Selects the child to descend into, creating more children when it's the turn
  /// of a move that doesn't have one yet: when no existing child is better than
  /// an unvisited one. In particular `None`, which means that every move loses,
  /// is only returned when all possible moves have been tried.
  fn uct_select<'a, R: Rng>(
    &self,
    field: &Field,
    node: &'a UctNode,
    possible_moves: &mut [Pos],
    rng: &mut R,
  ) -> Option<&'a UctNode> {
    loop {
      let node_visits_ln = (node.get_visits() as f64).ln();
      let mut best_uct = 0f64;
      let mut result = None;
      let mut complete = false;
      for batch in node.batches() {
        for child in &batch.nodes {
          let visits = child.get_visits();
          let wins = child.get_wins();
          let uct_value = if visits >= VISITS_LIMIT {
            if wins >= VISITS_LIMIT {
              return Some(child);
            }
            -1f64
          } else if visits == 0 {
            self.config.fpu
          } else {
            self.ucb(node_visits_ln, child, self.config.ucb_type)
          };
          if uct_value > best_uct {
            best_uct = uct_value;
            result = Some(child);
          }
        }
        complete = batch.nodes.is_empty();
      }
      if complete || best_uct >= self.config.fpu {
        return result;
      }
      UctRoot::add_children(field, possible_moves, node, rng);
    }
  }

  fn play_simulation_rec<R: Rng>(
    &self,
    field: &mut Field,
    player: Player,
    node: &UctNode,
    possible_moves: &mut Vec<Pos>,
    rng: &mut R,
    komi: i32,
    depth: u32,
  ) -> Option<Player> {
    let random_result = if node.get_visits() < self.config.when_create_children || depth == self.config.depth {
      node.add_visits();
      UctRoot::play_random_game(field, player, rng, possible_moves, komi)
    } else {
      if let Some(next) = self.uct_select(field, node, possible_moves, rng) {
        let pos = next.get_pos();
        field.put_point(pos, player);
        if common::is_last_move_stupid(field, pos, player) {
          field.undo();
          next.lose_node();
          return self.play_simulation_rec(field, player, node, possible_moves, rng, komi, depth);
        }
        if common::is_penult_move_stupid(field) {
          node.lose_node();
          return Some(player);
        }
        node.add_visits();
        self.play_simulation_rec(field, player.next(), next, possible_moves, rng, -komi, depth + 1)
      } else {
        node.add_visits();
        UctRoot::random_result(field, player, komi)
      }
    };
    if let Some(player_random_result) = random_result {
      if player_random_result != player {
        node.add_win();
      }
    } else {
      node.add_draw();
    }
    random_result
  }

  fn play_simulation<R: Rng>(
    &self,
    field: &mut Field,
    player: Player,
    possible_moves: &mut Vec<Pos>,
    rng: &mut R,
    ratched: &AtomicI32,
  ) {
    if let Some(node) = self.node.as_ref() {
      self.play_simulation_rec(
        field,
        player,
        node,
        possible_moves,
        rng,
        self.komi.load(Ordering::Relaxed) as i32,
        0,
      );
      if self.config.komi_type == UctKomiType::Dynamic {
        let visits = node.get_visits();
        let komi_visits = self.komi_visits.load(Ordering::Relaxed);
        let delta_visits = visits - komi_visits;
        if delta_visits > self.config.komi_min_iterations {
          let wins = node.get_wins();
          let delta_wins = wins - self.komi_wins.load(Ordering::Relaxed);
          let draws = node.get_draws();
          let delta_draws = draws - self.komi_draws.load(Ordering::Relaxed);
          let win_rate =
            1f64 - (delta_wins as f64 + delta_draws as f64 * self.config.draw_weight) / delta_visits as f64;
          let komi = self.komi.load(Ordering::Relaxed);
          if win_rate < self.config.red || win_rate > self.config.green && komi < ratched.load(Ordering::Relaxed) {
            let result = self
              .komi_visits
              .compare_exchange(komi_visits, visits, Ordering::Relaxed, Ordering::Relaxed);
            if result.is_ok() {
              self.komi_wins.store(wins, Ordering::Relaxed);
              self.komi_draws.store(draws, Ordering::Relaxed);
              if win_rate < self.config.red {
                if komi > 0 {
                  ratched.store(komi - 1, Ordering::Relaxed);
                }
                self.komi.fetch_sub(1, Ordering::Relaxed);
                info!(
                  "Komi decreased after {} visits: {}. Winrate is {}.",
                  visits,
                  komi - 1,
                  win_rate
                );
              } else {
                self.komi.fetch_add(1, Ordering::Relaxed);
                info!(
                  "Komi increased after {} visits: {}. Winrate is {}.",
                  visits,
                  komi + 1,
                  win_rate
                );
              }
            }
          }
        }
      }
    }
  }

  pub fn best_moves<S, R, SS>(
    &mut self,
    field: &mut Field,
    player: Player,
    rng: &mut R,
    should_stop: &SS,
    max_iterations_count: u32,
  ) -> (Vec<(Pos, f64)>, u32, f64)
  where
    R: Rng + SeedableRng<Seed = S> + Send,
    StandardUniform: Distribution<S>,
    SS: Fn() -> bool + Sync,
  {
    info!("Generating best move for player {}.", player);
    debug!(
      "Moves history: {:?}.",
      field
        .moves
        .iter()
        .map(|&pos| (field.to_x(pos), field.to_y(pos), field.cell(pos).get_player()))
        .collect::<Vec<(u32, u32, Player)>>()
    );
    debug!("Next random u64: {}.", rng.random::<u64>());
    self.update(field, player);
    info!(
      "Komi is {}, type is {:?}.",
      self.komi.load(Ordering::Relaxed),
      self.config.komi_type
    );
    let ratched = AtomicI32::new(i32::MAX);
    #[cfg(not(target_arch = "wasm32"))]
    let iterations = {
      let iterations = AtomicU32::new(0);
      crossbeam::scope(|scope| {
        for _ in 0..self.config.threads_count {
          let new_rng = R::from_seed(rng.random());
          scope.spawn(|_| {
            let mut local_field = field.clone();
            let mut local_rng = new_rng;
            let mut possible_moves = self.wave_pruning.moves().clone();
            while !should_stop() && iterations.load(Ordering::Relaxed) < max_iterations_count {
              self.play_simulation(&mut local_field, player, &mut possible_moves, &mut local_rng, &ratched);
              for _ in 0..local_field.moves_count() - self.moves_count {
                local_field.undo();
              }
              iterations.fetch_add(1, Ordering::Relaxed);
            }
          });
        }
      })
      .expect("UCT best_move_generic panic");
      info!("Iterations count: {}.", iterations.load(Ordering::Relaxed));
      iterations.load(Ordering::Relaxed)
    };
    #[cfg(target_arch = "wasm32")]
    let iterations = {
      let mut iterations = 0;
      let mut local_field = field.clone();
      let mut possible_moves = self.wave_pruning.moves().clone();
      while !should_stop() && iterations < max_iterations_count {
        self.play_simulation(&mut local_field, player, &mut possible_moves, rng, &ratched);
        for _ in 0..local_field.moves_count() - self.moves_count {
          local_field.undo();
        }
        iterations += 1;
      }
      info!("Iterations count: {}.", iterations);
      iterations
    };
    let mut moves = Vec::new();
    let winrate = if let Some(ref root) = self.node {
      let root_visits_ln = (root.get_visits() as f64).ln();
      for child in root.children() {
        let uct_value = if child.get_visits() > 0 {
          self.ucb(root_visits_ln, child, UcbType::Winrate)
        } else {
          0f64
        };
        let pos = child.get_pos();
        info!(
          "Uct for move ({}, {}) is {}, {} wins, {} draws, {} visits.",
          field.to_x(pos),
          field.to_y(pos),
          uct_value,
          child.get_wins(),
          child.get_draws(),
          child.get_visits()
        );
        moves.push((pos, uct_value));
      }
      1.0 - (root.get_wins() as f64 + root.get_draws() as f64 / 2.0) / root.get_visits() as f64
    } else {
      0.0
    };
    (moves, iterations, winrate)
  }
}
