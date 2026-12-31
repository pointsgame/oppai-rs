use crate::{
  field_features::{field_features, global},
  mcgs::{Params, PlaySelectionWeight, Search},
  model::Model,
};
use log::info;
use ndarray::{Array1, Axis};
use num_traits::Float;
use oppai_field::{
  field::{Field, Hash, Pos, to_x, to_y},
  player::Player,
};
use rand::Rng;
use std::{
  fmt::{Debug, Display},
  iter::Sum,
};

type Analysis<N> = (Vec<(Pos, PlaySelectionWeight<N>)>, u32, N);

type PolicyAnalysis<N> = (Vec<(Pos, N)>, N);

#[derive(Clone)]
pub struct Zero<N: Float, M: Model<N>> {
  model: M,
  pub(crate) search: Search<N>,
  /// Player to move at the search root.
  player: Player,
  /// Number of moves played on the field when the root was set.
  moves_count: usize,
  /// Zobrist hash of the root position, used to detect history divergence.
  hash: Hash,
  /// Komi multiplied by 2 from Red's perspective.
  komi_x_2: i32,
  /// The parameters of the searches on our own turn.
  params: Params,
}

/// Komi multiplied by 2 from the perspective of `player`, given it from Red's
/// perspective.
fn player_komi_x_2(player: Player, komi_x_2: i32) -> i32 {
  if player == Player::Red { komi_x_2 } else { -komi_x_2 }
}

impl<N, M> Zero<N, M>
where
  M: Model<N>,
  N: Float + Sum + Display + Debug,
{
  /// `komi_x_2` is the komi multiplied by 2 from Red's perspective, and
  /// `draw_contempt` how much worse than an even game the searching player
  /// counts a draw, see [`Params::draw_contempt`]. The opponent is taken to
  /// count it as an even game.
  pub fn new(model: M, komi_x_2: i32, draw_contempt: f64) -> Self {
    let params = Params {
      draw_contempt,
      opponent_draw_contempt: 0.0,
      ..Params::PLAY
    };
    Zero {
      model,
      search: Search::new(params),
      // A fresh search holds an empty root, which corresponds to the empty
      // board: zero moves played, zero hash, Red to move.
      player: Player::Red,
      moves_count: 0,
      hash: 0,
      komi_x_2,
      params,
    }
  }

  pub fn clear(&mut self) {
    self.search = Search::new(self.params);
    self.player = Player::Red;
    self.moves_count = 0;
    self.hash = 0;
  }

  /// Changes the komi, multiplied by 2 from Red's perspective. The values the
  /// graph holds depend on it, so the graph is dropped unless it's the same.
  pub fn set_komi_x_2(&mut self, komi_x_2: i32) {
    if self.komi_x_2 != komi_x_2 {
      self.komi_x_2 = komi_x_2;
      self.clear();
    }
  }

  fn init(&mut self, field: &Field, player: Player) {
    self.search = Search::new(self.search.params);
    self.player = player;
    self.moves_count = field.moves_count();
    self.hash = field.hash();
  }

  /// Advances the persistent graph to the current `field`/`player`, reusing the
  /// subtree already explored when the field is a continuation of the previously
  /// searched position.
  fn update(&mut self, field: &Field, player: Player) {
    // The stored root must still sit on the field's actual history; otherwise the
    // graph is stale and the search restarts from the current position.
    if field.hash_at(self.moves_count) != Some(self.hash) {
      self.init(field, player);
      return;
    }

    // Replay the moves played since the last search, descending into the
    // matching child for each one.
    let moves_count = field.moves_count();
    while self.moves_count < moves_count {
      let pos = field.moves[self.moves_count];
      if !self.search.next_root(pos) {
        // The continuation was never expanded - start fresh from here.
        self.init(field, player);
        return;
      }
      self.moves_count += 1;
      self.player = self.player.next();
    }

    if self.player != player {
      self.init(field, player);
      return;
    }

    self.hash = field.hash();
    self.search.compact();
  }

  /// Grows the graph from the current `field`/`player` and returns the number of
  /// iterations made.
  async fn search<SS: Fn() -> bool, R: Rng>(
    &mut self,
    field: &Field,
    player: Player,
    rng: &mut R,
    should_stop: &SS,
    max_iterations_count: u32,
  ) -> Result<u32, <M as Model<N>>::E> {
    self.update(field, player);

    // TODO: check if game is over
    let mut iterations = 0;
    let mut field = field.clone();
    let komi_x_2 = player_komi_x_2(player, self.komi_x_2);
    while !should_stop() && iterations < max_iterations_count {
      self.search.mcgs(&mut field, player, &self.model, komi_x_2, rng).await?;
      iterations += 1;
    }
    info!("Iterations count: {}.", iterations);

    Ok(iterations)
  }

  pub async fn best_moves<SS: Fn() -> bool, R: Rng>(
    &mut self,
    field: &Field,
    player: Player,
    rng: &mut R,
    should_stop: &SS,
    max_iterations_count: u32,
  ) -> Result<Analysis<N>, <M as Model<N>>::E> {
    self.search.params = self.params;
    let iterations = self
      .search(field, player, rng, should_stop, max_iterations_count)
      .await?;

    Ok((self.search.play_selection(), iterations, self.search.winloss()))
  }

  /// Searches on the opponent's turn: `player` is the opponent, who is to move.
  /// The next [`Self::best_moves`] goes on with the part of the graph below the
  /// move the opponent makes.
  pub async fn ponder<SS: Fn() -> bool, R: Rng>(
    &mut self,
    field: &Field,
    player: Player,
    rng: &mut R,
    should_stop: &SS,
  ) -> Result<(), <M as Model<N>>::E> {
    // The opponent is at the root now, and each side keeps its own contempt. The
    // contempts never enter the values the graph holds, so it's still reused.
    self.search.params = Params {
      draw_contempt: self.params.opponent_draw_contempt,
      opponent_draw_contempt: self.params.draw_contempt,
      ..self.params
    };
    self.search(field, player, rng, should_stop, u32::MAX).await?;
    Ok(())
  }
}

/// Returns the raw neural network policy for the current position, without
/// running any Monte Carlo search. A single forward pass produces the policy
/// and value; the legal moves are returned weighted by their raw policy
/// priors and the value is the estimation. The priors are not renormalized
/// over the legal moves: the net puts some mass on occupied cells too, so they
/// sum to less than 1.
/// `komi_x_2` is the komi multiplied by 2 from Red's perspective.
pub async fn policy_moves<N, M>(
  model: &M,
  field: &Field,
  player: Player,
  komi_x_2: i32,
) -> Result<PolicyAnalysis<N>, <M as Model<N>>::E>
where
  N: Float + Sum,
  M: Model<N>,
{
  let komi_x_2 = player_komi_x_2(player, komi_x_2);
  let features = field_features::<N>(field, player, field.width(), field.height(), 0).insert_axis(Axis(0));
  let global = global::<N>(field, player, komi_x_2).insert_axis(Axis(0));

  // The policy as trained, without any optimism mixed in: this is the raw
  // prediction, not a search that has lines to explore.
  let (policies, values) = model.predict(features, global, Array1::zeros(1)).await?;

  let policy = policies.index_axis(Axis(0), 0);
  let value = values[(0, 0)] - values[(0, 1)];

  let stride = field.stride;
  let mut moves = Vec::new();
  for pos in field.min_pos()..=field.max_pos() {
    if !field.is_putting_allowed(pos) {
      continue;
    }
    let x = to_x(stride, pos);
    let y = to_y(stride, pos);
    moves.push((pos, policy[(y as usize, x as usize)]));
  }

  Ok((moves, value))
}
