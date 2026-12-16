use crate::{
  episode::{SidePosition, Visits},
  field_features::{
    CHANNELS, GLOBAL_FEATURES, HISTORY_CHANNELS, SCORE_ONE_HOT_SIZE, captured_features_to_vec, field_features_to_vec,
    future_features_to_vec, global_to_vec, grounded_features_to_vec, score_one_hot_to_vec,
  },
  game_length::typical_game_length,
  tactics::Tactics,
};
use ndarray::{Array, Array1, Array2, Array3, Array4};
use num_traits::{Float, One, Zero};
use oppai_field::{
  field::{Field, Pos},
  player::Player,
  zobrist::Zobrist,
};
use oppai_rotate::rotate::{MIRRORS, ROTATIONS, rotate_sizes};
use rand::{Rng, RngExt, seq::SliceRandom};
use std::{cmp::Ordering, iter, ops::Range, sync::Arc};

/// Number of TD value horizons.
pub const TD_VALUES: usize = 3;

/// The expected lookaheads of the longer TD horizons, longest first, as
/// fractions of a typical game: see [`td_lookaheads`].
///
/// How far the value has gone towards the result after a number of turns is a
/// constant fraction of the game's length on every board size, so these
/// horizons are fractions of the game too: a quarter of it, over which the
/// target mostly becomes the result, and a twelfth.
pub const TD_GAME_FRACTIONS: [f64; TD_VALUES - 1] = [0.25, 0.08];

/// The expected lookahead of the shortest TD horizon, in turns, on every board
/// size: it is the target of the short-term value and score error heads, which
/// say how much the evaluation is about to move.
///
/// The search value changes by about the same over a number of turns on every
/// board size, so a fixed lookahead makes the short-term error mean the same
/// on all of them - a fraction of the area would make it grow with the board,
/// and the weight the search gives an evaluation with it. That change grows
/// smoothly with the lookahead, without a point where fights settle, so the
/// number is a choice: about what a fraction of the area gave on 20x20.
pub const TD_SHORT_LOOKAHEAD: f64 = 5.0;

/// The expected lookahead in turns of each TD horizon, longest first, on a
/// board of `area` cells: a step of a horizon takes the fraction
/// `1 / (1 + lookahead)` of the remaining weight. The longer horizons are
/// never shorter than the shortest, which on boards smaller than any played
/// they would be.
pub fn td_lookaheads(area: f64) -> [f64; TD_VALUES] {
  let mut lookaheads = [TD_SHORT_LOOKAHEAD; TD_VALUES];
  for (lookahead, fraction) in lookaheads.iter_mut().zip(TD_GAME_FRACTIONS) {
    *lookahead = (fraction * typical_game_length(area)).max(TD_SHORT_LOOKAHEAD);
  }
  lookaheads
}

/// Number of future positions the future-position targets hold.
pub const FUTURE_POSITIONS: usize = 2;

/// How many moves ahead of a position each future position is, nearest first.
///
/// The same on every board size, unlike the longer TD horizons: the future
/// positions are a target of local reading, of where the coming moves of a
/// fight land, and how far play stays near the last moves is the same number
/// of moves on every board size. Self-play shows that excess of moves near the
/// last ones halving after about 6 moves and down to a fifth after 16, so the
/// nearer position is still mostly the current fight, but no longer trivial to
/// predict, and the farther one is mostly past it. Both are even, so the board
/// predicted always has the player of the position to move.
pub const FUTURE_POSITION_MOVES: [usize; FUTURE_POSITIONS] = [6, 16];

#[derive(Clone, Debug)]
pub struct Batch<N> {
  pub inputs: Array4<N>,
  pub global: Array2<N>,
  pub policies: Array3<N>,
  pub opponent_policies: Array3<N>,
  pub values: Array2<N>,
  /// TD value targets: for each horizon, the (win, loss) distribution of the
  /// exponentially time-discounted future search values, converging to the
  /// final game result.
  pub td_values: Array3<N>,
  /// TD score targets: the same horizons in points instead of win/loss, i.e.
  /// how the score stands a few turns out, converging to the final score.
  pub td_scores: Array2<N>,
  pub scores: Array2<N>,
  /// Captured cells at the terminal game state, 2 channels:
  /// the cells captured by the current player and by the opponent.
  pub captured: Array4<N>,
  /// Grounded dots at the terminal game state, 2 channels: the ones the
  /// current player owns and the ones the opponent owns, see
  /// [`grounded_features_to_vec`]. Together with the dots on the board now
  /// they tell which of the ungrounded ones get grounded before the game
  /// ends - the part of the shortfall that gets closed by grounding.
  pub grounded: Array4<N>,
  /// The dots on the board [`FUTURE_POSITION_MOVES`] ahead, one channel per
  /// future position, nearest first: 1 for a dot of the current player, -1
  /// for a dot of the opponent, 0 for no dot. A future position past the end
  /// of the game is the game's final position.
  pub future: Array4<N>,
  /// The moves left until the end of the game, in typical games on the board -
  /// [`typical_game_length`] of its area - so that the target has the same
  /// scale on every size. A side position has none: 0, under a zero
  /// [`Self::outcome_weights`].
  pub moves_left: Array1<N>,
  /// Per-move q targets, 3 channels: the value the search settled on for each
  /// explored child of the position, the score it settled on in points, then
  /// the search weight behind them. Cells the search never explored - and
  /// every cell of a position recorded before q values were stored - carry
  /// zero weight, which masks them out of the loss.
  pub q_values: Array4<N>,
  /// The weight of the targets only the end of the game gives - the final
  /// score, the TD scores, the captured cells, the grounded dots, the future
  /// positions and the moves left: 1 for
  /// a position of a game
  /// played out, 0 for a side position, which has none, see
  /// [`ExampleGame::played_out`].
  pub outcome_weights: Array1<N>,
}

#[derive(Clone, Debug)]
pub struct ExampleGame {
  /// Field width
  pub width: u32,
  /// Field height
  pub height: u32,
  /// Moves played before this training position
  pub moves: Vec<(Pos, Player)>,
  /// Komi, multiplied by 2
  pub komi_x_2: i32,
  /// Score at the terminal game state
  pub score: i32,
  pub visits: Vec<Visits>,
  /// Whether the moves are those of a game played to its end. A side position
  /// is not: its moves end where its search chose a move, so the game has no
  /// result, final score or captures there, and its only row learns the value
  /// from its own search - as every TD horizon too - while the targets of the
  /// end of the game are masked out, see [`Batch::outcome_weights`].
  pub played_out: bool,
}

#[derive(Clone, Debug)]
pub struct Example {
  pub game: usize,
  pub position: usize,
  pub rotation: u8,
  /// Number of history planes to fill for this training row; the rest are
  /// zeroed (history dropout).
  pub history: u8,
}

#[derive(Clone, Debug, Default)]
pub struct Examples {
  pub games: Vec<ExampleGame>,
  pub examples: Vec<Example>,
}

/// Fraction of the total policy surprise frequency weight that is distributed
/// proportionally to each position's policy surprise. The remaining
/// `1 - POLICY_SURPRISE_DATA_WEIGHT` is spread uniformly across the full-searched
/// positions of a game. With the default of `0.5`, half of the total weight is
/// uniform (giving every full search a baseline weight of `0.5`) and the other
/// half is proportional to the policy surprise, so "surprising" positions end up
/// written into the training data many more times.
const POLICY_SURPRISE_DATA_WEIGHT: f64 = 0.5;

/// Fraction of the total frequency weight distributed proportionally to each
/// position's value surprise, i.e. how much the position's search value
/// surprised the raw network value.
const VALUE_SURPRISE_DATA_WEIGHT: f64 = 0.1;

/// KL divergence between the win/loss distributions implied by two values in
/// `[-1, 1]`, capped at 1 to avoid a ridiculous weight on a single position.
///
/// The values are clamped into that range first. The raw network value is a
/// difference of softmax probabilities, but a GPU's division - and half
/// precision inference all the more - can round a certain win a hair past 1,
/// and the logarithm of the probability left for the other side would then be
/// NaN, silently dropping the value surprise weighting of the whole game.
pub(crate) fn value_surprise(target: f64, predicted: f64) -> f64 {
  let p = (target.clamp(-1.0, 1.0) + 1.0) / 2.0;
  let q = (predicted.clamp(-1.0, 1.0) + 1.0) / 2.0;
  let mut surprise = 0.0;
  if p > 0.0 {
    surprise += p * (p.ln() - q.ln());
  }
  if 1.0 - p > 0.0 {
    surprise += (1.0 - p) * ((1.0 - p).ln() - (1.0 - q).ln());
  }
  surprise.clamp(0.0, 1.0)
}

/// History dropout: each successive history plane is kept with this probability,
/// and the first failure truncates the history from that plane on. So ~90% of
/// the rows keep the full history, 2% get none at all, making the network
/// usable on positions with unknown last moves.
const HISTORY_KEEP_PROBABILITY: f64 = 0.98;

/// Whether a game belongs to the validation set held out of training, which
/// takes the fraction `fraction` of the games.
///
/// Decided by a hash of the game itself rather than drawn at random, so that a
/// game falls on the same side in every training run. The training window keeps
/// a game for several runs, and one trained on in an earlier run would be no
/// test of a later one.
pub fn is_validation_game(field: &Field, komi_x_2: i32, fraction: f64) -> bool {
  // FNV-1a over the game, then the splitmix64 finalizer to spread its bits.
  let mut hash = 0xcbf2_9ce4_8422_2325u64;
  let mut add = |value: u64| {
    hash ^= value;
    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
  };
  add(u64::from(field.width()));
  add(u64::from(field.height()));
  add(komi_x_2 as u64);
  for (pos, player) in field.colored_moves() {
    add(pos as u64);
    add(player as u64);
  }
  hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
  hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
  hash ^= hash >> 31;
  // The top 53 bits, a uniform number in `[0, 1)`.
  ((hash >> 11) as f64 / (1u64 << 53) as f64) < fraction
}

impl Examples {
  pub fn add<R: Rng>(
    &mut self,
    komi_x_2: i32,
    visits: Vec<Visits>,
    field: &Field,
    rotations: bool,
    surprise_weighting: bool,
    rng: &mut R,
  ) {
    let initial_moves = field.moves_count() - visits.len();
    let rotations = if rotations { ROTATIONS } else { MIRRORS };

    // Policy and value surprise weighting: redistribute the per-position
    // frequency weights across all full-searched positions of this game.
    // Disabled when `surprise_weighting` is `false`, in which case every full
    // search gets a flat weight of 1. Everything a full search used to count
    // one of - the surprise pools, the averages they are measured against -
    // counts its training weight instead, so positions searched with a reduced
    // budget once the game was decided contribute proportionally less.
    let full_weight = visits.iter().map(|visits| visits.1).sum::<f64>();
    let sum_policy_surprise = if surprise_weighting {
      visits.iter().map(|visits| visits.1 * visits.2).sum::<f64>()
    } else {
      0.0
    };

    // A search with reduced training weight also earns weight when its policy
    // surprise stands out even against the game's full searches: only the
    // excess above 1.5x the full-search average counts, so admission is
    // continuous and rare. The excess term fills whatever the training weight
    // leaves - all of it for a cheap search, most of it for a search reduced
    // once the game was decided - so a surprising position keeps its say no
    // matter how the game's tail was searched.
    let threshold_to_include_reduced = if full_weight > 0.0 {
      1.5 * sum_policy_surprise / full_weight
    } else {
      0.0
    };
    let policy_prop =
      |visits: &Visits| visits.1 * visits.2 + (1.0 - visits.1) * (visits.2 - threshold_to_include_reduced).max(0.0);
    let sum_policy_prop = if surprise_weighting {
      visits.iter().map(policy_prop).sum::<f64>()
    } else {
      0.0
    };

    // Value surprise of each full-searched position: the KL divergence from
    // the turn's own search value to the raw network value at the turn. The
    // search value depends only on information available at the time of the
    // search, so the weighting does not condition on the game's realized
    // outcome - at the cost of missing surprises that only the actual
    // continuation of the game would reveal.
    let mut value_surprises = vec![0.0; visits.len()];
    if surprise_weighting {
      for (i, visits) in visits.iter().enumerate() {
        value_surprises[i] = visits.1 * value_surprise(visits.3, visits.4);
      }
    }
    let sum_value_surprise = value_surprises.iter().sum::<f64>();
    // It's possible that the game had very little value surprise, such as if it
    // was lopsided from the start and the expected player won. Scale the value
    // surprise weight down in that case rather than dividing by almost zero.
    let value_surprise_weight = if full_weight > 0.0 {
      VALUE_SURPRISE_DATA_WEIGHT * (sum_value_surprise / full_weight / 0.01).min(1.0)
    } else {
      0.0
    };
    let policy_surprise_weight = if sum_policy_prop > 0.0 {
      POLICY_SURPRISE_DATA_WEIGHT
    } else {
      0.0
    };

    let game = ExampleGame {
      width: field.width(),
      height: field.height(),
      moves: field.colored_moves().collect(),
      komi_x_2,
      score: field.score(Player::Red),
      visits,
      played_out: true,
    };
    let game_index = self.games.len();
    self.games.push(game);

    for (i, visits) in self.games[game_index].visits.iter().enumerate() {
      // The frequency weight is `(1 - wp - wv) * target_weight + wp * full_weight
      // * policy_prop / sum_policy_prop + wv * full_weight * value_surprise
      // / sum_value_surprise`, distributing the game's total target weight (so
      // the expected total amount of data is unchanged) but skewed towards
      // surprising positions. Cheap searches have a flat weight of 0 and only
      // ever enter through their excess policy surprise. A term with no
      // surprise anywhere in the game contributes its share flatly.
      let mut weight = (1.0 - policy_surprise_weight - value_surprise_weight) * visits.1;
      if sum_policy_prop > 0.0 {
        weight += policy_surprise_weight * full_weight * policy_prop(visits) / sum_policy_prop;
      }
      if sum_value_surprise > 0.0 {
        weight += value_surprise_weight * full_weight * value_surprises[i] / sum_value_surprise;
      }
      Self::push_copies(
        &mut self.examples,
        game_index,
        initial_moves + i,
        weight,
        rotations,
        rng,
      );
    }
  }

  /// Adds a side position of a game whose main line ended in the position
  /// `field`, see [`SidePosition`]. Its row weighs what its search does: it is
  /// no part of the game the surprise weighting redistributes the weight of,
  /// and its search is a full one, so it counts as one.
  pub fn add_side_position<R: Rng>(
    &mut self,
    komi_x_2: i32,
    side: SidePosition,
    field: &Field,
    rotations: bool,
    rng: &mut R,
  ) {
    let rotations = if rotations { ROTATIONS } else { MIRRORS };
    let mut moves = field.colored_moves().take(side.branch).collect::<Vec<_>>();
    let mut player = side.player;
    for pos in side.moves {
      moves.push((pos, player));
      player = player.next();
    }
    let position = moves.len() - 1;
    let weight = side.visits.1;
    let game_index = self.games.len();
    self.games.push(ExampleGame {
      width: field.width(),
      height: field.height(),
      moves,
      komi_x_2,
      score: 0,
      visits: vec![side.visits],
      played_out: false,
    });
    Self::push_copies(&mut self.examples, game_index, position, weight, rotations, rng);
  }

  /// Writes the position `floor(weight)` times, plus once more with probability
  /// equal to the fractional part of the weight.
  ///
  /// Each copy goes under one random symmetry rather than under all of them.
  /// Writing all of them would train every position eight times per pass, and
  /// the training window passes over a game once per cycle it stays in, so a
  /// position would be trained dozens of times - enough for the value head to
  /// memorize the outcomes of the games. The examples are rebuilt for every
  /// training run, so the passes still see a position under fresh symmetries.
  fn push_copies<R: Rng>(
    examples: &mut Vec<Example>,
    game: usize,
    position: usize,
    weight: f64,
    rotations: u8,
    rng: &mut R,
  ) {
    let copies = weight.floor() as usize + usize::from(weight > 0.0 && rng.random::<f64>() < weight.fract());
    for _ in 0..copies {
      let rotation = rng.random_range(0..rotations);
      let mut history = 0;
      while history < HISTORY_CHANNELS && rng.random::<f64>() < HISTORY_KEEP_PROBABILITY {
        history += 1;
      }
      examples.push(Example {
        game,
        position,
        rotation,
        history: history as u8,
      });
    }
  }

  #[inline]
  pub fn shuffle<R: Rng>(&mut self, rng: &mut R) {
    self.examples.shuffle(rng);
  }

  /// Orders the examples so that the batches of `size` that [`Self::batches`]
  /// cuts them into each hold boards of one size, wherever there are enough of
  /// them, and come in random order.
  ///
  /// A batch is one tensor, padded to the largest board in it, so a batch
  /// mixing board sizes trains its small boards at the cost of the large ones.
  /// The examples are sorted by the board size they are trained at - rotations
  /// that swap the sides count as the other size - and the batches cut from them
  /// shuffled. The sort is stable, so call it on shuffled examples: each batch is
  /// then a random sample of the examples of its size. The examples left over
  /// from whole batches, which [`Self::batches`] never trains on, are drawn at
  /// random before sorting rather than being the largest boards.
  pub fn group_by_size<R: Rng>(&mut self, size: usize, rng: &mut R) {
    let size = size.max(1);
    if self.len() <= size {
      return;
    }
    let leftover = self.examples.split_off(self.len() - self.len() % size);
    let games = &self.games;
    self.examples.sort_by_key(|example| {
      let game = &games[example.game];
      let (width, height) = rotate_sizes(game.width, game.height, example.rotation);
      (width * height, height, width)
    });
    let mut batches = self.examples.chunks(size).map(<[Example]>::to_vec).collect::<Vec<_>>();
    batches.shuffle(rng);
    self.examples = batches.concat();
    self.examples.extend(leftover);
  }

  #[inline]
  pub fn len(&self) -> usize {
    self.examples.len()
  }

  #[inline]
  pub fn is_empty(&self) -> bool {
    self.examples.is_empty()
  }

  #[inline]
  pub fn batches_count(&self, size: usize) -> usize {
    (self.len() / size).max(1)
  }

  /// TD value targets for the position at `start` (an index into `visits`),
  /// from the perspective of `player`. Each horizon is an exponentially
  /// weighted blend of the future turns' search values with the remaining
  /// weight going to `final_value` (the game result in `player`'s
  /// perspective).
  pub(crate) fn td_values_to_vec<N: Float + Zero + One + Copy>(
    game: &ExampleGame,
    start: usize,
    player: Player,
    final_value: f64,
    td_values: &mut Vec<N>,
  ) {
    let initial_moves = game.moves.len() - game.visits.len();
    let area = (game.width * game.height) as f64;
    for lookahead in td_lookaheads(area) {
      let now_factor = 1.0 / (1.0 + lookahead);
      let mut weight_left = 1.0;
      let mut value = 0.0;
      for (i, visits) in game.visits.iter().enumerate().skip(start) {
        let weight = weight_left * now_factor;
        let sign = if game.moves[initial_moves + i].1 == player {
          1.0
        } else {
          -1.0
        };
        value += weight * visits.3 * sign;
        weight_left -= weight;
      }
      let value = value + weight_left * final_value;
      let win = (1.0 + value) / 2.0;
      td_values.push(N::from(win).unwrap());
      td_values.push(N::from(1.0 - win).unwrap());
    }
  }

  /// TD score targets for a position, from the perspective of the player to move
  /// there: the same exponentially weighted blend of the future turns as
  /// [`Self::td_values_to_vec`] makes of the win probability, made of the score
  /// in points, with the remaining weight going to `final_score`. `scores` holds
  /// the score at the position itself and at every turn after it, in points and
  /// already from that player's perspective.
  ///
  /// So a horizon says how the score stands that far out, and the shortest one
  /// is what the short-term score error head predicts the error of. The value
  /// targets blend what the searches thought at the time; there is no search
  /// estimate of the score to blend, so these are the scores the game really
  /// reached - which is what "the score turned out better than predicted" is
  /// supposed to mean anyway.
  pub(crate) fn td_scores_to_vec<N: Float + Zero + One + Copy>(
    area: f64,
    scores: &[f64],
    final_score: f64,
    td_scores: &mut Vec<N>,
  ) {
    for lookahead in td_lookaheads(area) {
      let now_factor = 1.0 / (1.0 + lookahead);
      let mut weight_left = 1.0;
      let mut score = 0.0;
      for &turn_score in scores {
        let weight = weight_left * now_factor;
        score += weight * turn_score;
        weight_left -= weight;
      }
      td_scores.push(N::from(score + weight_left * final_score).unwrap());
    }
  }

  fn values_to_vec<N: Float + Zero + One + Copy>(score: i32, komi_x_2: i32, values: &mut Vec<N>) {
    let score = score * 2 + komi_x_2;
    let scores = match score.cmp(&0) {
      Ordering::Less => [N::zero(), N::one()],
      Ordering::Equal => [N::one() / (N::one() + N::one()), N::one() / (N::one() + N::one())],
      Ordering::Greater => [N::one(), N::zero()],
    };
    values.extend_from_slice(&scores);
  }

  /// The examples in `range` as one batch, every board padded to the largest
  /// of them as rotated.
  fn batch<N: Float + Zero + One + Copy>(&self, range: Range<usize>, zobrist: Arc<Zobrist<u64>>) -> Batch<N> {
    let (width, height) = self.examples[range.clone()]
      .iter()
      .map(|example| {
        let game = &self.games[example.game];
        rotate_sizes(game.width, game.height, example.rotation)
      })
      .fold((0, 0), |(width, height), (w, h)| (width.max(w), height.max(h)));
    let mut inputs = Vec::<N>::with_capacity(range.len() * CHANNELS * height as usize * width as usize);
    let mut global = Vec::<N>::with_capacity(range.len() * GLOBAL_FEATURES);
    let mut policies = Vec::<N>::with_capacity(range.len() * height as usize * width as usize);
    let mut opponent_policies = Vec::<N>::with_capacity(range.len() * height as usize * width as usize);
    let mut values = Vec::<N>::with_capacity(range.len() * 2);
    let mut td_values = Vec::<N>::with_capacity(range.len() * TD_VALUES * 2);
    let mut td_scores = Vec::<N>::with_capacity(range.len() * TD_VALUES);
    let mut scores = Vec::<N>::with_capacity(range.len() * SCORE_ONE_HOT_SIZE);
    let mut captured = Vec::<N>::with_capacity(range.len() * 2 * height as usize * width as usize);
    let mut grounded = Vec::<N>::with_capacity(range.len() * 2 * height as usize * width as usize);
    let mut future = Vec::<N>::with_capacity(range.len() * FUTURE_POSITIONS * height as usize * width as usize);
    let mut moves_left = Vec::<N>::with_capacity(range.len());
    let mut q_values = Vec::<N>::with_capacity(range.len() * 3 * height as usize * width as usize);
    let mut outcome_weights = Vec::<N>::with_capacity(range.len());
    for example in self.examples.get(range.clone()).unwrap() {
      let game = &self.games[example.game];
      let mut field = Field::new(game.width, game.height, zobrist.clone());
      for &(pos, player) in game.moves.iter().take(example.position) {
        assert!(field.put_point(pos, player));
        field.update_grounded();
      }
      let player = game.moves[example.position].1;
      let (score, komi_x_2) = if player == Player::Red {
        (game.score, game.komi_x_2)
      } else {
        (-game.score, -game.komi_x_2)
      };
      let tactics = Tactics::new(&mut field, player);
      field_features_to_vec(
        &field,
        player,
        &tactics,
        width,
        height,
        example.rotation,
        example.history as usize,
        &mut inputs,
      );
      global_to_vec(&field, player, komi_x_2, &mut global);
      let initial_moves = game.moves.len() - game.visits.len();
      game.visits[example.position - initial_moves].policies_to_vec(
        width,
        height,
        game.width,
        game.height,
        example.rotation,
        &mut policies,
      );
      game.visits[example.position - initial_moves].q_values_to_vec(
        width,
        height,
        game.width,
        game.height,
        example.rotation,
        &mut q_values,
      );
      // The game's final position has no reply to learn from, so its opponent
      // policy target is all zeros: cross-entropy against a zero target
      // contributes nothing, and the row's weight for the renormalized soft
      // target is derived from this total mass. A uniform fallback would
      // instead train the opponent heads towards noise on the last row of
      // every game.
      match game.visits.get(example.position - initial_moves + 1) {
        Some(visits) => visits.policies_to_vec(
          width,
          height,
          game.width,
          game.height,
          example.rotation,
          &mut opponent_policies,
        ),
        None => opponent_policies.extend(iter::repeat_n(N::zero(), (width * height) as usize)),
      }
      if !game.played_out {
        // A side position: no game was played out from it, so its value is the
        // value of its own search - at every TD horizon too, which the blend
        // of the single search value with that same value as the result gives
        // - and the targets of the game's end are left to the zero weight.
        let value = game.visits[example.position - initial_moves].3;
        let win = (1.0 + value) / 2.0;
        values.push(N::from(win).unwrap());
        values.push(N::from(1.0 - win).unwrap());
        Self::td_values_to_vec::<N>(game, example.position - initial_moves, player, value, &mut td_values);
        td_scores.extend(iter::repeat_n(N::zero(), TD_VALUES));
        scores.extend(iter::repeat_n(N::zero(), SCORE_ONE_HOT_SIZE));
        captured.extend(iter::repeat_n(N::zero(), 2 * (width * height) as usize));
        grounded.extend(iter::repeat_n(N::zero(), 2 * (width * height) as usize));
        future.extend(iter::repeat_n(N::zero(), FUTURE_POSITIONS * (width * height) as usize));
        moves_left.push(N::zero());
        outcome_weights.push(N::zero());
        continue;
      }
      Self::values_to_vec::<N>(score, komi_x_2, &mut values);
      Self::td_values_to_vec::<N>(
        game,
        example.position - initial_moves,
        player,
        f64::from((score * 2 + komi_x_2).signum()),
        &mut td_values,
      );
      score_one_hot_to_vec(score, komi_x_2, &mut scores);
      // Replay the rest of the game to get the captured cells and the grounded
      // dots at the terminal state and the future positions on the way there,
      // collecting the score the game stood at on every turn from this
      // position on for the TD score targets.
      let komi = f64::from(komi_x_2) / 2.0;
      let mut future_positions = FUTURE_POSITION_MOVES.iter().peekable();
      let mut turn_scores = Vec::with_capacity(game.moves.len() - example.position);
      for (i, &(pos, move_player)) in game.moves.iter().skip(example.position).enumerate() {
        while future_positions.next_if(|&&moves| moves == i).is_some() {
          future_features_to_vec(&field, player, width, height, example.rotation, &mut future);
        }
        turn_scores.push(f64::from(field.score(player)) + komi);
        assert!(field.put_point(pos, move_player));
        field.update_grounded();
      }
      for _ in future_positions {
        future_features_to_vec(&field, player, width, height, example.rotation, &mut future);
      }
      Self::td_scores_to_vec::<N>(
        f64::from(game.width * game.height),
        &turn_scores,
        f64::from(score) + komi,
        &mut td_scores,
      );
      captured_features_to_vec(&field, player, width, height, example.rotation, &mut captured);
      grounded_features_to_vec(&field, player, width, height, example.rotation, &mut grounded);
      let typical = typical_game_length(f64::from(game.width * game.height));
      moves_left.push(N::from((game.moves.len() - example.position) as f64 / typical).unwrap());
      outcome_weights.push(N::one());
    }
    Batch {
      inputs: Array::from(inputs)
        .into_shape_with_order((range.len(), CHANNELS, height as usize, width as usize))
        .unwrap(),
      global: Array::from(global)
        .into_shape_with_order((range.len(), GLOBAL_FEATURES))
        .unwrap(),
      policies: Array::from(policies)
        .into_shape_with_order((range.len(), height as usize, width as usize))
        .unwrap(),
      opponent_policies: Array::from(opponent_policies)
        .into_shape_with_order((range.len(), height as usize, width as usize))
        .unwrap(),
      values: Array::from(values).into_shape_with_order((range.len(), 2)).unwrap(),
      td_values: Array::from(td_values)
        .into_shape_with_order((range.len(), TD_VALUES, 2))
        .unwrap(),
      td_scores: Array::from(td_scores)
        .into_shape_with_order((range.len(), TD_VALUES))
        .unwrap(),
      scores: Array::from(scores)
        .into_shape_with_order((range.len(), SCORE_ONE_HOT_SIZE))
        .unwrap(),
      captured: Array::from(captured)
        .into_shape_with_order((range.len(), 2, height as usize, width as usize))
        .unwrap(),
      grounded: Array::from(grounded)
        .into_shape_with_order((range.len(), 2, height as usize, width as usize))
        .unwrap(),
      future: Array::from(future)
        .into_shape_with_order((range.len(), FUTURE_POSITIONS, height as usize, width as usize))
        .unwrap(),
      moves_left: Array::from(moves_left),
      q_values: Array::from(q_values)
        .into_shape_with_order((range.len(), 3, height as usize, width as usize))
        .unwrap(),
      outcome_weights: Array::from(outcome_weights),
    }
  }

  /// The examples in batches of `size`, in order, each padded only to the
  /// largest board in it - see [`Self::group_by_size`] for an order that keeps
  /// that padding small.
  pub fn batches<N: Float + Zero + One + Copy>(
    &self,
    zobrist: Arc<Zobrist<u64>>,
    size: usize,
  ) -> impl Iterator<Item = Batch<N>> + '_ {
    (0..self.batches_count(size))
      .map(move |i| self.batch::<N>(i * size..((i + 1) * size).min(self.len()), zobrist.clone()))
  }
}
