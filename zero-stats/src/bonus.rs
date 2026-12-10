//! What the search's length bonus does to the moves self-play would choose:
//! every sampled position is searched twice with the same net, once as is and
//! once with the net's moves-left output hidden, which turns the bonus off and
//! nothing else. The two move distributions self-play would sample from are
//! compared, and every move either could play is judged by the net on the
//! position after it: the game length it predicts and the value.

use crate::common::{Game, Table, fmt, mean, percent};
use anyhow::{Result, anyhow};
use burn::tensor::{DeviceConfig, FloatDType};
use ndarray::{Array1, Array2, Array3, Array4};
use oppai_field::{
  field::{Field, Pos},
  player::Player,
};
use oppai_zero::{
  field_features::{CHANNELS, GLOBAL_FEATURES, HISTORY_CHANNELS, field_features_to_vec, global_to_vec},
  game_length::typical_game_length,
  mcgs::{Params, Search},
  model::Model,
  tactics::Tactics,
};
use oppai_zero_burn::model::{Model as BurnModel, ModelConfig, Predictor};
use rand::{SeedableRng, rngs::SmallRng, seq::SliceRandom};
use std::path::PathBuf;

pub struct BonusParams {
  pub device: String,
  pub config: PathBuf,
  pub model: PathBuf,
  pub games: Vec<Game>,
  pub positions: usize,
  pub visits: u32,
  pub readouts: usize,
  pub half: bool,
  /// Overrides of the self-play bonus weights and scale, for all three
  /// searches alike.
  pub finish_bonus_factor: Option<f64>,
  pub draw_bonus_factor: Option<f64>,
  pub length_bonus_scale: Option<f64>,
}

impl BonusParams {
  fn search_params(&self) -> Params {
    let default = Params::SELF_PLAY;
    Params {
      readouts: self.readouts,
      finish_bonus_factor: self.finish_bonus_factor.unwrap_or(default.finish_bonus_factor),
      draw_bonus_factor: self.draw_bonus_factor.unwrap_or(default.draw_bonus_factor),
      length_bonus_scale: self.length_bonus_scale.unwrap_or(default.length_bonus_scale),
      ..default
    }
  }
}

/// The temperature self-play draws its moves with once past the opening.
const TEMPERATURE: f64 = 0.15;

/// The net with its moves-left output hidden from the search.
struct NoLengths<'a>(&'a Predictor);

impl Model<f32> for NoLengths<'_> {
  type E = <Predictor as Model<f32>>::E;

  fn predicts_uncertainty(&self) -> bool {
    self.0.predicts_uncertainty()
  }

  fn predicts_moves_left(&self) -> bool {
    false
  }

  async fn predict(
    &self,
    inputs: Array4<f32>,
    global: Array2<f32>,
    optimism: Array1<f32>,
  ) -> Result<(Array3<f32>, Array2<f32>), Self::E> {
    self.0.predict(inputs, global, optimism).await
  }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
  Winner,
  Loser,
  Draw,
}

const KINDS: [(Kind, &str); 3] = [
  (Kind::Winner, "winner to move (value >= 0.9)"),
  (Kind::Loser, "loser to move (value <= -0.9)"),
  (Kind::Draw, "drawn game, 2nd half, |value| < 0.3"),
];

struct Sample<'a> {
  game: &'a Game,
  /// The number of moves played before the position.
  at: usize,
}

/// One position's result.
#[derive(Default)]
struct Outcome {
  same_top: bool,
  /// Total variation distance between the two move distributions.
  tv: f64,
  /// Expected predicted total game length after the move, in moves, with and
  /// without the bonus.
  length_on: f64,
  length_off: f64,
  /// Expected value of the move for the mover, by the net on the position
  /// after it, with and without.
  value_on: f64,
  value_off: f64,
  /// Probability of a move that ends the game, with and without.
  ends_on: f64,
  ends_off: f64,
  /// The same for a second search without the bonus under another seed: the
  /// noise floor of the comparison.
  control_same_top: bool,
  control_tv: f64,
  length_control: f64,
  /// Spread of the predicted lengths over the moves either could play: the
  /// largest minus the smallest, in moves.
  spread: f64,
}

fn probabilities(weights: &[(Pos, f32)]) -> Vec<(Pos, f64)> {
  let max = weights.iter().map(|&(_, w)| f64::from(w)).fold(0.0, f64::max);
  if max <= 0.0 {
    return Vec::new();
  }
  let raw: Vec<(Pos, f64)> = weights
    .iter()
    .filter(|&&(_, w)| w > 0.0)
    .map(|&(pos, w)| (pos, (f64::from(w) / max).powf(1.0 / TEMPERATURE)))
    .collect();
  let sum: f64 = raw.iter().map(|&(_, p)| p).sum();
  raw.into_iter().map(|(pos, p)| (pos, p / sum)).collect()
}

fn features(field: &Field, player: Player, komi_x_2: i32, inputs: &mut Vec<f32>, global: &mut Vec<f32>) {
  let mut field = field.clone();
  let tactics = Tactics::new(&mut field, player);
  field_features_to_vec::<f32>(
    &field,
    player,
    &tactics,
    field.width(),
    field.height(),
    0,
    HISTORY_CHANNELS,
    inputs,
  );
  global_to_vec::<f32>(&field, player, komi_x_2, global);
}

async fn search<M: Model<f32>>(
  model: &M,
  field: &Field,
  player: Player,
  komi_x_2: i32,
  visits: u32,
  params: Params,
  seed: u64,
) -> Result<Vec<(Pos, f64)>, M::E> {
  let mut search = Search::new(params);
  let mut field = field.clone();
  let mut rng = SmallRng::seed_from_u64(seed);
  loop {
    search.mcgs(&mut field, player, model, komi_x_2, &mut rng).await?;
    if search.root_visits() >= u64::from(visits) {
      break;
    }
  }
  Ok(probabilities(&search.pruned_weights().collect::<Vec<_>>()))
}

fn measure(predictor: &Predictor, sample: &Sample, params: &BonusParams, seed: u64) -> Result<Outcome> {
  let game = sample.game;
  let mut field = game.field();
  for &(pos, player) in &game.moves[..sample.at] {
    assert!(field.put_point(pos, player));
    field.update_grounded();
  }
  let player = game.moves[sample.at].1;
  let komi_x_2 = if player == Player::Red {
    game.komi_x_2
  } else {
    -game.komi_x_2
  };
  let on = futures::executor::block_on(search(
    predictor,
    &field,
    player,
    komi_x_2,
    params.visits,
    params.search_params(),
    seed,
  ))
  .map_err(|e| anyhow!("search failed: {e:?}"))?;
  let off = futures::executor::block_on(search(
    &NoLengths(predictor),
    &field,
    player,
    komi_x_2,
    params.visits,
    params.search_params(),
    seed,
  ))
  .map_err(|e| anyhow!("search failed: {e:?}"))?;
  let control = futures::executor::block_on(search(
    &NoLengths(predictor),
    &field,
    player,
    komi_x_2,
    params.visits,
    params.search_params(),
    seed + 1_000_000,
  ))
  .map_err(|e| anyhow!("search failed: {e:?}"))?;

  let mut moves: Vec<Pos> = on.iter().chain(&off).chain(&control).map(|&(pos, _)| pos).collect();
  moves.sort_unstable();
  moves.dedup();
  if moves.is_empty() {
    return Err(anyhow!("no move to play"));
  }
  let typical = typical_game_length(f64::from(field.width() * field.height()));
  // The position after every move: its predicted total length and the value
  // for the mover, exact when the move ends the game.
  let mut judged = vec![(0.0, 0.0, false); moves.len()];
  let mut pending = Vec::new();
  let mut inputs = Vec::new();
  let mut global = Vec::new();
  for (i, &pos) in moves.iter().enumerate() {
    let mut child = field.clone();
    assert!(child.put_point(pos, player));
    child.update_grounded();
    let length = child.moves_count() as f64;
    if child.is_game_over(game.komi_x_2) {
      let score_x_2 = child.score(player) * 2 + komi_x_2;
      judged[i] = (length, f64::from(score_x_2.signum()), true);
    } else {
      features(&child, player.next(), -komi_x_2, &mut inputs, &mut global);
      pending.push((i, length));
    }
  }
  if !pending.is_empty() {
    let n = pending.len();
    let (width, height) = (field.width() as usize, field.height() as usize);
    let inputs = Array4::from_shape_vec((n, CHANNELS, height, width), inputs)?;
    let global = Array2::from_shape_vec((n, GLOBAL_FEATURES), global)?;
    let (_, values) = futures::executor::block_on(predictor.predict(inputs, global, Array1::zeros(n)))
      .map_err(|e| anyhow!("prediction failed: {e:?}"))?;
    for (row, &(i, length)) in pending.iter().enumerate() {
      let value = f64::from(values[(row, 1)] - values[(row, 0)]);
      judged[i] = (length + f64::from(values[(row, 5)]) * typical, value, false);
    }
  }
  let index = |pos: Pos| moves.binary_search(&pos).unwrap();
  let expect = |dist: &[(Pos, f64)], f: &dyn Fn((f64, f64, bool)) -> f64| -> f64 {
    dist.iter().map(|&(pos, p)| p * f(judged[index(pos)])).sum()
  };
  let top = |dist: &[(Pos, f64)]| dist.iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|&(pos, _)| pos);
  let prob = |dist: &[(Pos, f64)], pos: Pos| dist.iter().find(|&&(p, _)| p == pos).map_or(0.0, |&(_, p)| p);
  let tv = |a: &[(Pos, f64)], b: &[(Pos, f64)]| {
    moves
      .iter()
      .map(|&pos| (prob(a, pos) - prob(b, pos)).abs())
      .sum::<f64>()
      / 2.0
  };
  let lengths = judged.iter().map(|j| j.0);
  let spread = lengths.clone().fold(f64::NEG_INFINITY, f64::max) - lengths.fold(f64::INFINITY, f64::min);
  Ok(Outcome {
    same_top: top(&on) == top(&off),
    tv: tv(&on, &off),
    control_same_top: top(&control) == top(&off),
    control_tv: tv(&control, &off),
    length_control: expect(&control, &|j| j.0),
    length_on: expect(&on, &|j| j.0),
    length_off: expect(&off, &|j| j.0),
    value_on: expect(&on, &|j| j.1),
    value_off: expect(&off, &|j| j.1),
    ends_on: expect(&on, &|j| f64::from(u8::from(j.2))),
    ends_off: expect(&off, &|j| f64::from(u8::from(j.2))),
    spread,
  })
}

fn samples<'a>(games: &'a [Game], positions: usize, rng: &mut SmallRng) -> Vec<(Kind, Vec<Sample<'a>>)> {
  let mut by_kind: Vec<(Kind, Vec<Sample>)> = KINDS.iter().map(|&(kind, _)| (kind, Vec::new())).collect();
  for game in games {
    let final_score_x_2 = game.final_field().score(Player::Red) * 2 + game.komi_x_2;
    let initial = game.moves.len() - game.red_values.len();
    for (j, &red_value) in game.red_values.iter().enumerate() {
      let at = initial + j;
      let player = game.moves[at].1;
      let value = if player == Player::Red { red_value } else { -red_value };
      let kind = if final_score_x_2 == 0 {
        (at * 2 >= game.moves.len() && value.abs() < 0.3).then_some(Kind::Draw)
      } else if value >= 0.9 {
        Some(Kind::Winner)
      } else if value <= -0.9 {
        Some(Kind::Loser)
      } else {
        None
      };
      if let Some(kind) = kind {
        let list = &mut by_kind.iter_mut().find(|(k, _)| *k == kind).unwrap().1;
        list.push(Sample { game, at });
      }
    }
  }
  for (_, list) in &mut by_kind {
    list.shuffle(rng);
    list.truncate(positions);
  }
  by_kind
}

/// Mean and standard error.
fn mean_se(xs: &[f64]) -> String {
  let m = mean(xs).unwrap_or(0.0);
  let n = xs.len() as f64;
  let var = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
  format!("{:+.2} ± {:.2}", m, (var / n).sqrt())
}

pub fn run(params: BonusParams) -> Result<()> {
  let mut device = oppai_zero_burn::device::parse_device(&params.device)?;
  if params.half {
    device
      .configure(DeviceConfig::default().float_dtype(FloatDType::F16))
      .map_err(|e| anyhow!("configuring the device: {e:?}"))?;
  }
  let config = ModelConfig::from_file(&params.config)?;
  let model = BurnModel::load(&device, &config, &params.model).map_err(|e| anyhow!("loading model: {e:?}"))?;
  let predictor = Predictor { model, device };
  let mut rng = SmallRng::seed_from_u64(11);
  let by_kind = samples(&params.games, params.positions, &mut rng);

  let mut table = Table::new(
    &format!(
      "The search with and without the length bonus (finish {}, draw {}, scale {}), {} visits, readouts {}, moves drawn at temperature {}: \
       how often the top move agrees, the total variation distance of the move distributions, and what the moves \
       lead to by the net (expected predicted total game length in moves, value for the mover, probability of \
       ending the game now); on minus off, mean ± standard error. Control: a second search without the bonus under another seed, against the first, the noise floor. Spread: the largest minus the smallest \
       predicted length over the candidate moves",
      params.search_params().finish_bonus_factor,
      params.search_params().draw_bonus_factor,
      params.search_params().length_bonus_scale,
      params.visits,
      params.readouts,
      TEMPERATURE
    ),
    &[
      "positions",
      "n",
      "same top (control)",
      "TV (control)",
      "length on / off",
      "Δ length",
      "Δ length control",
      "Δ value",
      "ends now on / off",
      "spread (median)",
    ],
  );
  let mut seed = 0;
  for (kind, list) in &by_kind {
    let mut outcomes = Vec::new();
    for sample in list {
      seed += 1;
      match measure(&predictor, sample, &params, seed) {
        Ok(outcome) => outcomes.push(outcome),
        Err(e) => log::warn!("skipping a position: {e}"),
      }
    }
    if outcomes.is_empty() {
      continue;
    }
    let get = |f: fn(&Outcome) -> f64| outcomes.iter().map(f).collect::<Vec<_>>();
    let mut spread = get(|o| o.spread);
    spread.sort_by(f64::total_cmp);
    table.row(vec![
      KINDS.iter().find(|(k, _)| k == kind).unwrap().1.to_string(),
      outcomes.len().to_string(),
      format!(
        "{} ({})",
        percent(outcomes.iter().filter(|o| o.same_top).count(), outcomes.len()),
        percent(outcomes.iter().filter(|o| o.control_same_top).count(), outcomes.len())
      ),
      format!(
        "{} ({})",
        fmt(mean(&get(|o| o.tv)), 3),
        fmt(mean(&get(|o| o.control_tv)), 3)
      ),
      format!(
        "{} / {}",
        fmt(mean(&get(|o| o.length_on)), 1),
        fmt(mean(&get(|o| o.length_off)), 1)
      ),
      mean_se(&get(|o| o.length_on - o.length_off)),
      mean_se(&get(|o| o.length_control - o.length_off)),
      format!("{:+.4}", mean(&get(|o| o.value_on - o.value_off)).unwrap()),
      format!(
        "{:.3} / {:.3}",
        mean(&get(|o| o.ends_on)).unwrap(),
        mean(&get(|o| o.ends_off)).unwrap()
      ),
      fmt(Some(spread[spread.len() / 2]), 1),
    ]);
  }
  table.print();
  Ok(())
}
