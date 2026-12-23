//! What a network makes of one recorded game, position by position: its value,
//! score and policy, the single-dot captures the opponent threatens and how
//! many dots each would take, and how much the captured head expects to lose.
//! Optionally runs the search at chosen positions, to tell what the net misses
//! from what the search misses too.

use crate::common::read_games;
use anyhow::{Result, anyhow};
use burn::tensor::{DeviceConfig, FloatDType};
use ndarray::{Array1, Array2, Array4, s};
use oppai_field::{
  field::{Field, Pos},
  player::Player,
};
use oppai_zero::{
  field_features::{CHANNELS, GLOBAL_FEATURES, HISTORY_CHANNELS, field_features_to_vec, global_to_vec},
  mcgs::{Params, Search},
  model::Model,
  tactics::Tactics,
};
use oppai_zero_burn::model::{Model as BurnModel, ModelConfig, Predictor};
use rand::{SeedableRng, rngs::SmallRng};
use std::path::PathBuf;

pub struct AnalyzeParams {
  pub device: String,
  pub config: PathBuf,
  pub model: PathBuf,
  pub game: PathBuf,
  pub from: usize,
  pub search_at: Vec<usize>,
  pub visits: u32,
  /// Whether to evaluate in half precision, as self-play does.
  pub half: bool,
}

/// The SGF coordinate of a cell: `a`-`z` then `A`-`Z`.
fn sgf_coord(field: &Field, pos: Pos) -> String {
  let c = |v: u32| {
    if v < 26 {
      (b'a' + v as u8) as char
    } else {
      (b'A' + (v - 26) as u8) as char
    }
  };
  let (x, y) = field.to_xy(pos);
  format!("{}{}", c(x), c(y))
}

fn name(player: Player) -> &'static str {
  match player {
    Player::Red => "W",
    Player::Black => "B",
  }
}

/// The dots `player` captures by putting a dot at `pos`.
fn captures_by(field: &mut Field, pos: Pos, player: Player) -> i32 {
  let before = field.captured_count(player);
  if !field.put_point(pos, player) {
    return 0;
  }
  let gained = field.captured_count(player) - before;
  field.undo();
  gained
}

pub fn run(params: AnalyzeParams) -> Result<()> {
  let mut device = oppai_zero_burn::device::parse_device(&params.device)?;
  if params.half {
    device
      .configure(DeviceConfig::default().float_dtype(FloatDType::F16))
      .map_err(|e| anyhow!("configuring the device: {e:?}"))?;
  }
  let config = ModelConfig::from_file(&params.config)?;
  let model = BurnModel::load(&device, &config, &params.model).map_err(|e| anyhow!("loading model: {e:?}"))?;
  let predictor = Predictor { model, device };
  let game = read_games(&params.game, Some(1))?
    .pop()
    .ok_or_else(|| anyhow!("no game in {}", params.game.display()))?;
  let (width, height) = (game.width, game.height);
  let final_field = game.final_field();
  println!(
    "{}x{}, {} moves, komi {}, final score W {} (captured W {} B {})",
    width,
    height,
    game.moves.len(),
    game.komi_x_2 as f64 / 2.0,
    final_field.score(Player::Red),
    final_field.captured_count(Player::Red),
    final_field.captured_count(Player::Black),
  );
  println!(
    "move: who is to move, the move played and its prior; the net's top move; value and score for the player to move;\n\
     threats: the opponent's single-dot captures with the dots each takes; prior on them;\n\
     E[lost]: cells the captured head expects the opponent to hold at the end, against how many it does"
  );
  let mut field = game.field();
  let mut rng = SmallRng::seed_from_u64(7);
  let length = game.moves.len();
  for i in 0..=length {
    let player = if i < length {
      game.moves[i].1
    } else {
      game.moves[length - 1].1.next()
    };
    if i >= params.from {
      let komi_x_2 = if player == Player::Red {
        game.komi_x_2
      } else {
        -game.komi_x_2
      };
      let tactics = Tactics::new(&mut field, player);
      let mut features = Vec::new();
      let mut global = Vec::new();
      field_features_to_vec::<f32>(
        &field,
        player,
        &tactics,
        width,
        height,
        0,
        HISTORY_CHANNELS,
        &mut features,
      );
      global_to_vec::<f32>(&field, player, komi_x_2, &mut global);
      let inputs = Array4::from_shape_vec((1, CHANNELS, height as usize, width as usize), features)?;
      let global = Array2::from_shape_vec((1, GLOBAL_FEATURES), global)?;
      let (policies, values) =
        futures::executor::block_on(predictor.predict(inputs.clone(), global.clone(), Array1::zeros(1)))
          .map_err(|e| anyhow!("prediction failed: {e:?}"))?;
      let ahead = predictor
        .predict_board_ahead(inputs, global)
        .map_err(|e| anyhow!("prediction failed: {e:?}"))?;
      let mut top = (0, 0.0f32);
      for y in 0..height {
        for x in 0..width {
          let p = policies[(0, y as usize, x as usize)];
          if p > top.1 {
            top = (field.to_pos(x, y), p);
          }
        }
      }
      let mut threats = Vec::new();
      let mut threat_prior = 0.0;
      for y in 0..height {
        for x in 0..width {
          let pos = field.to_pos(x, y);
          if tactics.plane(1, pos) {
            threat_prior += policies[(0, y as usize, x as usize)];
            let dots = captures_by(&mut field, pos, player.next());
            threats.push((dots, sgf_coord(&field, pos)));
          }
        }
      }
      let prior = |pos: Pos| {
        let (x, y) = field.to_xy(pos);
        policies[(0, y as usize, x as usize)]
      };
      threats.sort_by_key(|a| std::cmp::Reverse(a.0));
      let lost_expected: f32 = ahead.slice(s![0, 1, .., ..]).sum();
      let lost_final = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .filter(|&(x, y)| {
          let cell = final_field.cell(final_field.to_pos(x, y));
          cell.is_captured() && cell.is_owner(player.next())
        })
        .count();
      let played = if i < length {
        let pos = game.moves[i].0;
        format!("{} {:.3}", sgf_coord(&field, pos), prior(pos))
      } else {
        "end".to_string()
      };
      let threats_text: Vec<String> = threats.iter().take(4).map(|(d, c)| format!("{c}:{d}")).collect();
      println!(
        "{:3} {} {:9}  top {} {:.3}  v {:+.3} d {:.3} s {:+6.1}  threats [{}] {:.3}  E[lost] {:.0}/{}",
        i,
        name(player),
        played,
        sgf_coord(&field, top.0),
        top.1,
        values[(0, 0)] - values[(0, 1)],
        values[(0, 4)],
        values[(0, 3)],
        threats_text.join(" "),
        threat_prior,
        lost_expected,
        lost_final,
      );
      if params.search_at.contains(&i) {
        let mut search = Search::new(Params::PLAY);
        let mut search_field = field.clone();
        for _ in 0..params.visits {
          futures::executor::block_on(search.mcgs(&mut search_field, player, &predictor, komi_x_2, &mut rng))
            .map_err(|e| anyhow!("search failed: {e:?}"))?;
        }
        let mut children: Vec<_> = search.q_values().collect();
        children.sort_by(|a, b| b.1.total_cmp(&a.1));
        let text: Vec<String> = children
          .iter()
          .take(6)
          .map(|(pos, w, q, sc)| format!("{}:{:.0} q{:+.2} s{:+.1}", sgf_coord(&field, *pos), w, q, sc))
          .collect();
        println!(
          "      search {} visits: winloss {:+.3}, best {}; {}",
          search.root_visits(),
          search.winloss(),
          search
            .best_move()
            .map_or("-".to_string(), |p| sgf_coord(&field, p.get())),
          text.join("  ")
        );
      }
    }
    if i < length {
      let (pos, player) = game.moves[i];
      assert!(field.put_point(pos, player));
      field.update_grounded();
    }
  }
  Ok(())
}
