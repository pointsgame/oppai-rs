#![recursion_limit = "256"]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::cognitive_complexity)]

use anyhow::{Result, anyhow};
use burn::{
  module::Module,
  store::ModuleRecord,
  tensor::{Bytes, Device, DeviceConfig, FloatDType},
};
use futures::{StreamExt, channel::mpsc};
use oppai_ai::{ai::AI, analysis::Analysis};
use oppai_ais::{
  oppai::{Config as AIConfig, InConfidence, Oppai, Solver},
  time_limited_ai::TimeLimitedAI,
};
use oppai_field::{field::Field, player::Player};
use oppai_patterns::patterns::Patterns;
use oppai_protocol::{Constraint, Coords, Move, Request, Response};
use oppai_zero_burn::model::{Model as BurnModel, ModelConfig, Predictor};
use rand::{make_rng, rngs::SmallRng};
use std::sync::Arc;
use wasm_bindgen::prelude::*;
use web_sys::{DedicatedWorkerGlobalScope, MessageEvent};

fn load_predictor(device: Device, config: &ModelConfig, model_bytes: &[u8]) -> Result<Predictor> {
  let record = ModuleRecord::from_bytes(Bytes::from_bytes_vec(model_bytes.to_vec()))?.cast_to_module_dtype();
  let model = BurnModel::new(&device, config).try_load_record(record)?;
  Ok(Predictor { model, device })
}

/// Komi multiplied by 2 that the AI gets on top of the requested one, whichever
/// side it plays. Half a point against it makes a draw a loss for it, so it
/// plays for a win.
const AI_KOMI_X_2: i32 = -1;

struct State {
  field: Field,
  rng: SmallRng,
  oppai: Oppai<f32, Predictor>,
  /// The requested komi multiplied by 2 from Red's perspective.
  komi_x_2: i32,
}

impl State {
  /// Applies [`AI_KOMI_X_2`] to `player`, the side the AI is to move for.
  fn set_ai_player(&mut self, player: Player) {
    let ai_komi_x_2 = match player {
      Player::Red => AI_KOMI_X_2,
      Player::Black => -AI_KOMI_X_2,
    };
    self.oppai.set_komi_x_2(self.komi_x_2 + ai_komi_x_2);
  }
}

async fn download_bytes(url: &str) -> Result<Vec<u8>> {
  let bytes = reqwest::get(url).await?.bytes().await?;
  Ok(bytes.to_vec())
}

async fn download_config(url: &str) -> Result<ModelConfig> {
  Ok(reqwest::get(url).await?.json().await?)
}

async fn handle(
  state_option: &mut Option<State>,
  patterns: &Arc<Patterns>,
  request: Request,
  config: &ModelConfig,
  model_bytes: &[u8],
  device: &Device,
) -> Result<Option<Response>> {
  Ok(Some(match request {
    Request::Init {
      width,
      height,
      komi_x_2,
    } => {
      let predictor = load_predictor(device.clone(), config, model_bytes)?;
      let mut rng = make_rng::<SmallRng>();
      let config = AIConfig {
        solver: Solver::ZeroPolicy,
        ..AIConfig::default()
      };
      *state_option = Some(State {
        field: Field::new_from_rng(width, height, &mut rng),
        rng,
        oppai: Oppai::new(width, height, config, patterns.clone(), predictor),
        komi_x_2,
      });
      Response::Init
    }
    Request::PutPoint { coords, player } => {
      let state = state_option.as_mut().ok_or(anyhow!("Not initialized"))?;
      let pos = state.field.to_pos(coords.x, coords.y);
      let put = state.field.put_point(pos, player);
      if put {
        state.field.update_grounded();
      }
      Response::PutPoint { put }
    }
    Request::Undo => {
      let state = state_option.as_mut().ok_or(anyhow!("Not initialized"))?;
      let undone = state.field.undo();
      Response::Undo { undone }
    }
    Request::Analyze {
      player,
      constraint: Constraint::Time(time),
    } => {
      let state = state_option.as_mut().ok_or(anyhow!("Not initialized"))?;
      state.set_ai_player(player);
      let mut oppai = TimeLimitedAI(time, &mut state.oppai);
      let analysis = oppai
        .analyze(&mut state.rng, &mut state.field, player, None, &|| false)
        .await;
      let mut moves: Vec<Move> = analysis
        .moves()
        .map(|(pos, weight)| Move {
          coords: Coords {
            x: state.field.to_x(pos),
            y: state.field.to_y(pos),
          },
          weight: weight.to_f64().unwrap_or_default(),
        })
        .collect();
      moves.sort_unstable_by(|a, b| b.weight.partial_cmp(&a.weight).unwrap_or(std::cmp::Ordering::Equal));
      Response::Analyze { moves }
    }
    Request::Analyze {
      player,
      constraint: Constraint::Complexity(complexity),
    } => {
      let state = state_option.as_mut().ok_or(anyhow!("Not initialized"))?;
      state.set_ai_player(player);
      let confidence = InConfidence {
        minimax_depth: (8.0 * complexity).round() as u32,
        wide_minimax_depth: (4.0 * complexity).round() as u32,
        uct_iterations: (100_000.0 * complexity).round() as u32,
        zero_iterations: (1_000.0 * complexity).round() as u32,
      };
      let analysis = state
        .oppai
        .analyze(&mut state.rng, &mut state.field, player, Some(confidence), &|| false)
        .await;
      let mut moves: Vec<Move> = analysis
        .moves()
        .map(|(pos, weight)| Move {
          coords: Coords {
            x: state.field.to_x(pos),
            y: state.field.to_y(pos),
          },
          weight: weight.to_f64().unwrap_or_default(),
        })
        .collect();
      moves.sort_unstable_by(|a, b| b.weight.partial_cmp(&a.weight).unwrap_or(std::cmp::Ordering::Equal));
      Response::Analyze { moves }
    }
    // Requests are processed one at a time, so by the time this one is
    // handled there is no analysis running to stop.
    Request::Stop => return Ok(None),
  }))
}

async fn process(
  scope: &DedicatedWorkerGlobalScope,
  state: &mut Option<State>,
  patterns: &Arc<Patterns>,
  config: &ModelConfig,
  model_bytes: &[u8],
  message: String,
  device: &Device,
) {
  let result = match serde_json::from_str(&message) {
    Ok(request) => handle(state, patterns, request, config, model_bytes, device).await,
    Err(error) => Err(anyhow::Error::from(error)),
  };
  let result = result.and_then(|response| {
    response
      .map(|response| serde_json::to_string(&response))
      .transpose()
      .map_err(anyhow::Error::from)
  });
  match result {
    Ok(Some(response)) => scope.post_message(&JsValue::from_str(&response)).unwrap(),
    Ok(None) => {}
    Err(error) => web_sys::console::error_1(&error.to_string().into()),
  }
}

unsafe extern "C" {
  /// Runs the static constructors of the module, synthesized by the linker.
  fn __wasm_call_ctors();
}

#[wasm_bindgen(start)]
pub fn run() {
  // The GPU backend registers its operations in static constructors. Unless
  // something calls them explicitly, the linker makes every exported function
  // run all of them first - including the ones wasm-bindgen calls for every JS
  // object it passes, which takes far longer than evaluating the network.
  // SAFETY: this is the first thing the module runs, and it runs once.
  unsafe { __wasm_call_ctors() };

  console_error_panic_hook::set_once();
  wasm_logger::init(wasm_logger::Config::default());

  log::info!("Initializing OpPAI worker");

  let scope = DedicatedWorkerGlobalScope::from(JsValue::from(js_sys::global()));

  // Messages arriving before the model is downloaded are buffered in the
  // channel and processed strictly in order by the single consumer task below.
  let (sender, mut receiver) = mpsc::unbounded();

  let callback = Closure::<dyn FnMut(MessageEvent)>::new(move |event: MessageEvent| {
    let Some(message) = event.data().as_string() else {
      web_sys::console::error_1(&"Expected a string message".into());
      return;
    };
    let _ = sender.unbounded_send(message);
  });
  scope.set_onmessage(Some(callback.as_ref().unchecked_ref()));
  callback.forget();

  wasm_bindgen_futures::spawn_local(async move {
    // WebGPU where the browser offers it, the CPU otherwise - or when the GPU
    // fails to come up.
    let (mut device, gpu) = if scope.navigator().gpu().is_object() {
      match Device::wgpu_options().init_async().await {
        Ok(device) => (device, true),
        Err(error) => {
          web_sys::console::error_1(&format!("Failed to initialize WebGPU: {}", error).into());
          (Device::flex(), false)
        }
      }
    } else {
      (Device::flex(), false)
    };
    // Half precision where the GPU supports it, as it's often many times
    // faster there; the CPU gains nothing from it. It has to be set before
    // the model is loaded, so that its weights are converted too.
    if gpu && device.supports_dtype(FloatDType::F16) {
      match device.configure(DeviceConfig::default().float_dtype(FloatDType::F16)) {
        Ok(()) => log::info!("Evaluating the network in half precision"),
        Err(error) => web_sys::console::error_1(&format!("Failed to switch to half precision: {}", error).into()),
      }
    }

    let (config, model_bytes) = futures::future::join(
      download_config("https://kropki.org/model.json"),
      download_bytes("https://kropki.org/model.bpk"),
    )
    .await;
    let config = match config {
      Ok(config) => config,
      Err(error) => {
        web_sys::console::error_1(&format!("Failed to download the model config: {}", error).into());
        return;
      }
    };
    let model_bytes = match model_bytes {
      Ok(model_bytes) => model_bytes,
      Err(error) => {
        web_sys::console::error_1(&format!("Failed to download the model: {}", error).into());
        return;
      }
    };
    log::info!("Model is loaded");

    let patterns = Arc::new(Patterns::default());
    let mut state = None;
    while let Some(message) = receiver.next().await {
      process(&scope, &mut state, &patterns, &config, &model_bytes, message, &device).await;
    }
  });
}
