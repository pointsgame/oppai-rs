//! The AI runs on its own thread, so the connection keeps being served while
//! it thinks: the server drops connections that don't read their messages.

use anyhow::Result;
use burn::{
  module::Module,
  tensor::{DeviceConfig, FloatDType},
};
use either::Either;
use oppai_ai::{ai::AI, analysis::Analysis};
use oppai_ais::{
  oppai::{Config as AIConfig, Oppai},
  time_limited_ai::TimeLimitedAI,
};
use oppai_field::{field::Field, player::Player};
use oppai_patterns::patterns::Patterns;
use oppai_zero_burn::model::{Model as BurnModel, Predictor};
use rand::{make_rng, rngs::SmallRng};
use std::{
  sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
  },
  thread::{self, JoinHandle},
  time::{Duration, Instant},
};
use tokio::sync::oneshot;

use crate::config::Config;

type BotModel = Either<(), Predictor>;

pub enum Command {
  /// Start a new game from the given moves.
  Reset {
    width: u32,
    height: u32,
    moves: Vec<(u32, u32, Player)>,
  },
  Put {
    x: u32,
    y: u32,
    player: Player,
  },
  /// Free the memory of the finished game.
  Clear,
  /// Find a move. The reply is `None` only if there are no legal moves.
  Analyze {
    player: Player,
    time: Duration,
    stop: Arc<AtomicBool>,
    reply: oneshot::Sender<Option<(u32, u32)>>,
  },
  /// Think on the opponent's turn for the next `Analyze` to go on from.
  Ponder {
    /// The opponent, who is to move.
    player: Player,
    time: Duration,
    stop: Arc<AtomicBool>,
  },
}

struct State {
  field: Field,
  oppai: Oppai<f32, BotModel>,
}

/// Waits for the AI thread to finish when dropped: exiting the process while it
/// evaluates the network crashes, as GPU runtimes free their state on exit. All
/// running searches have to be told to stop before that.
pub struct AiHandle {
  /// `None` only while being dropped.
  sender: Option<mpsc::Sender<Command>>,
  thread: Option<JoinHandle<()>>,
}

impl AiHandle {
  pub fn send(&self, command: Command) -> Result<()> {
    self
      .sender
      .as_ref()
      .and_then(|sender| sender.send(command).ok())
      .ok_or_else(|| anyhow::anyhow!("the AI thread has stopped"))
  }
}

impl Drop for AiHandle {
  fn drop(&mut self) {
    // The thread runs until the channel is closed.
    self.sender = None;
    if let Some(thread) = self.thread.take() {
      let _ = thread.join();
    }
  }
}

/// Starts the AI thread and waits until the model is loaded.
pub fn spawn(config: Config, patterns: Arc<Patterns>) -> Result<AiHandle> {
  let (sender, receiver) = mpsc::channel::<Command>();
  let (ready_sender, ready_receiver) = mpsc::channel::<Result<()>>();
  let thread = thread::spawn(move || {
    let mut device = config.device.clone();
    if config.half
      && let Err(error) = device.configure(DeviceConfig::default().float_dtype(FloatDType::F16))
    {
      let _ = ready_sender.send(Err(error.into()));
      return;
    }
    let model = match config.model.as_ref().map(|model_path| {
      BurnModel::new(&device, &config.model_config)
        .try_load_file(model_path)
        .map_err(|error| anyhow::anyhow!("failed to load model file: {:?}", error))
    }) {
      Some(Err(error)) => {
        let _ = ready_sender.send(Err(error));
        return;
      }
      Some(Ok(model)) => Some(model),
      None => None,
    };
    let _ = ready_sender.send(Ok(()));
    run(
      config.ai,
      patterns,
      model.map(|model| Predictor { model, device }),
      receiver,
    );
  });
  ready_receiver
    .recv()
    .map_err(|_| anyhow::anyhow!("the AI thread has stopped"))??;
  Ok(AiHandle {
    sender: Some(sender),
    thread: Some(thread),
  })
}

fn run(config: AIConfig, patterns: Arc<Patterns>, predictor: Option<Predictor>, receiver: mpsc::Receiver<Command>) {
  let mut rng = make_rng::<SmallRng>();
  let mut state: Option<State> = None;
  for command in receiver {
    match command {
      Command::Reset { width, height, moves } => {
        let model: BotModel = match &predictor {
          Some(predictor) => Either::Right(predictor.clone()),
          None => Either::Left(()),
        };
        let mut field = Field::new_from_rng(width, height, &mut rng);
        for (x, y, player) in moves {
          let pos = field.to_pos(x, y);
          if field.put_point(pos, player) {
            field.update_grounded();
          } else {
            log::warn!("Can't put a point at ({}, {}) for {:?}", x, y, player);
          }
        }
        state = Some(State {
          field,
          oppai: Oppai::new(width, height, config.clone(), patterns.clone(), model),
        });
      }
      Command::Put { x, y, player } => {
        let Some(state) = state.as_mut() else {
          log::error!("Got a move before the game started");
          continue;
        };
        let pos = state.field.to_pos(x, y);
        if state.field.put_point(pos, player) {
          state.field.update_grounded();
        } else {
          // A move might come twice around a subscription.
          log::debug!("Can't put a point at ({}, {}) for {:?}", x, y, player);
        }
      }
      Command::Clear => state = None,
      Command::Analyze {
        player,
        time,
        stop,
        reply,
      } => {
        let Some(state) = state.as_mut() else {
          log::error!("Asked for a move before the game started");
          continue;
        };
        let mut oppai = TimeLimitedAI(time, &mut state.oppai);
        let analysis = futures::executor::block_on(oppai.analyze(&mut rng, &mut state.field, player, None, &|| {
          stop.load(Ordering::Relaxed)
        }));
        let field = &state.field;
        let pos = analysis
          .best_move(&mut rng)
          .map(|pos| pos.get())
          .filter(|&pos| field.is_putting_allowed(pos))
          .or_else(|| {
            log::warn!("The AI suggested no move, playing the first free point");
            (field.min_pos()..=field.max_pos()).find(|&pos| field.is_putting_allowed(pos))
          });
        let _ = reply.send(pos.map(|pos| (field.to_x(pos), field.to_y(pos))));
      }
      Command::Ponder { player, time, stop } => {
        let Some(state) = state.as_mut() else {
          log::error!("Asked to ponder before the game started");
          continue;
        };
        let start = Instant::now();
        futures::executor::block_on(state.oppai.ponder(&mut rng, &mut state.field, player, &|| {
          stop.load(Ordering::Relaxed) || start.elapsed() >= time
        }));
        log::info!("Pondered for {:?}", start.elapsed());
      }
    }
  }
}
