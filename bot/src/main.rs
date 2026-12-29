#![recursion_limit = "256"]

mod ai;
mod config;
mod message;
mod position;

use crate::{
  ai::{AiHandle, Command},
  config::{Config, cli_parse},
  message::{Coordinate, Game, OpenGame, PlayerInfo, Request, Response, TimeControl},
};
use anyhow::Result;
use futures_util::{SinkExt, StreamExt};
use oppai_field::player::Player;
use oppai_patterns::patterns::Patterns;
use std::{
  collections::HashMap,
  fmt,
  fs::File,
  io::Read,
  path::Path,
  process::ExitCode,
  sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
  },
  time::{Duration, Instant},
};
use tokio::sync::{oneshot, watch};
use tokio_tungstenite::{
  connect_async,
  tungstenite::{Message, client::IntoClientRequest, http::header::AUTHORIZATION},
};
use uuid::Uuid;

/// Keeps idle connections alive through proxies while waiting for an opponent.
const PING_INTERVAL: Duration = Duration::from_secs(30);
const RECONNECT_DELAY: Duration = Duration::from_secs(3);

/// Errors that reconnecting won't fix.
#[derive(Debug)]
struct Fatal(String);

impl fmt::Display for Fatal {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(&self.0)
  }
}

impl std::error::Error for Fatal {}

/// What the bot knows about its game. Survives reconnections.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
  /// No game yet.
  Idle,
  /// The game is in the lobby waiting for an opponent.
  Open(Uuid),
  /// The game has started.
  Playing(Uuid),
}

/// State of the game being played. Lives within a single connection and is
/// rebuilt from `GameInit` after reconnecting.
struct Play {
  game_id: Uuid,
  color: Player,
  /// What the server adds to the clock after each move.
  increment: Duration,
  /// The player to move.
  next: Player,
  /// Our clock as of `time_received`.
  time_left: Duration,
  /// What is left of the delay for the player to move as of `time_received`.
  delay_left: Duration,
  time_received: Instant,
  /// Our move was sent, but the server hasn't confirmed it yet.
  awaiting_move: bool,
}

/// Tells the AI to stop thinking when dropped.
#[derive(Default)]
struct StopOnDrop(Arc<AtomicBool>);

impl Drop for StopOnDrop {
  fn drop(&mut self) {
    self.0.store(true, Ordering::Relaxed);
  }
}

/// A running analysis.
struct Thinking {
  game_id: Uuid,
  reply: oneshot::Receiver<Option<(u32, u32)>>,
  /// Nobody will wait for the move after this is dropped.
  _stop: StopOnDrop,
}

struct Bot {
  config: Config,
  ai: AiHandle,
  phase: Phase,
  /// Whether the game left from the previous run was already looked for. An
  /// open one is replaced only then: otherwise two bots started with the same
  /// token would keep closing each other's games.
  started: bool,
  /// Becomes true on Ctrl-C.
  stop: watch::Receiver<bool>,
}

/// Waits for Ctrl-C. Returns immediately if it was already pressed.
async fn stop_requested(stop: &mut watch::Receiver<bool>) {
  let _ = stop.wait_for(|&stop| stop).await;
}

/// The exit code of the bot stopped by Ctrl-C before its game ended, the one a
/// process killed by SIGINT reports.
fn stopped() -> ExitCode {
  log::info!("Stopped");
  ExitCode::from(130)
}

type WsSink = futures_util::stream::SplitSink<
  tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>,
  Message,
>;

async fn send(sink: &mut WsSink, request: &Request) -> Result<()> {
  sink
    .send(Message::Text(serde_json::to_string(request)?.into()))
    .await
    .map_err(From::from)
}

impl Bot {
  async fn run(&mut self) -> Result<ExitCode> {
    let mut failures = 0;
    loop {
      let mut progressed = false;
      match self.session(&mut progressed).await {
        Ok(code) => return Ok(code),
        Err(error) if error.is::<Fatal>() => return Err(error),
        Err(error) => {
          if progressed {
            failures = 0;
          }
          failures += 1;
          if failures > self.config.reconnect_attempts {
            return Err(error.context("giving up reconnecting"));
          }
          log::warn!("Connection lost: {:#}. Reconnecting in {:?}", error, RECONNECT_DELAY);
          // The server itself closes open games of disconnected players.
          tokio::select! {
            _ = tokio::time::sleep(RECONNECT_DELAY) => {}
            _ = stop_requested(&mut self.stop) => return Ok(stopped()),
          }
        }
      }
    }
  }

  fn create_request(&self) -> Request {
    Request::Create {
      config: self.config.game.clone(),
      opponent: self.config.opponent.clone(),
      color: self.config.color,
      position: self.config.position.clone(),
    }
  }

  /// Whether the open game is the one the bot would create itself. An offline
  /// opponent can't be told from a different one, and neither can a custom
  /// position, then the game is considered different: replacing it is harmless.
  fn is_wanted(&self, open_game: &OpenGame, players: &HashMap<Uuid, PlayerInfo>) -> bool {
    let same_opponent = match (open_game.opponent_id, self.config.opponent.as_ref()) {
      (None, None) => true,
      (Some(id), Some(nickname)) => players.get(&id).is_some_and(|player| player.nickname == *nickname),
      _ => false,
    };
    same_opponent
      && self.config.position.is_none()
      && open_game.config == self.config.game
      && open_game.color == self.config.color
  }

  /// A started game can't be changed, so only tells that it's not the one that
  /// was asked for.
  fn warn_if_differs(&self, game: &Game, color: Player) {
    if game.config != self.config.game || color != self.config.color {
      log::warn!(
        "The game was created with other settings: playing {:?} with {:?} instead of {:?} with {:?}",
        color,
        game.config,
        self.config.color,
        self.config.game
      );
    }
  }

  /// Serves a single connection until the bot is stopped or, unless it plays
  /// continuously, the game ends (`Ok`), or the connection breaks (`Err`). On
  /// Ctrl-C an open game is closed first, while a started one is left to be
  /// resumed by the next run. `progressed` is set once the server accepts the
  /// game, so that only failures in a row count against the reconnect attempts.
  async fn session(&mut self, progressed: &mut bool) -> Result<ExitCode> {
    let mut request = self
      .config
      .url
      .as_str()
      .into_client_request()
      .map_err(|error| Fatal(format!("invalid URL: {}", error)))?;
    let authorization = format!("Bearer {}", self.config.token)
      .parse()
      .map_err(|_| Fatal("invalid characters in the bot token".to_string()))?;
    request.headers_mut().insert(AUTHORIZATION, authorization);
    let (ws, _) = tokio::select! {
      connection = connect_async(request) => connection?,
      _ = stop_requested(&mut self.stop) => return Ok(stopped()),
    };
    let (mut sink, mut stream) = ws.split();

    let mut player_id = None;
    let mut play: Option<Play> = None;
    let mut thinking: Option<Thinking> = None;
    // Thinking on the opponent's turn. Stays set until the turn ends, even if
    // the time for it runs out earlier.
    let mut pondering: Option<StopOnDrop> = None;
    let mut ping = tokio::time::interval(PING_INTERVAL);
    // The server answers invalid requests by closing the connection.
    let mut creating = false;
    // Ctrl-C was pressed, only the open game has to be closed before exiting.
    let mut stopping = false;
    let lost = |creating: bool, error: anyhow::Error| {
      if creating {
        error.context("the server rejected the game, check the --opponent nickname")
      } else {
        error
      }
    };

    loop {
      let reply = async {
        match thinking.as_mut() {
          Some(thinking) => (&mut thinking.reply).await.ok(),
          None => std::future::pending().await,
        }
      };
      let response = tokio::select! {
        _ = ping.tick() => {
          sink.send(Message::Ping(Default::default())).await?;
          continue;
        }
        _ = stop_requested(&mut self.stop), if !stopping => {
          stopping = true;
          match self.phase {
            // `Init` will tell if there is an open game.
            _ if player_id.is_none() => {}
            // The game is being created, it's closed once the server confirms it.
            Phase::Idle => {}
            Phase::Open(game_id) => {
              log::info!("Closing game {}", game_id);
              send(&mut sink, &Request::Close { game_id }).await?;
            }
            Phase::Playing(game_id) => {
              log::info!("Leaving game {} unfinished", game_id);
              let _ = sink.close().await;
              return Ok(stopped());
            }
          }
          continue;
        }
        reply = reply => {
          let thinking = thinking.take().unwrap();
          if let Some(play) = play.as_mut().filter(|play| play.game_id == thinking.game_id) {
            match reply.flatten() {
              Some((x, y)) => {
                log::info!("Playing ({}, {})", x, y);
                send(&mut sink, &Request::PutPoint {
                  game_id: play.game_id,
                  coordinate: Coordinate { x, y },
                }).await?;
                play.awaiting_move = true;
              }
              None => log::error!("No move to play"),
            }
          }
          continue;
        }
        message = stream.next() => match message {
          Some(Ok(Message::Text(text))) => serde_json::from_str::<Response>(text.as_str())?,
          Some(Ok(Message::Close(frame))) => {
            return Err(lost(creating, anyhow::anyhow!("closed by the server: {:?}", frame)));
          }
          Some(Ok(_)) => continue,
          Some(Err(error)) => return Err(lost(creating, error.into())),
          None => return Err(lost(creating, anyhow::anyhow!("closed by the server"))),
        },
      };

      let mut finished = None;
      match response {
        Response::Init {
          player_id: id,
          players,
          open_games,
          games,
        } => {
          let Some(id) = id else {
            return Err(Fatal("authentication failed, check the bot token".to_string()).into());
          };
          player_id = Some(id);
          let first = !std::mem::replace(&mut self.started, true);
          // After a restart resume the game left from the previous run.
          if self.phase == Phase::Idle {
            if let Some((&game_id, game)) = games
              .iter()
              .find(|(_, game)| game.red_player_id == id || game.black_player_id == id)
            {
              log::info!("Resuming game {}", game_id);
              self.warn_if_differs(game, color(game, player_id)?);
              self.phase = Phase::Playing(game_id);
            } else if let Some((&game_id, _)) = open_games.iter().find(|(_, open_game)| open_game.player_id == id) {
              log::info!("Resuming waiting for an opponent in game {}", game_id);
              self.phase = Phase::Open(game_id);
            }
          }
          if stopping {
            if let Phase::Open(game_id) = self.phase
              && open_games.contains_key(&game_id)
            {
              log::info!("Closing game {}", game_id);
              send(&mut sink, &Request::Close { game_id }).await?;
              continue;
            }
            let _ = sink.close().await;
            return Ok(stopped());
          }
          match self.phase {
            Phase::Idle => {
              send(&mut sink, &self.create_request()).await?;
              creating = true;
            }
            Phase::Open(game_id) if games.contains_key(&game_id) => {
              self.phase = Phase::Playing(game_id);
              send(&mut sink, &Request::Subscribe { game_id }).await?;
            }
            Phase::Open(game_id) if let Some(open_game) = open_games.get(&game_id) => {
              if first && !self.is_wanted(open_game, &players) {
                // A new game is created once the server confirms closing. If
                // somebody joins before that, the game is played as it is.
                log::info!("Closing game {} since it has other settings", game_id);
                send(&mut sink, &Request::Close { game_id }).await?;
              } else {
                log::info!("Still waiting for an opponent in game {}", game_id);
                *progressed = true;
              }
            }
            Phase::Open(game_id) => {
              log::info!("Game {} was closed while disconnected, creating a new one", game_id);
              self.phase = Phase::Idle;
              send(&mut sink, &self.create_request()).await?;
              creating = true;
            }
            // Works for finished games too: the result comes with the moves.
            Phase::Playing(game_id) => send(&mut sink, &Request::Subscribe { game_id }).await?,
          }
        }
        Response::Create { game_id, open_game } => {
          if self.phase == Phase::Idle && Some(open_game.player_id) == player_id {
            log::info!("Created game {}, waiting for an opponent", game_id);
            creating = false;
            *progressed = true;
            self.phase = Phase::Open(game_id);
            if stopping {
              log::info!("Closing game {}", game_id);
              send(&mut sink, &Request::Close { game_id }).await?;
            }
          }
        }
        Response::Close { game_id } => {
          if self.phase == Phase::Open(game_id) {
            if stopping {
              log::info!("Game {} was closed", game_id);
              let _ = sink.close().await;
              return Ok(stopped());
            }
            log::info!("Game {} was closed, creating a new one", game_id);
            self.phase = Phase::Idle;
            send(&mut sink, &self.create_request()).await?;
            creating = true;
          }
        }
        Response::Start { game_id, game } => {
          if self.phase == Phase::Open(game_id) {
            log::info!(
              "Game {} started: {} (red) vs {} (black)",
              game_id,
              game.red_player.nickname,
              game.black_player.nickname
            );
            self.phase = Phase::Playing(game_id);
            self.warn_if_differs(&game, color(&game, player_id)?);
            // The opponent joined before the server got the request to close.
            if stopping {
              log::info!("Leaving game {} unfinished", game_id);
              let _ = sink.close().await;
              return Ok(stopped());
            }
            send(&mut sink, &Request::Subscribe { game_id }).await?;
          }
        }
        Response::GameInit {
          game_id,
          game,
          moves,
          time_left,
          result,
        } => {
          if self.phase != Phase::Playing(game_id) {
            continue;
          }
          *progressed = true;
          if let Some(result) = result {
            finished = Some((game_id, result));
          } else {
            let color = color(&game, player_id)?;
            let next = moves.last().map_or(Player::Red, |m| m.player.next());
            self.ai.send(Command::Reset {
              width: game.config.size.width,
              height: game.config.size.height,
              moves: moves
                .iter()
                .map(|m| (m.coordinate.x, m.coordinate.y, m.player))
                .collect(),
            })?;
            thinking = None;
            pondering = None;
            play = Some(Play {
              game_id,
              color,
              increment: match game.config.time.control {
                TimeControl::Fischer => Duration::from_secs(game.config.time.increment),
                TimeControl::Delay => Duration::ZERO,
              },
              next,
              time_left: Duration::from_millis(time_left.of(color)),
              delay_left: Duration::from_millis(time_left.delay),
              time_received: Instant::now(),
              awaiting_move: false,
            });
          }
        }
        Response::PutPoint {
          game_id,
          _move,
          time_left,
        } => {
          let Some(play) = play.as_mut().filter(|play| play.game_id == game_id) else {
            continue;
          };
          pondering = None;
          self.ai.send(Command::Put {
            x: _move.coordinate.x,
            y: _move.coordinate.y,
            player: _move.player,
          })?;
          if _move.player == play.color {
            play.awaiting_move = false;
          } else {
            log::info!("Opponent played ({}, {})", _move.coordinate.x, _move.coordinate.y);
          }
          play.next = _move.player.next();
          play.time_left = Duration::from_millis(time_left.of(play.color));
          play.delay_left = Duration::from_millis(time_left.delay);
          play.time_received = Instant::now();
        }
        Response::GameResult { game_id, result } => {
          if self.phase == Phase::Playing(game_id) {
            finished = Some((game_id, result));
          }
        }
        Response::Other => {}
      }

      if let Some((game_id, result)) = finished {
        log::info!("Game {} is over: {}", game_id, result);
        if !self.config.continuous {
          let _ = sink.close().await;
          return Ok(ExitCode::SUCCESS);
        }
        play = None;
        thinking = None;
        pondering = None;
        self.ai.send(Command::Clear)?;
        self.phase = Phase::Idle;
        // The server limits the number of subscriptions of a connection and
        // keeps the ones for finished games.
        send(&mut sink, &Request::Unsubscribe { game_id }).await?;
        send(&mut sink, &self.create_request()).await?;
        creating = true;
        continue;
      }

      if let Some(play) = play.as_ref()
        && play.next == play.color
        && !play.awaiting_move
        && thinking.is_none()
      {
        let time = self.move_time(play);
        log::info!("Thinking for {:?}", time);
        let stop = StopOnDrop::default();
        let (reply_sender, reply) = oneshot::channel();
        self.ai.send(Command::Analyze {
          player: play.color,
          time,
          stop: stop.0.clone(),
          reply: reply_sender,
        })?;
        thinking = Some(Thinking {
          game_id: play.game_id,
          reply,
          _stop: stop,
        });
      }

      if let Some(time) = self.config.ponder_time
        && let Some(play) = play.as_ref()
        && play.next != play.color
        && pondering.is_none()
      {
        let stop = StopOnDrop::default();
        self.ai.send(Command::Ponder {
          player: play.next,
          time,
          stop: stop.0.clone(),
        })?;
        pondering = Some(stop);
      }
    }
  }

  /// A fixed share of the remaining time plus the increment, which the
  /// server adds after the move, so it's safe to spend it, and the delay,
  /// which isn't charged at all. The time gap covers the network latency.
  fn move_time(&self, play: &Play) -> Duration {
    let elapsed = play.time_received.elapsed();
    let delay = play.delay_left.saturating_sub(elapsed);
    let left = play.time_left.saturating_sub(elapsed.saturating_sub(play.delay_left));
    let time = (left / self.config.time_divisor + play.increment + delay)
      .min(left + delay)
      .saturating_sub(self.config.time_gap);
    self.config.max_move_time.map_or(time, |max| time.min(max))
  }
}

fn color(game: &Game, player_id: Option<Uuid>) -> Result<Player> {
  if Some(game.red_player_id) == player_id {
    Ok(Player::Red)
  } else if Some(game.black_player_id) == player_id {
    Ok(Player::Black)
  } else {
    Err(Fatal("the bot doesn't play in its game".to_string()).into())
  }
}

fn load_patterns(config: &Config) -> Result<Patterns> {
  if let Some(patterns_cache) = config.patterns_cache.as_ref()
    && Path::new(patterns_cache).exists()
  {
    let mut buffer = Vec::new();
    File::open(patterns_cache)?.read_to_end(&mut buffer)?;
    return Ok(postcard::from_bytes(&buffer)?);
  }
  let patterns = if config.patterns.is_empty() {
    Patterns::default()
  } else {
    Patterns::from_files(
      config
        .patterns
        .iter()
        .map(|path| File::open(path).expect("Failed to open patterns file.")),
    )?
  };
  if let Some(patterns_cache) = config.patterns_cache.as_ref() {
    std::fs::write(patterns_cache, postcard::to_stdvec(&patterns)?)?;
  }
  Ok(patterns)
}

#[tokio::main]
async fn main() -> Result<ExitCode> {
  let env = env_logger::Env::default().filter_or("RUST_LOG", "info");
  env_logger::Builder::from_env(env).init();
  rustls::crypto::ring::default_provider()
    .install_default()
    .map_err(|_| anyhow::anyhow!("failed to install the TLS crypto provider"))?;

  let (stop_sender, stop) = watch::channel(false);
  ctrlc::set_handler(move || {
    if stop_sender.send_replace(true) {
      log::info!("Stopping immediately");
      std::process::exit(1);
    }
  })?;

  let config = cli_parse();
  let patterns = Arc::new(load_patterns(&config)?);
  let ai = ai::spawn(config.clone(), patterns)?;

  Bot {
    config,
    ai,
    phase: Phase::Idle,
    started: false,
    stop,
  }
  .run()
  .await
}
