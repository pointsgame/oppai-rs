#![recursion_limit = "256"]

mod ai;
mod config;
mod message;
mod offer;
mod position;

use crate::{
  ai::{AiHandle, Command},
  config::{Config, cli_parse},
  message::{Coordinate, Game, Request, Response, TimeControl},
  offer::match_games,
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
  /// The game being played. Survives reconnections.
  playing: Option<Uuid>,
  /// Games in the lobby waiting for an opponent, with indices of the offers
  /// they were created for. Survives reconnections.
  open: HashMap<Uuid, usize>,
  /// Whether the games left from the previous run were already looked for. Open
  /// ones that aren't offered anymore are closed only then: otherwise two bots
  /// started with the same token would keep closing each other's games.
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

  /// Creates games for the offers that don't have an open one yet. Until the
  /// server confirms that they are in `pending`, in the order of requests.
  async fn create_missing(&self, sink: &mut WsSink, pending: &mut Vec<usize>) -> Result<()> {
    for (i, offer) in self.config.offers.iter().enumerate() {
      if pending.contains(&i) || self.open.values().any(|&open| open == i) {
        continue;
      }
      let request = Request::Create {
        config: offer.config.clone(),
        opponent: offer.opponent.clone(),
        color: offer.color,
        position: offer.position.clone(),
      };
      send(sink, &request).await?;
      pending.push(i);
    }
    Ok(())
  }

  async fn close_open(&self, sink: &mut WsSink) -> Result<()> {
    for &game_id in self.open.keys() {
      log::info!("Closing game {}", game_id);
      send(sink, &Request::Close { game_id }).await?;
    }
    Ok(())
  }

  /// A started game can't be changed, so only tells that it's not the one that
  /// was asked for.
  fn warn_if_differs(&self, game: &Game, color: Player) {
    if !self
      .config
      .offers
      .iter()
      .any(|offer| offer.is_similar(&game.config, color))
    {
      log::warn!(
        "The game was created with other settings: playing {:?} with {:?}",
        color,
        game.config
      );
    }
  }

  /// Serves a single connection until the bot is stopped or, unless it plays
  /// continuously, the game ends (`Ok`), or the connection breaks (`Err`). On
  /// Ctrl-C open games are closed first, while a started one is left to be
  /// resumed by the next run. `progressed` is set once the server accepts all
  /// the games, so that only failures in a row count against the reconnect
  /// attempts.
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
    // Offers which games are being created.
    let mut pending: Vec<usize> = Vec::new();
    // Ctrl-C was pressed, only open games have to be closed before exiting.
    let mut stopping = false;
    // The server answers invalid requests by closing the connection.
    let offers = self.config.offers.clone();
    let lost = |pending: &[usize], error: anyhow::Error| match pending.first() {
      Some(&offer) => error.context(format!(
        "the server rejected the game ({}), check the opponent's nickname",
        offers[offer]
      )),
      None => error,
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
          if let Some(game_id) = self.playing {
            log::info!("Leaving game {} unfinished", game_id);
            let _ = sink.close().await;
            return Ok(stopped());
          }
          // `Init` will tell which games are open. The ones being created are
          // closed once the server confirms them.
          if player_id.is_some() {
            self.close_open(&mut sink).await?;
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
            return Err(lost(&pending, anyhow::anyhow!("closed by the server: {:?}", frame)));
          }
          Some(Ok(_)) => continue,
          Some(Err(error)) => return Err(lost(&pending, error.into())),
          None => return Err(lost(&pending, anyhow::anyhow!("closed by the server"))),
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
          // The opponent might have joined while the bot was away, also since
          // the previous run.
          if self.playing.is_none()
            && let Some((&game_id, game)) = games.iter().find(|(_, game)| color(game, id).is_some())
          {
            log::info!("Resuming game {}", game_id);
            self.warn_if_differs(game, own_color(game, player_id)?);
            self.playing = Some(game_id);
          }
          if let Some(game_id) = self.playing {
            // The server closes them when the game starts.
            self.open.clear();
            if stopping {
              log::info!("Leaving game {} unfinished", game_id);
              let _ = sink.close().await;
              return Ok(stopped());
            }
            // Works for finished games too: the result comes with the moves.
            send(&mut sink, &Request::Subscribe { game_id }).await?;
            continue;
          }

          let own_games = open_games
            .iter()
            .filter(|(_, open_game)| open_game.player_id == id)
            .map(|(&game_id, open_game)| (game_id, open_game))
            .collect();
          let (open, rest) = match_games(&self.config.offers, &self.open, &own_games, &players, first);
          self.open = open;
          if first {
            // If somebody joins before that, the game is played as it is.
            for game_id in rest {
              log::info!("Closing game {} since it has other settings", game_id);
              send(&mut sink, &Request::Close { game_id }).await?;
            }
          }
          if stopping {
            if self.open.is_empty() {
              let _ = sink.close().await;
              return Ok(stopped());
            }
            self.close_open(&mut sink).await?;
            continue;
          }
          for (game_id, &offer) in &self.open {
            log::info!(
              "Still waiting for an opponent in game {} ({})",
              game_id,
              self.config.offers[offer]
            );
          }
          self.create_missing(&mut sink, &mut pending).await?;
          if pending.is_empty() {
            *progressed = true;
          }
        }
        Response::Create { game_id, open_game } => {
          if self.playing.is_none()
            && Some(open_game.player_id) == player_id
            && let Some(i) = pending
              .iter()
              .position(|&offer| self.config.offers[offer].is_similar(&open_game.config, open_game.color))
          {
            let offer = pending.remove(i);
            log::info!(
              "Created game {} ({}), waiting for an opponent",
              game_id,
              self.config.offers[offer]
            );
            self.open.insert(game_id, offer);
            if pending.is_empty() {
              *progressed = true;
            }
            if stopping {
              log::info!("Closing game {}", game_id);
              send(&mut sink, &Request::Close { game_id }).await?;
            }
          }
        }
        Response::Close { game_id } => {
          if self.open.remove(&game_id).is_some() {
            log::info!("Game {} was closed", game_id);
            if !stopping {
              self.create_missing(&mut sink, &mut pending).await?;
            } else if self.open.is_empty() && pending.is_empty() {
              let _ = sink.close().await;
              return Ok(stopped());
            }
          }
        }
        Response::Start { game_id, game } => {
          if self.playing.is_none()
            && let Some(color) = player_id.and_then(|id| color(&game, id))
          {
            log::info!(
              "Game {} started: {} (red) vs {} (black)",
              game_id,
              game.red_player.nickname,
              game.black_player.nickname
            );
            self.warn_if_differs(&game, color);
            self.playing = Some(game_id);
            // The server closes the other games and ignores requests to create
            // more.
            self.open.clear();
            pending.clear();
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
          if self.playing != Some(game_id) {
            continue;
          }
          *progressed = true;
          if let Some(result) = result {
            finished = Some((game_id, result));
          } else {
            let color = own_color(&game, player_id)?;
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
          if self.playing == Some(game_id) {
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
        self.playing = None;
        // The server limits the number of subscriptions of a connection and
        // keeps the ones for finished games.
        send(&mut sink, &Request::Unsubscribe { game_id }).await?;
        self.create_missing(&mut sink, &mut pending).await?;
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

/// The color of the player, if it's their game.
fn color(game: &Game, player_id: Uuid) -> Option<Player> {
  if game.red_player_id == player_id {
    Some(Player::Red)
  } else if game.black_player_id == player_id {
    Some(Player::Black)
  } else {
    None
  }
}

fn own_color(game: &Game, player_id: Option<Uuid>) -> Result<Player> {
  player_id
    .and_then(|player_id| color(game, player_id))
    .ok_or_else(|| Fatal("the bot doesn't play in its game".to_string()).into())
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
  let env = env_logger::Env::default().filter_or("RUST_LOG", "warn,oppai=info");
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
    playing: None,
    open: HashMap::new(),
    started: false,
    stop,
  }
  .run()
  .await
}
