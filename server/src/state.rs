use crate::{
  ids::*,
  message::{Move, Opening, Response, TimeControl, TimeLeft},
};
use anyhow::Result;
use futures::channel::mpsc::Sender;
use oppai_field::{field::Field, player::Player};
use std::{
  collections::{HashMap, HashSet},
  sync::{Arc, Mutex, PoisonError},
  time::{Duration, Instant, SystemTime},
};
use tokio::task::JoinHandle;

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FieldSize {
  pub width: u32,
  pub height: u32,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GameTime {
  pub total: Duration,
  pub increment: Duration,
  pub control: TimeControl,
}

impl GameTime {
  /// The time of each move that isn't charged.
  pub fn delay(&self) -> Duration {
    match self.control {
      TimeControl::Fischer => Duration::ZERO,
      TimeControl::Delay => self.increment,
    }
  }

  /// The clock with `left` time after `elapsed` was spent on a move that isn't
  /// made yet.
  pub fn charge(&self, left: Duration, elapsed: Duration) -> Duration {
    left.saturating_sub(elapsed.saturating_sub(self.delay()))
  }

  /// The clock with `left` time after a move that took `elapsed`.
  pub fn complete_move(&self, left: Duration, elapsed: Duration) -> Duration {
    let left = self.charge(left, elapsed);
    match self.control {
      TimeControl::Fischer => left + self.increment,
      TimeControl::Delay => left,
    }
  }

  /// The clocks after `elapsed` since the last move, given the clocks as of
  /// that move.
  pub fn time_left(&self, red: Duration, black: Duration, turn: Player, elapsed: Duration) -> TimeLeft {
    let (red, black) = match turn {
      Player::Red => (self.charge(red, elapsed), black),
      Player::Black => (red, self.charge(black, elapsed)),
    };
    TimeLeft {
      red,
      black,
      delay: self.delay().saturating_sub(elapsed),
    }
  }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GameConfig {
  pub size: FieldSize,
  pub time: GameTime,
  pub opening: Opening,
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct OpenGame {
  pub player_id: PlayerId,
  pub config: GameConfig,
  /// The only player allowed to join, if set.
  pub opponent_id: Option<PlayerId>,
  /// The color of the creator.
  pub color: Player,
  /// The moves to start from, set only for `Opening::Custom`.
  pub position: Option<Vec<Move>>,
}

#[derive(Debug)]
pub struct GameState {
  pub field: Field,
  pub red_time: Duration,
  pub black_time: Duration,
  /// Clocks are measured with it, since the system time can jump.
  pub last_move_time: Instant,
  /// The time of the last move as saved in the db.
  pub last_move_timestamp: SystemTime,
  pub draw_offer: Option<Player>,
  pub timer: JoinHandle<()>,
  /// Set under the lock when the game ends, so that moves and other results
  /// racing with the end are rejected. The game is removed from the state at
  /// the same time, but requests that got it before have to check this.
  pub finished: bool,
}

impl GameState {
  /// The player to move.
  pub fn turn(&self) -> Player {
    self.field.last_player().map_or(Player::Red, |player| player.next())
  }

  /// The time to save in the db for `now`. The clocks are replayed from saved
  /// times, so the time between them must be exactly what the players were
  /// charged, even if the system time jumps or the server is restarted. Hence
  /// after a restart it's behind the system time by the downtime.
  pub fn timestamp(&self, now: Instant) -> SystemTime {
    self.last_move_timestamp + now.duration_since(self.last_move_time)
  }

  /// The clocks at `now`: the player to move is charged for the time since
  /// the last move.
  pub fn time_left(&self, time: &GameTime, now: Instant) -> TimeLeft {
    let elapsed = now.duration_since(self.last_move_time);
    time.time_left(self.red_time, self.black_time, self.turn(), elapsed)
  }
}

#[derive(Debug, Clone)]
pub struct Game {
  pub red_player_id: PlayerId,
  pub black_player_id: PlayerId,
  pub config: GameConfig,
  /// Has its own lock, since it's held while saving moves and results, which
  /// must not hold up other games.
  pub state: Arc<tokio::sync::Mutex<GameState>>,
}

impl Game {
  pub fn color(&self, player_id: PlayerId) -> Option<Player> {
    if self.red_player_id == player_id {
      Some(Player::Red)
    } else if self.black_player_id == player_id {
      Some(Player::Black)
    } else {
      None
    }
  }
}

/// A connected client. It's removed only by its own session.
#[derive(Debug)]
pub struct Connection {
  sender: Sender<Response>,
  /// Set while the client is signed in.
  player_id: Option<PlayerId>,
  /// The games which moves are sent to the client.
  pub watching: HashSet<GameId>,
}

impl Connection {
  pub fn new(sender: Sender<Response>, player_id: Option<PlayerId>) -> Self {
    Connection {
      sender,
      player_id,
      watching: HashSet::new(),
    }
  }

  /// Puts the message into the queue of the client without waiting. If the
  /// client is so slow that the queue is full, the queue is closed, which makes
  /// the session end.
  fn send(&mut self, connection_id: ConnectionId, response: Response) -> Result<()> {
    self.sender.try_send(response).map_err(|error| {
      if error.is_full() {
        log::warn!(
          "Closing connection {} since the client doesn't read its messages",
          connection_id
        );
      }
      self.sender.close_channel();
      error.into()
    })
  }
}

#[derive(Debug, Default)]
pub struct Inner {
  pub connections: HashMap<ConnectionId, Connection>,
  /// Open games are never mutated, they can be only created or removed.
  pub open_games: HashMap<GameId, Arc<OpenGame>>,
  pub games: HashMap<GameId, Game>,
}

impl Inner {
  /// Players that have at least one connection.
  pub fn online_players(&self) -> HashSet<PlayerId> {
    self
      .connections
      .values()
      .filter_map(|connection| connection.player_id)
      .collect()
  }

  /// Whether the player takes part in any ongoing game.
  pub fn is_playing(&self, player_id: PlayerId) -> bool {
    self.games.values().any(|game| game.color(player_id).is_some())
  }

  /// The games of the player waiting for an opponent.
  pub fn open_games_of(&self, player_id: PlayerId) -> Vec<GameId> {
    self
      .open_games
      .iter()
      .filter(|(_, open_game)| open_game.player_id == player_id)
      .map(|(&game_id, _)| game_id)
      .collect()
  }

  /// Removes an open game and tells everyone about that.
  pub fn close_open_game(&mut self, game_id: GameId) {
    if self.open_games.remove(&game_id).is_some() {
      self.send_to_all(Response::Close { game_id });
    }
  }

  pub fn sign_in(&mut self, connection_id: ConnectionId, player_id: PlayerId) {
    if let Some(connection) = self.connections.get_mut(&connection_id) {
      connection.player_id = Some(player_id);
    }
  }

  pub fn sign_out(&mut self, connection_id: ConnectionId) {
    let player_id = self
      .connections
      .get_mut(&connection_id)
      .and_then(|connection| connection.player_id.take());
    self.announce_if_left(player_id);
  }

  /// Removes the connection. Its queue is closed by that.
  pub fn disconnect(&mut self, connection_id: ConnectionId) {
    let player_id = self
      .connections
      .remove(&connection_id)
      .and_then(|connection| connection.player_id);
    self.announce_if_left(player_id);
  }

  /// Tells everyone that the player left, unless they have other connections.
  fn announce_if_left(&mut self, player_id: Option<PlayerId>) {
    if let Some(player_id) = player_id
      && !self
        .connections
        .values()
        .any(|connection| connection.player_id == Some(player_id))
    {
      self.send_to_all(Response::PlayerLeft { player_id });
    }
  }

  pub fn send_to_connection(&mut self, connection_id: ConnectionId, response: Response) -> Result<()> {
    self
      .connections
      .get_mut(&connection_id)
      .ok_or_else(|| anyhow::anyhow!("no connection {}", connection_id))?
      .send(connection_id, response)
  }

  /// Failures are ignored here and below: sessions of the connections that
  /// can't be sent to are ending.
  pub fn send_to_all(&mut self, response: Response) {
    for (&connection_id, connection) in &mut self.connections {
      let _ = connection.send(connection_id, response.clone());
    }
  }

  pub fn send_to_all_except(&mut self, except: ConnectionId, response: Response) {
    for (&connection_id, connection) in &mut self.connections {
      if connection_id != except {
        let _ = connection.send(connection_id, response.clone());
      }
    }
  }

  pub fn send_to_watchers(&mut self, game_id: GameId, response: Response) {
    for (&connection_id, connection) in &mut self.connections {
      if connection.watching.contains(&game_id) {
        let _ = connection.send(connection_id, response.clone());
      }
    }
  }
}

#[derive(Debug, Default)]
pub struct State {
  inner: Mutex<Inner>,
  /// Held while creating, closing and joining games. What is allowed depends on
  /// other games of the same player, and a game that is being started is
  /// neither open nor ongoing until it's saved. Must be taken before a lock of
  /// a game.
  pub lobby: tokio::sync::Mutex<()>,
}

impl State {
  /// Everything done in `f` is seen by others at once. Everyone waits for it, so
  /// it must be short and must not panic: the rules of the game and everything
  /// else that is not trivial belong outside. It must not call `with` again. It
  /// can be called under a lock of a game, but not the other way around.
  pub fn with<T>(&self, f: impl FnOnce(&mut Inner) -> T) -> T {
    // A panic of one session must not break all others.
    f(&mut self.inner.lock().unwrap_or_else(PoisonError::into_inner))
  }

  pub fn game(&self, game_id: GameId) -> Option<Game> {
    self.with(|state| state.games.get(&game_id).cloned())
  }

  pub fn send_to_connection(&self, connection_id: ConnectionId, response: Response) -> Result<()> {
    self.with(|state| state.send_to_connection(connection_id, response))
  }

  pub fn send_to_all(&self, response: Response) {
    self.with(|state| state.send_to_all(response));
  }

  pub fn send_to_watchers(&self, game_id: GameId, response: Response) {
    self.with(|state| state.send_to_watchers(game_id, response));
  }
}
