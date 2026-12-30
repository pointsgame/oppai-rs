use crate::{
  ids::*,
  message::{Move, Opening, Response, TimeControl, TimeLeft},
};
use anyhow::Result;
use futures::channel::mpsc::Sender;
use imbl::HashSet as ImHashSet;
use oppai_field::{field::Field, player::Player};
use papaya::{Compute, HashMap, Operation};
use std::{
  sync::Arc,
  time::{Duration, Instant, SystemTime},
};
use tokio::{
  sync::{Mutex, RwLock},
  task::JoinHandle,
};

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
  pub state: Arc<RwLock<GameState>>,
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

#[derive(Debug, Clone, Default)]
pub struct State {
  /// Sender is behind a lock since we need exclusive access to send a message.
  /// Also it's useful to make sure we don't send any updates before initial message is sent
  /// but at the same time don't lose that updates.
  /// The channel must be closed when a connection is removed: the map drops removed
  /// values some time later, and until then the receiver would keep waiting.
  pub connections: HashMap<ConnectionId, Arc<Mutex<Sender<Response>>>>,
  /// Immutable set allows to use CAS loop which is useful to avoid races when player is deleted.
  pub players: HashMap<PlayerId, ImHashSet<ConnectionId>>,
  /// Open games are never mutated, they can be only created or removed.
  pub open_games: HashMap<GameId, OpenGame>,
  /// Held while creating, closing and joining games, since what is allowed
  /// depends on other games of the same player.
  pub lobby: Arc<Mutex<()>>,
  /// Games have mutable state inside.
  pub games: HashMap<GameId, Game>,
  /// Immutable set just allows to avoid lock here.
  pub watchers: HashMap<GameId, ImHashSet<ConnectionId>>,
}

impl State {
  /// Whether the player takes part in any ongoing game.
  pub fn is_playing(&self, player_id: PlayerId) -> bool {
    self.games.pin().values().any(|game| game.color(player_id).is_some())
  }

  /// The games of the player waiting for an opponent.
  pub fn open_games_of(&self, player_id: PlayerId) -> Vec<GameId> {
    self
      .open_games
      .pin()
      .iter()
      .filter(|(_, open_game)| open_game.player_id == player_id)
      .map(|(&game_id, _)| game_id)
      .collect()
  }

  pub fn insert_players_connection(&self, player_id: PlayerId, connection_id: ConnectionId) {
    self.players.pin().compute(player_id, |entry| match entry {
      Some((_, connections)) if connections.contains(&connection_id) => Operation::Abort(()),
      Some((_, connections)) => Operation::Insert(connections.update(connection_id)),
      None => Operation::Insert(ImHashSet::unit(connection_id)),
    });
  }

  pub fn remove_players_connection(&self, player_id: PlayerId, connection_id: ConnectionId) -> bool {
    let pin = self.players.pin();
    let result = pin.compute(player_id, |entry| match entry {
      Some((_, connections)) if connections.contains(&connection_id) => {
        let new_connections = connections.without(&connection_id);
        if new_connections.is_empty() {
          Operation::Remove
        } else {
          Operation::Insert(new_connections)
        }
      }
      _ => Operation::Abort(()),
    });
    matches!(result, Compute::Removed(_, _))
  }

  pub fn subscribe(&self, connection_id: ConnectionId, game_id: GameId) {
    self.watchers.pin().compute(game_id, |entry| match entry {
      Some((_, connections)) if connections.contains(&connection_id) => Operation::Abort(()),
      Some((_, connections)) => Operation::Insert(connections.update(connection_id)),
      None => Operation::Insert(ImHashSet::unit(connection_id)),
    });
  }

  pub fn unsubscribe(&self, connection_id: ConnectionId, game_id: GameId) {
    self.watchers.pin().compute(game_id, |entry| match entry {
      Some((_, connections)) if connections.contains(&connection_id) => {
        let new_connections = connections.without(&connection_id);
        if new_connections.is_empty() {
          Operation::Remove
        } else {
          Operation::Insert(new_connections)
        }
      }
      _ => Operation::Abort(()),
    });
  }

  pub async fn send_to_connection(&self, connection_id: ConnectionId, response: Response) -> Result<()> {
    let connection = if let Some(connection) = self.connections.pin().get(&connection_id) {
      connection.clone()
    } else {
      anyhow::bail!("no connection {}", connection_id);
    };
    let mut connection = connection.lock().await;

    connection.try_send(response).map_err(|error| {
      connection.close_channel();
      error.into()
    })
  }

  pub async fn send_to_player(&self, player_id: PlayerId, response: Response) {
    if let Some(connections) = self.players.pin_owned().get(&player_id) {
      for &connection_id in connections {
        if let Err(error) = self.send_to_connection(connection_id, response.clone()).await {
          self.connections.pin().remove(&connection_id);
          log::warn!("failed to send message to connection {}: {}", connection_id, error);
        }
      }
    }
  }

  pub async fn send_to_watchers(&self, game_id: GameId, response: Response) {
    if let Some(connections) = self.watchers.pin_owned().get(&game_id) {
      for &connection_id in connections {
        if let Err(error) = self.send_to_connection(connection_id, response.clone()).await {
          self.connections.pin().remove(&connection_id);
          log::warn!("failed to send message to connection {}: {}", connection_id, error);
        }
      }
    }
  }

  pub async fn send_to_all(&self, response: Response) {
    let pin = self.connections.pin_owned();
    for (connection_id, connection) in pin.iter() {
      let mut connection = connection.lock().await;
      if let Err(error) = connection.try_send(response.clone()) {
        connection.close_channel();
        pin.remove(connection_id);
        log::warn!("failed to send message to connection {}: {}", connection_id, error);
      }
    }
  }

  pub async fn send_to_all_except(&self, except: ConnectionId, response: Response) {
    let pin = self.connections.pin_owned();
    for (&connection_id, connection) in pin.iter() {
      if except == connection_id {
        continue;
      }
      let mut connection = connection.lock().await;
      if let Err(error) = connection.try_send(response.clone()) {
        connection.close_channel();
        pin.remove(&connection_id);
        log::warn!("failed to send message to connection {}: {}", connection_id, error);
      }
    }
  }
}
