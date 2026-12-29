//! The part of the server protocol the bot needs. Messages it doesn't care
//! about are parsed as `Response::Other` and ignored.

use std::collections::HashMap;

use oppai_field::player::Player;
use oppai_initial::initial::InitialPosition;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Opening {
  Cross,
  TripleCross,
  QuadrupleCross,
  /// The position given when creating the game.
  Custom,
}

impl Opening {
  /// The position the server generates, unless it's given.
  pub fn initial_position(self) -> Option<InitialPosition> {
    match self {
      Opening::Cross => Some(InitialPosition::Cross),
      Opening::TripleCross => Some(InitialPosition::TripleCross),
      Opening::QuadrupleCross => Some(InitialPosition::QuadrupleCross),
      Opening::Custom => None,
    }
  }
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct FieldSize {
  pub width: u32,
  pub height: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum TimeControl {
  /// The increment is added to the clock after each move.
  Fischer,
  /// The clock starts running only after the increment has passed since the
  /// previous move.
  Delay,
}

/// The durations are in seconds.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GameTime {
  pub total: u64,
  pub increment: u64,
  pub control: TimeControl,
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GameConfig {
  pub size: FieldSize,
  pub time: GameTime,
  pub opening: Opening,
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct Coordinate {
  pub x: u32,
  pub y: u32,
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct Move {
  pub coordinate: Coordinate,
  pub player: Player,
}

/// The values are in milliseconds.
#[derive(Clone, PartialEq, Eq, Debug, Deserialize)]
pub struct TimeLeft {
  pub red: u64,
  pub black: u64,
  /// What is left of the delay for the player to move.
  pub delay: u64,
}

impl TimeLeft {
  pub fn of(&self, player: Player) -> u64 {
    match player {
      Player::Red => self.red,
      Player::Black => self.black,
    }
  }
}

#[derive(Clone, PartialEq, Debug, Deserialize)]
pub struct PlayerInfo {
  pub nickname: String,
}

#[derive(Clone, PartialEq, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenGame {
  pub player_id: Uuid,
  pub config: GameConfig,
  /// The only player allowed to join, if set.
  pub opponent_id: Option<Uuid>,
  /// The color of the creator.
  pub color: Player,
}

#[derive(Clone, PartialEq, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Game {
  pub red_player_id: Uuid,
  pub black_player_id: Uuid,
  pub red_player: PlayerInfo,
  pub black_player: PlayerInfo,
  pub config: GameConfig,
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
#[serde(tag = "command")]
#[serde(rename_all_fields = "camelCase")]
pub enum Request {
  Create {
    config: GameConfig,
    opponent: Option<String>,
    /// The color of the bot.
    color: Player,
    /// The moves to start from, only for `Opening::Custom`.
    position: Option<Vec<Move>>,
  },
  Close {
    game_id: Uuid,
  },
  Subscribe {
    game_id: Uuid,
  },
  Unsubscribe {
    game_id: Uuid,
  },
  PutPoint {
    game_id: Uuid,
    coordinate: Coordinate,
  },
}

#[derive(Clone, PartialEq, Debug, Deserialize)]
#[serde(tag = "command")]
#[serde(rename_all_fields = "camelCase")]
pub enum Response {
  Init {
    player_id: Option<Uuid>,
    /// Only the players that are online.
    players: HashMap<Uuid, PlayerInfo>,
    open_games: HashMap<Uuid, OpenGame>,
    games: HashMap<Uuid, Game>,
  },
  GameInit {
    game_id: Uuid,
    game: Game,
    moves: Vec<Move>,
    time_left: TimeLeft,
    result: Option<serde_json::Value>,
  },
  Create {
    game_id: Uuid,
    open_game: OpenGame,
  },
  Close {
    game_id: Uuid,
  },
  Start {
    game_id: Uuid,
    game: Game,
  },
  PutPoint {
    game_id: Uuid,
    #[serde(rename = "move")]
    _move: Move,
    time_left: TimeLeft,
  },
  GameResult {
    game_id: Uuid,
    result: serde_json::Value,
  },
  #[serde(other)]
  Other,
}
