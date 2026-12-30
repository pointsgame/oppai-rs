use std::{collections::HashMap, time::Duration};

use oppai_field::player::Player as Color;
use oppai_initial::initial::InitialPosition;
use serde::{Deserialize, Serialize};
use serde_with::{DurationMilliSeconds, DurationSeconds, serde_as};

use crate::ids::*;

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct FieldSize {
  pub width: u32,
  pub height: u32,
}

impl FieldSize {
  const MIN_SIZE: u32 = 10;
  const MAX_SIZE: u32 = 50;

  pub fn is_valid(&self) -> bool {
    self.width >= Self::MIN_SIZE
      && self.width <= Self::MAX_SIZE
      && self.height >= Self::MIN_SIZE
      && self.height <= Self::MAX_SIZE
  }
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug, Serialize, Deserialize)]
pub enum TimeControl {
  /// The increment is added to the clock after each move.
  #[default]
  Fischer,
  /// Simple delay, also known as US delay: the clock starts running only after
  /// the increment has passed since the previous move. What is not used is
  /// lost, so the clock never goes up.
  Delay,
}

#[serde_as]
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GameTime {
  #[serde_as(as = "DurationSeconds")]
  pub total: Duration,
  #[serde_as(as = "DurationSeconds")]
  pub increment: Duration,
  /// Clients that don't know about time controls mean Fischer.
  #[serde(default)]
  pub control: TimeControl,
}

#[serde_as]
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TimeLeft {
  #[serde_as(as = "DurationMilliSeconds")]
  pub red: Duration,
  #[serde_as(as = "DurationMilliSeconds")]
  pub black: Duration,
  /// What is left of the delay for the player to move. Their clock doesn't run
  /// until it's over. Always zero without a delay.
  #[serde_as(as = "DurationMilliSeconds")]
  pub delay: Duration,
}

impl GameTime {
  const MIN_TOTAL: Duration = Duration::from_secs(10);
  const MAX_TOTAL: Duration = Duration::from_secs(5 * 24 * 60 * 60);
  const MAX_INCREMENT: Duration = Duration::from_secs(24 * 60 * 60);

  pub fn is_valid(&self) -> bool {
    self.total >= Self::MIN_TOTAL && self.total <= Self::MAX_TOTAL && self.increment <= Self::MAX_INCREMENT
  }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Opening {
  Cross,
  TripleCross,
  QuadrupleCross,
  /// The position given by the creator of the game.
  Custom,
}

impl Opening {
  /// The position to generate, unless it's given by the creator of the game.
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
#[serde(rename_all = "camelCase")]
pub struct GameConfig {
  pub size: FieldSize,
  pub time: GameTime,
  pub opening: Opening,
}

impl GameConfig {
  pub fn is_valid(&self) -> bool {
    self.size.is_valid()
      && self.time.is_valid()
      && self
        .opening
        .initial_position()
        .is_none_or(|position| position.fits(self.size.width, self.size.height))
  }
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct Coordinate {
  pub x: u32,
  pub y: u32,
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct Move {
  pub coordinate: Coordinate,
  pub player: Color,
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Player {
  pub nickname: String,
  pub rating: f64,
  pub deviation: f64,
  pub volatility: f64,
  /// Bot accounts are played by programs and authenticate with a token.
  pub bot: bool,
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenGame {
  pub player_id: PlayerId,
  pub player: Player,
  pub config: GameConfig,
  /// The only player allowed to join, if set.
  pub opponent_id: Option<PlayerId>,
  /// The color of the creator.
  pub color: Color,
}

fn default_color() -> Color {
  Color::Red
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Game {
  pub red_player_id: PlayerId,
  pub black_player_id: PlayerId,
  pub red_player: Player,
  pub black_player: Player,
  pub config: GameConfig,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum DrawReason {
  Agreement,
  Grounded,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum WinReason {
  Resigned,
  Grounded,
  TimeOut,
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
#[serde(rename_all_fields = "camelCase")]
pub enum GameResult {
  Win { winner: Color, reason: WinReason },
  Draw { reason: DrawReason },
}

/// A finished game.
#[serde_as]
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlayedGame {
  pub game_id: GameId,
  pub game: Game,
  #[serde_as(as = "DurationMilliSeconds")]
  pub start_time: Duration,
  pub result: GameResult,
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(tag = "command")]
#[serde(rename_all_fields = "camelCase")]
pub enum Request {
  GetAuthUrl {
    remember_me: bool,
  },
  Auth {
    code: String,
    state: String,
    auth_cookie: String,
  },
  #[cfg(feature = "test")]
  AuthTest {
    name: String,
  },
  SignOut,
  /// Create a new game in a lobby.
  Create {
    config: GameConfig,
    /// Nickname of the only player allowed to join.
    #[serde(default)]
    opponent: Option<String>,
    /// The color of the creator. Red moves first, unless the opening is
    /// `Opening::Custom`.
    #[serde(default = "default_color")]
    color: Color,
    /// The moves that make the position to start from, in the order they are
    /// put. Must be set for `Opening::Custom` and only for it. The players
    /// don't have to alternate. The opponent of the one who made the last move
    /// is to move, or red if there are no moves.
    #[serde(default)]
    position: Option<Vec<Move>>,
  },
  /// Close an open game.
  Close {
    game_id: GameId,
  },
  /// Join a game from lobby.
  Join {
    game_id: GameId,
  },
  /// Subscribe to game moves.
  Subscribe {
    game_id: GameId,
  },
  /// Subscribe from game moves.
  Unsubscribe {
    game_id: GameId,
  },
  /// Put a point in a game.
  PutPoint {
    game_id: GameId,
    coordinate: Coordinate,
  },
  /// Resign a game.
  Resign {
    game_id: GameId,
  },
  /// Offer or accept a draw.
  Draw {
    game_id: GameId,
  },
  /// Answer to `Response::ChooseNickname`.
  ChooseNickname {
    nickname: String,
    /// `registration` of the response.
    #[serde(default)]
    registration: Option<String>,
  },
  /// Check if a nickname is available.
  CheckNickname {
    nickname: String,
  },
  /// Get a player with a page of their finished games.
  GetProfile {
    player_id: PlayerId,
    /// Starts from 0, which has the latest games.
    #[serde(default)]
    page: u32,
  },
}

#[serde_as]
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(tag = "command")]
#[serde(rename_all_fields = "camelCase")]
pub enum Response {
  /// First message when connection is established.
  Init {
    player_id: Option<PlayerId>,
    players: HashMap<PlayerId, Player>,
    open_games: HashMap<GameId, OpenGame>,
    games: HashMap<GameId, Game>,
  },
  /// Sent regularly, so that a client can tell a lost connection from a quiet
  /// one.
  Ping,
  /// First message after subscription.
  GameInit {
    game_id: GameId,
    game: Game,
    moves: Vec<Move>,
    #[serde_as(as = "DurationMilliSeconds")]
    init_time: Duration,
    time_left: TimeLeft,
    draw_offer: Option<Color>,
    result: Option<GameResult>,
  },
  AuthUrl {
    url: String,
    auth_cookie: String,
  },
  Auth {
    player_id: PlayerId,
    cookie: String,
  },
  /// The player has to choose a nickname. If it's not available anymore when
  /// it's chosen, the answer is `NicknameAvailable`.
  ChooseNickname {
    /// Set if the player doesn't exist yet: it's created and signed in when the
    /// nickname is chosen. Otherwise the player is signed in already, but still
    /// has a generated nickname.
    registration: Option<String>,
    suggestion: Option<String>,
  },
  /// It took too long to choose a nickname, so the player has to sign in again.
  RegistrationExpired,
  PlayerJoined {
    player_id: PlayerId,
    player: Player,
  },
  PlayerLeft {
    player_id: PlayerId,
  },
  /// A new game was created in a lobby.
  Create {
    game_id: GameId,
    open_game: OpenGame,
  },
  /// An open game was closed.
  Close {
    game_id: GameId,
  },
  /// A new game started.
  Start {
    game_id: GameId,
    game: Game,
  },
  /// A point in a game was put.
  PutPoint {
    game_id: GameId,
    #[serde(rename = "move")]
    _move: Move,
    #[serde_as(as = "DurationMilliSeconds")]
    putting_time: Duration,
    time_left: TimeLeft,
  },
  /// Offer or cancel a draw.
  Draw {
    game_id: GameId,
    player: Color,
    offer: bool,
  },
  GameResult {
    game_id: GameId,
    time_left: TimeLeft,
    result: GameResult,
  },
  /// A player changed their nickname.
  NicknameChanged {
    player_id: PlayerId,
    player: Player,
  },
  /// Response to nickname availability check.
  NicknameAvailable {
    nickname: String,
    available: bool,
  },
  /// Ratings updated after a game is played.
  RatingsUpdated {
    game_id: GameId,
    red_player_id: PlayerId,
    red_player: Player,
    black_player_id: PlayerId,
    black_player: Player,
  },
  /// Response to `Request::GetProfile`.
  Profile {
    player_id: PlayerId,
    page: u32,
    /// `None` if there is no such player.
    player: Option<Player>,
    /// How many finished games the player has on all pages.
    games_count: u32,
    pages_count: u32,
    /// Starting with the latest one. Empty if there is no such page.
    games: Vec<PlayedGame>,
  },
}
