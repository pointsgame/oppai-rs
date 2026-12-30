use anyhow::Result;
use oppai_field::player::Player as OppaiPlayer;
use serde::{Deserialize, Serialize};
use time::PrimitiveDateTime;
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, sqlx::Type)]
#[sqlx(type_name = "opening")]
#[sqlx(rename_all = "snake_case")]
pub enum Opening {
  Cross,
  TripleCross,
  QuadrupleCross,
  Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, sqlx::Type)]
#[sqlx(type_name = "time_control")]
#[sqlx(rename_all = "snake_case")]
pub enum TimeControl {
  Fischer,
  Delay,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, sqlx::Type)]
#[sqlx(type_name = "color")]
#[sqlx(rename_all = "lowercase")]
pub enum Color {
  Red,
  Black,
}

impl Color {
  pub fn next(self) -> Self {
    match self {
      Color::Red => Color::Black,
      Color::Black => Color::Red,
    }
  }
}

impl From<Color> for OppaiPlayer {
  fn from(color: Color) -> Self {
    match color {
      Color::Red => OppaiPlayer::Red,
      Color::Black => OppaiPlayer::Black,
    }
  }
}

impl From<OppaiPlayer> for Color {
  fn from(player: OppaiPlayer) -> Self {
    match player {
      OppaiPlayer::Red => Color::Red,
      OppaiPlayer::Black => Color::Black,
    }
  }
}

#[derive(Debug, Clone, PartialEq, sqlx::FromRow)]
pub struct Player {
  pub id: Uuid,
  pub nickname: String,
  pub rating: f64,
  pub deviation: f64,
  pub volatility: f64,
  pub is_bot: bool,
}

/// Nickname length in characters.
pub const NICKNAME_MIN_LENGTH: usize = 3;
pub const NICKNAME_MAX_LENGTH: usize = 32;

/// Whether a nickname looks like the ones players used to get before they could
/// choose: `player_` with 4 random characters, and a number if it was taken.
pub fn is_generated_nickname(nickname: &str) -> bool {
  let Some(rest) = nickname.strip_prefix("player_") else {
    return false;
  };
  let (random, number) = rest.split_once('_').unwrap_or((rest, "0"));
  random.len() == 4
    && random.chars().all(|c| c.is_ascii_alphanumeric())
    && !number.is_empty()
    && number.chars().all(|c| c.is_ascii_digit())
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rating {
  pub rating: f64,
  pub deviation: f64,
  pub volatility: f64,
}

impl Player {
  /// Whether the player still has to choose a nickname.
  pub fn needs_nickname(&self) -> bool {
    !self.is_bot && is_generated_nickname(&self.nickname)
  }

  pub fn with_rating(self, rating: Rating) -> Player {
    Player {
      rating: rating.rating,
      deviation: rating.deviation,
      volatility: rating.volatility,
      ..self
    }
  }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OidcPlayer {
  pub subject: String,
  pub email: Option<String>,
  pub email_verified: Option<bool>,
  pub name: Option<String>,
  pub nickname: Option<String>,
  pub preferred_username: Option<String>,
}

impl OidcPlayer {
  pub fn nickname(&self) -> Option<&str> {
    self
      .preferred_username
      .as_deref()
      .or(self.nickname.as_deref())
      .or(self.name.as_deref())
  }

  /// A valid nickname made of what the provider knows about the player, if it
  /// knows anything. The email and the subject are never used, since nicknames
  /// are public.
  pub fn suggested_nickname(&self) -> Option<String> {
    self
      .nickname()
      .map(|nickname| {
        // Sanitize the nickname by replacing invalid characters with underscores
        // and cutting it to the length the database allows.
        nickname
          .chars()
          .map(|c| if c.is_alphanumeric() { c } else { '_' })
          .take(NICKNAME_MAX_LENGTH)
          .collect::<String>()
      })
      .filter(|nickname| nickname.chars().count() >= NICKNAME_MIN_LENGTH)
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, sqlx::Type)]
/// The color is the player who lost, e.g. `ResignedRed` means that red resigned.
#[sqlx(type_name = "gameresult")]
#[sqlx(rename_all = "lowercase")]
pub enum GameResult {
  ResignedRed,
  ResignedBlack,
  GroundedRed,
  GroundedBlack,
  TimeOutRed,
  TimeOutBlack,
  DrawAgreement,
  DrawGrounded,
}

#[derive(Debug, Clone, PartialEq, Eq, sqlx::FromRow)]
pub struct Game {
  pub id: Uuid,
  pub red_player_id: Uuid,
  pub black_player_id: Uuid,
  pub start_time: PrimitiveDateTime,
  pub width: i32,
  pub height: i32,
  pub total_time_ms: i64,
  /// The delay for `TimeControl::Delay`.
  pub increment_ms: i64,
  pub time_control: TimeControl,
  pub opening: Opening,
  /// How many of the first moves are the opening, put before the clocks start.
  pub opening_moves_count: i16,
  pub finish_time: Option<PrimitiveDateTime>,
  pub result: Option<GameResult>,
}

#[derive(Debug, Clone, PartialEq, Eq, sqlx::FromRow)]
pub struct Move {
  pub game_id: Uuid,
  pub player: Color,
  pub number: i16,
  pub x: i16,
  pub y: i16,
  pub timestamp: PrimitiveDateTime,
}

#[derive(Debug, Clone, PartialEq, Eq, sqlx::FromRow)]
pub struct DrawOffer {
  pub game_id: Uuid,
  pub player: Color,
  pub offer: bool,
  /// How many moves the game had. The offer is valid until the next move.
  pub moves_count: i16,
  pub timestamp: PrimitiveDateTime,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GameWithMoves {
  pub game: Game,
  pub moves: Vec<Move>,
}

/// A game without a result, to continue after a restart.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnfinishedGame {
  pub game: Game,
  pub moves: Vec<Move>,
  /// The player whose draw offer is pending, made after the last move.
  pub draw_offer: Option<Color>,
}

/// A part of the finished games of a player.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlayerGames {
  pub games: Vec<Game>,
  /// How many finished games the player has at all.
  pub total: u32,
}

pub trait Db {
  /// Finds the player an OIDC identity belongs to and saves its new claims. An
  /// unknown identity is linked to the player with the same verified email.
  async fn find_player(&self, oidc_player: &OidcPlayer) -> Result<Option<Player>>;
  /// Creates a player for an OIDC identity. Returns `None` if the nickname is
  /// taken.
  async fn create_player(&self, oidc_player: &OidcPlayer, nickname: &str) -> Result<Option<Player>>;
  #[cfg(feature = "test")]
  async fn get_or_create_test_player(&self, name: String) -> Result<Player>;
  async fn get_player(&self, player_id: Uuid) -> Result<Player>;
  /// Finds the bot a token belongs to by the token's hash.
  async fn get_bot_by_token_hash(&self, token_hash: &[u8]) -> Result<Option<Player>>;
  /// Creates a bot account with a single token.
  async fn create_bot(&self, nickname: String, token_hash: Vec<u8>) -> Result<Player>;
  /// Replaces all tokens of a bot with a new one.
  #[cfg_attr(feature = "in-memory", allow(dead_code))]
  async fn reset_bot_token(&self, nickname: String, token_hash: Vec<u8>) -> Result<Player>;
  async fn get_players(&self, player_ids: &[Uuid]) -> Result<Vec<Player>>;
  async fn create_game(&self, game: Game, opening_moves: Vec<Move>) -> Result<()>;
  async fn create_move(&self, m: Move) -> Result<()>;
  async fn create_draw_offer(&self, draw_offer: DrawOffer) -> Result<()>;
  /// Returns `false` without changing anything if the nickname is taken.
  async fn update_player_nickname(&self, player_id: Uuid, nickname: &str) -> Result<bool>;
  /// Nicknames that differ only by case are considered the same.
  async fn is_nickname_available(&self, nickname: &str) -> Result<bool>;
  async fn get_player_by_nickname(&self, nickname: &str) -> Result<Option<Player>>;
  async fn get_game(&self, game_id: Uuid) -> Result<GameWithMoves>;
  async fn get_unfinished_games(&self) -> Result<Vec<UnfinishedGame>>;
  /// Finished games of a player, starting with the latest one.
  async fn get_player_games(&self, player_id: Uuid, offset: u64, limit: u32) -> Result<PlayerGames>;
  /// Ends a game atomically: saves its last move if there is one, sets the
  /// result and updates the ratings. `update` gets the current state of the
  /// red and black players and returns their new ratings. Returns the updated
  /// players. Fails without changing anything if the game already has a result.
  async fn finish_game<F>(
    &self,
    game_id: Uuid,
    finish_time: PrimitiveDateTime,
    result: GameResult,
    last_move: Option<Move>,
    update: F,
  ) -> Result<(Player, Player)>
  where
    F: FnOnce(&Player, &Player) -> (Rating, Rating) + Send;
}
