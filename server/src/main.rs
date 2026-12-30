use crate::db::Db;
use anyhow::Result;
use cookie::time::{Duration as CookieDuration, OffsetDateTime};
use cookie::{Cookie, CookieJar, Expiration, Key, SameSite};
use futures::channel::mpsc::{self, Receiver, Sender};
use futures_util::{
  FutureExt, SinkExt, StreamExt,
  stream::{SplitSink, SplitStream},
};
use ids::*;
use itertools::Itertools;
use openidconnect::{
  AccessTokenHash, AuthorizationCode, ClaimsVerificationError, CsrfToken, EndpointMaybeSet, EndpointNotSet,
  EndpointSet, Nonce, OAuth2TokenResponse, PkceCodeChallenge, PkceCodeVerifier, Scope, SignatureVerificationError,
  TokenResponse,
  core::{CoreAuthenticationFlow, CoreClient, CoreProviderMetadata},
};
use oppai_field::{field::Field, player::Player};
use rand::make_rng;
use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use skillratings::{
  Outcomes,
  glicko2::{Glicko2Config, Glicko2Rating, glicko2},
};
#[cfg(not(feature = "in-memory"))]
use sqlx::postgres::{PgConnectOptions, PgPoolOptions};
use state::{FieldSize, Game, GameConfig, GameState, GameTime, OpenGame, State};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use time::PrimitiveDateTime;
use tokio::sync::Mutex;
use tokio::{
  net::{TcpListener, TcpStream},
  signal::unix::{SignalKind, signal},
  sync::RwLock,
  time::MissedTickBehavior,
};
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::Request;
use tokio_tungstenite::tungstenite::protocol::{CloseFrame, frame::coding::CloseCode};
use tokio_util::{sync::CancellationToken, task::TaskTracker};
use uuid::{Builder, Uuid};

mod config;
mod db;
mod ids;
mod message;
mod state;
#[cfg(all(test, feature = "in-memory"))]
mod tests;

impl From<message::Opening> for db::Opening {
  fn from(opening: message::Opening) -> Self {
    match opening {
      message::Opening::Cross => db::Opening::Cross,
      message::Opening::TripleCross => db::Opening::TripleCross,
      message::Opening::QuadrupleCross => db::Opening::QuadrupleCross,
      message::Opening::Custom => db::Opening::Custom,
    }
  }
}

impl From<db::Opening> for message::Opening {
  fn from(opening: db::Opening) -> Self {
    match opening {
      db::Opening::Cross => message::Opening::Cross,
      db::Opening::TripleCross => message::Opening::TripleCross,
      db::Opening::QuadrupleCross => message::Opening::QuadrupleCross,
      db::Opening::Custom => message::Opening::Custom,
    }
  }
}

impl From<message::TimeControl> for db::TimeControl {
  fn from(control: message::TimeControl) -> Self {
    match control {
      message::TimeControl::Fischer => db::TimeControl::Fischer,
      message::TimeControl::Delay => db::TimeControl::Delay,
    }
  }
}

impl From<db::TimeControl> for message::TimeControl {
  fn from(control: db::TimeControl) -> Self {
    match control {
      db::TimeControl::Fischer => message::TimeControl::Fischer,
      db::TimeControl::Delay => message::TimeControl::Delay,
    }
  }
}

impl From<db::Player> for message::Player {
  fn from(player: db::Player) -> Self {
    message::Player {
      nickname: player.nickname,
      rating: player.rating,
      deviation: player.deviation,
      volatility: player.volatility,
      bot: player.is_bot,
    }
  }
}

/// The color in a result is the player who lost, e.g. `ResignedRed` means
/// that red resigned.
impl From<&message::GameResult> for db::GameResult {
  fn from(result: &message::GameResult) -> Self {
    use message::{DrawReason, GameResult, WinReason};
    match *result {
      GameResult::Win { winner, reason } => match (reason, winner.next()) {
        (WinReason::Resigned, Player::Red) => db::GameResult::ResignedRed,
        (WinReason::Resigned, Player::Black) => db::GameResult::ResignedBlack,
        (WinReason::Grounded, Player::Red) => db::GameResult::GroundedRed,
        (WinReason::Grounded, Player::Black) => db::GameResult::GroundedBlack,
        (WinReason::TimeOut, Player::Red) => db::GameResult::TimeOutRed,
        (WinReason::TimeOut, Player::Black) => db::GameResult::TimeOutBlack,
      },
      GameResult::Draw {
        reason: DrawReason::Agreement,
      } => db::GameResult::DrawAgreement,
      GameResult::Draw {
        reason: DrawReason::Grounded,
      } => db::GameResult::DrawGrounded,
    }
  }
}

impl From<db::GameResult> for message::GameResult {
  fn from(result: db::GameResult) -> Self {
    use message::{DrawReason, GameResult, WinReason};
    let win = |loser: Player, reason| GameResult::Win {
      winner: loser.next(),
      reason,
    };
    match result {
      db::GameResult::ResignedRed => win(Player::Red, WinReason::Resigned),
      db::GameResult::ResignedBlack => win(Player::Black, WinReason::Resigned),
      db::GameResult::GroundedRed => win(Player::Red, WinReason::Grounded),
      db::GameResult::GroundedBlack => win(Player::Black, WinReason::Grounded),
      db::GameResult::TimeOutRed => win(Player::Red, WinReason::TimeOut),
      db::GameResult::TimeOutBlack => win(Player::Black, WinReason::TimeOut),
      db::GameResult::DrawAgreement => GameResult::Draw {
        reason: DrawReason::Agreement,
      },
      db::GameResult::DrawGrounded => GameResult::Draw {
        reason: DrawReason::Grounded,
      },
    }
  }
}

fn primitive(time: SystemTime) -> PrimitiveDateTime {
  let offset = OffsetDateTime::from(time);
  PrimitiveDateTime::new(offset.date(), offset.time())
}

impl From<&db::Game> for GameTime {
  fn from(game: &db::Game) -> Self {
    GameTime {
      total: Duration::from_millis(game.total_time_ms as u64),
      increment: Duration::from_millis(game.increment_ms as u64),
      control: game.time_control.into(),
    }
  }
}

impl From<GameTime> for message::GameTime {
  fn from(time: GameTime) -> Self {
    message::GameTime {
      total: time.total,
      increment: time.increment,
      control: time.control,
    }
  }
}

impl From<message::GameTime> for GameTime {
  fn from(time: message::GameTime) -> Self {
    GameTime {
      total: time.total,
      increment: time.increment,
      control: time.control,
    }
  }
}

impl From<&db::Game> for message::GameConfig {
  fn from(game: &db::Game) -> Self {
    message::GameConfig {
      size: message::FieldSize {
        width: game.width as u32,
        height: game.height as u32,
      },
      time: GameTime::from(game).into(),
      opening: game.opening.into(),
    }
  }
}

/// Replays the clocks from the move timestamps. Returns the clocks as of the
/// last move and the time of that move.
fn replay_clocks(game: &db::Game, moves: &[db::Move]) -> (Duration, Duration, PrimitiveDateTime) {
  let time = GameTime::from(game);

  let mut red_time = time.total;
  let mut black_time = time.total;
  let mut last_move_timestamp = game.start_time;

  for (i, m) in moves.iter().enumerate() {
    let elapsed = Duration::try_from(m.timestamp - last_move_timestamp).unwrap_or_default();
    last_move_timestamp = m.timestamp;
    // Opening moves are pre-placed before the clocks start.
    if i < game.opening_moves_count as usize {
      continue;
    }
    match m.player {
      db::Color::Red => red_time = time.complete_move(red_time, elapsed),
      db::Color::Black => black_time = time.complete_move(black_time, elapsed),
    }
  }

  (red_time, black_time, last_move_timestamp)
}

/// Whether a game can be started from the position the moves make: all of them
/// are possible and the game isn't over yet.
fn is_position_valid<R: Rng>(size: &message::FieldSize, moves: &[message::Move], rng: &mut R) -> bool {
  let mut field = Field::new_from_rng(size.width, size.height, rng);
  moves.iter().all(|m| {
    let message::Coordinate { x, y } = m.coordinate;
    // Coordinates outside of the field would wrap to other points.
    let put = x < size.width && y < size.height && field.put_point(field.to_pos(x, y), m.player);
    if put {
      field.update_grounded();
    }
    put
  }) && !field.is_game_over(0)
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
struct CookieData {
  player_id: PlayerId,
  expires_at: SystemTime,
}

/// Messages waiting to be sent to a connection. A connection is dropped when
/// its buffer is full, so it must fit bursts: everyone reconnecting after a
/// restart sends a message per player to every connection.
const CONNECTION_BUFFER: usize = 4096;

/// How long a closing connection may take to receive the messages it's still
/// to be sent.
const CLOSE_TIMEOUT: Duration = Duration::from_secs(5);

/// How often connections are checked and kept from being closed by proxies as
/// idle ones.
const HEARTBEAT_INTERVAL: Duration = Duration::from_millis(if cfg!(test) { 100 } else { 25_000 });

/// How long a client may stay silent. It answers every heartbeat, so a longer
/// silence means that the connection is lost, even if it wasn't closed. Must
/// be longer than `HEARTBEAT_INTERVAL`.
const CLIENT_TIMEOUT: Duration = Duration::from_millis(if cfg!(test) { 500 } else { 80_000 });

/// How long connections and games may take to finish what they are doing when
/// the server stops. Must be longer than `CLOSE_TIMEOUT`.
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(10);

/// How long the metadata of the OIDC provider is used before asking for it
/// again.
const PROVIDER_METADATA_TTL: Duration = Duration::from_secs(5 * 60);

/// How long a new player may choose a nickname before having to sign in again.
const REGISTRATION_TTL: Duration = Duration::from_secs(60 * 60);

/// How many games there are on a page of a profile.
const PROFILE_PAGE_SIZE: u32 = 20;

/// How many open games a bot can have for its opponents to choose from. People
/// can have only one.
const MAX_BOT_OPEN_GAMES: usize = 10;

/// Generates a random bot token. Only its hash is stored, so it's shown once.
fn generate_bot_token<R: Rng>(rng: &mut R) -> String {
  hex::encode(rng.random::<[u8; 32]>())
}

/// Tokens are random 256-bit values, so a plain hash is enough to store them:
/// there is nothing to brute-force.
fn hash_bot_token(token: &str) -> Vec<u8> {
  Sha256::digest(token.as_bytes()).to_vec()
}

type OidcClient =
  CoreClient<EndpointSet, EndpointNotSet, EndpointNotSet, EndpointNotSet, EndpointMaybeSet, EndpointMaybeSet>;

#[derive(Debug, Serialize, Deserialize)]
struct AuthStateCookie {
  pkce_verifier: PkceCodeVerifier,
  nonce: Nonce,
  csrf_state: CsrfToken,
  remember_me: bool,
}

/// Someone who has signed in with the OIDC provider, but has no player yet.
#[derive(Debug, Serialize, Deserialize)]
struct RegistrationCookie {
  oidc_player: db::OidcPlayer,
  remember_me: bool,
  expires_at: SystemTime,
}

struct SessionShared {
  #[cfg(not(feature = "in-memory"))]
  db: db::SqlxDb,
  #[cfg(feature = "in-memory")]
  db: db::InMemoryDb,
  http_client: reqwest::Client,
  cookie_key: Key,
  oidc: config::OidcConfig,
  /// The metadata of the OIDC provider with its signing keys, and when it was
  /// requested.
  provider_metadata: std::sync::Mutex<Option<(Instant, CoreProviderMetadata)>>,
  /// Cancelled when the server stops. Whatever changes games must finish what
  /// it has started, but not start anything new.
  shutdown: CancellationToken,
  /// Connections and game timers, to wait for them when the server stops.
  tasks: TaskTracker,
}

impl SessionShared {
  /// The metadata of the OIDC provider, cached for a short time. `refresh`
  /// requests it again even if it's cached.
  async fn provider_metadata(&self, refresh: bool) -> Result<CoreProviderMetadata> {
    if !refresh
      && let Some((requested_at, metadata)) = &*self.provider_metadata.lock().unwrap()
      && requested_at.elapsed() < PROVIDER_METADATA_TTL
    {
      return Ok(metadata.clone());
    }

    // Not under the lock, so that a slow request doesn't hold up others. At
    // worst a few of them are made at once.
    let requested_at = Instant::now();
    let metadata = CoreProviderMetadata::discover_async(self.oidc.issuer_url.clone(), &self.http_client).await?;
    *self.provider_metadata.lock().unwrap() = Some((requested_at, metadata.clone()));
    Ok(metadata)
  }

  /// Ends a game by resignation or agreement. Must be called under the
  /// game's lock, so that no move or other result comes in between. The
  /// result is saved first, so if that fails the game goes on.
  async fn finish(
    &self,
    state: &State,
    game_id: GameId,
    game: &Game,
    game_state: &mut GameState,
    result: message::GameResult,
  ) -> Result<FinishedGame> {
    let now = Instant::now();
    let time_left = game_state.time_left(&game.config.time, now);
    let players = self
      .save_result(game_id, game_state.timestamp(now), &result, None)
      .await?;
    game_state.finished = true;
    game_state.timer.abort();
    state.games.pin().remove(&game_id);
    Ok(FinishedGame {
      result,
      time_left,
      players: Some(players),
    })
  }

  /// Saves the result of a game together with the new ratings, and the move
  /// that ended it if there is one. Returns the updated red and black players.
  async fn save_result(
    &self,
    game_id: GameId,
    finish_time: SystemTime,
    result: &message::GameResult,
    last_move: Option<db::Move>,
  ) -> Result<(message::Player, message::Player)> {
    let outcome = match result {
      message::GameResult::Win {
        winner: Player::Red, ..
      } => Outcomes::WIN,
      message::GameResult::Win {
        winner: Player::Black, ..
      } => Outcomes::LOSS,
      message::GameResult::Draw { .. } => Outcomes::DRAW,
    };
    let glicko = |player: &db::Player| Glicko2Rating {
      rating: player.rating,
      deviation: player.deviation,
      volatility: player.volatility,
    };
    let rating = |rating: Glicko2Rating| db::Rating {
      rating: rating.rating,
      deviation: rating.deviation,
      volatility: rating.volatility,
    };

    let (red_player, black_player) = self
      .db
      .finish_game(
        game_id.0,
        primitive(finish_time),
        result.into(),
        last_move,
        |red_player, black_player| {
          let (new_red, new_black) = glicko2(
            &glicko(red_player),
            &glicko(black_player),
            &outcome,
            &Glicko2Config::default(),
          );
          (rating(new_red), rating(new_black))
        },
      )
      .await?;

    Ok((red_player.into(), black_player.into()))
  }

  /// Announces the result of a game and the new ratings.
  async fn announce_result(state: &State, game_id: GameId, game: &Game, finished: FinishedGame) {
    // Not only to the watchers, since everyone has the game in the list.
    state
      .send_to_all(message::Response::GameResult {
        game_id,
        time_left: finished.time_left,
        result: finished.result,
      })
      .await;

    if let Some((red_player, black_player)) = finished.players {
      state
        .send_to_all(message::Response::RatingsUpdated {
          game_id,
          red_player_id: game.red_player_id,
          red_player,
          black_player_id: game.black_player_id,
          black_player,
        })
        .await;
    }
  }
}

/// The end of a game to announce.
struct FinishedGame {
  result: message::GameResult,
  time_left: message::TimeLeft,
  /// The red and black players with their new ratings, unless saving failed.
  players: Option<(message::Player, message::Player)>,
}

/// Ends the game by timeout after `duration`, unless a move is made before,
/// which is detected by the moves count.
fn spawn_timeout_task(
  state: Arc<State>,
  shared: Arc<SessionShared>,
  game_id: GameId,
  moves_count: usize,
  duration: Duration,
) -> tokio::task::JoinHandle<()> {
  shared.tasks.clone().spawn(async move {
    tokio::select! {
      biased;
      // The game continues after the restart.
      _ = shared.shutdown.cancelled() => return,
      _ = tokio::time::sleep(duration) => {}
    }

    let Some(game) = state.games.pin().get(&game_id).cloned() else {
      return;
    };
    let mut game_state = game.state.write().await;
    // A move or the end of the game might have come while waiting for the lock.
    if game_state.finished || game_state.field.moves_count() != moves_count {
      return;
    }

    let player = game_state.turn();
    log::info!("Game {} timed out for {:?}", game_id, player);

    let now = Instant::now();
    let mut time_left = game_state.time_left(&game.config.time, now);
    match player {
      Player::Red => time_left.red = Duration::ZERO,
      Player::Black => time_left.black = Duration::ZERO,
    }
    let result = message::GameResult::Win {
      winner: player.next(),
      reason: message::WinReason::TimeOut,
    };

    // The time is out whether the result is saved or not.
    let players = shared
      .save_result(game_id, game_state.timestamp(now), &result, None)
      .await
      .inspect_err(|error| log::error!("Failed to save the result of game {} on timeout: {}", game_id, error))
      .ok();
    game_state.finished = true;
    state.games.pin().remove(&game_id);
    drop(game_state);

    let finished = FinishedGame {
      result,
      time_left,
      players,
    };
    SessionShared::announce_result(&state, game_id, &game, finished).await;
  })
}

struct Session<R: Rng> {
  shared: Arc<SessionShared>,
  rng: R,
  connection_id: ConnectionId,
  player_id: Option<PlayerId>,
  /// Whether the connection is authenticated as a bot with a token.
  is_bot: bool,
  watching: HashSet<GameId>,
}

impl<R: Rng> Session<R> {
  fn new(shared: Arc<SessionShared>, mut rng: R) -> Self {
    let connection_id = ConnectionId(Builder::from_random_bytes(rng.random()).into_uuid());
    Session {
      shared,
      rng,
      connection_id,
      player_id: None,
      is_bot: false,
      watching: HashSet::new(),
    }
  }

  fn player_id(&self) -> Result<PlayerId> {
    self
      .player_id
      .ok_or_else(|| anyhow::anyhow!("unauthorized connection {}", self.connection_id))
  }

  async fn oidc_client(&self, refresh: bool) -> Result<OidcClient> {
    let client = CoreClient::from_provider_metadata(
      self.shared.provider_metadata(refresh).await?,
      self.shared.oidc.client_id.clone(),
      self.shared.oidc.client_secret.clone(),
    )
    .set_redirect_uri(self.shared.oidc.redirect_url.clone());
    Ok(client)
  }

  async fn get_auth_url(&mut self, state: &State, remember_me: bool) -> Result<()> {
    let (pkce_challenge, pkce_verifier) = PkceCodeChallenge::new_random_sha256();
    let oidc_client = self.oidc_client(false).await?;
    let (auth_url, csrf_state, nonce) = oidc_client
      .authorize_url(
        CoreAuthenticationFlow::AuthorizationCode,
        CsrfToken::new_random,
        Nonce::new_random,
      )
      .add_scope(Scope::new("email".to_string()))
      .add_scope(Scope::new("profile".to_string()))
      .set_pkce_challenge(pkce_challenge)
      .url();

    let mut jar = CookieJar::new();
    let auth_state_cookie = Cookie::build((
      "kropki_auth",
      serde_json::to_string(&AuthStateCookie {
        pkce_verifier,
        nonce,
        csrf_state,
        remember_me,
      })?,
    ))
    .build();
    jar.private_mut(&self.shared.cookie_key).add(auth_state_cookie);
    let auth_cookie = jar.get("kropki_auth").unwrap().value().to_string();

    state
      .send_to_connection(
        self.connection_id,
        message::Response::AuthUrl {
          url: auth_url.to_string(),
          auth_cookie,
        },
      )
      .await?;

    Ok(())
  }

  async fn auth(&mut self, state: &State, oidc_code: String, oidc_state: String, auth_cookie: String) -> Result<()> {
    let mut jar = CookieJar::new();
    jar.add(Cookie::new("kropki_auth", auth_cookie));
    let auth_state = jar
      .private(&self.shared.cookie_key)
      .get("kropki_auth")
      .and_then(|cookie| serde_json::from_str::<AuthStateCookie>(cookie.value()).ok())
      .ok_or_else(|| anyhow::anyhow!("invalid auth cookie for connection {}", self.connection_id))?;

    if auth_state.csrf_state.secret() != CsrfToken::new(oidc_state).secret() {
      anyhow::bail!("invalid csrf token for connection {}", self.connection_id);
    }

    let mut oidc_client = self.oidc_client(false).await?;

    let token_response = oidc_client
      .exchange_code(AuthorizationCode::new(oidc_code))?
      .set_pkce_verifier(auth_state.pkce_verifier)
      .request_async(&self.shared.http_client)
      .await?;

    let id_token = token_response.id_token().ok_or_else(|| {
      anyhow::anyhow!(
        "server did not return an ID token for connection {}",
        self.connection_id
      )
    })?;
    // The provider might have changed its keys since they were cached.
    let unknown_key = matches!(
      id_token.claims(&oidc_client.id_token_verifier(), &auth_state.nonce),
      Err(ClaimsVerificationError::SignatureVerification(
        SignatureVerificationError::NoMatchingKey
      ))
    );
    if unknown_key {
      oidc_client = self.oidc_client(true).await?;
    }
    let id_token_verifier = oidc_client.id_token_verifier();
    let claims = id_token.claims(&id_token_verifier, &auth_state.nonce)?;

    if let Some(expected_access_token_hash) = claims.access_token_hash() {
      let actual_access_token_hash = AccessTokenHash::from_token(
        token_response.access_token(),
        id_token.signing_alg()?,
        id_token.signing_key(&id_token_verifier)?,
      )?;
      if actual_access_token_hash != *expected_access_token_hash {
        anyhow::bail!("invalid access token for connection {}", self.connection_id);
      }
    }

    let oidc_player = db::OidcPlayer {
      subject: claims.subject().to_string(),
      email: claims.email().map(|email| email.to_string()),
      email_verified: claims.email_verified(),
      name: claims
        .name()
        .and_then(|name| name.get(None))
        .map(|name| name.to_string()),
      nickname: claims
        .nickname()
        .and_then(|nickname| nickname.get(None))
        .map(|nickname| nickname.to_string()),
      preferred_username: claims
        .preferred_username()
        .map(|preferred_username| preferred_username.to_string()),
    };

    match self.shared.db.find_player(&oidc_player).await? {
      Some(player) => self.sign_in(state, player, auth_state.remember_me).await,
      None => self.ask_registration(state, oidc_player, auth_state.remember_me).await,
    }
  }

  /// Asks a new player to choose a nickname. Nothing is saved until then, the
  /// client gets everything needed to create the player encrypted.
  async fn ask_registration(&self, state: &State, oidc_player: db::OidcPlayer, remember_me: bool) -> Result<()> {
    let suggestion = oidc_player.suggested_nickname();
    let mut jar = CookieJar::new();
    jar.private_mut(&self.shared.cookie_key).add(Cookie::new(
      "kropki_registration",
      serde_json::to_string(&RegistrationCookie {
        oidc_player,
        remember_me,
        expires_at: SystemTime::now() + REGISTRATION_TTL,
      })?,
    ));
    let registration = jar.get("kropki_registration").unwrap().value().to_string();

    state
      .send_to_connection(
        self.connection_id,
        message::Response::ChooseNickname {
          registration: Some(registration),
          suggestion,
        },
      )
      .await
  }

  /// Asks the signed in player to replace a generated nickname.
  async fn ask_nickname(&self, state: &State) -> Result<()> {
    state
      .send_to_connection(
        self.connection_id,
        message::Response::ChooseNickname {
          registration: None,
          suggestion: None,
        },
      )
      .await
  }

  async fn sign_in(&mut self, state: &State, player: db::Player, remember_me: bool) -> Result<()> {
    let player_id = PlayerId(player.id);
    let needs_nickname = player.needs_nickname();

    // Signing in again replaces the previous player of the connection.
    self.sign_out(state).await;
    self.player_id = Some(player_id);
    state.insert_players_connection(player_id, self.connection_id);

    state
      .send_to_all(message::Response::PlayerJoined {
        player_id,
        player: player.into(),
      })
      .await;

    let duration = if remember_me {
      CookieDuration::weeks(12)
    } else {
      CookieDuration::weeks(1)
    };
    let mut jar = CookieJar::new();
    let cookie = Cookie::build((
      "kropki",
      serde_json::to_string(&CookieData {
        player_id,
        expires_at: SystemTime::now() + duration,
      })
      .unwrap(),
    ))
    .path("/")
    .expires(if remember_me {
      Expiration::DateTime(OffsetDateTime::now_utc() + duration)
    } else {
      Expiration::Session
    })
    .same_site(SameSite::Strict)
    .secure(true)
    .build();
    jar.private_mut(&self.shared.cookie_key).add(cookie);

    state
      .send_to_connection(
        self.connection_id,
        message::Response::Auth {
          player_id,
          cookie: jar.get("kropki").unwrap().to_string(),
        },
      )
      .await?;

    if needs_nickname {
      self.ask_nickname(state).await?;
    }

    Ok(())
  }

  #[cfg(feature = "test")]
  async fn auth_test(&mut self, state: &State, name: String) -> Result<()> {
    let player = self.shared.db.get_or_create_test_player(name).await?;
    self.sign_in(state, player, false).await
  }

  async fn init(&self, state: &State, tx: Sender<message::Response>) -> Result<()> {
    let player = if let Some(player_id) = self.player_id {
      Some(self.shared.db.get_player(player_id.0).await?)
    } else {
      None
    };

    // lock connection before inserting so we can be sure we send init message before any update
    let connection = Arc::new(Mutex::new(tx));
    let connection_c = connection.clone();
    let mut connection_c_lock = connection_c.lock().await;

    state.connections.pin().insert(self.connection_id, connection);

    if let Some(player_id) = self.player_id {
      state.insert_players_connection(player_id, self.connection_id);
    }

    let player_ids = state
      .players
      .pin()
      .keys()
      .chain(state.open_games.pin().values().map(|open_game| &open_game.player_id))
      .chain(
        state
          .games
          .pin()
          .values()
          .flat_map(|game| [&game.black_player_id, &game.red_player_id].into_iter()),
      )
      .map(|player_id| player_id.0)
      .unique()
      .collect::<Vec<_>>();
    let mut players = self
      .shared
      .db
      .get_players(&player_ids)
      .await?
      .into_iter()
      .map(|player| (player.id, player.into()))
      .collect::<HashMap<_, _>>();

    let open_games = state
      .open_games
      .pin()
      .iter()
      .flat_map(|(&game_id, open_game)| {
        players
          .get(&open_game.player_id.0)
          .map(|player: &message::Player| {
            (
              game_id,
              message::OpenGame {
                player_id: open_game.player_id,
                player: player.clone(),
                opponent_id: open_game.opponent_id,
                color: open_game.color,
                config: message::GameConfig {
                  size: message::FieldSize {
                    width: open_game.config.size.width,
                    height: open_game.config.size.height,
                  },
                  time: open_game.config.time.clone().into(),
                  opening: open_game.config.opening,
                },
              },
            )
          })
          .into_iter()
      })
      .collect();
    let games = state
      .games
      .pin()
      .iter()
      .flat_map(|(&game_id, game)| {
        players
          .get(&game.red_player_id.0)
          .zip(players.get(&game.black_player_id.0))
          .map(|(red_player, black_player)| {
            (
              game_id,
              message::Game {
                red_player_id: game.red_player_id,
                black_player_id: game.black_player_id,
                red_player: red_player.clone(),
                black_player: black_player.clone(),
                config: message::GameConfig {
                  size: message::FieldSize {
                    width: game.config.size.width,
                    height: game.config.size.height,
                  },
                  time: game.config.time.clone().into(),
                  opening: game.config.opening,
                },
              },
            )
          })
          .into_iter()
      })
      .collect();
    let players = state
      .players
      .pin()
      .keys()
      .flat_map(|&player_id| {
        players
          .remove(&player_id.0)
          .map(|player| (player_id, player))
          .into_iter()
      })
      .collect();

    let init = message::Response::Init {
      player_id: self.player_id,
      players,
      open_games,
      games,
    };
    connection_c_lock.send(init).await?;

    // Sending to others takes their locks, so it can't be done under our own:
    // two connections initialized at once would wait for each other forever,
    // and so would everyone sending something to all.
    drop(connection_c_lock);
    if let Some(player) = player {
      let needs_nickname = player.needs_nickname();
      state
        .send_to_all_except(
          self.connection_id,
          message::Response::PlayerJoined {
            player_id: PlayerId(player.id),
            player: player.into(),
          },
        )
        .await;
      if needs_nickname {
        self.ask_nickname(state).await?;
      }
    }

    Ok(())
  }

  async fn finalize(&self, state: &State) {
    let connection = state.connections.pin().remove(&self.connection_id).cloned();
    if let Some(connection) = connection {
      connection.lock().await.close_channel();
    }

    for &game_id in &self.watching {
      state.unsubscribe(self.connection_id, game_id);
    }

    if let Some(player_id) = self.player_id
      && state.remove_players_connection(player_id, self.connection_id)
    {
      state.send_to_all(message::Response::PlayerLeft { player_id }).await;
    }
  }

  async fn sign_out(&mut self, state: &State) {
    self.is_bot = false;
    if let Some(player_id) = self.player_id {
      self.player_id = None;
      if state.remove_players_connection(player_id, self.connection_id) {
        state.send_to_all(message::Response::PlayerLeft { player_id }).await;
      }
    }
  }

  async fn create(
    &mut self,
    state: &State,
    config: message::GameConfig,
    opponent: Option<String>,
    color: Player,
    position: Option<Vec<message::Move>>,
  ) -> Result<()> {
    if !config.is_valid() {
      anyhow::bail!(
        "invalid game config {:?} from connection {}",
        config,
        self.connection_id
      );
    }

    if position.is_some() != (config.opening == message::Opening::Custom) {
      anyhow::bail!(
        "a position must be given only for the custom opening, connection {}",
        self.connection_id
      );
    }

    let player_id = if let Some(player_id) = self.player_id {
      player_id
    } else {
      anyhow::bail!(
        "attempt to create a game from an unauthorized connection {}",
        self.connection_id
      )
    };

    if let Some(position) = &position
      && !is_position_valid(&config.size, position, &mut self.rng)
    {
      anyhow::bail!("invalid position to start from given by player {}", player_id);
    }

    let opponent_id = if let Some(opponent) = opponent {
      let opponent = self
        .shared
        .db
        .get_player_by_nickname(&opponent)
        .await?
        .ok_or_else(|| anyhow::anyhow!("no player with nickname {} to create a game for", opponent))?;
      if opponent.id == player_id.0 {
        anyhow::bail!("attempt to create a game for themselves from player {}", player_id);
      }
      Some(PlayerId(opponent.id))
    } else {
      None
    };

    let player = self.shared.db.get_player(player_id.0).await?;

    let _lobby = state.lobby.lock().await;

    // Bots play a single game at a time. A bot opening several games doesn't
    // know yet that somebody has joined one of them, so it's not an error.
    if self.is_bot && state.is_playing(player_id) {
      log::warn!("Bot {} attempted to create a game while playing", player_id);
      return Ok(());
    }

    let max_open_games = if self.is_bot { MAX_BOT_OPEN_GAMES } else { 1 };
    if state.open_games_of(player_id).len() >= max_open_games {
      anyhow::bail!("too many open games for player {}", player_id);
    }

    let game_id = GameId(Builder::from_random_bytes(self.rng.random()).into_uuid());
    let open_game = OpenGame {
      player_id,
      config: GameConfig {
        size: FieldSize {
          width: config.size.width,
          height: config.size.height,
        },
        time: config.time.clone().into(),
        opening: config.opening,
      },
      opponent_id,
      color,
      position,
    };

    state.open_games.pin().insert(game_id, open_game);

    state
      .send_to_all(message::Response::Create {
        game_id,
        open_game: message::OpenGame {
          player_id,
          player: player.into(),
          config,
          opponent_id,
          color,
        },
      })
      .await;

    Ok(())
  }

  async fn close(&mut self, state: &State, game_id: GameId) -> Result<()> {
    let player_id = self.player_id()?;

    let _lobby = state.lobby.lock().await;

    if let Some(open_game) = state.open_games.pin().get(&game_id) {
      if player_id != open_game.player_id {
        anyhow::bail!(
          "attempt to close a wrong game {} from connection {}",
          game_id,
          self.connection_id
        )
      }
    } else {
      return Ok(());
    }

    if state.open_games.pin().remove(&game_id).is_some() {
      state.send_to_all(message::Response::Close { game_id }).await;
    }

    Ok(())
  }

  async fn join(&mut self, state: &Arc<State>, game_id: GameId) -> Result<()> {
    let player_id = self.player_id()?;

    let _lobby = state.lobby.lock().await;

    // Bots play a single game at a time.
    if self.is_bot && (state.is_playing(player_id) || !state.open_games_of(player_id).is_empty()) {
      anyhow::bail!("bot {} attempted to join a game while playing", player_id);
    }

    // Checked before removing the game from the lobby, so that a rejected
    // join leaves it there.
    let open_game = if let Some(open_game) = state.open_games.pin().get(&game_id) {
      open_game.clone()
    } else {
      log::warn!(
        "Player {} attempted to join a game {} which dosn't exist",
        player_id,
        game_id
      );
      return Ok(());
    };

    if open_game.player_id == player_id {
      anyhow::bail!("attempt to join own game from player {}", player_id);
    }

    if open_game
      .opponent_id
      .is_some_and(|opponent_id| opponent_id != player_id)
    {
      log::warn!(
        "Player {} attempted to join a game {} created for another player",
        player_id,
        game_id
      );
      return Ok(());
    }

    if state.open_games.pin().remove(&game_id).is_none() {
      log::warn!(
        "Player {} attempted to join a game {} which was taken",
        player_id,
        game_id
      );
      return Ok(());
    }

    if let Err(error) = self.start_game(state, game_id, &open_game, player_id).await {
      // Nobody has seen the game start, so it can be offered again.
      state.open_games.pin().insert(game_id, open_game);
      return Err(error);
    }

    // The creator offered several games to choose from, but plays only one.
    for game_id in state.open_games_of(open_game.player_id) {
      if state.open_games.pin().remove(&game_id).is_some() {
        state.send_to_all(message::Response::Close { game_id }).await;
      }
    }

    Ok(())
  }

  async fn start_game(
    &mut self,
    state: &Arc<State>,
    game_id: GameId,
    open_game: &OpenGame,
    player_id: PlayerId,
  ) -> Result<()> {
    let (red_player_id, black_player_id) = match open_game.color {
      Player::Red => (open_game.player_id, player_id),
      Player::Black => (player_id, open_game.player_id),
    };
    let [player_1, player_2] = self
      .shared
      .db
      .get_players(&[red_player_id.0, black_player_id.0])
      .await?
      .try_into()
      .map_err(|_| anyhow::anyhow!("can't find players {} and {}", red_player_id.0, black_player_id.0))?;
    let [red_player, black_player] = if player_1.id == red_player_id.0 {
      [player_1, player_2]
    } else {
      [player_2, player_1]
    };

    let now = Instant::now();
    let timestamp = SystemTime::now();
    let now_primitive = primitive(timestamp);

    // Create the field and play opening moves.
    let mut field = Field::new_from_rng(open_game.config.size.width, open_game.config.size.height, &mut self.rng);
    let opening_moves = match open_game.config.opening.initial_position() {
      Some(position) => position
        .moves(open_game.config.size.width, open_game.config.size.height, &mut self.rng)
        .into_iter()
        .zip([Player::Red, Player::Black].into_iter().cycle())
        .collect(),
      None => open_game
        .position
        .iter()
        .flatten()
        .map(|m| ((m.coordinate.x, m.coordinate.y), m.player))
        .collect::<Vec<_>>(),
    };
    let mut opening_db_moves = Vec::with_capacity(opening_moves.len());
    for (i, ((x, y), player)) in opening_moves.into_iter().enumerate() {
      let pos = field.to_pos(x, y);
      if field.put_point(pos, player) {
        // Grounding is tracked incrementally, so it must follow every move.
        field.update_grounded();
        opening_db_moves.push(db::Move {
          game_id: game_id.0,
          player: player.into(),
          number: i as i16,
          x: x as i16,
          y: y as i16,
          timestamp: now_primitive,
        });
      }
    }

    self
      .shared
      .db
      .create_game(
        db::Game {
          id: game_id.0,
          red_player_id: red_player_id.0,
          black_player_id: black_player_id.0,
          start_time: now_primitive,
          width: open_game.config.size.width as i32,
          height: open_game.config.size.height as i32,
          total_time_ms: open_game.config.time.total.as_millis() as i64,
          increment_ms: open_game.config.time.increment.as_millis() as i64,
          time_control: open_game.config.time.control.into(),
          opening: open_game.config.opening.into(),
          opening_moves_count: opening_db_moves.len() as i16,
          finish_time: None,
          result: None,
        },
        opening_db_moves,
      )
      .await?;

    let timer = spawn_timeout_task(
      state.clone(),
      self.shared.clone(),
      game_id,
      field.moves_count(),
      open_game.config.time.total + open_game.config.time.delay(),
    );

    let game_state = GameState {
      field,
      red_time: open_game.config.time.total,
      black_time: open_game.config.time.total,
      last_move_time: now,
      last_move_timestamp: timestamp,
      draw_offer: None,
      timer,
      finished: false,
    };
    let game = Game {
      red_player_id,
      black_player_id,
      config: open_game.config.clone(),
      state: Arc::new(RwLock::new(game_state)),
    };

    state.games.pin().insert(game_id, game);

    state
      .send_to_all(message::Response::Start {
        game_id,
        game: message::Game {
          red_player_id,
          black_player_id,
          red_player: red_player.into(),
          black_player: black_player.into(),
          config: message::GameConfig {
            size: message::FieldSize {
              width: open_game.config.size.width,
              height: open_game.config.size.height,
            },
            time: open_game.config.time.clone().into(),
            opening: open_game.config.opening,
          },
        },
      })
      .await;

    Ok(())
  }

  async fn subscribe(&mut self, state: &State, game_id: GameId) -> Result<()> {
    if self.watching.len() > 2 {
      anyhow::bail!("too many subscriptions from a connection {}", self.connection_id);
    }
    if !self.watching.insert(game_id) {
      anyhow::bail!(
        "connection {} already watching the game {}",
        self.connection_id,
        game_id
      );
    }

    state.subscribe(self.connection_id, game_id);

    let game = state.games.pin().get(&game_id).map(|game| {
      (
        game.state.clone(),
        game.red_player_id,
        game.black_player_id,
        game.config.clone(),
      )
    });
    // A game that has just finished is read from the db, with its result.
    let ongoing = match game {
      Some((game_state, red_player_id, black_player_id, config)) => {
        let game_state = game_state.read().await;
        (!game_state.finished).then(|| {
          let moves = game_state
            .field
            .colored_moves()
            .map(|(pos, player)| message::Move {
              coordinate: message::Coordinate {
                x: game_state.field.to_x(pos),
                y: game_state.field.to_y(pos),
              },
              player,
            })
            .collect::<Vec<_>>();
          let now = SystemTime::now();
          (
            moves,
            game_state.draw_offer,
            now,
            game_state.time_left(&config.time, Instant::now()),
            red_player_id,
            black_player_id,
            config,
          )
        })
      }
      None => None,
    };
    let message = if let Some((moves, draw_offer, now, time_left, red_player_id, black_player_id, config)) = ongoing {
      let now_epoch = now.duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default();

      let [player_1, player_2] = self
        .shared
        .db
        .get_players(&[red_player_id.0, black_player_id.0])
        .await?
        .try_into()
        .map_err(|_| anyhow::anyhow!("can't find players {} and {}", red_player_id.0, black_player_id.0))?;
      let [red_player, black_player] = if player_1.id == red_player_id.0 {
        [player_1, player_2]
      } else {
        [player_2, player_1]
      };

      message::Response::GameInit {
        game_id,
        game: message::Game {
          red_player_id,
          black_player_id,
          red_player: red_player.into(),
          black_player: black_player.into(),
          config: message::GameConfig {
            size: message::FieldSize {
              width: config.size.width,
              height: config.size.height,
            },
            time: config.time.clone().into(),
            opening: config.opening,
          },
        },
        moves,
        init_time: now_epoch,
        time_left,
        draw_offer,
        result: None,
      }
    } else {
      let game_with_moves = self.shared.db.get_game(game_id.0).await?;

      let red_player_id = PlayerId(game_with_moves.game.red_player_id);
      let black_player_id = PlayerId(game_with_moves.game.black_player_id);

      let [player_1, player_2] = self
        .shared
        .db
        .get_players(&[game_with_moves.game.red_player_id, game_with_moves.game.black_player_id])
        .await?
        .try_into()
        .map_err(|_| anyhow::anyhow!("can't find players {} and {}", red_player_id, black_player_id))?;

      let [red_player, black_player] = if player_1.id == red_player_id.0 {
        [player_1, player_2]
      } else {
        [player_2, player_1]
      };

      let moves: Vec<message::Move> = game_with_moves
        .moves
        .iter()
        .map(|m| message::Move {
          coordinate: message::Coordinate {
            x: m.x as u32,
            y: m.y as u32,
          },
          player: match m.player {
            db::Color::Red => Player::Red,
            db::Color::Black => Player::Black,
          },
        })
        .collect();

      let result = game_with_moves.game.result.map(message::GameResult::from);

      let now = SystemTime::now();
      let now_epoch = now.duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default();

      let time = GameTime::from(&game_with_moves.game);
      let (red_time, black_time, last_move_timestamp) = replay_clocks(&game_with_moves.game, &game_with_moves.moves);
      let turn = moves.last().map_or(Player::Red, |m| m.player.next());
      let elapsed = game_with_moves
        .game
        .finish_time
        .and_then(|finish_time| Duration::try_from(finish_time - last_move_timestamp).ok())
        .unwrap_or_default();
      let time_left = time.time_left(red_time, black_time, turn, elapsed);

      message::Response::GameInit {
        game_id,
        game: message::Game {
          red_player_id,
          black_player_id,
          red_player: red_player.into(),
          black_player: black_player.into(),
          config: (&game_with_moves.game).into(),
        },
        moves,
        init_time: now_epoch,
        time_left,
        draw_offer: None,
        result,
      }
    };

    state.send_to_connection(self.connection_id, message).await?;

    Ok(())
  }

  fn unsubscribe(&mut self, state: &State, game_id: GameId) -> Result<()> {
    if !self.watching.remove(&game_id) {
      anyhow::bail!("connection {} not watching the game {}", self.connection_id, game_id);
    }

    state.unsubscribe(self.connection_id, game_id);

    Ok(())
  }

  async fn put_point(&self, state: &Arc<State>, game_id: GameId, coordinate: message::Coordinate) -> Result<()> {
    let player_id = self.player_id()?;

    let game = if let Some(game) = state.games.pin().get(&game_id) {
      game.clone()
    } else {
      log::warn!(
        "player {} attempted to put point in a game {} that don't exist",
        player_id,
        game_id,
      );
      return Ok(());
    };
    let Some(player) = game.color(player_id) else {
      anyhow::bail!(
        "player {} attempted to put point in a wrong game {}",
        player_id,
        game_id,
      );
    };
    // Coordinates outside of the field would wrap to other points.
    if coordinate.x >= game.config.size.width || coordinate.y >= game.config.size.height {
      anyhow::bail!(
        "player {} attempted to put point outside of the field {:?} in game {}",
        player_id,
        (coordinate.x, coordinate.y),
        game_id,
      );
    }

    let mut game_state = game.state.write().await;

    if game_state.finished {
      log::warn!(
        "player {} attempted to put point in a finished game {}",
        player_id,
        game_id
      );
      return Ok(());
    }

    if game_state.turn() != player {
      anyhow::bail!(
        "player {} attempted to put point on opponent's turn in a game {}",
        player_id,
        game_id,
      );
    }

    let now = Instant::now();
    let timestamp = game_state.timestamp(now);
    let elapsed = now.duration_since(game_state.last_move_time);
    let time = match player {
      Player::Red => game_state.red_time,
      Player::Black => game_state.black_time,
    };
    if elapsed >= time + game.config.time.delay() {
      // The timer is about to end the game.
      log::warn!(
        "player {} attempted to put point after the time ran out in game {}",
        player_id,
        game_id,
      );
      return Ok(());
    }

    let pos = game_state.field.to_pos(coordinate.x, coordinate.y);
    if !game_state.field.put_point(pos, player) {
      anyhow::bail!(
        "player {} attempted tp put point on a wrong position {:?} in game {}",
        player_id,
        (coordinate.x, coordinate.y),
        game_id,
      );
    }
    game_state.field.update_grounded();

    let result = game_state.field.is_game_over(0).then(|| {
      let field = &game_state.field;
      if field.score_red == field.score_black {
        message::GameResult::Draw {
          reason: message::DrawReason::Grounded,
        }
      } else {
        message::GameResult::Win {
          winner: if field.score_red > field.score_black {
            Player::Red
          } else {
            Player::Black
          },
          reason: message::WinReason::Grounded,
        }
      }
    });

    // Saved before anything else changes, so that if it fails the move can
    // be just undone.
    let db_move = db::Move {
      game_id: game_id.0,
      player: player.into(),
      number: (game_state.field.moves_count() - 1) as i16,
      x: coordinate.x as i16,
      y: coordinate.y as i16,
      timestamp: primitive(timestamp),
    };
    let saved = match &result {
      Some(result) => self
        .shared
        .save_result(game_id, timestamp, result, Some(db_move))
        .await
        .map(Some),
      None => self.shared.db.create_move(db_move).await.map(|()| None),
    };
    let players = match saved {
      Ok(players) => players,
      Err(error) => {
        game_state.field.undo();
        return Err(error);
      }
    };

    game_state.timer.abort();
    let time = game.config.time.complete_move(time, elapsed);
    match player {
      Player::Red => game_state.red_time = time,
      Player::Black => game_state.black_time = time,
    }
    game_state.last_move_time = now;
    game_state.last_move_timestamp = timestamp;
    // An offer is valid until the next move. The clients drop it on their own.
    game_state.draw_offer = None;

    if result.is_some() {
      game_state.finished = true;
      state.games.pin().remove(&game_id);
    } else {
      let opponent_time = match player {
        Player::Red => game_state.black_time,
        Player::Black => game_state.red_time,
      };
      game_state.timer = spawn_timeout_task(
        state.clone(),
        self.shared.clone(),
        game_id,
        game_state.field.moves_count(),
        opponent_time + game.config.time.delay(),
      );
    }

    let time_left = game_state.time_left(&game.config.time, now);

    drop(game_state);

    state
      .send_to_watchers(
        game_id,
        message::Response::PutPoint {
          game_id,
          _move: message::Move { coordinate, player },
          putting_time: SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default(),
          time_left: time_left.clone(),
        },
      )
      .await;

    if let Some(result) = result {
      let finished = FinishedGame {
        result,
        time_left,
        players,
      };
      SessionShared::announce_result(state, game_id, &game, finished).await;
    }

    Ok(())
  }

  async fn resign(&self, state: &State, game_id: GameId) -> Result<()> {
    let player_id = self.player_id()?;

    let game = if let Some(game) = state.games.pin().get(&game_id) {
      game.clone()
    } else {
      log::warn!(
        "player {} attempted to resign in a game {} that don't exist",
        player_id,
        game_id,
      );
      return Ok(());
    };
    let Some(player) = game.color(player_id) else {
      anyhow::bail!("player {} attempted to resign in a wrong game {}", player_id, game_id);
    };

    let mut game_state = game.state.write().await;
    if game_state.finished {
      log::warn!("Game {} is already finished", game_id);
      return Ok(());
    }

    let result = message::GameResult::Win {
      winner: player.next(),
      reason: message::WinReason::Resigned,
    };
    let finished = self
      .shared
      .finish(state, game_id, &game, &mut game_state, result)
      .await?;
    drop(game_state);

    SessionShared::announce_result(state, game_id, &game, finished).await;

    Ok(())
  }

  async fn draw(&self, state: &State, game_id: GameId) -> Result<()> {
    let player_id = self.player_id()?;

    let game = if let Some(game) = state.games.pin().get(&game_id) {
      game.clone()
    } else {
      log::warn!(
        "player {} attempted to draw in a game {} that don't exist",
        player_id,
        game_id,
      );
      return Ok(());
    };
    let Some(player) = game.color(player_id) else {
      anyhow::bail!("player {} attempted to draw in a wrong game {}", player_id, game_id);
    };

    let mut game_state = game.state.write().await;
    if game_state.finished {
      log::warn!("Game {} is already finished", game_id);
      return Ok(());
    }

    if game_state.draw_offer == Some(player.next()) {
      // Accept the opponent's offer.
      let result = message::GameResult::Draw {
        reason: message::DrawReason::Agreement,
      };
      let finished = self
        .shared
        .finish(state, game_id, &game, &mut game_state, result)
        .await?;
      drop(game_state);

      SessionShared::announce_result(state, game_id, &game, finished).await;
    } else {
      // Make an offer or cancel own one.
      let offer = game_state.draw_offer.is_none();
      self
        .shared
        .db
        .create_draw_offer(db::DrawOffer {
          game_id: game_id.0,
          player: player.into(),
          offer,
          moves_count: game_state.field.moves_count() as i16,
          timestamp: primitive(SystemTime::now()),
        })
        .await?;
      game_state.draw_offer = offer.then_some(player);
      drop(game_state);

      state
        .send_to_watchers(game_id, message::Response::Draw { game_id, player, offer })
        .await;
    }

    Ok(())
  }

  fn is_nickname_valid(nickname: &str) -> bool {
    // The database limits characters, not bytes.
    let length = nickname.chars().count();
    if !(db::NICKNAME_MIN_LENGTH..=db::NICKNAME_MAX_LENGTH).contains(&length) {
      return false;
    }

    if !nickname.chars().all(|c| c.is_alphanumeric() || c == '_') {
      return false;
    }

    true
  }

  async fn is_nickname_available(&self, nickname: &str) -> Result<bool> {
    Ok(
      Self::is_nickname_valid(nickname)
        && !db::is_generated_nickname(nickname)
        && self.shared.db.is_nickname_available(nickname).await?,
    )
  }

  async fn choose_nickname(&mut self, state: &State, nickname: String, registration: Option<String>) -> Result<()> {
    if let Some(registration) = registration {
      self.register(state, nickname, registration).await
    } else {
      self.replace_generated_nickname(state, nickname).await
    }
  }

  /// Creates a player for someone who has signed in for the first time.
  async fn register(&mut self, state: &State, nickname: String, registration: String) -> Result<()> {
    let mut jar = CookieJar::new();
    jar.add(Cookie::new("kropki_registration", registration));
    let Some(registration) = jar
      .private(&self.shared.cookie_key)
      .get("kropki_registration")
      .and_then(|cookie| serde_json::from_str::<RegistrationCookie>(cookie.value()).ok())
      .filter(|registration| registration.expires_at >= SystemTime::now())
    else {
      return state
        .send_to_connection(self.connection_id, message::Response::RegistrationExpired)
        .await;
    };

    // The player might have been created already, e.g. from another tab.
    let mut player = self.shared.db.find_player(&registration.oidc_player).await?;
    if player.is_none() && self.is_nickname_available(&nickname).await? {
      player = self
        .shared
        .db
        .create_player(&registration.oidc_player, &nickname)
        .await?;
      if let Some(player) = player.as_ref() {
        log::info!("Player {} registered as '{}'", player.id, player.nickname);
      }
    }

    match player {
      Some(player) => self.sign_in(state, player, registration.remember_me).await,
      None => self.send_nickname_available(state, nickname, false).await,
    }
  }

  async fn replace_generated_nickname(&self, state: &State, nickname: String) -> Result<()> {
    let player_id = self.player_id()?;
    // The nickname might have been chosen already, e.g. in another tab.
    if !self.shared.db.get_player(player_id.0).await?.needs_nickname() {
      log::warn!("Player {} attempted to change a chosen nickname", player_id);
      return Ok(());
    }

    if !self.is_nickname_available(&nickname).await?
      || !self.shared.db.update_player_nickname(player_id.0, &nickname).await?
    {
      return self.send_nickname_available(state, nickname, false).await;
    }

    log::info!("Player {} changed nickname to '{}'", player_id, nickname);

    let player = self.shared.db.get_player(player_id.0).await?;

    state
      .send_to_all(message::Response::NicknameChanged {
        player_id,
        player: player.into(),
      })
      .await;

    Ok(())
  }

  async fn send_nickname_available(&self, state: &State, nickname: String, available: bool) -> Result<()> {
    state
      .send_to_connection(
        self.connection_id,
        message::Response::NicknameAvailable { nickname, available },
      )
      .await
  }

  async fn check_nickname(&self, state: &State, nickname: String) -> Result<()> {
    let available = self.is_nickname_available(&nickname).await?;
    self.send_nickname_available(state, nickname, available).await
  }

  async fn get_profile(&self, state: &State, player_id: PlayerId, page: u32) -> Result<()> {
    let offset = u64::from(page) * u64::from(PROFILE_PAGE_SIZE);
    let db::PlayerGames { games, total } = self
      .shared
      .db
      .get_player_games(player_id.0, offset, PROFILE_PAGE_SIZE)
      .await?;

    let player_ids = games
      .iter()
      .flat_map(|game| [game.red_player_id, game.black_player_id])
      .chain([player_id.0])
      .unique()
      .collect::<Vec<_>>();
    let players = self
      .shared
      .db
      .get_players(&player_ids)
      .await?
      .into_iter()
      .map(|player| (player.id, player.into()))
      .collect::<HashMap<Uuid, message::Player>>();

    let games = games
      .iter()
      .filter_map(|game| {
        Some(message::PlayedGame {
          game_id: GameId(game.id),
          game: message::Game {
            red_player_id: PlayerId(game.red_player_id),
            black_player_id: PlayerId(game.black_player_id),
            red_player: players.get(&game.red_player_id)?.clone(),
            black_player: players.get(&game.black_player_id)?.clone(),
            config: game.into(),
          },
          start_time: SystemTime::from(game.start_time.assume_utc())
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default(),
          result: game.result?.into(),
        })
      })
      .collect();

    state
      .send_to_connection(
        self.connection_id,
        message::Response::Profile {
          player_id,
          page,
          player: players.get(&player_id.0).cloned(),
          games_count: total,
          pages_count: total.div_ceil(PROFILE_PAGE_SIZE),
          games,
        },
      )
      .await
  }

  async fn accept_connection(mut self, state: Arc<State>, stream: TcpStream) -> Result<()> {
    let shutdown = self.shared.shutdown.clone();
    let mut bot_token = None;
    let handshake = tokio_tungstenite::accept_hdr_async(stream, |request: &Request, response| {
      bot_token = request
        .headers()
        .get("Authorization")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .map(|token| token.trim().to_string());
      let mut jar = CookieJar::new();
      if let Some(cookie) = request
        .headers()
        .get("Cookie")
        .and_then(|cookie| cookie.to_str().ok())
        .and_then(|cookie| {
          Cookie::split_parse(cookie)
            .flat_map(|cookie| cookie.into_iter())
            .find(|cookie| cookie.name() == "kropki")
            .map(|cookie| cookie.into_owned())
        })
      {
        jar.add(cookie);
      }
      self.player_id = jar
        .private(&self.shared.cookie_key)
        .get("kropki")
        .and_then(|cookie| serde_json::from_str(cookie.value()).ok())
        .filter(|data: &CookieData| data.expires_at >= SystemTime::now())
        .map(|data| data.player_id);
      Ok(response)
    });
    let Some(ws_stream) = shutdown.run_until_cancelled(handshake).await else {
      return Ok(());
    };
    let ws_stream = ws_stream?;

    // A token takes precedence over a cookie. An invalid token leaves the
    // connection unauthenticated, so the bot sees it in the init message.
    if let Some(bot_token) = bot_token {
      self.player_id = None;
      if let Some(player) = self
        .shared
        .db
        .get_bot_by_token_hash(&hash_bot_token(&bot_token))
        .await?
      {
        self.player_id = Some(PlayerId(player.id));
        self.is_bot = true;
      } else {
        log::warn!("Invalid bot token for connection {}", self.connection_id);
      }
    }

    let (tx_ws, rx_ws) = ws_stream.split();
    let (tx, rx) = mpsc::channel::<message::Response>(CONNECTION_BUFFER);

    // Requests are never interrupted halfway: when the connection has to be
    // closed, `stop` makes the session finish the current one and end.
    let stop = shutdown.child_token();
    let mut writer = tokio::spawn(send_responses(tx_ws, rx, shutdown, stop.clone()));

    let result = match self.init(&state, tx).await {
      Ok(()) => self.handle_requests(&state, rx_ws, &stop).await,
      Err(error) => Err(error),
    };
    let stopped = stop.is_cancelled();

    // Closes the channel, so the writer ends after sending what is left there.
    self.finalize(&state).await;
    let sent = match tokio::time::timeout(CLOSE_TIMEOUT, &mut writer).await {
      Ok(sent) => sent?,
      Err(_) => {
        writer.abort();
        Err(anyhow::anyhow!("timed out sending the last messages"))
      }
    };

    // If the client has disconnected itself, the rest can't be sent to it.
    if stopped { result.and(sent) } else { result }
  }

  /// Handles requests until the client disconnects, goes silent or `stop` is
  /// cancelled.
  async fn handle_requests(
    &mut self,
    state: &Arc<State>,
    mut rx_ws: SplitStream<WebSocketStream<TcpStream>>,
    stop: &CancellationToken,
  ) -> Result<()> {
    while let Some(message) = stop
      .run_until_cancelled(tokio::time::timeout(CLIENT_TIMEOUT, rx_ws.next()))
      .await
    {
      let Some(message) = message.map_err(|_| anyhow::anyhow!("the client is not responding"))? else {
        break;
      };
      if let Message::Text(message) = message? {
        let message: message::Request = serde_json::from_str(message.as_str())?;
        match message {
          message::Request::GetAuthUrl { remember_me } => self.get_auth_url(state, remember_me).await?,
          message::Request::Auth {
            code: oidc_code,
            state: oidc_state,
            auth_cookie,
          } => self.auth(state, oidc_code, oidc_state, auth_cookie).await?,
          #[cfg(feature = "test")]
          message::Request::AuthTest { name } => self.auth_test(state, name).await?,
          message::Request::SignOut => self.sign_out(state).await,
          message::Request::Create {
            config,
            opponent,
            color,
            position,
          } => self.create(state, config, opponent, color, position).await?,
          message::Request::Close { game_id } => self.close(state, game_id).await?,
          message::Request::Join { game_id } => self.join(state, game_id).await?,
          message::Request::Subscribe { game_id } => self.subscribe(state, game_id).await?,
          message::Request::Unsubscribe { game_id } => self.unsubscribe(state, game_id)?,
          message::Request::PutPoint { game_id, coordinate } => self.put_point(state, game_id, coordinate).await?,
          message::Request::Resign { game_id } => self.resign(state, game_id).await?,
          message::Request::Draw { game_id } => self.draw(state, game_id).await?,
          message::Request::ChooseNickname { nickname, registration } => {
            self.choose_nickname(state, nickname, registration).await?
          }
          message::Request::CheckNickname { nickname } => self.check_nickname(state, nickname).await?,
          message::Request::GetProfile { player_id, page } => self.get_profile(state, player_id, page).await?,
        }
      }
    }

    Ok(())
  }
}

/// Sends responses and heartbeats to a client until the channel is closed.
/// Cancels `stop` at the end, since the session is useless without it.
async fn send_responses(
  mut tx_ws: SplitSink<WebSocketStream<TcpStream>, Message>,
  mut rx: Receiver<message::Response>,
  shutdown: CancellationToken,
  stop: CancellationToken,
) -> Result<()> {
  let _guard = stop.drop_guard();

  let mut heartbeat = tokio::time::interval_at(tokio::time::Instant::now() + HEARTBEAT_INTERVAL, HEARTBEAT_INTERVAL);
  heartbeat.set_missed_tick_behavior(MissedTickBehavior::Delay);

  loop {
    let message = tokio::select! {
      message = rx.next() => match message {
        Some(message) => message,
        None => break,
      },
      _ = heartbeat.tick() => {
        // Clients answer this one on their own, but scripts in a browser don't
        // see it, so there is also a message for them.
        tx_ws.send(Message::Ping(Default::default())).await?;
        message::Response::Ping
      }
    };
    tx_ws
      .send(Message::Text(serde_json::to_string(&message)?.into()))
      .await?;
  }

  if shutdown.is_cancelled() {
    let frame = CloseFrame {
      code: CloseCode::Restart,
      reason: "server restart".into(),
    };
    tx_ws.send(Message::Close(Some(frame))).await?;
  }

  Ok(())
}

/// How long after its clock would have run out an unfinished game is still
/// continued after a restart. Older ones were abandoned, e.g. by a crash, and
/// ending them now would change ratings for long forgotten games.
const RESTORE_GRACE: Duration = Duration::from_secs(60 * 60);

/// Continues the games that were going on when the server stopped. Their
/// clocks are paused while the server is down, so that nobody loses on time
/// because of it.
async fn restore_games<R: Rng>(state: &Arc<State>, shared: &Arc<SessionShared>, rng: &mut R) -> Result<()> {
  let now = SystemTime::now();
  for unfinished in shared.db.get_unfinished_games().await? {
    let game = &unfinished.game;
    let game_id = GameId(game.id);

    let mut field = Field::new_from_rng(game.width as u32, game.height as u32, rng);
    let replayed = unfinished.moves.iter().all(|m| {
      let pos = field.to_pos(m.x as u32, m.y as u32);
      let put = field.put_point(pos, m.player.into());
      field.update_grounded();
      put
    });
    if !replayed || field.is_game_over(0) {
      log::warn!("Can't continue game {}: its moves don't replay", game_id);
      continue;
    }

    let (red_time, black_time, last_move_timestamp) = replay_clocks(game, &unfinished.moves);
    let turn = field.last_player().map_or(Player::Red, |player| player.next());
    let game_time = GameTime::from(game);
    let time = game_time.delay()
      + match turn {
        Player::Red => red_time,
        Player::Black => black_time,
      };
    let last_move_timestamp = SystemTime::from(last_move_timestamp.assume_utc());
    if last_move_timestamp + time + RESTORE_GRACE < now {
      log::info!("Not continuing game {} abandoned long ago", game_id);
      continue;
    }

    let timer = spawn_timeout_task(state.clone(), shared.clone(), game_id, field.moves_count(), time);
    let game_state = GameState {
      field,
      red_time,
      black_time,
      last_move_time: Instant::now(),
      last_move_timestamp,
      draw_offer: unfinished.draw_offer.map(Player::from),
      timer,
      finished: false,
    };
    state.games.pin().insert(
      game_id,
      Game {
        red_player_id: PlayerId(game.red_player_id),
        black_player_id: PlayerId(game.black_player_id),
        config: GameConfig {
          size: FieldSize {
            width: game.width as u32,
            height: game.height as u32,
          },
          time: game_time,
          opening: game.opening.into(),
        },
        state: Arc::new(RwLock::new(game_state)),
      },
    );
    log::info!("Continuing game {}", game_id);
  }

  Ok(())
}

async fn close_open_games(state: &State) {
  let mut candidates: HashMap<GameId, u32> = HashMap::new();
  let mut removed = Vec::new();

  let mut wakeups = tokio::time::interval(Duration::from_secs(1));

  loop {
    wakeups.tick().await;

    let pin = state.players.pin();
    let open_games = state.open_games.pin();
    // Forget games that were joined or closed.
    candidates.retain(|game_id, _| open_games.contains_key(game_id));
    for (&game_id, game) in open_games.iter() {
      if pin.contains_key(&game.player_id) {
        candidates.remove(&game_id);
      } else {
        candidates.entry(game_id).and_modify(|c| *c += 1).or_insert(1);
      }
    }
    drop(open_games);

    candidates.retain(|&game_id, &mut count| {
      if count < 10 {
        true
      } else {
        removed.push(game_id);
        false
      }
    });
    let pin = state.open_games.pin();
    for &game_id in removed.iter() {
      if pin.remove(&game_id).is_some() {
        state.send_to_all(message::Response::Close { game_id }).await;
      }
    }
    removed.clear();
  }
}

#[cfg(not(feature = "in-memory"))]
async fn bot_admin(postgres_socket: &str, command: config::BotCommand, nickname: String) -> Result<()> {
  let options = PgConnectOptions::new_without_pgpass().socket(postgres_socket);
  let pool = PgPoolOptions::new().connect_with(options).await?;
  sqlx::migrate!("./migrations").run(&pool).await?;
  let db = db::SqlxDb::from(pool);

  let token = generate_bot_token(&mut make_rng::<StdRng>());
  let player = match command {
    config::BotCommand::Create => {
      if !Session::<StdRng>::is_nickname_valid(&nickname) {
        anyhow::bail!("invalid nickname {}", nickname);
      }
      db.create_bot(nickname, hash_bot_token(&token)).await?
    }
    config::BotCommand::ResetToken => db.reset_bot_token(nickname, hash_bot_token(&token)).await?,
  };
  log::info!("Bot {} has id {}", player.nickname, player.id);
  println!("{}", token);

  Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
  let env = env_logger::Env::default().filter_or("RUST_LOG", "info");
  env_logger::Builder::from_env(env).init();

  #[cfg_attr(feature = "in-memory", allow(clippy::infallible_destructuring_match))]
  let config = match config::cli_parse() {
    config::Action::Serve(config) => config,
    #[cfg(not(feature = "in-memory"))]
    config::Action::Bot {
      postgres_socket,
      command,
      nickname,
    } => return bot_admin(&postgres_socket, command, nickname).await,
  };

  let listener = TcpListener::bind(config.bind_address).await?;
  log::info!("Listening on {}", listener.local_addr()?);
  let state = Arc::new(State::default());

  let mut rng = make_rng::<StdRng>();

  #[cfg(not(feature = "in-memory"))]
  let options = PgConnectOptions::new_without_pgpass().socket(&config.postgres_socket);
  #[cfg(not(feature = "in-memory"))]
  let pool = PgPoolOptions::new().connect_with(options).await?;
  #[cfg(not(feature = "in-memory"))]
  sqlx::migrate!("./migrations").run(&pool).await?;

  let http_client = reqwest::ClientBuilder::new()
    .redirect(reqwest::redirect::Policy::none()) // Following redirects opens the client up to SSRF vulnerabilities.
    .build()?;

  let session_shared = Arc::new(SessionShared {
    #[cfg(not(feature = "in-memory"))]
    db: db::SqlxDb::from(pool),
    #[cfg(feature = "in-memory")]
    db: db::InMemoryDb::default(),
    http_client,
    cookie_key: config.cookie_key,
    oidc: config.oidc,
    provider_metadata: std::sync::Mutex::new(None),
    shutdown: CancellationToken::new(),
    tasks: TaskTracker::new(),
  });

  restore_games(&state, &session_shared, &mut rng).await?;

  #[cfg(feature = "in-memory")]
  for nickname in config.bots {
    let token = generate_bot_token(&mut rng);
    session_shared
      .db
      .create_bot(nickname.clone(), hash_bot_token(&token))
      .await?;
    log::info!("Created bot {} with token {}", nickname, token);
  }

  let future_1 = async {
    loop {
      let (stream, addr) = listener.accept().await?;
      let session = Session::new(session_shared.clone(), StdRng::from_rng(&mut rng));
      session_shared
        .tasks
        .spawn(session.accept_connection(state.clone(), stream).map(move |result| {
          if let Err(error) = result {
            log::warn!("Closed a connection from {} with an error: {}", addr, error);
          }
        }));
    }
  };

  let future_2 = close_open_games(&state);

  let mut sigterm = signal(SignalKind::terminate())?;
  let mut sigint = signal(SignalKind::interrupt())?;

  let result = tokio::select! {
    r = future_1 => r,
    _ = future_2 => Ok(()),
    _ = sigterm.recv() => Ok(()),
    _ = sigint.recv() => Ok(()),
  };

  log::info!("Shutting down");
  drop(listener);
  session_shared.shutdown.cancel();
  session_shared.tasks.close();
  if tokio::time::timeout(SHUTDOWN_TIMEOUT, session_shared.tasks.wait())
    .await
    .is_err()
  {
    log::warn!("{} tasks didn't finish in time", session_shared.tasks.len());
  }

  result
}
