use crate::db::Db;
use anyhow::{Error, Result};
use cookie::time::{Duration as CookieDuration, OffsetDateTime};
use cookie::{Cookie, CookieJar, Expiration, Key, SameSite};
use futures::channel::mpsc::{self, Sender};
use futures_util::{FutureExt, SinkExt, StreamExt, select};
use ids::*;
use itertools::Itertools;
use openidconnect::{
  AccessTokenHash, AuthorizationCode, CsrfToken, EndpointMaybeSet, EndpointNotSet, EndpointSet, Nonce,
  OAuth2TokenResponse, PkceCodeChallenge, PkceCodeVerifier, RedirectUrl, Scope, TokenResponse,
  core::{CoreAuthenticationFlow, CoreClient, CoreProviderMetadata},
};
use oppai_field::{field::Field, player::Player};
use oppai_initial::initial::InitialPosition;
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
use std::time::{Duration, SystemTime};
use time::PrimitiveDateTime;
use tokio::sync::Mutex;
use tokio::{
  net::{TcpListener, TcpStream},
  sync::RwLock,
};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::Request;
use uuid::Builder;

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
    }
  }
}

impl From<db::Opening> for message::Opening {
  fn from(opening: db::Opening) -> Self {
    match opening {
      db::Opening::Cross => message::Opening::Cross,
      db::Opening::TripleCross => message::Opening::TripleCross,
      db::Opening::QuadrupleCross => message::Opening::QuadrupleCross,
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

/// Replays the clocks from the move timestamps. Returns the clocks as of the
/// last move and the time of that move.
fn replay_clocks(game: &db::Game, moves: &[db::Move]) -> (time::Duration, time::Duration, PrimitiveDateTime) {
  let start_total = time::Duration::milliseconds(game.total_time_ms);
  let increment = time::Duration::milliseconds(game.increment_ms);

  let mut red_time = start_total;
  let mut black_time = start_total;
  let mut last_move_timestamp = game.start_time;

  // Opening moves are pre-placed before the clocks start; skip them.
  let opening_moves_count = match game.opening {
    db::Opening::Cross => 4,
    db::Opening::TripleCross => 8,
    db::Opening::QuadrupleCross => 16,
  };

  for (i, m) in moves.iter().enumerate() {
    let elapsed = m.timestamp - last_move_timestamp;
    last_move_timestamp = m.timestamp;
    if i < opening_moves_count {
      continue;
    }
    match m.player {
      db::Color::Red => red_time = (red_time - elapsed).max(time::Duration::ZERO) + increment,
      db::Color::Black => black_time = (black_time - elapsed).max(time::Duration::ZERO) + increment,
    }
  }

  (red_time, black_time, last_move_timestamp)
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

struct SessionShared {
  #[cfg(not(feature = "in-memory"))]
  db: db::SqlxDb,
  #[cfg(feature = "in-memory")]
  db: db::InMemoryDb,
  http_client: reqwest::Client,
  cookie_key: Key,
  oidc: config::OidcConfig,
}

impl SessionShared {
  /// Ends a game by resignation or agreement. Must be called under the
  /// game's lock, so that no move or other result comes in between. The
  /// result is saved first, so if that fails the game goes on.
  async fn finish(
    &self,
    state: &State,
    game_id: GameId,
    game_state: &mut GameState,
    result: &message::GameResult,
  ) -> Result<message::TimeLeft> {
    let now = SystemTime::now();
    let time_left = game_state.time_left(now);
    self.db.set_result(game_id.0, primitive(now), result.into()).await?;
    game_state.finished = true;
    game_state.timer.abort();
    state.games.pin().remove(&game_id);
    Ok(time_left)
  }

  /// Announces the result of a game and updates the ratings. The result is
  /// already saved, so the players must learn about it even if the ratings
  /// fail.
  async fn announce_result(
    &self,
    state: &State,
    game_id: GameId,
    game: &Game,
    time_left: message::TimeLeft,
    result: message::GameResult,
    to_everyone: bool,
  ) {
    let outcome = match result {
      message::GameResult::Win {
        winner: Player::Red, ..
      } => Outcomes::WIN,
      message::GameResult::Win {
        winner: Player::Black, ..
      } => Outcomes::LOSS,
      message::GameResult::Draw { .. } => Outcomes::DRAW,
    };

    let response = message::Response::GameResult {
      game_id,
      time_left,
      result,
    };
    if to_everyone {
      state.send_to_all(response).await;
    } else {
      state.send_to_watchers(game_id, response).await;
    }

    match self
      .update_ratings(game.red_player_id, game.black_player_id, outcome)
      .await
    {
      Ok((red_player, black_player)) => {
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
      Err(error) => log::error!("Failed to update ratings for game {}: {}", game_id, error),
    }
  }

  async fn update_ratings(
    &self,
    red_player_id: PlayerId,
    black_player_id: PlayerId,
    outcome: Outcomes,
  ) -> Result<(message::Player, message::Player)> {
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
      .update_ratings(red_player_id.0, black_player_id.0, |red_player, black_player| {
        let (new_red, new_black) = glicko2(
          &glicko(red_player),
          &glicko(black_player),
          &outcome,
          &Glicko2Config::default(),
        );
        (rating(new_red), rating(new_black))
      })
      .await?;

    Ok((red_player.into(), black_player.into()))
  }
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
  tokio::spawn(async move {
    tokio::time::sleep(duration).await;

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

    let now = SystemTime::now();
    let mut time_left = game_state.time_left(now);
    match player {
      Player::Red => time_left.red = Duration::ZERO,
      Player::Black => time_left.black = Duration::ZERO,
    }
    let result = message::GameResult::Win {
      winner: player.next(),
      reason: message::WinReason::TimeOut,
    };

    // The time is out whether the result is saved or not.
    if let Err(error) = shared.db.set_result(game_id.0, primitive(now), (&result).into()).await {
      log::error!("Failed to set game result on timeout: {}", error);
    }
    game_state.finished = true;
    state.games.pin().remove(&game_id);
    drop(game_state);

    shared
      .announce_result(&state, game_id, &game, time_left, result, true)
      .await;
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

  async fn oidc_client(&self) -> Result<OidcClient> {
    let redirect_url = RedirectUrl::new("https://kropki.org/".to_string())?;
    let provider_metadata =
      CoreProviderMetadata::discover_async(self.shared.oidc.issuer_url.clone(), &self.shared.http_client).await?;
    let client = CoreClient::from_provider_metadata(
      provider_metadata,
      self.shared.oidc.client_id.clone(),
      self.shared.oidc.client_secret.clone(),
    )
    .set_redirect_uri(redirect_url);
    Ok(client)
  }

  async fn get_auth_url(&mut self, state: &State, remember_me: bool) -> Result<()> {
    let (pkce_challenge, pkce_verifier) = PkceCodeChallenge::new_random_sha256();
    let oidc_client = self.oidc_client().await?;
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

    let oidc_client = self.oidc_client().await?;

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

    let player = self
      .shared
      .db
      .get_or_create_player(
        db::OidcPlayer {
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
        },
        &mut self.rng,
      )
      .await?;
    let player_id = PlayerId(player.id);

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

    let duration = if auth_state.remember_me {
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
    .expires(if auth_state.remember_me {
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

    Ok(())
  }

  #[cfg(feature = "test")]
  async fn auth_test(&mut self, state: &State, name: String) -> Result<()> {
    let player = self.shared.db.get_or_create_test_player(name).await?;
    let player_id = PlayerId(player.id);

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

    let mut jar = CookieJar::new();
    let cookie = Cookie::build((
      "kropki",
      serde_json::to_string(&CookieData {
        player_id,
        expires_at: SystemTime::now() + CookieDuration::weeks(1),
      })
      .unwrap(),
    ))
    .path("/")
    .expires(Expiration::Session)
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

    Ok(())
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

    if let Some(player) = player {
      let player_id = PlayerId(player.id);
      state.insert_players_connection(player_id, self.connection_id);
      state
        .send_to_all_except(
          self.connection_id,
          message::Response::PlayerJoined {
            player_id,
            player: player.into(),
          },
        )
        .await;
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
                config: message::GameConfig {
                  size: message::FieldSize {
                    width: open_game.config.size.width,
                    height: open_game.config.size.height,
                  },
                  time: message::GameTime {
                    total: open_game.config.time.total,
                    increment: open_game.config.time.increment,
                  },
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
                  time: message::GameTime {
                    total: game.config.time.total,
                    increment: game.config.time.increment,
                  },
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

    Ok(())
  }

  async fn finalize(&self, state: &State) {
    state.connections.pin().remove(&self.connection_id);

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

  async fn create(&mut self, state: &State, config: message::GameConfig, opponent: Option<String>) -> Result<()> {
    if !config.is_valid() {
      anyhow::bail!(
        "invalid game config {:?} from connection {}",
        config,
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

    if state
      .open_games
      .pin()
      .values()
      .any(|open_game| open_game.player_id == player_id)
    {
      anyhow::bail!("too many open games for player {}", player_id);
    }

    // Bots play a single game at a time.
    if self.is_bot && state.is_playing(player_id) {
      anyhow::bail!("bot {} attempted to create a game while playing", player_id);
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

    let game_id = GameId(Builder::from_random_bytes(self.rng.random()).into_uuid());
    let open_game = OpenGame {
      player_id,
      config: GameConfig {
        size: FieldSize {
          width: config.size.width,
          height: config.size.height,
        },
        time: GameTime {
          total: config.time.total,
          increment: config.time.increment,
        },
        opening: config.opening,
      },
      opponent_id,
    };

    state.open_games.pin().insert(game_id, open_game);

    let player = self.shared.db.get_player(player_id.0).await?;

    state
      .send_to_all(message::Response::Create {
        game_id,
        open_game: message::OpenGame {
          player_id,
          player: player.into(),
          config,
          opponent_id,
        },
      })
      .await;

    Ok(())
  }

  async fn close(&mut self, state: &State, game_id: GameId) -> Result<()> {
    let player_id = self.player_id()?;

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

    // Bots play a single game at a time.
    if self.is_bot
      && (state.is_playing(player_id)
        || state
          .open_games
          .pin()
          .values()
          .any(|open_game| open_game.player_id == player_id))
    {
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

    Ok(())
  }

  async fn start_game(
    &mut self,
    state: &Arc<State>,
    game_id: GameId,
    open_game: &OpenGame,
    player_id: PlayerId,
  ) -> Result<()> {
    let [player_1, player_2] = self
      .shared
      .db
      .get_players(&[open_game.player_id.0, player_id.0])
      .await?
      .try_into()
      .map_err(|_| anyhow::anyhow!("can't find players {} and {}", open_game.player_id.0, player_id.0))?;
    let [red_player, black_player] = if player_1.id == open_game.player_id.0 {
      [player_1, player_2]
    } else {
      [player_2, player_1]
    };

    let now = SystemTime::now();
    let now_primitive = primitive(now);

    // Create the field and play opening moves.
    let mut field = Field::new_from_rng(open_game.config.size.width, open_game.config.size.height, &mut self.rng);
    let mut opening_db_moves = Vec::new();
    let mut player = Player::Red;
    for (i, (x, y)) in InitialPosition::from(open_game.config.opening)
      .moves(open_game.config.size.width, open_game.config.size.height, &mut self.rng)
      .into_iter()
      .enumerate()
    {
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
      player = player.next();
    }

    self
      .shared
      .db
      .create_game(
        db::Game {
          id: game_id.0,
          red_player_id: open_game.player_id.0,
          black_player_id: player_id.0,
          start_time: now_primitive,
          width: open_game.config.size.width as i32,
          height: open_game.config.size.height as i32,
          total_time_ms: open_game.config.time.total.as_millis() as i64,
          increment_ms: open_game.config.time.increment.as_millis() as i64,
          opening: open_game.config.opening.into(),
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
      open_game.config.time.total,
    );

    let game_state = GameState {
      field,
      red_time: open_game.config.time.total,
      black_time: open_game.config.time.total,
      last_move_time: now,
      draw_offer: None,
      timer,
      finished: false,
    };
    let game = Game {
      red_player_id: open_game.player_id,
      black_player_id: player_id,
      config: open_game.config.clone(),
      state: Arc::new(RwLock::new(game_state)),
    };

    state.games.pin().insert(game_id, game);

    state
      .send_to_all(message::Response::Start {
        game_id,
        game: message::Game {
          red_player_id: PlayerId(red_player.id),
          black_player_id: PlayerId(black_player.id),
          red_player: red_player.into(),
          black_player: black_player.into(),
          config: message::GameConfig {
            size: message::FieldSize {
              width: open_game.config.size.width,
              height: open_game.config.size.height,
            },
            time: message::GameTime {
              total: open_game.config.time.total,
              increment: open_game.config.time.increment,
            },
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
            game_state.time_left(now),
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
            time: message::GameTime {
              total: config.time.total,
              increment: config.time.increment,
            },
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

      let (mut red_time, mut black_time, last_move_timestamp) =
        replay_clocks(&game_with_moves.game, &game_with_moves.moves);

      if let Some(finish_time) = game_with_moves.game.finish_time {
        let player = game_with_moves
          .moves
          .last()
          .map(|m| m.player.next())
          .unwrap_or(db::Color::Red);
        let elapsed = finish_time - last_move_timestamp;
        match player {
          db::Color::Red => red_time = (red_time - elapsed).max(time::Duration::ZERO),
          db::Color::Black => black_time = (black_time - elapsed).max(time::Duration::ZERO),
        }
      }

      let time_left = message::TimeLeft {
        red: red_time.try_into().unwrap_or(Duration::ZERO),
        black: black_time.try_into().unwrap_or(Duration::ZERO),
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
              width: game_with_moves.game.width as u32,
              height: game_with_moves.game.height as u32,
            },
            time: message::GameTime {
              total: Duration::from_millis(game_with_moves.game.total_time_ms as u64),
              increment: Duration::from_millis(game_with_moves.game.increment_ms as u64),
            },
            opening: game_with_moves.game.opening.into(),
          },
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

    let now = SystemTime::now();
    let elapsed = now.duration_since(game_state.last_move_time).unwrap_or_default();
    let time = match player {
      Player::Red => game_state.red_time,
      Player::Black => game_state.black_time,
    };
    if elapsed >= time {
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
      timestamp: primitive(now),
    };
    let saved = match &result {
      Some(result) => self.shared.db.create_move_and_set_result(db_move, result.into()).await,
      None => self.shared.db.create_move(db_move).await,
    };
    if let Err(error) = saved {
      game_state.field.undo();
      return Err(error);
    }

    game_state.timer.abort();
    let time = time - elapsed + game.config.time.increment;
    match player {
      Player::Red => game_state.red_time = time,
      Player::Black => game_state.black_time = time,
    }
    game_state.last_move_time = now;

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
        opponent_time,
      );
    }

    let time_left = message::TimeLeft {
      red: game_state.red_time,
      black: game_state.black_time,
    };

    drop(game_state);

    state
      .send_to_watchers(
        game_id,
        message::Response::PutPoint {
          game_id,
          _move: message::Move { coordinate, player },
          putting_time: now.duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default(),
          time_left: time_left.clone(),
        },
      )
      .await;

    if let Some(result) = result {
      self
        .shared
        .announce_result(state, game_id, &game, time_left, result, false)
        .await;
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
    let time_left = self.shared.finish(state, game_id, &mut game_state, &result).await?;
    drop(game_state);

    self
      .shared
      .announce_result(state, game_id, &game, time_left, result, false)
      .await;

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
      let time_left = self.shared.finish(state, game_id, &mut game_state, &result).await?;
      drop(game_state);

      self
        .shared
        .announce_result(state, game_id, &game, time_left, result, false)
        .await;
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

  async fn change_nickname(&mut self, state: &State, nickname: String) -> Result<()> {
    if !Self::is_nickname_valid(&nickname) {
      anyhow::bail!("Invalid nickname format");
    }

    let player_id = self.player_id()?;

    if self.is_bot {
      anyhow::bail!("bot {} attempted to change its nickname", player_id);
    }

    self
      .shared
      .db
      .update_player_nickname(player_id.0, nickname.clone())
      .await?;

    log::info!("Player {} changed nickname to '{}'", player_id.0, nickname);

    let player = self.shared.db.get_player(player_id.0).await?;

    state
      .send_to_all(message::Response::NicknameChanged {
        player_id,
        player: player.into(),
      })
      .await;

    Ok(())
  }

  async fn check_nickname(&self, state: &State, nickname: String) -> Result<()> {
    let available =
      Self::is_nickname_valid(&nickname) && self.shared.db.is_nickname_available(nickname.clone()).await?;

    state
      .send_to_connection(
        self.connection_id,
        message::Response::NicknameAvailable { nickname, available },
      )
      .await?;

    Ok(())
  }

  async fn accept_connection(mut self, state: Arc<State>, stream: TcpStream) -> Result<()> {
    let mut bot_token = None;
    let ws_stream = tokio_tungstenite::accept_hdr_async(stream, |request: &Request, response| {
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
    })
    .await?;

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

    let (mut tx_ws, mut rx_ws) = ws_stream.split();

    let (tx, mut rx) = mpsc::channel::<message::Response>(CONNECTION_BUFFER);

    self.init(&state, tx).await?;

    let future1 = async {
      while let Some(message) = rx.next().await {
        tx_ws
          .send(Message::Text(serde_json::to_string(&message)?.into()))
          .await?;
      }

      Ok::<(), Error>(())
    };

    let future2 = async {
      while let Some(message) = rx_ws.next().await {
        if let Message::Text(message) = message? {
          let message: message::Request = serde_json::from_str(message.as_str())?;
          match message {
            message::Request::GetAuthUrl { remember_me } => self.get_auth_url(&state, remember_me).await?,
            message::Request::Auth {
              code: oidc_code,
              state: oidc_state,
              auth_cookie,
            } => self.auth(&state, oidc_code, oidc_state, auth_cookie).await?,
            #[cfg(feature = "test")]
            message::Request::AuthTest { name } => self.auth_test(&state, name).await?,
            message::Request::SignOut => self.sign_out(&state).await,
            message::Request::Create { config, opponent } => self.create(&state, config, opponent).await?,
            message::Request::Close { game_id } => self.close(&state, game_id).await?,
            message::Request::Join { game_id } => self.join(&state, game_id).await?,
            message::Request::Subscribe { game_id } => self.subscribe(&state, game_id).await?,
            message::Request::Unsubscribe { game_id } => self.unsubscribe(&state, game_id)?,
            message::Request::PutPoint { game_id, coordinate } => self.put_point(&state, game_id, coordinate).await?,
            message::Request::Resign { game_id } => self.resign(&state, game_id).await?,
            message::Request::Draw { game_id } => self.draw(&state, game_id).await?,
            message::Request::ChangeNickname { nickname } => self.change_nickname(&state, nickname).await?,
            message::Request::CheckNickname { nickname } => self.check_nickname(&state, nickname).await?,
          }
        }
      }

      Ok::<(), Error>(())
    };

    let result = select! {
      r = future1.fuse() => r,
      r = future2.fuse() => r,
    };

    self.finalize(&state).await;

    result
  }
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
    let red_time = Duration::try_from(red_time).unwrap_or_default();
    let black_time = Duration::try_from(black_time).unwrap_or_default();
    let turn = field.last_player().map_or(Player::Red, |player| player.next());
    let time = match turn {
      Player::Red => red_time,
      Player::Black => black_time,
    };
    if SystemTime::from(last_move_timestamp.assume_utc()) + time + RESTORE_GRACE < now {
      log::info!("Not continuing game {} abandoned long ago", game_id);
      continue;
    }

    let timer = spawn_timeout_task(state.clone(), shared.clone(), game_id, field.moves_count(), time);
    let game_state = GameState {
      field,
      red_time,
      black_time,
      last_move_time: now,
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
          time: GameTime {
            total: Duration::from_millis(game.total_time_ms as u64),
            increment: Duration::from_millis(game.increment_ms as u64),
          },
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

  let listener = TcpListener::bind("127.0.0.1:8080").await?;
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
      tokio::spawn(session.accept_connection(state.clone(), stream).map(move |result| {
        if let Err(error) = result {
          log::warn!("Closed a connection from {} with an error: {}", addr, error);
        }
      }));
    }
  };

  let future_2 = close_open_games(&state);

  select! {
    r = future_1.fuse() => r  ,
    _ = future_2.fuse() => Ok(()),
  }
}
