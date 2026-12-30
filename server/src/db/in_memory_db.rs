use super::*;

use anyhow::{Result, anyhow};
use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::Arc;
use time::PrimitiveDateTime;
use tokio::sync::RwLock;
use uuid::Uuid;

/// Internal state container for the InMemoryDb
#[derive(Default)]
struct DbState {
  /// Maps User ID -> Player Data
  players: HashMap<Uuid, Player>,
  /// Maps OIDC Subject -> User ID (for efficient lookup in get_or_create)
  oidc_lookup: HashMap<String, Uuid>,
  /// Maps bot token hash -> User ID
  bot_tokens: HashMap<Vec<u8>, Uuid>,
  /// Maps Game ID -> Game Data
  games: HashMap<Uuid, Game>,
  /// Maps Game ID -> List of Moves
  moves: HashMap<Uuid, Vec<Move>>,
  /// Maps Game ID -> List of Draw Offers
  draw_offers: HashMap<Uuid, Vec<DrawOffer>>,
}

impl DbState {
  fn is_nickname_taken(&self, nickname: &str) -> bool {
    let nickname = nickname.to_lowercase();
    self
      .players
      .values()
      .any(|player| player.nickname.to_lowercase() == nickname)
  }
}

#[derive(Clone, Default)]
pub struct InMemoryDb {
  state: Arc<RwLock<DbState>>,
  /// While it's locked, reading players doesn't finish, like a slow query.
  #[cfg(test)]
  pub players_gate: Arc<tokio::sync::Mutex<()>>,
}

impl Db for InMemoryDb {
  async fn find_player(&self, oidc_player: &OidcPlayer) -> Result<Option<Player>> {
    let state = self.state.read().await;
    Ok(
      state
        .oidc_lookup
        .get(&oidc_player.subject)
        .and_then(|player_id| state.players.get(player_id))
        .cloned(),
    )
  }

  async fn create_player(&self, oidc_player: &OidcPlayer, nickname: &str) -> Result<Option<Player>> {
    let mut state = self.state.write().await;

    if state.is_nickname_taken(nickname) {
      return Ok(None);
    }
    if state.oidc_lookup.contains_key(&oidc_player.subject) {
      return Err(anyhow!("OIDC identity {} already has a player", oidc_player.subject));
    }

    let id = Uuid::new_v4();
    let player = Player {
      id,
      nickname: nickname.to_string(),
      rating: 1500.0,
      deviation: 350.0,
      volatility: 0.06,
      is_bot: false,
    };

    state.oidc_lookup.insert(oidc_player.subject.clone(), id);
    state.players.insert(id, player.clone());

    Ok(Some(player))
  }

  #[cfg(feature = "test")]
  async fn get_or_create_test_player(&self, name: String) -> Result<Player> {
    let mut state = self.state.write().await;

    if let Some(player) = state.players.values().find(|player| player.nickname == name) {
      return Ok(player.clone());
    }

    let id = Uuid::new_v4();
    let player = Player {
      id,
      nickname: name,
      rating: 1500.0,
      deviation: 350.0,
      volatility: 0.06,
      is_bot: false,
    };

    state.players.insert(id, player.clone());

    Ok(player)
  }

  async fn get_player(&self, player_id: Uuid) -> Result<Player> {
    let state = self.state.read().await;
    state
      .players
      .get(&player_id)
      .cloned()
      .ok_or_else(|| anyhow!("Player with ID {} not found", player_id))
  }

  async fn get_bot_by_token_hash(&self, token_hash: &[u8]) -> Result<Option<Player>> {
    let state = self.state.read().await;
    Ok(
      state
        .bot_tokens
        .get(token_hash)
        .and_then(|player_id| state.players.get(player_id))
        .filter(|player| player.is_bot)
        .cloned(),
    )
  }

  async fn create_bot(&self, nickname: String, token_hash: Vec<u8>) -> Result<Player> {
    let mut state = self.state.write().await;

    if state.players.values().any(|player| player.nickname == nickname) {
      return Err(anyhow!("Nickname {} is already taken", nickname));
    }

    let id = Uuid::new_v4();
    let player = Player {
      id,
      nickname,
      rating: 1500.0,
      deviation: 350.0,
      volatility: 0.06,
      is_bot: true,
    };

    state.players.insert(id, player.clone());
    state.bot_tokens.insert(token_hash, id);

    Ok(player)
  }

  async fn reset_bot_token(&self, nickname: String, token_hash: Vec<u8>) -> Result<Player> {
    let mut state = self.state.write().await;

    let player = state
      .players
      .values()
      .find(|player| player.is_bot && player.nickname == nickname)
      .cloned()
      .ok_or_else(|| anyhow!("No bot with nickname {}", nickname))?;

    state.bot_tokens.retain(|_, &mut player_id| player_id != player.id);
    state.bot_tokens.insert(token_hash, player.id);

    Ok(player)
  }

  async fn get_players(&self, player_ids: &[Uuid]) -> Result<Vec<Player>> {
    #[cfg(test)]
    let _gate = self.players_gate.lock().await;

    let state = self.state.read().await;
    let mut results = Vec::with_capacity(player_ids.len());

    for id in player_ids {
      if let Some(player) = state.players.get(id) {
        results.push(player.clone());
      }
    }

    Ok(results)
  }

  async fn create_game(&self, game: Game, opening_moves: Vec<Move>) -> Result<()> {
    let mut state = self.state.write().await;

    if state.games.contains_key(&game.id) {
      return Err(anyhow!("Game with ID {} already exists", game.id));
    }

    state.moves.insert(game.id, opening_moves);
    state.draw_offers.insert(game.id, Vec::new());

    state.games.insert(game.id, game);

    Ok(())
  }

  async fn create_move(&self, m: Move) -> Result<()> {
    let mut state = self.state.write().await;

    if !state.games.contains_key(&m.game_id) {
      return Err(anyhow!("Game ID {} not found for move", m.game_id));
    }

    state.moves.entry(m.game_id).or_default().push(m);

    Ok(())
  }

  async fn create_draw_offer(&self, draw_offer: DrawOffer) -> Result<()> {
    let mut state = self.state.write().await;

    if !state.games.contains_key(&draw_offer.game_id) {
      return Err(anyhow!("Game ID {} not found for draw offer", draw_offer.game_id));
    }

    state
      .draw_offers
      .entry(draw_offer.game_id)
      .or_default()
      .push(draw_offer);

    Ok(())
  }

  async fn update_player_nickname(&self, player_id: Uuid, nickname: &str) -> Result<bool> {
    let mut state = self.state.write().await;

    if state.is_nickname_taken(nickname) {
      return Ok(false);
    }

    if let Some(player) = state.players.get_mut(&player_id) {
      player.nickname = nickname.to_string();
      Ok(true)
    } else {
      Err(anyhow!("Player with ID {} not found", player_id))
    }
  }

  async fn is_nickname_available(&self, nickname: &str) -> Result<bool> {
    let state = self.state.read().await;
    Ok(!state.is_nickname_taken(nickname))
  }

  async fn get_player_by_nickname(&self, nickname: &str) -> Result<Option<Player>> {
    let state = self.state.read().await;
    Ok(
      state
        .players
        .values()
        .find(|player| player.nickname == nickname)
        .cloned(),
    )
  }

  async fn get_game(&self, game_id: Uuid) -> Result<GameWithMoves> {
    let state = self.state.read().await;

    if let Some(game) = state.games.get(&game_id) {
      let moves = state.moves.get(&game_id).cloned().unwrap_or_default();

      Ok(GameWithMoves {
        game: game.clone(),
        moves,
      })
    } else {
      Err(anyhow!("Game with ID {} not found", game_id))
    }
  }

  async fn get_unfinished_games(&self) -> Result<Vec<UnfinishedGame>> {
    let state = self.state.read().await;
    Ok(
      state
        .games
        .values()
        .filter(|game| game.result.is_none())
        .map(|game| UnfinishedGame {
          game: game.clone(),
          moves: state.moves.get(&game.id).cloned().unwrap_or_default(),
          draw_offer: state
            .draw_offers
            .get(&game.id)
            .and_then(|offers| offers.last())
            .filter(|offer| offer.moves_count as usize == state.moves.get(&game.id).map_or(0, Vec::len))
            .and_then(|offer| offer.offer.then_some(offer.player)),
        })
        .collect(),
    )
  }

  async fn get_player_games(&self, player_id: Uuid, offset: u64, limit: u32) -> Result<PlayerGames> {
    let state = self.state.read().await;
    let mut games = state
      .games
      .values()
      .filter(|game| game.result.is_some() && [game.red_player_id, game.black_player_id].contains(&player_id))
      .collect::<Vec<_>>();
    games.sort_by_key(|game| (Reverse(game.start_time), game.id));
    Ok(PlayerGames {
      total: games.len() as u32,
      games: games
        .into_iter()
        .skip(offset as usize)
        .take(limit as usize)
        .cloned()
        .collect(),
    })
  }

  async fn finish_game<F>(
    &self,
    game_id: Uuid,
    finish_time: PrimitiveDateTime,
    result: GameResult,
    last_move: Option<Move>,
    update: F,
  ) -> Result<(Player, Player)>
  where
    F: FnOnce(&Player, &Player) -> (Rating, Rating) + Send,
  {
    // Held from the read to the write, so concurrent updates can't interleave.
    let mut state = self.state.write().await;

    // Everything that can fail comes before the first change.
    let game = state
      .games
      .get(&game_id)
      .filter(|game| game.result.is_none())
      .ok_or_else(|| anyhow!("No unfinished game with ID {}", game_id))?;
    let player = |id: Uuid| {
      state
        .players
        .get(&id)
        .cloned()
        .ok_or_else(|| anyhow!("Player with ID {} not found", id))
    };
    let (red_player, black_player) = (player(game.red_player_id)?, player(game.black_player_id)?);

    let (red_rating, black_rating) = update(&red_player, &black_player);
    let red_player = red_player.with_rating(red_rating);
    let black_player = black_player.with_rating(black_rating);
    state.players.insert(red_player.id, red_player.clone());
    state.players.insert(black_player.id, black_player.clone());
    if let Some(m) = last_move {
      state.moves.entry(game_id).or_default().push(m);
    }
    if let Some(game) = state.games.get_mut(&game_id) {
      game.finish_time = Some(finish_time);
      game.result = Some(result);
    }

    Ok((red_player, black_player))
  }
}
