use super::*;

use anyhow::{Result, anyhow};
use rand::Rng;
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

#[derive(Clone, Default)]
pub struct InMemoryDb {
  state: Arc<RwLock<DbState>>,
}

impl Db for InMemoryDb {
  async fn get_or_create_player<R: Rng>(&self, oidc_player: OidcPlayer, rng: &mut R) -> Result<Player> {
    let mut state = self.state.write().await;

    if let Some(player_id) = state.oidc_lookup.get(&oidc_player.subject) {
      if let Some(player) = state.players.get(player_id) {
        return Ok(player.clone());
      }
    }

    let id = Uuid::new_v4();

    let player = Player {
      id,
      nickname: oidc_player.sanitized_nickname(rng),
      rating: 1500.0,
      deviation: 350.0,
      volatility: 0.06,
      is_bot: false,
    };

    state.oidc_lookup.insert(oidc_player.subject.clone(), id);
    state.players.insert(id, player.clone());

    Ok(player)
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

  async fn create_move_and_set_result(&self, m: Move, result: GameResult) -> Result<()> {
    let mut state = self.state.write().await;

    if !state.games.contains_key(&m.game_id) {
      return Err(anyhow!("Game ID {} not found", m.game_id));
    }

    state.moves.entry(m.game_id).or_default().push(m.clone());

    let game = state.games.get_mut(&m.game_id).unwrap();

    if game.result.is_none() {
      game.finish_time = Some(m.timestamp);
      game.result = Some(result);
      Ok(())
    } else {
      state.moves.entry(m.game_id).or_default().pop();
      Err(anyhow!("Game ID {} already has a result", m.game_id))
    }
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

  async fn set_result(&self, game_id: Uuid, finish_time: PrimitiveDateTime, result: GameResult) -> Result<()> {
    let mut state = self.state.write().await;

    if let Some(game) = state.games.get_mut(&game_id) {
      if game.result.is_none() {
        game.finish_time = Some(finish_time);
        game.result = Some(result);

        Ok(())
      } else {
        Err(anyhow!("Game ID {} already has a result", game_id))
      }
    } else {
      Err(anyhow!("Game ID {} not found to set result", game_id))
    }
  }

  async fn update_player_nickname(&self, player_id: Uuid, nickname: String) -> Result<()> {
    let mut state = self.state.write().await;

    if let Some(player) = state.players.get_mut(&player_id) {
      player.nickname = nickname;
      Ok(())
    } else {
      Err(anyhow!("Player with ID {} not found", player_id))
    }
  }

  async fn is_nickname_available(&self, nickname: String) -> Result<bool> {
    let state = self.state.read().await;
    Ok(!state.players.values().any(|player| player.nickname == nickname))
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
            .and_then(|offer| offer.offer.then_some(offer.player)),
        })
        .collect(),
    )
  }

  async fn update_ratings<F>(&self, player1_id: Uuid, player2_id: Uuid, update: F) -> Result<(Player, Player)>
  where
    F: FnOnce(&Player, &Player) -> (Rating, Rating) + Send,
  {
    // Held from the read to the write, so concurrent updates can't interleave.
    let mut state = self.state.write().await;

    let player = |id: Uuid| {
      state
        .players
        .get(&id)
        .cloned()
        .ok_or_else(|| anyhow!("Player with ID {} not found", id))
    };
    let (player1, player2) = (player(player1_id)?, player(player2_id)?);

    let (rating1, rating2) = update(&player1, &player2);
    let player1 = player1.with_rating(rating1);
    let player2 = player2.with_rating(rating2);
    state.players.insert(player1_id, player1.clone());
    state.players.insert(player2_id, player2.clone());

    Ok((player1, player2))
  }
}
