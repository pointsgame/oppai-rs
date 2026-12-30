use super::*;

use anyhow::Result;
use derive_more::{From, Into};
use sqlx::{PgExecutor, Pool, Postgres};
use time::PrimitiveDateTime;
use uuid::Uuid;

#[derive(From, Into)]
pub struct SqlxDb {
  pool: Pool<Postgres>,
}

async fn insert_move<'e, E: PgExecutor<'e>>(executor: E, m: Move) -> Result<()> {
  sqlx::query(
    "
INSERT INTO moves (game_id, player, \"number\", x, y, \"timestamp\")
VALUES ($1, $2, $3, $4, $5, $6)
",
  )
  .bind(m.game_id)
  .bind(m.player)
  .bind(m.number)
  .bind(m.x)
  .bind(m.y)
  .bind(m.timestamp)
  .execute(executor)
  .await?;

  Ok(())
}

async fn insert_oidc_player<'e, E: PgExecutor<'e>>(
  executor: E,
  player_id: Uuid,
  oidc_player: &OidcPlayer,
) -> Result<()> {
  sqlx::query(
    "
INSERT INTO oidc_players (player_id, subject, email, email_verified, \"name\", nickname, preferred_username)
VALUES ($1, $2, $3, $4, $5, $6, $7)
",
  )
  .bind(player_id)
  .bind(&oidc_player.subject)
  .bind(&oidc_player.email)
  .bind(oidc_player.email_verified)
  .bind(&oidc_player.name)
  .bind(&oidc_player.nickname)
  .bind(&oidc_player.preferred_username)
  .execute(executor)
  .await?;

  Ok(())
}

impl Db for SqlxDb {
  async fn find_player(&self, oidc_player: &OidcPlayer) -> Result<Option<Player>> {
    let mut tx = self.pool.begin().await?;

    let player: Option<Player> = sqlx::query_as(
      "
WITH updated AS (
  UPDATE oidc_players
  SET email = $1, email_verified = $2, name = $3, nickname = $4, preferred_username = $5
  WHERE subject = $6
  RETURNING player_id
)
SELECT players.id, players.nickname, players.rating, players.deviation, players.volatility, players.is_bot FROM updated
JOIN players ON updated.player_id = players.id
",
    )
    .bind(oidc_player.email.as_ref())
    .bind(oidc_player.email_verified)
    .bind(oidc_player.name.as_ref())
    .bind(oidc_player.nickname.as_ref())
    .bind(oidc_player.preferred_username.as_ref())
    .bind(oidc_player.subject.as_str())
    .fetch_optional(&mut *tx)
    .await?;

    if let Some(player) = player {
      tx.commit().await?;
      return Ok(Some(player));
    }

    let player: Option<Player> = if let Some(email) = oidc_player.email.as_ref() {
      if oidc_player.email_verified == Some(true) {
        sqlx::query_as(
          "
SELECT players.id, players.nickname, players.rating, players.deviation, players.volatility, players.is_bot FROM oidc_players
JOIN players ON oidc_players.player_id = players.id
WHERE oidc_players.email = $1
LIMIT 1
",
        )
        .bind(email)
        .fetch_optional(&mut *tx)
        .await?
      } else {
        None
      }
    } else {
      None
    };

    if let Some(player) = player.as_ref() {
      insert_oidc_player(&mut *tx, player.id, oidc_player).await?;
    }

    tx.commit().await?;

    Ok(player)
  }

  async fn create_player(&self, oidc_player: &OidcPlayer, nickname: &str) -> Result<Option<Player>> {
    let mut tx = self.pool.begin().await?;

    let player: Option<Player> = sqlx::query_as(
      "
INSERT INTO players (id, nickname, registration_time)
SELECT gen_random_uuid(), $1, now()
WHERE NOT EXISTS (SELECT 1 FROM players WHERE lower(nickname) = lower($1))
ON CONFLICT (nickname) DO NOTHING
RETURNING id, nickname, rating, deviation, volatility, is_bot
",
    )
    .bind(nickname)
    .fetch_optional(&mut *tx)
    .await?;

    if let Some(player) = player.as_ref() {
      insert_oidc_player(&mut *tx, player.id, oidc_player).await?;
    }

    tx.commit().await?;

    Ok(player)
  }

  #[cfg(feature = "test")]
  async fn get_or_create_test_player(&self, name: String) -> Result<Player> {
    let player_id = Uuid::new_v5(&Uuid::default(), name.as_bytes());

    sqlx::query(
      "
INSERT INTO players (id, nickname, registration_time)
VALUES ($1, unique_nickname($2), now())
ON CONFLICT DO NOTHING
",
    )
    .bind(player_id)
    .bind(&name)
    .execute(&self.pool)
    .await?;

    // The nickname might have got a suffix to be unique.
    self.get_player(player_id).await
  }

  async fn get_player(&self, player_id: Uuid) -> Result<Player> {
    sqlx::query_as(
      "
SELECT id, nickname, rating, deviation, volatility, is_bot
FROM players
WHERE id = $1
",
    )
    .bind(player_id)
    .fetch_one(&self.pool)
    .await
    .map_err(From::from)
  }

  async fn get_bot_by_token_hash(&self, token_hash: &[u8]) -> Result<Option<Player>> {
    sqlx::query_as(
      "
SELECT players.id, players.nickname, players.rating, players.deviation, players.volatility, players.is_bot
FROM bot_tokens
JOIN players ON bot_tokens.player_id = players.id
WHERE bot_tokens.token_hash = $1 AND players.is_bot
",
    )
    .bind(token_hash)
    .fetch_optional(&self.pool)
    .await
    .map_err(From::from)
  }

  async fn create_bot(&self, nickname: String, token_hash: Vec<u8>) -> Result<Player> {
    let mut tx = self.pool.begin().await?;

    let player: Player = sqlx::query_as(
      "
INSERT INTO players (id, nickname, registration_time, is_bot)
VALUES (gen_random_uuid(), $1, now(), true)
RETURNING id, nickname, rating, deviation, volatility, is_bot
",
    )
    .bind(nickname)
    .fetch_one(&mut *tx)
    .await?;

    sqlx::query("INSERT INTO bot_tokens (token_hash, player_id, created_at) VALUES ($1, $2, now())")
      .bind(token_hash)
      .bind(player.id)
      .execute(&mut *tx)
      .await?;

    tx.commit().await?;

    Ok(player)
  }

  async fn reset_bot_token(&self, nickname: String, token_hash: Vec<u8>) -> Result<Player> {
    let mut tx = self.pool.begin().await?;

    let player: Player = sqlx::query_as(
      "
SELECT id, nickname, rating, deviation, volatility, is_bot
FROM players
WHERE nickname = $1 AND is_bot
",
    )
    .bind(&nickname)
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(|| anyhow::anyhow!("no bot with nickname {}", nickname))?;

    sqlx::query("DELETE FROM bot_tokens WHERE player_id = $1")
      .bind(player.id)
      .execute(&mut *tx)
      .await?;

    sqlx::query("INSERT INTO bot_tokens (token_hash, player_id, created_at) VALUES ($1, $2, now())")
      .bind(token_hash)
      .bind(player.id)
      .execute(&mut *tx)
      .await?;

    tx.commit().await?;

    Ok(player)
  }

  async fn get_players(&self, player_ids: &[Uuid]) -> Result<Vec<Player>> {
    sqlx::query_as(
      "
SELECT id, nickname, rating, deviation, volatility, is_bot
FROM players
WHERE id IN (SELECT unnest($1::uuid[]))
",
    )
    .bind(player_ids)
    .fetch_all(&self.pool)
    .await
    .map_err(From::from)
  }

  async fn create_game(&self, game: Game, opening_moves: Vec<Move>) -> Result<()> {
    let mut tx = self.pool.begin().await?;

    sqlx::query(
      "
INSERT INTO games (id, red_player_id, black_player_id, start_time, width, height, total_time_ms, increment_ms, time_control, opening, opening_moves_count)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
",
    )
    .bind(game.id)
    .bind(game.red_player_id)
    .bind(game.black_player_id)
    .bind(game.start_time)
    .bind(game.width)
    .bind(game.height)
    .bind(game.total_time_ms)
    .bind(game.increment_ms)
    .bind(game.time_control)
    .bind(game.opening)
    .bind(game.opening_moves_count)
    .execute(&mut *tx)
    .await?;

    for m in opening_moves {
      insert_move(&mut *tx, m).await?;
    }

    tx.commit().await?;

    Ok(())
  }

  async fn create_move(&self, m: Move) -> Result<()> {
    insert_move(&self.pool, m).await
  }

  async fn create_draw_offer(&self, draw_offer: DrawOffer) -> Result<()> {
    sqlx::query(
      "
INSERT INTO draw_offers (game_id, player, offer, moves_count, \"timestamp\")
VALUES ($1, $2, $3, $4, $5)
",
    )
    .bind(draw_offer.game_id)
    .bind(draw_offer.player)
    .bind(draw_offer.offer)
    .bind(draw_offer.moves_count)
    .bind(draw_offer.timestamp)
    .execute(&self.pool)
    .await
    .map_err(From::from)
    .map(|_| ())
  }

  async fn update_player_nickname(&self, player_id: Uuid, nickname: &str) -> Result<bool> {
    let result = sqlx::query(
      "
UPDATE players SET nickname = $1
WHERE id = $2 AND NOT EXISTS (SELECT 1 FROM players WHERE lower(nickname) = lower($1))
",
    )
    .bind(nickname)
    .bind(player_id)
    .execute(&self.pool)
    .await;

    match result {
      Ok(result) => Ok(result.rows_affected() > 0),
      // Someone else has just taken it.
      Err(sqlx::Error::Database(error)) if error.is_unique_violation() => Ok(false),
      Err(error) => Err(error.into()),
    }
  }

  async fn is_nickname_available(&self, nickname: &str) -> Result<bool> {
    let taken: bool = sqlx::query_scalar("SELECT EXISTS (SELECT 1 FROM players WHERE lower(nickname) = lower($1))")
      .bind(nickname)
      .fetch_one(&self.pool)
      .await?;
    Ok(!taken)
  }

  async fn get_player_by_nickname(&self, nickname: &str) -> Result<Option<Player>> {
    sqlx::query_as(
      "
SELECT id, nickname, rating, deviation, volatility, is_bot
FROM players
WHERE nickname = $1
",
    )
    .bind(nickname)
    .fetch_optional(&self.pool)
    .await
    .map_err(From::from)
  }

  async fn get_game(&self, game_id: Uuid) -> Result<GameWithMoves> {
    let game = sqlx::query_as::<_, Game>(
      "SELECT id, red_player_id, black_player_id, start_time, width, height, total_time_ms, increment_ms, time_control, opening, opening_moves_count, result, finish_time FROM games WHERE id = $1"
    )
    .bind(game_id)
    .fetch_one(&self.pool)
    .await?;

    let moves = sqlx::query_as::<_, Move>(
      "SELECT game_id, player, \"number\", x, y, \"timestamp\" FROM moves WHERE game_id = $1 ORDER BY \"number\" ASC",
    )
    .bind(game_id)
    .fetch_all(&self.pool)
    .await?;

    Ok(GameWithMoves { game, moves })
  }

  async fn get_unfinished_games(&self) -> Result<Vec<UnfinishedGame>> {
    let games = sqlx::query_as::<_, Game>(
      "SELECT id, red_player_id, black_player_id, start_time, width, height, total_time_ms, increment_ms, time_control, opening, opening_moves_count, result, finish_time FROM games WHERE result IS NULL",
    )
    .fetch_all(&self.pool)
    .await?;

    let mut unfinished = Vec::with_capacity(games.len());
    for game in games {
      let moves = sqlx::query_as::<_, Move>(
        "SELECT game_id, player, \"number\", x, y, \"timestamp\" FROM moves WHERE game_id = $1 ORDER BY \"number\" ASC",
      )
      .bind(game.id)
      .fetch_all(&self.pool)
      .await?;

      // The last offer or cancellation after the last move tells whether an
      // offer is pending.
      let last_offer: Option<(Color, Option<bool>)> =
        sqlx::query_as("SELECT player, offer FROM draw_offers WHERE game_id = $1 AND moves_count = $2 ORDER BY \"timestamp\" DESC LIMIT 1")
          .bind(game.id)
          .bind(moves.len() as i16)
          .fetch_optional(&self.pool)
          .await?;

      unfinished.push(UnfinishedGame {
        game,
        moves,
        draw_offer: last_offer.and_then(|(player, offer)| (offer == Some(true)).then_some(player)),
      });
    }

    Ok(unfinished)
  }

  async fn get_player_games(&self, player_id: Uuid, offset: u64, limit: u32) -> Result<PlayerGames> {
    let total: i64 = sqlx::query_scalar(
      "SELECT count(*) FROM games WHERE (red_player_id = $1 OR black_player_id = $1) AND result IS NOT NULL",
    )
    .bind(player_id)
    .fetch_one(&self.pool)
    .await?;

    // The id makes the order the same for all pages.
    let games = sqlx::query_as::<_, Game>(
      "
SELECT id, red_player_id, black_player_id, start_time, width, height, total_time_ms, increment_ms, time_control, opening, opening_moves_count, result, finish_time
FROM games
WHERE (red_player_id = $1 OR black_player_id = $1) AND result IS NOT NULL
ORDER BY start_time DESC, id
OFFSET $2 LIMIT $3
",
    )
    .bind(player_id)
    .bind(offset as i64)
    .bind(limit as i64)
    .fetch_all(&self.pool)
    .await?;

    Ok(PlayerGames {
      games,
      total: total as u32,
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
    let mut tx = self.pool.begin().await?;

    if let Some(m) = last_move {
      insert_move(&mut *tx, m).await?;
    }

    let (red_player_id, black_player_id): (Uuid, Uuid) = sqlx::query_as(
      "
UPDATE games SET \"result\" = $1, finish_time = $2
WHERE id = $3 AND \"result\" IS NULL
RETURNING red_player_id, black_player_id
",
    )
    .bind(result)
    .bind(finish_time)
    .bind(game_id)
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(|| anyhow::anyhow!("no unfinished game {}", game_id))?;

    // Locks both rows until the commit, so a concurrent update of either
    // player waits here and then reads the result of this one. Rows are locked
    // after sorting, so locking in id order keeps updates over the same
    // players from deadlocking. A stronger FOR UPDATE would conflict with the
    // locks that creating a game takes on its players for the foreign keys, in
    // any order.
    let players: Vec<Player> = sqlx::query_as(
      "
SELECT id, nickname, rating, deviation, volatility, is_bot
FROM players
WHERE id = ANY($1)
ORDER BY id
FOR NO KEY UPDATE
",
    )
    .bind(&[red_player_id, black_player_id][..])
    .fetch_all(&mut *tx)
    .await?;
    let [a, b]: [Player; 2] = players
      .try_into()
      .map_err(|_| anyhow::anyhow!("can't find players {} and {}", red_player_id, black_player_id))?;
    let (red_player, black_player) = if a.id == red_player_id { (a, b) } else { (b, a) };

    let (red_rating, black_rating) = update(&red_player, &black_player);
    for (id, rating) in [(red_player_id, red_rating), (black_player_id, black_rating)] {
      sqlx::query("UPDATE players SET rating = $1, deviation = $2, volatility = $3 WHERE id = $4")
        .bind(rating.rating)
        .bind(rating.deviation)
        .bind(rating.volatility)
        .bind(id)
        .execute(&mut *tx)
        .await?;
    }

    tx.commit().await?;

    Ok((
      red_player.with_rating(red_rating),
      black_player.with_rating(black_rating),
    ))
  }
}
