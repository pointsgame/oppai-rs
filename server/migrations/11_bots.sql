-- Bot accounts have no OIDC identity, so they can't be signed into from the
-- web; they authenticate only with tokens.
ALTER TABLE players ADD COLUMN is_bot boolean NOT NULL DEFAULT false;

CREATE TABLE IF NOT EXISTS bot_tokens (
  -- SHA-256 of the token; the token itself is never stored.
  token_hash bytea PRIMARY KEY,
  player_id uuid NOT NULL REFERENCES players (id),
  created_at timestamp NOT NULL
);

CREATE INDEX bot_tokens_player_id ON bot_tokens (player_id);
