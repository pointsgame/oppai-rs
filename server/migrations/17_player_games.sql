-- Games are listed in profiles of their players.
CREATE INDEX games_red_player_id ON games (red_player_id);
CREATE INDEX games_black_player_id ON games (black_player_id);
