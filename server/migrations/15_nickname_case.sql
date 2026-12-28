-- Nicknames that differ only by case are treated as the same when a new one is
-- chosen. The index isn't unique because such nicknames might exist already.
CREATE INDEX players_lower_nickname ON players (lower(nickname));
