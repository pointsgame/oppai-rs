-- Games can start from a position given by their creator. It might have any
-- number of moves, so the number can't be told from the opening anymore.
ALTER TYPE opening ADD VALUE 'custom';
ALTER TABLE games ADD COLUMN opening_moves_count smallint;
UPDATE games SET opening_moves_count = CASE opening
  WHEN 'cross' THEN 4
  WHEN 'triple_cross' THEN 8
  WHEN 'quadruple_cross' THEN 16
END;
ALTER TABLE games ALTER COLUMN opening_moves_count SET NOT NULL;
