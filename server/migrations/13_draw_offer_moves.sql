-- A draw offer is valid only until the next move, so it has to be known which
-- position it was made in.
ALTER TABLE draw_offers ADD COLUMN moves_count smallint NOT NULL DEFAULT 0;
