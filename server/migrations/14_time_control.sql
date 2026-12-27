-- For the delay time control `increment_ms` is the delay.
CREATE TYPE time_control AS ENUM ('fischer', 'delay');
ALTER TABLE games ADD COLUMN time_control time_control NOT NULL DEFAULT 'fischer';
