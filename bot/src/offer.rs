//! Games the bot offers to play.

use anyhow::{Context, Result};
use oppai_field::player::Player;
use serde::Deserialize;
use std::{
  collections::HashMap,
  fmt, fs,
  path::{Path, PathBuf},
  time::Duration,
};
use uuid::Uuid;

use crate::{
  message::{FieldSize, GameConfig, GameTime, Move, OpenGame, Opening, PlayerInfo, TimeControl},
  position,
};

/// How many open games the server allows a bot to have.
pub const MAX_OFFERS: usize = 10;

/// A game for opponents to join.
#[derive(Clone, PartialEq, Debug)]
pub struct Offer {
  pub config: GameConfig,
  /// The moves to start from instead of a generated opening.
  pub position: Option<Vec<Move>>,
  /// The only player allowed to join, if set.
  pub opponent: Option<String>,
  /// The color of the bot.
  pub color: Player,
}

impl fmt::Display for Offer {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let GameConfig { size, time, opening } = &self.config;
    write!(
      f,
      "{}x{}, {:?}, {}s+{}s {:?}, playing {:?}",
      size.width, size.height, opening, time.total, time.increment, time.control, self.color
    )?;
    if let Some(opponent) = &self.opponent {
      write!(f, " against {}", opponent)?;
    }
    Ok(())
  }
}

impl Offer {
  /// Whether the game has the same settings, as far as it can be told without
  /// knowing its opponent and position.
  pub fn is_similar(&self, config: &GameConfig, color: Player) -> bool {
    self.config == *config && self.color == color
  }

  /// Whether the open game is the one created for this offer. An offline
  /// opponent can't be told from a different one, and neither can a custom
  /// position, then the game is considered different.
  fn is_same(&self, open_game: &OpenGame, players: &HashMap<Uuid, PlayerInfo>) -> bool {
    let same_opponent = match (open_game.opponent_id, self.opponent.as_ref()) {
      (None, None) => true,
      (Some(id), Some(nickname)) => players.get(&id).is_some_and(|player| player.nickname == *nickname),
      _ => false,
    };
    same_opponent && self.position.is_none() && self.is_similar(&open_game.config, open_game.color)
  }
}

/// Finds which offers the open games of the bot were created for, at most one
/// game for each. `known` are the games it's already known for. Unless `strict`,
/// a game that can't be told from the one for an offer is taken for it. Returns
/// indices of offers by games, and games that are not for any offer.
pub fn match_games(
  offers: &[Offer],
  known: &HashMap<Uuid, usize>,
  open_games: &HashMap<Uuid, &OpenGame>,
  players: &HashMap<Uuid, PlayerInfo>,
  strict: bool,
) -> (HashMap<Uuid, usize>, Vec<Uuid>) {
  let mut matched = known
    .iter()
    .filter(|(game_id, _)| open_games.contains_key(game_id))
    .map(|(&game_id, &offer)| (game_id, offer))
    .collect::<HashMap<_, _>>();
  let mut take = |is_match: &dyn Fn(&Offer, &OpenGame) -> bool| {
    for (&game_id, open_game) in open_games {
      if matched.contains_key(&game_id) {
        continue;
      }
      let free = (0..offers.len())
        .find(|&offer| !matched.values().any(|&taken| taken == offer) && is_match(&offers[offer], open_game));
      if let Some(offer) = free {
        matched.insert(game_id, offer);
      }
    }
  };
  take(&|offer, open_game| offer.is_same(open_game, players));
  if !strict {
    take(&|offer, open_game| offer.is_similar(&open_game.config, open_game.color));
  }
  let rest = open_games
    .keys()
    .filter(|game_id| !matched.contains_key(game_id))
    .copied()
    .collect();
  (matched, rest)
}

/// Settings of a game as they are given by the user.
#[derive(Clone, Debug)]
pub struct Settings {
  pub size: FieldSize,
  pub total: Duration,
  pub increment: Duration,
  pub control: TimeControl,
  pub opening: Opening,
  /// The file with the position to start from. Overrides the size and opening.
  pub sgf: Option<PathBuf>,
  pub opponent: Option<String>,
  pub color: Player,
}

impl Settings {
  /// Checks the server limits as well, so that a bad config doesn't look like a
  /// connection failure.
  pub fn offer(self) -> Result<Offer> {
    let (size, opening, position) = match &self.sgf {
      Some(path) => {
        let (size, moves) =
          position::load(path).with_context(|| format!("can't start from the position in {}", path.display()))?;
        (size, Opening::Custom, Some(moves))
      }
      None => (self.size, self.opening, None),
    };
    if !position::SIDES.contains(&size.width) || !position::SIDES.contains(&size.height) {
      anyhow::bail!(
        "the field sides must be from {} to {}",
        position::SIDES.start(),
        position::SIDES.end()
      );
    }
    if opening
      .initial_position()
      .is_some_and(|position| !position.fits(size.width, size.height))
    {
      anyhow::bail!("the opening doesn't fit the field");
    }
    if self.total < Duration::from_secs(10) || self.total > Duration::from_secs(5 * 24 * 60 * 60) {
      anyhow::bail!("the total time must be from 10s to 5days");
    }
    if self.increment > Duration::from_secs(24 * 60 * 60) {
      anyhow::bail!("the increment must be at most 1day");
    }
    Ok(Offer {
      config: GameConfig {
        size,
        time: GameTime {
          total: self.total.as_secs(),
          increment: self.increment.as_secs(),
          control: self.control,
        },
        opening,
      },
      position,
      opponent: self.opponent,
      color: self.color,
    })
  }
}

pub const TIME_CONTROLS: [&str; 2] = ["fischer", "delay"];
pub const OPENINGS: [&str; 3] = ["cross", "triple-cross", "quadruple-cross"];
pub const COLORS: [&str; 2] = ["red", "black"];

pub fn parse_time_control(s: &str) -> Result<TimeControl> {
  match s {
    "fischer" => Ok(TimeControl::Fischer),
    "delay" => Ok(TimeControl::Delay),
    _ => anyhow::bail!("unknown time control {:?}, must be one of {:?}", s, TIME_CONTROLS),
  }
}

pub fn parse_opening(s: &str) -> Result<Opening> {
  match s {
    "cross" => Ok(Opening::Cross),
    "triple-cross" => Ok(Opening::TripleCross),
    "quadruple-cross" => Ok(Opening::QuadrupleCross),
    _ => anyhow::bail!("unknown opening {:?}, must be one of {:?}", s, OPENINGS),
  }
}

pub fn parse_color(s: &str) -> Result<Player> {
  match s {
    "red" => Ok(Player::Red),
    "black" => Ok(Player::Black),
    _ => anyhow::bail!("unknown color {:?}, must be one of {:?}", s, COLORS),
  }
}

/// A game in the file. The fields are named after the command line options and
/// have the same values. What is missing is taken from these options.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
struct Entry {
  width: Option<u32>,
  height: Option<u32>,
  total_time: Option<String>,
  increment: Option<String>,
  time_control: Option<String>,
  opening: Option<String>,
  /// Relative to the directory of the file.
  sgf: Option<PathBuf>,
  opponent: Option<String>,
  color: Option<String>,
}

impl Entry {
  fn settings(self, defaults: &Settings, directory: &Path) -> Result<Settings> {
    if self.sgf.is_some() && (self.width.is_some() || self.height.is_some() || self.opening.is_some()) {
      anyhow::bail!("the field size and opening can't be set together with sgf");
    }
    let duration = |name: &str, value: Option<String>, default: Duration| {
      value.map_or(Ok(default), |value| {
        humantime::parse_duration(&value).with_context(|| format!("invalid {} {:?}", name, value))
      })
    };
    Ok(Settings {
      size: FieldSize {
        width: self.width.unwrap_or(defaults.size.width),
        height: self.height.unwrap_or(defaults.size.height),
      },
      total: duration("total-time", self.total_time, defaults.total)?,
      increment: duration("increment", self.increment, defaults.increment)?,
      control: self
        .time_control
        .map_or(Ok(defaults.control), |control| parse_time_control(&control))?,
      opening: self
        .opening
        .map_or(Ok(defaults.opening), |opening| parse_opening(&opening))?,
      sgf: self
        .sgf
        .map(|path| directory.join(path))
        .or_else(|| defaults.sgf.clone()),
      opponent: self.opponent.or_else(|| defaults.opponent.clone()),
      color: self.color.map_or(Ok(defaults.color), |color| parse_color(&color))?,
    })
  }
}

/// Reads a JSON file with an array of games.
pub fn load(path: &Path, defaults: &Settings) -> Result<Vec<Offer>> {
  let directory = path.parent().unwrap_or(Path::new(""));
  parse(&fs::read_to_string(path)?, defaults, directory)
}

fn parse(json: &str, defaults: &Settings, directory: &Path) -> Result<Vec<Offer>> {
  let entries = serde_json::from_str::<Vec<Entry>>(json)?;
  if entries.is_empty() || entries.len() > MAX_OFFERS {
    anyhow::bail!("there must be from 1 to {} games, not {}", MAX_OFFERS, entries.len());
  }
  entries
    .into_iter()
    .enumerate()
    .map(|(i, entry)| {
      entry
        .settings(defaults, directory)
        .and_then(Settings::offer)
        .with_context(|| format!("game {}", i + 1))
    })
    .collect()
}

#[cfg(test)]
mod tests {
  use super::*;

  fn defaults() -> Settings {
    Settings {
      size: FieldSize { width: 39, height: 32 },
      total: Duration::from_secs(300),
      increment: Duration::from_secs(5),
      control: TimeControl::Fischer,
      opening: Opening::Cross,
      sgf: None,
      opponent: None,
      color: Player::Red,
    }
  }

  fn offers(json: &str) -> Vec<Offer> {
    parse(json, &defaults(), Path::new("")).unwrap()
  }

  /// The game the server would show for the offer.
  fn open_game(offer: &Offer, opponent_id: Option<Uuid>) -> OpenGame {
    OpenGame {
      player_id: Uuid::nil(),
      config: offer.config.clone(),
      opponent_id,
      color: offer.color,
    }
  }

  #[test]
  fn missing_settings_are_the_default_ones() {
    let offers = offers(
      r#"[
        {},
        {"width": 20, "height": 21, "total-time": "3m", "increment": "2s", "time-control": "delay",
         "opening": "triple-cross", "opponent": "alice", "color": "black"}
      ]"#,
    );
    assert_eq!(offers[0], defaults().offer().unwrap());
    assert_eq!(
      offers[1],
      Offer {
        config: GameConfig {
          size: FieldSize { width: 20, height: 21 },
          time: GameTime {
            total: 180,
            increment: 2,
            control: TimeControl::Delay,
          },
          opening: Opening::TripleCross,
        },
        position: None,
        opponent: Some("alice".to_string()),
        color: Player::Black,
      }
    );
  }

  #[test]
  fn invalid_games_are_rejected() {
    let many = format!("[{}]", vec!["{}"; MAX_OFFERS + 1].join(","));
    for (json, message) in [
      ("[]", "from 1 to 10 games"),
      (many.as_str(), "from 1 to 10 games"),
      (r#"[{"widht": 20}]"#, "widht"),
      (r#"[{}, {"width": 9}]"#, "game 2: the field sides"),
      (r#"[{"total-time": "5s"}]"#, "game 1: the total time"),
      (r#"[{"total-time": "5"}]"#, "invalid total-time"),
      (r#"[{"increment": "2days"}]"#, "the increment"),
      (r#"[{"opening": "circle"}]"#, "unknown opening"),
      (r#"[{"color": "green"}]"#, "unknown color"),
      (r#"[{"time-control": "byoyomi"}]"#, "unknown time control"),
      (r#"[{"sgf": "a.sgf", "width": 20}]"#, "together with sgf"),
      (r#"[{"sgf": "missing.sgf"}]"#, "missing.sgf"),
    ] {
      let error = format!("{:#}", parse(json, &defaults(), Path::new("")).unwrap_err());
      assert!(error.contains(message), "{json}: {error}");
    }
  }

  #[test]
  fn games_are_matched_to_offers() {
    let offers = offers(r#"[{"width": 20}, {"width": 20}, {"width": 30}, {"width": 20, "opponent": "alice"}]"#);
    let alice = Uuid::from_u128(100);
    let players = HashMap::from([(
      alice,
      PlayerInfo {
        nickname: "alice".to_string(),
      },
    )]);
    let similar = open_game(&offers[0], None);
    let other = open_game(&defaults().offer().unwrap(), None);
    let for_alice = open_game(&offers[3], Some(alice));
    let ids = [1, 2, 3, 4, 5].map(Uuid::from_u128);
    let games = HashMap::from([
      (ids[0], &similar),
      (ids[1], &similar),
      (ids[2], &similar),
      (ids[3], &other),
      (ids[4], &for_alice),
    ]);

    let (matched, mut rest) = match_games(&offers, &HashMap::new(), &games, &players, true);
    // One of the three similar games is extra.
    let mut taken = matched.values().copied().collect::<Vec<_>>();
    taken.sort();
    assert_eq!(taken, [0, 1, 3]);
    assert_eq!(matched[&ids[4]], 3);
    rest.sort();
    assert_eq!(rest.len(), 2);
    assert_eq!(rest[1], ids[3]);

    // What is known is kept, unless the game is gone.
    let known = HashMap::from([(ids[1], 0), (Uuid::from_u128(6), 2)]);
    let (matched, _) = match_games(&offers, &known, &games, &players, true);
    assert_eq!(matched[&ids[1]], 0);
    assert!(!matched.values().any(|&offer| offer == 2));
  }

  #[test]
  fn games_with_unknown_opponents_are_matched_unless_strict() {
    let offers = offers(r#"[{"opponent": "alice"}]"#);
    let game = open_game(&offers[0], Some(Uuid::from_u128(100)));
    let id = Uuid::from_u128(1);
    let games = HashMap::from([(id, &game)]);
    let matched = |strict| match_games(&offers, &HashMap::new(), &games, &HashMap::new(), strict);
    assert_eq!(matched(true), (HashMap::new(), vec![id]));
    assert_eq!(matched(false), (HashMap::from([(id, 0)]), Vec::new()));
  }
}
