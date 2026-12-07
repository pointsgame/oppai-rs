use crate::spiral::Spiral;
use oppai_field::field::{Field, Pos};
use oppai_field::player::Player;
use oppai_rotate::rotate::*;
use regex_automata::{
  Anchored, MatchKind,
  dfa::{
    Automaton, StartKind,
    dense::{self, DFA},
  },
  util::start,
};
use serde::{Deserialize, Serialize, Serializer};
use std::{
  cmp,
  collections::{HashMap, hash_map::Entry},
  fs::File,
  io::Read,
  str::FromStr,
};

/// The bytes board cells are matched as, from the side of the player the
/// patterns are searched for. They are the pattern symbols with the same
/// meaning, so the regexes built from patterns stay readable.
const EMPTY: u8 = b'.';
const OWN: u8 = b'X';
const ENEMY: u8 = b'O';
const BAD: u8 = b'#';

/// The regex matching any cell.
const ANY: &str = "[.XO#]";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Move {
  x: i32,
  y: i32,
}

/// The regex of a pattern's rotation and its moves relative to the center.
type Rule = (String, Vec<Move>);

/// Patterns compiled into a single DFA. Every rotation of every pattern is an
/// anchored regex over the cells along a spiral from its center, and the DFA
/// tells which of them match at a point after walking the spiral from it.
#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "SerializedPatterns")]
pub struct Patterns {
  min_size: u32,
  /// The moves of every pattern id of the DFA, relative to the center: those
  /// of all the rotations sharing its regex.
  moves: Vec<Vec<Move>>,
  /// `None` when there are no patterns.
  dfa: Option<DFA<Vec<u32>>>,
}

impl Default for Patterns {
  fn default() -> Self {
    Self {
      min_size: u32::MAX,
      moves: Vec::new(),
      dfa: None,
    }
  }
}

impl FromStr for Patterns {
  type Err = &'static str;

  /// Parses a single pattern.
  fn from_str(string: &str) -> Result<Patterns, &'static str> {
    let lines = string
      .lines()
      .map(str::trim)
      .filter(|line| !line.is_empty())
      .collect::<Vec<_>>();
    let (min_size, rules) = Patterns::parse(&lines)?;
    Ok(Patterns::build(min_size, rules))
  }
}

impl Patterns {
  fn covering_spiral_length(side_of_square: u32) -> u32 {
    let x = side_of_square / 2 + 1;
    let y = (1 - side_of_square % 2) * side_of_square * 2;
    (8 * x - 13) * x + 6 - y
  }

  /// Parses the rows of a pattern into its smaller side and the regex and
  /// moves of each of its rotations.
  fn parse(lines: &[&str]) -> Result<(u32, Vec<Rule>), &'static str> {
    let Some(first) = lines.first() else {
      return Err("Empty pattern.");
    };
    let width = first.chars().count() as u32;
    if lines.iter().any(|line| line.chars().count() as u32 != width) {
      return Err("Rows of the pattern have different lengths.");
    }
    let height = lines.len() as u32;
    let chars = lines.iter().flat_map(|line| line.chars()).collect::<Vec<_>>();

    let moves = Patterns::get_pattern_moves(width, &chars)?;

    let rules = (0..ROTATIONS)
      .map(|rotation| Patterns::rotation_rule(width, height, &moves, rotation, &chars))
      .collect::<Result<Vec<_>, _>>()?;
    Ok((cmp::min(width, height), rules))
  }

  /// The regex matching the cells of a rotated pattern along the spiral from
  /// its center, and its moves relative to the center.
  fn rotation_rule(
    width: u32,
    height: u32,
    moves: &[Move],
    rotation: u8,
    chars: &[char],
  ) -> Result<Rule, &'static str> {
    let (rotated_width, rotated_height) = rotate_sizes(width, height, rotation);
    let center_x = (rotated_width - 1) / 2;
    let center_y = (rotated_height - 1) / 2;
    let spiral_length = Patterns::covering_spiral_length(cmp::max(width, height)) as usize;
    let mut cells = Vec::with_capacity(spiral_length);
    for (shift_x, shift_y) in Spiral::default().take(spiral_length) {
      let rotated_x = center_x as i32 + shift_x;
      let rotated_y = center_y as i32 + shift_y;
      let cell =
        if rotated_x >= 0 && rotated_x < rotated_width as i32 && rotated_y >= 0 && rotated_y < rotated_height as i32 {
          let (x, y) = rotate_back(
            rotated_width,
            rotated_height,
            rotated_x as u32,
            rotated_y as u32,
            rotation,
          );
          match chars[(y * width + x) as usize] {
            '.' | '+' => r"\.",
            '?' => "[.XO]",
            '*' => ANY,
            'X' => "X",
            'O' => "O",
            'x' => "[.X]",
            'o' => "[.O]",
            '#' => "#",
            _ => return Err("Invalid character in the pattern."),
          }
        } else {
          ANY
        };
      cells.push(cell);
    }
    // Cells matching anything at the end don't need to be checked. The first
    // one is kept so that the regex doesn't match the empty string.
    while cells.len() > 1 && cells.last() == Some(&ANY) {
      cells.pop();
    }
    let rotated_moves = moves
      .iter()
      .map(|m| {
        let (x, y) = rotate(width, height, m.x as u32, m.y as u32, rotation);
        Move {
          x: x as i32 - center_x as i32,
          y: y as i32 - center_y as i32,
        }
      })
      .collect();
    Ok((cells.concat(), rotated_moves))
  }

  fn get_pattern_moves(width: u32, chars: &[char]) -> Result<Vec<Move>, &'static str> {
    let moves = chars
      .iter()
      .enumerate()
      .filter(|&(_, &c)| c == '+')
      .map(|(i, _)| Move {
        x: (i as u32 % width) as i32,
        y: (i as u32 / width) as i32,
      })
      .collect::<Vec<_>>();

    if moves.is_empty() {
      Err("Moves are not defined.")
    } else {
      Ok(moves)
    }
  }

  /// Builds the DFA of the rules, merging the ones with the same regex - like
  /// the rotations of a symmetric pattern - into one pattern id with the moves
  /// of all of them.
  fn build(min_size: u32, rules: Vec<Rule>) -> Patterns {
    let mut regexes = Vec::new();
    let mut moves = Vec::<Vec<Move>>::new();
    let mut ids = HashMap::<String, usize>::new();
    for (regex, rule_moves) in rules {
      match ids.entry(regex) {
        Entry::Occupied(entry) => moves[*entry.get()].extend(rule_moves),
        Entry::Vacant(entry) => {
          regexes.push(entry.key().clone());
          entry.insert(moves.len());
          moves.push(rule_moves);
        }
      }
    }
    if regexes.is_empty() {
      return Patterns::default();
    }
    let dfa = dense::Builder::new()
      .configure(
        dense::Config::new()
          // Every pattern matching along the spiral counts, not just the
          // first or the longest one.
          .match_kind(MatchKind::All)
          .start_kind(StartKind::Anchored),
      )
      .build_many(&regexes)
      .expect("patterns regexes must compile");
    Patterns {
      min_size,
      moves,
      dfa: Some(dfa),
    }
  }

  /// Parses texts of patterns separated by blank lines, skipping the ones that
  /// fail to parse.
  pub(crate) fn from_texts<'a, I: IntoIterator<Item = &'a str>>(texts: I) -> Patterns {
    let mut min_size = u32::MAX;
    let mut rules = Vec::new();
    for text in texts {
      let lines = text.lines().map(str::trim).collect::<Vec<_>>();
      for pattern in lines
        .split(|line| line.is_empty())
        .filter(|pattern| !pattern.is_empty())
      {
        match Patterns::parse(pattern) {
          Ok((size, pattern_rules)) => {
            min_size = cmp::min(min_size, size);
            rules.extend(pattern_rules);
          }
          Err(e) => error!("Failed to parse pattern: {}\n{}", e, pattern.join("\n")),
        }
      }
    }
    Patterns::build(min_size, rules)
  }

  /// Reads patterns separated by blank lines from the files.
  pub fn from_files<T: Iterator<Item = File>>(files: T) -> std::io::Result<Patterns> {
    let texts = files
      .map(|mut file| {
        let mut text = String::new();
        file.read_to_string(&mut text).map(|_| text)
      })
      .collect::<std::io::Result<Vec<_>>>()?;
    let patterns = Patterns::from_texts(texts.iter().map(String::as_str));
    info!(
      "Patterns DFA: {} patterns, {} bytes.",
      patterns.moves.len(),
      patterns.memory_usage()
    );
    Ok(patterns)
  }

  /// The heap memory used by the DFA.
  pub fn memory_usage(&self) -> usize {
    self.dfa.as_ref().map_or(0, DFA::memory_usage)
  }

  pub fn find(&self, field: &Field, player: Player, first_match: bool) -> Vec<Pos> {
    let width = field.width() as i32;
    let height = field.height() as i32;
    let Some(dfa) = &self.dfa else {
      return Vec::new();
    };
    if width < self.min_size.saturating_sub(2) as i32 || height < self.min_size.saturating_sub(2) as i32 {
      return Vec::new();
    }
    let start = dfa
      .start_state(&start::Config::new().anchored(Anchored::Yes))
      .expect("patterns DFA must have an anchored start state");
    let (red, black) = if player == Player::Red {
      (OWN, ENEMY)
    } else {
      (ENEMY, OWN)
    };
    // The byte the cell at the coordinates is matched as.
    let cell_byte = |x: i32, y: i32| {
      if x < 0 || x >= width || y < 0 || y >= height {
        return BAD;
      }
      let cell = field.cell(field.to_pos(x as u32, y as u32));
      if cell.is_bad() {
        BAD
      } else {
        match cell.get_owner() {
          Some(Player::Red) => red,
          Some(Player::Black) => black,
          None => EMPTY,
        }
      }
    };
    let mut matched = Vec::new();
    let left_border = (self.min_size as i32 - 1) / 2 - 1;
    let right_border = self.min_size as i32 / 2 - 1;
    'scan: for y in left_border..height - right_border {
      for x in left_border..width - right_border {
        let mut state = start;
        for (shift_x, shift_y) in Spiral::default() {
          state = dfa.next_state(state, cell_byte(x + shift_x, y + shift_y));
          if dfa.is_special_state(state) {
            // Matches are reported one cell late, in the state after the cell
            // following them, so they are the patterns ending before this cell.
            if dfa.is_match_state(state) {
              for i in 0..dfa.match_len(state) {
                for m in &self.moves[dfa.match_pattern(state, i).as_usize()] {
                  matched.push(field.to_pos((x + m.x) as u32, (y + m.y) as u32));
                }
              }
              if first_match {
                break 'scan;
              }
            } else if dfa.is_dead_state(state) {
              break;
            }
          }
        }
      }
    }
    info!(
      "Found moves: {:?}.",
      matched
        .iter()
        .map(|&pos| (field.to_x(pos), field.to_y(pos)))
        .collect::<Vec<(u32, u32)>>()
    );
    matched
  }
}

/// The serialized form of [`Patterns`]: the DFA is stored in the native-endian
/// format of `regex-automata`, so loading it only validates it.
#[derive(Serialize, Deserialize)]
struct SerializedPatterns {
  min_size: u32,
  moves: Vec<Vec<Move>>,
  dfa: Option<Vec<u8>>,
}

impl Serialize for Patterns {
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    SerializedPatterns {
      min_size: self.min_size,
      moves: self.moves.clone(),
      dfa: self.dfa.as_ref().map(|dfa| {
        let (mut bytes, padding) = dfa.to_bytes_native_endian();
        bytes.drain(..padding);
        bytes
      }),
    }
    .serialize(serializer)
  }
}

impl TryFrom<SerializedPatterns> for Patterns {
  type Error = String;

  fn try_from(patterns: SerializedPatterns) -> Result<Self, String> {
    let dfa = patterns
      .dfa
      .map(|bytes| {
        // The DFA can only be read from bytes aligned as its `u32` states.
        let mut buffer = vec![0u8; bytes.len() + 3];
        let offset = buffer.as_ptr().align_offset(4);
        let aligned = buffer
          .get_mut(offset..offset + bytes.len())
          .ok_or("failed to align the patterns DFA")?;
        aligned.copy_from_slice(&bytes);
        DFA::from_bytes(aligned)
          .map(|(dfa, _)| dfa.to_owned())
          .map_err(|e| e.to_string())
      })
      .transpose()?;
    if dfa.as_ref().map_or(0, Automaton::pattern_len) != patterns.moves.len() {
      return Err("patterns DFA doesn't match its moves".to_owned());
    }
    Ok(Patterns {
      min_size: patterns.min_size,
      moves: patterns.moves,
      dfa,
    })
  }
}
