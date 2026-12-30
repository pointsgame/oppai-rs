mod config;

use std::cmp::Ordering;
use std::fmt;
use std::fs::{File, OpenOptions};
#[cfg(feature = "term-render")]
use std::io::Error;
use std::io::Write;
use std::io::{Result, stdout};
use std::iter;
use std::ops::Add;
use std::time::Duration;

use config::cli_parse;
use crossterm::{
  QueueableCommand,
  cursor::MoveTo,
  terminal::{Clear, ClearType},
};
use oppai_client::{Client, Constraint};
use oppai_field::extended_field::ExtendedField;
use oppai_field::field::{NonZeroPos, Pos};
use oppai_field::player::Player;
use oppai_initial::opening::opening;
use oppai_sgf::to_sgf;
#[cfg(feature = "term-render")]
use oppai_term_render::render;
use rand::make_rng;
use rand::rngs::SmallRng;
use sgf_parse::{GameTree, SimpleText, serialize, unknown_game::Prop};

#[derive(Clone, Copy, PartialEq, Debug, Default)]
struct Stats {
  wins: u32,
  loses: u32,
  draws: u32,
}

impl Add<Stats> for Stats {
  type Output = Self;

  fn add(self, rhs: Stats) -> Self::Output {
    Stats {
      wins: self.wins + rhs.wins,
      loses: self.loses + rhs.loses,
      draws: self.draws + rhs.draws,
    }
  }
}

impl fmt::Display for Stats {
  fn fmt(&self, f: &mut fmt::Formatter) -> std::fmt::Result {
    write!(f, "{}/{}/{}", self.wins, self.draws, self.loses)
  }
}

impl Stats {
  const WIN: Self = Stats {
    wins: 1,
    loses: 0,
    draws: 0,
  };

  const LOOSE: Self = Stats {
    wins: 0,
    loses: 1,
    draws: 0,
  };

  const DRAW: Self = Stats {
    wins: 0,
    loses: 0,
    draws: 1,
  };
}

struct Game {
  field: ExtendedField,
  client1: Client,
  client2: Client,
  time: Duration,
}

impl Game {
  async fn best_move(&mut self, player: Player, swap: bool) -> Result<Option<NonZeroPos>> {
    let moves = if swap {
      self.client2.analyze(player, Constraint::Time(self.time)).await?
    } else {
      self.client1.analyze(player, Constraint::Time(self.time)).await?
    };
    Ok(
      moves
        .into_iter()
        .max_by(|m1, m2| m1.weight.partial_cmp(&m2.weight).unwrap())
        .map(|m| self.field.field.to_pos(m.coords.x, m.coords.y))
        .and_then(NonZeroPos::new),
    )
  }

  async fn put_point(&mut self, pos: Pos, player: Player) -> Result<bool> {
    if self.field.put_players_point(pos, player) {
      self.field.field.update_grounded();
      let x = self.field.field.to_x(pos);
      let y = self.field.field.to_y(pos);
      Ok(self.client1.put_point(x, y, player).await? && self.client2.put_point(x, y, player).await?)
    } else {
      Ok(false)
    }
  }

  /// Places the opening moves, which alternate between the players starting
  /// with `player`.
  async fn place_opening(&mut self, moves: &[(u32, u32)], mut player: Player) -> Result<()> {
    for &(x, y) in moves {
      let pos = self.field.field.to_pos(x, y);
      self.put_point(pos, player).await?;
      player = player.next();
    }
    Ok(())
  }

  fn is_game_over(&self) -> bool {
    self.field.field.is_game_over(0)
  }

  fn stats(&self, swap: bool) -> Stats {
    match self.field.field.score(Player::Red).cmp(&0) {
      Ordering::Less => {
        if swap {
          Stats::WIN
        } else {
          Stats::LOOSE
        }
      }
      Ordering::Greater => {
        if swap {
          Stats::LOOSE
        } else {
          Stats::WIN
        }
      }
      Ordering::Equal => Stats::DRAW,
    }
  }

  /// The played game as an SGF, with the AIs named by their commands.
  fn sgf(&self, red: &str, black: &str) -> Option<String> {
    let mut node = to_sgf(&self.field)?;
    node.properties.push(Prop::PW(red.into()));
    node.properties.push(Prop::PB(black.into()));
    let score = self.field.field.score(Player::Red);
    node.properties.push(Prop::RE(match score.cmp(&0) {
      Ordering::Equal => "0".into(),
      Ordering::Greater => SimpleText {
        text: format!("W+{}", score),
      },
      Ordering::Less => SimpleText {
        text: format!("B+{}", -score),
      },
    }));
    Some(serialize(iter::once(&GameTree::Unknown(node))))
  }

  fn clear_screen() {
    let mut out = stdout();
    out.queue(Clear(ClearType::All)).unwrap();
    out.queue(Clear(ClearType::Purge)).unwrap();
    out.queue(MoveTo(0, 0)).unwrap();
    out.flush().unwrap();
  }

  #[cfg(not(feature = "term-render"))]
  fn draw(&self, stats: &Stats, _ascii: bool) -> Result<()> {
    Game::clear_screen();
    print!("{}", self.field.field);
    println!("{}", stats);
    Ok(())
  }

  #[cfg(feature = "term-render")]
  fn draw(&self, stats: &Stats, ascii: bool) -> Result<()> {
    Game::clear_screen();
    if ascii {
      print!("{}", self.field.field);
    } else {
      let config = oppai_svg::Config {
        width: 256,
        height: 256,
        ..oppai_svg::Config::default()
      };
      render(&self.field, &config).map_err(Error::other)?;
    }
    println!("{}", stats);
    Ok(())
  }

  async fn play(&mut self, mut player: Player, swap: bool, stats: &mut Stats, ascii: bool) -> Result<()> {
    let mut cur_swap = swap;
    self.draw(stats, ascii)?;
    while let Some(pos) = self.best_move(player, cur_swap).await? {
      if !self.put_point(pos.get(), player).await? {
        break;
      }
      self.draw(stats, ascii)?;
      if self.is_game_over() {
        break;
      }
      player = player.next();
      cur_swap = !cur_swap;
    }
    *stats = *stats + self.stats(swap);
    Ok(())
  }

  async fn init(&mut self) -> Result<()> {
    self.field.clear();
    self
      .client1
      .init(self.field.field.width(), self.field.field.height())
      .await?;
    self
      .client2
      .init(self.field.field.width(), self.field.field.height())
      .await?;
    Ok(())
  }
}

/// The command line an AI is run with, to name it.
fn command_line(ai: &str, args: &[String]) -> String {
  iter::once(ai)
    .chain(args.iter().map(String::as_str))
    .collect::<Vec<_>>()
    .join(" ")
}

fn main() -> Result<()> {
  let env = env_logger::Env::default().filter_or("RUST_LOG", "warn,oppai=info");
  env_logger::Builder::from_env(env).init();

  let config = cli_parse();

  let ai1_name = command_line(&config.ai1, &config.ai1_args);
  let ai2_name = command_line(&config.ai2, &config.ai2_args);
  // Appended to, so that games of earlier runs are kept.
  let mut sgf_file: Option<File> = config
    .sgf
    .as_ref()
    .map(|path| OpenOptions::new().create(true).append(true).open(path))
    .transpose()?;

  let mut rng = make_rng::<SmallRng>();
  let mut game = Game {
    field: ExtendedField::new_from_rng(config.width, config.height, &mut rng),
    client1: Client::spawn(config.ai1, config.ai1_args)?,
    client2: Client::spawn(config.ai2, config.ai2_args)?,
    time: config.time,
  };

  let player = Player::default();
  let mut stats = Stats::default();
  let mut swap = false;

  #[cfg(feature = "term-render")]
  let ascii = config.ascii;
  #[cfg(not(feature = "term-render"))]
  let ascii = true;
  let future = async {
    let mut opening_moves = Vec::new();
    loop {
      // Both games of a pair, with the colours swapped, start from the same
      // opening. Openings have an even number of moves, so the first player
      // moves next.
      if !swap {
        opening_moves = opening(config.width, config.height, &mut rng);
      }
      game.init().await?;
      game.place_opening(&opening_moves, player).await?;
      game.play(player, swap, &mut stats, ascii).await?;
      if let Some(file) = sgf_file.as_mut() {
        // The first AI moves first unless the colours are swapped.
        let (first, second) = if swap {
          (&ai2_name, &ai1_name)
        } else {
          (&ai1_name, &ai2_name)
        };
        let (red, black) = if player == Player::Red {
          (first, second)
        } else {
          (second, first)
        };
        match game.sgf(red, black) {
          Some(sgf) => {
            writeln!(file, "{}", sgf)?;
            file.flush()?;
          }
          None => log::warn!("The field is too big to be saved as SGF"),
        }
      }
      swap = !swap;
    }
  };

  futures::executor::block_on(future)
}
