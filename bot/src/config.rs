use anyhow::Context;
use burn::tensor::Device;
use clap::{Arg, Command, value_parser};
use oppai_ais::cli::*;
use oppai_ais::oppai::Config as AIConfig;
use oppai_zero_burn::{
  device::{DEVICE_HELP, parse_device},
  model::ModelConfig,
};
use std::{path::PathBuf, time::Duration};

use crate::{
  message::FieldSize,
  offer::{self, COLORS, OPENINGS, Offer, Settings, TIME_CONTROLS},
};

#[derive(Clone, PartialEq, Debug)]
pub struct Config {
  pub url: String,
  pub token: String,
  /// The games to choose from. Only one of them is played at a time.
  pub offers: Vec<Offer>,
  pub time_divisor: u32,
  pub time_gap: Duration,
  pub max_move_time: Option<Duration>,
  /// How long to think on each opponent's turn at most, if at all.
  pub ponder_time: Option<Duration>,
  pub reconnect_attempts: u32,
  /// Whether to create new games after the previous one is over.
  pub continuous: bool,
  pub ai: AIConfig,
  pub patterns: Vec<String>,
  pub patterns_cache: Option<String>,
  pub model: Option<String>,
  pub model_config: ModelConfig,
  pub device: Device,
  pub half: bool,
}

pub fn cli_parse() -> Config {
  let matches = Command::new(clap::crate_name!())
    .version(clap::crate_version!())
    .author(clap::crate_authors!("\n"))
    .about("Plays on a kropki server as a bot")
    .groups(groups())
    .args(args())
    .arg(
      Arg::new("url")
        .long("url")
        .help("WebSocket URL of the server")
        .num_args(1)
        .required(true)
        .env("OPPAI_BOT_URL"),
    )
    .arg(
      Arg::new("token")
        .long("token")
        .help("Bot token. Prefer passing it through the environment, so it doesn't show up in the process list")
        .num_args(1)
        .required(true)
        .hide_env_values(true)
        .env("OPPAI_BOT_TOKEN"),
    )
    .arg(
      Arg::new("width")
        .long("width")
        .help("Field width")
        .num_args(1)
        .value_parser(value_parser!(u32).range(10..=50))
        .default_value("39"),
    )
    .arg(
      Arg::new("height")
        .long("height")
        .help("Field height")
        .num_args(1)
        .value_parser(value_parser!(u32).range(10..=50))
        .default_value("32"),
    )
    .arg(
      Arg::new("total-time")
        .long("total-time")
        .help("Time each player has for the game, at least 10s")
        .num_args(1)
        .value_parser(value_parser!(humantime::Duration))
        .default_value("5m"),
    )
    .arg(
      Arg::new("increment")
        .long("increment")
        .help("Time added to a player's clock after each move, or the delay for the delay time control")
        .num_args(1)
        .value_parser(value_parser!(humantime::Duration))
        .default_value("5s"),
    )
    .arg(
      Arg::new("time-control")
        .long("time-control")
        .help(
          "With fischer the increment is added to the clock after each move. With delay the clock starts running \
           only after the increment has passed, and what is not used of it is lost",
        )
        .num_args(1)
        .value_parser(TIME_CONTROLS)
        .default_value("fischer"),
    )
    .arg(
      Arg::new("opening")
        .long("opening")
        .help("Initial position")
        .num_args(1)
        .value_parser(OPENINGS)
        .default_value("cross"),
    )
    .arg(
      Arg::new("sgf")
        .long("sgf")
        .help(
          "SGF file with the position to start from: the last one of its main variation. It also sets the field size. \
           The opponent of the one who made the last move there is to move",
        )
        .num_args(1)
        .value_parser(value_parser!(PathBuf))
        .conflicts_with_all(["width", "height", "opening"]),
    )
    .arg(
      Arg::new("games")
        .long("games")
        .help(
          "JSON file with several games for opponents to choose from. Once one of them is joined, the others are \
           closed until it's over",
        )
        .long_help(
          "JSON file with several games for opponents to choose from. Once one of them is joined, the others are \
           closed until it's over. It's an array of objects with the fields width, height, total-time, increment, \
           time-control, opening, sgf, opponent and color, all optional. They have the same meaning as the options \
           with these names, and these options set the values for the games that miss them. For example: \
           [{\"width\": 20, \"height\": 20, \"total-time\": \"3m\"}, {\"opening\": \"triple-cross\"}]",
        )
        .num_args(1)
        .value_parser(value_parser!(PathBuf))
        .conflicts_with("sgf"),
    )
    .arg(
      Arg::new("opponent")
        .long("opponent")
        .help("Nickname of the only player allowed to join the game")
        .num_args(1),
    )
    .arg(
      Arg::new("color")
        .long("color")
        .help("Color the bot plays. Red moves first, unless the position is set with --sgf")
        .num_args(1)
        .value_parser(COLORS)
        .default_value("red"),
    )
    .arg(
      Arg::new("time-divisor")
        .long("time-divisor")
        .help("Each move is given the remaining time divided by this plus the increment")
        .num_args(1)
        .value_parser(value_parser!(u32).range(1..))
        .default_value("30"),
    )
    .arg(
      Arg::new("time-gap")
        .short('g')
        .long("time-gap")
        .help("Time reserved for network latency on each move")
        .num_args(1)
        .value_parser(value_parser!(humantime::Duration))
        .default_value("500ms"),
    )
    .arg(
      Arg::new("max-move-time")
        .long("max-move-time")
        .help("Upper limit of time spent on a single move")
        .num_args(1)
        .value_parser(value_parser!(humantime::Duration)),
    )
    .arg(
      Arg::new("ponder")
        .long("ponder")
        .help("Think on the opponent's turn. Has no effect with the Heuristic and ZeroPolicy solvers")
        .action(clap::ArgAction::SetTrue),
    )
    .arg(
      Arg::new("max-ponder-time")
        .long("max-ponder-time")
        .help(
          "Upper limit of time spent thinking on a single opponent's turn. The search tree grows all that time, so \
           it limits the memory usage",
        )
        .num_args(1)
        .value_parser(value_parser!(humantime::Duration))
        .default_value("1m"),
    )
    .arg(
      Arg::new("continuous")
        .long("continuous")
        .help("Keep creating and playing games one after another instead of exiting after a single one")
        .action(clap::ArgAction::SetTrue),
    )
    .arg(
      Arg::new("reconnect-attempts")
        .long("reconnect-attempts")
        .help("How many times in a row to try reconnecting after the connection is lost")
        .num_args(1)
        .value_parser(value_parser!(u32))
        .default_value("10"),
    )
    .arg(
      Arg::new("patterns-file")
        .short('p')
        .long("patterns-file")
        .help("Patterns file to use")
        .num_args(1..),
    )
    .arg(
      Arg::new("patterns-cache-file")
        .short('c')
        .long("patterns-cache-file")
        .help("Patterns cache file to use")
        .num_args(1),
    )
    .arg(
      Arg::new("model")
        .short('m')
        .long("model")
        .help("Neural network model file to use for the zero solver")
        .num_args(1),
    )
    .arg(
      Arg::new("model-config")
        .long("model-config")
        .help("Path to a JSON file with the model architecture configuration")
        .num_args(1),
    )
    .arg(
      Arg::new("device")
        .long("device")
        .help(DEVICE_HELP)
        .num_args(1)
        .value_parser(parse_device)
        .default_value("auto"),
    )
    .arg(
      Arg::new("half")
        .long("half")
        .help(
          "Evaluate the network in half precision. Convolutions in single precision cannot use the matrix units \
           of many GPUs, so this is often many times faster",
        )
        .action(clap::ArgAction::SetTrue),
    )
    .get_matches();

  let duration = |name: &str| -> Duration { (*matches.get_one::<humantime::Duration>(name).unwrap()).into() };
  // Clap has already checked the values.
  let string = |name: &str| matches.get_one::<String>(name).unwrap().as_str();
  let settings = Settings {
    size: FieldSize {
      width: matches.get_one("width").copied().unwrap(),
      height: matches.get_one("height").copied().unwrap(),
    },
    total: duration("total-time"),
    increment: duration("increment"),
    control: offer::parse_time_control(string("time-control")).unwrap(),
    opening: offer::parse_opening(string("opening")).unwrap(),
    sgf: matches.get_one("sgf").cloned(),
    opponent: matches.get_one("opponent").cloned(),
    color: offer::parse_color(string("color")).unwrap(),
  };
  let offers = match matches.get_one::<PathBuf>("games") {
    Some(path) => offer::load(path, &settings).with_context(|| format!("can't read the games from {}", path.display())),
    None => settings.offer().map(|offer| vec![offer]),
  }
  .unwrap_or_else(|error| clap::Error::raw(clap::error::ErrorKind::ValueValidation, format!("{:#}\n", error)).exit());

  Config {
    url: matches.get_one::<String>("url").cloned().unwrap(),
    token: matches.get_one::<String>("token").cloned().unwrap(),
    offers,
    time_divisor: matches.get_one("time-divisor").copied().unwrap(),
    time_gap: duration("time-gap"),
    max_move_time: matches
      .get_one::<humantime::Duration>("max-move-time")
      .map(|&duration| duration.into()),
    ponder_time: matches.get_flag("ponder").then(|| duration("max-ponder-time")),
    reconnect_attempts: matches.get_one("reconnect-attempts").copied().unwrap(),
    continuous: matches.get_flag("continuous"),
    ai: parse_config(&matches),
    patterns: matches
      .get_many("patterns-file")
      .map_or_else(Vec::new, |patterns| patterns.cloned().collect()),
    patterns_cache: matches.get_one("patterns-cache-file").cloned(),
    model: matches.get_one("model").cloned(),
    model_config: matches
      .get_one::<String>("model-config")
      .map_or_else(ModelConfig::default, |path| {
        ModelConfig::from_file(path).expect("Failed to load the model config file.")
      }),
    device: matches.get_one::<Device>("device").cloned().unwrap(),
    half: matches.get_flag("half"),
  }
}
