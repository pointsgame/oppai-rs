//! Reports for watching a training run: statistics of the games played, the
//! losses of the training, the weights of the inputs of the networks and what
//! the networks predict. Every report takes the files it reads as arguments,
//! so it works with any layout of the run's files and any model config.

mod analyze;
mod bonus;
mod chains;
mod common;
mod dead;
mod finishout;
mod games;
mod holdout;
mod horizons;
mod losses;
mod net;
mod norms;
mod weights;

use anyhow::Result;
use clap::{Arg, ArgAction, ArgMatches, Command, crate_authors, crate_version, value_parser};
use oppai_zero_burn::device::DEVICE_HELP;
use std::path::PathBuf;

fn paths(matches: &ArgMatches, id: &str) -> Vec<PathBuf> {
  matches.get_many::<PathBuf>(id).into_iter().flatten().cloned().collect()
}

fn cli() -> Command {
  let files = |id: &'static str, help: &'static str| {
    Arg::new(id)
      .help(help)
      .num_args(1..)
      .required(true)
      .value_parser(value_parser!(PathBuf))
  };
  Command::new("oppai-zero-stats")
    .version(crate_version!())
    .author(crate_authors!("\n"))
    .about("Statistics of a training run: games, losses, input weights and network predictions")
    .subcommand_required(true)
    .subcommand(
      Command::new("games")
        .about("Outcomes and lengths of games, how fast decided games end and what drawn games spend their moves on")
        .arg(files("files", "Games files, compressed or not, one row each"))
        .arg(
          Arg::new("count")
            .long("count")
            .short('c')
            .help("Read at most this many games of each file")
            .value_parser(value_parser!(usize)),
        )
        .arg(
          Arg::new("by-size")
            .long("by-size")
            .help("Also split each file by board size")
            .action(ArgAction::SetTrue),
        ),
    )
    .subcommand(
      Command::new("finishout")
        .about("Compares two sets of games played out from the same positions (play --start-games), paired by position")
        .arg(
          Arg::new("original")
            .help("The games the starting positions were taken from")
            .required(true)
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
          Arg::new("a")
            .help("The games played out by the first variant")
            .required(true)
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
          Arg::new("b")
            .help("The games played out by the second variant")
            .required(true)
            .value_parser(value_parser!(PathBuf)),
        ),
    )
    .subcommand(
      Command::new("chains")
        .about("How live dots split into 8-connected chains over the course of games")
        .arg(files("files", "Games files, compressed or not, pooled together"))
        .arg(
          Arg::new("count")
            .long("count")
            .short('c')
            .help("Read at most this many games of each file")
            .value_parser(value_parser!(usize)),
        ),
    )
    .subcommand(
      Command::new("horizons")
        .about("How far ahead play stays connected to a position, by board size: for picking the horizons of targets")
        .arg(files("files", "Games files, compressed or not, pooled together"))
        .arg(
          Arg::new("count")
            .long("count")
            .short('c')
            .help("Read at most this many games of each file")
            .value_parser(value_parser!(usize)),
        )
        .arg(
          Arg::new("bucket")
            .long("bucket")
            .help("Width of the board size buckets, in the square root of the area")
            .default_value("4")
            .value_parser(value_parser!(u32).range(1..)),
        )
        .arg(
          Arg::new("recent")
            .long("recent")
            .help("Moves before a position that make its recent play")
            .default_value("4")
            .value_parser(value_parser!(u64).range(1..)),
        )
        .arg(
          Arg::new("radius")
            .long("radius")
            .help("Chebyshev distance from the recent play within which a move counts as near it")
            .default_value("2")
            .value_parser(value_parser!(u32)),
        ),
    )
    .subcommand(
      Command::new("losses")
        .about("Mean losses of every training run of a training log")
        .arg(
          Arg::new("log")
            .help("The log of the training")
            .required(true)
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(Arg::new("components").long("components").help(format!(
          "Comma-separated loss components, or `all` [default: {}]",
          losses::DEFAULT_COMPONENTS
        )))
        .arg(
          Arg::new("last")
            .long("last")
            .short('n')
            .help("Show only the last runs")
            .default_value("10")
            .value_parser(value_parser!(usize)),
        )
        .arg(
          Arg::new("gap")
            .long("gap")
            .help("Minutes without a line of the log after which a new run starts")
            .default_value("10")
            .value_parser(value_parser!(f64)),
        ),
    )
    .subcommand(
      Command::new("weights")
        .about("The size of the weights each input of the networks feeds; no GPU needed")
        .arg(files("models", "Model files"))
        .arg(
          Arg::new("channels")
            .long("channels")
            .help("Show every input plane, not only their groups")
            .action(ArgAction::SetTrue),
        ),
    )
    .subcommand(
      Command::new("norms")
        .about("The root mean square of every parameter tensor of the networks, side by side; no GPU needed")
        .arg(files("models", "Model files of one architecture"))
        .arg(
          Arg::new("filter")
            .long("filter")
            .short('f')
            .help("Only the tensors whose name contains this"),
        ),
    )
    .subcommand(
      Command::new("dead")
        .about("Dead and weak output channels of the networks' layers; no GPU needed")
        .arg(files("models", "Model files"))
        .arg(
          Arg::new("weak")
            .long("weak")
            .help("A channel at or below this fraction of the root mean square channel norm of its tensor is weak")
            .default_value("0.1")
            .value_parser(value_parser!(f64)),
        ),
    )
    .subcommand(
      Command::new("holdout")
        .about("Training losses of the networks on the positions of games they weren't trained on")
        .arg(files("models", "Model files, all of the config given"))
        .arg(
          Arg::new("config")
            .long("config")
            .help("Model config")
            .required(true)
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
          Arg::new("games")
            .long("games")
            .short('g')
            .help("Games file to take the positions from: games_N for model_N and model_swa_N, played after they were trained")
            .required(true)
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(Arg::new("device").long("device").short('d').help(DEVICE_HELP).default_value("auto"))
        .arg(
          Arg::new("count")
            .long("count")
            .short('c')
            .help("Read at most this many games")
            .value_parser(value_parser!(usize)),
        )
        .arg(
          Arg::new("positions")
            .long("positions")
            .short('p')
            .help("Stop reading games once they hold this many positions")
            .value_parser(value_parser!(usize)),
        )
        .arg(
          Arg::new("single")
            .long("single")
            .help(
              "Compute the convolutions in single precision rather than in brain floating point, as training with \
               mixed precision does; many times slower on GPUs whose matrix units take only half precision",
            )
            .action(ArgAction::SetTrue),
        )
        .arg(
          Arg::new("batch-size")
            .long("batch-size")
            .short('b')
            .help("Positions per forward pass")
            .default_value("32")
            .value_parser(value_parser!(u64).range(1..)),
        ),
    )
    .subcommand(
      Command::new("net")
        .about("Network predictions on the positions of recorded games: calibration, P(draw), reliance on inputs")
        .arg(files("models", "Model files, all of the config given"))
        .arg(
          Arg::new("config")
            .long("config")
            .help("Model config")
            .required(true)
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
          Arg::new("games")
            .long("games")
            .short('g')
            .help("Games file to take the positions from")
            .required(true)
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(Arg::new("device").long("device").short('d').help(DEVICE_HELP).default_value("auto"))
        .arg(
          Arg::new("count")
            .long("count")
            .short('c')
            .help("Games to read")
            .default_value("300")
            .value_parser(value_parser!(usize)),
        )
        .arg(
          Arg::new("from")
            .long("from")
            .help("First move of every game to take positions from")
            .default_value("10")
            .value_parser(value_parser!(usize)),
        )
        .arg(
          Arg::new("stride")
            .long("stride")
            .help("Take every this many positions; the final position is always taken")
            .default_value("2")
            .value_parser(value_parser!(usize)),
        )
        .arg(
          Arg::new("half")
            .long("half")
            .help("Evaluate in half precision, as self-play does")
            .action(ArgAction::SetTrue),
        )
        .arg(
          Arg::new("blank")
            .long("blank")
            .short('b')
            .help(format!(
              "Input group to blank, repeatable, with groups joined by `+` blanked together, e.g. `-b tactics -b tactics+komi`: {}",
              net::Blank::NAMES
            ))
            .action(ArgAction::Append),
        ),
    )
    .subcommand(
      Command::new("bonus")
        .about("Searches positions of recorded games with and without the length bonus and compares the moves self-play would choose")
        .arg(Arg::new("device").long("device").short('d').help(DEVICE_HELP).default_value("auto"))
        .arg(
          Arg::new("config")
            .long("config")
            .help("Model config")
            .required(true)
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
          Arg::new("model")
            .long("model")
            .short('m')
            .help("Model file")
            .required(true)
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
          Arg::new("games")
            .long("games")
            .short('g')
            .help("Games file to take the positions from")
            .required(true)
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
          Arg::new("count")
            .long("count")
            .short('c')
            .help("Read at most this many games")
            .default_value("1024")
            .value_parser(value_parser!(usize)),
        )
        .arg(
          Arg::new("positions")
            .long("positions")
            .short('p')
            .help("Positions of each kind")
            .default_value("150")
            .value_parser(value_parser!(usize)),
        )
        .arg(
          Arg::new("visits")
            .long("visits")
            .short('v')
            .help("Root visits of every search")
            .default_value("200")
            .value_parser(value_parser!(u32)),
        )
        .arg(
          Arg::new("readouts")
            .long("readouts")
            .help("Playouts per forward pass; self-play runs 1, but over many games at once")
            .default_value("8")
            .value_parser(value_parser!(usize)),
        )
        .arg(
          Arg::new("half")
            .long("half")
            .help("Evaluate in half precision, as self-play does")
            .action(ArgAction::SetTrue),
        )
        .arg(
          Arg::new("finish-factor")
            .long("finish-factor")
            .help("Finish weight of the length bonus instead of self-play's")
            .value_parser(value_parser!(f64)),
        )
        .arg(
          Arg::new("draw-factor")
            .long("draw-factor")
            .help("Draw weight of the length bonus instead of self-play's")
            .value_parser(value_parser!(f64)),
        )
        .arg(
          Arg::new("scale")
            .long("scale")
            .help("Length difference, in typical games, at which the bonus reaches half its weight, instead of self-play's")
            .value_parser(value_parser!(f64)),
        ),
    )
    .subcommand(
      Command::new("analyze")
        .about("What a network makes of one recorded game, position by position, optionally with search at some of them")
        .arg(Arg::new("device").long("device").short('d').help(DEVICE_HELP).default_value("auto"))
        .arg(
          Arg::new("config")
            .long("config")
            .help("Model config")
            .required(true)
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
          Arg::new("model")
            .long("model")
            .short('m')
            .help("Model file")
            .required(true)
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
          Arg::new("game")
            .long("game")
            .short('g')
            .help("SGF file of the game, its first game is analyzed")
            .required(true)
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
          Arg::new("from")
            .long("from")
            .help("First position to print")
            .default_value("0")
            .value_parser(value_parser!(usize)),
        )
        .arg(
          Arg::new("search-at")
            .long("search-at")
            .short('s')
            .help("Positions, by the number of moves before them, to run the search at")
            .num_args(1..)
            .value_parser(value_parser!(usize)),
        )
        .arg(
          Arg::new("visits")
            .long("visits")
            .short('v')
            .help("Search iterations at every position of --search-at")
            .default_value("1000")
            .value_parser(value_parser!(u32)),
        )
        .arg(
          Arg::new("half")
            .long("half")
            .help("Evaluate in half precision, as self-play does")
            .action(ArgAction::SetTrue),
        ),
    )
}

fn main() -> Result<()> {
  env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
  let matches = cli().get_matches();
  match matches.subcommand() {
    Some(("games", m)) => games::run(
      &paths(m, "files"),
      m.get_one::<usize>("count").copied(),
      m.get_flag("by-size"),
    ),
    Some(("finishout", m)) => finishout::run(
      m.get_one::<PathBuf>("original").unwrap(),
      m.get_one::<PathBuf>("a").unwrap(),
      m.get_one::<PathBuf>("b").unwrap(),
    ),
    Some(("chains", m)) => chains::run(&paths(m, "files"), m.get_one::<usize>("count").copied()),
    Some(("horizons", m)) => horizons::run(horizons::HorizonsParams {
      files: paths(m, "files"),
      count: m.get_one::<usize>("count").copied(),
      bucket: *m.get_one::<u32>("bucket").unwrap(),
      recent: *m.get_one::<u64>("recent").unwrap() as usize,
      radius: *m.get_one::<u32>("radius").unwrap(),
    }),
    Some(("losses", m)) => losses::run(
      m.get_one::<PathBuf>("log").unwrap(),
      m.get_one::<String>("components").map(String::as_str),
      *m.get_one::<usize>("last").unwrap(),
      *m.get_one::<f64>("gap").unwrap(),
    ),
    Some(("weights", m)) => weights::run(&paths(m, "models"), m.get_flag("channels")),
    Some(("norms", m)) => norms::run(&paths(m, "models"), m.get_one::<String>("filter").map(String::as_str)),
    Some(("dead", m)) => dead::run(&paths(m, "models"), *m.get_one::<f64>("weak").unwrap()),
    Some(("holdout", m)) => holdout::run(holdout::HoldoutParams {
      device: m.get_one::<String>("device").unwrap().clone(),
      config: m.get_one::<PathBuf>("config").unwrap().clone(),
      models: paths(m, "models"),
      games: m.get_one::<PathBuf>("games").unwrap().clone(),
      count: m.get_one::<usize>("count").copied(),
      positions: m.get_one::<usize>("positions").copied(),
      half: !m.get_flag("single"),
      batch_size: *m.get_one::<u64>("batch-size").unwrap() as usize,
    }),
    Some(("net", m)) => {
      let games_path = m.get_one::<PathBuf>("games").unwrap();
      let blanks = m
        .get_many::<String>("blank")
        .into_iter()
        .flatten()
        .map(|group| group.split('+').map(net::Blank::parse).collect::<Result<Vec<_>>>())
        .collect::<Result<Vec<_>>>()?;
      net::run(net::NetParams {
        device: m.get_one::<String>("device").unwrap().clone(),
        config: m.get_one::<PathBuf>("config").unwrap().clone(),
        models: paths(m, "models"),
        games: common::read_games(games_path, Some(*m.get_one::<usize>("count").unwrap()))?,
        games_label: common::label(games_path),
        from: *m.get_one::<usize>("from").unwrap(),
        stride: *m.get_one::<usize>("stride").unwrap(),
        blanks,
        half: m.get_flag("half"),
      })
    }
    Some(("bonus", m)) => bonus::run(bonus::BonusParams {
      device: m.get_one::<String>("device").unwrap().clone(),
      config: m.get_one::<PathBuf>("config").unwrap().clone(),
      model: m.get_one::<PathBuf>("model").unwrap().clone(),
      games: common::read_games(
        m.get_one::<PathBuf>("games").unwrap(),
        Some(*m.get_one::<usize>("count").unwrap()),
      )?,
      positions: *m.get_one::<usize>("positions").unwrap(),
      visits: *m.get_one::<u32>("visits").unwrap(),
      readouts: *m.get_one::<usize>("readouts").unwrap(),
      half: m.get_flag("half"),
      finish_bonus_factor: m.get_one::<f64>("finish-factor").copied(),
      draw_bonus_factor: m.get_one::<f64>("draw-factor").copied(),
      length_bonus_scale: m.get_one::<f64>("scale").copied(),
    }),
    Some(("analyze", m)) => analyze::run(analyze::AnalyzeParams {
      device: m.get_one::<String>("device").unwrap().clone(),
      config: m.get_one::<PathBuf>("config").unwrap().clone(),
      model: m.get_one::<PathBuf>("model").unwrap().clone(),
      game: m.get_one::<PathBuf>("game").unwrap().clone(),
      from: *m.get_one::<usize>("from").unwrap(),
      search_at: m
        .get_many::<usize>("search-at")
        .into_iter()
        .flatten()
        .copied()
        .collect(),
      visits: *m.get_one::<u32>("visits").unwrap(),
      half: m.get_flag("half"),
    }),
    _ => unreachable!(),
  }
}
