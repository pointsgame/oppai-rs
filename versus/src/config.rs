#[cfg(feature = "term-render")]
use clap::ArgAction;
use clap::{Arg, Command};
use std::time::Duration;

pub struct Config {
  pub width: u32,
  pub height: u32,
  pub ai1: String,
  pub ai2: String,
  pub ai1_args: Vec<String>,
  pub ai2_args: Vec<String>,
  pub time: Duration,
  pub sgf: Option<String>,
  #[cfg(feature = "term-render")]
  pub ascii: bool,
}

pub fn cli_parse() -> Config {
  let command = Command::new(clap::crate_name!())
    .version(clap::crate_version!())
    .author(clap::crate_authors!("\n"))
    .about(clap::crate_description!())
    .arg(
      Arg::new("width")
        .long("width")
        .help("Field width")
        .num_args(1)
        .value_parser(clap::value_parser!(u32))
        .default_value("10"),
    )
    .arg(
      Arg::new("height")
        .long("height")
        .help("Field height")
        .num_args(1)
        .value_parser(clap::value_parser!(u32))
        .default_value("10"),
    )
    .arg(
      Arg::new("ai1")
        .long("ai1")
        .help("First AI to test")
        .num_args(1)
        .required(true),
    )
    .arg(
      Arg::new("ai2")
        .long("ai2")
        .help("Second AI to test")
        .num_args(1)
        .required(true),
    )
    .arg(
      Arg::new("ai1-args")
        .long("ai1-args")
        .help("Args for the first AI, separated by ','")
        .num_args(1..)
        .value_delimiter(','),
    )
    .arg(
      Arg::new("ai2-args")
        .long("ai2-args")
        .help("Args for the second AI, separated by ','")
        .num_args(1..)
        .value_delimiter(','),
    )
    .arg(
      Arg::new("time")
        .long("time")
        .help("Time for each move")
        .num_args(1)
        .value_parser(clap::value_parser!(humantime::Duration))
        .default_value("1s"),
    )
    .arg(
      Arg::new("sgf")
        .long("sgf")
        .help("File to append the played games to, one SGF per line")
        .num_args(1),
    );
  #[cfg(feature = "term-render")]
  let command = command.arg(
    Arg::new("ascii")
      .long("ascii")
      .help("Use ascii graphic for displaying the current field")
      .action(ArgAction::SetTrue),
  );
  let matches = command.get_matches();

  Config {
    width: *matches.get_one::<u32>("width").expect("`width` has a default"),
    height: *matches.get_one::<u32>("height").expect("`height` has a default"),
    ai1: matches.get_one::<String>("ai1").expect("`ai1` is required").to_owned(),
    ai2: matches.get_one::<String>("ai2").expect("`ai2` is required").to_owned(),
    ai1_args: matches
      .get_many::<String>("ai1-args")
      .map(|args| args.cloned().collect())
      .unwrap_or_default(),
    ai2_args: matches
      .get_many::<String>("ai2-args")
      .map(|args| args.cloned().collect())
      .unwrap_or_default(),
    time: matches
      .get_one::<humantime::Duration>("time")
      .copied()
      .expect("`time` has a default")
      .into(),
    sgf: matches.get_one::<String>("sgf").cloned(),
    #[cfg(feature = "term-render")]
    ascii: matches.get_flag("ascii"),
  }
}
