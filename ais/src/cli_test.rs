use crate::{
  cli::{args, enum_parser, groups, parse_config},
  oppai::{Config, Solver},
};
use clap::{Command, Error, builder::TypedValueParser};
use oppai_minimax::minimax::MinimaxType;
use oppai_uct::uct::{UcbType, UctKomiType};
use strum::VariantNames;

fn parse(arguments: &[&str]) -> Result<Config, Error> {
  Command::new("test")
    .no_binary_name(true)
    .groups(groups())
    .args(args())
    .try_get_matches_from(arguments)
    .map(|matches| parse_config(&matches))
}

#[test]
fn enum_args_ignore_case() {
  for solver in ["zero", "Zero", "ZERO"] {
    assert_eq!(parse(&["--solver", solver]).unwrap().solver, Solver::Zero);
  }
  assert_eq!(
    parse(&["--minimax-type", "mtdf"]).unwrap().minimax.minimax_type,
    MinimaxType::Mtdf
  );
  assert_eq!(
    parse(&["--ucb-type", "winrate"]).unwrap().uct.ucb_type,
    UcbType::Winrate
  );
  assert_eq!(
    parse(&["--komi-type", "static"]).unwrap().uct.komi_type,
    UctKomiType::Static
  );
}

#[test]
fn enum_args_list_variants() {
  let names = enum_parser::<Solver>()
    .possible_values()
    .unwrap()
    .map(|value| value.get_name().to_owned())
    .collect::<Vec<_>>();
  assert_eq!(names, Solver::VARIANTS);

  let error = parse(&["--solver", "unknown"]).unwrap_err().to_string();
  assert!(error.contains("WideMinimax"), "{error}");
}
