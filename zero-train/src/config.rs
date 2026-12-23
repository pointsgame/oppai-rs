use burn::tensor::Device;
use clap::{Arg, Command, crate_authors, crate_description, crate_name, crate_version, value_parser};
use oppai_initial::opening::SHORTEST_OPENING_MOVES;
use oppai_zero::pit::MoveLimit;
use oppai_zero_burn::{
  device::{DEVICE_HELP, parse_device},
  model::ModelConfig,
  optimizer::{Lookahead, OptimizerConfig, OptimizerKind},
};
use std::{path::PathBuf, time::Duration};

pub struct InitParams {
  pub model: PathBuf,
  pub model_config: ModelConfig,
  pub optimizer: PathBuf,
  pub optimizer_config: OptimizerConfig,
}

pub struct PlayParams {
  pub width: Vec<u32>,
  pub height: Vec<u32>,
  pub max_size_diff: u32,
  pub komi_x_2: Vec<i32>,
  pub model: Option<PathBuf>,
  pub model_config: ModelConfig,
  pub games: PathBuf,
  pub count: usize,
  pub parallel_games: usize,
  pub threads: usize,
  pub batch_games: usize,
  pub pass_overhead: f64,
  pub in_flight_passes: usize,
  pub readouts: usize,
  /// How much worse than an even game both players count a draw, see
  /// `Params::draw_contempt`.
  pub draw_contempt: f64,
  /// Games to take the starting positions from instead of playing openings:
  /// each decided one is played out anew from its first position the eventual
  /// winner's search valued at [`Self::start_value`] or more.
  pub start_games: Option<PathBuf>,
  pub start_value: f64,
  /// Whether [`Self::start_games`] plays drawn games out too, from their first
  /// level position past the opening.
  pub start_draws: bool,
}

pub struct TrainParams {
  pub width: u32,
  pub height: u32,
  pub model: PathBuf,
  pub model_config: ModelConfig,
  pub optimizer: PathBuf,
  pub model_new: PathBuf,
  pub optimizer_new: PathBuf,
  pub model_swa: Option<PathBuf>,
  pub model_swa_new: Option<PathBuf>,
  pub swa_scale: f64,
  pub swa_period: Option<usize>,
  pub games: Vec<PathBuf>,
  pub learning_rate_start: f64,
  pub learning_rate_end: f64,
  pub optimizer_config: OptimizerConfig,
  pub gradient_clipping: Option<f32>,
  pub mixed_precision: bool,
  pub gradient_checkpointing: bool,
  pub batch_size: usize,
  pub skip: usize,
  pub train_examples: Option<usize>,
  pub ignore_surprise: bool,
  pub validation_fraction: f64,
}

pub struct PitParams {
  pub width: Vec<u32>,
  pub height: Vec<u32>,
  pub max_size_diff: u32,
  pub model: PathBuf,
  pub model_config: ModelConfig,
  pub model_new: PathBuf,
  pub model_config_new: ModelConfig,
  pub komi_x_2: Vec<i32>,
  pub games: Option<PathBuf>,
  pub count: u64,
  pub win_rate_threshold: f64,
  pub parallel_games: usize,
  pub threads: usize,
  pub pass_overhead: f64,
  pub in_flight_passes: usize,
  pub early_stop_margin: f64,
  pub early_stop_error: f64,
  pub move_limit: MoveLimit,
}

pub struct BenchParams {
  pub model: Option<PathBuf>,
  pub model_config: ModelConfig,
  pub width: u32,
  pub height: u32,
  pub batch_sizes: Vec<usize>,
  pub seconds: f64,
  pub in_flight_passes: usize,
}

pub struct CountParams {
  pub games: Vec<PathBuf>,
}

pub struct RecalcParams {
  pub model: PathBuf,
  pub model_config: ModelConfig,
  pub games: Vec<PathBuf>,
  pub games_new: PathBuf,
  pub parallel_games: usize,
  pub threads: usize,
  pub pass_overhead: f64,
  pub in_flight_passes: usize,
}

pub enum Action {
  Init(InitParams),
  Play(PlayParams),
  Train(TrainParams),
  Pit(PitParams),
  Count(CountParams),
  Recalc(RecalcParams),
  Bench(BenchParams),
  Devices,
}

pub struct Config {
  pub device: Device,
  pub seed: Option<u64>,
  pub half: bool,
}

fn width_arg() -> Arg {
  Arg::new("width")
    .long("width")
    .help("Field width")
    .num_args(1)
    .value_parser(value_parser!(u32))
    .default_value("16")
}

fn height_arg() -> Arg {
  Arg::new("height")
    .long("height")
    .help("Field height")
    .num_args(1)
    .value_parser(value_parser!(u32))
    .default_value("16")
}

fn model_arg() -> Arg {
  Arg::new("model")
    .long("model")
    .short('m')
    .help("Model path")
    .num_args(1)
    .value_parser(value_parser!(PathBuf))
    .required(true)
}

fn optimizer_arg() -> Arg {
  Arg::new("optimizer")
    .long("optimizer")
    .short('o')
    .help("Optimizer state path")
    .num_args(1)
    .value_parser(value_parser!(PathBuf))
    .required(true)
}

fn model_config_arg() -> Arg {
  Arg::new("model-config")
    .long("model-config")
    .help("Path to a JSON file with the model architecture configuration")
    .num_args(1)
    .value_parser(value_parser!(PathBuf))
}

fn model_config_new_arg() -> Arg {
  Arg::new("model-config-new")
    .long("model-config-new")
    .help("Path to a JSON file with the new model architecture configuration")
    .num_args(1)
    .value_parser(value_parser!(PathBuf))
}

fn parse_model_config(matches: &clap::ArgMatches, name: &str) -> ModelConfig {
  matches
    .get_one::<PathBuf>(name)
    .map_or_else(ModelConfig::default, |path| {
      ModelConfig::from_file(path).expect("failed to load the model config file")
    })
}

fn model_new_arg() -> Arg {
  Arg::new("model-new")
    .long("model-new")
    .short('n')
    .help("Trained model path")
    .num_args(1)
    .value_parser(value_parser!(PathBuf))
    .required(true)
}

fn optimizer_new_arg() -> Arg {
  Arg::new("optimizer-new")
    .long("optimizer-new")
    .short('p')
    .help("New optimizer state path")
    .num_args(1)
    .value_parser(value_parser!(PathBuf))
    .required(true)
}

fn parallel_games_arg(help: &'static str, default: &'static str) -> Arg {
  Arg::new("parallel-games")
    .long("parallel-games")
    .help(help)
    .num_args(1)
    .value_parser(value_parser!(usize))
    .default_value(default)
}

fn max_size_diff_arg() -> Arg {
  Arg::new("max-size-diff")
    .long("max-size-diff")
    .help(
      "Maximum difference between the field width and height. Sizes are drawn from the width and height lists \
       only among the pairs that differ by no more than this",
    )
    .num_args(1)
    .value_parser(value_parser!(u32))
    .default_value("10")
}

fn komi_x2_arg(help: &'static str) -> Arg {
  Arg::new("komi-x2")
    .long("komi-x2")
    .help(help)
    .num_args(1..)
    .value_parser(value_parser!(i32))
    .default_value("0")
    .allow_hyphen_values(true)
}

fn threads_arg() -> Arg {
  Arg::new("threads")
    .long("threads")
    .help(
      "How many OS threads play games; the concurrent games are split between them. Defaults to one per \
       physical core, since the games are CPU bound between forward passes and hyperthreads would only contend \
       for the same execution units",
    )
    .num_args(1)
    .value_parser(value_parser!(usize))
}

fn batch_games_arg() -> Arg {
  Arg::new("batch-games")
    .long("batch-games")
    .help(
      "How many games' positions are enough to dispatch a forward pass, leaving the rest to keep selecting \
       meanwhile. Capped at the games actually in flight, so a value at or above the concurrent games waits for \
       all of them and overlaps nothing",
    )
    .num_args(1)
    .value_parser(value_parser!(usize))
    .default_value("64")
}

fn pass_overhead_arg() -> Arg {
  Arg::new("pass-overhead")
    .long("pass-overhead")
    .help(
      "The fixed cost of a forward pass, in the board cells evaluating which takes as long. Positions of \
       different board sizes queued together are split into several passes when the padding that saves outweighs \
       this, and inf never splits. A pass measures a few thousand cells on the device alone, but costs more than \
       that in self-play, so the default errs high: it only splits boards of very different sizes",
    )
    .num_args(1)
    .value_parser(value_parser!(f64))
    .default_value("10000")
}

fn in_flight_passes_arg() -> Arg {
  Arg::new("in-flight-passes")
    .long("in-flight-passes")
    .help(
      "How many forward passes may be under way at once. The device idles while a finished pass is read back and \
       the next batch is merged, which a second pass in flight covers; more than that hides little and only makes \
       the batches smaller, since a pass dispatched earlier is a pass fewer games make it into",
    )
    .num_args(1)
    .value_parser(value_parser!(usize))
    .default_value("2")
}

fn batch_size_arg() -> Arg {
  Arg::new("batch-size")
    .long("batch-size")
    .short('b')
    .help("Batch size")
    .num_args(1)
    .value_parser(value_parser!(usize))
    .default_value("512")
}

/// The arguments [`parse_optimizer_config`] reads, besides the batch size.
fn optimizer_config_args() -> [Arg; 4] {
  [
    Arg::new("optimizer-kind")
      .long("optimizer-kind")
      .help(
        "Update rule: sgd - with momentum; adamw - Adam with decoupled weight decay; muon - orthogonalized \
         momentum for the weights of the hidden layers, convolution filters taken as matrices of output channels \
         by input patches, and adamw for every other parameter. Changing it starts the optimizer state afresh",
      )
      .num_args(1)
      .value_parser(OptimizerKind::NAMES)
      .default_value("sgd"),
    Arg::new("weight-decay")
      .long("weight-decay")
      .short('w')
      .help(
        "Weight decay of the weights of the hidden layers, the input layer and the heads; the biases and offsets \
         get nearly none. With sgd it is an \
         L2 penalty, with adamw and muon the weights shrink by learning rate * weight decay every step; muon's \
         weight matrices, the hidden layers' weights, get ten times of it [default: 0.000000004 for sgd, 0.005 * sqrt(batch size / 256) for adamw and muon]",
      )
      .num_args(1)
      .value_parser(value_parser!(f64)),
    Arg::new("lookahead-steps")
      .long("lookahead-steps")
      .help("Steps of a lookahead cycle: after this many steps, the weights move back toward where the cycle began")
      .num_args(1)
      .value_parser(value_parser!(u64).range(1..))
      .default_value("6"),
    Arg::new("lookahead-alpha")
      .long("lookahead-alpha")
      .help(
        "How far toward where its steps took them the weights move at the end of a lookahead cycle. The steps \
         within a cycle are made this many times longer, so that a cycle covers the same distance. 1 disables \
         lookahead",
      )
      .num_args(1)
      .value_parser(value_parser!(f64))
      .default_value("0.5"),
  ]
}

/// The `--komi-x2` values. A game only samples the ones whose magnitude is
/// below the number of moves of its opening, so one of them has to be below
/// that of the shortest opening, which any game can be dealt.
fn parse_komi_x_2(matches: &clap::ArgMatches) -> Vec<i32> {
  let komi_x_2 = matches.get_many::<i32>("komi-x2").unwrap().copied().collect::<Vec<_>>();
  if !komi_x_2
    .iter()
    .any(|komi_x_2| (komi_x_2.unsigned_abs() as usize) < SHORTEST_OPENING_MOVES)
  {
    clap::Error::raw(
      clap::error::ErrorKind::ValueValidation,
      format!(
        "--komi-x2 needs a value of magnitude below {SHORTEST_OPENING_MOVES}: a game can open with only that \
         many moves, and it leaves out the values that are not below them\n"
      ),
    )
    .exit();
  }
  komi_x_2
}

fn parse_optimizer_config(matches: &clap::ArgMatches, batch_size: usize) -> OptimizerConfig {
  let kind = matches
    .get_one::<String>("optimizer-kind")
    .unwrap()
    .parse::<OptimizerKind>()
    .unwrap();
  let alpha = matches.get_one::<f64>("lookahead-alpha").copied().unwrap();
  if !(alpha > 0.0 && alpha <= 1.0) {
    clap::Error::raw(
      clap::error::ErrorKind::ValueValidation,
      "--lookahead-alpha has to be in (0, 1]\n",
    )
    .exit();
  }
  OptimizerConfig {
    kind,
    weight_decay: matches
      .get_one("weight-decay")
      .copied()
      .unwrap_or_else(|| kind.default_weight_decay(batch_size)),
    lookahead: (alpha < 1.0).then(|| Lookahead {
      steps: matches.get_one::<u64>("lookahead-steps").copied().unwrap() as usize,
      alpha,
    }),
    batch_size,
  }
}

pub fn cli_parse() -> (Config, Action) {
  let init = Command::new("init")
    .about("Initialize the neural network")
    .arg(model_arg())
    .arg(model_config_arg())
    .arg(optimizer_arg())
    .args(optimizer_config_args())
    .arg(batch_size_arg());
  let play = Command::new("play")
    .about("Self-play --count games")
    .arg(width_arg().num_args(1..))
    .arg(height_arg().num_args(1..))
    .arg(max_size_diff_arg())
    .arg(komi_x2_arg(
      "Komi multiplied by 2 (to allow half-integer komi values); every game samples one of these values, \
       leaving out those whose magnitude is not below the number of moves of its opening",
    ))
    .arg(model_arg().required(false))
    .arg(model_config_arg())
    .arg(
      Arg::new("games")
        .long("games")
        .short('g')
        .help("Path where to save the played games")
        .num_args(1)
        .value_parser(value_parser!(PathBuf))
        .required(true),
    )
    .arg(
      Arg::new("count")
        .long("count")
        .short('c')
        .help("Number of games to play")
        .num_args(1)
        .value_parser(value_parser!(usize))
        .default_value("1"),
    )
    .arg(parallel_games_arg(
      "How many games to play concurrently, merging their positions into shared forward passes. Each game \
       submits only --readouts positions at a time, so this, not the readouts, is what fills them",
      "192",
    ))
    .arg(threads_arg())
    .arg(batch_games_arg())
    .arg(pass_overhead_arg())
    .arg(in_flight_passes_arg())
    .arg(
      Arg::new("readouts")
        .long("readouts")
        .help(
          "How many paths a game's search selects at once, all but the first steered away from the others by \
           virtual losses - guesses that make the search weaker than its playout count promises. Larger values \
           fill the forward passes with fewer concurrent games",
        )
        .num_args(1)
        .value_parser(value_parser!(usize))
        .default_value("1"),
    )
    .arg(
      Arg::new("draw-contempt")
        .long("draw-contempt")
        .help(
          "How much worse than an even game both players' searches count a draw: the probability of one times \
           this is taken off a move's utility. Above 0 both sides take risks to avoid draws, giving up to this \
           much win/loss value per unit of draw probability; 0 leaves a draw worth an even game",
        )
        .num_args(1)
        .value_parser(value_parser!(f64))
        .allow_negative_numbers(true)
        .default_value("0"),
    )
    .arg(
      Arg::new("start-games")
        .long("start-games")
        .help(
          "Play out decided positions of these games instead of new games: each decided game is played out \
           anew, once, from its first position the eventual winner's recorded search valued at --start-value \
           or more. --count caps how many; sizes and komis come from the games",
        )
        .num_args(1)
        .value_parser(value_parser!(PathBuf)),
    )
    .arg(
      Arg::new("start-value")
        .long("start-value")
        .help("The eventual winner's search value a position of --start-games starts from")
        .num_args(1)
        .value_parser(value_parser!(f64))
        .default_value("0.9"),
    )
    .arg(
      Arg::new("start-draws")
        .long("start-draws")
        .help(
          "Play drawn games of --start-games out too, from their first position with the board level that is \
           far enough into the game for the search to take a draw for settled",
        )
        .action(clap::ArgAction::SetTrue),
    );
  let train = Command::new("train")
    .about("Train the neural network")
    .arg(width_arg())
    .arg(height_arg())
    .arg(model_arg())
    .arg(model_config_arg())
    .arg(optimizer_arg())
    .arg(model_new_arg())
    .arg(optimizer_new_arg())
    .arg(
      Arg::new("model-swa")
        .long("model-swa")
        .help("Path to the SWA (averaged) model weights to continue from; when omitted the average starts from the loaded model")
        .num_args(1)
        .value_parser(value_parser!(PathBuf)),
    )
    .arg(
      Arg::new("model-swa-new")
        .long("model-swa-new")
        .help("Path where to save the updated SWA model weights; the average is maintained only when this is set. Export this model for self-play and pitting")
        .num_args(1)
        .value_parser(value_parser!(PathBuf)),
    )
    .arg(
      Arg::new("swa-scale")
        .long("swa-scale")
        .help("Number of snapshots averaged in expectation by the SWA exponential moving average")
        .num_args(1)
        .value_parser(value_parser!(f64))
        .default_value("8"),
    )
    .arg(
      Arg::new("swa-period")
        .long("swa-period")
        .help(
          "How many optimizer steps between SWA snapshots (default: half of this training's batch count). The \
           steps are counted over the whole run, so the steps after a training's last snapshot count towards the \
           next one, and each snapshot waits for the lookahead cycle to end",
        )
        .num_args(1)
        .value_parser(value_parser!(usize)),
    )
    .arg(
      Arg::new("games")
        .long("games")
        .short('g')
        .help("Paths to the played games")
        .num_args(1..)
        .value_parser(value_parser!(PathBuf))
        .required(true),
    )
    .arg(
      Arg::new("learning-rate-start")
        .long("learning-rate-start")
        .short('l')
        .help("Learning rate at the first batch, kept low to warm up momentum [default: a tenth of the last one]")
        .num_args(1)
        .value_parser(value_parser!(f64)),
    )
    .arg(
      Arg::new("learning-rate-end")
        .long("learning-rate-end")
        .short('e')
        .help(
          "Learning rate at the last batch [default: 0.09 * batch size / 256 for sgd, whose learning rate is that of a \
           loss averaged over the batch and has to grow linearly with the batch size; 0.0012 * sqrt(batch size / 256) for adamw \
           and 0.0007 * sqrt(batch size / 256) for muon, whose steps do not depend on the scale of the gradient]",
        )
        .num_args(1)
        .value_parser(value_parser!(f64)),
    )
    .args(optimizer_config_args())
    .arg(
      Arg::new("gradient-clipping")
        .long("gradient-clipping")
        .short('c')
        .help(
          "Clip the L2 norm of the whole gradient - every parameter's gradient taken as one vector - to this value. \
           The loss is a mean over the batch, so a bound stated for a loss summed over the batch has to be divided \
           by the batch size",
        )
        .num_args(1)
        .value_parser(value_parser!(f32)),
    )
    .arg(
      Arg::new("mixed-precision")
        .long("mixed-precision")
        .help(
          "Compute the convolutions in brain floating point while keeping the \
           weights, the optimizer and everything else in single precision. They cannot use the matrix units of many \
           GPUs in single precision, so this makes training many times faster",
        )
        .action(clap::ArgAction::SetTrue),
    )
    .arg(
      Arg::new("gradient-checkpointing")
        .long("gradient-checkpointing")
        .help(
          "Recompute the outputs of the cheap operations during the backward pass instead of keeping them from the \
           forward one. Training memory is mostly what the forward pass keeps, and this cuts it by about a quarter",
        )
        .action(clap::ArgAction::SetTrue),
    )
    .arg(batch_size_arg())
    .arg(
      Arg::new("train-examples")
        .long("train-examples")
        .help(
          "Train on only this many of the examples, drawn at random, instead of one pass over all of them. Lets \
           the window of games trained on grow without the training growing with it [default: all of them]",
        )
        .num_args(1)
        .value_parser(value_parser!(usize)),
    )
    .arg(
      Arg::new("skip")
        .long("skip")
        .short('s')
        .help("Skip the first N batches")
        .num_args(1)
        .value_parser(value_parser!(usize))
        .default_value("0"),
    )
    .arg(
      Arg::new("ignore-surprise")
        .long("ignore-surprise")
        .help("Ignore policy surprise values when weighting training samples")
        .num_args(0)
        .action(clap::ArgAction::SetTrue),
    )
    .arg(
      Arg::new("validation-fraction")
        .long("validation-fraction")
        .help(
          "Fraction of the games held out of training to measure the loss on, before and after the training. \
           Which games are held out depends only on the games themselves, so a game stays held out in every \
           training run; 0 trains on all of them",
        )
        .num_args(1)
        .value_parser(value_parser!(f64))
        .default_value("0"),
    );
  let pit = Command::new("pit")
    .about("Pit one neural network against another")
    .arg(width_arg().num_args(1..))
    .arg(height_arg().num_args(1..))
    .arg(max_size_diff_arg())
    .arg(model_arg())
    .arg(model_config_arg())
    .arg(model_new_arg())
    .arg(model_config_new_arg())
    .arg(komi_x2_arg(
      "Komi multiplied by 2 (to allow half-integer komi values); every pair of games samples one of these \
       values the way self-play does. It is stated from the side of the player moving after the opening, and \
       the models swap sides within a pair, so each of them plays the pair once with the komi and once with \
       its negation",
    ))
    .arg(
      Arg::new("games")
        .long("games")
        .short('g')
        .help("Path where to save the played games")
        .num_args(1)
        .value_parser(value_parser!(PathBuf)),
    )
    .arg(
      Arg::new("count")
        .long("count")
        .short('c')
        .help("Number of games to play per side (total games will be twice this)")
        .num_args(1)
        .value_parser(value_parser!(u64))
        .default_value("50"),
    )
    .arg(
      Arg::new("win-rate-threshold")
        .long("win-rate-threshold")
        .short('t')
        .help("Win rate threshold to accept the new model")
        .num_args(1)
        .value_parser(value_parser!(f64))
        .default_value("0.55"),
    )
    .arg(parallel_games_arg(
      "How many games to play concurrently, merging their positions into shared forward passes. A game pair, \
       played from the same opening with the colours swapped, counts as two. A few already fill the passes a device runs efficiently, and more only make the games finish in \
       waves, which holds back --early-stop-margin",
      "8",
    ))
    .arg(threads_arg())
    .arg(pass_overhead_arg())
    .arg(in_flight_passes_arg())
    .arg(
      Arg::new("early-stop-margin")
        .long("early-stop-margin")
        .help(
          "Stop as soon as a sequential test tells a new model winning this much more than the win rate threshold \
           from one winning this much less, deciding for the closer of the two; 0 plays every game unless the \
           outcome is already settled. Results within the margin of the threshold usually run to the last game",
        )
        .num_args(1)
        .value_parser(value_parser!(f64))
        .default_value("0.05"),
    )
    .arg(
      Arg::new("early-stop-error")
        .long("early-stop-error")
        .help(
          "How often the sequential test may accept a new model winning --early-stop-margin less than the \
           threshold, and reject one winning that much more",
        )
        .num_args(1)
        .value_parser(value_parser!(f64))
        .default_value("0.05"),
    )
    .arg(
      Arg::new("iterations")
        .long("iterations")
        .short('i')
        .help("Search iterations each model runs per move")
        .num_args(1)
        .value_parser(value_parser!(u32).range(1..))
        .default_value("32"),
    )
    .arg(
      Arg::new("time")
        .long("time")
        .help(
          "Seconds each model searches per move, instead of a fixed number of --iterations. The concurrent games \
           share the device, so the iterations this buys depend on --parallel-games",
        )
        .num_args(1)
        .value_parser(value_parser!(f64))
        .conflicts_with("iterations"),
    );
  let devices = Command::new("devices").about("List the compute devices that can be passed to --device");
  let count = Command::new("count").about("Count games and trainable examples").arg(
    Arg::new("games")
      .long("games")
      .short('g')
      .help("Paths to the played games")
      .num_args(1..)
      .value_parser(value_parser!(PathBuf))
      .required(true),
  );
  let recalc = Command::new("recalc-surprise")
    .about("Recalculate policy surprise and raw network value for games using a model")
    .arg(model_arg())
    .arg(model_config_arg())
    .arg(
      Arg::new("games")
        .long("games")
        .short('g')
        .help("Paths to the played games")
        .num_args(1..)
        .value_parser(value_parser!(PathBuf))
        .required(true),
    )
    .arg(
      Arg::new("games-new")
        .long("games-new")
        .short('n')
        .help("Path where to save the games with recalculated surprise")
        .num_args(1)
        .value_parser(value_parser!(PathBuf))
        .required(true),
    )
    .arg(parallel_games_arg(
      "How many games to recalculate concurrently, merging their positions into shared forward passes",
      "32",
    ))
    .arg(threads_arg().help(
      "How many OS threads recalculate games; the concurrent games are split between them. Defaults to one per \
       physical core, since rebuilding and expanding the positions is CPU work that a single thread would \
       leave the device waiting on",
    ))
    .arg(pass_overhead_arg())
    .arg(in_flight_passes_arg());

  let bench = Command::new("bench")
    .about("Measure forward passes per second on the device, without any search")
    .arg(model_arg().required(false))
    .arg(model_config_arg())
    .arg(width_arg())
    .arg(height_arg())
    .arg(
      Arg::new("batch-sizes")
        .long("batch-sizes")
        .help("Positions per forward pass to measure, space separated")
        .num_args(1..)
        .value_parser(value_parser!(usize))
        .default_values(["32", "64", "128", "256", "512"]),
    )
    .arg(
      Arg::new("seconds")
        .long("seconds")
        .help("How long to measure each batch size, after a warm-up of the same length")
        .num_args(1)
        .value_parser(value_parser!(f64))
        .default_value("10"),
    )
    .arg(in_flight_passes_arg());

  let matches = Command::new(crate_name!())
    .version(crate_version!())
    .author(crate_authors!("\n"))
    .about(crate_description!())
    .subcommand(init)
    .subcommand(play)
    .subcommand(train)
    .subcommand(pit)
    .subcommand(count)
    .subcommand(recalc)
    .subcommand(bench)
    .subcommand(devices)
    .subcommand_required(true)
    .arg(
      Arg::new("device")
        .long("device")
        .help(DEVICE_HELP)
        .num_args(1)
        .value_parser(parse_device)
        .default_value("auto"),
    )
    .arg(
      Arg::new("seed")
        .long("seed")
        .help("Random seed")
        .num_args(1)
        .value_parser(value_parser!(u64)),
    )
    .arg(
      Arg::new("half")
        .long("half")
        .help(
          "Evaluate the network in half precision when only evaluating it - in play, pit, recalc-surprise and \
           bench. Convolutions in single precision cannot use the matrix units of many GPUs, so this is often \
           many times faster; training always runs in single precision",
        )
        .action(clap::ArgAction::SetTrue),
    )
    .get_matches();

  let device = matches.get_one::<Device>("device").cloned().unwrap();
  let seed = matches.get_one("seed").copied();

  let half = matches.get_flag("half");

  let config = Config { device, seed, half };

  let action = match matches.subcommand() {
    Some(("init", matches)) => {
      let model = matches.get_one("model").cloned().unwrap();
      let model_config = parse_model_config(matches, "model-config");
      let optimizer = matches.get_one("optimizer").cloned().unwrap();
      let batch_size = matches.get_one("batch-size").copied().unwrap();
      let optimizer_config = parse_optimizer_config(matches, batch_size);
      Action::Init(InitParams {
        model,
        model_config,
        optimizer,
        optimizer_config,
      })
    }
    Some(("play", matches)) => {
      let width = matches.get_many("width").unwrap().copied().collect();
      let height = matches.get_many("height").unwrap().copied().collect();
      let max_size_diff = matches.get_one("max-size-diff").copied().unwrap();
      let komi_x_2 = parse_komi_x_2(matches);
      let model = matches.get_one("model").cloned();
      let model_config = parse_model_config(matches, "model-config");
      let games = matches.get_one("games").cloned().unwrap();
      let count = matches.get_one("count").copied().unwrap();
      let parallel_games = matches.get_one("parallel-games").copied().unwrap();
      let threads = matches
        .get_one("threads")
        .copied()
        .unwrap_or_else(num_cpus::get_physical);
      let batch_games = matches.get_one("batch-games").copied().unwrap();
      let pass_overhead = matches.get_one("pass-overhead").copied().unwrap();
      let in_flight_passes = matches.get_one("in-flight-passes").copied().unwrap();
      let readouts = matches.get_one("readouts").copied().unwrap();
      let draw_contempt = matches.get_one("draw-contempt").copied().unwrap();
      let start_games = matches.get_one("start-games").cloned();
      let start_value = matches.get_one("start-value").copied().unwrap();
      let start_draws = matches.get_flag("start-draws");
      Action::Play(PlayParams {
        width,
        height,
        max_size_diff,
        komi_x_2,
        model,
        model_config,
        games,
        count,
        parallel_games,
        threads,
        batch_games,
        pass_overhead,
        in_flight_passes,
        readouts,
        draw_contempt,
        start_games,
        start_value,
        start_draws,
      })
    }
    Some(("train", matches)) => {
      let width = matches.get_one("width").copied().unwrap();
      let height = matches.get_one("height").copied().unwrap();
      let model = matches.get_one("model").cloned().unwrap();
      let model_config = parse_model_config(matches, "model-config");
      let optimizer = matches.get_one("optimizer").cloned().unwrap();
      let model_new = matches.get_one("model-new").cloned().unwrap();
      let optimizer_new = matches.get_one("optimizer-new").cloned().unwrap();
      let model_swa = matches.get_one("model-swa").cloned();
      let model_swa_new = matches.get_one("model-swa-new").cloned();
      let swa_scale = matches.get_one("swa-scale").copied().unwrap();
      let swa_period = matches.get_one("swa-period").copied();
      let games = matches.get_many("games").unwrap().cloned().collect();
      let gradient_clipping = matches.get_one::<f32>("gradient-clipping").copied();
      let mixed_precision = matches.get_flag("mixed-precision");
      let gradient_checkpointing = matches.get_flag("gradient-checkpointing");
      let batch_size = matches.get_one("batch-size").cloned().unwrap();
      let optimizer_config = parse_optimizer_config(matches, batch_size);
      let kind = optimizer_config.kind;
      let learning_rate_end = matches
        .get_one("learning-rate-end")
        .copied()
        .unwrap_or_else(|| kind.default_learning_rate(batch_size));
      let learning_rate_start = matches
        .get_one("learning-rate-start")
        .copied()
        .unwrap_or(learning_rate_end / 10.0);
      let skip = matches.get_one("skip").copied().unwrap();
      let train_examples = matches.get_one("train-examples").copied();
      let ignore_surprise = matches.get_flag("ignore-surprise");
      let validation_fraction = matches.get_one("validation-fraction").copied().unwrap();
      Action::Train(TrainParams {
        width,
        height,
        model,
        model_config,
        optimizer,
        model_new,
        optimizer_new,
        model_swa,
        model_swa_new,
        swa_scale,
        swa_period,
        games,
        learning_rate_start,
        learning_rate_end,
        optimizer_config,
        gradient_clipping,
        mixed_precision,
        gradient_checkpointing,
        batch_size,
        skip,
        train_examples,
        ignore_surprise,
        validation_fraction,
      })
    }
    Some(("pit", matches)) => {
      let width = matches.get_many("width").unwrap().copied().collect();
      let height = matches.get_many("height").unwrap().copied().collect();
      let max_size_diff = matches.get_one("max-size-diff").copied().unwrap();
      let model = matches.get_one("model").cloned().unwrap();
      let model_config = parse_model_config(matches, "model-config");
      let model_new = matches.get_one("model-new").cloned().unwrap();
      let model_config_new = parse_model_config(matches, "model-config-new");
      let komi_x_2 = parse_komi_x_2(matches);
      let games = matches.get_one("games").cloned();
      let count = matches.get_one("count").copied().unwrap();
      let win_rate_threshold = matches.get_one("win-rate-threshold").copied().unwrap();
      let parallel_games = matches.get_one("parallel-games").copied().unwrap();
      let threads = matches
        .get_one("threads")
        .copied()
        .unwrap_or_else(num_cpus::get_physical);
      let pass_overhead = matches.get_one("pass-overhead").copied().unwrap();
      let in_flight_passes = matches.get_one("in-flight-passes").copied().unwrap();
      let early_stop_margin = matches.get_one("early-stop-margin").copied().unwrap();
      let early_stop_error = matches.get_one("early-stop-error").copied().unwrap();
      let move_limit = match matches.get_one::<f64>("time").copied() {
        Some(time) => MoveLimit::Time(Duration::try_from_secs_f64(time).unwrap_or_else(|e| {
          clap::Error::raw(clap::error::ErrorKind::InvalidValue, format!("invalid --time: {e}\n")).exit()
        })),
        None => MoveLimit::Iterations(matches.get_one("iterations").copied().unwrap()),
      };
      Action::Pit(PitParams {
        width,
        height,
        max_size_diff,
        model,
        model_config,
        model_new,
        model_config_new,
        komi_x_2,
        games,
        count,
        win_rate_threshold,
        parallel_games,
        threads,
        pass_overhead,
        in_flight_passes,
        early_stop_margin,
        early_stop_error,
        move_limit,
      })
    }
    Some(("count", matches)) => {
      let games = matches.get_many("games").unwrap().cloned().collect();
      Action::Count(CountParams { games })
    }
    Some(("recalc-surprise", matches)) => {
      let model = matches.get_one("model").cloned().unwrap();
      let model_config = parse_model_config(matches, "model-config");
      let games = matches.get_many("games").unwrap().cloned().collect();
      let games_new = matches.get_one("games-new").cloned().unwrap();
      let parallel_games = matches.get_one("parallel-games").copied().unwrap();
      let threads = matches
        .get_one("threads")
        .copied()
        .unwrap_or_else(num_cpus::get_physical);
      let in_flight_passes = matches.get_one("in-flight-passes").copied().unwrap();
      let pass_overhead = matches.get_one("pass-overhead").copied().unwrap();
      Action::Recalc(RecalcParams {
        model,
        model_config,
        games,
        games_new,
        parallel_games,
        threads,
        pass_overhead,
        in_flight_passes,
      })
    }
    Some(("bench", matches)) => Action::Bench(BenchParams {
      model: matches.get_one("model").cloned(),
      model_config: parse_model_config(matches, "model-config"),
      width: matches.get_one("width").copied().unwrap(),
      height: matches.get_one("height").copied().unwrap(),
      batch_sizes: matches.get_many("batch-sizes").unwrap().copied().collect(),
      seconds: matches.get_one("seconds").copied().unwrap(),
      in_flight_passes: matches.get_one("in-flight-passes").copied().unwrap(),
    }),
    Some(("devices", _)) => Action::Devices,
    _ => panic!("no subcommand"),
  };

  (config, action)
}
