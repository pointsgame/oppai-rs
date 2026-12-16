mod config;

use anyhow::{Error, Result};
use burn::{
  module::Module,
  tensor::{Device, DeviceConfig, FloatDType},
};
use config::{
  Action, BenchParams, Config, CountParams, InitParams, PitParams, PlayParams, RecalcParams, TrainParams, cli_parse,
};
use futures::StreamExt;
use ndarray::{Array1, Array2, Array4};
use num_traits::Float;
use oppai_field::{
  any_field::AnyField,
  extended_field::ExtendedField,
  field::{Field, Hash, length},
  player::Player,
  zobrist::Zobrist,
};
use oppai_initial::opening::opening;
use oppai_sgf::{from_sgf, to_sgf};
use oppai_zero::{
  batch_model::{batch_model, run_evaluator},
  episode::{SidePosition, Visits, episode, fork, play_out},
  examples::{Examples, is_validation_game},
  field_features::{CHANNELS, GLOBAL_FEATURES},
  mcgs::{Params, Search, draw_phase},
  model::{Model, TrainableModel},
  pit,
  random_model::RandomModel,
};
use oppai_zero_burn::device::list_devices;
use oppai_zero_burn::model::{Learner, Model as BurnModel, Predictor, ema_update};
use oppai_zero_burn::optimizer::OptimizerConfig;
use oppai_zero_sgf::{sgf_to_side_positions, sgf_to_visits, side_positions_to_sgf, visits_to_sgf};
use rand::{Rng, RngExt, SeedableRng, distr::uniform::SampleUniform, make_rng, rngs::SmallRng};
use rand_distr::{Distribution, Exp1, Open01, StandardNormal};
use sgf_parse::{GameTree, SgfNode, SimpleText, serialize, unknown_game::Prop};
use std::{
  cmp::Ordering,
  fmt::{Debug, Display},
  fs::File,
  io::{BufRead, BufReader, Write},
  iter::{self, Sum},
  path::Path,
  process::ExitCode,
  sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize},
  },
};

/// The exit code of a command stopped by Ctrl-C before it finished, the one a
/// process killed by SIGINT reports: whatever runs it can tell the stop apart
/// from both a success and a pit's rejection, and stops as well. A stopped
/// command leaves nothing behind that could pass for a finished one: the games
/// it wrote are whole games, and a stopped training saves nothing.
fn stopped(what: &str) -> ExitCode {
  log::info!("Stopped {what}");
  ExitCode::from(130)
}

fn init(params: InitParams, device: Device) -> Result<ExitCode> {
  let mut model = BurnModel::new(&device, &params.model_config);
  model.initialize(&device);
  model.save_file(params.model)?;

  params.optimizer_config.init().save(params.optimizer)?;

  Ok(ExitCode::SUCCESS)
}

/// The zstd level games are compressed with. Each game is compressed on its
/// own with its size known up front, so zstd sizes its window to the game and
/// even this level takes only a few MB and some tens of ms per game.
const GAMES_ZSTD_LEVEL: i32 = 19;

/// Streams the lines of a file of concatenated zstd frames, one game per line,
/// decompressed but not yet parsed.
fn read_game_lines<P: AsRef<Path>>(path: P) -> Result<impl Iterator<Item = Result<String>>> {
  let file = File::open(path)?;
  let lines = BufReader::new(zstd::Decoder::new(file)?).lines();
  Ok(lines.map(|line| line.map_err(Error::from)))
}

/// Parses the games of one line of a games file.
fn parse_games(line: &str) -> Result<Vec<SgfNode<Prop>>> {
  Ok(
    sgf_parse::parse(line)?
      .into_iter()
      .filter_map(|tree| match tree {
        GameTree::Unknown(node) => Some(node),
        GameTree::GoGame(_) => None,
      })
      .collect(),
  )
}

/// Streams games from a file of concatenated zstd frames, decompressing and
/// parsing one game (line) at a time.
fn read_games<P: AsRef<Path>>(path: P) -> Result<impl Iterator<Item = Result<SgfNode<Prop>>>> {
  Ok(
    read_game_lines(path)?.flat_map(|line| match line.and_then(|line| parse_games(&line)) {
      Ok(nodes) => nodes.into_iter().map(Ok).collect::<Vec<_>>(),
      Err(e) => vec![Err(e)],
    }),
  )
}

/// Compresses a game into a zstd frame of its own, so an interrupted process
/// never corrupts previously written games and appending remains valid zstd.
fn compress_sgf(sgf: &str) -> Result<Vec<u8>> {
  Ok(zstd::bulk::compress(format!("{sgf}\n").as_bytes(), GAMES_ZSTD_LEVEL)?)
}

/// Appends a game to `file` as a zstd frame of its own.
fn write_sgf(file: &mut File, sgf: &str) -> Result<()> {
  file.write_all(&compress_sgf(sgf)?)?;
  file.flush()?;
  Ok(())
}

fn write_game(
  file: &mut File,
  field: &ExtendedField,
  visits: &[Visits],
  side_positions: &[SidePosition],
  komi_x_2: i32,
) -> Result<()> {
  if let Some(frame) = encode_game(field, visits, side_positions, komi_x_2)? {
    file.write_all(&frame)?;
    file.flush()?;
  }
  Ok(())
}

/// A game serialized and compressed into the zstd frame [`write_game`] appends,
/// or `None` for a game with no moves to record.
fn encode_game(
  field: &ExtendedField,
  visits: &[Visits],
  side_positions: &[SidePosition],
  komi_x_2: i32,
) -> Result<Option<Vec<u8>>> {
  if let Some(mut node) = to_sgf(field) {
    visits_to_sgf(&mut node, visits, field.field().stride, field.field().moves_count());
    side_positions_to_sgf(&mut node, side_positions, field.field().stride);
    let score_x_2 = field.field().score(Player::Red) * 2 + komi_x_2;
    node.properties.push(Prop::RE(match score_x_2.cmp(&0) {
      Ordering::Equal => "0".into(),
      Ordering::Greater => SimpleText {
        text: format!("W+{}", score_x_2 as f32 / 2.0),
      },
      Ordering::Less => SimpleText {
        text: format!("B+{}", score_x_2.abs() as f32 / 2.0),
      },
    }));
    node
      .properties
      .push(Prop::Unknown("KM".into(), vec![(komi_x_2 as f32 / 2.0).to_string()]));
    let sgf = serialize(iter::once(&GameTree::Unknown(node)));
    Ok(Some(compress_sgf(&sgf)?))
  } else {
    Ok(None)
  }
}

/// The field sizes formed from `widths` and `heights` whose sides differ by at
/// most `max_diff`, so that the fields are not too elongated.
fn allowed_sizes<'a>(widths: &'a [u32], heights: &'a [u32], max_diff: u32) -> impl Iterator<Item = (u32, u32)> + 'a {
  widths
    .iter()
    .flat_map(move |&width| heights.iter().map(move |&height| (width, height)))
    .filter(move |&(width, height)| width.abs_diff(height) <= max_diff)
}

/// A field size drawn uniformly from [`allowed_sizes`].
fn sample_size<R: Rng>(widths: &[u32], heights: &[u32], max_diff: u32, rng: &mut R) -> (u32, u32) {
  let count = allowed_sizes(widths, heights, max_diff).count();
  allowed_sizes(widths, heights, max_diff)
    .nth(rng.random_range(0..count))
    .unwrap()
}

/// One of `komis_x_2` drawn at random for a game starting with an opening of
/// `opening_moves` moves, leaving out the values whose magnitude is not below
/// that count.
fn sample_komi_x_2<R: Rng>(komis_x_2: &[i32], opening_moves: usize, rng: &mut R) -> i32 {
  let allowed = || {
    komis_x_2
      .iter()
      .copied()
      .filter(move |&komi_x_2| (komi_x_2.unsigned_abs() as usize) < opening_moves)
  };
  let count = allowed().count();
  assert!(count > 0, "no komi below the opening's {opening_moves} moves");
  allowed().nth(rng.random_range(0..count)).unwrap()
}

/// A position to play a game out from, see [`PlayParams::start_games`].
#[derive(Clone)]
struct Start {
  field: Field,
  /// The player to move.
  player: Player,
  /// Twice the komi, in favour of Red, as games record it.
  komi_x_2: i32,
}

/// The starting positions of `--start-games`: of every decided game, the
/// position its eventual winner's recorded search first valued at
/// `start_value` or more, if any; and with `draws`, of every drawn game the
/// first level position past the opening, where the search takes a draw for
/// settled if the net does, see [`draw_phase`].
fn read_starts<R: Rng>(path: &Path, start_value: f64, draws: bool, rng: &mut R) -> Result<Vec<Start>> {
  let mut starts = Vec::new();
  for node in read_games(path)? {
    let node = node?;
    let Some(game) = from_sgf::<Field, _>(&node, rng) else {
      continue;
    };
    let komi_x_2 = node
      .properties
      .iter()
      .find_map(|prop| match prop {
        Prop::Unknown(name, values) if name == "KM" => values
          .first()
          .and_then(|value| value.parse::<f32>().ok())
          .map(|value| (value * 2.0).round() as i32),
        _ => None,
      })
      .unwrap_or(0);
    let result_x_2 = game.score(Player::Red) * 2 + komi_x_2;
    if result_x_2 == 0 {
      if !draws {
        continue;
      }
      let moves: Vec<_> = game.colored_moves().collect();
      let mut field = Field::new(game.width(), game.height(), game.zobrist_arc());
      for &(pos, player) in &moves {
        if draw_phase(&field) >= 1.0 && field.score(Player::Red) * 2 + komi_x_2 == 0 {
          starts.push(Start {
            field,
            player,
            komi_x_2,
          });
          break;
        }
        assert!(field.put_point(pos, player));
        field.update_grounded();
      }
      continue;
    }
    let winner = if result_x_2 > 0 { Player::Red } else { Player::Black };
    let moves: Vec<_> = game.colored_moves().collect();
    let visits = sgf_to_visits(&node, game.stride);
    let Some(initial) = moves.len().checked_sub(visits.len()) else {
      continue;
    };
    // The recorded value is the mover's.
    let Some(start) = visits.iter().zip(&moves[initial..]).position(|(visits, &(_, player))| {
      let value = if player == winner { visits.3 } else { -visits.3 };
      value >= start_value
    }) else {
      continue;
    };
    let start = initial + start;
    let mut field = Field::new(game.width(), game.height(), game.zobrist_arc());
    for &(pos, player) in &moves[..start] {
      assert!(field.put_point(pos, player));
      field.update_grounded();
    }
    starts.push(Start {
      field,
      player: moves[start].1,
      komi_x_2,
    });
  }
  Ok(starts)
}

/// Plays games claimed from the shared `next_game` ticket, up to `parallel` of
/// them concurrently, creating a fresh model per game with `new_model`.
///
/// One of these runs per thread. Games are claimed one at a time rather than
/// handed out in equal shares up front, because their lengths vary widely: a
/// thread that drew the short ones would otherwise sit idle while the others were
/// still playing. Every thread keeps taking games until none are left.
///
/// The games file is shared with the other threads. Games are written as
/// independent zstd frames, so the lock only has to keep two of them from
/// interleaving.
#[allow(clippy::too_many_arguments)]
async fn play_games<N, M, MF, R>(
  params: &PlayParams,
  next_game: &AtomicUsize,
  parallel: usize,
  mut new_model: MF,
  rng: &mut R,
  should_stop: &AtomicBool,
  file: &Mutex<File>,
  starts: &[Start],
) -> Result<()>
where
  N: Float + Sum + SampleUniform + Display + Debug,
  M: Model<N>,
  M::E: Debug,
  MF: FnMut() -> M,
  R: Rng,
  StandardNormal: Distribution<N>,
  Exp1: Distribution<N>,
  Open01: Distribution<N>,
{
  // Both players' searches alike, since a game's search keeps its tree from
  // one turn to the next.
  let search_params = Params {
    readouts: params.readouts,
    draw_contempt: params.draw_contempt,
    opponent_draw_contempt: params.draw_contempt,
    ..Params::SELF_PLAY
  };
  let games = iter::from_fn(|| {
    if should_stop.load(std::sync::atomic::Ordering::Relaxed) {
      return None;
    }
    // Claim the next game, or stop once they have all been taken. The stream below
    // pulls from here only as a slot frees up, so a game is claimed exactly when a
    // thread is about to start playing it.
    //
    // The ticket counts up rather than a stock counting down, because a counter of
    // games left would have to be decremented with `fetch_sub`, and that wraps: the
    // thread that took the last game would leave `usize::MAX` behind and every
    // later claim would succeed. Counting up cannot wrap into a valid ticket.
    let ticket = next_game.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if ticket >= params.count {
      return None;
    }
    Some(ticket)
  })
  .map(|ticket| {
    let mut rng = SmallRng::from_seed(rng.random());
    let model = new_model();
    let start = starts.get(ticket).cloned();
    let (width, height) = sample_size(&params.width, &params.height, params.max_size_diff, &mut rng);
    let op = opening(width, height, &mut rng);
    let komi_x_2 = sample_komi_x_2(&params.komi_x_2, op.len(), &mut rng);
    async move {
      let model_failure = |e| anyhow::anyhow!("model failure: {:?}", e);
      if let Some(Start {
        mut field,
        player,
        komi_x_2,
      }) = start
      {
        let mover_komi_x_2 = if player == Player::Red { komi_x_2 } else { -komi_x_2 };
        let (visits, side_positions) = play_out(&mut field, player, &model, mover_komi_x_2, search_params, &mut rng)
          .await
          .map_err(model_failure)?;
        return Ok::<_, Error>((vec![(field, visits, side_positions)], komi_x_2));
      }
      let mut player = Player::Red;
      let mut field = Field::new_from_rng(width, height, &mut rng);
      let opening_moves = op.len();
      for (x, y) in op {
        let pos = field.to_pos(x, y);
        assert!(field.put_point(pos, player));
        field.update_grounded();
        player = player.next();
      }

      let (visits, side_positions) = episode(&mut field, player, &model, komi_x_2, search_params, &mut rng)
        .await
        .map_err(model_failure)?;
      let mut games = vec![(field, visits, side_positions)];

      // A finished game may fork a new one, which may fork another in turn.
      // Each takes a game of the count, the way a game the stream starts does.
      while let Some(fork) = fork(&games.last().unwrap().0, opening_moves, komi_x_2, &model, &mut rng)
        .await
        .map_err(model_failure)?
      {
        if should_stop.load(std::sync::atomic::Ordering::Relaxed)
          || next_game.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= params.count
        {
          break;
        }
        let mut field = fork.field;
        let (visits, side_positions) =
          play_out(&mut field, fork.player, &model, fork.komi_x_2, search_params, &mut rng)
            .await
            .map_err(model_failure)?;
        games.push((field, visits, side_positions));
      }

      Ok::<_, Error>((games, komi_x_2))
    }
  });

  let mut games = futures::stream::iter(games).buffer_unordered(parallel);

  while let Some(game) = games.next().await {
    let (games, komi_x_2) = game?;
    let mut file = file
      .lock()
      .map_err(|_| anyhow::anyhow!("the games file lock is poisoned"))?;
    for (field, visits, side_positions) in games {
      write_game(&mut file, &field.into(), &visits, &side_positions, komi_x_2)?;
    }
  }

  Ok(())
}

/// Splits `total` as evenly as possible into `parts`, giving the remainder to the
/// first ones.
fn split(total: usize, parts: usize, index: usize) -> usize {
  total / parts + usize::from(index < total % parts)
}

/// Plays `params.count` games across `params.threads` threads.
///
/// The games are CPU bound between forward passes - selecting paths, expanding
/// nodes, replaying the field - so running them concurrently on one thread, as a
/// single executor does, leaves that work on a single core no matter how many
/// games are in flight. Here each thread drives its own share of the games while
/// one evaluator, on this thread, serves all of them from one device.
fn play<R: Rng>(params: PlayParams, device: Device, rng: &mut R, should_stop: Arc<AtomicBool>) -> Result<ExitCode> {
  anyhow::ensure!(
    allowed_sizes(&params.width, &params.height, params.max_size_diff)
      .next()
      .is_some(),
    "no width and height pair differs by at most the maximum size difference"
  );
  // `count` and `parallel_games` stay the totals they always were, so existing
  // configurations keep their meaning. The games are claimed from one ticket as
  // threads become free, while the concurrency budget is split up front since it
  // only bounds how many games a thread juggles at once. More threads than either
  // total would leave the extra ones with nothing to do.
  let starts = match &params.start_games {
    Some(path) => {
      let starts = read_starts(path, params.start_value, params.start_draws, rng)?;
      log::info!("{} starting positions in {}", starts.len(), path.display());
      starts
    }
    None => Vec::new(),
  };
  let params = PlayParams {
    count: if params.start_games.is_some() {
      params.count.min(starts.len())
    } else {
      params.count
    },
    ..params
  };
  let starts = &starts;
  let threads = params.threads.clamp(1, params.count.min(params.parallel_games).max(1));
  let next_game = AtomicUsize::new(0);
  let file = Mutex::new(File::options().append(true).create(true).open(&params.games)?);
  log::info!(
    "Playing {} games on {} threads, {} concurrent",
    params.count,
    threads,
    params.parallel_games
  );

  match params.model.clone() {
    Some(model_path) => {
      let model = BurnModel::load(&device, &params.model_config, model_path)?;
      let predictor = Predictor { model, device };

      // All games share one evaluator: their positions are merged into large
      // forward passes instead of each game evaluating its own tiny batch. Only
      // this thread ever touches the model, so the backend needs nothing of its
      // own to be safe under threads.
      let (handle, requests) = batch_model::<f32>(predictor.predicts_uncertainty(), predictor.predicts_moves_left());

      std::thread::scope(|scope| -> Result<()> {
        let workers = (0..threads)
          .map(|i| {
            // Seeded here rather than inside the thread: the seeds come from one
            // generator, which only this thread can reach.
            let mut shard_rng = SmallRng::from_seed(rng.random());
            let parallel = split(params.parallel_games, threads, i);
            let source = handle.source();
            let params = &params;
            let should_stop = should_stop.as_ref();
            let file = &file;
            let next_game = &next_game;
            scope.spawn(move || {
              futures::executor::block_on(play_games(
                params,
                next_game,
                parallel,
                || source.clone(),
                &mut shard_rng,
                should_stop,
                file,
                starts,
              ))
            })
          })
          .collect::<Vec<_>>();
        // Every game's handle descends from a worker's source, so once the workers
        // are gone the channel closes and the evaluator returns.
        drop(handle);

        let evaluator_result = futures::executor::block_on(run_evaluator(
          &predictor,
          requests,
          params.batch_games,
          params.pass_overhead,
          params.in_flight_passes,
        ));
        // Join before reporting either failure, so a panicking worker is never
        // left running past the end of the scope.
        let games_results = workers
          .into_iter()
          .map(|worker| {
            worker
              .join()
              .map_err(|_| anyhow::anyhow!("a self-play thread panicked"))
          })
          .collect::<Vec<_>>();
        evaluator_result?;
        for result in games_results {
          result??;
        }
        Ok(())
      })?;
    }
    None => {
      std::thread::scope(|scope| -> Result<()> {
        let workers = (0..threads)
          .map(|i| {
            let mut shard_rng = SmallRng::from_seed(rng.random());
            let mut seeder = SmallRng::from_seed(shard_rng.random());
            let parallel = split(params.parallel_games, threads, i);
            let params = &params;
            let should_stop = should_stop.as_ref();
            let file = &file;
            let next_game = &next_game;
            scope.spawn(move || {
              futures::executor::block_on(play_games::<f32, _, _, _>(
                params,
                next_game,
                parallel,
                || RandomModel::new(SmallRng::from_seed(seeder.random())),
                &mut shard_rng,
                should_stop,
                file,
                starts,
              ))
            })
          })
          .collect::<Vec<_>>();
        for worker in workers {
          worker
            .join()
            .map_err(|_| anyhow::anyhow!("a self-play thread panicked"))??;
        }
        Ok(())
      })?;
    }
  }

  if should_stop.load(std::sync::atomic::Ordering::Relaxed) {
    return Ok(stopped("self-play"));
  }
  Ok(ExitCode::SUCCESS)
}

/// Whether the moving average of the weights takes a snapshot after the
/// optimizer's `steps`-th step: at the first step at or after every multiple
/// of `period` that ends a lookahead cycle.
///
/// The steps are counted over the whole run rather than over one training, so
/// that the steps a training takes after its last snapshot still count towards
/// the next one, taken during the next training - counting from each
/// training's start would drop them, which with a period that doesn't divide
/// the training is a good part of every training, and the most recent one.
/// And the snapshots only ever take the weights a lookahead cycle settles on,
/// never the fast weights part way through one.
fn swa_snapshot_due(steps: usize, period: usize, optimizer: &OptimizerConfig) -> bool {
  let cycle = optimizer.lookahead.map_or(1, |lookahead| lookahead.steps);
  // A cycle's end is the first one at or after a multiple of the period when it
  // comes less than a cycle after it; with a period shorter than a cycle, every
  // cycle's end has a multiple of the period before it.
  optimizer.is_synced(steps) && steps % period.max(1) < cycle
}

fn train<R: Rng>(params: TrainParams, device: Device, rng: &mut R, should_stop: Arc<AtomicBool>) -> Result<ExitCode> {
  let model = BurnModel::new(&device, &params.model_config).try_load_file(params.model)?;
  // The gradients are clipped by their combined norm before the step instead of
  // by the optimizer, which would bound every parameter's norm on its own.
  log::info!(
    "Optimizer {} with weight decay {} and {}, learning rate from {} to {}",
    params.optimizer_config.kind,
    params.optimizer_config.weight_decay,
    params.optimizer_config.lookahead.map_or_else(
      || "no lookahead".to_string(),
      |lookahead| format!("lookahead of {} steps by {}", lookahead.steps, lookahead.alpha)
    ),
    params.learning_rate_start,
    params.learning_rate_end
  );
  let (optimizer, clock) = params.optimizer_config.init_with_clock();
  let optimizer = optimizer.load(&params.optimizer)?;
  // The SWA model is an exponential moving average of the trained weights,
  // updated every `swa_period` steps (see `swa_snapshot_due`) and saved
  // separately; it's the model to export for self-play while training
  // continues from the raw weights.
  let mut swa_model = params
    .model_swa_new
    .is_some()
    .then(|| {
      params.model_swa.as_ref().map_or_else(
        || Ok(model.clone()),
        |path| BurnModel::new(&device, &params.model_config).try_load_file(path),
      )
    })
    .transpose()?;
  let predictor = Predictor {
    model,
    device: device.clone(),
  };
  let mut learner = Learner {
    predictor,
    optimizer,
    gradient_clipping: params.gradient_clipping,
    compute_dtype: params.mixed_precision.then_some(FloatDType::BF16),
  };

  let mut examples = Examples::default();
  let mut validation = Examples::default();
  for path in &params.games {
    for node in read_games(path)? {
      let node = node?;
      let field = from_sgf::<Field, _>(&node, rng).ok_or(anyhow::anyhow!("invalid sgf"))?;
      let visits = sgf_to_visits(&node, field.stride);
      let side_positions = sgf_to_side_positions(&node, field.stride);
      let komi_x_2 = node
        .properties
        .iter()
        .find_map(|prop| match prop {
          Prop::Unknown(name, values) if name == "KM" => values.first().map(|value| {
            let value = value.parse::<f32>().unwrap();
            (value * 2.0).round() as i32
          }),
          _ => None,
        })
        .unwrap_or(0);

      if field.width() > params.width || field.height() > params.height {
        return Err(anyhow::anyhow!(
          "Game is bigger than config: {}:{}",
          field.width(),
          field.height()
        ));
      }

      let examples = if is_validation_game(&field, komi_x_2, params.validation_fraction) {
        &mut validation
      } else {
        &mut examples
      };
      let rotations = field.width() <= params.height && field.height() <= params.width;
      examples.add(komi_x_2, visits, &field, rotations, !params.ignore_surprise, rng);
      // The side positions of a game go wherever the game goes, so that none of
      // a validation game's positions is trained on.
      for side in side_positions {
        examples.add_side_position(komi_x_2, side, &field, rotations, rng);
      }
    }
  }

  log::info!(
    "Training on {} examples of {} games, validating on {} examples of {} games",
    examples.len(),
    examples.games.len(),
    validation.len(),
    validation.games.len()
  );
  let zobrist = Arc::new(Zobrist::new(length(params.width, params.height) * 3, rng));
  validation.group_by_size(params.batch_size, rng);
  validate(&learner, &validation, params.batch_size, zobrist.clone(), "before");

  // Shuffled, so that the batches trained on are a random sample of the
  // examples when only some of them are, then grouped by board size so that
  // a batch is padded to its own boards rather than the largest of all.
  examples.shuffle(rng);
  examples.group_by_size(params.batch_size, rng);
  let batches_count = params.train_examples.map_or_else(
    || examples.batches_count(params.batch_size),
    |train_examples| {
      examples
        .batches_count(params.batch_size)
        .min((train_examples / params.batch_size).max(1))
    },
  );
  log::info!("Training on {} batches of {}", batches_count, params.batch_size);
  // By default average a snapshot every half-epoch, so a training run
  // contributes about two snapshots to the moving average.
  let swa_period = params.swa_period.unwrap_or((batches_count / 2).max(1));
  // The step of the last snapshot, so that a batch the optimizer skips doesn't
  // average the same weights twice.
  let mut snapshot_steps = None;
  for (i, batch) in examples
    .batches(zobrist.clone(), params.batch_size)
    .take(batches_count)
    .enumerate()
    .skip(params.skip)
  {
    if should_stop.load(std::sync::atomic::Ordering::Relaxed) {
      log::info!("Stopping training after {} batches", i);
      break;
    }
    if i.is_multiple_of(64) {
      log::info!("Batch {} out of {}", i, batches_count);
    }
    let progress = if batches_count > 1 {
      i as f64 / (batches_count - 1) as f64
    } else {
      0.0
    };
    let learning_rate = params.learning_rate_start + (params.learning_rate_end - params.learning_rate_start) * progress;
    learner = learner.train(
      batch.inputs,
      batch.global,
      batch.policies,
      batch.opponent_policies,
      batch.values,
      batch.td_values,
      batch.td_scores,
      batch.scores,
      batch.captured,
      batch.grounded,
      batch.future,
      batch.moves_left,
      batch.q_values,
      batch.outcome_weights,
      learning_rate,
    )?;

    if let Some(swa) = swa_model.take() {
      let steps = clock.steps();
      swa_model = Some(
        if snapshot_steps != Some(steps) && swa_snapshot_due(steps, swa_period, &params.optimizer_config) {
          snapshot_steps = Some(steps);
          log::info!("SWA snapshot after step {}", steps);
          ema_update(swa, &learner.predictor.model, 1.0 / params.swa_scale, &device)
        } else {
          swa
        },
      );
    }
  }

  // A training cut short saves nothing, not even the batches it did train: the
  // next one starts over from the same model rather than from one that would
  // pass for a whole training. A stop after the last batch counts too, since
  // what runs the training sees the stop either way.
  if should_stop.load(std::sync::atomic::Ordering::Relaxed) {
    return Ok(stopped("training, nothing saved"));
  }

  validate(&learner, &validation, params.batch_size, zobrist, "after");

  if should_stop.load(std::sync::atomic::Ordering::Relaxed) {
    return Ok(stopped("training, nothing saved"));
  }
  learner.predictor.model.save_file(params.model_new)?;

  if let (Some(swa), Some(path)) = (swa_model, params.model_swa_new) {
    swa.save_file(path)?;
  }

  learner.optimizer.save(params.optimizer_new)?;

  Ok(ExitCode::SUCCESS)
}

/// Logs every loss term of the model averaged over the validation examples,
/// `when` saying at which point of the training run.
fn validate(learner: &Learner, validation: &Examples, batch_size: usize, zobrist: Arc<Zobrist<u64>>, when: &str) {
  if validation.is_empty() {
    return;
  }
  // Nothing is trained on these losses, so they are computed without
  // recording a backward pass, which would keep every activation around.
  let predictor = learner.predictor.valid();
  let mut sums: Vec<(&'static str, f64)> = Vec::new();
  let mut rows = 0;
  for batch in validation.batches(zobrist, batch_size) {
    // The terms are means over the batch, so they are weighed by its rows.
    let batch_rows = batch.inputs.dim().0;
    let losses = predictor
      .losses(
        learner.compute_dtype,
        batch.inputs,
        batch.global,
        batch.policies,
        batch.opponent_policies,
        batch.values,
        batch.td_values,
        batch.td_scores,
        batch.scores,
        batch.captured,
        batch.grounded,
        batch.future,
        batch.moves_left,
        batch.q_values,
        batch.outcome_weights,
      )
      .values();
    if sums.is_empty() {
      sums = losses.iter().map(|&(name, _)| (name, 0.0)).collect();
    }
    for ((_, sum), (_, loss)) in sums.iter_mut().zip(losses) {
      *sum += f64::from(loss) * batch_rows as f64;
    }
    rows += batch_rows;
  }
  let mut message = format!("Validation loss {when}:");
  for (name, sum) in sums {
    message += &format!(" {} {}", name, sum / rows as f64);
  }
  log::info!("{}", message);
}

/// The board, the opening and the komi a pair of pit games is played on. The
/// komi is from the side of the player moving after the opening, which is a
/// different model in each game of the pair, so each model plays it once with
/// the komi and once with its negation.
struct PitPair {
  width: u32,
  height: u32,
  opening: Vec<(u32, u32)>,
  komi_x_2: i32,
}

/// A finished pit game: its place in the order games are counted in, its score
/// from the new model's side, and the game itself to save.
struct PitGame {
  index: usize,
  score: i32,
  sgf: Option<String>,
}

/// Plays pit games claimed from the shared `next_game` ticket, up to `parallel`
/// of them concurrently, and sends each one that finishes to `results`. Games
/// `2k` and `2k + 1` are the `k`-th pair, played from the same opening, the new
/// model moving first in the even one. A game still being played when `stop`
/// turns true is abandoned, and no more are claimed.
#[allow(clippy::too_many_arguments)]
async fn pit_games<M, R, S>(
  pairs: &[PitPair],
  zobrist: &Arc<Zobrist<Hash>>,
  next_game: &AtomicUsize,
  parallel: usize,
  model_old: &M,
  model_new: &M,
  move_limit: pit::MoveLimit,
  rng: &mut R,
  stop: S,
  results: &futures::channel::mpsc::UnboundedSender<PitGame>,
) -> Result<()>
where
  M: Model<f32> + Clone,
  M::E: Debug,
  R: Rng,
  S: Fn() -> bool + Copy,
{
  let total = pairs.len() * 2;
  let games = iter::from_fn(|| {
    if stop() {
      return None;
    }
    let index = next_game.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    (index < total).then_some(index)
  })
  .map(|index| {
    let mut rng = SmallRng::from_seed(rng.random());
    let pair = &pairs[index / 2];
    async move {
      let mut field = Field::new(pair.width, pair.height, zobrist.clone());
      let mut player = Player::Red;
      for &(x, y) in &pair.opening {
        let pos = field.to_pos(x, y);
        assert!(field.put_point(pos, player));
        field.update_grounded();
        player = player.next();
      }
      // The komi as the games record it, from Red's side.
      let red_komi_x_2 = if player == Player::Red {
        pair.komi_x_2
      } else {
        -pair.komi_x_2
      };
      let score = if index.is_multiple_of(2) {
        pit::play(
          &mut field,
          player,
          model_new,
          model_old,
          pair.komi_x_2,
          move_limit,
          &mut rng,
          stop,
        )
        .await
      } else {
        pit::play(
          &mut field,
          player,
          model_old,
          model_new,
          pair.komi_x_2,
          move_limit,
          &mut rng,
          stop,
        )
        .await
        .map(|score| score.map(|score| -score))
      }
      .map_err(|e| anyhow::anyhow!("model failure: {:?}", e))?;
      Ok::<_, Error>(score.map(|score| PitGame {
        index,
        score,
        sgf: to_sgf(&field.into()).map(|mut node| {
          node.properties.push(Prop::Unknown(
            "KM".into(),
            vec![(red_komi_x_2 as f32 / 2.0).to_string()],
          ));
          serialize(iter::once(&GameTree::Unknown(node)))
        }),
      }))
    }
  });

  let mut games = futures::stream::iter(games).buffer_unordered(parallel);
  while let Some(game) = games.next().await {
    if let Some(game) = game? {
      // Once the outcome is decided nobody listens any more, and the games that
      // finish after that are of no use.
      let _ = results.unbounded_send(game);
    }
  }

  Ok(())
}

/// Whether the games played so far settle if the new model is accepted:
/// `Some` with the answer once they do, `None` while more games are needed.
///
/// Called after every pair, so the colours stay balanced in whatever is counted.
/// The answer is settled once no result of the games left can change it, or
/// earlier by a sequential probability ratio test between the new model winning
/// `win_rate_threshold` plus and minus `early_stop_margin` of its games, at the
/// `early_stop_error` rate of picking the wrong one of the two. A model far
/// stronger or weaker than the threshold is then decided after a handful of
/// pairs, while one near it still plays them all.
fn pit_decision(params: &PitParams, wins: u64, losses: u64, played: u64) -> Option<bool> {
  let total = params.count * 2;
  let draws = played - wins - losses;
  let win_rate = |more_wins: u64| ((wins + more_wins) as f64 + draws as f64 / 2.0) / total as f64;
  if win_rate(total - played) <= params.win_rate_threshold {
    return Some(false);
  }
  if win_rate(0) > params.win_rate_threshold {
    return Some(true);
  }

  if params.early_stop_margin > 0.0 {
    let better = params.win_rate_threshold + params.early_stop_margin;
    let worse = params.win_rate_threshold - params.early_stop_margin;
    let wins = wins as f64 + draws as f64 / 2.0;
    let losses = losses as f64 + draws as f64 / 2.0;
    let llr = wins * (better / worse).ln() + losses * ((1.0 - better) / (1.0 - worse)).ln();
    let error = params.early_stop_error;
    let bound = ((1.0 - error) / error).ln();
    if llr.abs() >= bound {
      log::info!(
        "Decided by the sequential test after {} games: log likelihood ratio {:.2}, bound {:.2}",
        played,
        llr,
        bound
      );
      return Some(llr > 0.0);
    }
  }

  None
}

/// Counts the pit games sent to `results` and saves them, both in the order of
/// their indices rather than as they finish: short games finish first, and
/// deciding on whichever games happen to be done would favour the model that
/// wins quickly. Returns the outcome once it's decided, or `false` if the games
/// stop coming before that.
async fn pit_results(
  params: &PitParams,
  mut results: futures::channel::mpsc::UnboundedReceiver<PitGame>,
) -> Result<bool> {
  let total = params.count as usize * 2;
  let mut file = params
    .games
    .as_ref()
    .map(|games| File::options().append(true).create(true).open(games))
    .transpose()?;
  let mut finished = iter::repeat_with(|| None).take(total).collect::<Vec<Option<PitGame>>>();
  let mut wins = 0u64;
  let mut losses = 0u64;
  let mut played = 0usize;

  while let Some(game) = results.next().await {
    let index = game.index;
    finished[index] = Some(game);
    while let Some(game) = finished.get_mut(played).and_then(Option::take) {
      match game.score.cmp(&0) {
        Ordering::Less => losses += 1,
        Ordering::Greater => wins += 1,
        Ordering::Equal => {}
      };
      if let (Some(file), Some(sgf)) = (file.as_mut(), game.sgf) {
        write_sgf(file, &sgf)?;
      }
      played += 1;
      log::info!(
        "Game {}, result {}/{}/{}",
        played,
        wins,
        played as u64 - wins - losses,
        losses
      );
      if played.is_multiple_of(2)
        && let Some(outcome) = pit_decision(params, wins, losses, played as u64)
      {
        return Ok(outcome);
      }
    }
  }

  log::info!("Stopping after {} games", played);
  Ok(false)
}

/// Pits the new model against the old one, playing up to `params.count` pairs
/// of games across `params.threads` threads.
///
/// As in self-play, the games run concurrently and each model's positions are
/// merged into large forward passes by an evaluator of its own, both on this
/// thread. A game counts for an evaluator only while that evaluator's model is
/// on the move (see [`pit::play`]), so each evaluator waits for the games
/// searching with its model and never for ones blocked on the other.
fn pit<R: Rng>(params: PitParams, device: Device, rng: &mut R, should_stop: Arc<AtomicBool>) -> Result<ExitCode> {
  anyhow::ensure!(
    allowed_sizes(&params.width, &params.height, params.max_size_diff)
      .next()
      .is_some(),
    "no width and height pair differs by at most the maximum size difference"
  );
  anyhow::ensure!(
    params.early_stop_margin >= 0.0
      && (params.early_stop_margin == 0.0
        || (params.win_rate_threshold - params.early_stop_margin > 0.0
          && params.win_rate_threshold + params.early_stop_margin < 1.0)),
    "the win rate threshold plus and minus the early stop margin must be win rates"
  );
  anyhow::ensure!(
    params.early_stop_error > 0.0 && params.early_stop_error < 0.5,
    "the early stop error must be between 0 and 0.5"
  );

  let model_old = BurnModel::load(&device, &params.model_config, params.model.clone())?;
  let model_old = Predictor {
    model: model_old,
    device: device.clone(),
  };

  let model_new = BurnModel::load(&device, &params.model_config_new, params.model_new.clone())?;
  let model_new = Predictor {
    model: model_new,
    device,
  };

  let zobrist = Arc::new(Zobrist::new(
    length(
      *Iterator::max(params.width.iter()).unwrap(),
      *Iterator::max(params.height.iter()).unwrap(),
    ) * 3,
    rng,
  ));

  let pairs = (0..params.count)
    .map(|_| {
      let (width, height) = sample_size(&params.width, &params.height, params.max_size_diff, rng);
      let opening = opening(width, height, rng);
      let komi_x_2 = sample_komi_x_2(&params.komi_x_2, opening.len(), rng);
      PitPair {
        width,
        height,
        opening,
        komi_x_2,
      }
    })
    .collect::<Vec<_>>();
  let total = pairs.len() * 2;
  let threads = params.threads.clamp(1, params.parallel_games.min(total).max(1));
  let next_game = AtomicUsize::new(0);
  // Set once the outcome is decided, or a thread failed.
  let decided = AtomicBool::new(false);
  let stop =
    || decided.load(std::sync::atomic::Ordering::Relaxed) || should_stop.load(std::sync::atomic::Ordering::Relaxed);
  log::info!(
    "Playing up to {} games on {} threads, {} concurrent, searching {:?} per move",
    total,
    threads,
    params.parallel_games,
    params.move_limit
  );

  let (handle_old, requests_old) =
    batch_model::<f32>(model_old.predicts_uncertainty(), model_old.predicts_moves_left());
  let (handle_new, requests_new) =
    batch_model::<f32>(model_new.predicts_uncertainty(), model_new.predicts_moves_left());
  let (results, results_receiver) = futures::channel::mpsc::unbounded();

  std::thread::scope(|scope| -> Result<ExitCode> {
    let workers = (0..threads)
      .map(|i| {
        let mut shard_rng = SmallRng::from_seed(rng.random());
        let parallel = split(params.parallel_games, threads, i);
        let source_old = handle_old.source();
        let source_new = handle_new.source();
        let results = results.clone();
        let pairs = &pairs;
        let zobrist = &zobrist;
        let next_game = &next_game;
        let decided = &decided;
        scope.spawn(move || {
          let result = futures::executor::block_on(pit_games(
            pairs,
            zobrist,
            next_game,
            parallel,
            &source_old,
            &source_new,
            params.move_limit,
            &mut shard_rng,
            stop,
            &results,
          ));
          if result.is_err() {
            decided.store(true, std::sync::atomic::Ordering::Relaxed);
          }
          result
        })
      })
      .collect::<Vec<_>>();
    // Every game's handles and sender descend from a worker's, so once the
    // workers are gone the channels close and the evaluators return. Each
    // evaluator's target is every game it can be waiting for, as the two models
    // taking turns already keeps the device busy while one side selects.
    drop(handle_old);
    drop(handle_new);
    drop(results);

    let (outcome, evaluator_old, evaluator_new) = futures::executor::block_on(async {
      futures::join!(
        async {
          let outcome = pit_results(&params, results_receiver).await;
          decided.store(true, std::sync::atomic::Ordering::Relaxed);
          outcome
        },
        run_evaluator(
          &model_old,
          requests_old,
          params.parallel_games,
          params.pass_overhead,
          params.in_flight_passes
        ),
        run_evaluator(
          &model_new,
          requests_new,
          params.parallel_games,
          params.pass_overhead,
          params.in_flight_passes
        ),
      )
    });
    let games_results = workers
      .into_iter()
      .map(|worker| worker.join().map_err(|_| anyhow::anyhow!("a pit thread panicked")))
      .collect::<Vec<_>>();
    evaluator_old?;
    evaluator_new?;
    for result in games_results {
      result??;
    }

    // An outcome decided before the stop stands; a stop before it is no
    // rejection.
    Ok(if outcome? {
      ExitCode::SUCCESS
    } else if should_stop.load(std::sync::atomic::Ordering::Relaxed) {
      stopped("pit")
    } else {
      2.into()
    })
  })
}

fn count<R: Rng>(params: CountParams, rng: &mut R) -> Result<ExitCode> {
  let mut games = 0u32;
  let mut examples = 0u32;

  for path in params.games {
    for node in read_games(path)? {
      let node = node?;
      let field = from_sgf::<Field, _>(&node, rng).ok_or(anyhow::anyhow!("invalid sgf"))?;
      let visits = sgf_to_visits(&node, field.stride);
      let side_positions = sgf_to_side_positions(&node, field.stride);
      games += 1;
      examples += visits.iter().filter(|v| v.1 > 0.0).count() as u32;
      examples += side_positions.iter().filter(|side| side.visits.1 > 0.0).count() as u32;
    }
  }

  println!("Games: {games}; examples: {examples}");

  Ok(ExitCode::SUCCESS)
}

/// Recomputes the policy surprise (KL divergence from the model's raw policy
/// prior to the visit-count target) and the raw network value of every searched
/// position of a single game.
async fn recalc_game<N, M, R>(
  node: SgfNode<Prop>,
  model: &M,
  rng: &mut R,
) -> Result<(ExtendedField, Vec<Visits>, Vec<SidePosition>, i32)>
where
  N: Float + Sum,
  M: Model<N>,
  M::E: Debug,
  R: Rng,
{
  let field = from_sgf::<ExtendedField, _>(&node, rng).ok_or(anyhow::anyhow!("invalid sgf"))?;
  let stride = field.field().stride;
  let mut visits = sgf_to_visits(&node, stride);
  // Side positions weigh what their search does whatever their surprise, so
  // they are carried over as they are.
  let side_positions = sgf_to_side_positions(&node, stride);
  let komi_x_2 = node
    .properties
    .iter()
    .find_map(|prop| match prop {
      Prop::Unknown(name, values) if name == "KM" => values.first().map(|value| {
        let value = value.parse::<f32>().unwrap();
        (value * 2.0).round() as i32
      }),
      _ => None,
    })
    .unwrap_or(0);

  let width = field.field().width();
  let height = field.field().height();
  let moves: Vec<_> = field.field().colored_moves().collect();
  // Moves played before the first searched position (e.g. the opening).
  let initial_moves = moves.len() - visits.len();
  let zobrist = Arc::new(Zobrist::new(length(width, height) * 3, rng));

  let mut position_field = Field::new(width, height, zobrist);
  let mut placed = 0;

  // Cheap searches need the surprise too, since it decides whether they earn
  // training weight. The search value is left untouched: a single root
  // expansion cannot reproduce a search's estimate.
  for (i, current) in visits.iter_mut().enumerate() {
    let position = initial_moves + i;
    let player = moves[position].1;
    let komi_x_2 = if player == Player::Red { komi_x_2 } else { -komi_x_2 };

    for &(pos, player) in &moves[placed..position] {
      assert!(position_field.put_point(pos, player));
      position_field.update_grounded();
    }
    placed = position;

    // A single search step expands the root with the network, filling in the
    // raw child priors used to measure the surprise. The root goes to the net
    // under one random symmetry rather than the several self-play averages:
    // the recalculation is bound by the forward passes, so that makes it as
    // many times faster. The prior is noisier for it, but the policy surprise
    // only weighs a position against the others of its game, which share
    // whatever bias that brings. The raw value is noisier too, and the value
    // surprise also sets how much of its game's weight goes to the positions it
    // picks at all (see `Examples::add`), so that share can come out a little
    // higher for recalculated games than for freshly played ones.
    let mut search = Search::<N>::new(Params {
      root_symmetries: 1,
      ..Params::SELF_PLAY
    });
    search
      .mcgs(&mut position_field, player, model, komi_x_2, rng)
      .await
      .map_err(|e| anyhow::anyhow!("model failure: {:?}", e))?;
    let mut priors = vec![N::zero(); position_field.length()];
    search.root_priors(&mut priors);
    let target = current
      .0
      .iter()
      .map(|&(pos, weight)| (pos, N::from(weight).unwrap()))
      .collect::<Vec<_>>();
    current.2 = Search::policy_surprise(&target, &priors).to_f64().unwrap();
    current.4 = search.raw_winloss().to_f64().unwrap();
  }

  Ok((field, visits, side_positions, komi_x_2))
}

/// Recalculates games claimed from the shared `lines` of the game files, up to
/// `parallel` of them concurrently, creating a fresh model per game with
/// `new_model`.
///
/// One of these runs per thread, the way [`play_games`] does: rebuilding the
/// positions, expanding them and reading and writing the games is CPU work
/// that would leave the device waiting if a single thread did it for all the
/// games. A game is claimed as a line, so the lock on the reader only covers
/// decompressing it, and parsing it is left to the thread that claimed it. A
/// game is serialized and compressed before the lock on the output is taken,
/// so that one only keeps two writes from interleaving.
#[allow(clippy::too_many_arguments)]
async fn recalc_games<N, M, MF, R, I>(
  lines: &Mutex<I>,
  claimed: &AtomicUsize,
  parallel: usize,
  mut new_model: MF,
  rng: &mut R,
  should_stop: &AtomicBool,
  file: &Mutex<File>,
) -> Result<()>
where
  N: Float + Sum,
  M: Model<N>,
  M::E: Debug,
  MF: FnMut() -> M,
  R: Rng,
  I: Iterator<Item = Result<String>>,
{
  let games = iter::from_fn(|| {
    if should_stop.load(std::sync::atomic::Ordering::Relaxed) {
      return None;
    }
    let line = match lines.lock() {
      Ok(mut lines) => lines.next()?,
      Err(_) => Err(anyhow::anyhow!("the games reader lock is poisoned")),
    };
    claimed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(line)
  })
  .map(|line| {
    let mut rng = SmallRng::from_seed(rng.random());
    let model = new_model();
    async move {
      let mut frames = Vec::new();
      for node in parse_games(&line?)? {
        let (field, visits, side_positions, komi_x_2) = recalc_game(node, &model, &mut rng).await?;
        frames.extend(encode_game(&field, &visits, &side_positions, komi_x_2)?);
      }
      Ok::<_, Error>(frames)
    }
  });

  let mut games = futures::stream::iter(games).buffer_unordered(parallel);

  while let Some(frames) = games.next().await {
    let frames = frames?;
    let mut file = file
      .lock()
      .map_err(|_| anyhow::anyhow!("the games file lock is poisoned"))?;
    for frame in frames {
      file.write_all(&frame)?;
    }
    file.flush()?;
  }

  Ok(())
}

/// Recalculates every game of `params.games` across `params.threads` threads,
/// up to `params.parallel_games` of them concurrently.
fn recalc<R: Rng>(params: RecalcParams, device: Device, rng: &mut R, should_stop: Arc<AtomicBool>) -> Result<ExitCode> {
  // All the game files are opened up front, so an unreadable one fails before
  // any recalculation is done rather than hours into it.
  let lines = Mutex::new(
    params
      .games
      .iter()
      .map(read_game_lines)
      .collect::<Result<Vec<_>>>()?
      .into_iter()
      .flatten(),
  );
  let claimed = AtomicUsize::new(0);
  let file = Mutex::new(File::options().append(true).create(true).open(&params.games_new)?);
  // The concurrency budget is split between the threads, so more threads than
  // concurrent games would leave the extra ones with nothing to do.
  let threads = params.threads.clamp(1, params.parallel_games.max(1));
  log::info!(
    "Recalculating surprise on {} threads, {} games concurrent",
    threads,
    params.parallel_games
  );

  let model = BurnModel::load(&device, &params.model_config, params.model.clone())?;
  let predictor = Predictor { model, device };

  // All games share one evaluator: the single position each of them expands at
  // a time is merged into one large forward pass instead of being evaluated on
  // its own, which would leave the device almost entirely idle. Only this
  // thread ever touches the model.
  let (handle, requests) = batch_model::<f32>(predictor.predicts_uncertainty(), predictor.predicts_moves_left());

  std::thread::scope(|scope| -> Result<()> {
    let workers = (0..threads)
      .map(|i| {
        let mut shard_rng = SmallRng::from_seed(rng.random());
        let parallel = split(params.parallel_games, threads, i);
        let source = handle.source();
        let should_stop = should_stop.as_ref();
        let (lines, claimed, file) = (&lines, &claimed, &file);
        scope.spawn(move || {
          futures::executor::block_on(recalc_games(
            lines,
            claimed,
            parallel,
            || source.clone(),
            &mut shard_rng,
            should_stop,
            file,
          ))
        })
      })
      .collect::<Vec<_>>();
    // Every game's handle descends from a worker's source, so once the workers
    // are gone the channel closes and the evaluator returns.
    drop(handle);

    let evaluator_result = futures::executor::block_on(run_evaluator(
      &predictor,
      requests,
      params.parallel_games.div_ceil(2),
      params.pass_overhead,
      params.in_flight_passes,
    ));
    // Join before reporting either failure, so a panicking worker is never left
    // running past the end of the scope.
    let games_results = workers
      .into_iter()
      .map(|worker| {
        worker
          .join()
          .map_err(|_| anyhow::anyhow!("a surprise recalculation thread panicked"))
      })
      .collect::<Vec<_>>();
    evaluator_result?;
    for result in games_results {
      result??;
    }
    Ok(())
  })?;

  if should_stop.load(std::sync::atomic::Ordering::Relaxed) {
    return Ok(stopped(&format!(
      "surprise recalculation after {} games",
      claimed.load(std::sync::atomic::Ordering::Relaxed)
    )));
  }

  Ok(ExitCode::SUCCESS)
}

fn run(config: Config, action: Action, should_stop: Arc<AtomicBool>) -> Result<ExitCode> {
  let mut device = config.device;
  let evaluates_only = matches!(
    action,
    Action::Play(_) | Action::Pit(_) | Action::Recalc(_) | Action::Bench(_)
  );
  if config.half && evaluates_only {
    device.configure(DeviceConfig::default().float_dtype(FloatDType::F16))?;
  }
  let mut rng = config.seed.map_or_else(make_rng, SmallRng::seed_from_u64);

  match action {
    Action::Init(params) => init(params, device.autodiff()),
    Action::Play(params) => play(params, device, &mut rng, should_stop),
    Action::Train(params) => {
      let device = if params.gradient_checkpointing {
        device.autodiff().gradient_checkpointing()
      } else {
        device.autodiff()
      };
      train(params, device, &mut rng, should_stop)
    }
    Action::Pit(params) => pit(params, device, &mut rng, should_stop),
    Action::Count(params) => count(params, &mut rng),
    Action::Recalc(params) => recalc(params, device, &mut rng, should_stop),
    Action::Bench(params) => bench(params, device, &mut rng),
    Action::Devices => {
      list_devices();
      Ok(ExitCode::SUCCESS)
    }
  }
}

/// Measures how many positions per second the device evaluates when it is kept
/// busy, which is the ceiling for self-play: comparing it with the throughput
/// the evaluator logs during self-play tells how much of the device the search
/// actually uses.
fn bench<R: Rng>(params: BenchParams, device: Device, rng: &mut R) -> Result<ExitCode> {
  let model = match params.model {
    Some(path) => BurnModel::load(&device, &params.model_config, path)?,
    None => {
      let mut model = BurnModel::new(&device, &params.model_config);
      model.initialize(&device);
      model
    }
  };
  let predictor = Predictor { model, device };
  let (width, height) = (params.width as usize, params.height as usize);
  let in_flight_passes = params.in_flight_passes.max(1);

  for &batch_size in &params.batch_sizes {
    let inputs = Array4::from_shape_simple_fn((batch_size, CHANNELS, height, width), || rng.random::<f32>());
    let global = Array2::from_shape_simple_fn((batch_size, GLOBAL_FEATURES), || rng.random::<f32>());
    let optimism = Array1::zeros(batch_size);
    // The first passes of a shape are slow - kernels get compiled and tuned for
    // it - so they are run and dropped before measuring.
    let run = |seconds: f64| -> Result<(u64, f64)> {
      futures::executor::block_on(async {
        let start = std::time::Instant::now();
        let mut passes = 0;
        let mut in_flight = futures::stream::FuturesUnordered::new();
        loop {
          while in_flight.len() < in_flight_passes {
            in_flight.push(predictor.predict(inputs.clone(), global.clone(), optimism.clone()));
          }
          if let Some(result) = in_flight.next().await {
            result?;
            passes += 1;
          }
          if start.elapsed().as_secs_f64() >= seconds {
            while let Some(result) = in_flight.next().await {
              result?;
              passes += 1;
            }
            return Ok((passes, start.elapsed().as_secs_f64()));
          }
        }
      })
    };
    run(params.seconds)?;
    let (passes, elapsed) = run(params.seconds)?;
    log::info!(
      "Batch {}: {:.0} positions/s, {:.1} ms per pass",
      batch_size,
      (passes * batch_size as u64) as f64 / elapsed,
      1000.0 * elapsed / passes as f64,
    );
  }

  Ok(ExitCode::SUCCESS)
}

fn main() -> Result<ExitCode> {
  // The kernel compiler of some backends logs the IR of every kernel it compiles
  // at the info level - millions of lines, and time spent writing them.
  let env = env_logger::Env::default().filter_or("RUST_LOG", "info,pliron=warn");
  env_logger::Builder::from_env(env).init();

  let should_stop = Arc::new(AtomicBool::new(false));
  let should_stop_c = should_stop.clone();
  ctrlc::set_handler(move || {
    if should_stop_c.load(std::sync::atomic::Ordering::Relaxed) {
      log::info!("Stopping immediately");
      std::process::exit(1);
    }
    should_stop_c.store(true, std::sync::atomic::Ordering::Relaxed);
  })?;

  let (config, action) = cli_parse();

  run(config, action, should_stop)
}

#[cfg(test)]
mod tests {
  use super::swa_snapshot_due;
  use oppai_zero_burn::optimizer::{Lookahead, OptimizerConfig, OptimizerKind};

  // Exactly one snapshot for every multiple of the period, each at the end of
  // a lookahead cycle and less than a cycle after its multiple, wherever a
  // training happens to start or stop.
  #[test]
  fn swa_snapshots_follow_the_period_at_lookahead_ends() {
    let mut optimizer = OptimizerConfig::new(OptimizerKind::Sgd, 64);
    optimizer.lookahead = Some(Lookahead { steps: 6, alpha: 0.5 });
    let period = 1250;
    let snapshots = (1..10 * period + 6)
      .filter(|&steps| swa_snapshot_due(steps, period, &optimizer))
      .collect::<Vec<_>>();
    assert_eq!(snapshots.len(), 10);
    for (k, &steps) in snapshots.iter().enumerate() {
      assert!(steps.is_multiple_of(6));
      assert!(steps >= (k + 1) * period && steps < (k + 1) * period + 6, "{steps}");
    }

    // A period shorter than a cycle snapshots at every cycle's end.
    assert_eq!(
      (1..=60).filter(|&steps| swa_snapshot_due(steps, 4, &optimizer)).count(),
      10
    );

    // Without lookahead every multiple of the period is a snapshot.
    optimizer.lookahead = None;
    assert_eq!(
      (1..=100)
        .filter(|&steps| swa_snapshot_due(steps, 7, &optimizer))
        .collect::<Vec<_>>(),
      (1..=14).map(|k| k * 7).collect::<Vec<_>>()
    );
  }
}
