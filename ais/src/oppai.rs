use crate::{
  heuristic::Heuristic, initial::Initial, ladders::Ladders, minimax::Minimax, patterns::Patterns,
  time_limited_ai::TimeLimitedAI, uct::Uct, wide_minimax::WideMinimax, zero::Zero, zero::ZeroPolicy,
};
use either::Either;
use num_traits::Float;
use oppai_ai::{
  ai::AI,
  analysis::{Analysis, FlatAnalysis, SimpleAnalysis, SingleAnalysis},
};
use oppai_field::{
  field::{Field, length},
  player::Player,
};
use oppai_minimax::minimax::{Minimax as InnerMinimax, MinimaxConfig};
use oppai_patterns::patterns::Patterns as InnerPatterns;
use oppai_uct::uct::{UctConfig, UctRoot};
use oppai_wide_minimax::wide_minimax::{WideMinimax as InnerWideMinimax, WideMinimaxConfig};
use oppai_zero::{mcgs::PlaySelectionWeight, model::Model, zero::Zero as InnerZero};
use rand::{Rng, SeedableRng, distr::StandardUniform, prelude::Distribution};
use std::{
  convert::identity,
  fmt::{Debug, Display},
  iter::Sum,
  sync::Arc,
  time::Duration,
};
use strum::{EnumString, VariantNames};

#[derive(Clone, Copy, PartialEq, Eq, Debug, EnumString, VariantNames)]
pub enum Solver {
  Heuristic,
  Minimax,
  WideMinimax,
  Uct,
  Zero,
  ZeroPolicy,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Config {
  pub uct: UctConfig,
  pub minimax: MinimaxConfig,
  pub wide_minimax: WideMinimaxConfig,
  pub solver: Solver,
  pub ladders: bool,
  pub ladders_score_limit: u32,
  pub ladders_depth_limit: u32,
  pub ladders_time_limit: Duration,
  /// Komi multiplied by 2 from Red's perspective, used by the zero solvers.
  pub komi_x_2: i32,
}

impl Default for Config {
  fn default() -> Self {
    Self {
      uct: Default::default(),
      minimax: Default::default(),
      wide_minimax: Default::default(),
      solver: Solver::Uct,
      ladders: true,
      ladders_score_limit: 0,
      ladders_depth_limit: 0,
      ladders_time_limit: Duration::from_secs(1),
      komi_x_2: 0,
    }
  }
}

#[derive(Clone, Debug)]
pub struct InConfidence {
  pub minimax_depth: u32,
  pub wide_minimax_depth: u32,
  pub uct_iterations: u32,
  pub zero_iterations: u32,
}

type SolverAi<N, M> = Either<
  Either<Heuristic, Either<(Minimax, Heuristic), WideMinimax>>,
  Either<Uct, Either<Zero<N, M>, ZeroPolicy<N, M>>>,
>;

pub struct Oppai<N: Float + Sum + Display + Debug, M: Model<N>> {
  config: Config,
  initial: Initial,
  patterns: Patterns,
  ladders: Ladders,
  ai: SolverAi<N, M>,
}

type InnerAnalysis<N> = Either<
  SingleAnalysis<(), ()>,
  Either<
    FlatAnalysis<(), ()>,
    Either<
      SingleAnalysis<i32, ()>,
      Either<
        Either<
          SimpleAnalysis<i32, (), ()>,
          Either<Either<SingleAnalysis<i32, u32>, SimpleAnalysis<i32, (), ()>>, SingleAnalysis<i32, u32>>,
        >,
        Either<
          SimpleAnalysis<f64, f64, u32>,
          Either<SimpleAnalysis<PlaySelectionWeight<N>, N, u32>, SimpleAnalysis<N, N, ()>>,
        >,
      >,
    >,
  >,
>;

/// Flattens Zero's play selection weight into a single number, preserving its
/// ordering.
///
/// The weight is a two tier ordering: a child with a trustworthy LCB always
/// outranks a child that only has search weight to show for itself, and `Either`
/// orders `Left` before `Right` accordingly. The two tiers live on incomparable
/// scales - search weights are unbounded positives while LCBs sit around
/// `[-5, 1]` - so they are squashed monotonically into the disjoint intervals
/// `[-1, 0)` and `(0, 1)` instead of being emitted as is, which would rank every
/// searched child below every barely searched one.
pub(crate) fn zero_weight_to_f64<N: Float>(weight: PlaySelectionWeight<N>) -> f64 {
  match weight {
    Either::Left((search_weight, prior)) => -(1.0 + search_weight.to_f64().unwrap() + prior.to_f64().unwrap()).recip(),
    Either::Right(lcb) => {
      let lcb = lcb.to_f64().unwrap();
      0.5 + 0.5 * lcb / (1.0 + lcb.abs())
    }
  }
}

#[derive(Clone, PartialEq, PartialOrd)]
pub struct OppaiWeight<N: Float + Sum + Display + Debug + 'static>(<InnerAnalysis<N> as Analysis>::Weight);

impl<N: Float + Sum + Display + Debug + 'static> OppaiWeight<N> {
  pub fn to_f64(&self) -> Option<f64> {
    match self.0 {
      Either::Left(()) => None,
      Either::Right(Either::Left(())) => None,
      Either::Right(Either::Right(Either::Left(()))) => None,
      Either::Right(Either::Right(Either::Right(Either::Left(Either::Left(w))))) => Some(w as f64),
      Either::Right(Either::Right(Either::Right(Either::Left(Either::Right(Either::Left(Either::Left(()))))))) => None,
      Either::Right(Either::Right(Either::Right(Either::Left(Either::Right(Either::Left(Either::Right(w))))))) => {
        Some(w as f64)
      }
      Either::Right(Either::Right(Either::Right(Either::Left(Either::Right(Either::Right(())))))) => None,
      Either::Right(Either::Right(Either::Right(Either::Right(Either::Left(w))))) => Some(w),
      Either::Right(Either::Right(Either::Right(Either::Right(Either::Right(Either::Left(w)))))) => {
        Some(zero_weight_to_f64(w))
      }
      Either::Right(Either::Right(Either::Right(Either::Right(Either::Right(Either::Right(w)))))) => w.to_f64(),
    }
  }
}

#[derive(Clone, PartialEq, PartialOrd)]
pub struct OppaiEstimation<N: Float + Sum + Display + Debug + 'static>(<InnerAnalysis<N> as Analysis>::Estimation);

impl<N: Float + Sum + Display + Debug + 'static> OppaiEstimation<N> {
  pub fn to_f64(&self) -> Option<f64> {
    match self.0 {
      Either::Left(()) => None,
      Either::Right(Either::Left(())) => None,
      Either::Right(Either::Right(Either::Left(e))) => Some(e as f64),
      Either::Right(Either::Right(Either::Right(Either::Left(Either::Left(()))))) => None,
      Either::Right(Either::Right(Either::Right(Either::Left(Either::Right(Either::Left(Either::Left(e))))))) => {
        Some(e as f64)
      }
      Either::Right(Either::Right(Either::Right(Either::Left(Either::Right(Either::Left(Either::Right(()))))))) => None,
      Either::Right(Either::Right(Either::Right(Either::Left(Either::Right(Either::Right(e)))))) => Some(e as f64),
      Either::Right(Either::Right(Either::Right(Either::Right(Either::Left(e))))) => Some(e),
      Either::Right(Either::Right(Either::Right(Either::Right(Either::Right(Either::Left(e)))))) => e.to_f64(),
      Either::Right(Either::Right(Either::Right(Either::Right(Either::Right(Either::Right(e)))))) => e.to_f64(),
    }
  }
}

#[derive(Clone, PartialEq, PartialOrd)]
pub struct OppaiConfidence<N: Float + Sum + Display + Debug + 'static>(<InnerAnalysis<N> as Analysis>::Confidence);

impl<N: Float + Sum + Display + Debug + 'static> OppaiConfidence<N> {
  pub fn to_f64(&self) -> Option<f64> {
    match self.0 {
      Either::Left(()) => None,
      Either::Right(Either::Left(())) => None,
      Either::Right(Either::Right(Either::Left(()))) => None,
      Either::Right(Either::Right(Either::Right(Either::Left(Either::Left(()))))) => None,
      Either::Right(Either::Right(Either::Right(Either::Left(Either::Right(Either::Left(Either::Left(c))))))) => {
        Some(c as f64)
      }
      Either::Right(Either::Right(Either::Right(Either::Left(Either::Right(Either::Left(Either::Right(()))))))) => None,
      Either::Right(Either::Right(Either::Right(Either::Left(Either::Right(Either::Right(c)))))) => Some(c as f64),
      Either::Right(Either::Right(Either::Right(Either::Right(Either::Left(c))))) => Some(c as f64),
      Either::Right(Either::Right(Either::Right(Either::Right(Either::Right(Either::Left(c)))))) => Some(c as f64),
      Either::Right(Either::Right(Either::Right(Either::Right(Either::Right(Either::Right(())))))) => None,
    }
  }
}

pub struct OppaiAnalysis<N: Float + Sum + Display + Debug + 'static>(InnerAnalysis<N>);

impl<N: Float + Sum + Display + Debug + 'static> Analysis for OppaiAnalysis<N> {
  type Weight = OppaiWeight<N>;
  type Estimation = OppaiEstimation<N>;
  type Confidence = OppaiConfidence<N>;

  fn moves(&self) -> impl Iterator<Item = (oppai_field::field::Pos, Self::Weight)> {
    self.0.moves().map(|(pos, weight)| (pos, OppaiWeight(weight)))
  }

  fn estimation(&self) -> Self::Estimation {
    OppaiEstimation(self.0.estimation())
  }

  fn confidence(&self) -> Self::Confidence {
    OppaiConfidence(self.0.confidence())
  }

  fn origin(&self) -> std::any::TypeId {
    self.0.origin()
  }
}

impl<N: Float + Sum + Display + Debug + 'static, M: Model<N> + 'static> AI for Oppai<N, M> {
  type Analysis = OppaiAnalysis<N>;
  type Confidence = InConfidence;

  async fn analyze<S, R, SS>(
    &mut self,
    rng: &mut R,
    field: &mut Field,
    player: Player,
    confidence: Option<Self::Confidence>,
    should_stop: &SS,
  ) -> Self::Analysis
  where
    R: Rng + SeedableRng<Seed = S> + Send,
    StandardUniform: Distribution<S>,
    SS: Fn() -> bool + Sync,
  {
    let ai = &mut self.ai;
    let ai = if self.config.ladders {
      Either::Left((TimeLimitedAI(self.config.ladders_time_limit, self.ladders), ai))
    } else {
      Either::Right(ai)
    }
    .map(|a| a.either(identity, Either::Right), |c| (((), c), c));
    let ai = (&mut self.patterns, ai);
    let mut ai = (self.initial, ai);

    let confidence = confidence.map(|confidence| {
      (
        (),
        (
          (),
          (
            ((), ((confidence.minimax_depth, ()), confidence.wide_minimax_depth)),
            (confidence.uct_iterations, (confidence.zero_iterations, ())),
          ),
        ),
      )
    });

    OppaiAnalysis(ai.analyze(rng, field, player, confidence, should_stop).await)
  }
}

impl<N: Float + Sum + Display + Debug + 'static, M: Model<N> + 'static> Oppai<N, M> {
  pub fn new(width: u32, height: u32, config: Config, patterns: Arc<InnerPatterns>, model: M) -> Self {
    let ai = match config.solver {
      Solver::Heuristic => Either::Left(Either::Left(Heuristic)),
      Solver::Minimax => Either::Left(Either::Right(Either::Left((
        Minimax(InnerMinimax::new(config.minimax.clone())),
        Heuristic,
      )))),
      Solver::WideMinimax => Either::Left(Either::Right(Either::Right(WideMinimax(InnerWideMinimax::new(
        config.wide_minimax.clone(),
      ))))),
      Solver::Uct => Either::Right(Either::Left(Uct(UctRoot::new(
        config.uct.clone(),
        length(width, height),
      )))),
      Solver::Zero => Either::Right(Either::Right(Either::Left(Zero(InnerZero::new(
        model,
        config.komi_x_2,
      ))))),
      Solver::ZeroPolicy => Either::Right(Either::Right(Either::Right(ZeroPolicy::new(model, config.komi_x_2)))),
    };
    Oppai {
      config,
      initial: Initial,
      patterns: Patterns(patterns),
      ladders: Ladders,
      ai,
    }
  }

  // pub fn weight_descr(weight: <<Self as AI>::Analysis as Analysis>::Weight) -> (String, f32) {
  //   todo!()
  // }

  // pub fn estimation_descr(weight: <<Self as AI>::Analysis as Analysis>::Estimation) -> String {
  //   todo!()
  // }

  // pub fn confidence_descr(weight: <<Self as AI>::Analysis as Analysis>::Confidence) -> String {
  //   todo!()
  // }

  // pub fn origin_descr(origin: TypeId) -> String {
  //   todo!()
  // }
}
