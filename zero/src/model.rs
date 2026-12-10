use either::Either;
use ndarray::{Array, Array1, Array2, Array3, Array4, Axis};
use num_traits::Float;

/// The number of value columns [`Model::predict`] returns.
pub const VALUE_COLUMNS: usize = 6;

#[allow(async_fn_in_trait)]
pub trait Model<N: Float> {
  type E;

  /// Whether the third value column holds a real predicted error.
  ///
  /// A model without that head leaves the column at zero, and zero is not a
  /// neutral value there: it claims the evaluation is perfectly certain, which
  /// earns the largest weight the search hands out, not an average one. Such a
  /// model says so here instead and has all of its evaluations count equally.
  fn predicts_uncertainty(&self) -> bool {
    true
  }

  /// Whether the sixth value column holds a real prediction of the moves left.
  ///
  /// No constant there is neutral: the search compares the game lengths it
  /// implies along lines of different depth, so a model without that head
  /// says so here, and the search leaves the lengths out. Off unless a model
  /// opts in.
  fn predicts_moves_left(&self) -> bool {
    false
  }

  /// Returns the policies and the values for a batch of positions. The values
  /// have [`VALUE_COLUMNS`] columns: the win and loss probabilities, the
  /// predicted short-term error (standard deviation) of the value - how
  /// uncertain the value estimate is - the predicted score of the position in
  /// points, and the probability that the game ends with the lead, komi
  /// included, exactly 0 - a draw, under a whole komi. A model with no error
  /// estimate to offer leaves the third at 0 and reports
  /// [`Model::predicts_uncertainty`] as false; one with no score estimate
  /// leaves the fourth at 0, which unlike the error column is neutral there -
  /// the search's score estimates, and with them the per-move q score targets,
  /// which only a model that does estimate scores ever trains on, just stay
  /// at zero. The fifth at 0 is neutral too: the search then never takes a
  /// position for a settled draw. The sixth is the moves left until the end of
  /// the game, in typical games of the board - see
  /// [`crate::game_length::typical_game_length`] - and only read when
  /// [`Model::predicts_moves_left`] says so.
  ///
  /// `optimism` carries one weight per position, in `[0, 1]`: how far that
  /// position's policy is moved from the trained one towards the optimistic
  /// policy, the head trained on the same target but only on the positions that
  /// turned out better in the short term than the net expected. The two are
  /// interpolated in logit space, so `0` returns the policy as trained and `1`
  /// returns the optimistic policy; a model without that head ignores the
  /// weights entirely.
  ///
  /// Taken by shared reference so that several predictions can be in flight at
  /// once: a forward pass needs nothing exclusive of the model, and a batching
  /// evaluator wants to prepare one batch while another is still on the device,
  /// which needs both futures to hold the model. A model with state of its own
  /// keeps it behind a lock.
  async fn predict(
    &self,
    inputs: Array4<N>,
    global: Array2<N>,
    optimism: Array1<N>,
  ) -> Result<(Array3<N>, Array2<N>), Self::E>;
}

pub trait TrainableModel<N: Float>: Model<N> + Sized {
  type TE: From<Self::E>;

  #[allow(clippy::too_many_arguments)]
  fn train(
    self,
    inputs: Array4<N>,
    global: Array2<N>,
    policies: Array3<N>,
    opponent_policies: Array3<N>,
    values: Array2<N>,
    td_values: Array3<N>,
    td_scores: Array2<N>,
    scores: Array2<N>,
    captured: Array4<N>,
    grounded: Array4<N>,
    future: Array4<N>,
    moves_left: Array1<N>,
    q_values: Array4<N>,
    outcome_weights: Array1<N>,
    learning_rate: f64,
  ) -> Result<Self, Self::TE>;
}

impl<T, E, N: Float> Model<N> for T
where
  T: Fn(Array4<N>, Array2<N>, Array1<N>) -> Result<(Array3<N>, Array2<N>), E>,
{
  type E = E;

  async fn predict(
    &self,
    inputs: Array4<N>,
    global: Array2<N>,
    optimism: Array1<N>,
  ) -> Result<(Array3<N>, Array2<N>), Self::E> {
    self(inputs, global, optimism)
  }
}

impl<N: Float> Model<N> for () {
  type E = ();

  fn predicts_uncertainty(&self) -> bool {
    false
  }

  async fn predict(&self, inputs: Array4<N>, _: Array2<N>, _: Array1<N>) -> Result<(Array3<N>, Array2<N>), Self::E> {
    let batch_size = inputs.len_of(Axis(0));
    let height = inputs.len_of(Axis(2));
    let width = inputs.len_of(Axis(3));
    let policy = N::one() / N::from(width * height).unwrap();
    let policies = Array::from_elem((batch_size, height, width), policy);
    let mut values = Array::zeros((batch_size, VALUE_COLUMNS));
    values
      .slice_mut(ndarray::s![.., 0..2])
      .fill(N::one() / (N::one() + N::one()));
    Ok((policies, values))
  }
}

impl<N: Float, A: Model<N>, B: Model<N>> Model<N> for Either<A, B> {
  type E = Either<A::E, B::E>;

  fn predicts_uncertainty(&self) -> bool {
    match self {
      Either::Left(a) => a.predicts_uncertainty(),
      Either::Right(b) => b.predicts_uncertainty(),
    }
  }

  fn predicts_moves_left(&self) -> bool {
    match self {
      Either::Left(a) => a.predicts_moves_left(),
      Either::Right(b) => b.predicts_moves_left(),
    }
  }

  async fn predict(
    &self,
    inputs: Array4<N>,
    global: Array2<N>,
    optimism: Array1<N>,
  ) -> Result<(Array3<N>, Array2<N>), Self::E> {
    match self {
      Either::Left(a) => a.predict(inputs, global, optimism).await.map_err(Either::Left),
      Either::Right(b) => b.predict(inputs, global, optimism).await.map_err(Either::Right),
    }
  }
}
