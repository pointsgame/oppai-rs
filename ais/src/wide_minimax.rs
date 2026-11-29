use oppai_ai::{ai::AI, analysis::SingleAnalysis};
use oppai_field::{field::Field, player::Player};
use oppai_wide_minimax::wide_minimax::WideMinimax as InnerWideMinimax;
use std::any::TypeId;

pub struct WideMinimax(pub InnerWideMinimax);

impl AI for WideMinimax {
  type Analysis = SingleAnalysis<i32, u32>;
  type Confidence = u32;

  async fn analyze<S, R, SS>(
    &mut self,
    _: &mut R,
    field: &mut Field,
    player: Player,
    confidence: Option<Self::Confidence>,
    should_stop: &SS,
  ) -> Self::Analysis
  where
    SS: Fn() -> bool + Sync,
  {
    let (best_move, estimation, confidence) =
      self
        .0
        .search(field, player, confidence.map(|depth| depth.max(1)), should_stop);
    SingleAnalysis {
      best_move,
      estimation,
      confidence,
      origin: TypeId::of::<Self>(),
    }
  }
}
