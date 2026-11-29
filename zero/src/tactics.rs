//! Tactical features of a position: what the dots of either player can
//! capture within a move or two.
//!
//! Whether a dot captures depends on a closed loop around the enemy's dots,
//! which can run across much of the board. A network sees that only as far as
//! its layers reach, and only approximately, so the cells where a capture is
//! possible are given to it directly, and so are the cells the capture takes:
//! those lie inside the loop, possibly far from the cell that closes it.
//! Ladders, chases where every move threatens a capture, run further still,
//! so the moves that start one are given as well.
//!
//! The meaning of every plane is fixed once a network has been trained on it.
//! A new tactical feature becomes a plane of its own rather than a change to
//! what an existing plane marks.

use oppai_common::trajectory::{Trajectory, build_trajectories};
use oppai_field::field::{Field, Pos};
use oppai_field::player::Player;
use oppai_ladders::ladders::ladder_starts;

/// The number of planes marking the cells where a player captures, the first
/// of the planes [`Tactics`] provides.
pub const CAPTURE_CHANNELS: usize = 4;

/// The index of the first of the ladder planes among the planes [`Tactics`]
/// provides.
pub const LADDER_PLANE: usize = 2 * CAPTURE_CHANNELS;

/// The number of planes marking ladders.
pub const LADDER_CHANNELS: usize = 2;

/// The number of input planes [`Tactics`] provides, see [`Tactics::plane`]:
/// the cells where a player captures, then the cells those captures take,
/// then the ladders.
pub const TACTICAL_CHANNELS: usize = LADDER_PLANE + LADDER_CHANNELS;

/// The longest trajectory the planes mark.
const MAX_LENGTH: u32 = 2;

/// For every cell of a field, the tactical planes it is marked in, as bits:
///
/// 0. the player to move captures with a dot here;
/// 1. the opponent captures with a dot here;
/// 2. the cell is one of two where the player to move captures with a dot in
///    each;
/// 3. the same for the opponent;
/// 4. to 7. the cells the captures of planes 0 to 3 take: plane `k + 4` marks
///    every cell that some capture of plane `k` makes its player's, other than
///    the capturing dots themselves. These are the enemy's dots, the empty
///    cells enclosed with them, and the player's own dots that the enemy had
///    captured and the capture frees. Planes 5 and 7 so mark the dots of the
///    player to move that are at risk;
/// 8. the player to move starts a ladder with a dot here: the dot is one of a
///    pair of plane 2, and after it the opponent can't prevent losing some of
///    its dots, see [`ladder_starts`]. Which ones is the opponent's choice, so
///    no plane marks them: in a fork it saves the larger of the threatened
///    groups, and a chase can end in a capture away from the pair it started
///    with;
/// 9. the same for the opponent.
///
/// The sets of cells are the trajectories of length 1 and 2 of
/// [`build_trajectories`]: the cells where a player's dots capture, every one
/// of them needed, so that a pair is never one capturing cell next to one that
/// does not matter. A pair whose second dot captures alone too, and more with
/// the first, is still listed.
#[derive(Clone, PartialEq, Debug)]
pub struct Tactics {
  planes: Vec<u16>,
}

impl Tactics {
  /// The tactical planes of `field` with `player` to move. The trajectories
  /// are built, their captures found and the ladders solved by playing and
  /// undoing moves, so `field` is left as it was.
  pub fn new(field: &mut Field, player: Player) -> Self {
    let mut planes = vec![0; field.length()];
    let mut empty_board = vec![0; field.length()];
    let players = [player, player.next()];
    let trajectories: [Vec<Trajectory<2>>; 2] =
      players.map(|player| build_trajectories(field, player, MAX_LENGTH, &mut empty_board, &|| false));
    for (i, player) in players.into_iter().enumerate() {
      let counters: Vec<Pos> = trajectories[1 - i]
        .iter()
        .filter(|trajectory| trajectory.points.len() == 1)
        .map(|trajectory| trajectory.points[0])
        .collect();
      for pos in ladder_starts(field, player, &trajectories[i], &counters, &|| false) {
        planes[pos] |= 1 << (LADDER_PLANE + i);
      }
      for trajectory in &trajectories[i] {
        let plane = (trajectory.points.len() - 1) * 2 + i;
        for &pos in &trajectory.points {
          planes[pos] |= 1 << plane;
        }
        mark_taken(
          field,
          player,
          &trajectory.points,
          &mut planes,
          1 << (plane + CAPTURE_CHANNELS),
        );
      }
    }
    Tactics { planes }
  }

  /// Whether `pos` is marked in the plane with the index `plane`, which is
  /// less than [`TACTICAL_CHANNELS`].
  #[inline]
  pub fn plane(&self, plane: usize, pos: Pos) -> bool {
    self.planes[pos] & (1 << plane) != 0
  }
}

/// Sets `bits` in `planes` for the cells that putting the dots of `player` at
/// `points` makes its own, other than `points` themselves, and undoes the
/// moves. Only the cells a move changes can change their owner, and the move
/// records each with its value from before. A move of `player` only ever
/// moves cells towards it: it captures the enemy's dots and empty cells, frees
/// its own dots and binds its ring. So a cell owned by `player` after a move is
/// taken by it if any value it had before is not, and the second move of a
/// pair finds the first dot already owned.
fn mark_taken(field: &mut Field, player: Player, points: &[Pos], planes: &mut [u16], bits: u16) {
  let mut put = 0;
  for &pos in points {
    if !field.put_point(pos, player) {
      break;
    }
    put += 1;
    for (changed, old) in field.last_cell_changes() {
      if changed != pos && !old.is_owner(player) && field.cell(changed).is_owner(player) {
        planes[changed] |= bits;
      }
    }
  }
  for _ in 0..put {
    field.undo();
  }
}
