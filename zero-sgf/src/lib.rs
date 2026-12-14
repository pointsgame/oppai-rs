use oppai_field::{
  field::{Pos, to_pos, to_x, to_y},
  player::Player,
};
use oppai_sgf::{from_coordinate, to_coordinate};
use oppai_zero::episode::{SidePosition, Visits};
use sgf_parse::{SgfNode, unknown_game::Prop};

/// The two letters of a position.
fn coordinates(stride: u32, pos: Pos) -> String {
  format!(
    "{}{}",
    from_coordinate(to_x(stride, pos) as u8) as char,
    from_coordinate(to_y(stride, pos) as u8) as char,
  )
}

/// The position the first two letters of `s` name.
fn parse_coordinates(stride: u32, s: &str) -> Pos {
  let x = to_coordinate(s.as_bytes()[0]) as u32;
  let y = to_coordinate(s.as_bytes()[1]) as u32;
  to_pos(stride, x, y)
}

/// Significant digits kept for weights and surprises. They scale the policy
/// target and the sample weights, where a relative error of at most 0.5% is
/// far below the noise of the searches they come from.
const SIGNIFICANT_DIGITS: i32 = 3;

/// Decimals kept for values in `[-1, 1]`, which are stored as `atanh`, see
/// [`format_value`].
const VALUE_DECIMALS: usize = 3;

/// Decimals kept for scores, in points.
const SCORE_DECIMALS: usize = 1;

/// The `atanh` a value of exactly ±1 is stored as. `tanh` of it is 1 to within
/// 4e-9.
const VALUE_ATANH_LIMIT: f64 = 10.0;

/// A decimal with trailing zeros and the zero before the point dropped, which
/// both parse back the same: `0.250` as `.25`, `-0.5` as `-.5`, `2.0` as `2`.
fn trim_decimal(mut s: String) -> String {
  if s.contains('.') {
    s.truncate(s.trim_end_matches('0').trim_end_matches('.').len());
  }
  if s.starts_with("0.") {
    s.remove(0);
  } else if s.starts_with("-0.") {
    s.remove(1);
  }
  match s.as_str() {
    "" | "-" | "-0" => "0".into(),
    _ => s,
  }
}

/// `x` with `decimals` decimals at most.
fn format_fixed(x: f64, decimals: usize) -> String {
  trim_decimal(format!("{x:.decimals$}"))
}

/// `x` rounded to [`SIGNIFICANT_DIGITS`] significant digits, without an
/// exponent: whole numbers of up to that many digits stay exact.
fn format_significant(x: f64) -> String {
  if x == 0.0 || !x.is_finite() {
    return x.to_string();
  }
  let decimals = SIGNIFICANT_DIGITS - 1 - x.abs().log10().floor() as i32;
  if decimals > 0 {
    format_fixed(x, decimals as usize)
  } else {
    let unit = 10f64.powi(-decimals);
    format!("{:.0}", (x / unit).round() * unit)
  }
}

/// A value in `[-1, 1]` stored as its `atanh` with [`VALUE_DECIMALS`]
/// decimals. `atanh(v)` is half the logit of the win probability `(1 + v) / 2`,
/// so the rounding is the same in logit terms everywhere - at most 0.001 -
/// where fixed decimals of `v` itself would lose the values near ±1 that a lot
/// of the q values of decided positions are, and which the cross-entropy and
/// the value surprise are sensitive to.
fn format_value(value: f64) -> String {
  format_fixed(
    value.atanh().clamp(-VALUE_ATANH_LIMIT, VALUE_ATANH_LIMIT),
    VALUE_DECIMALS,
  )
}

/// A value stored by [`format_value`].
fn parse_value(s: &str) -> f64 {
  s.parse::<f64>().unwrap().tanh()
}

/// The properties recording a search: `ZR` with the training weight, the
/// surprise, the values and the search weights, and `ZQ` with the per-move q
/// values when there are any.
fn visits_properties(visits: &Visits, stride: u32) -> Vec<Prop> {
  let Visits(weights, target_weight, surprise, value, raw_value, q_values) = visits;
  let mut properties = vec![Prop::Unknown(
    "ZR".into(),
    [
      format_significant(*target_weight),
      format_significant(*surprise),
      format_value(*value),
      format_value(*raw_value),
    ]
    .into_iter()
    .chain(
      weights
        .iter()
        .map(|&(pos, weight)| format!("{}{}", coordinates(stride, pos), format_significant(weight))),
    )
    .collect(),
  )];

  // The per-move q values go into a property of their own rather than the ZR
  // entries, so the absence stays distinguishable from a search with no
  // explored children.
  if !q_values.is_empty() {
    properties.push(Prop::Unknown(
      "ZQ".into(),
      q_values
        .iter()
        .map(|&(pos, weight, q, score)| {
          format!(
            "{}{}:{}:{}",
            coordinates(stride, pos),
            format_significant(weight),
            format_value(q),
            format_fixed(score, SCORE_DECIMALS),
          )
        })
        .collect(),
    ));
  }

  properties
}

/// The search recorded on a node, if there is one.
fn node_visits(node: &SgfNode<Prop>, stride: u32) -> Option<Visits> {
  let visits = match node.get_property("ZR") {
    Some(Prop::Unknown(_, visits)) => visits,
    _ => return None,
  };
  let target_weight = visits[0].parse().unwrap();
  let surprise = visits[1].parse().unwrap();
  let value = parse_value(&visits[2]);
  let raw_value = parse_value(&visits[3]);
  let q_values = match node.get_property("ZQ") {
    Some(Prop::Unknown(_, entries)) => entries
      .iter()
      .map(|s| {
        let mut parts = s[2..].split(':');
        let mut next = || parts.next().unwrap();
        (
          parse_coordinates(stride, s),
          next().parse().unwrap(),
          parse_value(next()),
          next().parse().unwrap(),
        )
      })
      .collect(),
    _ => Vec::new(),
  };
  Some(Visits(
    visits[4..]
      .iter()
      .map(|s| (parse_coordinates(stride, s), s[2..].parse().unwrap()))
      .collect(),
    target_weight,
    surprise,
    value,
    raw_value,
    q_values,
  ))
}

/// The property of a move.
fn move_property(stride: u32, player: Player, pos: Pos) -> Prop {
  match player {
    Player::Red => Prop::W(coordinates(stride, pos)),
    Player::Black => Prop::B(coordinates(stride, pos)),
  }
}

/// The move of a node, if it has one. A move may carry the chains it
/// surrounds after its coordinates, which say nothing about the move itself.
fn node_move(node: &SgfNode<Prop>, stride: u32) -> Option<(Player, Pos)> {
  node.properties.iter().find_map(|property| match property {
    Prop::B(s) if s.len() >= 2 => Some((Player::Black, parse_coordinates(stride, s))),
    Prop::W(s) if s.len() >= 2 => Some((Player::Red, parse_coordinates(stride, s))),
    _ => None,
  })
}

pub fn visits_to_sgf(mut node: &mut SgfNode<Prop>, visits: &[Visits], stride: u32, moves_count: usize) {
  for _ in 0..moves_count - visits.len() {
    node = &mut node.children[0];
  }

  for visits in visits {
    node = &mut node.children[0];
    node.properties.extend(visits_properties(visits, stride));
  }
}

pub fn sgf_to_visits(node: &SgfNode<Prop>, stride: u32) -> Vec<Visits> {
  node
    .main_variation()
    .filter_map(|node| node_visits(node, stride))
    .collect()
}

/// Records side positions as variations of the game `root` holds as its main
/// line: each side line branches off the main line where it does in the game,
/// and its search goes onto the node of its last move - the move that search
/// chose, the way a search of the main line goes onto the move it chose.
///
/// Side lines starting the same way share their nodes, so a side line that went
/// on after its first search runs through the node holding that search. Two
/// side lines ending at the very same node would be two searches of one
/// position, and only the first is kept.
pub fn side_positions_to_sgf(root: &mut SgfNode<Prop>, side_positions: &[SidePosition], stride: u32) {
  for side in side_positions {
    let mut node = &mut *root;
    for _ in 0..side.branch {
      node = &mut node.children[0];
    }
    let mut player = side.player;
    for &pos in &side.moves {
      // The main line stays the first child, which is what reading the game
      // follows.
      let index = match node
        .children
        .iter()
        .position(|child| node_move(child, stride) == Some((player, pos)))
      {
        Some(index) => index,
        None => {
          node.children.push(SgfNode::new(
            vec![move_property(stride, player, pos)],
            Vec::new(),
            false,
          ));
          node.children.len() - 1
        }
      };
      node = &mut node.children[index];
      player = player.next();
    }
    if node.get_property("ZR").is_none() {
      node.properties.extend(visits_properties(&side.visits, stride));
    }
  }
}

/// The side positions recorded as variations of the game `root` holds as its
/// main line, see [`side_positions_to_sgf`].
pub fn sgf_to_side_positions(root: &SgfNode<Prop>, stride: u32) -> Vec<SidePosition> {
  fn collect(
    node: &SgfNode<Prop>,
    stride: u32,
    branch: usize,
    moves: &mut Vec<(Player, Pos)>,
    side_positions: &mut Vec<SidePosition>,
  ) {
    let Some(colored_move) = node_move(node, stride) else {
      return;
    };
    moves.push(colored_move);
    if let Some(visits) = node_visits(node, stride) {
      side_positions.push(SidePosition {
        branch,
        player: moves[0].0,
        moves: moves.iter().map(|&(_, pos)| pos).collect(),
        visits,
      });
    }
    for child in &node.children {
      collect(child, stride, branch, moves, side_positions);
    }
    moves.pop();
  }

  let mut side_positions = Vec::new();
  let mut node = root;
  // The root holds no move, so the node `branch` steps down the main line
  // follows the game's first `branch` moves.
  let mut branch = 0;
  loop {
    for child in node.children.iter().skip(1) {
      collect(child, stride, branch, &mut Vec::new(), &mut side_positions);
    }
    match node.children.first() {
      Some(child) => node = child,
      None => break,
    }
    branch += 1;
  }
  side_positions
}

#[cfg(test)]
mod tests {
  use oppai_field::{any_field::AnyField, construct_field::construct_field, extended_field::ExtendedField};
  use oppai_sgf::to_sgf;
  use oppai_zero::episode::{SidePosition, Visits};
  use rand::SeedableRng;
  use rand_xoshiro::Xoshiro256PlusPlus;
  use sgf_parse::unknown_game::Prop;

  use super::{
    SCORE_DECIMALS, format_fixed, format_significant, format_value, parse_value, sgf_to_side_positions, sgf_to_visits,
    side_positions_to_sgf, visits_to_sgf,
  };

  const SEED: u64 = 7;

  /// A value on the grid [`format_value`] stores, so that it loads back
  /// exactly.
  fn value(atanh: f64) -> f64 {
    atanh.tanh()
  }

  #[test]
  fn save_load_visits() {
    env_logger::try_init().ok();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
    let field: ExtendedField = construct_field(
      &mut rng,
      "
      ....
      .aB.
      .Dc.
      ....
      ",
    )
    .into();
    let visits = vec![Visits(
      vec![
        (field.field().to_pos(0, 0), 1.5),
        (field.field().to_pos(0, 1), 2.25),
        (field.field().to_pos(2, 0), 24.0),
      ],
      1.0,
      0.625,
      value(0.25),
      value(-0.125),
      vec![
        (field.field().to_pos(0, 0), 1.5, value(0.5), 3.5),
        (field.field().to_pos(2, 0), 24.0, value(-4.75), -1.5),
      ],
    )];
    let mut node = to_sgf(&field).unwrap();
    visits_to_sgf(&mut node, &visits, field.field().stride, field.field().moves_count());
    let sgf_visits = sgf_to_visits(&node, field.field().stride);
    assert_eq!(sgf_visits, visits);
  }

  /// Whole weights serialize without a decimal point, and a search without q
  /// values writes no `ZQ` property at all.
  #[test]
  fn save_load_visits_with_whole_weights() {
    env_logger::try_init().ok();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
    let field: ExtendedField = construct_field(
      &mut rng,
      "
      ....
      .aB.
      .Dc.
      ....
      ",
    )
    .into();
    let stride = field.field().stride;
    let integer = vec![Visits(
      vec![
        (field.field().to_pos(0, 0), 1.0),
        (field.field().to_pos(0, 1), 2.0),
        (field.field().to_pos(2, 0), 3.0),
      ],
      1.0,
      0.625,
      value(0.25),
      value(-0.125),
      Vec::new(),
    )];
    let mut node = to_sgf(&field).unwrap();
    visits_to_sgf(&mut node, &integer, stride, field.field().moves_count());
    let property = node
      .main_variation()
      .flat_map(|node| node.get_property("ZR"))
      .next()
      .unwrap();
    let Prop::Unknown(_, values) = property else {
      panic!("expected an unknown ZR property");
    };
    assert_eq!(values, &["1", ".625", ".25", "-.125", "aa1", "ab2", "ca3"]);
    assert!(node.main_variation().all(|node| node.get_property("ZQ").is_none()));
    assert_eq!(sgf_to_visits(&node, stride), integer);
  }

  #[test]
  fn significant_digits() {
    for (x, s) in [
      (0.0, "0"),
      (1.0, "1"),
      (24.0, "24"),
      (797.3308715820313, "797"),
      (1234.5, "1230"),
      (99960.0, "100000"),
      (0.24903550744056702, ".249"),
      (9.996, "10"),
      (2.25, "2.25"),
      (0.000123456, ".000123"),
      (-0.625, "-.625"),
    ] {
      assert_eq!(format_significant(x), s, "{x}");
    }
  }

  #[test]
  fn fixed_decimals() {
    for (x, s) in [
      (3.460986614227295, "3.5"),
      (-2.7421875, "-2.7"),
      (-0.04, "0"),
      (0.06, ".1"),
      (-0.5, "-.5"),
      (12.0, "12"),
    ] {
      assert_eq!(format_fixed(x, SCORE_DECIMALS), s, "{x}");
    }
  }

  /// Values are stored as `atanh` with 3 decimals, so their logit - twice
  /// that - is within 0.001 of the original however close to ±1 the value is.
  #[test]
  fn values_keep_their_logit() {
    for v in [
      0.0,
      0.3,
      -0.8386,
      0.977817952632904,
      -0.9978,
      0.99978,
      0.999978,
      -0.99999994,
    ] {
      let s = format_value(v);
      let loaded = parse_value(&s);
      assert!(
        (2.0 * loaded.atanh() - 2.0 * f64::atanh(v)).abs() <= 0.001 + 1e-9,
        "{v} stored as {s} loads as {loaded}"
      );
    }
    assert_eq!(format_value(0.977817952632904), "2.245");
    assert_eq!(format_value(-0.3), "-.31");
  }

  /// Exact ±1 has no finite `atanh` and is stored as a large one instead.
  #[test]
  fn values_of_one() {
    assert_eq!(format_value(1.0), "10");
    assert_eq!(format_value(-1.0), "-10");
    assert!(1.0 - parse_value(&format_value(1.0)) < 1e-8);
    assert!(parse_value(&format_value(-1.0)) + 1.0 < 1e-8);
  }

  /// Side positions are variations off the main line: they load back as they
  /// were saved, a side line that went on shares the nodes of the one it went
  /// on from, a second search of a node already holding one is dropped, and
  /// the main line - the game and its searches - reads as if they weren't
  /// there.
  #[test]
  fn save_load_side_positions() {
    env_logger::try_init().ok();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
    let field: ExtendedField = construct_field(
      &mut rng,
      "
      ....
      .aB.
      .Dc.
      ....
      ",
    )
    .into();
    let f = field.field();
    let stride = f.stride;
    let moves = f.colored_moves().collect::<Vec<_>>();
    let visits = moves
      .iter()
      .map(|&(pos, _)| Visits(vec![(pos, 2.0)], 1.0, 0.5, value(0.25), value(-0.125), Vec::new()))
      .collect::<Vec<_>>();
    let search = |pos, v: f64| {
      let value = value(v);
      Visits(
        vec![(pos, 3.0), (f.to_pos(3, 3), 1.0)],
        1.0,
        0.75,
        value,
        0.0,
        vec![(pos, 3.0, value, 1.5)],
      )
    };
    let player = moves[1].1;
    let first = SidePosition {
      branch: 1,
      player,
      moves: vec![f.to_pos(0, 0), f.to_pos(1, 0)],
      visits: search(f.to_pos(1, 0), 0.5),
    };
    // The same line, gone on with another odd move and a reply.
    let continued = SidePosition {
      branch: 1,
      player,
      moves: vec![f.to_pos(0, 0), f.to_pos(1, 0), f.to_pos(2, 0), f.to_pos(3, 0)],
      visits: search(f.to_pos(3, 0), -0.25),
    };
    // Branching off right at the start.
    let other = SidePosition {
      branch: 0,
      player: moves[0].1,
      moves: vec![f.to_pos(0, 3)],
      visits: search(f.to_pos(0, 3), 0.0),
    };
    let duplicate = SidePosition {
      visits: search(f.to_pos(1, 0), 1.0),
      ..first.clone()
    };
    assert_eq!(player.next(), moves[2].1);

    let mut node = to_sgf(&field).unwrap();
    visits_to_sgf(&mut node, &visits, stride, f.moves_count());
    let main_line = node.clone();
    side_positions_to_sgf(
      &mut node,
      &[first.clone(), continued.clone(), other.clone(), duplicate],
      stride,
    );

    assert_eq!(sgf_to_visits(&node, stride), visits);
    let mut loaded = sgf_to_side_positions(&node, stride);
    loaded.sort_by_key(|side| (side.branch, side.moves.len()));
    assert_eq!(loaded, vec![other, first, continued]);
    // Only the branching nodes were added: the main line is untouched.
    assert_eq!(sgf_to_side_positions(&main_line, stride), Vec::new());
    assert_eq!(node.main_variation().count(), main_line.main_variation().count());
    assert_eq!(node.children.len(), 2);
    assert_eq!(node.children[0].children.len(), 2);
  }
}
