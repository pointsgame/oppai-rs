use crate::canvas_config::{CanvasConfig, Rgb};
use iced::alignment::Vertical;
use iced::mouse::Cursor;
use iced::widget::canvas::{self, Frame, Text};
use iced::widget::text::Alignment;
use iced::{Color, Pixels, Point, Rectangle, Renderer, Size, Theme, Vector, mouse};
use oppai_field::extended_field::ExtendedField;
use oppai_field::field::Pos;
use oppai_field::player::Player;
use std::cell::Cell;

impl From<Rgb> for Color {
  fn from(rgb: Rgb) -> Self {
    Self::from_rgb8(rgb.r, rgb.g, rgb.b)
  }
}

#[derive(Debug, Clone, Copy)]
pub enum CanvasMessage {
  PutPoint(Pos),
  PutPlayersPoint(Pos, Player),
  ChangeCoordinates(u32, u32),
  ClearCoordinates,
}

pub trait Extra {
  fn render<F: Fn(Pos) -> Point>(&self, frame: &mut Frame, bounds: Rectangle, field: &ExtendedField, pos_to_point: &F);
}

impl Extra for () {
  fn render<F: Fn(Pos) -> Point>(&self, _: &mut Frame, _: Rectangle, _: &ExtendedField, _: &F) {}
}

impl<E: Extra, const N: usize> Extra for [E; N] {
  fn render<F: Fn(Pos) -> Point>(&self, frame: &mut Frame, bounds: Rectangle, field: &ExtendedField, pos_to_point: &F) {
    for e in self {
      e.render(frame, bounds, field, pos_to_point);
    }
  }
}

impl<E: Extra> Extra for Vec<E> {
  fn render<F: Fn(Pos) -> Point>(&self, frame: &mut Frame, bounds: Rectangle, field: &ExtendedField, pos_to_point: &F) {
    for e in self {
      e.render(frame, bounds, field, pos_to_point);
    }
  }
}

impl<E: Extra> Extra for Option<E> {
  fn render<F: Fn(Pos) -> Point>(&self, frame: &mut Frame, bounds: Rectangle, field: &ExtendedField, pos_to_point: &F) {
    if let Some(e) = self {
      e.render(frame, bounds, field, pos_to_point);
    }
  }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Label {
  pub pos: Pos,
  pub text: String,
  pub color: Color,
  pub scale: f32,
}

impl Extra for Label {
  fn render<F: Fn(Pos) -> Point>(&self, frame: &mut Frame, bounds: Rectangle, field: &ExtendedField, pos_to_point: &F) {
    let mut text: Text = self.text.as_str().into();
    text.align_x = Alignment::Center;
    text.align_y = Vertical::Center;
    text.size = Pixels(self.scale * bounds.width / field.field.width() as f32);
    text.color = self.color;
    text.position = pos_to_point(self.pos);
    frame.fill_text(text);
  }
}

pub struct CanvasField<E: Extra = ()> {
  pub extended_field: ExtendedField,
  pub field_cache: canvas::Cache,
  pub edit_mode: bool,
  pub config: CanvasConfig,
  pub extra: E,
  /// Ratio of physical to logical pixels of the window.
  pub scale_factor: f32,
  /// Canvas origin and scale factor the cached geometry was drawn for. Grid
  /// lines are snapped to physical pixels, which depends on both, while the
  /// cache itself is only invalidated on size changes.
  pub cache_key: Cell<(Point, f32)>,
}

impl<E: Extra> canvas::Program<CanvasMessage> for CanvasField<E> {
  type State = Option<(u32, u32)>;

  fn update(
    &self,
    state: &mut Option<(u32, u32)>,
    event: &canvas::Event,
    bounds: Rectangle,
    cursor: Cursor,
  ) -> Option<canvas::Action<CanvasMessage>> {
    match event {
      canvas::Event::Mouse(event) => {
        match event {
          mouse::Event::ButtonReleased(mouse::Button::Left) => {}
          mouse::Event::ButtonReleased(mouse::Button::Right) => {
            if !self.edit_mode {
              return None;
            }
          }
          mouse::Event::CursorMoved { .. } => {}
          mouse::Event::CursorLeft if state.is_some() => {
            *state = None;
            return Some(canvas::Action::publish(CanvasMessage::ClearCoordinates).and_capture());
          }
          _ => return None,
        }

        let cursor_position = cursor.position_in(bounds)?;

        let field_width = self.extended_field.field.width();
        let field_height = self.extended_field.field.height();
        let width = bounds
          .width
          .min(bounds.height / field_height as f32 * field_width as f32);
        let height = bounds
          .height
          .min(bounds.width / field_width as f32 * field_height as f32);
        let step_x = width / field_width as f32;
        let step_y = height / field_height as f32;
        let shift = Vector::new((bounds.width - width) / 2.0, (bounds.height - height) / 2.0);
        let cursor_shift = Vector::new(step_x / 2.0, step_y / 2.0);

        let point = cursor_position - shift;
        if point.x >= 0.0 && point.x <= width && point.y >= 0.0 && point.y <= height {
          let point = point - cursor_shift;
          let x = (point.x / step_x).round() as u32;
          let y = (point.y / step_y).round() as u32;

          match event {
            mouse::Event::ButtonReleased(button) => {
              let pos = self.extended_field.field.to_pos(x, y);
              match button {
                mouse::Button::Left => Some(
                  canvas::Action::publish(if self.edit_mode {
                    CanvasMessage::PutPlayersPoint(pos, Player::Red)
                  } else {
                    CanvasMessage::PutPoint(pos)
                  })
                  .and_capture(),
                ),
                mouse::Button::Right => {
                  Some(canvas::Action::publish(CanvasMessage::PutPlayersPoint(pos, Player::Black)).and_capture())
                }
                _ => None,
              }
            }
            mouse::Event::CursorMoved { .. } => {
              if *state != Some((x, y)) {
                *state = Some((x, y));
                Some(canvas::Action::publish(CanvasMessage::ChangeCoordinates(x, y)).and_capture())
              } else {
                None
              }
            }
            _ => None,
          }
        } else if state.is_some() {
          *state = None;
          Some(canvas::Action::publish(CanvasMessage::ClearCoordinates).and_capture())
        } else {
          None
        }
      }
      _ => None,
    }
  }

  fn draw(
    &self,
    _state: &Option<(u32, u32)>,
    renderer: &Renderer,
    _theme: &Theme,
    bounds: Rectangle,
    cursor: Cursor,
  ) -> Vec<canvas::Geometry> {
    fn color(config: &CanvasConfig, player: Player) -> Color {
      (match player {
        Player::Red => config.red_color,
        Player::Black => config.black_color,
      })
      .into()
    }

    let field_width = self.extended_field.field.width();
    let field_height = self.extended_field.field.height();
    let width = bounds
      .width
      .min(bounds.height / field_height as f32 * field_width as f32);
    let height = bounds
      .height
      .min(bounds.width / field_width as f32 * field_height as f32);
    let step_x = width / field_width as f32;
    let step_y = height / field_height as f32;
    let shift = Vector::new((bounds.width - width) / 2.0, (bounds.height - height) / 2.0);
    let cursor_shift = Vector::new(step_x / 2.0, step_y / 2.0);

    let cache_key = (bounds.position(), self.scale_factor);
    if self.cache_key.replace(cache_key) != cache_key {
      self.field_cache.clear();
    }

    // Snap grid lines to physical pixels so they stay sharp with fractional
    // scale factors: a line `grid_thickness` physical pixels wide is centered
    // so that its edges fall on physical pixel boundaries.
    let scale = self.scale_factor;
    let grid_thickness = (self.config.grid_thickness * scale).round().max(1.0);
    let snap = |v: f32, origin: f32| {
      (((origin + v) * scale - grid_thickness / 2.0).round() + grid_thickness / 2.0) / scale - origin
    };
    let xs = (0..field_width)
      .map(|x| snap(shift.x + step_x * x as f32 + step_x / 2.0, bounds.x))
      .collect::<Vec<_>>();
    let ys = (0..field_height)
      .map(|y| snap(shift.y + step_y * y as f32 + step_y / 2.0, bounds.y))
      .collect::<Vec<_>>();

    let xy_to_point = |x: u32, y: u32| Point::new(xs[x as usize], ys[y as usize]);
    let pos_to_point = |pos: Pos| {
      let x = self.extended_field.field.to_x(pos);
      let y = self.extended_field.field.to_y(pos);
      xy_to_point(x, y)
    };

    let point_radius = width / field_width as f32 * self.config.point_radius;

    let field = self.field_cache.draw(renderer, bounds.size(), |frame| {
      // draw grid

      let grid = canvas::Path::new(|path| {
        for &x in &xs {
          path.move_to(Point::new(x, shift.y));
          path.line_to(Point::new(x, shift.y + height));
        }
        for &y in &ys {
          path.move_to(Point::new(shift.x, y));
          path.line_to(Point::new(shift.x + width, y));
        }
      });

      frame.stroke(
        &grid,
        canvas::Stroke {
          width: grid_thickness / scale,
          style: canvas::Style::Solid(self.config.grid_color.into()),
          ..canvas::Stroke::default()
        },
      );

      // draw points

      for &player in &[Player::Red, Player::Black] {
        let points = canvas::Path::new(|path| {
          for &pos in self
            .extended_field
            .field
            .moves
            .iter()
            .filter(|&&pos| self.extended_field.field.cell(pos).is_players_point(player))
          {
            path.circle(pos_to_point(pos), point_radius)
          }
        });

        frame.fill(&points, color(&self.config, player));
      }

      // fill extended area to display connecting lines

      if self.config.extended_filling {
        for &pos in &self.extended_field.field.moves {
          let player = self.extended_field.field.cell(pos).get_player();
          let mut color = color(&self.config, player);
          color.a = self.config.filling_alpha;
          let p = pos_to_point(pos);
          let captured = self.extended_field.captured[pos];
          let is_owner = |pos: Pos| -> bool {
            self.extended_field.field.cell(pos).is_players_point(player)
              || self.extended_field.captured[pos] > 0
                && (captured == 0 || self.extended_field.captured[pos] < captured)
          };

          // draw vertical lines

          if self
            .extended_field
            .field
            .cell(self.extended_field.field.s(pos))
            .is_players_point(player)
          {
            if !is_owner(self.extended_field.field.w(pos)) && !is_owner(self.extended_field.field.sw(pos)) {
              frame.fill_rectangle(p, Size::new(-point_radius, step_y), color);
            }

            if !is_owner(self.extended_field.field.e(pos)) && !is_owner(self.extended_field.field.se(pos)) {
              frame.fill_rectangle(p, Size::new(point_radius, step_y), color);
            }
          }

          // draw horizontal lines

          if self
            .extended_field
            .field
            .cell(self.extended_field.field.e(pos))
            .is_players_point(player)
          {
            if !is_owner(self.extended_field.field.n(pos)) && !is_owner(self.extended_field.field.ne(pos)) {
              frame.fill_rectangle(p, Size::new(step_x, -point_radius), color);
            }

            if !is_owner(self.extended_field.field.s(pos)) && !is_owner(self.extended_field.field.se(pos)) {
              frame.fill_rectangle(p, Size::new(step_x, point_radius), color);
            }
          }

          // draw \ diagonal lines

          let diag_width = point_radius / 2f32.sqrt();

          if self
            .extended_field
            .field
            .cell(self.extended_field.field.se(pos))
            .is_players_point(player)
          {
            let p2 = pos_to_point(self.extended_field.field.se(pos));

            if is_owner(self.extended_field.field.e(pos)) && !is_owner(self.extended_field.field.s(pos)) {
              let path = canvas::Path::new(|path| {
                let vec = Vector::new(-diag_width, diag_width);
                path.move_to(p);
                path.line_to(p + vec);
                path.line_to(p2 + vec);
                path.line_to(p2);
              });
              frame.fill(&path, color);
            }

            if is_owner(self.extended_field.field.s(pos)) && !is_owner(self.extended_field.field.e(pos)) {
              let path = canvas::Path::new(|path| {
                let vec = Vector::new(diag_width, -diag_width);
                path.move_to(p);
                path.line_to(p + vec);
                path.line_to(p2 + vec);
                path.line_to(p2);
              });
              frame.fill(&path, color);
            }
          }

          // draw / diagonal lines

          if self
            .extended_field
            .field
            .cell(self.extended_field.field.ne(pos))
            .is_players_point(player)
          {
            let p2 = pos_to_point(self.extended_field.field.ne(pos));

            if is_owner(self.extended_field.field.e(pos)) && !is_owner(self.extended_field.field.n(pos)) {
              let path = canvas::Path::new(|path| {
                let vec = Vector::new(-diag_width, -diag_width);
                path.move_to(p);
                path.line_to(p + vec);
                path.line_to(p2 + vec);
                path.line_to(p2);
              });
              frame.fill(&path, color);
            }

            if is_owner(self.extended_field.field.n(pos)) && !is_owner(self.extended_field.field.e(pos)) {
              let path = canvas::Path::new(|path| {
                let vec = Vector::new(diag_width, diag_width);
                path.move_to(p);
                path.line_to(p + vec);
                path.line_to(p2 + vec);
                path.line_to(p2);
              });
              frame.fill(&path, color);
            }
          }
        }
      }

      // fill captures from the deepest nesting level, so that inner
      // surroundings are under outer ones, with a single path per player and
      // level: all chains have the same orientation, so with the nonzero fill
      // rule overlapping areas are filled only once

      let depths = self.extended_field.captures_depths();
      for depth in (0..=depths.iter().copied().max().unwrap_or(0)).rev() {
        for player in [Player::Red, Player::Black] {
          let path = canvas::Path::new(|path| {
            for ((chain, _, _), _) in
              self
                .extended_field
                .captures
                .iter()
                .zip(&depths)
                .filter(|&(&(ref chain, p, _), &d)| {
                  d == depth && p == player && (self.config.maximum_area_filling || chain.len() >= 4)
                })
            {
              path.move_to(pos_to_point(chain[0]));
              for &pos in chain.iter().skip(1) {
                path.line_to(pos_to_point(pos));
              }
              path.close();
            }
          });

          let mut color = color(&self.config, player);
          color.a = self.config.filling_alpha;

          frame.fill(
            &path,
            canvas::Fill {
              style: canvas::Style::Solid(color),
              rule: canvas::fill::Rule::NonZero,
            },
          );
        }
      }

      // mark last point

      if self.config.last_point_mark
        && let Some(&pos) = self.extended_field.field.moves.last()
      {
        let last_point = canvas::Path::new(|path| path.circle(pos_to_point(pos), point_radius * 1.5));

        let color = color(&self.config, self.extended_field.field.cell(pos).get_player());

        frame.stroke(
          &last_point,
          canvas::Stroke {
            width: 2.0,
            style: canvas::Style::Solid(color),
            ..canvas::Stroke::default()
          },
        );
      }

      // extra

      self.extra.render(
        frame,
        Rectangle {
          x: shift.x,
          y: shift.y,
          width,
          height,
        },
        &self.extended_field,
        &pos_to_point,
      );
    });

    let mut frame = canvas::Frame::new(renderer, bounds.size());

    if let Some(point) = cursor.position_in(bounds).and_then(|cursor_position| {
      let point = cursor_position - shift;
      if point.x >= 0.0 && point.x <= width && point.y >= 0.0 && point.y <= height {
        let point = point - cursor_shift;
        let x = (point.x / step_x).round() as u32;
        let y = (point.y / step_y).round() as u32;
        let pos = self.extended_field.field.to_pos(x, y);
        if self.extended_field.field.is_putting_allowed(pos) {
          Some(xy_to_point(x, y))
        } else {
          None
        }
      } else {
        None
      }
    }) {
      let cursor_point = canvas::Path::new(|path| path.circle(point, point_radius));

      let mut color = color(&self.config, self.extended_field.player);
      color.a = 0.5;

      frame.fill(&cursor_point, color);
    }

    vec![field, frame.into_geometry()]
  }
}
